"""
auto_homography.py — homografías VEO automáticas (las dos cámaras a la vez, sin marcar puntos).

  1. Evidencia de líneas: ~40 fotogramas repartidos por el vídeo; en cada uno se realzan trazos claros finos sobre
     césped y se toma la mediana temporal -> desaparecen jugadores, balón y sombras móviles; quedan las líneas.
  2. Búsqueda global (GPU): cientos de miles de poses de cámara plausibles x el campo reglamentario proyectado.
  3. Refinado por mínimos cuadrados robustos: pose (6), largo y ancho del campo (2, observables porque área, punto de
     penalti y círculo central miden siempre lo mismo) y un pequeño desajuste entre lentes de cada unidad VEO (3).
  4. Informe de calidad y overlay para revisarlo de un vistazo.

  python auto_homography.py --config configs/mi_partido.yaml            # escribe outputs/<name>/setup/auto_H_cam{A,B}.npy
  python auto_homography.py --video pan.mp4 --out carpeta [--length 105 --width 68]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares

import camera_motion
import pipeline_core as core
import veo_geometry as vg

W_PX, H_PX = vg.W_PX, vg.H_PX
# desajuste típico entre lentes, visto en los 4 campos calibrados (las matrices del visor son de otra unidad)
LENS_DR0 = np.radians([0.75, 0.0, -0.8])
AREA_D, AREA_W, GOAL_D, GOAL_W, PEN, R = 16.5, 40.32, 5.5, 18.32, 11.0, 9.15


FASE = 'Calibrando el campo'
TRAMO, VISTO = [0.0, 100.0], [0.0]      # qué parte del total ocupa lo que se está haciendo; último porcentaje dicho


def paso(que, frac):
    """Avance TOTAL de la calibración para la barra de la aplicación; `frac` (0-1) es lo que lleva el tramo actual."""
    VISTO[0] = max(VISTO[0], TRAMO[0] + TRAMO[1] * frac)           # nunca retrocede
    print(f'[proc] {FASE} · {que}: {VISTO[0]:.0f} %', flush=True)


# ───────────────────────── 1. evidencia de líneas ─────────────────────────
def line_evidence(video, t0_s=None, t1_s=None, n=40, device='cuda', times=None):
    """-> {'A': (E float32, césped bool, mediana BGR), 'B': ...}; E = realce mediano de trazos claros."""
    if device == 'cuda' and torch.cuda.is_available():
        import fast_preprocess
        fast_preprocess.install(core, device)
    cap = cv2.VideoCapture(str(video))
    fps, nf = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    dur = nf / fps
    t0 = dur * 0.10 if t0_s is None else t0_s
    t1 = dur * 0.85 if t1_s is None else t1_s
    ridge = {'A': [], 'B': []}
    img = {'A': [], 'B': []}
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    for i, t in enumerate(np.linspace(t0, t1, n) if times is None else times):
        paso('buscando las líneas en el vídeo', .35 * i / n)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, f = cap.read()
        if not ok:
            continue
        for c, h, side in (('A', f[:H_PX], 'left'), ('B', f[H_PX:], 'right')):
            im = core.preprocess_half(h, side)
            lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
            # blanco = sube L y el croma cae hacia neutro (descarta líneas azules/amarillas de fútbol 7)
            th = cv2.morphologyEx(lab[..., 0], cv2.MORPH_TOPHAT, k)
            ridge[c].append(np.minimum(th, 60))
            img[c].append(im)
    cap.release()
    out = {}
    for c in 'AB':
        E = np.median(np.stack(ridge[c]), axis=0).astype(np.float32)
        med = np.median(np.stack(img[c]), axis=0).astype(np.uint8)
        hsv = cv2.cvtColor(med, cv2.COLOR_BGR2HSV)
        g = ((hsv[..., 0] > 28) & (hsv[..., 0] < 90) & (hsv[..., 1] > 45)).astype(np.uint8)
        g = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
        nl, lb, st, _ = cv2.connectedComponentsWithStats(g)
        grass = lb == (1 + st[1:, 4].argmax()) if nl > 1 else g > 0
        out[c] = (E, grass, med)
    return out


def clean_grass(grass, med):
    """Quita del césped lo rugoso (árboles, setos, público con ropa verde)."""
    L = cv2.cvtColor(med, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    dev = np.clip(np.abs(L - cv2.blur(L, (7, 7))) / (cv2.blur(L, (41, 41)) + 20) * 1500, 0, 255).astype(np.uint8)
    rough = cv2.medianBlur(dev, 51).astype(np.float32)       # mediana: una línea fina no cuenta como rugosa
    g = (grass & (rough < max(30.0, 3.0 * float(np.median(rough[grass]))))).astype(np.uint8)
    g = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    nl, lb, st, _ = cv2.connectedComponentsWithStats(g)
    if nl <= 1:
        return grass
    g = (lb == 1 + st[1:, 4].argmax()).astype(np.uint8)
    return cv2.dilate(g, np.ones((15, 15), np.uint8)) > 0


def line_mask(E, grass, med):
    """Eje de los trazos blancos largos sobre césped. Las líneas de otro color (fútbol 7) se descartan."""
    inner = cv2.erode(grass.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    lab = cv2.cvtColor(med, cv2.COLOR_BGR2LAB)
    # líneas cercanas a la cámara: más anchas que el núcleo de 13 px -> segunda escala sobre la mediana
    wide = cv2.morphologyEx(lab[..., 0], cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))).astype(np.float32)
    wide = cv2.GaussianBlur(wide, (0, 0), 2.0)

    def thr(img, lo):
        v = img[inner]; md = np.median(v)
        return max(lo, float(md + 4 * 1.4826 * np.median(np.abs(v - md))))
    m0 = (((E > min(thr(E, 5.0), 9.0)) | (wide > min(thr(wide, 14.0), 24.0))) & inner).astype(np.uint8)
    # línea blanca: el croma b* cae hacia neutro respecto al césped vecino; naranja/amarilla: sube.
    # Se promedia sobre los propios píxeles de línea del entorno para que el ruido no la trocee.
    bch = lab[..., 2]
    db = (bch.astype(np.float32) - cv2.medianBlur(bch, 61).astype(np.float32)) * m0
    db = cv2.blur(db, (15, 15)) / np.maximum(cv2.blur(m0.astype(np.float32), (15, 15)), 1e-3)
    m = (m0 & (db <= 3.0)).astype(np.uint8)
    nl, lb, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    big = np.maximum(st[:, 2], st[:, 3]) >= 30                # trazos, no motas
    big[0] = False
    m = big[lb].astype(np.uint8)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    return (m > 0) & (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8)) - 1e-3)


def build_masks(ev):
    out = {}
    for c, (E, grass, med) in ev.items():
        g = clean_grass(grass, med)
        out[c] = (line_mask(E, g, med), g)
    return out


# ───────────────────────── 2. modelo del campo ─────────────────────────
def field_points(L, W, step=0.6):
    """Puntos sobre todas las líneas; devuelve coeficientes para poder variar L y W: p = base + kL*L + kW*W."""
    pts = []

    def seg(a, b, n):
        # a, b = ((x0, kL), (y0, kW))
        for s in np.linspace(0, 1, n):
            pts.append([a[0][0] * (1 - s) + b[0][0] * s, a[0][1] * (1 - s) + b[0][1] * s,
                        a[1][0] * (1 - s) + b[1][0] * s, a[1][1] * (1 - s) + b[1][1] * s])
    n_ = lambda d: max(2, int(d / step))
    x0, xL, xm = (0, 0), (0, 1), (0, .5)
    y0, yW = (0, 0), (0, 1)
    seg((x0, y0), (xL, y0), n_(L)); seg((x0, yW), (xL, yW), n_(L))
    seg((x0, y0), (x0, yW), n_(W)); seg((xL, y0), (xL, yW), n_(W)); seg((xm, y0), (xm, yW), n_(W))
    for d, w in ((AREA_D, AREA_W), (GOAL_D, GOAL_W)):
        ya, yb = (-w / 2, .5), (w / 2, .5)
        for near, far in (((0, 0), (d, 0)), ((0, 1), (-d, 1))):
            seg((near, ya), (far, ya), n_(d)); seg((near, yb), (far, yb), n_(d)); seg((far, ya), (far, yb), n_(w))
    for a in np.linspace(0, 2 * np.pi, n_(2 * np.pi * R), endpoint=False):
        pts.append([R * np.cos(a), .5, R * np.sin(a), .5])
    am = np.arccos((AREA_D - PEN) / R)
    for a in np.linspace(-am, am, n_(2 * am * R)):
        pts.append([PEN + R * np.cos(a), 0, R * np.sin(a), .5])
        pts.append([-PEN - R * np.cos(a), 1, R * np.sin(a), .5])
    return np.array(pts, np.float64)


def is_outer(fp):
    """Bandas y líneas de fondo (las únicas que pueden confundirse con barandillas, vallas o bordillos)."""
    return ((fp[:, 0] == 0) & ((fp[:, 1] == 0) | (fp[:, 1] == 1))) | ((fp[:, 2] == 0) & ((fp[:, 3] == 0) | (fp[:, 3] == 1)))


def pts_xy(fp, L, W):
    return np.c_[fp[:, 0] + fp[:, 1] * L, fp[:, 2] + fp[:, 3] * W]


def dist_to_lines(x, y, L, W):
    """Distancia (m) de cada punto del suelo a la línea reglamentaria más cercana (analítica)."""
    def seg(ax, ay, bx, by):
        dx, dy = bx - ax, by - ay
        s = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0, 1)
        return np.hypot(x - ax - s * dx, y - ay - s * dy)
    d = [seg(0, 0, L, 0), seg(0, W, L, W), seg(0, 0, 0, W), seg(L, 0, L, W), seg(L / 2, 0, L / 2, W)]
    for dep, w in ((AREA_D, AREA_W), (GOAL_D, GOAL_W)):
        a, b = W / 2 - w / 2, W / 2 + w / 2
        for g, f in ((0, dep), (L, L - dep)):
            d += [seg(g, a, f, a), seg(g, b, f, b), seg(f, a, f, b)]
    d.append(np.abs(np.hypot(x - L / 2, y - W / 2) - R))
    for px, sgn, lim in ((PEN, 1, AREA_D), (L - PEN, -1, L - AREA_D)):
        rr = np.abs(np.hypot(x - px, y - W / 2) - R)
        d.append(np.where((x - lim) * sgn > -0.3, rr, 99.0))
    return np.min(d, axis=0)


# ───────────────────────── 3. búsqueda global ─────────────────────────
def _batch_project(P7, xy, cam, dev):
    """P7 [B,8] = (rx,ry,rz,cx,back,cz,L,W); xy(B,N,2) -> uv(B,N,2), depth."""
    rx, ry, rz = P7[:, 0], P7[:, 1], P7[:, 2]
    v = P7[:, :3]
    th = v.norm(dim=1).clamp(min=1e-9)
    k = v / th[:, None]
    Kx = torch.zeros(len(v), 3, 3, device=dev, dtype=v.dtype)
    Kx[:, 0, 1], Kx[:, 0, 2], Kx[:, 1, 0], Kx[:, 1, 2], Kx[:, 2, 0], Kx[:, 2, 1] = -k[:, 2], k[:, 1], k[:, 2], -k[:, 0], -k[:, 1], k[:, 0]
    I = torch.eye(3, device=dev, dtype=v.dtype)[None]
    Rv = I + torch.sin(th)[:, None, None] * Kx + (1 - torch.cos(th))[:, None, None] * (Kx @ Kx)
    T = lambda a: torch.as_tensor(np.asarray(a), device=dev, dtype=v.dtype)
    Rb = T(vg.R0)[None] @ Rv
    Rl = Rb @ T(vg.R_LENS[cam])[None]
    c = torch.stack([P7[:, 3], P7[:, 7] + P7[:, 4], P7[:, 5]], 1) + (Rb @ T(vg.T_LENS[cam])[None, :, None])[..., 0]
    X = torch.cat([xy, torch.zeros_like(xy[..., :1])], -1) - c[:, None]
    q = X @ Rl                                     # (R^T X)
    K = T(vg.K_EFF[cam])
    z = q[..., 2]
    zz = z.clamp(min=0.1)
    return torch.stack([K[0, 0] * q[..., 0] / zz + K[0, 2], K[1, 1] * q[..., 1] / zz + K[1, 2]], -1), z


def global_search(masks, L=None, W=None, n=240000, keep=60, trunc=50.0, seed=0, dev='cuda', verbose=True):
    dev = dev if torch.cuda.is_available() else 'cpu'
    rng = np.random.default_rng(seed)
    _fp = field_points(105, 68, step=2.0)
    wt = torch.as_tensor(np.where(is_outer(_fp), 0.4, 1.0), device=dev, dtype=torch.float32)
    fp = torch.as_tensor(_fp, device=dev, dtype=torch.float32)
    DT, INS, EV, GR = {}, {}, {}, {}
    for c, (ax, grass) in masks.items():
        dt = cv2.distanceTransform((~ax).astype(np.uint8), cv2.DIST_L2, 5)
        DT[c] = torch.as_tensor(dt, device=dev, dtype=torch.float32)[None, None]
        GR[c] = torch.as_tensor(grass.astype(np.float32), device=dev)[None, None]
        ys, xs = np.nonzero(ax)
        s = rng.choice(len(xs), min(350, len(xs)), replace=False)
        EV[c] = torch.as_tensor(np.c_[xs[s], ys[s]].astype(np.float32), device=dev)

    def score(P, trunc):
        num = torch.zeros(len(P), device=dev); den = num.clone(); rev = num.clone(); nr = 0
        xy = torch.stack([fp[None, :, 0] + fp[None, :, 1] * P[:, 6:7], fp[None, :, 2] + fp[None, :, 3] * P[:, 7:8]], -1)
        for c in masks:
            uv, z = _batch_project(P, xy, c, dev)
            ok = (z > 1) & (uv[..., 0] > 2) & (uv[..., 0] < W_PX - 3) & (uv[..., 1] > 2) & (uv[..., 1] < H_PX - 3)
            g = torch.stack([uv[..., 0] / (W_PX - 1) * 2 - 1, uv[..., 1] / (H_PX - 1) * 2 - 1], -1)[None]
            d = torch.nn.functional.grid_sample(DT[c], g, align_corners=True, padding_mode='border')[0, 0].clamp(max=trunc) / trunc
            on = torch.nn.functional.grid_sample(GR[c], g, align_corners=True, mode='nearest')[0, 0]
            # fuera del césped visible (grada, banquillo): puede estar tapado -> penalización media
            d = torch.where(on > .5, d, torch.full_like(d, .6))
            num += (d * ok * wt).sum(1); den += (ok * wt).sum(1)
            # sentido inverso: cada píxel de línea debe tener una línea del modelo cerca
            uvv = torch.where(ok[..., None], uv, torch.full_like(uv, 1e5))
            dd = torch.cdist(EV[c][None].expand(len(P), -1, -1), uvv)
            rev += (dd.min(2).values.clamp(max=trunc) / trunc).sum(1); nr += len(EV[c])
        f = num / den.clamp(min=1)
        f = torch.where(den < 40, torch.ones_like(f), f)
        return f + 0.6 * rev / nr

    lo = np.array([-.22, -.21, -.06, .36, 2., 2.5, 94., 56.]); hi = np.array([.15, .21, .06, .64, 30., 16., 108., 72.])
    if L: lo[6] = hi[6] = L
    if W: lo[7] = hi[7] = W

    def clip(Q):
        cxr = Q[:, 3] / Q[:, 6]
        Q[:, 3] = np.clip(cxr, lo[3], hi[3]) * Q[:, 6]
        for j in (0, 1, 2, 4, 5, 6, 7):
            Q[:, j] = np.clip(Q[:, j], lo[j], hi[j])
        return Q

    def ev(Q, tr=trunc):
        s = []
        with torch.no_grad():
            for i in range(0, len(Q), 1500):
                s.append(score(torch.as_tensor(Q[i:i + 1500], device=dev, dtype=torch.float32), tr).cpu().numpy())
        return np.concatenate(s)
    Q = rng.uniform(lo, hi, (n, 8)); Q[:, 3] *= Q[:, 6]
    S = ev(Q)
    elite = Q[np.argsort(S)[:400]]
    sig = np.array([.03, .03, .012, 3., 2.5, 1.2, 2., 2.])
    for it in range(9):                          # búsqueda local evolutiva sobre muchas semillas
        ch = np.repeat(elite, 40, 0) + rng.normal(size=(len(elite) * 40, 8)) * sig * 0.72 ** it
        ch = np.r_[elite, clip(ch)]
        S = ev(ch, max(12.0, trunc * 0.8 ** it)); o = np.argsort(S)
        nk = max(keep, int(400 * 0.75 ** it))
        # mantener diversidad: no más de 8 casi iguales al principio
        # nichos por tamaño de campo: mantiene vivas hipótesis distintas de qué línea es la banda
        cell = (ch[o, 6] // 4 * 100 + ch[o, 7] // 4).astype(int)
        cnt, pick = {}, []
        for i, c_ in zip(o, cell):
            if cnt.get(c_, 0) < max(3, nk // 14):
                cnt[c_] = cnt.get(c_, 0) + 1; pick.append(i)
                if len(pick) >= nk: break
        elite = ch[pick]; S_el = S[pick]
        if verbose:
            print(f'   búsqueda {it}: mejor coste {S[o[0]]:.3f}', flush=True)
    return elite[:keep], S_el[:keep]


# ───────────────────────── 4. refinado ─────────────────────────
def lens_adjust(dr):
    """Desajuste entre lentes de la unidad: giro dr repartido mitad y mitad entre A y B."""
    return {'A': cv2.Rodrigues(np.asarray(dr, float) / 2)[0], 'B': cv2.Rodrigues(-np.asarray(dr, float) / 2)[0]}


def make_P(p, cam):
    """p = (rx,ry,rz,cx,back,cz,L,W,dr1,dr2,dr3,df[,da]) -> P 3x4. da (modo flexible): zoom distinto, A x(1+da) y B x(1-da)."""
    Rb = vg.R0 @ cv2.Rodrigues(np.asarray(p[:3], float))[0]
    c = np.array([p[3], p[7] + p[4], p[5]]) + Rb @ vg.T_LENS[cam]
    Rm = (Rb @ lens_adjust(p[8:11])[cam] @ vg.R_LENS[cam]).T
    K = vg.K_EFF[cam].copy()
    df = p[11] * (1 + (p[12] if cam == 'A' else -p[12])) if len(p) > 12 else p[11]
    K[0, 0] *= df; K[1, 1] *= df
    return K @ np.c_[Rm, -Rm @ c]


def lens_prior(q, w):
    """Cuánto puede apartarse la unidad de lo habitual. Con 13 parámetros (modo flexible) se permite mucho más."""
    if len(q) > 12:
        return np.r_[(q[8:11] - LENS_DR0) / np.radians(1.0) * w / 4, (q[11] - .99) / .015 * w / 4, q[12] / .04 * w / 4]
    return np.r_[(q[8:11] - LENS_DR0) / np.radians(.3 if w < 20 else .35) * w, (q[11] - .99) / .01 * w]


X_SCALE = np.array([.01, .01, .01, 1, 1, .5, 1, 1, .01, .01, .01, .01, .01])


def refine(p8, masks, fixL=None, fixW=None, n_px=2500, seed=0, tols=(14.0, 6.0, 2.5, 1.5)):
    rng = np.random.default_rng(seed)
    px, sd = {}, {}
    for c, (ax, _) in masks.items():
        ys, xs = np.nonzero(ax)
        # muestreo equilibrado por zonas (si no, las líneas cercanas y gruesas dominan)
        cell = (xs // 64) * 100 + ys // 32
        u, inv, cnt = np.unique(cell, return_inverse=True, return_counts=True)
        pr = 1.0 / cnt[inv]; pr /= pr.sum()
        s = rng.choice(len(xs), min(n_px, len(xs)), replace=False, p=pr)
        px[c] = np.c_[xs[s], ys[s], np.ones(len(s))].astype(float)

    def unpack(q):
        p = q.copy()
        if fixL: p[6] = fixL
        if fixW: p[7] = fixW
        return p

    def pix_res(p):
        out = []
        for c, u in px.items():
            H = np.linalg.inv(make_P(p, c)[:, [0, 1, 3]])
            q = H @ u.T; x, y = q[0] / q[2], q[1] / q[2]
            d = dist_to_lines(x, y, p[6], p[7])
            # metros -> píxeles con la escala local (raíz del jacobiano)
            u2 = u.copy(); u2[:, 1] += 1.0
            q2 = H @ u2.T; my = np.hypot(q2[0] / q2[2] - x, q2[1] / q2[2] - y)
            u2 = u.copy(); u2[:, 0] += 1.0
            q2 = H @ u2.T; mx = np.hypot(q2[0] / q2[2] - x, q2[1] / q2[2] - y)
            out.append(np.nan_to_num(d / np.sqrt(np.maximum(mx * my, 1e-8)), nan=99., posinf=99.))
        return out
    # sentido directo: cada punto del modelo sobre césped debe tener evidencia debajo
    fp = field_points(105, 68, 1.0)
    wf = np.where(is_outer(fp), 0.4, 1.3)
    dts = {c: cv2.GaussianBlur(cv2.distanceTransform((~ax).astype(np.uint8), cv2.DIST_L2, 5), (0, 0), 1.0)
           for c, (ax, _) in masks.items()}
    grs = {c: g.astype(np.float32) for c, (_, g) in masks.items()}

    def fwd_res(p, tol):
        out = []
        xy = pts_xy(fp, p[6], p[7])
        for c in masks:
            uv = np.nan_to_num(vg.project(make_P(p, c), xy), nan=-1e4).astype(np.float32)
            m = lambda im, bv: cv2.remap(im, uv[:, :1], uv[:, 1:], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bv)[:, 0]
            ins = m(np.ones_like(grs[c]), 0.0)
            d = np.where(m(grs[c], 0.0) > .5, m(dts[c], 0.0), 0.6 * tol)
            out.append(np.where(ins > .99, tol * np.tanh(d / tol / 1.5), 0.0) * wf)
        return np.concatenate(out)

    def prior(p):
        return np.r_[lens_prior(p, 12), (p[6] - 102) / 5 * 4, (p[7] - 65) / 5 * 4,
                     np.maximum(0, 90 - p[6]) * 50, np.maximum(0, 45 - p[7]) * 50]
    q = np.r_[p8, LENS_DR0, 1.0] if len(p8) == 8 else np.array(p8, float)
    x_scale = X_SCALE[:len(q)]
    for tol in tols:
        def f(q):
            p = unpack(q)
            r = np.concatenate(pix_res(p))
            return np.r_[tol * np.tanh(r / tol / 1.5), 1.5 * fwd_res(p, tol), prior(p)]
        q = least_squares(f, q, x_scale=x_scale, max_nfev=40).x
    p = unpack(q)
    r = pix_res(p)
    a = np.concatenate(r)
    return p, {'inlier_3px': float((a < 3).mean()), 'median_px': float(np.median(a[a < 6])) if (a < 6).any() else 99.,
               'inlier_A': float((r[0] < 3).mean()), 'inlier_B': float((r[1] < 3).mean()) if len(r) > 1 else None}


def ridge_image(ev, masks):
    """Realce de línea combinado (fino + ancho), suavizado; solo donde el color es de línea blanca."""
    out = {}
    for c, (E, _, med) in ev.items():
        lab = cv2.cvtColor(med, cv2.COLOR_BGR2LAB)
        wide = cv2.morphologyEx(lab[..., 0], cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))).astype(np.float32)
        w = np.maximum(E, np.where(wide > 14, wide * .6, 0))
        db = cv2.blur(lab[..., 2].astype(np.float32), (5, 5)) - cv2.medianBlur(lab[..., 2], 61).astype(np.float32)
        w = np.where(db > 5, 0, w)
        out[c] = cv2.GaussianBlur(w.astype(np.float32), (0, 0), 1.2)
    return out


def polish(p, ridge, fixL=None, fixW=None, windows=(16, 10, 6, 4, 4), verbose=False, w_out=1.0):
    """Ajuste fino: cada punto del modelo busca, en la normal a su línea, el centro de la línea real (subpíxel)."""
    fp = field_points(105, 68, 0.5)
    outer = is_outer(fp)
    p = np.array(p, float)
    x_scale = X_SCALE[:len(p)]
    info = {}
    p0 = p.copy()
    for wi in windows:
        xy = pts_xy(fp, p[6], p[7])
        nxt = pts_xy(np.roll(fp, -1, 0), p[6], p[7])
        same = np.linalg.norm(nxt - xy, axis=1) < 1.2
        sel, tot = {}, [0, 0]
        for c, R_ in ridge.items():
            P = make_P(p, c)
            u, v = vg.project(P, xy), vg.project(P, nxt)
            t = v - u; n = np.c_[-t[:, 1], t[:, 0]] / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
            ok = same & np.isfinite(u).all(1) & np.isfinite(n).all(1)
            ok &= (u[:, 0] > 3) & (u[:, 0] < W_PX - 4) & (u[:, 1] > 3) & (u[:, 1] < H_PX - 4)
            i = np.flatnonzero(ok)
            tot[0] += (~outer[i]).sum(); tot[1] += outer[i].sum()
            if not len(i):                                  # solución de prueba sin nada a la vista en esta cámara: remap no admite mapas vacíos
                sel[c] = (i, np.zeros((0, 2)), np.zeros((0, 2)), 0); continue
            o = np.arange(-wi, wi + .01, .5)
            mx = (u[i, 0:1] + n[i, 0:1] * o).astype(np.float32); my = (u[i, 1:2] + n[i, 1:2] * o).astype(np.float32)
            pr = cv2.remap(R_, mx, my, cv2.INTER_LINEAR)
            # promedio a lo largo de la línea (+-2 puntos): exige continuidad, no motas
            pr2 = (pr * np.exp(-(o / (wi * 0.8)) ** 2))
            k = pr2.argmax(1); pk = pr[np.arange(len(i)), k]
            ob = np.r_[np.arange(-14, -6.9), np.arange(7, 14.1)]        # fondo: siempre a 7-14 px de la línea hallada
            c0 = o[k][:, None] + ob[None]
            bg = np.median(cv2.remap(R_, (u[i, 0:1] + n[i, 0:1] * c0).astype(np.float32), (u[i, 1:2] + n[i, 1:2] * c0).astype(np.float32), cv2.INTER_LINEAR), axis=1)
            good = (pk > 4) & (pk > 1.6 * bg + 1) & (k > 0) & (k < len(o) - 1)
            off = o[k]
            med = np.array([np.median(off[max(0, j - 4):j + 5]) for j in range(len(off))]) if len(off) else off
            good &= np.abs(off - med) < max(1.5, wi * .15)
            j = i[good]
            sel[c] = (j, u[j] + n[j] * off[good, None], n[j], len(i))

        def f(q):
            q = q.copy()
            if fixL: q[6] = fixL
            if fixW: q[7] = fixW
            XY = pts_xy(fp, q[6], q[7]); r = []
            for c, (j, tgt, n, _) in sel.items():
                d = ((vg.project(make_P(q, c), XY[j]) - tgt) * n).sum(1)
                r.append(np.nan_to_num(d, nan=50.) * np.where(outer[j], w_out, 1.0))
            weak = [(q[6] - p0[6]) * .3, (q[7] - p0[7]) * .3] if w_out < 1 else [0, 0]
            return np.r_[np.concatenate(r), weak, lens_prior(q, 40)]
        s = least_squares(f, p, x_scale=x_scale, loss='soft_l1', f_scale=1.0, max_nfev=60)
        p = s.x
        if fixL: p[6] = fixL
        if fixW: p[7] = fixW
        r = f(p)[:-(len(p) - 6)]
        info = {'rms_px': float(np.sqrt(np.mean(np.clip(r, -5, 5) ** 2))), 'median_abs_px': float(np.median(np.abs(r))),
                'matched_A': len(sel['A'][0]) / max(sel['A'][3], 1), 'matched_B': len(sel['B'][0]) / max(sel['B'][3], 1)}
        nin = sum((~outer[v[0]]).sum() for v in sel.values()); nout = sum(outer[v[0]].sum() for v in sel.values())
        info['match_inner'], info['match_outer'] = float(nin / max(tot[0], 1)), float(nout / max(tot[1], 1))
        try:                                          # incertidumbre formal de L y W
            J = s.jac; cov = np.linalg.pinv(J.T @ J) * max(np.mean(r ** 2), .25) * 8   # x8: puntos vecinos correlados
            info['sd_L'], info['sd_W'] = float(np.sqrt(cov[6, 6])), float(np.sqrt(cov[7, 7]))
        except Exception:
            pass
        if verbose:
            print(f'   pulido ±{wi}px: L={p[6]:.2f} W={p[7]:.2f} h={p[5]:.2f}', {k: round(v, 2) for k, v in info.items()})
    return p, info


def rescan_outer(p, ridge, fixL=None, fixW=None):
    """Con la cámara fijada por las líneas interiores, prueba qué ancho/largo cae sobre líneas exteriores reales."""
    fp = field_points(105, 68, 0.5)
    lat = (fp[:, 2] == 0) & ((fp[:, 3] == 0) | (fp[:, 3] == 1)) & (fp[:, 1] != 0.5)
    end = (fp[:, 0] == 0) & ((fp[:, 1] == 0) | (fp[:, 1] == 1))
    q = p.copy()

    def ev(P_, idx, L, W, dx, dy):
        xy = pts_xy(fp[idx], L, W) + [dx, dy]
        v = []
        for c, R_ in ridge.items():
            uv = vg.project(P_[c], xy); uv = np.nan_to_num(uv, nan=-99).astype(np.float32)
            ok = (uv[:, 0] > 5) & (uv[:, 0] < W_PX - 6) & (uv[:, 1] > 5) & (uv[:, 1] < H_PX - 6)
            if ok.sum() < 10: continue
            g = lambda d: cv2.remap(R_, uv[ok, :1], uv[ok, 1:] + d, cv2.INTER_LINEAR)[:, 0]
            pk = np.max([g(d) for d in (-1.5, 0, 1.5)], axis=0); bg = np.maximum(g(-9), g(9))
            v.append((pk > 5) & (pk > 1.5 * bg))
        return np.concatenate(v).mean() if v else 0.0
    P_ = {c: make_P(p, c) for c in ridge}
    # el centro del campo (círculo) no se mueve: al cambiar W se desplaza y para conservarlo
    if not fixW:
        near, far = lat & (fp[:, 3] == 1), lat & (fp[:, 3] == 0)
        ws = np.arange(46, 78, .2)
        sc = np.array([ev(P_, near, p[6], w, 0, (p[7] - w) / 2) + ev(P_, far, p[6], w, 0, (p[7] - w) / 2) for w in ws])
        k = sc.argmax(); nw = ws[k]
        q[4] += (p[7] - nw) / 2 + (0)          # cy = W + atrás: conserva la distancia cámara-centro
        q[4] = p[7] / 2 + p[4] - nw / 2; q[7] = nw
    if not fixL:
        ls = np.arange(88, 112, .2)
        e0, e1 = end & (fp[:, 1] == 0), end & (fp[:, 1] == 1)
        # las áreas se mueven con L: se puntúan juntas
        inn = (~is_outer(fp)) & (fp[:, 1] != .5)
        sc = np.array([ev(P_, e0, l, q[7], (p[6] - l) / 2, (p[7] - q[7]) / 2) + ev(P_, e1, l, q[7], (p[6] - l) / 2, (p[7] - q[7]) / 2)
                       + 2 * ev(P_, inn, l, q[7], (p[6] - l) / 2, (p[7] - q[7]) / 2) for l in ls])
        nl = ls[sc.argmax()]
        q[3] = p[3] - (p[6] - nl) / 2; q[6] = nl
    return q


def coverage(p, masks, tol=4.0):
    """Fracción de las líneas del modelo, visibles sobre césped, que tienen evidencia debajo (por cámara)."""
    fp = field_points(p[6], p[7], 0.4); xy = pts_xy(fp, p[6], p[7])
    res = {}
    for c, (ax, grass) in masks.items():
        dt = cv2.distanceTransform((~ax).astype(np.uint8), cv2.DIST_L2, 5)
        uv = vg.project(make_P(p, c), xy)
        ok = np.isfinite(uv).all(1)
        u = np.round(np.nan_to_num(uv, nan=-9)).astype(int)
        ok &= (u[:, 0] >= 0) & (u[:, 0] < W_PX) & (u[:, 1] >= 0) & (u[:, 1] < H_PX)
        ok[ok] = grass[u[ok, 1], u[ok, 0]]
        res[c] = float((dt[u[ok, 1], u[ok, 0]] < tol).mean()) if ok.sum() > 30 else 0.0
    return res


def calibrate(ev, masks, L=None, W=None, n_refine=20, verbose=True, seed=0):
    """Primero con el montaje habitual de las lentes; si no sale OK, segundo intento flexible (zoom y giro propios)."""
    pool = []
    try:
        p, q = _calibrate(ev, masks, L, W, n_refine, verbose, seed, pool=pool)
        if verdict(p, q)[0] == 'OK':
            return p, q
    except SystemExit:
        p = q = None
    if not pool:
        raise SystemExit(NO_SOL)
    print('   segundo intento: lentes con zoom y giro propios', flush=True)
    r = calibrate_flex(ev, masks, pool, L, W, verbose)
    if r is not None and (q is None or r[1]['match_inner'] > q['match_inner'] + .08):
        return r
    if p is None:
        raise SystemExit(NO_SOL)
    return p, q


def calibrate_flex(ev, masks, pool, L=None, W=None, verbose=True, n_seeds=4):
    """pool: [(valor, p12)] del primer intento. Prueba varios zooms y anchos iniciales."""
    ridge = ridge_image(ev, masks)
    seeds = []
    for v, p in sorted(pool, key=lambda t: -t[0]):
        if all(np.abs((p[[3, 5, 6, 7]] - s[[3, 5, 6, 7]]) / [2, 1, 2, 2]).max() > 1 for s in seeds):
            seeds.append(p)
    best = None
    for i, s in enumerate(seeds[:n_seeds]):
        paso('segundo intento, lentes distintas', .9 + .1 * i / len(seeds[:n_seeds]))
        for da in (-.045, 0., .045):
            p, _ = refine(np.r_[s, da], masks, L, W, n_px=1000, tols=(40.0, 20.0, 8.0, 3.0))
            p, _ = polish(p, ridge, L, W, windows=(24, 16, 10, 6), w_out=.15)
            for q in (p, rescan_outer(p, ridge, L, W)):
                p2, inf = polish(q, ridge, L, W, windows=(8, 5, 3, 3))
                val = .65 * inf['match_inner'] + .35 * inf['match_outer'] - .05 * inf['rms_px']
                if not (85 < p2[6] < 115 and 44 < p2[7] < 78):
                    continue
                if best is None or val > best[2]:
                    best = (p2, inf, val)
                    if verbose:
                        print(f'   flexible L={p2[6]:.1f} W={p2[7]:.1f} zoom={100*p2[12]:+.1f}%  interior={inf["match_inner"]:.2f} exterior={inf["match_outer"]:.2f} rms={inf["rms_px"]:.2f}px val={val:.3f}', flush=True)
    if best is None:
        return None
    best[1]['flexible'] = True; best[1]['zoom_dif'] = float(best[0][12])
    return best[0], best[1]


NO_SOL = '[auto-homografía] no se encontró ninguna solución plausible: marca el campo a mano en la aplicación (calibrar_clics.py)'


def _calibrate(ev, masks, L=None, W=None, n_refine=20, verbose=True, seed=0, pool=None):
    paso('buscando dónde está la cámara', .35)
    el, sc = global_search(masks, L, W, verbose=verbose, seed=seed)
    seeds = []
    for e in el:                                      # semillas distintas entre sí
        if all(np.abs((e - s) / np.array([.02, .02, .01, 2, 2, 1, 2, 2])).max() > 0.7 for s in seeds):
            seeds.append(e)
    ridge = ridge_image(ev, masks)
    best, allc = None, []
    for i, s in enumerate(seeds[:n_refine]):
        paso('ajustando el campo a las líneas', .45 + .45 * i / len(seeds[:n_refine]))
        p, _ = refine(s, masks, L, W, n_px=1200)
        p, _ = polish(p, ridge, L, W, windows=(24, 16, 10, 6), w_out=0.15)      # manda lo interior
        cands = []
        for q in (p, rescan_outer(p, ridge, L, W)):
            p2, inf = polish(q, ridge, L, W, windows=(8, 5, 3, 3))
            cands.append((0.65 * inf['match_inner'] + 0.35 * inf['match_outer'] - 0.05 * inf['rms_px'], p2, inf))
        val, p2, inf = max(cands, key=lambda t: t[0])
        val -= 0.05 * max(0.0, np.degrees(np.abs(p2[8:11] - LENS_DR0)).max() - 1.0)       # giro de lente imposible
        if verbose:
            print(f'   candidato L={p2[6]:.1f} W={p2[7]:.1f} x={p2[3]:.1f} atrás={p2[4]:.1f} h={p2[5]:.1f}  interior={inf["match_inner"]:.2f} exterior={inf["match_outer"]:.2f} rms={inf["rms_px"]:.2f}px val={val:.3f}')
        if 85 < p2[6] < 115 and 44 < p2[7] < 78:
            allc.append((p2, inf, val))
            if pool is not None: pool.append((val, p2))
    if allc:
        # empates: barandillas y vallas corren paralelas a las bandas pero SIEMPRE por fuera -> gana el campo más estrecho
        top = max(c[2] for c in allc)
        near = [c for c in allc if c[2] > top - 0.05]
        wmin = min(c[0][7] for c in near)
        best = max((c for c in near if c[0][7] < wmin + 0.6), key=lambda c: c[2])
        best[1]['alternativas_W'] = sorted({round(float(c[0][7]), 0) for c in near})
    if best is None:
        raise SystemExit(NO_SOL)
    return best[0], best[1]


def verdict(p, q):
    """Semáforo: OK / REVISAR / MAL con sus motivos."""
    why = []
    flex = len(p) > 12
    adj = float(np.degrees(np.abs(p[8:11] - LENS_DR0)).max())
    if q['match_inner'] < .72: why.append(f'solo encuentra el {100*q["match_inner"]:.0f} % de las líneas interiores')
    if q['rms_px'] > 1.0: why.append(f'error de {q["rms_px"]:.1f} px sobre las líneas')
    if adj > (4.0 if flex else 1.5): why.append(f'giro entre lentes de {adj:.1f}° fuera de lo normal')
    if abs(p[11] - .99) > .03 or (flex and abs(p[12]) > .08): why.append('focal fuera de lo normal')
    if min(q['matched_A'], q['matched_B']) < .5: why.append('una de las cámaras tiene pocas líneas')
    if flex and not why:                       # más libertad = más riesgo: nunca OK sin que alguien mire el overlay
        return 'REVISAR', [f'lentes fuera de lo habitual (zoom A/B {100*p[12]:+.1f} %): mira que el dibujo caiga sobre TODAS las líneas']
    if len(why) == 0:
        return 'OK', ['varias bandas posibles (valla paralela): mira el overlay'] if len(q.get('alternativas_W', [])) > 1 else []
    return ('MAL' if len(why) > 1 or q['match_inner'] < .6 else 'REVISAR'), why


def overlay(img, p, cam, color=(0, 0, 255)):
    im = img.copy()
    xy = pts_xy(field_points(p[6], p[7], 0.25), p[6], p[7])
    for u in vg.project(make_P(p, cam), xy):
        if np.isfinite(u).all() and 0 <= u[0] < W_PX and 0 <= u[1] < H_PX:
            cv2.circle(im, (int(u[0]), int(u[1])), 1, color, -1)
    return im


MIN_OWN_S = 600          # una posición que dura menos no se calibra sola: se deduce de la principal


def field_to_img(H, L, W, img):
    """Dibujo del campo sobre la imagen, a partir de la homografía píxel -> metros."""
    im = img.copy()
    xy = pts_xy(field_points(L, W, 0.25), L, W)
    q = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(H).T
    s = np.sign((np.linalg.inv(H) @ np.r_[L / 2, W / 2, 1])[2])
    for u in q[q[:, 2] * s > 0]:
        u = u[:2] / u[2]
        if 0 <= u[0] < W_PX and 0 <= u[1] < H_PX:
            cv2.circle(im, (int(u[0]), int(u[1])), 1, (0, 0, 255), -1)
    return im


def save_positions(out, info, H_main, params, L, W, own=None):
    """auto_segments.json: una pareja de homografías por posición de cámara. Sin calibración propia, H = H_principal · (posición -> principal)."""
    own = own or {}
    pos = []
    for k, p in enumerate(info['positions']):
        if k == info['main']:
            H, pr, how = H_main, params, 'principal'
        elif k in own:
            (H, pr), how = own[k], 'propia'
        else:
            H, pr, how = {}, params, 'deducida'
            for c in 'AB':
                M = p['M'][c] if p['M'][c] is not None else np.eye(3)      # sin relación conocida: se deja la principal
                H[c] = H_main[c] @ M
                if p['M'][c] is None:
                    how = 'sin relación'
        pos.append({'Ha': (H['A'] / H['A'][2, 2]).tolist(), 'Hb': (H['B'] / H['B'][2, 2]).tolist(), 'params': pr, 'como': how,
                    'M': {c: (None if p['M'][c] is None else np.asarray(p['M'][c]).tolist()) for c in 'AB'},
                    'minutos': round(p['frames'] / info['fps'] / 60, 1)})
        if k != info['main']:
            for c in 'AB':
                cv2.imwrite(str(out / f'auto_overlay_pos{k + 1}_{c}.jpg'), field_to_img(H[c], L, W, p['img'][c]))
    json.dump({'fps': info['fps'], 'main': info['main'], 'runs': info['runs'], 'positions': pos},
              open(out / 'auto_segments.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    return pos


def evidence_of(video, info, k, n, path):
    ev = line_evidence(video, n=n, times=camera_motion.sample_times(info, k, n))
    if path:
        np.savez_compressed(path, **{f'{q}{c}': v for c in 'AB' for q, v in zip('EGM', ev[c])})
    return ev


def main():
    global FASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config'); ap.add_argument('--video'); ap.add_argument('--out')
    ap.add_argument('--length', type=float); ap.add_argument('--width', type=float)
    ap.add_argument('--t0', type=float, help='minuto inicial'); ap.add_argument('--t1', type=float)
    ap.add_argument('--n', type=int, default=40)
    ap.add_argument('--evidence', help='npz de evidencia ya calculada')
    a = ap.parse_args()
    if a.config:
        import yaml
        cfg = yaml.safe_load(open(a.config, encoding='utf-8'))
        a.video = a.video or cfg['video_pan']; a.out = a.out or f'outputs/{cfg["name"]}/setup'
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    evp = Path(a.evidence) if a.evidence else out / 'auto_lines.npz'
    for f in [out / 'auto_segments.json', *out.glob('auto_overlay_pos*.jpg')]:
        f.unlink(missing_ok=True)
    info = None
    if not a.evidence and a.t0 is None and a.t1 is None:          # sin tramo pedido a mano: ¿se ha movido la cámara?
        print('Revisando si la cámara se ha movido…', flush=True)
        if torch.cuda.is_available():
            import fast_preprocess
            fast_preprocess.install(core, 'cuda')
        TRAMO[:] = 0, 40
        info = camera_motion.analyze(a.video, avance=lambda x: paso('revisando si la cámara se movió', x))
        if len(info['positions']) == 1:
            info = None
    n_cal = 1 + sum(1 for k, x in enumerate(info['positions']) if k != info['main'] and x['frames'] / info['fps'] >= MIN_OWN_S) if info else 1
    ini = TRAMO[0] + TRAMO[1] if VISTO[0] else 0
    TRAMO[:] = ini, (100 - ini) / n_cal
    if info:                                                      # la referencia sale solo de la posición que más dura
        ev = evidence_of(a.video, info, info['main'], a.n, evp)
    elif evp.exists():
        z = np.load(evp); ev = {c: (z[f'E{c}'].astype(np.float32), z[f'G{c}'], z[f'M{c}']) for c in 'AB'}
    else:
        ev = line_evidence(a.video, a.t0 and a.t0 * 60, a.t1 and a.t1 * 60, a.n)
        np.savez_compressed(evp, **{f'{k}{c}': v for c in 'AB' for k, v in zip('EGM', ev[c])})
    masks = build_masks(ev)
    p, q = calibrate(ev, masks, a.length, a.width)
    H_main = {}
    for c in 'AB':
        H = np.linalg.inv(make_P(p, c)[:, [0, 1, 3]]); H_main[c] = H / H[2, 2]; np.save(out / f'auto_H_cam{c}.npy', H_main[c])
        cv2.imwrite(str(out / f'auto_overlay_{c}.jpg'), overlay(ev[c][2], p, c))
        cv2.imwrite(str(out / f'auto_lines_{c}.png'), masks[c][0].astype(np.uint8) * 255)
    vd, why = verdict(p, q)
    if info:
        own = {}
        for k, ps in enumerate(info['positions']):
            if k == info['main'] or ps['frames'] / info['fps'] < MIN_OWN_S:
                continue
            FASE = f'Cámara movida, posición {k + 1}'
            TRAMO[:] = TRAMO[0] + TRAMO[1], TRAMO[1]
            print(f'Calibrando la posición {k + 1} de la cámara…', flush=True)
            try:                                                   # mismo campo: largo y ancho ya fijados
                ev2 = evidence_of(a.video, info, k, a.n, None)
                p2, q2 = calibrate(ev2, build_masks(ev2), float(p[6]), float(p[7]))
                if verdict(p2, q2)[0] == 'OK':
                    Hk = {c: np.linalg.inv(make_P(p2, c)[:, [0, 1, 3]]) for c in 'AB'}
                    own[k] = (Hk, p2.tolist())
            except SystemExit:
                pass
        pos = save_positions(out, info, H_main, p.tolist(), float(p[6]), float(p[7]), own)
        print(f'[cámara] calibración por posición: ' + ', '.join(f'{i + 1} {x["como"]} ({x["minutos"]} min)' for i, x in enumerate(pos)))
        dudosas = [str(i + 1) for i, x in enumerate(pos) if x['como'] in ('deducida', 'sin relación') and x['minutos'] >= 10]
        if dudosas and vd != 'MAL':
            vd, why = 'REVISAR', why + [f'la cámara se movió: mira el dibujo de la posición {", ".join(dudosas)}']
    rep = {'verdict': vd, 'motivos': why, 'length': round(p[6], 2), 'width': round(p[7], 2), 'camera_x': round(p[3], 2), 'camera_back': round(p[4], 2),
           'camera_height': round(p[5], 2), 'rot_deg': np.degrees(p[:3]).round(2).tolist(),
           'lens_adj_deg': np.degrees(p[8:11]).round(2).tolist(), 'focal_scale': round(p[11], 4),
           **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in q.items()}, 'params': p.tolist()}
    json.dump(rep, open(out / 'auto_homography.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != 'params'}, indent=1))


if __name__ == '__main__':
    main()
