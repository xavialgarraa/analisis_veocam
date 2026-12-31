"""
match_track.py — FASE 2: de detecciones en píxeles a jugadores con equipo e identidad. Solo CPU, minutos.

  1. metros         homografía + incertidumbre de cada detección (un píxel lejos vale más metros que uno cerca)
  2. fusión A/B     el mismo jugador visto por las dos cámaras -> una detección, ponderada por precisión.
                    Dentro de una cámara no se funde por distancia: dos rivales pegados siguen siendo dos.
  3. tramos         seguimiento corto y conservador (posición + velocidad + ropa)
  4. equipos        colores APRENDIDOS del propio partido a partir de `kits:` (nombres de color) o del PKL; se decide por tramo
  5. enlace         une tramos del mismo equipo separados por huecos (oclusiones, detecciones perdidas)
  6. limpieza       suavizado, huecos cortos interpolados, 1 árbitro central, como mucho 10 jugadores de campo por equipo

Salida: records.pkl con el formato de siempre, una fila por jugador y fotograma ANALIZADO (10 por segundo).
"""
import json
import pickle
import time
from pathlib import Path

import camera_motion
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

CLS = ['player_home', 'player_away', 'referee', 'gk_home', 'gk_away']
KIT_KEYS = {'home': 0, 'away': 1, 'referee': 2, 'gk_home': 3, 'gk_away': 4}
# nombre de color -> casillas de la firma (0-11 tonos de 30° empezando en rojo; 12 negro, 13 gris, 14 blanco)
COLOR_BINS = {
    'rojo': [0, 11], 'granate': [0, 11], 'naranja': [1], 'amarillo': [2], 'amarillo_neon': [2, 3], 'lima': [3], 'verde': [4, 5],
    'turquesa': [6], 'celeste': [7], 'azul': [7, 8], 'azul_marino': [7, 8, 12], 'lila': [9], 'morado': [9], 'rosa': [10, 11],
    'negro': [12], 'gris': [13], 'blanco': [14]}


# ───────────────────────── 1. metros ─────────────────────────
def to_field(H, uv):
    q = H @ np.c_[uv, np.ones(len(uv))].T
    return (q[:2] / q[2]).T


def load_part(path, HS, L, W, conf_min=0.30, margin=0.7):
    """HS: camera_motion.Homographies (la calibración puede cambiar si la cámara se movió)."""
    z = np.load(path)
    foot = np.c_[(z['p_box'][:, 0] + z['p_box'][:, 2]) / 2, z['p_box'][:, 3]].astype(float)
    xy = np.full((len(foot), 2), np.nan); sig = np.full(len(foot), np.nan)
    if len(foot):
        xy = HS.to_field(z['p_frame'], z['p_cam'], foot)
        d = HS.to_field(z['p_frame'], z['p_cam'], foot + [0, 2.0]) - xy   # error típico al situar los pies: ~2 px en vertical
        sig = np.hypot(d[:, 0], d[:, 1])
    ok = (z['p_conf'] >= conf_min) & np.isfinite(xy).all(1)
    ok &= (xy[:, 0] > -margin) & (xy[:, 0] < L + margin) & (xy[:, 1] > -margin) & (xy[:, 1] < W + margin)
    i = np.flatnonzero(ok)
    D = dict(frame=z['p_frame'][i], cam=z['p_cam'][i], box=z['p_box'][i], conf=z['p_conf'][i], kit=z['p_kit'][i].astype(np.float32),
             lab=z['p_lab'][i], xy=xy[i], sig=np.clip(sig[i], .08, 2.5), src=i)
    ball = dict(frame=z['b_frame'], cam=z['b_cam'], xy=z['b_xy'].astype(float), conf=z['b_conf'])
    return D, ball, z['frames']


def hell(a, b):
    """distancia de Hellinger media camiseta/pantalón (camiseta pesa el triple). a (..,30), b (..,30)"""
    sa, sb = np.sqrt(np.clip(a, 0, None)), np.sqrt(np.clip(b, 0, None))
    d2 = (sa - sb) ** 2
    return .75 * np.sqrt(d2[..., :15].sum(-1) / 2) + .25 * np.sqrt(d2[..., 15:].sum(-1) / 2)


# ───────────────────────── 2. fusión ─────────────────────────
def _seam_pairs(D, frames, dmax=2.6, kmax=.45):
    """Misma persona vista por A y por B (vecinos mutuos, ropa parecida). Devuelve índices (A, B)."""
    o = np.argsort(D['frame'], kind='stable'); fr = D['frame'][o]
    st = np.searchsorted(fr, frames, 'left'); en = np.searchsorted(fr, frames, 'right'); P = []
    for a, b in zip(st, en):
        i = o[a:b]; A, B = i[D['cam'][i] == 0], i[D['cam'][i] == 1]
        if len(A) and len(B):
            d = np.linalg.norm(D['xy'][A][:, None] - D['xy'][B][None], axis=2)
            u = np.arange(len(A)); v = d.argmin(1)
            m = (d.argmin(0)[v] == u) & (d[u, v] < dmax)
            P += [(A[x], B[y]) for x, y in zip(u[m], v[m])]
    P = np.array(P, int).reshape(-1, 2)
    return P[hell(D['kit'][P[:, 0]], D['kit'][P[:, 1]]) < kmax] if len(P) else P


def seam_offset(Ds, frs, W, n=6000, nb=8, min_pairs=300):
    """Desajuste sistemático A-B en la franja que ven las dos cámaras, en función de y.
    Se mide con la propia gente del partido; None si hay pocos datos."""
    R = []; rng = np.random.default_rng(0)
    for D, fr in zip(Ds, frs):
        P = _seam_pairs(D, np.sort(rng.choice(fr, min(n, len(fr)), replace=False)))
        if len(P):
            a, b = D['xy'][P[:, 0]], D['xy'][P[:, 1]]; R.append(np.c_[(a + b) / 2, a - b])
    R = np.concatenate(R) if R else np.zeros((0, 4))
    if len(R) < min_pairs:
        return None
    z = np.clip((R[:, 1] / W * nb).astype(int), 0, nb - 1)
    q = [(np.median(R[z == k, 1]), *np.median(R[z == k, 2:4], 0)) for k in range(nb) if (z == k).sum() >= 25]
    if len(q) < 3:
        return None
    q = np.array(q)
    return dict(y=q[:, 0], d=q[:, 1:], x=np.percentile(R[:, 0], [1, 99]), n=len(R))


def seam_apply(D, s, fade=15.):
    """Reparte el desajuste a medias entre las dos cámaras; se apaga a `fade` m de la franja."""
    x, y = D['xy'].T
    d = np.c_[np.interp(y, s['y'], s['d'][:, 0]), np.interp(y, s['y'], s['d'][:, 1])]
    wa = np.clip((x - s['x'][0] + fade) / fade, 0, 1); wb = np.clip((s['x'][1] + fade - x) / fade, 0, 1)
    w = np.where(D['cam'] == 0, -.5 * wa, .5 * wb)
    return {**D, 'xy': D['xy'] + d * w[:, None]}


def fuse(D, frames):
    """Una fila por persona y fotograma. Devuelve dict de arrays ordenado por fotograma + offsets."""
    order = np.argsort(D['frame'], kind='stable')
    D = {k: v[order] for k, v in D.items()}
    fr = D['frame']
    st = np.searchsorted(fr, frames, 'left'); en = np.searchsorted(fr, frames, 'right')
    keep = np.ones(len(fr), bool); cam = D['cam'].astype(np.int8).copy()       # 0 A, 1 B, 2 AB
    xy, sg, kit, conf = D['xy'].copy(), D['sig'].copy(), D['kit'].copy(), D['conf'].copy()
    for a, b in zip(st, en):
        if b - a < 2:
            continue
        i = np.arange(a, b)
        # a) duplicado en la misma cámara: caja casi contenida en otra y misma posición en el campo
        bx = D['box'][i]; ar = (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])
        iw = np.minimum(bx[:, None, 2], bx[None, :, 2]) - np.maximum(bx[:, None, 0], bx[None, :, 0])
        ih = np.minimum(bx[:, None, 3], bx[None, :, 3]) - np.maximum(bx[:, None, 1], bx[None, :, 1])
        inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
        cont = inter / np.minimum(ar[:, None], ar[None])
        iou = inter / (ar[:, None] + ar[None] - inter)
        dist = np.linalg.norm(xy[i][:, None] - xy[i][None], axis=2)
        dup = (cam[i][:, None] == cam[i][None]) & (((cont > .8) & (dist < 1.2)) | (iou > .6))
        for u, v in zip(*np.nonzero(np.triu(dup, 1))):
            if keep[i[u]] and keep[i[v]]:
                keep[i[v] if conf[i[u]] >= conf[i[v]] else i[u]] = False
        # b) misma persona en A y en B
        A, B = i[(cam[i] == 0) & keep[i]], i[(cam[i] == 1) & keep[i]]
        if len(A) and len(B):
            d = np.linalg.norm(xy[A][:, None] - xy[B][None], axis=2)
            lim = np.clip(1.0 + 1.5 * np.hypot(sg[A][:, None], sg[B][None]), 1.2, 2.6)
            C = d / lim + .6 * hell(kit[A][:, None], kit[B][None])
            C[d > lim] = 1e3
            for u, v in zip(*linear_sum_assignment(C)):
                if C[u, v] < 1e2:
                    p, q = A[u], B[v]
                    wp, wq = 1 / sg[p] ** 2, 1 / sg[q] ** 2
                    xy[p] = (xy[p] * wp + xy[q] * wq) / (wp + wq); sg[p] = 1 / np.sqrt(wp + wq)
                    kit[p] = (kit[p] + kit[q]) / 2; conf[p] = max(conf[p], conf[q]); cam[p] = 2; keep[q] = False
    k = np.flatnonzero(keep)
    F = dict(frame=fr[k], xy=xy[k], sig=sg[k], kit=kit[k], conf=conf[k], cam=cam[k], lab=D['lab'][k], src=D['src'][k])
    return F


# ───────────────────────── 3. tramos ─────────────────────────
def tracklets(F, frames, fps, max_lost_s=1.0, high=0.45):
    """Seguimiento conservador (alfa-beta + húngaro). Devuelve id de tramo por fila (-1 = descartada)."""
    st = np.searchsorted(F['frame'], frames, 'left'); en = np.searchsorted(F['frame'], frames, 'right')
    tid = np.full(len(F['frame']), -1, np.int64)
    T = {'id': np.zeros(0, int), 'p': np.zeros((0, 2)), 'v': np.zeros((0, 2)), 'k': np.zeros((0, 30), np.float32), 't': np.zeros(0),
         'n': np.zeros(0, int), 's': np.zeros(0)}
    nxt, prev_t = 0, None
    for f, a, b in zip(frames, st, en):
        t = f / fps
        if prev_t is not None and t - prev_t > 5:                    # descanso / corte
            T = {k: v[:0] for k, v in T.items()}
        prev_t = t
        live = t - T['t'] <= max_lost_s
        T = {k: v[live] for k, v in T.items()}
        i = np.arange(a, b); nT = len(T['id']); used = np.zeros(len(i), bool)
        if nT and len(i):
            dt = (t - T['t'])[:, None]
            pred = T['p'] + T['v'] * np.minimum(dt, .5)
            d = np.linalg.norm(pred[:, None] - F['xy'][i][None], axis=2)
            gate = .7 + 1.6 * np.hypot(F['sig'][i][None], T['s'][:, None]) + np.where(T['n'][:, None] < 4, 7.0, 4.0) * dt
            h = hell(T['k'][:, None], F['kit'][i][None])
            C = d / gate + 1.2 * h
            C[(d > gate) | (h > .75)] = 1e3
            C += np.where(F['conf'][i][None] < high, .35, 0)
            for u, v in zip(*linear_sum_assignment(C)):
                if C[u, v] >= 1e2:
                    continue
                r = i[v]; used[v] = True; DT = max(t - T['t'][u], 1e-3)
                res = F['xy'][r] - (T['p'][u] + T['v'][u] * DT)
                al = np.clip(.75 - .25 * F['sig'][r], .3, .7); be = al * al / (2 - al)
                T['p'][u] = T['p'][u] + T['v'][u] * DT + al * res
                T['v'][u] = T['v'][u] + np.clip(be * res / DT, -3, 3)
                sp = np.linalg.norm(T['v'][u])
                if sp > 9.5: T['v'][u] *= 9.5 / sp
                T['k'][u] = .85 * T['k'][u] + .15 * F['kit'][r]; T['t'][u] = t; T['n'][u] += 1; T['s'][u] = F['sig'][r]
                tid[r] = T['id'][u]
        new = i[~used & (F['conf'][i] >= high)] if len(i) else i
        if len(new):
            ids = np.arange(nxt, nxt + len(new)); nxt += len(new); tid[new] = ids
            z = len(new)
            T = {'id': np.r_[T['id'], ids], 'p': np.r_[T['p'], F['xy'][new]], 'v': np.r_[T['v'], np.zeros((z, 2))],
                 'k': np.r_[T['k'], F['kit'][new]], 't': np.r_[T['t'], np.full(z, t)], 'n': np.r_[T['n'], np.ones(z, int)],
                 's': np.r_[T['s'], F['sig'][new]]}
    return tid


# ───────────────────────── 3b. porteros ─────────────────────────
def goalkeeper_path(F, rows, frames, fps, low, L, W, reach=38.0, seed=0, ban=None, extra=None):
    """Portero de UNA portería en UNA parte: aprende su ropa (último hombre, aislado, junto a la portería) y busca por
    programación dinámica la trayectoria más probable entre todas las detecciones de su zona, también las débiles.
    Devuelve índices de fila (uno por fotograma como mucho)."""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    x = F['xy'][rows, 0] if low else L - F['xy'][rows, 0]
    dy = np.abs(F['xy'][rows, 1] - W / 2)
    fr = F['frame'][rows]
    # último hombre y distancia al siguiente
    o = np.lexsort((x, fr)); r, fo, xo = rows[o], fr[o], x[o]
    first = np.r_[True, fo[1:] != fo[:-1]]
    gap = np.r_[np.where(fo[1:] == fo[:-1], xo[1:] - xo[:-1], 99), 99]
    seedpos = first & (gap > 8) & (xo < 17) & (dy[o] < 12)
    extra = np.zeros((0, 30), np.float32) if extra is None else extra[:, :30]
    if seedpos.sum() < 100 and len(extra) < 50:
        return np.zeros(0, int), {'semillas': int(seedpos.sum())}
    X = np.sqrt(np.clip(F['kit'], 0, None))
    pos = r[seedpos]; neg = r[(xo > 25) | (~first & (gap < 3) & (xo > 4))]
    pos = rng.choice(pos, min(len(pos), 5000), replace=False); neg = rng.choice(neg, min(len(neg), 15000), replace=False)
    clf = LogisticRegression(C=1.0, max_iter=300, class_weight='balanced').fit(np.r_[X[pos], extra, X[neg]], np.r_[np.ones(len(pos) + len(extra)), np.zeros(len(neg))])
    z = (xo < reach) & (dy[o] < 26)
    if ban is not None: z &= ~ban[r]
    c, f, xx = r[z], fo[z], xo[z]
    g = .28 * np.clip(clf.decision_function(X[c]), -4, 4) + .25 - .045 * np.maximum(xx - 16, 0) - .03 * np.maximum(dy[o][z] - 12, 0)
    g += np.where(first[z], .35, 0) + .3 * (np.minimum(F['conf'][c], .7) - .4)
    # las 4 mejores por fotograma
    q = np.lexsort((-g, f)); rk = np.arange(len(q)) - np.flatnonzero(np.r_[True, f[q][1:] != f[q][:-1]])[np.cumsum(np.r_[True, f[q][1:] != f[q][:-1]]) - 1]
    q = np.sort(q[rk < 4]); c, f, g = c[q], f[q], g[q]
    P, n = F['xy'][c], len(c)
    best = np.empty(n); prev = np.full(n, -1); lo = 0; far_b, far_i = 0.0, -1
    for i in range(n):
        while f[i] - f[lo] > 3 * fps:                              # hueco largo: se permite reaparecer pagando un coste
            if best[lo] > far_b: far_b, far_i = best[lo], lo
            lo += 1
        b, p = (far_b - 3.0, far_i) if far_b > 3.0 else (0.0, -1)
        j = np.arange(lo, i); j = j[f[j] < f[i]]
        if len(j):
            dt = (f[i] - f[j]) / fps
            d = np.hypot(P[i, 0] - P[j, 0], P[i, 1] - P[j, 1])
            sc = best[j] - .10 * np.maximum(d - .4, 0) - .3 * (dt - .1)
            sc[d > 1.5 + 8.5 * dt] = -1e9
            k = sc.argmax()
            if sc[k] > b: b, p = sc[k], j[k]
        best[i] = b + g[i]; prev[i] = p
    path = []; i = int(best.argmax())
    while i >= 0:
        path.append(i); i = prev[i]
    path = np.array(path[::-1])
    return c[path], {'semillas': int(seedpos.sum()), 'cobertura_pct': round(100 * len(path) / len(frames), 1)}


def goalkeeper_safe(F, rows, frames, fps, low, L, W, tid, min_frac=.6, rounds=6, extra=None):
    """Como `goalkeeper_path`, pero el portero no puede "saltar" a un jugador que ya se seguía aparte.
    Si no se ve al portero, el camino óptimo tiende a coger al defensa más cercano. Se nota porque el tramo de ese jugador
    existe también antes o después sin ser portero: esos tramos se vetan y se repite la búsqueda. Al final se recuperan los
    puntos vetados del primer camino cuya ropa es la del portero (tramos que mezclaban al portero con otro jugador)."""
    ban = np.zeros(len(F['frame']), bool); n = np.bincount(tid[tid >= 0]); veto = []; r0 = None
    for _ in range(rounds):
        r, inf = goalkeeper_path(F, rows, frames, fps, low, L, W, ban=ban, extra=extra)
        if not len(r): return r, inf
        if r0 is None: r0 = r
        t = tid[r]; u, c = np.unique(t[t >= 0], return_counts=True)
        bad = u[c < min_frac * n[u]]
        if not len(bad): break
        ban |= np.isin(tid, bad); veto += list(bad)
    r = r[~ban[r]]; back = []
    if len(r) and len(veto):
        ref = F['kit'][r].mean(0); inp = np.zeros(len(tid), bool); inp[r0] = True
        for k in np.unique(tid[r0[ban[r0]]]):
            m = np.flatnonzero(tid == k); i, o = m[inp[m]], m[~inp[m]]
            if hell(F['kit'][i].mean(0), ref) < hell(F['kit'][i].mean(0), F['kit'][o].mean(0)): back.append(i)
        if back:
            back = np.concatenate(back); back = back[~np.isin(F['frame'][back], F['frame'][r])]
            r = np.r_[r, back]; r = r[np.argsort(F['frame'][r], kind='stable')]
    inf.update(tramos_vetados=len(veto), cobertura_pct=round(100 * len(r) / len(frames), 1))
    return r, inf


# ───────────────────────── 4. equipos ─────────────────────────
def parse_kits(kits, protos=None):
    """`kits: {home: azul, away: [rojo, blanco], ...}` -> casillas de color por clase."""
    out = {}
    for k, c in KIT_KEYS.items():
        v = (kits or {}).get(k)
        if v is None:
            continue
        # "camiseta/pantalón": solo manda la camiseta para sembrar; el pantalón lo aprende el modelo
        names = v if isinstance(v, list) else [v]
        b = set()
        for n in names:
            n = str(n).split('/')[0].strip().lower().replace(' ', '_').replace('ó', 'o')
            if n not in COLOR_BINS:
                raise SystemExit(f'[kits] color desconocido "{n}". Usa: {", ".join(COLOR_BINS)}')
            b |= set(COLOR_BINS[n])
        out[c] = sorted(b)
    if 0 not in out or 1 not in out:
        raise SystemExit('[kits] indica al menos los colores de camiseta de los dos equipos en el YAML: kits: {home: azul, away: rojo}')
    return out


def _exclusive_ref(sel, ev, f0, f1):
    """De los tramos `sel`, los que pueden ser EL árbitro central (solo hay uno a la vez), empezando por el de más evidencia."""
    acc, ok = [], []
    for i in sel[np.argsort(-ev[sel])]:
        a, b = f0[i], f1[i]
        if sum(max(0, min(b, y) - max(a, x)) for x, y in acc) <= .25 * max(b - a, 1):
            acc.append((a, b)); ok.append(i)
    return np.array(ok, int)


def _composition(TL, w, inside, use_ref, lim=3.0):
    """Desplazamiento por clase para que en promedio salgan 10 + 10 jugadores y 1 árbitro central: es lo único seguro cuando
    la luz cambia los colores. Está acotado (`lim`), así que una expulsión o una detección floja no fuerzan cambios de equipo claros."""
    cl = [0, 1] + ([2] if use_ref else [])
    t = np.array([10, 10, 1.])[:len(cl)]; t /= t.sum()
    g = inside & (TL.argmax(1) < 3); A, ww = TL[g][:, cl], w[g]
    b = np.zeros(len(cl)); out = np.zeros(5)
    if ww.sum() > 0:
        for _ in range(60):
            P = A + b; P = np.exp(P - P.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
            b = b + .5 * np.log(t / np.maximum((P * ww[:, None]).sum(0) / ww.sum(), 1e-4))
            b = np.clip(b - b[:2].mean(), -lim, lim)
    out[cl] = b
    return out


def team_model(F, tid, bins, L, W, verbose=True, iters=6, seed=0, min_n=15, prior=None):
    """Aprende el aspecto de cada clase en ESTE partido. Los nombres de color solo ponen las semillas; después se autoentrena, primero
    con todo el partido y luego cada parte con su propia luz, sabiendo que hay 10 + 10 jugadores y un árbitro.
    Con `prior` (N,6; roles.proba) las semillas salen de las personas señaladas en la aplicación y no de los nombres de color.
    Devuelve logp (N,5) por detección, diagnóstico y un clasificador por parte."""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    ok = tid >= 0; to = tid[ok]; n_t = tid.max() + 1
    cnt = np.bincount(to, minlength=n_t).astype(float); c1 = np.maximum(cnt, 1)
    mean = lambda v: np.bincount(to, v[ok], n_t) / c1
    M = np.stack([mean(F['kit'][:, j]) for j in range(15)], 1); sh = M / np.maximum(M.sum(1, keepdims=True), 1e-6)
    mx, my, part = mean(F['xy'][:, 0]), mean(F['xy'][:, 1]), np.rint(mean(F['part'])).astype(int)
    f0, f1 = np.full(n_t, 2 ** 60), np.zeros(n_t, np.int64)
    np.minimum.at(f0, to, F['frame'][ok]); np.maximum.at(f1, to, F['frame'][ok])
    classes = sorted(bins) if prior is None else [c for c in range(5) if prior[:, c].any()]
    # un color de portero igual al de un equipo no sirve para clasificar jugadores de campo: junto a la portería convertiría
    # a los de ese equipo en «portero» del otro (los porteros ya se identifican aparte, por su trayectoria)
    kit_field = set(bins.get(0, [])) | set(bins.get(1, []))
    ambiguas = [c for c in (3, 4) if set(bins.get(c, [])) & kit_field]
    classes = [c for c in classes if c not in ambiguas]
    parts = np.unique(F['part'])
    long, inside, near_goal = cnt >= min_n, (my > LINESMAN) & (my < W - LINESMAN), (mx < 19.5) | (mx > L - 19.5)
    S = np.zeros((n_t, 5))
    lab = np.full(n_t, -1)
    if prior is not None:                                        # semillas: tramos que visten como lo señalado
        P = np.stack([mean(prior[:, c]) for c in range(6)], 1); S = P[:, :5]
        for c in classes:
            lab[long & (P.argmax(1) == c) & (P[:, c] > .6) & (near_goal if c in (3, 4) else True)] = c
    for c in classes if prior is None else []:
        S[:, c] = sh[:, bins[c]].sum(1)
    for c in classes if prior is None else []:                   # semillas: tramos en los que ese color domina con claridad
        excl = np.zeros(n_t)
        for o in classes:
            only = [b for b in bins[o] if b not in bins[c]] if o != c else []
            if only: excl = np.maximum(excl, sh[:, only].sum(1))
        good = long & (S[:, c] > .5) & (S[:, c] > excl + .25)
        if c in (3, 4):
            good &= near_goal                                    # un portero se aprende junto a su portería
        lab[good & (lab < 0)] = c
    X = np.sqrt(np.clip(F['kit'], 0, None))
    X = np.c_[X, F['lab'][:, 0:1] / 255, (F['lab'][:, 1:] - 128) / 60].astype(np.float32)
    by_part = lambda: {CLS[c]: [int(((lab == c) & (part == p)).sum()) for p in parts] for c in classes}
    info = {'semillas_tramos': by_part()}

    def one_ref(ev):
        for p in parts if 2 in classes and min_n > 1 else []:         # con detecciones sueltas (repaso previo) no hay tramos que solapar
            r = np.flatnonzero((lab == 2) & inside & (part == p))
            lab[np.setdiff1d(r, _exclusive_ref(r, ev, f0, f1))] = -1

    def fit(rows):
        rl = np.where(ok[rows], lab[np.maximum(tid[rows], 0)], -1); idx = []
        for c in classes:
            r = rows[rl == c]
            if len(r) >= 40:
                idx.append(rng.choice(r, min(len(r), 8000 if c < 2 else 4000), replace=False))
        if len(idx) < 2:
            return None
        idx = np.concatenate(idx)
        return LogisticRegression(C=3.0, max_iter=400, class_weight='balanced').fit(X[idx], lab[tid[idx]])

    one_ref(S[:, 2] * np.minimum(cnt, 300))
    logp = np.full((len(tid), 5), -8.0); off = {}
    for it in range(iters):
        joint = fit(np.arange(len(tid)))
        if joint is None or not {0, 1} <= set(joint.classes_):
            raise SystemExit('[equipos] no hay suficientes jugadores con los colores de `kits:`; revísalos (mira setup/kits.png)')
        logp[:] = -8.0; models = []
        for p in parts:
            rows = np.flatnonzero(F['part'] == p); clf = joint
            if it >= 2:                                          # ya hay etiquetas de esta parte: se aprende con su luz
                own = fit(rows)
                if own is not None and set(joint.classes_) <= set(own.classes_): clf = own
            logp[np.ix_(rows, clf.classes_)] = np.clip(clf.predict_log_proba(X[rows]), -8, 0); models.append(clf)
        # decisión por tramo (evidencia media: los fotogramas consecutivos no son independientes)
        TL = np.stack([mean(logp[:, c]) for c in range(5)], 1)
        TL[~near_goal, 3:] = -20
        for p in parts:
            m = (part == p) & long
            b = _composition(TL[m], cnt[m], inside[m], 2 in classes)
            TL[part == p] += b; logp[F['part'] == p] += b; off[f'{p+1}T'] = b[:3].round(2).tolist()
        TL[:, ambiguas] = -20; logp[:, ambiguas] = -20
        o = np.sort(TL, 1)
        lab = np.where(long & (o[:, -1] - o[:, -2] > (1.2 if it < 2 else .8)), TL.argmax(1), -1)
        one_ref((TL[:, 2] - TL[:, :2].max(1)) * np.minimum(cnt, 300))
    rl = np.where(ok, lab[np.maximum(tid, 0)], -1); m = rl >= 0
    info['acuerdo_deteccion_tramo_pct'] = round(100 * float((logp[m].argmax(1) == rl[m]).mean()), 1)
    info['tramos_por_clase'] = by_part(); info['ajuste_composicion'] = off
    if verbose:
        print('[equipos]', json.dumps(info, ensure_ascii=False))
    return logp, info, models


def split_by_team(tid, logp, frame, xy, L, change=9.0):
    """Viterbi por tramo entre clases: si un tramo salta de un jugador a un rival, se parte en dos."""
    order = np.lexsort((frame, tid)); order = order[tid[order] >= 0]
    t = tid[order]
    bounds = np.flatnonzero(np.r_[True, t[1:] != t[:-1], True])
    new = np.full(len(tid), -1, np.int64); cls = np.full(len(tid), -1, np.int8); nid = 0; nsplit = 0
    w = .35                                                    # correlación temporal: cada detección aporta 1/3
    for a, b in zip(bounds[:-1], bounds[1:]):
        r = order[a:b]
        E = logp[r] * w
        far = (xy[r, 0] > 25) & (xy[r, 0] < L - 25)
        E[far, 3:] -= 3.0
        n = len(r)
        cost = E[0].copy(); back = np.zeros((n, 5), np.int8)
        for i in range(1, n):
            j = int(cost.argmax()); jump = cost[j] - change
            sw = jump > cost
            back[i] = np.where(sw, j, np.arange(5)); cost = np.where(sw, jump, cost) + E[i]
        s = np.empty(n, np.int8); s[-1] = cost.argmax()
        for i in range(n - 1, 0, -1):
            s[i - 1] = back[i, s[i]]
        cut = np.r_[True, s[1:] != s[:-1]]
        nsplit += int(cut.sum() - 1)
        new[r] = nid + np.cumsum(cut) - 1; nid += int(cut.sum()); cls[r] = s
    return new, cls, nsplit


def track_table(tid, cls, F, logp, fps):
    ok = np.flatnonzero(tid >= 0)
    o = ok[np.lexsort((F['frame'][ok], tid[ok]))]
    t = tid[o]; b = np.flatnonzero(np.r_[True, t[1:] != t[:-1]]); e = np.r_[b[1:], len(t)] - 1
    n = e - b + 1
    T = pd.DataFrame({'tid': t[b], 'cls': cls[o[b]], 'n': n, 'f0': F['frame'][o[b]], 'f1': F['frame'][o[e]],
                      'x0': F['xy'][o[b], 0], 'y0': F['xy'][o[b], 1], 'x1': F['xy'][o[e], 0], 'y1': F['xy'][o[e], 1]})
    k = np.minimum(b + 5, e); T['vx0'], T['vy0'] = _vel(F, o[b], o[k], fps)
    k = np.maximum(e - 5, b); T['vx1'], T['vy1'] = _vel(F, o[k], o[e], fps)
    cs = np.cumsum(np.r_[np.zeros((1, 5)), logp[o]], 0)
    LP = (cs[e + 1] - cs[b]) / n[:, None]
    for c in range(5):
        T[f'lp{c}'] = LP[:, c]
    cy = np.cumsum(np.r_[0., F['xy'][o, 1]]); T['ym'] = (cy[e + 1] - cy[b]) / n
    ck = np.cumsum(np.r_[np.zeros((1, 30)), F['kit'][o]], 0)
    return T, (ck[e + 1] - ck[b]) / n[:, None]


def _vel(F, i, j, fps):
    dt = (F['frame'][j] - F['frame'][i]) / fps
    v = (F['xy'][j] - F['xy'][i]) / np.maximum(dt, .1)[:, None]
    s = np.maximum(np.linalg.norm(v, axis=1) / 7.0, 1.0)
    v = v / s[:, None]; v[dt < .15] = 0
    return v[:, 0], v[:, 1]


LINESMAN = 3.5             # m: árbitros cuya posición media está así de cerca de la banda son asistentes


def one_referee(T, W, verbose=True, fill_margin=1.5):
    """Un árbitro central a la vez: los tramos 'árbitro' que se solapan con otro con más evidencia pasan a su 2.ª clase."""
    inside = T.ym.between(LINESMAN, W - LINESMAN).values          # posición media: un asistente que pisa el campo no es el central
    ev = ((T.lp2 - T[['lp0', 'lp1']].max(axis=1)) * np.minimum(T.n, 300)).values
    r = np.flatnonzero((T.cls.values == 2) & inside); r = r[np.argsort(-ev[r])]
    acc = []; ch = 0
    cl = T.cls.values.copy()
    for i in r:
        a, b = T.f0.values[i], T.f1.values[i]
        ov = sum(max(0, min(b, y) - max(a, x)) for x, y in acc)
        if ov > .25 * max(b - a, 1):
            cl[i] = int(np.argmax([T.lp0.values[i], T.lp1.values[i]])); ch += 1
        else:
            acc.append((a, b))
    # siempre hay un árbitro: en los huecos se acepta al mejor candidato aunque su color no gane por poco (cambio de luz)
    fill = 0; n0 = T.n.values; m2 = (T.lp2 - T[['lp0', 'lp1']].max(axis=1)).values
    r = np.flatnonzero((cl != 2) & inside & (m2 > -fill_margin) & (n0 >= 10)); r = r[np.argsort(-m2[r])]
    for i in r:
        a, b = T.f0.values[i], T.f1.values[i]
        if sum(max(0, min(b, y) - max(a, x)) for x, y in acc) <= .1 * max(b - a, 1):
            acc.append((a, b)); cl[i] = 2; fill += 1
    T['cls'] = cl
    if verbose:
        print(f'[equipos] {ch} tramos dejan de ser árbitro por coincidir con el árbitro real; {fill} pasan a serlo en huecos sin árbitro')
    return T


# ───────────────────────── 5. enlace ─────────────────────────
# Coste de unir dos tramos separados más de 1,5 s: regresión logística ajustada con 2.000 cortes artificiales (4 partidos).
# dt, d, d0, d2, d/(1+dt), d2/(1+dt), color, equipo, velocidad, dt²/20, log(1+d), log(0,1+dt), solape
LINK_W = np.array([-0.759, 0.0539, 0.1, -0.0828, -0.4958, -1.0806, -7.3484, -0.2071, -0.051, 0.3208, -0.4295, 0.9001, -12.0959])
LINK_B, LINK_THR = 4.8272, 4.2


def link_long(T, K, fps, nxt, prv, max_gap_s=20.0):
    """2.ª ronda: asignación óptima (no voraz) entre los finales e inicios que siguen libres. Modifica nxt y prv."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching
    f0, f1 = T.f0.values / fps, T.f1.values / fps
    P0, P1 = T[['x0', 'y0']].values, T[['x1', 'y1']].values
    V0, V1 = T[['vx0', 'vy0']].values, T[['vx1', 'vy1']].values
    cl = T.cls.values; LP = T[[f'lp{c}' for c in range(5)]].values
    E = np.flatnonzero(nxt < 0); S = np.flatnonzero(prv < 0); S = S[np.argsort(f0[S])]; s0 = f0[S]
    I, J = [], []
    for i in E:
        c = S[np.searchsorted(s0, f1[i] - .6):np.searchsorted(s0, f1[i] + max_gap_s)]
        c = c[(cl[c] == cl[i]) & (f1[c] > f1[i]) & (f0[c] > f0[i])]
        c = c[np.linalg.norm(P0[c] - P1[i], axis=1) < 2.5 + 7 * np.maximum(f0[c] - f1[i], 0)]
        I.append(np.full(len(c), i)); J.append(c)
    if not I or not sum(map(len, I)): return
    I, J = np.concatenate(I), np.concatenate(J)
    dt = f0[J] - f1[I]; dp = np.maximum(dt, 0); u = np.minimum(dp, .7)[:, None]; u2 = np.minimum(dp / 2, 1.5)[:, None]
    nm = lambda a: np.linalg.norm(a, axis=1)
    d = np.minimum(nm(P1[I] + V1[I] * u - P0[J]), nm(P0[J] - V0[J] * u - P1[I])); d0 = nm(P1[I] - P0[J])
    d2 = nm(P1[I] + V1[I] * u2 - P0[J] + V0[J] * u2)
    h = np.array([hell(K[i], K[j]) for i, j in zip(I, J)]).ravel()
    X = np.c_[dt, d, d0, d2, d / (1 + dp), d2 / (1 + dp), h, np.abs(LP[I] - LP[J]).max(1), nm(V1[I] - V0[J]),
              dt ** 2 / 20, np.log1p(d), np.log(.1 + dp), dt < 0]
    c = -(X @ LINK_W + LINK_B); k = c < LINK_THR
    if not k.any(): return
    I, J, c = I[k], J[k], c[k]; n = len(T); lo = c.min() - 1; a = np.arange(n)
    M = coo_matrix((np.r_[c - lo, np.full(n, LINK_THR - lo)], (np.r_[I, a], np.r_[J, n + a])), (n, 2 * n)).tocsr()
    r, q = min_weight_full_bipartite_matching(M); m = q < n
    nxt[r[m]] = q[m]; prv[q[m]] = r[m]


def link(T, K, fps, rounds=((1.5, 1.0),), long=True):
    """Une final de un tramo con inicio de otro del mismo equipo. Devuelve identidad por tramo."""
    n = len(T); nxt = np.full(n, -1); prv = np.full(n, -1)
    f0, f1 = T.f0.values / fps, T.f1.values / fps
    P0, P1 = T[['x0', 'y0']].values, T[['x1', 'y1']].values
    V0, V1 = T[['vx0', 'vy0']].values, T[['vx1', 'vy1']].values
    cl = T.cls.values
    for gap, tol in rounds:
        E = np.flatnonzero(nxt < 0); S = np.flatnonzero(prv < 0)
        S = S[np.argsort(f0[S])]
        rows, cols, cost = [], [], []
        s0 = f0[S]
        for i in E:
            a, b = np.searchsorted(s0, f1[i] + 1e-6), np.searchsorted(s0, f1[i] + gap + 1e-6)
            c = S[a:b]; c = c[cl[c] == cl[i]]
            if not len(c): continue
            dt = f0[c] - f1[i]
            q = P1[i] + V1[i] * np.minimum(dt, .7)[:, None]; r = P0[c] - V0[c] * np.minimum(dt, .7)[:, None]
            d = np.minimum(np.linalg.norm(q - P0[c], axis=1), np.linalg.norm(r - P1[i], axis=1))
            lim = np.minimum(1.5 + 3.2 * dt, 14.0) * tol
            m = d < lim
            for j, dd, t_, l in zip(c[m], d[m], dt[m], lim[m]):
                rows.append(i); cols.append(j); cost.append(dd / l + .12 * t_ + 1.0 * hell(K[i], K[j]))
        if not rows: continue
        # voraz por coste: rápido y casi igual que el óptimo en un grafo tan disperso
        for k in np.argsort(cost):
            i, j = rows[k], cols[k]
            if cost[k] > 2.2: break
            if nxt[i] < 0 and prv[j] < 0:
                nxt[i] = j; prv[j] = i
    if long: link_long(T, K, fps, nxt, prv)
    gid = np.full(n, -1); g = 0
    for i in np.argsort(f0):
        if prv[i] < 0:
            g += 1; j = i
            while j >= 0:
                gid[j] = g; j = nxt[j]
    return gid


# ───────────────────────── 6. limpieza ─────────────────────────
def finish(F, row_gid, row_cls, frames, fps, L, W, step, max_interp_s=1.5, min_s=1.0, margin=None):
    ok = np.flatnonzero(row_gid >= 0)
    o = ok[np.lexsort((F['frame'][ok], row_gid[ok]))]
    g = row_gid[o]; b = np.flatnonzero(np.r_[True, g[1:] != g[:-1], True])
    fidx = {int(f): i for i, f in enumerate(frames)}
    from scipy.ndimage import gaussian_filter1d
    camn = np.array(['A', 'B', 'AB'])
    out = []
    for a, e in zip(b[:-1], b[1:]):
        r = o[a:e]
        if len(r) < min_s * fps / step:
            continue
        k = np.array([fidx[int(f)] for f in F['frame'][r]])
        k, u = np.unique(k, return_index=True); r = r[u]
        cut = np.flatnonzero((np.diff(k) > max_interp_s * fps / step) | (np.diff(frames[k]) > max_interp_s * fps * 1.01)) + 1
        for seg in np.split(np.arange(len(k)), cut):
            if len(seg) < 3: continue
            kk, rr = k[seg], r[seg]
            full = np.arange(kk[0], kk[-1] + 1)
            w = 1 / F['sig'][rr] ** 2
            xy = np.empty((len(full), 2)); W_ = np.zeros(len(full)); W_[kk - kk[0]] = w
            # media gaussiana ponderada por precisión (sigma 0,25 s) sobre la trayectoria interpolada
            ww = np.where(W_ > 0, W_, w.min() * .2)
            den = gaussian_filter1d(ww, 2.5, mode='nearest')
            for d in (0, 1):
                v = np.interp(full, kk, F['xy'][rr, d])
                xy[:, d] = gaussian_filter1d(v * ww, 2.5, mode='nearest') / den
            sp = np.zeros(len(full))
            if len(full) > 1:
                sp = np.hypot(np.gradient(xy[:, 0]), np.gradient(xy[:, 1])) * fps / step
            near = np.searchsorted(kk, full, 'left').clip(0, len(kk) - 1)
            seen = W_ > 0
            out.append(pd.DataFrame({'frame': frames[full], 'gid': int(g[a]), 'c': row_cls[rr[near]],
                                     'x_m': np.clip(xy[:, 0], 0, L).round(2), 'y_m': np.clip(xy[:, 1], 0, W).round(2),
                                     'conf': np.where(seen, F['conf'][rr[near]], 0.0).round(3), 'speed_ms': np.minimum(sp, 10.5).round(2),
                                     'cam': camn[F['cam'][rr[near]]], 'mg': (margin[rr[near]] if margin is not None else 0.0)}))
    return pd.concat(out, ignore_index=True)


def cap_counts(R, W):
    """Máx. 10 jugadores de campo por equipo, 1 portero, 1 árbitro central por fotograma: sobra el tramo más corto/dudoso."""
    ln = R.groupby('gid')['frame'].transform('size').values
    q = np.minimum(ln, 600) / 600 + .5 * np.clip(R['mg'].values, 0, 4) / 4 + .3 * (R['conf'].values > 0)
    drop = np.zeros(len(R), bool)
    ym = R.groupby('gid')['y_m'].transform('mean').values
    side = np.where((R.c.values == 2) & ((ym < LINESMAN) | (ym > W - LINESMAN)), 1, 0)
    for c, cap in ((0, 10), (1, 10), (2, 1)):
        m = np.flatnonzero((R.c.values == c) & (side == 0))
        d = pd.DataFrame({'f': R.frame.values[m], 'q': -q[m]}, index=m).sort_values(['f', 'q'])
        rk = d.groupby('f').cumcount()
        drop[d.index.values[rk.values >= cap]] = True
    return drop


def pick_ball(B, HS, L, W, frames, fps, conf_hi=0.45):
    """Trayectoria de balón más probable (programación dinámica): descarta falsos positivos fijos y saltos imposibles."""
    if not len(B['frame']):
        return pd.DataFrame(columns=['frame', 'x_m', 'y_m', 'conf'])
    cell = B['cam'].astype(np.int64) * 10 ** 6 + (B['xy'][:, 0] // 12).astype(int) * 1000 + (B['xy'][:, 1] // 12).astype(int)
    u, inv, cnt = np.unique(cell, return_inverse=True, return_counts=True)
    fixed = cnt[inv] > max(60, .006 * len(frames))                      # siempre en el mismo píxel: no es el balón en juego
    xy = HS.to_field(B['frame'], B['cam'], B['xy'])
    ok = ~fixed & (xy > -1.5).all(1) & (xy[:, 0] < L + 1.5) & (xy[:, 1] < W + .5)      # banda cercana: detrás están los banquillos
    f, xy, c = B['frame'][ok], xy[ok], B['conf'][ok]
    o = np.argsort(f, kind='stable'); f, xy, c = f[o], xy[o], c[o]
    n = len(f); best = np.empty(n); prev = np.full(n, -1)
    gain = c - .30
    lo = 0
    for i in range(n):
        while f[i] - f[lo] > 2.0 * fps: lo += 1
        j = np.arange(lo, i); j = j[f[j] < f[i]]
        best[i] = gain[i]
        if len(j):
            dt = (f[i] - f[j]) / fps
            d = np.linalg.norm(xy[i] - xy[j], axis=1)
            s = best[j] - .25 * dt - .02 * d
            s[d > 3 + 33 * dt] = -9
            k = s.argmax()
            if s[k] > 0: best[i] = s[k] + gain[i]; prev[i] = j[k]
    used = np.zeros(n, bool); taken = set(); keep = []
    for i in np.argsort(-best):
        if used[i]: continue
        ch = []; j = i
        while j >= 0 and not used[j]:
            used[j] = True; ch.append(j); j = prev[j]
        span = np.ptp(xy[ch], axis=0).max()
        if f[ch[0]] - f[ch[-1]] > 4 * fps and span < 1.5:                    # quieto más de 4 s: objeto fijo o balón parado fuera
            continue
        if len(ch) >= 3 or c[ch].max() >= conf_hi + .15:
            for j in ch:
                if f[j] not in taken: taken.add(f[j]); keep.append(j)
    keep = np.array(sorted(keep), int)
    return pd.DataFrame({'frame': f[keep], 'x_m': xy[keep, 0].clip(0, L).round(2), 'y_m': xy[keep, 1].clip(0, W).round(2), 'conf': c[keep].round(3)})


def attack_direction(R, f2, L):
    """En los saques iniciales cada equipo está en su campo -> hacia dónde ataca el local en la 1.ª parte."""
    v = []
    for lo, hi, sgn in ((R.frame.min(), min(f2, R.frame.max() + 1), 1), (f2, R.frame.max() + 1, -1)):
        q = R[(R.frame >= lo) & (R.frame < hi) & (R.c < 2)]
        if not len(q): continue
        q = q[q.frame < q.frame.min() + 240]                      # primeros ~8 s
        m = q.groupby('c').x_m.mean()
        if len(m) == 2: v.append(sgn * float(m[1] - m[0]))
    if not v or (len(v) == 2 and v[0] * v[1] < 0 and min(map(abs, v)) > 5) or max(map(abs, v), default=0) < 8:
        return {'high': None, 'detalle': f'sin separación clara {np.round(v, 1).tolist()}'}
    return {'high': bool(sum(v) > 0), 'detalle': f'separación media {np.round(v, 1).tolist()} m'}


# ───────────────────────── orquestación ─────────────────────────
def final_board(od, parts, F, R, n=26, seed=0):
    """setup/equipos_final.png: recortes al azar de cada clase ya decidida, por partes."""
    import match_scan as ms
    rng = np.random.default_rng(seed); rows = []
    for p, part in enumerate(parts):
        z = np.load(od / f'detections_{part}.npz'); thumb = z['thumb']; pos = {int(i): j for j, i in enumerate(z['t_idx'])}
        i = np.flatnonzero((F['part'] == p) & np.isin(F['src'], z['t_idx']))
        d = pd.DataFrame({'frame': F['frame'][i], 'x_m': F['xy'][i, 0], 'y_m': F['xy'][i, 1], 'src': F['src'][i]})
        q = R[R.frame.isin(rng.permutation(np.unique(d.frame))[:600]) & (R.conf > 0)]
        m = q.merge(d, on='frame', suffixes=('', '_d'))              # la fila final se une a su detección por posición (suavizada: < 0,7 m)
        m['e'] = np.hypot(m.x_m - m.x_m_d, m.y_m - m.y_m_d)
        m = m.sort_values('e').drop_duplicates(['frame', 'gid']); m = m[m.e < .7]
        nf = max(1, R.frame[(R.frame >= F['frame'][i].min()) & (R.frame <= F['frame'][i].max())].nunique())
        for c, nm in (('player_home', 'local'), ('player_away', 'visitante'), ('referee', 'arbitro'), ('gk_home', 'portero loc.'), ('gk_away', 'portero vis.')):
            s = m.src[m.cls == c].values
            tot = ((R.cls == c) & (R.frame >= F['frame'][i].min()) & (R.frame <= F['frame'][i].max())).sum() / nf
            rows.append((f'{p+1}T {nm}', f'{tot:.1f} por foto', [thumb[pos[int(k)]] for k in rng.permutation(s)[:n]]))
    (od / 'setup').mkdir(exist_ok=True)
    ms.team_board(od / 'setup' / 'equipos_final.png', rows)


def quality_warnings(R, frs, W):
    """Señales de que algo no se ha aprendido bien en una parte; se imprimen y quedan en meta.json."""
    out = []
    for p, fr in enumerate(frs):
        r = R[(R.frame >= fr[0]) & (R.frame <= fr[-1])]; n = len(fr); t = f'{p+1}.ª parte'
        ref = r[(r.cls == 'referee') & r.y_m.between(1.5, W - 1.5)].frame.nunique() / n
        if ref < .4:
            out.append(f'{t}: árbitro visto solo en el {100*ref:.0f} % del tiempo; revisa el color `referee` en kits: (mira setup/kits.png)')
        for c, name in (('home', 'local'), ('away', 'visitante')):
            m = (r.cls == f'player_{c}').sum() / n; g = (r.cls == f'gk_{c}').sum() / n
            if m < 8.5: out.append(f'{t}: solo {m:.1f} jugadores de campo de media en el equipo {name}')
            if g < .7: out.append(f'{t}: portero {name} visto solo en el {100*g:.0f} % del tiempo')
    for a in out:
        print('[AVISO]', a)
    return out


def run_track(cfg, root, od, max_minutes=None):
    import roles
    import pipeline_core as core
    import run_match
    t0 = time.time()
    ab = lambda p: str(Path(p) if Path(p).is_absolute() else Path(root) / p)
    HS = camera_motion.Homographies(ab(cfg['homography_a']), ab(cfg['homography_b']))
    if HS.moved: print(f'[cámara] se movió: {len(HS.H)} posiciones, cada fotograma usa la suya', flush=True)
    L, W = float(cfg['field']['length']), float(cfg['field']['width'])
    info = core.get_video_info(ab(cfg['video_pan'])); fps = info['fps']; step = int(cfg['processing']['skip_frames'])
    parts = [p for p in ('t1', 't2', 'full') if (od / f'detections_{p}.npz').exists()]
    if not parts:
        raise SystemExit(f'[error] no hay detections_*.npz en {od}; ejecuta la etapa "detect"')
    if 'full' in parts and len(parts) > 1: parts.remove('full')
    Fs, Bs, frs, Ds = [], [], [], []
    s, e, iv, ht = run_match.intervals_frames(cfg, fps, info['frames'], max_minutes)
    lim = {'t1': iv[0], 't2': iv[1]} if iv else {}
    for p in parts:
        D, B, fr = load_part(od / f'detections_{p}.npz', HS, L, W, conf_min=float(cfg['processing'].get('conf_track', .25)))
        if p in lim:                                               # `halves` manda aunque se detectara un poco de más
            lo, hi = lim[p]
            fr = fr[(fr >= lo) & (fr < hi)]
            if not len(fr):
                raise SystemExit(f'[track] detections_{p}.npz no contiene fotogramas de {lo}–{hi}')
            D = {k: v[(D['frame'] >= lo) & (D['frame'] < hi)] for k, v in D.items()} if len(D['frame']) else D
            B = {k: v[(B['frame'] >= lo) & (B['frame'] < hi)] for k, v in B.items()} if len(B['frame']) else B
        Ds.append(D); Bs.append(B); frs.append(fr)
    seam = seam_offset(Ds, frs, W)                                 # las dos cámaras no colocan igual a quien está en el solape
    if seam is not None:
        print(f'[solape] {seam["n"]:,} parejas A-B: desajuste de hasta {np.linalg.norm(seam["d"], axis=1).max():.2f} m, corregido', flush=True)
        Ds = [seam_apply(D, seam) for D in Ds]
    for p, D, fr in zip(parts, Ds, frs):
        n0 = len(D['frame']); F = fuse(D, fr)
        print(f'[{p}] {n0:,} detecciones en campo -> {len(F["frame"]):,} personas ({len(F["frame"])/len(fr):.1f}/fotograma) | {time.time()-t0:.0f} s', flush=True)
        F['part'] = np.full(len(F['frame']), len(Fs)); Fs.append(F)
    F = {k: np.concatenate([f[k] for f in Fs]) for k in Fs[0]}
    frames = np.concatenate(frs)
    # porteros primero: una trayectoria por portería y parte; salen del reparto de equipos y no se mezclan con nadie
    gk_side = np.zeros(len(F['frame']), np.int64); ginfo = {}
    shown = np.load(od / 'setup' / 'roles.npz') if (od / 'setup' / 'roles.npz').exists() else None
    for p, fr in enumerate(frs):
        rows = np.flatnonzero(F['part'] == p)
        ta = np.full(len(F['frame']), -1, np.int64)
        ta[rows] = tracklets({k: v[rows] for k, v in F.items()}, fr, fps)                # todos, para saber quién venía de otro sitio
        for low in (True, False):
            extra, high = None, cfg.get('home_attacks_high_x')
            if shown is not None and high is not None and parts[p] in ('t1', 't2'):
                local = low == (bool(high) == (parts[p] == 't1'))          # ¿en esa portería está el portero local?
                extra = shown['X'][shown['y'] == (3 if local else 4)]
            r, inf = goalkeeper_safe(F, rows, fr, fps, low, L, W, ta, extra=extra)
            r = r[gk_side[r] == 0]
            gk_side[r] = 1 if low else 2
            ginfo[f'{parts[p]}_{"x_bajo" if low else "x_alto"}'] = inf
    print(f'[porteros] {json.dumps(ginfo, ensure_ascii=False)} | {time.time()-t0:.0f} s', flush=True)
    fld = np.flatnonzero(gk_side == 0)
    G = {k: v[fld] for k, v in F.items()}
    tid = np.full(len(F['frame']), -1, np.int64); tid[fld] = tracklets(G, frames, fps)
    print(f'[tramos] {tid.max()+1:,} | {time.time()-t0:.0f} s', flush=True)
    bins = parse_kits(cfg.get('kits'))
    seeds = roles.classifier(od)
    prior = None if seeds is None else roles.proba(seeds, F['kit'], F['lab'])
    logp, tinfo, clf = team_model(F, tid, bins, L, W, prior=prior)
    tid2, cls, ns = split_by_team(tid, logp, F['frame'], F['xy'], L)
    T, K = track_table(tid2, cls, F, logp, fps)
    T = one_referee(T, W)
    T['gid'] = link(T, K, fps)
    lut_g = np.full(tid2.max() + 2, -1); lut_c = np.full(tid2.max() + 2, -1)
    lut_g[T.tid.values] = T.gid.values; lut_c[T.tid.values] = T.cls.values
    row_g, row_c = lut_g[tid2], lut_c[tid2]
    # una identidad por parte (descanso)
    row_g = np.where(row_g >= 0, row_g + F['part'] * 100000, -1)
    row_g = np.where(gk_side > 0, 99000 + gk_side + F['part'] * 100000, row_g)       # identidad única del portero en cada parte
    row_c = np.where(gk_side > 0, 4 + gk_side, row_c)                                 # 5/6 = portero x bajo / x alto (equipo: según dirección)
    srt = np.sort(logp, 1); mg = srt[:, -1] - srt[:, -2]
    R = finish(F, row_g, row_c, frames, fps, L, W, step, margin=mg)
    R['cls'] = np.array(CLS + ['gk?', 'gk?'], dtype=object)[R.c.values]
    f2 = iv[1][0] if iv else 10 ** 12
    hal, kick = attack_direction(R, f2, L), None
    want = cfg.get('home_attacks_high_x')
    if hal['high'] is not None and want is not None and bool(want) != hal['high']:
        print(f'[AVISO] home_attacks_high_x={want} en el YAML, pero en los saques iniciales parece {hal["high"]}: {hal["detalle"]}')
    if want is None:
        want = hal['high'] if hal['high'] is not None else True
        print(f'[dirección] deducida de los saques: el local ataca hacia x {"alto" if want else "bajo"} en la 1.ª parte ({hal["detalle"]})')
    home_low = np.where(R.frame.values < f2, bool(want), not bool(want))             # portería del local en x bajo si ataca hacia x alto
    gk = R.c.values >= 5
    R['cls_raw'] = R['cls']
    R.loc[gk, 'c'] = np.where((R.c.values[gk] == 5) == home_low[gk], 3, 4)
    other = (R.c.values >= 3) & ~gk                                                    # color de portero fuera del portero: jugador de su equipo
    R.loc[other, 'c'] = R.c.values[other] - 3
    R['cls'] = np.array(CLS, dtype=object)[R.c.values]
    R.loc[gk, 'cls_raw'] = R.loc[gk, 'cls']
    drop = cap_counts(R, W)
    R = R[~drop].reset_index(drop=True)
    R = R.sort_values(['frame', 'gid'])[['frame', 'gid', 'cls', 'x_m', 'y_m', 'conf', 'speed_ms', 'cam', 'cls_raw']].reset_index(drop=True)
    avisos = quality_warnings(R, frs, W)
    try:
        final_board(od, parts, F, R)
    except Exception as ex:                                       # solo es una lámina de control: no debe tirar el seguimiento
        print('[equipos] no se pudo dibujar setup/equipos_final.png:', ex)
    ball = pd.concat([pick_ball(B, HS, L, W, f, fps) for B, f in zip(Bs, frs)], ignore_index=True)
    import match_ball
    b3 = match_ball.build(cfg, od, parts, HS, L, W, fps, Bs) if not max_minutes else None
    if b3 is not None:
        b3 = b3[b3.frame.isin(np.concatenate(frs))].reset_index(drop=True)
        print(f'[balón] vídeo std + panorámico: {100*b3.frame.nunique()/len(frames):.0f} % de los fotogramas (solo panorámico: {100*len(ball)/len(frames):.0f} %), {100*b3.aire.mean():.0f} % por el aire')
        ball = b3
    meta = run_match.build_meta(cfg, core, {
        'fps': fps, 'frame_step': step, 'engine': 'v5', 'video_info': info, 'start_frame': s, 'end_frame': e, 'match_intervals': iv,
        'halftime_frame': ht, 'home_attacks_high_x': bool(want), 'direccion_saques': hal, 'part': None, 'interrupted': False, 'tracker_ids_raw': int(R.gid.nunique()), 'team_model': tinfo,
        'porteros': ginfo, 'avisos': avisos, 'cortes_por_cambio_de_equipo': ns, 'filas_sobrantes_eliminadas_pct': round(100 * float(drop.mean()), 2)})
    fr_ = R; br_ = ball.to_dict('records')
    pickle.dump({'frame_records': fr_, 'ball_records': br_, 'fps': fps, 'meta': meta}, open(od / 'records.pkl', 'wb'))
    run_match._write_outputs(od, fr_, br_, fps, meta)
    pickle.dump(clf, open(od / 'team_model.pkl', 'wb'))
    print(f'[ok] {len(R):,} filas, {R.gid.nunique()} IDs, {len(R)/len(frames):.2f} por fotograma, balón en {100*len(ball)/len(frames):.0f} % | {time.time()-t0:.0f} s')
    return R
