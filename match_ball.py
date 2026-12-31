#!/usr/bin/env python
"""
match_ball.py — Balón a partir del vídeo que sigue la jugada (std)
==================================================================

En el panorámico el balón mide 3–6 px y casi no se detecta. El vídeo std es un recorte ampliado de las MISMAS lentes:
  1. ``det``   (GPU) detección ampliada: 8 recortes de 640x400 a imgsz 1280, a los mismos fotogramas que los jugadores.
  2. ``align`` (CPU) homografía std -> campo: encaje SIFT con el panorámico cada 45 fotogramas (hereda su homografía fija)
               y movimiento de cámara (flujo óptico) entre encajes.
Se guarda por tramos de 5 min en ``outputs/<m>/ball/`` (solo coordenadas): si se corta, sigue donde estaba.

Uso normal: ``python run_match.py configs/X.yaml --stages ball`` y después ``track,metrics,...``
"""
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

CHUNK = 3000            # fotogramas analizados por tramo (5 min a 10 Hz)
KE = 15                 # un encaje con el panorámico cada KE fotogramas analizados
TILES = [(x, y) for y in (150, 490) for x in (0, 430, 860, 1280)]


def chunks(od, part):
    fr = np.load(od / f'detections_{part}.npz')['frames']
    return [(od / 'ball' / f'{part}_{i // CHUNK:02d}', fr[i:i + CHUNK], fr[i:i + CHUNK + KE + 1]) for i in range(0, len(fr), CHUNK)]


def _save(path, **kw):
    tmp = path.with_name(f'_tmp{os.getpid()}_' + path.name); np.savez_compressed(tmp, **kw); os.replace(tmp, path)


def _reader(video, frames, q, stop):
    from video_io import Reader
    c = Reader(video, frames[0])
    for f in frames:
        ok, im = c.read(f)
        if not ok or stop.is_set(): break
        q.put((int(f), c.black() if im is None else im))       # tramo dañado: negro, sin detecciones y sin descuadrar índices
    q.put(None); c.release()


def run_det(cfg, od, video, model, parts, device=0):
    from ultralytics import YOLO
    m = None
    for part in parts:
        for base, fr, _ in chunks(od, part):
            dst = base.with_name(base.name + '_det.npz')
            if dst.exists(): print('[ok]', dst.name, flush=True); continue
            m = m or YOLO(model); t0 = time.time(); q = queue.Queue(8); stop = threading.Event(); R = []; n = 0
            threading.Thread(target=_reader, args=(video, fr, q, stop), daemon=True).start()
            while (it := q.get()) is not None:
                f, im = it
                rs = m.predict([im[y:y + 400, x:x + 640] for x, y in TILES], imgsz=1280, conf=.05, half=True, device=device, verbose=False)
                for (x, y), r in zip(TILES, rs):
                    for b, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                        R.append((f, (b[0] + b[2]) / 2 + x, (b[1] + b[3]) / 2 + y, b[2] - b[0], b[3] - b[1], s))
                n += 1
                if n % 500 == 0: print(f'  {dst.name}: {n}/{len(fr)} ({time.time() - t0:.0f} s)', flush=True)
            if n < len(fr) - 30: raise SystemExit(f'[ball] {dst.name}: el vídeo std se acaba antes ({n} de {len(fr)} fotogramas)')
            R = np.array(R, float).reshape(-1, 6)
            _save(dst, frame=R[:, 0].astype(np.int32), uv=R[:, 1:3].astype(np.float32), wh=R[:, 3:5].astype(np.float32), conf=R[:, 5].astype(np.float32))
            print(f'[det] {dst.name}: {n} fotogramas, {len(R)} detecciones, {time.time() - t0:.0f} s', flush=True)


def run_align(cfg, od, std, pan, parts):
    import cv2
    import pipeline_core as core
    cv2.setNumThreads(3)
    si = cv2.SIFT_create(5000); bf = cv2.BFMatcher()
    for part in parts:
        for base, _, fr in chunks(od, part):
            dst = base.with_name(base.name + '_align.npz')
            if dst.exists(): print('[ok]', dst.name, flush=True); continue
            t0 = time.time(); q = queue.Queue(4); stop = threading.Event()
            threading.Thread(target=_reader, args=(std, fr, q, stop), daemon=True).start()
            keys = fr[::KE]; qp = queue.Queue(2); threading.Thread(target=_reader, args=(pan, keys, qp, stop), daemon=True).start()
            G, pg, K, j = [np.eye(3)], None, [], 0
            while (it := q.get()) is not None:
                g = cv2.cvtColor(it[1], cv2.COLOR_BGR2GRAY); h = cv2.resize(g, (960, 540), interpolation=cv2.INTER_AREA)
                if pg is not None:
                    mk = np.full_like(h, 255); mk[475:, 820:] = 0                                   # logotipo de VEO
                    p = cv2.goodFeaturesToTrack(pg, 500, .005, 10, mask=mk); H = None
                    if p is not None and len(p) >= 12:
                        r, st, _ = cv2.calcOpticalFlowPyrLK(pg, h, p, None, winSize=(25, 25), maxLevel=4); k = st[:, 0] == 1
                        if k.sum() >= 12: H, _ = cv2.findHomography(r[k] * 2 + .5, p[k] * 2 + .5, cv2.RANSAC, 2.)
                    G.append(G[-1] @ (np.eye(3) if H is None else H)); G[-1] = G[-1] / G[-1][2, 2]
                pg = h
                if j % KE == 0 and (ip := qp.get()) is not None:
                    pan_im = ip[1]; k1, d1 = si.detectAndCompute(g, None); best = None
                    for c, (u, sd) in enumerate(((pan_im[:1024], 'left'), (pan_im[1024:], 'right'))):
                        k2, d2 = si.detectAndCompute(cv2.cvtColor(core.preprocess_half(u.copy(), sd), cv2.COLOR_BGR2GRAY), None)
                        if d1 is None or d2 is None: continue
                        ms = [x for x, y in bf.knnMatch(d1, d2, 2) if x.distance < .75 * y.distance]
                        if len(ms) < 12: continue
                        H, mk = cv2.findHomography(np.float32([k1[x.queryIdx].pt for x in ms]), np.float32([k2[x.trainIdx].pt for x in ms]), cv2.RANSAC, 3.)
                        if H is not None and (best is None or mk.sum() > best[0]): best = (int(mk.sum()), c, H)
                    if best: K.append((j, *best))
                j += 1
            stop.set()
            _save(dst, frames=fr[:len(G)], G=np.array(G), kj=np.array([k[0] for k in K]), kn=np.array([k[1] for k in K]), kc=np.array([k[2] for k in K]),
                  kH=np.array([k[3] for k in K]).reshape(-1, 3, 3))                                   # kH: píxel std -> píxel panorámico (cámara kc)
            print(f'[align] {dst.name}: {j} fotogramas, {len(K)}/{len(keys)} encajes, mediana {np.median([k[1] for k in K]) if K else 0:.0f} puntos, {time.time() - t0:.0f} s', flush=True)

# ─────────────────────────────────────────────────────────────────────────────
#  Geometría: de píxel a rayo, y de rayos a trayectoria 3D
# ─────────────────────────────────────────────────────────────────────────────
G_ACC, DRAG, R_BALL = 9.81, .0106, .11           # drag = ½·rho·Cd·A/m (Cd≈0,2)
MIN_CONF_TRAMO = .55                             # mediana de confianza mínima de una trayectoria para darla por balón
MAXS = 46                                        # duración máxima de un tramo (observaciones, ~4,6 s)


def camera_center(params):
    import cv2
    import veo_geometry as vg
    p = np.asarray(params, float); Rb = vg.R0 @ cv2.Rodrigues(p[:3])[0]                              # misma cámara que auto_homography.make_P
    C = [np.array([p[3], p[7] + p[4], p[5]]) + Rb @ vg.T_LENS[c] for c in 'AB']
    return np.mean(C, 0)


def _tf(H, p):
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:]


def field_H(z, HS, L, W, nmin=60):
    """Homografía píxel std -> campo para cada fotograma del tramo: mezcla del encaje anterior y el siguiente, llevados con el flujo."""
    import cv2
    G, ok = z['G'], z['kn'] >= nmin; kj, kH = z['kj'][ok], [HS.at(f)[c] @ H for f, c, H in zip(z['frames'][z['kj'][ok]], z['kc'][ok], z['kH'][ok])]
    gx, gy = np.meshgrid(np.linspace(60, 1860, 13), np.linspace(260, 1000, 9)); g = np.c_[gx.ravel(), gy.ravel()]; out = np.full((len(G), 3, 3), np.nan)
    if not len(kj): return out
    for i in range(len(G)):
        a = max(0, np.searchsorted(kj, i, 'right') - 1); b = min(len(kj) - 1, np.searchsorted(kj, i))
        if min(abs(i - kj[a]), abs(kj[b] - i)) > 3 * KE: continue
        A, B = (kH[k] @ np.linalg.inv(G[kj[k]]) @ G[i] for k in (a, b))
        w = 0 if a == b else (i - kj[a]) / (kj[b] - kj[a]); R = _tf(A, g) * (1 - w) + _tf(B, g) * w
        m = np.isfinite(R).all(1) & (R > -5).all(1) & (R[:, 0] < L + 5) & (R[:, 1] < W + 5)
        H = cv2.findHomography(g[m], R[m], 0)[0] if m.sum() >= 8 and a != b else A
        out[i] = A if H is None else H
    return out


def rays(H, uv, C):
    """Dirección (unitaria) del rayo de cada píxel y ángulo que abarca 1 px. Válido también por encima del horizonte."""
    def d(uv):
        q = np.einsum('nij,nj->ni', H, np.c_[uv, np.ones(len(uv))]); r = H @ np.array([960., 1000., 1.]); q = q * np.sign(r[:, 2:])
        v = np.c_[q[:, 0] - C[0] * q[:, 2], q[:, 1] - C[1] * q[:, 2], -C[2] * q[:, 2]]
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    u = d(uv)
    return u, np.linalg.norm(d(uv + [.7, .7]) - u, axis=1)


def _perp(u):
    a = np.cross(u, [0, 0, 1.]); a /= np.linalg.norm(a, axis=1, keepdims=True)
    return a, np.cross(u, a)


def _huber(r2):                                  # coste por observación acotado: un fallo suelto no rompe el tramo
    return np.minimum(r2, 12.)


def fit_ground(t, u, sg, C, L, W):
    """Balón raso: recta con frenado sobre el césped. -> (coste, posiciones) o None"""
    if (u[:, 2] > -.02).any(): return None
    X = C[:2] + u[:, :2] * ((R_BALL - C[2]) / u[:, 2])[:, None]; R = np.linalg.norm(np.c_[X - C[:2], np.full(len(X), C[2])], axis=1)
    if (X < -4).any() or (X[:, 0] > L + 4).any() or (X[:, 1] > W + 4).any(): return None
    s = t - t[0]; A = np.c_[np.ones(len(s)), s, .5 * s * s][:, :3 if len(s) > 4 else 2 if len(s) > 1 else 1]; e1, e2 = _perp(u); w = np.ones(len(s))
    n = A.shape[1]
    for _ in range(2):
        M = np.r_[np.c_[A * e1[:, :1], A * e1[:, 1:2]], np.c_[A * e2[:, :1], A * e2[:, 1:2]]]; k = np.r_[w, w] / np.r_[R * sg, R * sg]
        b = np.r_[(e1[:, :2] * X).sum(1), (e2[:, :2] * X).sum(1)]; p = np.linalg.lstsq(M * k[:, None], b * k, rcond=None)[0]
        r = (M @ p - b) / np.r_[R * sg, R * sg]; r2 = r[:len(s)] ** 2 + r[len(s):] ** 2; w = np.where(r2 > 12, .1, 1.)
    q = np.c_[p[:n], p[n:]]
    v = np.linalg.norm(q[1]) if n > 1 else 0
    if v > 34 or (n > 2 and np.linalg.norm(q[2]) > 9): return None
    return _huber(r2).sum(), np.c_[A @ q, np.full(len(s), R_BALL)]


def fit_flight(t, u, sg, C, L, W, free=(False, False), full=False):
    """Balón en el aire: cada rayo da 2 ecuaciones; con la gravedad conocida, posición y velocidad salen por mínimos cuadrados.
    El freno del aire se añade iterando y el efecto (sustentación, coeficiente ``cl``) es una incógnita más, con valor esperado ~0.
    ``free``: ese extremo no es un toque visto (altura casi libre). Una sola cámara confunde efecto y distancia: por eso se pide
    además, con poca fuerza, que el centro del vuelo caiga en el campo."""
    n = len(t); s = t - t[0]; e1, e2 = _perp(u); w = np.ones(n); R = np.full(n, 50.); acc = np.tile([0, 0, -G_ACC], (n, 1)); lift = np.zeros((n, 3))
    if n < 4 or s[-1] < .35: return None
    h = np.diff(s)[:, None]; md = s[-1] / 2; sm = min(1., s[-1])                                  # en vuelos muy cortos el efecto ni se nota

    def integ(a):
        dv = np.zeros((n, 3)); dx = np.zeros((n, 3))
        dv[1:] = np.cumsum((a[1:] + a[:-1]) / 2 * h, 0); dx[1:] = np.cumsum(dv[:-1] * h + (2 * a[:-1] + a[1:]) / 6 * h * h, 0)
        return dv, dx
    pr = [1 / (5. if f else .9) for f in free]
    for it in range(6):
        dv, dx = integ(acc); lv, lx = integ(lift); k = w / (R * sg); m = np.array([np.interp(md, s, dx[:, c]) for c in range(3)])
        M = np.r_[np.c_[e1, e1 * s[:, None], (e1 * lx).sum(1)] * k[:, None], np.c_[e2, e2 * s[:, None], (e2 * lx).sum(1)] * k[:, None],
                  [[0, 0, pr[0], 0, 0, 0, 0], [0, 0, pr[1], 0, 0, s[-1] * pr[1], lx[-1, 2] * pr[1]],
                   [0, 0, 0, 0, 0, 0, 1 / (.004 * sm)], [1 / 40, 0, 0, md / 40, 0, 0, 0], [0, 1 / 20, 0, 0, md / 20, 0, 0]]]
        b = np.r_[(e1 * (C - dx)).sum(1) * k, (e2 * (C - dx)).sum(1) * k, (4. if free[0] else .8) * pr[0], ((4. if free[1] else .8) - dx[-1, 2]) * pr[1],
                  0., (L / 2 - m[0]) / 40, (W / 2 - m[1]) / 20]
        p = np.linalg.lstsq(M, b, rcond=None)[0]; cl = float(np.clip(p[6], -.012, .012)); X = p[:3] + p[3:6] * s[:, None] + dx + cl * lx; V = p[3:6] + dv + cl * lv
        sp = np.linalg.norm(V, axis=1)
        if not np.isfinite(sp).all() or sp.max() > 150: return None
        V = V * np.minimum(1, 40 / sp)[:, None]; sp = np.minimum(sp, 40); hv = V / np.maximum(sp, 1e-6)[:, None]
        up = np.array([0, 0, 1.]) - hv * hv[:, 2:]; up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-6)
        acc = np.array([0, 0, -G_ACC]) - DRAG * sp[:, None] * V; lift = (sp ** 2)[:, None] * up; D = X - C; R = np.linalg.norm(D, axis=1).clip(5, 200)
        if ((D * u).sum(1) < 2).any(): return None
        r2 = ((e1 * D).sum(1) / (R * sg)) ** 2 + ((e2 * D).sum(1) / (R * sg)) ** 2; w = np.where(r2 > 12, .1, 1.)
    z = X[:, 2]; v0 = np.linalg.norm(p[3:6])
    if z.min() < -.8 or z.max() > 32 or v0 > 38 or z.max() < .5: return None
    if (X[:, :2] < -8).any() or X[:, 0].max() > L + 8 or X[:, 1].max() > W + 8: return None
    pz = sum(((z[i] - (4. if f else .8)) / (5. if f else .9)) ** 2 for i, f in ((0, free[0]), (-1, free[1]))) + (cl / (.004 * sm)) ** 2
    return (_huber(r2).sum() + pz, X, np.r_[p[:6], cl], V) if full else (_huber(r2).sum() + pz, X)


PEN_G, PEN_F = 9., 15.                           # coste de abrir un tramo raso / un vuelo


def segment(t, u, sg, C, L, W, fps10=.1):
    """Parte una secuencia del balón en tramos rasos y vuelos (programación dinámica). -> xyz, tipo (0 suelo, 1 aire, -1 sin explicar)"""
    n = len(t); best = np.r_[0., np.full(n, np.inf)]; back = [None] * (n + 1)
    hole = np.r_[True, np.diff(t) > .45, True]                                       # hueco antes de i: el extremo no se vio
    for j in range(1, n + 1):
        cg = best[j - 1] + 14.; best[j] = cg; back[j] = (j - 1, -1, None)               # observación que no encaja con nada
        g_dead = f_bad = 0
        for i in range(j - 1, max(-1, j - 1 - MAXS), -1):
            a, b = slice(i, j), t[j - 1] - t[i]
            if b > 4.7: break
            if g_dead < 4 and (j - i < 2 or np.diff(t[a]).max() < 1.05):
                r = fit_ground(t[a], u[a], sg[a], C, L, W)
                if r is None or r[0] > 12 * 4 + 2.5 * (j - i): g_dead += 1
                elif best[i] + r[0] + PEN_G < best[j]: best[j] = best[i] + r[0] + PEN_G; back[j] = (i, 0, r[1])
            if j - i >= 5 and f_bad < 8:
                r = fit_flight(t[a], u[a], sg[a], C, L, W, (bool(hole[i]), bool(hole[j])))
                if r is None or r[0] > 12 * 4 + 2.5 * (j - i): f_bad += 1
                elif best[i] + r[0] + PEN_F < best[j]: best[j] = best[i] + r[0] + PEN_F; back[j] = (i, 1, r[1])
    xyz = np.full((n, 3), np.nan); kind = np.full(n, -1); seg = np.zeros(n, int); j, k = n, 0
    while j > 0:
        i, ty, X = back[j]; kind[i:j] = ty; seg[i:j] = k; k += 1
        if X is not None: xyz[i:j] = X
        j = i
    return xyz, kind, seg.max() - seg


def _segment(a):
    return segment(*a)


def chain(f, u, conf, C, L, W, fps, n_frames):
    """Secuencias de detecciones que puede haber recorrido UN balón (en ángulos: vale también en el aire). -> lista de índices"""
    d = np.where(u[:, 2] < -.03, C[2] / np.maximum(-u[:, 2], .03), 90.).clip(12, 90)                # distancia de referencia
    gx = C[:2] + u[:, :2] * (C[2] / np.maximum(-u[:, 2], 1e-3))[:, None]
    inside = (u[:, 2] < 0) & (gx > -1.5).all(1) & (gx[:, 0] < L + 1.5) & (gx[:, 1] < W + .5)
    over = (u[:, 1] < 0) & ((u[:, 2] >= 0) | (gx[:, 1] < W + .5))                                    # rayo que pasa por encima del campo
    cell = np.floor(np.degrees(np.arctan2(u[:, 1], u[:, 0])) / .15).astype(int) * 10000 + np.floor(np.degrees(np.arcsin(u[:, 2])) / .15).astype(int)
    _, inv = np.unique(cell, return_inverse=True); cnt = np.bincount(inv, weights=conf > 0)
    ok = np.flatnonzero((conf > 0) & (inside | over) & (cnt[inv] <= max(60, .006 * n_frames)))                    # siempre en el mismo sitio: no es el balón
    ok = ok[np.argsort(f[ok], kind='stable')]; F, U, D = f[ok], u[ok], d[ok]; gain = conf[ok] - .30 - .1 * ~inside[ok]
    n = len(ok); best = np.empty(n); prev = np.full(n, -1); lo = 0
    for i in range(n):
        while F[i] - F[lo] > 2.0 * fps: lo += 1
        j = np.arange(lo, i); j = j[F[j] < F[i]]; best[i] = gain[i]
        if len(j):
            dt = (F[i] - F[j]) / fps; m = np.linalg.norm(U[i] - U[j], axis=1) * np.minimum(D[i], D[j]); sc = best[j] - .25 * dt - .02 * m; sc[m > 2 + 33 * dt] = -9
            k = sc.argmax()
            if sc[k] > 0: best[i] = sc[k] + gain[i]; prev[i] = j[k]
    used = np.zeros(n, bool); busy = {}; out = []
    for i in np.argsort(-best):
        if used[i]: continue
        c = []; j = i
        while j >= 0 and not used[j]: used[j] = True; c.append(j); j = prev[j]
        c = np.array([k for k in c[::-1] if F[k] not in busy])
        if len(c) < 3: continue
        if F[c[-1]] - F[c[0]] > 4 * fps and (np.ptp(U[c], axis=0) * D[c].mean()).max() < 1.5: continue      # quieto más de 4 s
        for k in c: busy[F[k]] = 1
        out.append(ok[c])
    return sorted(out, key=lambda c: f[c[0]])


def locate(f, u, sg, conf, C, L, W, fps, n_frames):
    """Balón en metros (x, y, z) y estado de cada observación. Lo que no encaja con ningún movimiento posible se descarta."""
    import pandas as pd
    o = np.lexsort((-conf, f)); dup = np.zeros(len(f), bool)                                          # la misma, vista en dos recortes que se solapan
    for a in range(len(o)):
        b = a - 1
        while b >= 0 and f[o[b]] == f[o[a]]:
            if not dup[o[b]] and np.linalg.norm(u[o[a]] - u[o[b]]) < 8 * sg[o[a]]: dup[o[a]] = True; break
            b -= 1
    conf = np.where(dup, -9., conf)
    R = []; ns = 0
    cs = chain(f, u, conf, C, L, W, fps, n_frames); job = [(f[c] / fps, u[c], np.maximum(sg[c] * 1.5, 2.5e-4), C, L, W) for c in cs]
    if sum(map(len, cs)) > 1500:                                                                     # cada secuencia es independiente
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(4) as ex: res = list(ex.map(_segment, job, chunksize=4))
    else: res = map(_segment, job)
    for c, (X, k, sgm) in zip(cs, res):
        m = k >= 0; R.append(np.c_[f[c], X, k, conf[c], sgm + ns, c][m]); ns += int(sgm.max()) + 1
    r = pd.DataFrame(np.concatenate(R) if R else np.zeros((0, 8)), columns=['frame', 'x_m', 'y_m', 'z_m', 'aire', 'conf', 'tramo', 'idx'])
    # tramos rasos de 1-2 observaciones (conducción, toques seguidos): solo si continúan con lo visto justo antes o después
    r = r.sort_values('frame').reset_index(drop=True); n = r.groupby('tramo').frame.transform('size').values; keep = n >= 3
    F, P, T = r.frame.values / fps, r[['x_m', 'y_m', 'z_m']].values, r.tramo.values
    for i in np.flatnonzero(~keep & (r.aire.values == 0)):
        v = [k for k in (*range(max(0, i - 3), i), *range(i + 1, min(len(r), i + 4))) if T[k] != T[i] and abs(F[k] - F[i]) < .45]
        near = [np.linalg.norm(P[k] - P[i]) < .6 + 14 * abs(F[k] - F[i]) for k in v]
        keep[i] = len(near) > 0 and np.mean(near) > .6 and -.5 < P[i, 0] < L + .5 and -.5 < P[i, 1] < W + .5
    r = r[keep].astype({'frame': int, 'aire': int, 'tramo': int, 'idx': int}).reset_index(drop=True)
    r['x_m'] = r.x_m.clip(-8, L + 8); r['y_m'] = r.y_m.clip(-8, W + 8); r['z_m'] = r.z_m.clip(R_BALL)
    return r

# ─────────────────────────────────────────────────────────────────────────────
#  Balón por movimiento: delante de la grada el detector no lo reconoce, pero es un punto claro que cruza un fondo quieto
# ─────────────────────────────────────────────────────────────────────────────
def _blobs(im, pr, nx, A, B, top=40):
    """Puntos pequeños, claros y AISLADOS que no estaban ahí 0,1 s antes ni después (fondo alineado con el giro de cámara)."""
    import cv2
    s = (im.shape[1], im.shape[0]); w = [cv2.warpPerspective(q, M, s, borderMode=cv2.BORDER_REPLICATE) for q, M in ((pr, A), (nx, B))]
    d = cv2.min(cv2.subtract(im, w[0]), cv2.subtract(im, w[1])); D = cv2.GaussianBlur(cv2.max(cv2.max(d[:, :, 0], d[:, :, 1]), d[:, :, 2]), (0, 0), 1.3)
    m = (cv2.dilate(D, np.ones((11, 11), np.uint8)) == D) & (D > 12); m[:12] = m[-12:] = False; m[:, :12] = m[:, -12:] = False; m[950:, 1640:] = False
    y, x = np.nonzero(m)
    if not len(x): return np.zeros((0, 3), np.float32)
    v = D[y, x].astype(float); o = np.argsort(-v)[:400]; y, x, v = y[o], x[o], v[o]
    a = np.linspace(0, 2 * np.pi, 16, endpoint=False); H, W = D.shape                        # anillo a 13 y 18 px: alrededor de un balón no hay nada
    ring = np.max([D[np.clip(np.round(y + r * np.sin(t)).astype(int), 0, H - 1), np.clip(np.round(x + r * np.cos(t)).astype(int), 0, W - 1)] for r in (13, 18) for t in a], 0)
    k = np.flatnonzero(ring < .4 * v)[:top]
    return np.c_[x[k], y[k], v[k]].astype(np.float32)


def _arcs(P, min_n=6, gap=3):
    """Enlaza puntos en trayectorias suaves (velocidad casi constante + curvatura). P: lista de (n,2) en píxeles del fondo fijo."""
    from collections import defaultdict
    used = [np.zeros(len(p), bool) for p in P]; T = []
    for j in range(len(P) - 1):
        for a in range(len(P[j])):
            if used[j][a]: continue
            for b in np.flatnonzero(~used[j + 1]) if len(P[j + 1]) else ():
                d = P[j + 1][b] - P[j][a]; n = np.hypot(*d)
                if not 7 < n < 170: continue
                t = [j, j + 1]; q = [P[j][a], P[j + 1][b]]; ix = [a, b]; k = j + 2; miss = 0
                while k < len(P) and miss <= gap:
                    m = min(len(t), 7); tt = np.array(t[-m:]) - k; g = min(2, m - 1) if m >= 4 else 1; qq = np.array(q[-m:])
                    pr = np.array([np.polyfit(tt, qq[:, c], g)[-1] for c in (0, 1)]); tol = (11 if m < 4 else 6) + 3 * miss + .04 * n
                    if len(P[k]):
                        e = np.hypot(*(P[k] - pr).T); e[used[k]] = 1e9; c = e.argmin()
                        if e[c] < tol: t.append(k); q.append(P[k][c]); ix.append(c); miss = 0; k += 1; continue
                    miss += 1; k += 1
                if len(t) < min_n: continue
                t_, q_ = np.array(t) - t[0], np.array(q); g = 3 if len(t) > 9 else 2
                r = np.hypot(*[q_[:, c] - np.polyval(np.polyfit(t_, q_[:, c], g), t_) for c in (0, 1)])
                if np.sqrt((r ** 2).mean()) < 3 and len(t) >= .65 * (t[-1] - t[0] + 1) and np.hypot(*(q_[-1] - q_[0])) > 90:
                    T.append((len(t), t, ix)); 
                    for u, i in zip(t, ix): used[u][i] = True
                    break
    return T


def run_mov(cfg, od, video, parts):
    import cv2
    cv2.setNumThreads(3)
    for part in parts:
        for base, fr, _ in chunks(od, part):
            dst = base.with_name(base.name + '_mov.npz')
            if dst.exists(): print('[ok]', dst.name, flush=True); continue
            al = base.with_name(base.name + '_align.npz'); w = 0
            while not al.exists():                                                                   # el encaje puede ir todavía por delante
                if w > 1200: raise SystemExit(f'[mov] falta {al.name}: ejecuta antes el encaje')
                time.sleep(5); w += 5
            t0 = time.time(); z = np.load(al); G = z['G']; q = queue.Queue(6); stop = threading.Event()
            threading.Thread(target=_reader, args=(video, z['frames'][:len(fr) + 1], q, stop), daemon=True).start()
            ims, F, UV, R = [], [], [], []; i = 0
            while (it := q.get()) is not None:
                ims.append(it[1])
                if len(ims) == 3:
                    j = i - 1; g = np.linalg.inv(G[j]); b = _blobs(ims[1], ims[0], ims[2], g @ G[j - 1], g @ G[j + 1]); ims.pop(0)
                    F.append(z['frames'][j]); UV.append(b); R.append(_tf(G[j], b[:, :2].astype(float)) if len(b) else np.zeros((0, 2)))
                i += 1
            f, uv, tr = [], [], []
            for n, (_, t, ix) in enumerate(_arcs(R)):
                for a, k in zip(t, ix): f.append(F[a]); uv.append(UV[a][k, :2]); tr.append(n)
            _save(dst, frame=np.array(f, np.int32), uv=np.array(uv, np.float32).reshape(-1, 2), arco=np.array(tr, np.int32))
            print(f'[mov] {dst.name}: {i} fotogramas, {np.mean([len(u) for u in UV]):.1f} puntos/fotograma, {len(set(tr))} trayectorias, {time.time() - t0:.0f} s', flush=True)


def physical_arcs(f, u, sg, arc, C, L, W, fps, zmin=2.2, dmin=8.):
    """De las trayectorias por movimiento, solo las que caen como un balón (una cabeza o una bota van a altura casi constante)."""
    keep = np.zeros(len(f), bool)
    ks = []
    for a in np.unique(arc):
        k = np.flatnonzero(arc == a); k = k[np.argsort(f[k])]; s = np.maximum(sg[k] * 1.5, 2.5e-4); tt = (f[k] - f[k[0]]) / fps
        r = u[k] - np.c_[tt, np.ones(len(k))] @ np.linalg.lstsq(np.c_[tt, np.ones(len(k))], u[k], rcond=None)[0]
        if (r ** 2).sum() / s.min() ** 2 >= 25 * 6: ks.append((k, s))                              # si no, ningún trozo pasaría la prueba de la gravedad
    job = [(f[k] / fps, u[k], s, C, L, W) for k, s in ks]
    if len(job) > 25:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(4) as ex: res = list(ex.map(_segment, job, chunksize=4))
    else: res = map(_segment, job)
    for (k, s), (X, ty, sm) in zip(ks, res):
        for t in np.unique(sm[ty == 1]):
            m = (sm == t) & (ty == 1); i = k[m]
            if m.sum() < 6 or X[m][:, 2].max() < zmin or np.linalg.norm(X[m][-1, :2] - X[m][0, :2]) < dmin: continue
            g = fit_flight(f[i] / fps, u[i], s[m], C, L, W, (True, True), True)
            if g is None or g[0] / m.sum() > 3.5: continue
            # la gravedad se tiene que notar: una recta a velocidad constante debe encajar mucho peor
            tt = f[i] / fps - f[i[0]] / fps; e = u[i]; r = np.concatenate([(e[:, c] - np.polyval(np.polyfit(tt, e[:, c], 1), tt)) for c in range(3)])
            if (r ** 2).sum() / (s[m] ** 2).mean() / m.sum() < 25: continue
            keep[i] = True
    return keep



def build(cfg, od, parts, Hf, L, W, fps, pan):
    """Une el balón del std (match_ball) y el del panorámico (detections_*.npz) -> tabla con x, y, z. None si faltan datos.
    ``pan``: por parte, el diccionario del balón que lee match_track (frame, cam, xy, conf)."""
    import json
    import pandas as pd
    od = Path(od); js = od / 'setup' / 'auto_homography.json'
    todo = [b for p in parts for b, _, _ in chunks(od, p)]
    if not js.exists() or not all(b.with_name(b.name + x).exists() for b in todo for x in ('_det.npz', '_align.npz')):
        return None
    params = json.load(open(js, encoding='utf-8'))['params']; out = []; ns = 0
    for p, B in zip(parts, pan):
        F, U, S, K, N, mov = [], [], [], [], 0, []
        fr_p = np.concatenate([f for _, f, _ in chunks(od, p)]); C = camera_center(Hf.main_params(fr_p) or params)     # la posición de cámara de esta parte
        for base, fr, _ in chunks(od, p):
            z = np.load(base.with_name(base.name + '_det.npz')); a = np.load(base.with_name(base.name + '_align.npz')); H = field_H(a, Hf, L, W); N += len(fr)
            i = np.searchsorted(a['frames'], z['frame']); ok = (i < len(a['frames'])); ok[ok] = (a['frames'][i[ok]] == z['frame'][ok]) & np.isfinite(H[i[ok], 0, 0])
            ok &= (z['wh'] < 60).all(1); u, sg = rays(H[i[ok]], z['uv'][ok].astype(float), C)
            F.append(z['frame'][ok]); U.append(u); S.append(sg); K.append(z['conf'][ok])
            mv = base.with_name(base.name + '_mov.npz')
            if mv.exists():                                                                          # balón por alto, delante de la grada
                z = np.load(mv); i = np.searchsorted(a['frames'], z['frame']); ok = np.isfinite(H[i, 0, 0]); u, sg = rays(H[i[ok]], z['uv'][ok].astype(float), C)
                mov.append((z['frame'][ok], u, sg, z['arco'][ok] + 100000 * len(mov)))
        if mov:
            fm, um, sm, am = (np.concatenate(v) for v in zip(*mov)); k = physical_arcs(fm, um, sm, am, C, L, W, fps)
            F.append(fm[k]); U.append(um[k]); S.append(sm[k]); K.append(np.full(k.sum(), .55, np.float32))
        if len(B['frame']):
            u, sg = rays(Hf.stack(B['frame'], B['cam']), B['xy'].astype(float), C); F.append(B['frame']); U.append(u); S.append(sg); K.append(B['conf'])
        F, U, S, K = (np.concatenate(v) for v in (F, U, S, K)); o = np.argsort(F, kind='stable')
        r = locate(F[o].astype(int), U[o], S[o], K[o].astype(float), C, L, W, fps, N); r['tramo'] += ns; ns = r.tramo.max() + 1 if len(r) else ns; out.append(r)
    r = pd.concat(out, ignore_index=True).drop(columns='idx')
    # trayectorias poco fiables fuera (botas, camisetas): se prefiere quedarse sin balón a marcar otra cosa
    r = r[r.groupby('tramo').conf.transform('median') >= MIN_CONF_TRAMO].reset_index(drop=True)
    return r.assign(x_m=r.x_m.round(2), y_m=r.y_m.round(2), z_m=r.z_m.round(2), conf=r.conf.round(3))



def _main():
    import run_match as rm
    mode, conf, parts = sys.argv[1], sys.argv[2], sys.argv[3].split(',')
    cfg = rm.load_config(conf); od = Path(rm.out_dir(cfg)); (od / 'ball').mkdir(exist_ok=True)
    if mode == 'mov': run_mov(cfg, od, rm._abs(cfg['video_std']), parts)
    elif mode == 'det': run_det(cfg, od, rm._abs(cfg['video_std']), rm._abs(cfg['models']['ball']), parts, cfg['processing'].get('device', 0))
    else: run_align(cfg, od, rm._abs(cfg['video_std']), rm._abs(cfg['video_pan']), parts)


if __name__ == '__main__':
    _main()
