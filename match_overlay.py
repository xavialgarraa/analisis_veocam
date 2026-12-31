"""
match_overlay.py — marcas tácticas dibujadas SOBRE el vídeo que sigue la jugada (std), en vez de sobre las cámaras A/B.

Usa el encaje std -> campo que calcula la etapa `ball` (outputs/<m>/ball/*_align.npz): aro en el suelo por jugador,
línea de los 2 últimos del equipo que defiende, marca del balón, minimapa y rótulo con marcador y minuto.
"""
import unicodedata

import cv2
import numpy as np

import camera_motion
import match_analysis as ma
import match_ball as mb

RING_M = 0.75          # radio del aro en el suelo (m)


def bgr(h):
    h = h.lstrip('#')
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


def _plain(t):
    return unicodedata.normalize('NFKD', str(t)).encode('ascii', 'ignore').decode()


def camera_track(cfg, root, od, f0, f1):
    """frame analizado -> homografía campo -> píxel std (con el signo que distingue lo que queda delante)."""
    import json
    ab = lambda p: str(p if __import__('os').path.isabs(p) else root / p)
    HS = camera_motion.Homographies(ab(cfg['homography_a']), ab(cfg['homography_b']))
    L, W = cfg['field']['length'], cfg['field']['width']
    out = {}
    for part in ('t1', 't2', 'full'):
        if not (od / f'detections_{part}.npz').exists():
            continue
        for base, fr, _ in mb.chunks(od, part):
            al = base.with_name(base.name + '_align.npz')
            if not len(fr) or fr[-1] < f0 or fr[0] > f1 or not al.exists():
                continue
            z = np.load(al)
            z = {k: z[k] for k in z.files}
            H = mb.field_H(z, HS, L, W)
            for f, h in zip(z['frames'], H):
                if f0 - 6 <= f <= f1 + 6 and np.isfinite(h).all():
                    try:
                        out[int(f)] = np.linalg.inv(h) * np.sign(h[2] @ [960., 1000., 1.])
                    except np.linalg.LinAlgError:          # encaje degenerado (tramo dañado): sin marcas
                        pass
    js = od / 'setup' / 'auto_homography.json'
    params = json.load(open(js, encoding='utf-8'))['params']
    C = mb.camera_center(HS.main_params(np.arange(f0, f1)) or params)
    return out, C


def project(Hi, pts):
    q = np.c_[pts, np.ones(len(pts))] @ Hi.T
    ok = q[:, 2] > 1e-9
    uv = np.full((len(pts), 2), np.nan)
    uv[ok] = q[ok, :2] / q[ok, 2:]
    return uv


def _visible(uv, m=80):
    return np.isfinite(uv).all(1) & (uv[:, 0] > -m) & (uv[:, 0] < 1920 + m) & (uv[:, 1] > -m) & (uv[:, 1] < 1080 + m)


def ring(layer, Hi, C, x, y, col, radius=RING_M, th=4):
    """Aro apoyado en el césped (con su perspectiva), abierto por detrás para que no tape las piernas."""
    away = np.arctan2(y - C[1], x - C[0])                      # el hueco, del lado contrario a la cámara
    a = away + np.radians(np.linspace(45, 315, 40))
    uv = project(Hi, np.c_[x + radius * np.cos(a), y + radius * np.sin(a)])
    if not _visible(uv).all():
        return
    p = uv.astype(np.int32)
    cv2.polylines(layer, [p], False, (20, 20, 20), th + 3, cv2.LINE_AA)
    cv2.polylines(layer, [p], False, col, th, cv2.LINE_AA)


def diamond(layer, Hi, C, x, y, col, side=1.0, depth=2.0, th=4):
    """Portero: rombo apoyado en el césped."""
    u = np.array([x - C[0], y - C[1]]) / np.hypot(x - C[0], y - C[1])   # puntas hacia la cámara y a los lados: se ve rombo
    v, p0 = np.array([-u[1], u[0]]), np.array([x, y])
    uv = project(Hi, np.array([p0 + depth * u, p0 + side * v, p0 - depth * u, p0 - side * v]))
    if not _visible(uv).all():
        return
    p = uv.astype(np.int32)
    cv2.polylines(layer, [p], True, (20, 20, 20), th + 3, cv2.LINE_AA)
    cv2.polylines(layer, [p], True, col, th, cv2.LINE_AA)


def chip(img, text, org, scale=0.7, fg=(255, 255, 255), bg=(28, 22, 18), alpha=.82, th=2):
    text = _plain(text)
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 1)
    x, y = int(org[0]), int(org[1])
    x0, y0, x1, y1 = max(0, x), max(0, y - h - 10), min(img.shape[1], x + w + 20), min(img.shape[0], y + base + 6)
    if x1 <= x0 or y1 <= y0:
        return w + 20
    roi = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = cv2.addWeighted(np.full_like(roi, bg), alpha, roi, 1 - alpha, 0)
    cv2.putText(img, text, (x + 10, y - 2), cv2.FONT_HERSHEY_DUPLEX, scale, fg, 1, cv2.LINE_AA)
    return w + 20


def minimap(img, L, W, rows, ball, cols, Hi=None, w=430):
    h = int(w * W / L)
    x0, y0 = 1920 - w - 28, 1080 - h - 84              # debajo va la barra de dominancia
    roi = img[y0 - 8:y0 + h + 8, x0 - 8:x0 + w + 8]
    pan = np.full_like(roi, (34, 70, 40))
    P = lambda x, y: (int(8 + np.clip(x / L, 0, 1) * w), int(8 + np.clip(y / W, 0, 1) * h))
    white = (205, 215, 205)
    cv2.rectangle(pan, P(0, 0), P(L, W), white, 1, cv2.LINE_AA)
    cv2.line(pan, P(L / 2, 0), P(L / 2, W), white, 1, cv2.LINE_AA)
    cv2.circle(pan, P(L / 2, W / 2), int(9.15 / L * w), white, 1, cv2.LINE_AA)
    for a, b in ((0, 16.5), (L - 16.5, L)):
        cv2.rectangle(pan, P(a, W / 2 - 20.15), P(b, W / 2 + 20.15), white, 1, cv2.LINE_AA)
    if Hi is not None:                                     # lo que no sale en el vídeo, apenas más oscuro
        px, py = np.meshgrid(np.arange(pan.shape[1]), np.arange(pan.shape[0]))
        xy = np.c_[(px.ravel() - 8) / w * L, (py.ravel() - 8) / h * W]     # cada píxel del minimapa, en metros
        uv = project(Hi, xy)
        with np.errstate(invalid='ignore'):
            vis = ((uv[:, 0] >= 0) & (uv[:, 0] < 1920) & (uv[:, 1] >= 0) & (uv[:, 1] < 1080)).reshape(px.shape)
        mask = cv2.GaussianBlur(vis.astype(np.float32), (0, 0), 3, borderType=cv2.BORDER_REPLICATE)[..., None]
        pan = (pan * (.88 + .17 * mask)).clip(0, 255).astype(np.uint8)
    for r in rows.itertuples():
        c = cols.get(r.cls)
        if c is None:
            continue
        if r.cls.startswith('gk_'):
            u, v = P(r.x_m, r.y_m)
            q = np.array([[u, v - 10], [u + 10, v], [u, v + 10], [u - 10, v]], np.int32)
            cv2.fillConvexPoly(pan, q, c, cv2.LINE_AA)
            cv2.polylines(pan, [q], True, (255, 255, 255), 2, cv2.LINE_AA)
            continue
        cv2.circle(pan, P(r.x_m, r.y_m), 6, c, -1, cv2.LINE_AA)
        cv2.circle(pan, P(r.x_m, r.y_m), 6, (255, 255, 255), 1, cv2.LINE_AA)
    if ball is not None:
        cv2.circle(pan, P(ball[0], ball[1]), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(pan, P(ball[0], ball[1]), 6, (0, 0, 0), 1, cv2.LINE_AA)
    img[y0 - 8:y0 + h + 8, x0 - 8:x0 + w + 8] = cv2.addWeighted(pan, .95, roi, .05, 0)


def last_two(cfg, rows, ball, attacks_high_home):
    """(equipo que defiende ese lado, x de la media de sus 2 últimos) o None."""
    L = cfg['field']['length']
    own_home = (ball[0] < L / 2) == attacks_high_home
    side = 'home' if own_home else 'away'
    low = attacks_high_home == own_home                      # ese equipo defiende la portería de x=0
    xs = rows.loc[rows.cls == f'player_{side}', 'x_m'].values.astype(float)
    xs = np.sort(xs if low else L - xs)                      # distancia a su línea de fondo
    if len(xs) and not (rows.cls == f'gk_{side}').any() and xs[0] < 14 and (len(xs) < 2 or xs[1] - xs[0] > 3):
        xs = xs[1:]                                          # el más hundido es el portero sin reconocer
    if len(xs) < 6:
        return None
    d = float(xs[:2].mean())
    return own_home, d if low else L - d


def goal_moment(cfg, g, dfb, fps):
    """Fotograma del gol. Si no está anotado a mano, la entrada del balón en la portería antes del saque de centro."""
    k = g.get('kickoff_frame')
    if g.get('exacto') or not k or not len(dfb):
        return g['goal_frame']
    L, W = cfg['field']['length'], cfg['field']['width']
    b = dfb[(dfb.frame > k - 90 * fps) & (dfb.frame < k - 10 * fps)]
    b = b[((b.x_m < 3) | (b.x_m > L - 3)) & ((b.y_m - W / 2).abs() < 4) & (b.get('z_m', 0) < 2.6)]
    fr = np.sort(b.frame.values)
    if len(fr) < 3:
        return g['goal_frame']
    start = np.flatnonzero(np.r_[True, np.diff(fr) > fps])      # inicio de cada estancia en la portería
    size = np.diff(np.r_[start, len(fr)])
    good = start[size >= 3]
    return int(fr[good[-1]]) if len(good) else g['goal_frame']


def dominance_bar(img, v, home, away, w=430, h=46):
    """v en [-1, 1] (positivo = local). El color de cada equipo ocupa su lado, como en el rótulo: local a la izquierda."""
    x0, y0 = 1920 - w - 36, 1080 - h - 30
    roi = img[y0:y0 + h, x0:x0 + w + 16]
    img[y0:y0 + h, x0:x0 + w + 16] = cv2.addWeighted(np.full_like(roi, (28, 22, 18)), .97, roi, .03, 0)
    bx, by = x0 + 8, y0 + 24
    cut = bx + int(w * (0.5 + 0.5 * np.clip(v, -1, 1)))
    cv2.rectangle(img, (bx, by), (cut, by + 14), home, -1)
    cv2.rectangle(img, (cut, by), (bx + w, by + 14), away, -1)
    cv2.line(img, (bx + w // 2, by - 4), (bx + w // 2, by + 18), (255, 255, 255), 2, cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize('DOMINANCIA', cv2.FONT_HERSHEY_DUPLEX, .5, 1)
    cv2.putText(img, 'DOMINANCIA', (bx + (w - tw) // 2, y0 + 17), cv2.FONT_HERSHEY_DUPLEX, .5, (230, 230, 230), 1, cv2.LINE_AA)


def draw(img, cfg, Hi, C, rows, ball, attacks_high_home, clock, score, line=None, dom=None):
    """Pinta las marcas sobre un fotograma std de 1920x1080. ``ball``: (x, y, z) en metros o None."""
    L, W = cfg['field']['length'], cfg['field']['width']
    home, away = bgr(cfg['colors']['home']), bgr(cfg['colors']['away'])
    cols = {'player_home': home, 'gk_home': home, 'player_away': away, 'gk_away': away,
            'referee': bgr(cfg['colors'].get('referee', '#ffd60a'))}
    if Hi is not None:
        layer = img.copy()
        if line is not None:                                # línea del equipo que defiende ese lado
            own_home, x = line
            col = home if own_home else away
            uv = project(Hi, np.c_[np.full(60, x), np.linspace(0, W, 60)])
            uv = uv[_visible(uv)]
            if len(uv) > 1:
                pts = uv.astype(np.int32)
                if max(col) - min(col) < 60:                # equipación blanca o gris: discontinua, para no confundirla con las del campo
                    for i in range(0, len(pts) - 1, 3):
                        cv2.polylines(layer, [pts[i:i + 3]], False, (255, 235, 215), 7, cv2.LINE_AA)
                else:
                    cv2.polylines(layer, [pts], False, col, 5, cv2.LINE_AA)
        img[:] = cv2.addWeighted(layer, .28, img, .72, 0)              # línea tenue: orienta sin tapar el juego
        layer = img.copy()
        for r in rows.itertuples():
            if r.cls.startswith('gk_'):
                diamond(layer, Hi, C, float(r.x_m), float(r.y_m), cols[r.cls])
            elif r.cls in cols:
                ring(layer, Hi, C, float(r.x_m), float(r.y_m), cols[r.cls])
        img[:] = cv2.addWeighted(layer, .9, img, .1, 0)
        if ball is not None:
            z = min(float(ball[2]), C[2] - 1)                # proyección al suelo vista desde la cámara
            g = C[:2] + (np.array(ball[:2]) - C[:2]) * C[2] / (C[2] - z)
            uv = project(Hi, g[None])
            if _visible(uv, 0)[0]:
                u, v = uv[0].astype(int)
                tri = np.array([[u - 11, v - 34], [u + 11, v - 34], [u, v - 16]], np.int32)
                cv2.fillConvexPoly(img, tri, (255, 255, 255), cv2.LINE_AA)
                cv2.polylines(img, [tri], True, (0, 0, 0), 2, cv2.LINE_AA)
    minimap(img, L, W, rows, ball, cols, Hi)
    if dom is not None:
        dominance_bar(img, dom, home, away)
    x = 28
    x += chip(img, cfg['home_team'], (x, 62), 0.95, bg=home, fg=(20, 20, 20) if sum(home) > 380 else (255, 255, 255), alpha=.95)
    x += chip(img, score, (x, 62), 0.95, alpha=.95)
    x += chip(img, cfg['away_team'], (x, 62), 0.95, bg=away, fg=(20, 20, 20) if sum(away) > 380 else (255, 255, 255), alpha=.95)
    chip(img, clock, (x + 8, 62), 0.95)
    return img


def render(cfg, root, od, d, f0, n, path, preset='medium', crf=25, min_track=1 / 12):
    """Clip con marcas sobre el vídeo std. False si ese tramo no tiene encaje de cámara (balón ampliado)."""
    import shutil
    import subprocess
    import match_clips as mc
    df, dfb, fps, meta = ma.load_frames(cfg, d)
    track, C = camera_track(cfg, root, od, f0, f0 + n)
    if len(track) < n * min_track:
        return False
    keys = np.array(sorted(track))
    import match_goals as mg
    goals = mg.load(od)
    when = [goal_moment(cfg, g, dfb, fps) for g in goals]
    seen = -10 ** 9                                          # último fotograma con balón
    shown = None                                             # (equipo, x) de la línea, suavizada
    seg = mc._densify(df[(df.frame >= f0) & (df.frame < f0 + n)])
    groups = {f: g for f, g in seg.groupby('frame')}
    ball = mc._ball_interp(dfb.drop_duplicates('frame'), f0, f0 + n, fps) if len(dfb) else {}
    height = dfb.drop_duplicates('frame').set_index('frame')['z_m'].sort_index() if 'z_m' in dfb else None
    minute = ma.match_minute_fn(meta, fps)
    import pandas as pd
    csv = od / 'metrics' / 'dominance_total.csv'
    dom = pd.read_csv(csv)[['frame', 'dom_smooth']].dropna().sort_values('frame') if csv.exists() else None
    iv = meta.get('match_intervals')
    std = cfg['video_std']
    from video_io import Reader
    cap = Reader(root / std, f0)
    last = cap.black()
    roto = -10 ** 9                      # último fotograma dañado
    proc = subprocess.Popen([shutil.which('ffmpeg'), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '1920x1080',
                             '-r', f'{fps:.3f}', '-i', '-', '-an', '-c:v', 'libx264', '-preset', preset, '-crf', str(crf),
                             '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)
    for f in range(f0, f0 + n):
        ok, img = cap.read(f)
        if not ok:
            break
        if img is None:                      # tramo dañado: se mantiene el último fotograma bueno
            img = last.copy()
            roto = f
        else:
            last = img.copy()
        if img.shape[1] != 1920:
            img = cv2.resize(img, (1920, 1080))
        j = np.searchsorted(keys, f)
        a, b = keys[max(0, j - 1)], keys[min(j, len(keys) - 1)]
        Hi = None
        if min(abs(f - a), abs(b - f)) <= 9:
            t = 0 if b == a else np.clip((f - a) / (b - a), 0, 1)
            Hi = track[a] / np.linalg.norm(track[a]) * (1 - t) + track[b] / np.linalg.norm(track[b]) * t
        if f - roto <= 45:                   # imagen congelada o recién recuperada: sin marcas sobre el campo
            Hi = None
        p = ball.get(f)
        if p is not None:
            z = float(np.interp(f, height.index.values, height.values)) if height is not None else 0.11
            p = (p[0], p[1], z)
        hi = bool(cfg['home_attacks_left']) == (iv is None or f < iv[1][0])
        m = float(minute(f))
        rows = groups.get(f, seg.iloc[:0])
        if p is not None:
            seen = f
        now = last_two(cfg, rows, p, hi) if p is not None else None
        if now:
            shown = now if not shown or shown[0] != now[0] else (now[0], shown[1] + .08 * (now[1] - shown[1]))
        done = [g for g, w in zip(goals, when) if w + fps <= f]
        score = ' - '.join(done[-1]['score'].split('-')) if done else '0 - 0'
        draw(img, cfg, Hi, C, rows, p, hi, f'{int(m):02d}:{int(m % 1 * 60):02d}', score, shown if f - seen <= 2 * fps else None,
             None if dom is None or not len(dom) else float(np.interp(f, dom.frame.values, dom.dom_smooth.values)))
        proc.stdin.write(img.tobytes())
    cap.release()
    proc.stdin.close()
    proc.wait()
    return True
