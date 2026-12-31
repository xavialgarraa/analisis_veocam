"""
match_clips.py — clips de vídeo del análisis táctico (para publicar / presentar).

Estilos (configs: clips.style):
  broadcast : vídeo estándar del partido (izquierda) + panel táctico (derecha)
  panoramic : las DOS cámaras del vídeo PANORÁMICO corregido (A arriba, B abajo; es lo que procesa el sistema),
              con elipse de equipo e ID sobre cada jugador (+ panel táctico). Es la mejor evidencia: sin desfase
              de sincronización y no necesita el vídeo estándar. Si no hay vídeo estándar, 'broadcast' cae a este.
  panoramic_follow : cámara virtual 1280x720 sobre el panorámico que sigue el balón (más detalle, una sola cámara).
  tactical  : solo la vista cenital con estelas, líneas defensivas y marcador de dominancia

Los clips se definen a mano (clips.list: [{name, start_min, seconds}]) o se eligen
automáticamente (clips.n_auto) donde más detecciones de balón hay.
Se codifican en H.264 (ffmpeg) para reproducirse en cualquier navegador/PowerPoint.
"""
import unicodedata
import json
import shutil
import subprocess
from pathlib import Path

import camera_motion
import cv2
import numpy as np
import pandas as pd

import match_analysis as ma

BG = (20, 10, 5)             # BGR del fondo oscuro de la memoria
GRASS_A, GRASS_B = (38, 61, 23), (43, 70, 27)
CLS_COL = {  # BGR
    'player_home': None, 'player_away': None,
    'referee': (0, 215, 255), 'unknown': (150, 150, 150),
}


def _other_col(cls):
    return CLS_COL.get(cls) or (150, 150, 150)


def _label(gid, cls):
    return 'POR' if str(cls).startswith('gk') else str(int(gid) % 100000)


def _hex_bgr(h):
    h = h.lstrip('#')
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


class Pitch:
    """Vista cenital cacheada: fondo con líneas + conversión metros -> píxeles."""

    def __init__(self, L, A, w, h, margin_m=3.0):
        self.L, self.A, self.w, self.h = L, A, w, h
        self.s = min(w / (L + 2 * margin_m), h / (A + 2 * margin_m))
        self.ox = (w - L * self.s) / 2
        self.oy = (h - A * self.s) / 2
        bg = np.full((h, w, 3), BG, np.uint8)
        x0, y0, x1, y1 = [int(v) for v in (self.ox, self.oy, self.ox + L * self.s, self.oy + A * self.s)]
        bands = 10
        for i in range(bands):
            xa, xb = x0 + (x1 - x0) * i // bands, x0 + (x1 - x0) * (i + 1) // bands
            cv2.rectangle(bg, (xa, y0), (xb, y1), GRASS_A if i % 2 == 0 else GRASS_B, -1)
        P = lambda x, y: (int(self.ox + x * self.s), int(self.oy + y * self.s))
        c = (235, 235, 235)
        t = max(1, int(self.s * 0.12))
        cv2.rectangle(bg, P(0, 0), P(L, A), c, t, cv2.LINE_AA)
        cv2.line(bg, P(L / 2, 0), P(L / 2, A), c, t, cv2.LINE_AA)
        cv2.circle(bg, P(L / 2, A / 2), int(9.15 * self.s), c, t, cv2.LINE_AA)
        cv2.circle(bg, P(L / 2, A / 2), max(2, t), c, -1, cv2.LINE_AA)
        for sx, d in ((0, 1), (L, -1)):
            cv2.rectangle(bg, P(sx, A / 2 - 20.16), P(sx + d * 16.5, A / 2 + 20.16), c, t, cv2.LINE_AA)
            cv2.rectangle(bg, P(sx, A / 2 - 9.16), P(sx + d * 5.5, A / 2 + 9.16), c, t, cv2.LINE_AA)
            cv2.circle(bg, P(sx + d * 11, A / 2), max(2, t), c, -1, cv2.LINE_AA)
            cv2.ellipse(bg, P(sx + d * 11, A / 2), (int(9.15 * self.s),) * 2, 0,
                        -53 if d == 1 else 127, 53 if d == 1 else 233, c, t, cv2.LINE_AA)
        self.bg = bg

    def P(self, x, y):
        return int(self.ox + x * self.s), int(self.oy + y * self.s)


def _clip_windows(cfg, d, meta, fps):
    """Ventanas (name, f_start, n_frames) de clips manuales + automáticos."""
    cl = cfg['clips']
    n = int(cl['seconds'] * fps)
    out = []
    for c in cl.get('list') or []:
        fs = int(round(float(c['start_min']) * 60 * fps))
        out.append((c['name'], fs, int(float(c.get('seconds', cl['seconds'])) * fps)))
    if cl.get('n_auto', 0) > 0:
        fr = pd.DataFrame(d['ball_records'])
        if len(fr):
            iv = meta.get('match_intervals') or [(meta['start_frame'], meta['end_frame'])]
            step = max(int(fps), n // 4)
            cands = []
            for k, (s, e) in enumerate(iv):
                for fs in range(s, max(s, e - n), step):
                    sub = fr[(fr['frame'] >= fs) & (fr['frame'] < fs + n)]
                    cands.append((len(sub), fs, k))
            cands.sort(reverse=True)
            chosen = []
            for sc, fs, k in cands:
                if all(abs(fs - c[1]) >= n for c in chosen):
                    chosen.append((sc, fs, k))
                if len(chosen) >= cl['n_auto']:
                    break
            for i, (sc, fs, k) in enumerate(sorted(chosen, key=lambda c: c[1])):
                out.append((f'auto_{i+1}_T{k+1}_min{int(fs/fps/60)}', fs, n))
    return out


def _densify(seg, max_gap=9):
    """Si se analizó 1 de cada N fotogramas, interpola posiciones para que el vídeo se vea fluido."""
    import pipeline_core as core
    if not len(seg) or core.frame_step(seg['frame'].values) < 1.5:
        return seg
    out = []
    for _, g in seg.sort_values('frame').groupby('gid', sort=False):
        f = g['frame'].values
        full = np.arange(f[0], f[-1] + 1)
        j = np.searchsorted(f, full, 'left').clip(0, len(f) - 1)
        prev = np.where(f[j] == full, j, np.maximum(j - 1, 0))
        ok = (f[j] - f[prev]) <= max_gap
        h = g.iloc[prev].reset_index(drop=True)
        h['frame'] = full
        for c in ('x_m', 'y_m', 'speed_ms'):
            h[c] = np.interp(full, f, g[c].values)
        out.append(h[ok])
    return pd.concat(out, ignore_index=True)


def _ball_interp(dfb, f0, f1, fps, max_gap_s=1.5):
    """Posición del balón por frame, interpolada entre detecciones cercanas."""
    b = dfb[(dfb['frame'] >= f0 - int(max_gap_s * fps)) & (dfb['frame'] <= f1 + int(max_gap_s * fps))]
    b = b.drop_duplicates('frame').sort_values('frame')
    res = {}
    if len(b) == 0:
        return res
    fr, bx, by = b['frame'].values, b['x_m'].values, b['y_m'].values
    for f in range(f0, f1):
        j = np.searchsorted(fr, f)
        if j < len(fr) and fr[j] == f:
            res[f] = (bx[j], by[j], True)
        elif 0 < j < len(fr) and fr[j] - fr[j - 1] <= max_gap_s * fps:
            t = (f - fr[j - 1]) / (fr[j] - fr[j - 1])
            res[f] = (bx[j - 1] + t * (bx[j] - bx[j - 1]), by[j - 1] + t * (by[j] - by[j - 1]), False)
    return res


def _def_line_x(xs, attacks_high):
    """x absoluta de la línea defensiva = media de los 3 jugadores de campo más retrasados (core.DEF_LINE_RANK; las métricas además suavizan con mediana temporal)."""
    k = core_rank()
    if len(xs) < k:
        return None
    s = np.sort(xs)
    return float(s[:k].mean() if attacks_high else s[-k:].mean())


def core_rank():
    import pipeline_core as core
    return core.DEF_LINE_RANK


def _text(img, txt, org, scale=0.6, col=(235, 235, 235), th=1, bold=False):
    # las letras de OpenCV no tienen acentos: 'Palamós' saldría como 'Palam??s'
    txt = unicodedata.normalize('NFKD', str(txt)).encode('ascii', 'ignore').decode()
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th + (1 if bold else 0), cv2.LINE_AA)


class _PanSource:
    """
    Cámara virtual sobre el vídeo PANORÁMICO (el mismo que procesa el sistema), en vez del vídeo estándar.

    - Sin desfase de sincronización: es exactamente el frame que se analizó.
    - Usa la misma corrección (descompresión + undistort) que el detector, así que la evidencia es
      literalmente lo que "ve" el sistema.
    - Sigue el balón (o el centroide de los jugadores) con un recorte de 1280x720 a resolución nativa y dibuja sobre
      cada jugador una elipse del color de su equipo con su ID (proyección inversa de las posiciones en metros).
    """
    CW, CH, OUT_W, OUT_H = 1280, 720, 1280, 720

    def __init__(self, cfg, meta, f0, mode='both'):
        self.mode = mode                   # 'both' = cámaras A y B apiladas; 'follow' = recorte que sigue el balón
        import pipeline_core as core
        root = Path(__file__).resolve().parent
        ab = lambda p: Path(p) if Path(p).is_absolute() else root / p
        self.core = core
        try:
            import torch
            if torch.cuda.is_available():
                import fast_preprocess
                fast_preprocess.install(core, 'cuda')
        except Exception:
            pass
        self.HS = camera_motion.Homographies(ab(cfg['homography_a']), ab(cfg['homography_b']))
        self.f = f0
        self._orient(f0)
        self.cap = cv2.VideoCapture(str(ab(cfg['video_pan'])))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        self.limite = float(meta.get('limite_x') or cfg.get('limite_x') or cfg['field']['length'] / 2)
        self.cam = None
        self.c = None                      # centro suavizado del recorte (px)
        self._init = False

    def _orient(self, f):
        a, b = self.HS.at(f)
        self.Hi = {'A': np.linalg.inv(a), 'B': np.linalg.inv(b)}

    def opened(self):
        return self.cap.isOpened()

    def _proj(self, cam, x, y):
        p = self.Hi[cam] @ np.array([x, y, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def frame(self, rows, ball, home_c, away_c):
        ok, f = self.cap.read()
        if not ok:
            return None
        self._orient(self.f); self.f += 1
        hh = f.shape[0] // 2
        if not self._init:
            self.core.init_undistort_maps(hh, f.shape[1])
            self._init = True
        if self.mode == 'both':
            return self._frame_both(f, hh, rows, ball, home_c, away_c)
        xs = rows['x_m'].astype(float).values if len(rows) else np.array([])
        if ball is not None:
            tx, ty = float(ball[0]), float(ball[1])
        elif len(xs):
            tx, ty = float(np.median(xs)), float(rows['y_m'].astype(float).median())
        else:
            tx = ty = None
        if tx is not None:                  # elección de cámara con histéresis de 3 m en la costura
            if self.cam is None:
                self.cam = 'A' if tx < self.limite else 'B'
            elif self.cam == 'A' and tx > self.limite + 3:
                self.cam = 'B'
            elif self.cam == 'B' and tx < self.limite - 3:
                self.cam = 'A'
        cam = self.cam or 'A'
        half = f[:hh] if cam == 'A' else f[hh:]
        img = self.core.preprocess_half(half, 'left' if cam == 'A' else 'right')
        H, W = img.shape[:2]
        for r in rows.itertuples():         # elipses de equipo + ID
            px, py = self._proj(cam, float(r.x_m), float(r.y_m))
            if not (0 <= px < W and 0 <= py < H):
                continue
            col = (home_c if r.cls in ('player_home', 'gk_home') else away_c if r.cls in ('player_away', 'gk_away')
                   else _other_col(r.cls))
            c = (int(px), int(py))
            cv2.ellipse(img, c, (17, 7), 0, 0, 360, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.ellipse(img, c, (17, 7), 0, 0, 360, col, 3, cv2.LINE_AA)
            _text(img, _label(r.gid, r.cls), (c[0] - 12, c[1] + 24), 0.55, (255, 255, 255), 1)
        if ball is not None:
            bx, by = self._proj(cam, float(ball[0]), float(ball[1]))
            if 0 <= bx < W and 0 <= by < H:
                cv2.circle(img, (int(bx), int(by)), 11, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.circle(img, (int(bx), int(by)), 11, (255, 255, 255), 2, cv2.LINE_AA)
        # recorte que sigue la acción
        if tx is not None:
            tgt = np.array(self._proj(cam, tx, ty))
            self.c = tgt if self.c is None else 0.85 * self.c + 0.15 * tgt
        c = self.c if self.c is not None else np.array([W / 2, H / 2])
        x0 = int(np.clip(c[0] - self.CW / 2, 0, W - self.CW))
        y0 = int(np.clip(c[1] - self.CH / 2, 0, H - self.CH))
        crop = img[y0:y0 + self.CH, x0:x0 + self.CW]
        return cv2.resize(crop, (self.OUT_W, self.OUT_H), interpolation=cv2.INTER_AREA)

    def _draw_cam(self, img, cam, rows, ball, home_c, away_c):
        H, W = img.shape[:2]
        for r in rows.itertuples():
            if cam not in str(getattr(r, 'cam', cam)):          # 'A', 'B' o 'AB' (lo ven las dos)
                continue
            px, py = self._proj(cam, float(r.x_m), float(r.y_m))
            if not (0 <= px < W and 0 <= py < H):
                continue
            col = (home_c if r.cls in ('player_home', 'gk_home') else away_c if r.cls in ('player_away', 'gk_away')
                   else _other_col(r.cls))
            c = (int(px), int(py))
            cv2.ellipse(img, c, (20, 8), 0, 0, 360, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.ellipse(img, c, (20, 8), 0, 0, 360, col, 4, cv2.LINE_AA)
            _text(img, _label(r.gid, r.cls), (c[0] - 16, c[1] + 30), 0.8, (255, 255, 255), 2)
        if ball is not None:
            bx, by = self._proj(cam, float(ball[0]), float(ball[1]))
            if 0 <= bx < W and 0 <= by < H:
                cv2.circle(img, (int(bx), int(by)), 14, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.circle(img, (int(bx), int(by)), 14, (255, 255, 255), 3, cv2.LINE_AA)

    def _frame_both(self, f, hh, rows, ball, home_c, away_c):
        out = []
        for cam, half, side in (('A', f[:hh], 'left'), ('B', f[hh:], 'right')):
            img = self.core.preprocess_half(half, side)
            self._draw_cam(img, cam, rows, ball, home_c, away_c)
            img = cv2.resize(img, (self.OUT_W, self.OUT_W // 2), interpolation=cv2.INTER_AREA)
            _text(img, f'Camara {cam}', (14, 30), 0.8, (255, 255, 255), 2, True)
            out.append(img)
        return np.vstack(out)

    def close(self):
        self.cap.release()


def draw_pitch_frame(pitch, rows, ball, trails, home_c, away_c, attacks_high_home, f_minute, cfg, dom, bar_w=None):
    img = pitch.bg.copy()
    # estelas
    for gid, pts in trails.items():
        if len(pts) < 2:
            continue
        col = pts[-1][2]
        for i in range(1, len(pts)):
            a = i / len(pts)
            c = tuple(int(BG[k] * (1 - a) + col[k] * a) for k in range(3))
            cv2.line(img, pitch.P(*pts[i - 1][:2]), pitch.P(*pts[i][:2]), c, 2, cv2.LINE_AA)
    # líneas defensivas
    for team_cls, col, high in (('player_home', home_c, attacks_high_home), ('player_away', away_c, not attacks_high_home)):
        xs = rows.loc[(rows['cls'] == team_cls) & (rows['y_m'] < pitch.A - 0.05), 'x_m'].values   # sin gente de la banda
        x = _def_line_x(xs, high)
        if x is not None:
            for y in range(0, int(pitch.A), 3):
                cv2.line(img, pitch.P(x, y), pitch.P(x, min(y + 1.6, pitch.A)), col, 1, cv2.LINE_AA)
    r = max(5, int(pitch.s * 0.85))
    for row in rows.itertuples():
        col = (home_c if row.cls in ('player_home', 'gk_home') else away_c if row.cls in ('player_away', 'gk_away')
               else _other_col(row.cls))
        p = pitch.P(row.x_m, row.y_m)
        if row.cls in ('gk_home', 'gk_away'):      # portero: rombo
            dia = np.array([[p[0], p[1] - r - 2], [p[0] + r + 2, p[1]], [p[0], p[1] + r + 2], [p[0] - r - 2, p[1]]], np.int32)
            cv2.fillConvexPoly(img, dia, col, cv2.LINE_AA)
            cv2.polylines(img, [dia], True, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.circle(img, p, r, col, -1, cv2.LINE_AA)
            cv2.circle(img, p, r, (255, 255, 255), 1, cv2.LINE_AA)
        if pitch.s > 8:
            _text(img, _label(row.gid, row.cls), (p[0] - 6, p[1] - r - 2), 0.38, (240, 240, 240))
    if ball is not None:
        p = pitch.P(ball[0], ball[1])
        cv2.circle(img, p, max(4, r - 2), (53, 107, 255), -1 if ball[2] else 2, cv2.LINE_AA)
        cv2.circle(img, p, max(4, r - 2), (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _panel(w, h, cfg, minute, dom_now, dom_hist, home_c, away_c, share):
    img = np.full((h, w, 3), BG, np.uint8)
    mm, ss = int(minute), int((minute % 1) * 60)
    _text(img, f"{mm:02d}:{ss:02d}", (16, 52), 1.5, (255, 255, 255), 2, True)
    x = 16
    for txt, col, sc in ((cfg['home_team'], home_c, 0.7), ('  vs  ', (200, 200, 200), 0.55), (cfg['away_team'], away_c, 0.7)):
        _text(img, txt, (x, 92), sc, col, 1, sc > 0.6)
        x += cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, sc, 2)[0][0]
    # barra de dominancia
    bx0, bx1, by = 16, w - 16, 150
    cv2.putText(img, 'DOMINANCIA', (bx0, by - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 165, 190), 1, cv2.LINE_AA)
    cv2.rectangle(img, (bx0, by), (bx1, by + 22), (60, 45, 30), -1)
    mid = (bx0 + bx1) // 2
    v = float(np.clip(dom_now, -1, 1))
    if v >= 0:
        cv2.rectangle(img, (mid, by), (mid + int(v * (bx1 - mid)), by + 22), home_c, -1)
    else:
        cv2.rectangle(img, (mid + int(v * (mid - bx0)), by), (mid, by + 22), away_c, -1)
    cv2.line(img, (mid, by - 4), (mid, by + 26), (255, 255, 255), 1)
    # mini-serie
    if len(dom_hist) > 2:
        y0, y1 = by + 60, h - 24
        cv2.rectangle(img, (bx0, y0), (bx1, y1), (35, 22, 12), -1)
        cv2.line(img, (bx0, (y0 + y1) // 2), (bx1, (y0 + y1) // 2), (90, 80, 70), 1)
        arr = np.array(dom_hist[-300:])
        xs = np.linspace(bx0, bx1, len(arr))
        ys = (y0 + y1) / 2 - np.clip(arr, -1, 1) * (y1 - y0) / 2
        cv2.polylines(img, [np.stack([xs, ys], 1).astype(np.int32)], False, (255, 255, 255), 1, cv2.LINE_AA)
    if share:
        _text(img, f"Territorio {share[0]:.0f}% - {share[1]:.0f}%", (bx0, by + 46), 0.5, (200, 210, 230))
    return img


def render_clip(cfg, d, meta, name, f0, n, outdir, dom_df, fps, style):
    fl, fw = cfg['field']['length'], cfg['field']['width']
    home_c, away_c = _hex_bgr(cfg['colors']['home']), _hex_bgr(cfg['colors']['away'])
    CLS_COL['referee'] = _hex_bgr(cfg['colors'].get('referee', '#ffd60a'))
    df = pd.DataFrame(d['frame_records'])
    df = ma.apply_gk_manual(df, cfg.get('gk_manual'))
    seg = df[(df['frame'] >= f0) & (df['frame'] < f0 + n)]
    if seg.empty:
        print(f'[clip] {name}: sin datos en esa ventana'); return None
    dfb = pd.DataFrame(d['ball_records'])
    ball = _ball_interp(dfb, f0, f0 + n, fps) if len(dfb) else {}
    seg = _densify(seg)
    groups = {f: g for f, g in seg.groupby('frame')}
    iv = meta.get('match_intervals')
    hal = bool(cfg['home_attacks_left'])
    minute_fn = ma.match_minute_fn(meta, fps)
    dom_map = None
    if dom_df is not None and len(dom_df):                    # una fila por fotograma analizado -> se interpola entre ellas
        dd = dom_df[['frame', 'dom_smooth']].dropna().sort_values('frame')
        full = np.arange(f0, f0 + n)
        near = np.abs(dd['frame'].values[np.clip(np.searchsorted(dd['frame'].values, full), 0, len(dd) - 1)] - full) <= 3 * fps
        dom_map = pd.Series(np.where(near, np.interp(full, dd['frame'].values, dd['dom_smooth'].values), np.nan), index=full)

    std_path = cfg.get('video_std')
    cap = None
    pan = None
    if style == 'broadcast' and std_path:
        p = Path(std_path)
        p = p if p.is_absolute() else Path(__file__).resolve().parent / p
        cap = cv2.VideoCapture(str(p))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    if style in ('panoramic', 'panoramic_follow') or (style == 'broadcast' and not (cap is not None and cap.isOpened())):
        pan = _PanSource(cfg, meta, f0, 'follow' if style == 'panoramic_follow' else 'both')   # el panorámico siempre existe
        if not pan.opened():
            pan = None
    if pan is not None:
        style = 'panoramic'
    else:
        style = 'broadcast' if cap is not None and cap.isOpened() else 'tactical'
    two_cams = pan is not None and pan.mode == 'both'
    if style in ('broadcast', 'panoramic'):
        W, H = (1920, 1280) if two_cams else (1920, 720)
        pitch = Pitch(fl, fw, 640, 400)
        vid_w, vid_h = (1280, 1280) if two_cams else (1280, 720)
    else:
        W, H = 1280, 800
        pitch = Pitch(fl, fw, 1280, 700)

    outp = outdir / f'{name}.mp4'
    ff = shutil.which('ffmpeg')
    if ff:
        proc = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}',
                                 '-r', f'{fps:.3f}', '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'medium',
                                 '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(outp)],
                                stdin=subprocess.PIPE)
        write = lambda fr: proc.stdin.write(fr.tobytes())
    else:
        vw = cv2.VideoWriter(str(outp), cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
        write = vw.write
    trails, dom_hist = {}, []
    for k in range(n):
        f = f0 + k
        rows = groups.get(f)
        if rows is None:
            rows = pd.DataFrame(columns=seg.columns)
        high = hal if (iv is None or f < iv[1][0]) else (not hal)
        for r in rows.itertuples():
            col = (home_c if r.cls in ('player_home', 'gk_home') else away_c if r.cls in ('player_away', 'gk_away')
                   else _other_col(r.cls))
            tr = trails.setdefault(r.gid, [])
            tr.append((r.x_m, r.y_m, col))
            if len(tr) > int(fps * 2):
                tr.pop(0)
        cur = set(rows['gid'])
        for g in [g for g in trails if g not in cur]:     # jugador no visible: se borra su estela
            trails.pop(g)
        dn = float(dom_map.get(f, np.nan)) if dom_map is not None else 0.0
        dn = 0.0 if np.isnan(dn) else dn
        dom_hist.append(dn)
        pf = draw_pitch_frame(pitch, rows, ball.get(f), trails, home_c, away_c, high, minute_fn(f), cfg, dn)
        mnt = float(minute_fn(f))
        n_h = int((rows['cls'] == 'player_home').sum()); n_a = int((rows['cls'] == 'player_away').sum())
        att_h = int((rows.loc[rows['cls'] == 'player_home', 'x_m'] > fl / 2).sum() if high
                    else (rows.loc[rows['cls'] == 'player_home', 'x_m'] < fl / 2).sum())
        att_a = int((rows.loc[rows['cls'] == 'player_away', 'x_m'] < fl / 2).sum() if high
                    else (rows.loc[rows['cls'] == 'player_away', 'x_m'] > fl / 2).sum())
        share = (100 * att_h / max(att_h + att_a, 1), 100 * att_a / max(att_h + att_a, 1)) if (att_h + att_a) else None
        if style in ('broadcast', 'panoramic'):
            if style == 'panoramic':
                frm = pan.frame(rows, ball.get(f), home_c, away_c)
                if frm is None:
                    break
            else:
                ok, frm = cap.read()
                if not ok:
                    break
                frm = cv2.resize(frm, (vid_w, vid_h), interpolation=cv2.INTER_AREA)
            canvas = np.full((H, W, 3), BG, np.uint8)
            canvas[:vid_h, :vid_w] = frm
            canvas[:400, vid_w:] = pf
            canvas[400:, vid_w:] = _panel(640, H - 400, cfg, mnt, dn, dom_hist, home_c, away_c, share)
        else:
            canvas = np.full((H, W, 3), BG, np.uint8)
            canvas[100:800, :] = pf
            canvas[:100, :] = _panel(1280, 100, cfg, mnt, dn, [], home_c, away_c, None)[:100]
            _text(canvas, f"{int(mnt):02d}:{int((mnt % 1) * 60):02d}  {cfg['home_team']} vs {cfg['away_team']}",
                  (16, 40), 0.9, (255, 255, 255), 2, True)
            cv2.rectangle(canvas, (0, 52), (W, 100), BG, -1)
            v = float(np.clip(dn, -1, 1)); mid = W // 2
            cv2.rectangle(canvas, (16, 62), (W - 16, 84), (60, 45, 30), -1)
            if v >= 0:
                cv2.rectangle(canvas, (mid, 62), (mid + int(v * (W - 16 - mid)), 84), home_c, -1)
            else:
                cv2.rectangle(canvas, (mid + int(v * (mid - 16)), 62), (mid, 84), away_c, -1)
            cv2.line(canvas, (mid, 58), (mid, 88), (255, 255, 255), 1)
        write(canvas)
    if cap is not None:
        cap.release()
    if pan is not None:
        pan.close()
    if ff:
        proc.stdin.close(); proc.wait()
    else:
        vw.release()
    return outp


def _goal_windows(cfg, od, meta, fps, dfb=None):
    """Un clip por gol (metrics/goals.json). Con el instante comprobado (`exacto: true`): 18 s antes y 10 s después.
    El instante detectado se desvía hasta un minuto, así que entonces se cogen los 70 s anteriores al saque de centro."""
    import match_goals as mg
    out = []
    for i, g in enumerate(mg.load(od)):
        nom = unicodedata.normalize('NFKD', cfg[g['team'] + '_team']).encode('ascii', 'ignore').decode().replace(' ', '_')
        k = g.get('kickoff_frame')
        hit = None
        if dfb is not None and 'z_m' in dfb and not g.get('exacto'):
            import match_overlay
            hit = match_overlay.goal_moment(cfg, g, dfb, fps)
        if hit is not None and hit != g['goal_frame']:            # el balón se ve entrar antes del saque
            f0, n = hit - int(22 * fps), int(34 * fps)
        elif g.get('exacto'):
            f0, n = g['goal_frame'] - int(18 * fps), int(28 * fps)
        elif k:                                                   # el gol estimado tiene que quedar dentro
            f0 = min(k - int(70 * fps), g['goal_frame'] - int(20 * fps))
            n = k - int(2 * fps) - f0
        else:
            f0, n = g['goal_frame'] - int(60 * fps), int(75 * fps)
        out.append((f"gol_{i + 1}_{g['score']}_{nom}", max(0, int(f0)), n))
    return out


def run_clips(cfg, d, od: Path, only=None):
    cdir = od / 'clips'
    cdir.mkdir(exist_ok=True)
    fps, meta = d['fps'], d['meta']
    dom_df = None
    dp = od / 'metrics' / 'dominance_total.csv'
    if dp.exists():
        dom_df = pd.read_csv(dp)
    goles = _goal_windows(cfg, od, meta, fps, pd.DataFrame(d['ball_records']))
    wins = goles + _clip_windows(cfg, d, meta, fps)
    con_std = bool(cfg.get('video_std')) and (Path(__file__).resolve().parent / cfg['video_std']).exists()
    if only:
        wins = [w for w in wins if w[0] == only]
    if not wins:
        print('[clips] no hay ventanas (define clips.list o clips.n_auto)'); return
    index = []
    for name, f0, n in wins:
        print(f'[clip] {name}: frame {f0} ({f0/fps/60:.1f} min de vídeo), {n/fps:.0f} s')
        gol = any(name == w[0] for w in goles)          # los goles se ven mejor con la cámara que sigue el balón
        p = None
        try:                                                        # marcas sobre el vídeo que sigue la jugada
            import match_overlay
            out = cdir / f'{name}.mp4'
            if con_std and match_overlay.render(cfg, Path(__file__).resolve().parent, od, d, f0, n, out):
                p = out
        except Exception as e:
            print(f'[clip] {name}: sin marcas sobre el vídeo ({e!r}); se usa el estilo anterior')
        if p is None:
            p = render_clip(cfg, d, meta, name, f0, n, cdir, dom_df, fps, 'broadcast' if gol and con_std else cfg['clips']['style'])
        if p:
            index.append({'name': name, 'file': p.name, 'start_frame': f0, 'frames': n, 'video_minute': round(f0 / fps / 60, 2)})
    with open(cdir / 'index.json', 'w') as fh:
        json.dump(index, fh, indent=2)
    print(f'[ok] {len(index)} clips en {cdir}')
