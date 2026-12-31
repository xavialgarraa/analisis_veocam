"""
match_detect.py — FASE 1: todo lo que necesita GPU y vídeo, una sola vez por partido.

Guarda detecciones EN PÍXELES con su firma de color, sin decidir nada (ni equipo, ni metros, ni identidad). Homografía,
colores de equipo, fusión de cámaras y seguimiento se aplican después (match_track.py) y se repiten en minutos.

  detections_<parte>.npz
    p_frame,p_cam(0=A,1=B),p_box(x1,y1,x2,y2),p_conf   jugadores
    p_sig (14: firma clásica)  p_kit (30: camiseta 15 + pantalón 15)  p_lab (3: LAB medio de la camiseta)
    t_idx, thumb (uint8 20x10x3)                       miniatura de 1 de cada 3 fotogramas (revisión / reentrenar color)
    b_frame,b_cam,b_xy,b_conf                          candidatos a balón (conf >= 0,20)
    frames                                             fotogramas analizados
"""
import queue
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import pipeline_core as core

BALL_MIN = 0.20
CHUNK = 2000               # fotogramas por trozo en disco: memoria acotada (si se corta, los trozos quedan en <salida>.parts)
PLAYER_MIN = 0.25          # se guarda bajo; el umbral útil se decide en el seguimiento


def _region_hist(px_hsv, keep):
    """15 valores: 12 tonos (peso = saturación) + negro, gris, blanco. Suma 1. No filtra 'piel': borraba el rojo al sol."""
    H, S, V = (px_hsv[..., i][keep].astype(np.float32) for i in range(3))
    n = len(H)
    if n < 6:
        return np.zeros(15, np.float32)
    col = (S > 60) & (V > 45) & (S * V > 32 * 255)          # oscuro y con poco color absoluto = negro, aunque S sea alta
    h = np.bincount(((H[col] + 7.5) % 180 // 15).astype(int), minlength=12)[:12].astype(np.float32)   # rojo centrado en el bin 0
    a = ~col
    return np.concatenate([h, [(V[a] < 75).sum(), ((V[a] >= 75) & (V[a] < 160)).sum(), (V[a] >= 160).sum()]]).astype(np.float32) / n


def _local_grass(crop):
    """Césped según el color que rodea a ESTE jugador (bordes laterales del recorte): con focos amarillos, sol rasante o
    césped seco deja de ser "verde" y un rango fijo lo tomaba por camiseta."""
    h, w = crop.shape[:2]
    e = max(1, int(round(w * .14)))
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.int16)
    m = np.median(np.concatenate([lab[:, :e].reshape(-1, 3), lab[:, -e:].reshape(-1, 3)]), axis=0)
    H, S, _ = cv2.cvtColor(cv2.cvtColor(np.uint8([[m]]), cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2HSV).reshape(3)
    if not (17 <= H <= 88 and S > 45):              # el borde no es césped (otro jugador, línea, valla): solo el rango fijo
        return np.zeros((h, w), bool), np.zeros((h, w), bool)
    d, dl = np.hypot(lab[..., 1] - m[1], lab[..., 2] - m[2]), lab[..., 0] - m[0]
    # ropa verde: tono de césped, pero distinta y más clara que el césped que tiene al lado (árbitro de verde bajo focos)
    return (d < 11) & (np.abs(dl) < 40), (d > 18) & (dl > 8)


def kit_features(crop):
    """camiseta (15) + pantalón (15) y LAB medio de la camiseta, sin césped."""
    h, w = crop.shape[:2]
    x0, x1 = int(w * .22), max(int(w * .78), int(w * .22) + 2)
    im = crop[:, x0:x1]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    grass = (H > 32) & (H < 80) & (S > 45)
    # chaleco/camiseta amarillo neón también cae en H 25-38 pero es mucho más brillante que el césped
    grass &= ~((H < 42) & (V > 170) & (S > 90))
    loc, cloth = _local_grass(crop)
    grass = (grass & ~cloth[:, x0:x1]) | loc[:, x0:x1]
    a, b, c = int(h * .16), max(int(h * .47), int(h * .16) + 2), max(int(h * .68), int(h * .47) + 2)
    sh = _region_hist(hsv[a:b], ~grass[a:b]); st = _region_hist(hsv[b:c], ~grass[b:c])
    k = ~grass[a:b]
    lab = cv2.cvtColor(im[a:b], cv2.COLOR_BGR2LAB)
    m = np.median(lab[k], axis=0) if k.sum() >= 6 else np.array([0, 128, 128])
    return np.concatenate([sh, st]), m.astype(np.float32)


def keyframe_index(video):
    """(fps, ancho, alto, nº de fotograma de cada clave) sin decodificar."""
    cap = cv2.VideoCapture(video)
    fps, w, h = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4)); cap.release()
    o = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'packet=pts_time,flags', '-of', 'csv=p=0', video],
                       capture_output=True, text=True).stdout
    t = np.array(sorted(float(l.split(',')[0]) for l in o.splitlines() if ',K' in l and l[0].isdigit()))
    return fps, w, h, np.round((t - t[0]) * fps).astype(int)


def _empty():
    return {k: [] for k in ('frame', 'cam', 'box', 'conf', 'sig', 'kit', 'lab')}, {k: [] for k in ('frame', 'cam', 'xy', 'conf')}, [], [], []


def _pack(P, B, T, TI, frames):
    a = lambda v, dt, sh=(): np.asarray(v, dtype=dt).reshape((-1,) + sh)
    return dict(
        p_frame=a(P['frame'], np.int32), p_cam=a(P['cam'], np.uint8), p_box=a(P['box'], np.float32, (4,)), p_conf=a(P['conf'], np.float32),
        p_sig=a(P['sig'], np.float16, (14,)), p_kit=a(P['kit'], np.float16, (30,)), p_lab=a(P['lab'], np.float32, (3,)),
        t_idx=a(TI, np.int64), thumb=a(T, np.uint8, (20, 10, 3)), b_frame=a(B['frame'], np.int32), b_cam=a(B['cam'], np.uint8),
        b_xy=a(B['xy'], np.float32, (2,)), b_conf=a(B['conf'], np.float32), frames=a(frames, np.int32))


def _merge(chunks, out_path):
    Z = [dict(np.load(c)) for c in chunks]
    off = 0
    for z in Z:                                   # t_idx es relativo a cada trozo
        z['t_idx'] = z['t_idx'] + off; off += len(z['p_frame'])
    tmp = Path(str(out_path) + '.tmp.npz')
    np.savez_compressed(tmp, **{k: np.concatenate([z[k] for z in Z]) for k in Z[0]})
    tmp.replace(out_path)


def refeature(video, npz_path, log_every=30):
    """Recalcula solo los colores (p_kit, p_lab) de unas detecciones ya hechas; las cajas y el balón no cambian."""
    import fast_preprocess
    fast_preprocess.install(core, 'cuda')
    z = dict(np.load(npz_path)); fr = z['p_frame']; kit, lab = z['p_kit'].copy(), z['p_lab'].copy()
    assert (np.diff(fr) >= 0).all()
    F = np.unique(fr); st = np.searchsorted(fr, F, 'left'); en = np.searchsorted(fr, F, 'right')
    cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_FRAMES, int(F[0])); cur = int(F[0]); t0 = last = time.time()
    for k, (f, a, b) in enumerate(zip(F, st, en)):
        while cur < f:
            if not cap.grab(): raise SystemExit(f'[colores] vídeo cortado en {cur}')
            cur += 1
        ok, im = cap.read(); cur += 1
        if not ok: raise SystemExit(f'[colores] no se puede leer el fotograma {f}')
        h = im.shape[0] // 2
        A = [core.preprocess_half(im[:h], 'left'), core.preprocess_half(im[h:], 'right')]
        for i in range(a, b):
            q = z['p_box'][i]
            kit[i], lab[i] = kit_features(A[z['p_cam'][i]][max(0, int(q[1])):int(q[3]), max(0, int(q[0])):int(q[2])])
        if time.time() - last > log_every:
            last = time.time(); print(f'[colores] {100*(k+1)/len(F):.1f}%  ETA {(last-t0)/(k+1)*(len(F)-k-1)/60:.0f} min', flush=True)
    z['p_kit'], z['p_lab'] = kit, lab
    tmp = Path(str(npz_path) + '.tmp.npz'); np.savez_compressed(tmp, **z); tmp.replace(npz_path)
    print(f'[ok] colores recalculados: {len(fr):,} detecciones | {(time.time()-t0)/60:.1f} min')


def run_detect(video, players_path, ball_path, start_f, end_f, out_path, skip=3, phase0=None, imgsz=1280,
               device='cuda', thumbs_every=3, log_every=10, keyframes_s=None):
    import torch
    from ultralytics import YOLO
    if device == 'cuda' and torch.cuda.is_available():
        import fast_preprocess
        fast_preprocess.install(core, device)
    else:
        device = 'cpu'
    half = device == 'cuda'
    mp = YOLO(players_path)
    mb = YOLO(ball_path) if ball_path else None
    phase0 = start_f if phase0 is None else phase0
    q = queue.Queue(maxsize=8)
    kf_list = keyframe_index(video) if keyframes_s else None
    stop = threading.Event()

    def reader_keyframes():
        # recorrido rápido: ffmpeg decodifica SOLO fotogramas clave (uno cada 1-2,5 s en los vídeos VEO)
        fps, w, h, fr = kf_list
        cmd = ['ffmpeg', '-v', 'error', '-skip_frame', 'nokey', '-i', video, '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
        pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 3)
        last = -1e9
        for f in fr:
            buf = pr.stdout.read(w * h * 3)
            if len(buf) < w * h * 3 or stop.is_set():
                break
            if (f - last) / fps >= keyframes_s - .05:
                last = f
                q.put((int(f), np.frombuffer(buf, np.uint8).reshape(h, w, 3)))
        pr.kill()
        q.put(None)

    def reader():
        cap = cv2.VideoCapture(video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        for f in range(start_f, end_f):
            if stop.is_set():
                break
            if not cap.grab():
                break
            if (f - phase0) % skip == 0:
                ok, im = cap.retrieve()
                if ok:
                    q.put((f, im))
        cap.release()
        q.put(None)
    threading.Thread(target=reader_keyframes if keyframes_s else reader, daemon=True).start()

    P, B, T, TI, frames = _empty()
    chunks = []; chunk_dir = Path(str(out_path) + '.parts'); chunk_dir.mkdir(parents=True, exist_ok=True)

    def flush():
        nonlocal P, B, T, TI, frames
        if frames:
            c = chunk_dir / f'{len(chunks):05d}.npz'
            np.savez_compressed(c, **_pack(P, B, T, TI, frames)); chunks.append(c)
            P, B, T, TI, frames = _empty()
    n = 0; n_p = n_b = 0; t0 = last = time.time(); total = max(1, (end_f - start_f) // skip)
    if keyframes_s:
        total = max(1, int((kf_list[3][-1] - kf_list[3][0]) / kf_list[0] / max(keyframes_s, np.median(np.diff(kf_list[3])) / kf_list[0])))
    try:
        while True:
            it = q.get()
            if it is None:
                break
            f, fr = it
            hh = fr.shape[0] // 2
            cams = [core.preprocess_half(fr[:hh], 'left'), core.preprocess_half(fr[hh:], 'right')]
            rs = mp.predict(cams, conf=PLAYER_MIN, imgsz=imgsz, verbose=False, device=device, half=half)
            for c, (im, r) in enumerate(zip(cams, rs)):
                bx = r.boxes.xyxy.cpu().numpy(); cf = r.boxes.conf.cpu().numpy()
                if not len(bx):
                    continue
                gh = core.get_grass_hue(im) or 55.0
                for b, s in zip(bx, cf):
                    x1, y1, x2, y2 = max(0, int(b[0])), max(0, int(b[1])), int(b[2]), int(b[3])
                    crop = im[y1:y2, x1:x2]
                    if crop.shape[0] < 8 or crop.shape[1] < 4:
                        continue
                    kit, lab = kit_features(crop)
                    if thumbs_every and n % thumbs_every == 0:
                        TI.append(len(P['frame'])); T.append(cv2.resize(crop, (10, 20), interpolation=cv2.INTER_AREA))
                    P['frame'].append(f); P['cam'].append(c); P['box'].append(b); P['conf'].append(s)
                    P['sig'].append(core.get_hue_signature_no_mask(crop, gh)); P['kit'].append(kit); P['lab'].append(lab)
            if mb is not None:
                for c, r in enumerate(mb.predict(cams, conf=BALL_MIN, imgsz=imgsz, verbose=False, device=device, half=half)):
                    for b, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                        B['frame'].append(f); B['cam'].append(c); B['xy'].append([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]); B['conf'].append(s)
            frames.append(f); n += 1
            if len(frames) >= CHUNK:
                n_p += len(P['frame']); n_b += len(B['frame']); flush()
            if time.time() - last > log_every:
                last = time.time(); el = last - t0
                print(f'\r[proc] {100*n/total:5.1f}%  {n*skip/el:5.1f} fps  transcurrido {el/60:6.1f} min  ETA {(total-n)*el/n/60:6.1f} min   ',
                      end='', flush=True)
    finally:
        stop.set()
    el = time.time() - t0
    n_p += len(P['frame']); n_b += len(B['frame']); flush()
    if not chunks:
        raise SystemExit('[detect] no se ha leído ningún fotograma')
    _merge(chunks, out_path)
    for c in chunks:
        c.unlink()
    chunk_dir.rmdir()
    print(f'\n[ok] {n} fotogramas analizados, {n_p:,} detecciones, {n_b:,} balón | {el/60:.1f} min ({n*skip/el:.1f} fps)')
    return el
