"""
pipeline_tactico_v4.py
======================
Pipeline HÍBRIDO v4 — Integración PnLCalib para homografía automática.

CAMBIOS RESPECTO A v3:
  ✅ HOMOGRAFÍA AUTOMÁTICA con PnLCalib (sin calibración manual por keyframe)
     - PnLCalib detecta keypoints y líneas del campo en cada frame
     - Calcula H automáticamente frame a frame desde la imagen
     - Sin necesidad de calibrador.py ni anclas manuales
     - Fallback a Optical Flow si PnLCalib falla en un frame (zoom cerrado)

  ✅ NUEVO FLUJO DE H:
     1. PnLCalib intenta estimar H en cada frame
     2. Si confianza PnLCalib >= umbral → usar H_pnl directamente
     3. Si falla (zoom cerrado, pocas líneas) → Optical Flow desde último H_pnl válido
     4. Si flow también falla → mantener última H válida (freeze)

USO:
  # Instalar PnLCalib primero:
  #   git clone https://github.com/mguti97/PnLCalib
  #   cd PnLCalib && conda env create -f PnLCalib.yml
  #   Descargar pesos: SV_kp y SV_lines desde GitHub releases

  python pipeline_tactico_v4.py partido.mp4 \\
      --model ruta/jugadores.pt \\
      --model_ball ruta/pelota.pt \\
      --prototypes prototypes_CGI_GRA.pkl \\
      --weights_kp  PnLCalib/SV_kp \\
      --weights_line PnLCalib/SV_lines \\
      --pnlcalib_dir PnLCalib/ \\
      --longitud 95 --anchura 54 \\
      --frame_skip 2

  # Modo análisis (solo detectar calidad de frames, sin procesar):
  python pipeline_tactico_v4.py partido.mp4 --solo_analisis
"""

import os
import sys
import cv2
import pickle
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
import supervision as sv

# =============================================================================
#  CONSTANTES
# =============================================================================

ESCALA        = 10      # 1 metro = 10 píxeles en el mapa 2D
CONF_JUGADOR  = 0.40
CONF_PELOTA   = 0.40

# Confianza mínima de PnLCalib para aceptar su H
# (ratio de keypoints detectados vs esperados)
PNLCALIB_CONF_THRESHOLD = 0.35

# Parámetros Optical Flow (fallback cuando PnLCalib falla)
LK_PARAMS = dict(
    winSize=(31, 31),
    maxLevel=4,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
)
FEATURE_PARAMS = dict(
    maxCorners=600,
    qualityLevel=0.005,
    minDistance=15,
    blockSize=7,
)
MIN_FEATURES_FLOW   = 20
MIN_INLIER_RATIO    = 0.45
REDETECT_EVERY      = 20
CONF_FLOW_THRESHOLD = 0.50

COLOR_MAP_BGR_DEFAULT = {
    "referee":     (0, 255, 255),
    "gk_home":     (255, 0, 255),
    "gk_away":     (0, 255, 0),
    "player_home": (0, 0, 255),
    "player_away": (255, 0, 0),
}

# =============================================================================
#  INTEGRACIÓN PNLCALIB
# =============================================================================

def load_pnlcalib(pnlcalib_dir: str, weights_kp: str, weights_line: str,
                  use_pnl_refine: bool = True, device: str = "cuda"):
    """
    Carga los modelos de PnLCalib añadiendo su directorio al path.

    PnLCalib necesita estar clonado localmente:
        git clone https://github.com/mguti97/PnLCalib

    Retorna (kp_model, line_model, calibrator) o lanza ImportError.
    """
    pnlcalib_dir = str(Path(pnlcalib_dir).resolve())
    if pnlcalib_dir not in sys.path:
        sys.path.insert(0, pnlcalib_dir)

    try:
        # Imports internos de PnLCalib
        from model.cls_hrnet     import get_cls_net
        from model.cls_hrnet_l   import get_cls_net as get_cls_net_l
        from inference           import build_model, build_model_line   # noqa: F401
        from sn_calibration.homography_sport import SoccerPitch
        from utils.utils_calib_wp import (
            get_keypoints_from_heatmap_batch_maxpool,
            get_lines_from_heatmap_batch,
            get_homography_from_keypoints,
            pnl_refinement,
        )
    except ImportError as e:
        raise ImportError(
            f"No se puede importar PnLCalib desde '{pnlcalib_dir}'.\n"
            f"Clona el repo: git clone https://github.com/mguti97/PnLCalib\n"
            f"Error original: {e}"
        )

    import torch
    import yaml

    cfg_kp   = yaml.safe_load(open(f"{pnlcalib_dir}/config/hrnetv2_w48.yaml"))
    cfg_line = yaml.safe_load(open(f"{pnlcalib_dir}/config/hrnetv2_w48_l.yaml"))

    kp_model   = build_model(cfg_kp,   weights_kp,   device)
    line_model = build_model_line(cfg_line, weights_line, device)

    kp_model.eval()
    line_model.eval()

    pitch = SoccerPitch()   # modelo 3D del campo FIFA

    print(f"  ✅  PnLCalib cargado desde '{pnlcalib_dir}'")
    print(f"      Pesos KP:   {weights_kp}")
    print(f"      Pesos Line: {weights_line}")
    print(f"      PnL refine: {use_pnl_refine}")

    return kp_model, line_model, pitch, use_pnl_refine


def estimate_H_pnlcalib(
    frame:        np.ndarray,
    kp_model,
    line_model,
    pitch,
    use_pnl_refine: bool = True,
    device:         str  = "cuda",
) -> tuple[np.ndarray | None, float]:
    """
    Estima la homografía imagen→campo para un frame usando PnLCalib.

    Retorna:
        H          : matriz 3×3 (píxeles → metros) o None si falla
        confianza  : float 0-1 (ratio keypoints detectados / esperados)

    El sistema de coordenadas de SoccerPitch es estándar FIFA:
        (0,0) = esquina sup-izq, X→derecha, Y→abajo (metros)
    Esto es compatible con tu draw_pitch_2d_basic().
    """
    import torch
    import torchvision.transforms as T
    from utils.utils_calib_wp import (
        get_keypoints_from_heatmap_batch_maxpool,
        get_lines_from_heatmap_batch,
        get_homography_from_keypoints,
        pnl_refinement,
    )

    h_orig, w_orig = frame.shape[:2]

    # PnLCalib espera entrada 256×256 (según config hrnetv2_w48)
    INPUT_SIZE = 256
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_rs  = cv2.resize(frame_rgb, (INPUT_SIZE, INPUT_SIZE))

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])
    inp = transform(frame_rs).unsqueeze(0).to(device)

    with torch.no_grad():
        hm_kp   = kp_model(inp)
        hm_line = line_model(inp)

    # Extraer keypoints y extremos de líneas
    kps        = get_keypoints_from_heatmap_batch_maxpool(hm_kp)
    line_pts   = get_lines_from_heatmap_batch(hm_line)

    # kps[0] → lista de (clase, x_norm, y_norm) normalizados [0,1]
    # Desnormalizar a píxeles del frame original
    detected   = kps[0] if kps else []
    n_detected = len(detected)
    n_expected = len(pitch.point_dict)   # ~57 keypoints FIFA

    confianza  = n_detected / max(n_expected, 1)

    if n_detected < 4:
        # Insuficientes puntos para calcular H
        return None, confianza

    # Escalar coordenadas al tamaño original del frame
    pts_img   = []
    pts_world = []
    for (cls_id, xn, yn) in detected:
        px = xn * w_orig
        py = yn * h_orig
        # Coordenada 3D del keypoint en el modelo FIFA
        if cls_id in pitch.point_dict:
            wx, wy, _ = pitch.point_dict[cls_id]
            pts_img.append([px, py])
            pts_world.append([wx, wy])

    pts_img   = np.array(pts_img,   dtype=np.float64)
    pts_world = np.array(pts_world, dtype=np.float64)

    if len(pts_img) < 4:
        return None, confianza

    # Calibración inicial con keypoints
    H, mask = cv2.findHomography(pts_img, pts_world, cv2.RANSAC, 5.0)

    if H is None:
        return None, confianza

    # Refinamiento PnL (usa también las líneas detectadas)
    if use_pnl_refine and line_pts:
        try:
            lines_img   = line_pts[0]   # extremos de líneas en imagen
            # Escalar al tamaño original
            lines_scaled = [
                ((x1*w_orig, y1*h_orig), (x2*w_orig, y2*h_orig))
                for (x1, y1, x2, y2) in lines_img
            ]
            H = pnl_refinement(H, pts_img, pts_world, lines_scaled, pitch)
        except Exception:
            pass   # Si falla el refinamiento, usar H inicial

    return H, confianza


# =============================================================================
#  COLORES DINÁMICOS DESDE PKL
# =============================================================================

def build_color_map_from_prototypes(class_prototypes: dict) -> dict:
    color_map = {}
    for cls, proto in class_prototypes.items():
        bgr = None
        for key in ("median", "mean"):
            if key in proto and proto[key] is not None:
                arr = np.array(proto[key], dtype=np.float32)
                if arr.shape == (3,):
                    bgr = tuple(int(np.clip(v, 0, 255)) for v in arr)
                    break
        if bgr is None and "top3" in proto and proto["top3"]:
            arr = np.array(proto["top3"][0], dtype=np.float32)
            if arr.shape == (3,):
                bgr = tuple(int(np.clip(v, 0, 255)) for v in arr)
        if bgr is None:
            bgr = COLOR_MAP_BGR_DEFAULT.get(cls, (200, 200, 200))
        color_map[cls] = bgr

    for cls, col in COLOR_MAP_BGR_DEFAULT.items():
        if cls not in color_map:
            color_map[cls] = col

    print("\n  🎨  Color map desde PKL:")
    for cls, bgr in sorted(color_map.items()):
        print(f"      {cls:<18}  BGR={bgr}")
    return color_map


# =============================================================================
#  CAMPO 2D REGLAMENTARIO
# =============================================================================

def create_empty_pitch(longitud_m=95.0, anchura_m=54.0, escala=ESCALA):
    L  = int(longitud_m * escala)
    W  = int(anchura_m  * escala)
    cx, cy = L // 2, W // 2

    pitch = np.zeros((W, L, 3), dtype=np.uint8)
    cv2.rectangle(pitch, (0, 0), (L, W), (34, 139, 34), -1)

    col, g = (255, 255, 255), 2
    cv2.rectangle(pitch, (0, 0), (L, W), col, g)
    cv2.line(pitch, (cx, 0), (cx, W), col, g)

    r = int(9.15 * escala)
    cv2.circle(pitch, (cx, cy), r, col, g)
    cv2.circle(pitch, (cx, cy), 4, col, -1)

    w_ag, d_ag = int(40.32 * escala), int(16.5 * escala)
    w_ap, d_ap = int(18.32 * escala), int(5.5  * escala)
    d_pen = int(11.0 * escala)
    w_por = int(7.32 * escala)

    y_ag1, y_ag2 = cy - w_ag//2, cy + w_ag//2
    y_ap1, y_ap2 = cy - w_ap//2, cy + w_ap//2
    y_p1,  y_p2  = cy - w_por//2, cy + w_por//2

    for lado in ["izq", "der"]:
        x0    = 0     if lado == "izq" else L
        x_ag  = d_ag  if lado == "izq" else L - d_ag
        x_ap  = d_ap  if lado == "izq" else L - d_ap
        x_pen = d_pen if lado == "izq" else L - d_pen
        ang   = (-53, 53) if lado == "izq" else (127, 233)

        cv2.rectangle(pitch, (min(x0,x_ag), y_ag1), (max(x0,x_ag), y_ag2), col, g)
        cv2.rectangle(pitch, (min(x0,x_ap), y_ap1), (max(x0,x_ap), y_ap2), col, g)
        cv2.circle(pitch, (x_pen, cy), 4, col, -1)
        cv2.ellipse(pitch, (x_pen, cy), (r, r), 0, ang[0], ang[1], col, g)
        cv2.rectangle(pitch,
                      (min(x0, x0+10 if lado=="izq" else x0-10), y_p1),
                      (max(x0, x0+10 if lado=="izq" else x0-10), y_p2),
                      col, g)

    rc = int(1.0 * escala)
    for cx_, cy_, a0 in [(0,0,0),(L,0,90),(0,W,270),(L,W,180)]:
        cv2.ellipse(pitch, (cx_, cy_), (rc, rc), 0, a0, a0+90, col, g)

    return pitch


# =============================================================================
#  CLASIFICACIÓN DE JUGADORES
# =============================================================================

def get_torso_crop(crop):
    h, w = crop.shape[:2]
    return crop[int(h*0.20):int(h*0.60), int(w*0.20):int(w*0.80)]


def classify_player(crop, class_prototypes):
    crop_rs = cv2.resize(crop, (48, 48))
    hsv     = cv2.cvtColor(crop_rs, cv2.COLOR_BGR2HSV)

    mask_green = cv2.inRange(hsv, np.array([35,40,40]), np.array([85,255,255]))
    mask_skin  = cv2.inRange(hsv, np.array([0,20,70]),  np.array([25,170,255]))
    mask_white = (hsv[:,:,1] < 30) & (hsv[:,:,2] > 200)

    wmap = np.ones((48,48), dtype=np.float32)
    wmap[8:40, 12:36] = 2.0
    mask_v = (~((mask_green>0)|(mask_skin>0)|mask_white)).astype(np.float32)*wmap

    if mask_v.sum() < 20:
        return None, float("inf")

    flat_w = np.clip((mask_v.flatten()*2).astype(int), 0, 4)
    pixels = crop_rs.reshape(-1, 3)
    pw     = np.repeat(pixels, flat_w, axis=0).astype(np.float32)
    if len(pw) == 0:
        return None, float("inf")

    median_c = np.median(pw, axis=0)
    mean_c   = np.mean(pw,   axis=0)

    k = min(3, len(pw))
    _, labels, centers = cv2.kmeans(
        pw, k, None,
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0),
        3, cv2.KMEANS_RANDOM_CENTERS,
    )
    counts = np.bincount(labels.flatten(), minlength=k)
    top3   = [centers[i] for i in np.argsort(-counts)]

    best_cls, best_score = None, float("inf")
    for cls, proto in class_prototypes.items():
        d_med = np.linalg.norm(median_c - proto["median"])
        d_mea = np.linalg.norm(mean_c   - proto["mean"])
        d_clu = min(
            (np.linalg.norm(c - pc) for c in top3 for pc in proto["top3"]),
            default=999.0,
        )
        score = 0.1*d_med + 0.4*d_mea + 0.5*d_clu
        if score < best_score:
            best_score, best_cls = score, cls

    return best_cls, best_score


# =============================================================================
#  FILTRO KALMAN PELOTA
# =============================================================================

class BallKalmanFilter:
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        dt = 1.0
        self.kf.transitionMatrix    = np.array(
            [[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]], dtype=np.float32)
        self.kf.measurementMatrix   = np.array(
            [[1,0,0,0],[0,1,0,0]], dtype=np.float32)
        self.kf.processNoiseCov     = np.eye(4, dtype=np.float32) * 0.05
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1.5
        self.initialized = False

    def update(self, x_m, y_m):
        meas = np.array([[x_m],[y_m]], dtype=np.float32)
        if not self.initialized:
            self.kf.statePre = np.array([[x_m],[y_m],[0.],[0.]], dtype=np.float32)
            self.initialized = True
        self.kf.predict()
        est = self.kf.correct(meas)
        return float(est[0][0]), float(est[1][0])

    def predict_only(self):
        est = self.kf.predict()
        return float(est[0][0]), float(est[1][0])


# =============================================================================
#  ALMACÉN DE TRAYECTORIAS
# =============================================================================

class TrajectoryStore:
    def __init__(self, fps=25.0):
        self.fps   = fps
        self._data = defaultdict(list)

    def record(self, player_id, frame_idx, x_m, y_m, team, role, conf):
        self._data[player_id].append({
            "frame": frame_idx,
            "t":     round(frame_idx / self.fps, 3),
            "x":     round(x_m, 3),
            "y":     round(y_m, 3),
            "team":  team,
            "role":  role,
            "conf":  round(conf, 3),
        })

    def to_dataframe(self):
        rows = [{"player_id": pid, **r}
                for pid, recs in self._data.items()
                for r in recs]
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        return df.set_index(["player_id", "frame"]).sort_index()


# =============================================================================
#  OPTICAL FLOW (FALLBACK cuando PnLCalib falla)
# =============================================================================

def mascara_cesped(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array([28,35,35]), np.array([90,255,255]))


def detectar_features(gray, frame):
    mask = mascara_cesped(frame)
    pts  = cv2.goodFeaturesToTrack(gray, mask=mask, **FEATURE_PARAMS)
    return pts


def validar_homografia(H, max_scale=3.0):
    if H is None or not np.isfinite(H).all():
        return False
    det = np.linalg.det(H[:2, :2])
    if det <= 0:
        return False
    scale = np.sqrt(abs(det))
    return (1.0/max_scale) < scale < max_scale


def calcular_H_flow(old_gray, new_gray, p0):
    if p0 is None or len(p0) < MIN_FEATURES_FLOW:
        return None, None, 0.0

    p1, st, _ = cv2.calcOpticalFlowPyrLK(old_gray, new_gray, p0, None, **LK_PARAMS)
    if p1 is None:
        return None, None, 0.0

    good_old = p0[st == 1]
    good_new = p1[st == 1]
    n_tracked = len(good_new)

    if n_tracked < MIN_FEATURES_FLOW:
        return None, None, 0.0

    try:
        H_mov, mask = cv2.findHomography(
            good_old, good_new, cv2.USAC_MAGSAC, 4.0,
            confidence=0.995, maxIters=2000,
        )
    except cv2.error:
        H_mov, mask = cv2.findHomography(good_old, good_new, cv2.RANSAC, 4.0)

    if H_mov is None or mask is None:
        return None, good_new.reshape(-1,1,2), 0.0

    n_inliers = int(mask.sum())
    confianza  = n_inliers / n_tracked
    inliers    = good_new[mask.ravel()==1].reshape(-1,1,2)
    return H_mov, inliers, confianza


# =============================================================================
#  PROCESADO PRINCIPAL (v4 — PnLCalib + Flow fallback)
# =============================================================================

def procesar_video(
    video_path, kp_model, line_model, pitch_model,
    use_pnl_refine, model, model_ball,
    class_prototypes, color_map,
    longitud_m=95.0, anchura_m=54.0,
    frame_skip=2,
    output_video="output_tactico_v4.mp4",
    output_parquet="trayectorias_v4.parquet",
    device="cuda",
):
    """
    Procesado frame a frame con homografía automática v4.

    LÓGICA DE H:
    ────────────────────────────────────────────────────────────
    Cada frame:
      1. PnLCalib estima H directamente desde las líneas del campo
         → si confianza >= PNLCALIB_CONF_THRESHOLD: usar H_pnl ✅
         → actualizar H_last_valid = H_pnl

      2. Si PnLCalib falla (zoom cerrado, pocas líneas visibles):
         → Optical Flow desde H_last_valid
         → si flow fiable: H_actual = H_last_valid @ inv(H_flow_acc)

      3. Si ambos fallan:
         → Freeze: mantener H_actual del frame anterior
    ────────────────────────────────────────────────────────────
    """
    cap   = cv2.VideoCapture(video_path)
    fps   = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    max_x = int(longitud_m * ESCALA)
    max_y = int(anchura_m  * ESCALA)

    tracker = sv.ByteTrack(frame_rate=fps)
    writer  = cv2.VideoWriter(
        output_video,
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(1.0, fps / frame_skip),
        (max_x, max_y),
    )

    store   = TrajectoryStore(fps=fps)
    ball_kf = BallKalmanFilter()

    # Estado H
    H_actual       = None   # H usada en el frame actual
    H_last_valid   = None   # Última H buena de PnLCalib
    H_flow_acc     = np.eye(3, dtype=np.float64)

    # Estado Optical Flow
    old_gray   = None
    p0         = None

    # Estadísticas
    n_pnl_ok   = 0
    n_flow_ok  = 0
    n_freeze   = 0

    frame_idx  = 0
    frames_proc = 0

    status_text  = "SIN H"
    status_color = (0, 0, 255)

    print(f"\n{'='*60}")
    print(f"  PROCESANDO v4 (PnLCalib automático)")
    print(f"  {total} frames | {fps:.1f} fps | skip={frame_skip}")
    print(f"  Salida: {output_video}")
    print(f"{'='*60}\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ── 1. INTENTAR PnLCalib ───────────────────────────────
        H_pnl, conf_pnl = estimate_H_pnlcalib(
            frame, kp_model, line_model, pitch_model,
            use_pnl_refine=use_pnl_refine, device=device,
        )

        if H_pnl is not None and conf_pnl >= PNLCALIB_CONF_THRESHOLD and validar_homografia(H_pnl):
            # PnLCalib fiable → usar directamente
            H_actual       = H_pnl
            H_last_valid   = H_pnl.copy()
            H_flow_acc     = np.eye(3, dtype=np.float64)   # reset flow
            # Re-detectar features para el flow desde este frame limpio
            p0             = detectar_features(frame_gray, frame)
            old_gray       = frame_gray.copy()

            pct = int(conf_pnl * 100)
            status_text  = f"PnLCalib {pct}%"
            status_color = (0, 220, 0)
            n_pnl_ok    += 1

        # ── 2. FALLBACK: Optical Flow ──────────────────────────
        elif H_last_valid is not None and old_gray is not None:
            H_mov, p0_new, conf_flow = calcular_H_flow(old_gray, frame_gray, p0)

            if H_mov is not None and validar_homografia(H_mov) and conf_flow >= CONF_FLOW_THRESHOLD:
                try:
                    H_flow_acc_new = H_mov @ H_flow_acc
                    H_candidate    = H_last_valid @ np.linalg.inv(H_flow_acc_new)
                    if validar_homografia(H_candidate):
                        H_flow_acc = H_flow_acc_new
                        H_actual   = H_candidate
                        pct_pnl    = int(conf_pnl * 100) if conf_pnl else 0
                        pct_flow   = int(conf_flow * 100)
                        status_text  = f"FLOW {pct_flow}% (PnL:{pct_pnl}%)"
                        status_color = (0, 140, 255)
                        n_flow_ok   += 1
                    else:
                        status_text  = "FREEZE (H degenerada)"
                        status_color = (0, 0, 200)
                        n_freeze    += 1
                except np.linalg.LinAlgError:
                    status_text  = "FREEZE (singular)"
                    status_color = (0, 0, 200)
                    n_freeze    += 1
            else:
                # Flow débil → freeze
                status_text  = f"FREEZE (flow {int(conf_flow*100)}%)"
                status_color = (0, 0, 180)
                n_freeze    += 1

            old_gray = frame_gray.copy()
            if p0_new is not None and len(p0_new) >= MIN_FEATURES_FLOW:
                p0 = p0_new
            if frame_idx % REDETECT_EVERY == 0 or p0 is None:
                p0 = detectar_features(frame_gray, frame)

        # ── 3. SIN H TODAVÍA (primeros frames sin campo visible) ─
        else:
            if old_gray is None:
                old_gray = frame_gray.copy()
                p0       = detectar_features(frame_gray, frame)
            status_text  = "SIN H (esperando campo)"
            status_color = (0, 0, 255)
            n_freeze    += 1

        # ── DIBUJO ────────────────────────────────────────────
        if frame_idx % frame_skip == 0 and H_actual is not None:
            pitch = create_empty_pitch(longitud_m, anchura_m, ESCALA)

            # Jugadores
            results = model(frame, verbose=False)
            if results[0].boxes is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                confs = results[0].boxes.conf.cpu().numpy()

                detections = sv.Detections(
                    xyxy=boxes,
                    confidence=confs,
                    class_id=np.zeros(len(boxes), dtype=int)
                )
                detections = tracker.update_with_detections(detections)

                for i in range(len(detections)):
                    if detections.confidence[i] < CONF_JUGADOR:
                        continue
                    track_id = detections.tracker_id[i]
                    if track_id is None:
                        continue

                    x1, y1, x2, y2 = map(int, detections.xyxy[i])
                    crop = frame[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue

                    torso = get_torso_crop(crop)
                    cls, _ = classify_player(torso, class_prototypes)
                    if cls is None:
                        continue

                    color_bgr = color_map.get(cls, (200, 200, 200))
                    team = ("home" if "home" in cls
                            else "away" if "away" in cls else "ref")

                    pt   = np.array([[[(x1+x2)/2, float(y2)]]], dtype=np.float32)
                    pt2d = cv2.perspectiveTransform(pt, H_actual.astype(np.float32))
                    x_m  = float(pt2d[0][0][0])
                    y_m  = float(pt2d[0][0][1])

                    player_id = f"{cls}_{int(track_id)}"
                    store.record(player_id, frame_idx, x_m, y_m,
                                 team, cls, float(detections.confidence[i]))

                    px, py = int(x_m * ESCALA), int(y_m * ESCALA)
                    if 0 <= px <= max_x and 0 <= py <= max_y:
                        cv2.circle(pitch, (px, py), 8, color_bgr, -1)
                        cv2.circle(pitch, (px, py), 9, (0, 0, 0), 1)

            # Pelota
            results_b  = model_ball(frame, verbose=False)
            ball_found = False
            if results_b[0].boxes is not None:
                for box, conf in zip(
                    results_b[0].boxes.xyxy.cpu().numpy(),
                    results_b[0].boxes.conf.cpu().numpy(),
                ):
                    if conf < CONF_PELOTA:
                        continue
                    x1, y1, x2, y2 = map(int, box)
                    pt_b   = np.array([[[(x1+x2)/2, float(y2)]]], dtype=np.float32)
                    pt_b2d = cv2.perspectiveTransform(pt_b, H_actual.astype(np.float32))
                    bx_m, by_m = float(pt_b2d[0][0][0]), float(pt_b2d[0][0][1])
                    bx_kf, by_kf = ball_kf.update(bx_m, by_m)
                    bx_px, by_px = int(bx_kf * ESCALA), int(by_kf * ESCALA)
                    if 0 <= bx_px <= max_x and 0 <= by_px <= max_y:
                        cv2.circle(pitch, (bx_px, by_px), 6, (0,165,255), -1)
                        cv2.circle(pitch, (bx_px, by_px), 7, (255,255,255), 1)
                    ball_found = True
                    break

            if not ball_found:
                ball_kf.predict_only()

            # HUD
            t_seg = frame_idx / fps
            hud   = f"F{frame_idx}  {int(t_seg//60)}m{t_seg%60:04.1f}s"
            cv2.putText(pitch, hud, (8, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255,255,255), 1)
            (tw, _), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.putText(pitch, status_text, (max_x - tw - 8, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, status_color, 1)

            writer.write(pitch)
            frames_proc += 1

            if frames_proc % 150 == 0:
                pct = frame_idx / total * 100
                total_h = n_pnl_ok + n_flow_ok + n_freeze
                print(f"  ⏳  {frame_idx}/{total} ({pct:.0f}%)  "
                      f"PnL:{n_pnl_ok} Flow:{n_flow_ok} Freeze:{n_freeze}  "
                      f"[{status_text}]")

        frame_idx += 1

    cap.release()
    writer.release()

    total_h = max(n_pnl_ok + n_flow_ok + n_freeze, 1)
    print(f"\n{'='*60}")
    print(f"  ✅  COMPLETADO")
    print(f"  Video:     {output_video}")
    print(f"  PnLCalib:  {n_pnl_ok:>5} frames ({n_pnl_ok/total_h*100:.1f}%)")
    print(f"  Flow:      {n_flow_ok:>5} frames ({n_flow_ok/total_h*100:.1f}%)")
    print(f"  Freeze:    {n_freeze:>5} frames ({n_freeze/total_h*100:.1f}%)")
    print(f"{'='*60}")

    df = store.to_dataframe()
    df = df.groupby("player_id").filter(lambda g: len(g) > 30)
    if not df.empty:
        df.to_parquet(output_parquet)
        print(f"  Trayectorias: {output_parquet}  ({len(df)} registros)")
    else:
        print("  ⚠️   Sin trayectorias registradas.")
    return df


# =============================================================================
#  MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Pipeline táctico v4 — PnLCalib automático",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("video",           help="Vídeo del partido (.mp4)")
    parser.add_argument("--model",         required=True, help="YOLO jugadores (.pt)")
    parser.add_argument("--model_ball",    required=True, help="YOLO balón (.pt)")
    parser.add_argument("--prototypes",    required=True, help="Prototipos color (.pkl)")

    # PnLCalib
    parser.add_argument("--pnlcalib_dir",  default="PnLCalib/",
                        help="Directorio raíz del repo PnLCalib clonado")
    parser.add_argument("--weights_kp",    default="PnLCalib/SV_kp",
                        help="Pesos modelo keypoints PnLCalib")
    parser.add_argument("--weights_line",  default="PnLCalib/SV_lines",
                        help="Pesos modelo líneas PnLCalib")
    parser.add_argument("--no_pnl_refine", action="store_true",
                        help="Desactivar refinamiento PnL (más rápido)")
    parser.add_argument("--device",        default="cuda",
                        help="Dispositivo PyTorch: cuda / cpu")

    # Campo
    parser.add_argument("--longitud",      type=float, default=95.0)
    parser.add_argument("--anchura",       type=float, default=54.0)
    parser.add_argument("--frame_skip",    type=int,   default=2)
    parser.add_argument("--output_video",  default="output_tactico_v4.mp4")
    parser.add_argument("--output_parquet",default="trayectorias_v4.parquet")
    parser.add_argument("--solo_analisis", action="store_true",
                        help="Mostrar info del vídeo sin procesar")
    args = parser.parse_args()

    if not os.path.exists(args.video):
        sys.exit(f"❌  Vídeo no encontrado: {args.video}")

    if args.solo_analisis:
        cap   = cv2.VideoCapture(args.video)
        fps   = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        print(f"\n📹  {args.video}")
        print(f"    {total} frames | {fps:.1f} fps | {total/fps/60:.1f} min")
        print(f"\n  ℹ️   v4 no necesita keyframes manuales.")
        print(f"       PnLCalib calibra automáticamente cada frame.")
        return

    # Cargar PnLCalib
    print("\n📦  Cargando PnLCalib...")
    kp_model, line_model, pitch_model, use_pnl_refine = load_pnlcalib(
        pnlcalib_dir   = args.pnlcalib_dir,
        weights_kp     = args.weights_kp,
        weights_line   = args.weights_line,
        use_pnl_refine = not args.no_pnl_refine,
        device         = args.device,
    )

    # Cargar YOLO y prototipos
    print("\n📦  Cargando YOLO + prototipos...")
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("❌  Instala ultralytics: pip install ultralytics")

    model      = YOLO(args.model)
    model_ball = YOLO(args.model_ball)

    with open(args.prototypes, "rb") as f:
        class_prototypes = pickle.load(f)

    color_map = build_color_map_from_prototypes(class_prototypes)

    # Procesar
    df = procesar_video(
        video_path      = args.video,
        kp_model        = kp_model,
        line_model      = line_model,
        pitch_model     = pitch_model,
        use_pnl_refine  = use_pnl_refine,
        model           = model,
        model_ball      = model_ball,
        class_prototypes= class_prototypes,
        color_map       = color_map,
        longitud_m      = args.longitud,
        anchura_m       = args.anchura,
        frame_skip      = args.frame_skip,
        output_video    = args.output_video,
        output_parquet  = args.output_parquet,
        device          = args.device,
    )

    if not df.empty:
        print(f"\n{'='*60}")
        print(f"  RESUMEN TRAYECTORIAS")
        print(f"{'='*60}")
        print(f"  Jugadores únicos: "
              f"{df.index.get_level_values('player_id').nunique()}")
        for pid, group in df.groupby("player_id"):
            xy   = group[["x","y"]].values
            dist = (float(np.sqrt(((np.diff(xy,axis=0))**2).sum(axis=1)).sum())
                    if len(xy) > 1 else 0.0)
            print(f"  {str(pid):<28}  {dist:6.1f} m recorridos")

    print(f"\n✅  Pipeline v4 completado.\n")


if __name__ == "__main__":
    main()