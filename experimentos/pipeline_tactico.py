"""
pipeline_tactico.py
===================
Pipeline completo de análisis táctico para fútbol modesto con Veo Cam.

FLUJO:
  1. Analiza el vídeo y detecta cambios de cámara bruscos
  2. Propone 6-8 keyframes candidatos a recalibrar
  3. Extrae esos frames como PNG y lanza calibrador.py en cada uno
  4. Interpola H entre keyframes calibrados (usando proyección inversa de puntos)
  5. Procesa el vídeo completo con H adaptativa + Kalman en pelota
  6. Guarda vídeo táctico + trayectorias en Parquet

USO:
  python pipeline_tactico.py partido.mp4 \
      --model runs/detect/modelo_players_v2/weights/best.pt \
      --model_ball runs/detect/modelo_ball_v24/weights/best.pt \
      --prototypes prototypes_CGI_GRA.pkl \
      --longitud 95 --anchura 54 \
      --n_keyframes 7 \
      --frame_skip 2

DEPENDENCIAS:
  pip install opencv-python ultralytics numpy pandas scikit-learn
  + calibrador.py en el mismo directorio
"""

import os
import sys
import cv2
import pickle
import argparse
import subprocess
import numpy as np
import pandas as pd
from collections import defaultdict
from pathlib import Path

# =============================================================================
#  CONFIGURACIÓN
# =============================================================================

ESCALA       = 10        # 1 metro = 10 píxeles en el mapa 2D
CONF_JUGADOR = 0.4
CONF_PELOTA  = 0.4

CLASSES = ["referee", "gk_home", "gk_away", "player_home", "player_away"]

COLOR_MAP_BGR = {
    "referee":     (0, 255, 255),
    "gk_home":     (255, 0, 255),
    "gk_away":     (0, 255, 0),
    "player_home": (0, 0, 255),
    "player_away": (255, 0, 0),
}


# =============================================================================
#  PASO 1 — ANÁLISIS DE CAMBIOS DE CÁMARA
# =============================================================================

# =============================================================================
#  PASO 1 — ANÁLISIS DE CAMBIOS DE CÁMARA
# =============================================================================

def analizar_cambios_camara(video_path: str, n_keyframes: int = 7,
                            sample_every: int = 10, min_dist_sec: float = 5.0) -> list[int]:
    """
    Recorre el vídeo, calcula diferencias entre frames y devuelve n_keyframes.
    Aplica una distancia mínima (min_dist_sec) para evitar que los keyframes
    se agrupen en el mismo segundo de vídeo.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"No se puede abrir: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS)
    print(f"\n📹 Vídeo: {total_frames} frames | {fps:.1f} fps")
    print(f"   Analizando cambios de cámara (1 de cada {sample_every} frames)...")

    prev_gray  = None
    diffs      = []   
    frame_idx  = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % sample_every == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                diff = cv2.absdiff(gray, prev_gray)
                score = float(diff.mean())
                diffs.append((frame_idx, score))
            prev_gray = gray
        frame_idx += 1

    cap.release()

    if not diffs:
        raise RuntimeError("No se pudieron calcular diferencias entre frames.")

    # Ordenar por el cambio más brusco
    diffs_sorted = sorted(diffs, key=lambda x: x[1], reverse=True)
    
    # Seleccionar candidatos asegurando una distancia mínima entre ellos
    min_dist_frames = fps * min_dist_sec
    
    # ¡TRUCO! Ya metemos el principio y el final en la lista para que actúen como "muros"
    keyframes_validos = [0, total_frames - 1]
    
    for f_idx, score in diffs_sorted:
        # Comprobamos que el frame esté lejos de TODOS los seleccionados (incluidos el 0 y el final)
        if all(abs(f_idx - c) > min_dist_frames for c in keyframes_validos):
            keyframes_validos.append(f_idx)
        
        # Paramos cuando tengamos los que necesitamos en total
        if len(keyframes_validos) >= n_keyframes:
            break

    keyframes = sorted(keyframes_validos)
    
    # Si por algún motivo no encontró suficientes (partido muy estático), rellenar huecos grandes
    while len(keyframes) < n_keyframes:
        gaps = [(keyframes[i+1] - keyframes[i], i) for i in range(len(keyframes) - 1)]
        _, idx = max(gaps)
        mid = (keyframes[idx] + keyframes[idx+1]) // 2
        keyframes = sorted(set(keyframes + [mid]))

    print(f"\n✅ Keyframes seleccionados ({len(keyframes)}):")
    for i, kf in enumerate(keyframes):
        t = kf / fps
        print(f"   [{i+1}] Frame {kf:>6}  ({t//60:.0f}m {t%60:04.1f}s)")

    return keyframes

# =============================================================================
#  PASO 2 — EXTRAER FRAMES Y CALIBRAR
# =============================================================================

def extraer_frame(video_path: str, frame_idx: int, out_path: str) -> bool:
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if ret:
        cv2.imwrite(out_path, frame)
        return True
    return False


def calibrar_keyframes(video_path: str, keyframes: list[int],
                        calibrador_py: str, frames_dir: str) -> dict[int, np.ndarray]:
    os.makedirs(frames_dir, exist_ok=True)
    calibradas = {}

    print(f"\n{'='*60}")
    print(f"  CALIBRACIÓN DE KEYFRAMES")
    print(f"  Calibrador: {calibrador_py}")
    print(f"{'='*60}")

    for i, kf in enumerate(keyframes):
        frame_png  = os.path.join(frames_dir, f"keyframe_{kf:06d}.png")
        matriz_npy = os.path.join(frames_dir, f"matriz_keyframe_{kf:06d}.npy")

        print(f"\n[{i+1}/{len(keyframes)}] ── Frame {kf} ──────────────────────")

        if not os.path.exists(frame_png):
            ok = extraer_frame(video_path, kf, frame_png)
            if not ok:
                print(f"  ⚠️  No se pudo extraer el frame {kf}. Saltando.")
                continue
            print(f"  📸 Frame extraído: {frame_png}")
        else:
            print(f"  📸 Frame ya existe: {frame_png}")

        if os.path.exists(matriz_npy):
            H = np.load(matriz_npy)
            calibradas[kf] = H
            print(f"  ✅ Matriz ya calibrada: {matriz_npy}  (reutilizando)")
            continue

        print(f"\n  🎯 Abre la ventana del calibrador y marca los puntos.")
        print(f"     El archivo se guardará automáticamente como:")
        print(f"     matriz_keyframe_{kf:06d}.npy en {frames_dir}/")
        print()

        resultado = subprocess.run(
            [sys.executable, calibrador_py, os.path.basename(frame_png)],
            cwd=frames_dir
        )

        guardado_en = os.path.join(frames_dir, f"matriz_keyframe_{kf:06d}.npy")

        if resultado.returncode != 0:
            print(f"  ⚠️  Calibrador terminó con error (returncode={resultado.returncode}).")
            ans = input("  ¿Continuar con los demás frames? [s/n]: ").strip().lower()
            if ans != "s":
                sys.exit(1)
            continue

        if not os.path.exists(guardado_en):
            print(f"  ❌ No se encontró {guardado_en}. Revisa la calibración.")
            continue

        H = np.load(guardado_en)
        calibradas[kf] = H
        print(f"  ✅ Matriz guardada y cargada: {guardado_en}")

    if not calibradas:
        raise RuntimeError("No se calibró ningún keyframe. Abortando.")

    print(f"\n✅ Keyframes calibrados: {len(calibradas)}/{len(keyframes)}")
    return calibradas


# =============================================================================
#  PASO 3 — INTERPOLACIÓN DE H ENTRE KEYFRAMES (MEJORADA)
# =============================================================================

def interpolar_H(frame_idx: int, keyframes_H: dict[int, np.ndarray],
                 max_x: int, max_y: int) -> np.ndarray:
    """
    Interpola la homografía proyectando las 4 esquinas del campo 2D hacia
    los píxeles originales, interpolando las coordenadas de los píxeles,
    y recalculando H. Esto evita la deformación de la interpolación matricial lineal.
    """
    frames_ord = sorted(keyframes_H.keys())

    if frame_idx <= frames_ord[0]:
        return keyframes_H[frames_ord[0]]
    if frame_idx >= frames_ord[-1]:
        return keyframes_H[frames_ord[-1]]

    for i in range(len(frames_ord) - 1):
        f0, f1 = frames_ord[i], frames_ord[i + 1]
        if f0 <= frame_idx <= f1:
            alpha = (frame_idx - f0) / (f1 - f0)
            H0    = keyframes_H[f0]
            H1    = keyframes_H[f1]

            # 4 puntos virtuales: las esquinas del campo táctico 2D
            dst_pts = np.array([
                [0, 0],
                [max_x, 0],
                [max_x, max_y],
                [0, max_y]
            ], dtype=np.float32).reshape(-1, 1, 2)

            try:
                H0_inv = np.linalg.inv(H0)
                H1_inv = np.linalg.inv(H1)
            except np.linalg.LinAlgError:
                # Fallback de seguridad si una matriz es singular
                return (1 - alpha) * H0 + alpha * H1

            # Proyectar el campo 2D de vuelta a la imagen (cámara) original de cada keyframe
            src0 = cv2.perspectiveTransform(dst_pts, H0_inv)
            src1 = cv2.perspectiveTransform(dst_pts, H1_inv)

            # Interpolar suavemente las coordenadas (movimiento de cámara)
            src_interp = (1 - alpha) * src0 + alpha * src1

            # Recalcular la nueva homografía limpia para este frame
            H_interp, _ = cv2.findHomography(src_interp, dst_pts)

            if H_interp is None:
                return (1 - alpha) * H0 + alpha * H1
                
            return H_interp

    return keyframes_H[frames_ord[-1]]


# =============================================================================
#  PASO 4 — CAMPO 2D
# =============================================================================

def create_empty_pitch(longitud_m: float = 95.0, anchura_m: float = 54.0,
                       escala: int = ESCALA) -> np.ndarray:
    L  = int(longitud_m * escala)
    W  = int(anchura_m  * escala)
    cx, cy = L // 2, W // 2

    pitch = np.zeros((W, L, 3), dtype=np.uint8)
    cv2.rectangle(pitch, (0, 0), (L, W), (34, 139, 34), -1)

    col = (255, 255, 255)
    g   = 2

    cv2.rectangle(pitch, (0, 0), (L, W), col, g)
    cv2.line(pitch, (cx, 0), (cx, W), col, g)

    r_cir = int(9.15 * escala)
    cv2.circle(pitch, (cx, cy), r_cir, col, g)
    cv2.circle(pitch, (cx, cy), 4, col, -1)

    w_ag, d_ag = int(40.32 * escala), int(16.5 * escala)
    w_ap, d_ap = int(18.32 * escala), int(5.5  * escala)
    d_pen, w_port = int(11.0 * escala), int(7.32 * escala)

    y_ag1, y_ag2   = cy - w_ag//2, cy + w_ag//2
    y_ap1, y_ap2   = cy - w_ap//2, cy + w_ap//2
    y_p1,  y_p2    = cy - w_port//2, cy + w_port//2

    for x0, x1_ag, x1_ap, xpen in [(0, d_ag, d_ap, d_pen),
                                     (L, L-d_ag, L-d_ap, L-d_pen)]:
        cv2.rectangle(pitch, (min(x0,x1_ag), y_ag1), (max(x0,x1_ag), y_ag2), col, g)
        cv2.rectangle(pitch, (min(x0,x1_ap), y_ap1), (max(x0,x1_ap), y_ap2), col, g)
        cv2.circle(pitch, (xpen, cy), 4, col, -1)
        ang = (-53, 53) if x0 == 0 else (127, 233)
        cv2.ellipse(pitch, (xpen, cy), (r_cir, r_cir), 0, ang[0], ang[1], col, g)

    r_corner = int(1.0 * escala)
    for cx_, cy_ in [(0,0),(L,0),(0,W),(L,W)]:
        a0 = {(0,0):0,(L,0):90,(0,W):270,(L,W):180}[(cx_,cy_)]
        cv2.ellipse(pitch, (cx_,cy_), (r_corner,r_corner), 0, a0, a0+90, col, g)

    cv2.rectangle(pitch, (0,    y_p1), (10,    y_p2), col, g)
    cv2.rectangle(pitch, (L-10, y_p1), (L,     y_p2), col, g)

    return pitch


# =============================================================================
#  PASO 5 — CLASIFICACIÓN DE JUGADORES
# =============================================================================

def get_torso_crop(crop: np.ndarray) -> np.ndarray:
    h, w = crop.shape[:2]
    return crop[int(h*0.2):int(h*0.6), int(w*0.2):int(w*0.8)]


def get_player_color(crop: np.ndarray):
    crop = cv2.resize(crop, (48, 48))
    hsv  = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    mask_green = cv2.inRange(hsv, np.array([35,40,40]),  np.array([85,255,255]))
    mask_skin  = cv2.inRange(hsv, np.array([0,20,70]),   np.array([25,170,255]))
    mask_white = (hsv[:,:,1] < 30) & (hsv[:,:,2] > 200)

    wmap = np.ones((48,48), dtype=np.float32)
    wmap[8:40, 12:36] = 2.0
    mask_valid = (~((mask_green>0)|(mask_skin>0)|mask_white)).astype(np.float32) * wmap

    if mask_valid.sum() < 20:
        return np.zeros(3), np.zeros(3), []

    flat_w  = np.clip((mask_valid.flatten()*2).astype(int), 0, 4)
    pixels  = crop.reshape(-1, 3)
    pw      = np.repeat(pixels, flat_w, axis=0)
    if len(pw) == 0:
        return np.zeros(3), np.zeros(3), []

    median_c = np.median(pw, axis=0).astype(np.float32)
    mean_c   = np.mean(pw,   axis=0).astype(np.float32)

    pf = pw.astype(np.float32)
    k  = min(3, len(pf))
    _, labels, centers = cv2.kmeans(
        pf, k, None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0),
        3, cv2.KMEANS_RANDOM_CENTERS
    )
    counts = np.bincount(labels.flatten(), minlength=k)
    top3   = [centers[i].astype(np.float32) for i in np.argsort(-counts)]
    return median_c, mean_c, top3


def classify_player(crop: np.ndarray, class_prototypes: dict) -> tuple[str, float]:
    median_c, mean_c, top3 = get_player_color(crop)
    best_cls, best_score   = None, float("inf")
    for cls, proto in class_prototypes.items():
        d_med = np.linalg.norm(median_c - proto["median"])
        d_mea = np.linalg.norm(mean_c   - proto["mean"])
        d_clu = min(
            (np.linalg.norm(c - pc) for c in top3 for pc in proto["top3"]),
            default=999.0
        )
        score = 0.1*d_med + 0.4*d_mea + 0.5*d_clu
        if score < best_score:
            best_score, best_cls = score, cls
    return best_cls, best_score


# =============================================================================
#  PASO 6 — FILTRO DE KALMAN PARA LA PELOTA
# =============================================================================

class BallKalmanFilter:
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        dt = 1.0
        self.kf.transitionMatrix = np.array([
            [1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]
        ], dtype=np.float32)
        self.kf.measurementMatrix = np.array([
            [1,0,0,0],[0,1,0,0]
        ], dtype=np.float32)
        self.kf.processNoiseCov    = np.eye(4, dtype=np.float32) * 0.1
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2.0
        self.initialized = False

    def update(self, x_m: float, y_m: float) -> tuple[float, float]:
        meas = np.array([[x_m],[y_m]], dtype=np.float32)
        if not self.initialized:
            self.kf.statePre = np.array([[x_m],[y_m],[0],[0]], dtype=np.float32)
            self.initialized = True
        self.kf.predict()
        est = self.kf.correct(meas)
        return float(est[0]), float(est[1])

    def predict_only(self) -> tuple[float, float]:
        est = self.kf.predict()
        return float(est[0]), float(est[1])


# =============================================================================
#  PASO 7 — ALMACÉN DE TRAYECTORIAS
# =============================================================================

class TrajectoryStore:
    def __init__(self, fps: float = 25.0):
        self.fps   = fps
        self._data = defaultdict(list)

    def record(self, player_id: str, frame_idx: int,
               x_m: float, y_m: float, team: str, role: str, conf: float):
        self._data[player_id].append({
            "frame": frame_idx,
            "t":     round(frame_idx / self.fps, 3),
            "x":     round(x_m, 3),
            "y":     round(y_m, 3),
            "team":  team,
            "role":  role,
            "conf":  round(conf, 3),
        })

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for pid, records in self._data.items():
            for r in records:
                rows.append({"player_id": pid, **r})
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        return df.set_index(["player_id", "frame"]).sort_index()


# =============================================================================
#  PASO 8 — PROCESADO COMPLETO DEL VÍDEO
# =============================================================================

def procesar_video(
    video_path:       str,
    keyframes_H:      dict[int, np.ndarray],
    model,
    model_ball,
    class_prototypes: dict,
    longitud_m:       float = 95.0,
    anchura_m:        float = 54.0,
    frame_skip:       int   = 2,
    output_video:     str   = "output_tactico.mp4",
    output_parquet:   str   = "trayectorias.parquet",
) -> pd.DataFrame:

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    max_x = int(longitud_m * ESCALA)
    max_y = int(anchura_m  * ESCALA)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video, fourcc, fps / frame_skip, (max_x, max_y))

    store   = TrajectoryStore(fps=fps)
    ball_kf = BallKalmanFilter()

    frame_idx    = 0
    frames_proc  = 0

    print(f"\n{'='*60}")
    print(f"  PROCESANDO VÍDEO: {total} frames | skip={frame_skip}")
    print(f"  Salida: {output_video}")
    print(f"{'='*60}\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_skip != 0:
            frame_idx += 1
            continue

        # H interpolada para este frame usando nuestra nueva función
        H = interpolar_H(frame_idx, keyframes_H, max_x, max_y)

        pitch = create_empty_pitch(longitud_m, anchura_m, ESCALA)

        # ── JUGADORES ─────────────────────────────────────────────
        results = model(frame, verbose=False)
        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()

            for det_id, (box, conf) in enumerate(zip(boxes, confs)):
                if conf < CONF_JUGADOR:
                    continue
                x1, y1, x2, y2 = map(int, box)
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                cls, _    = classify_player(get_torso_crop(crop), class_prototypes)
                color_bgr = COLOR_MAP_BGR.get(cls, (200, 200, 200))
                team      = ("home" if "home" in cls
                             else "away" if "away" in cls
                             else "ref")

                pt   = np.array([[[(x1+x2)/2, float(y2)]]], dtype=np.float32)
                pt2d = cv2.perspectiveTransform(pt, H)
                x_m, y_m = float(pt2d[0][0][0]), float(pt2d[0][0][1])

                store.record(f"{cls}_{det_id}", frame_idx,
                             x_m, y_m, team, cls, float(conf))

                px, py = int(x_m * ESCALA), int(y_m * ESCALA)
                if 0 <= px <= max_x and 0 <= py <= max_y:
                    cv2.circle(pitch, (px, py), 8, color_bgr, -1)
                    cv2.circle(pitch, (px, py), 8, (0, 0, 0), 1)

        # ── PELOTA ────────────────────────────────────────────────
        results_b  = model_ball(frame, verbose=False)
        ball_found = False
        if results_b[0].boxes is not None:
            for box, conf in zip(results_b[0].boxes.xyxy.cpu().numpy(),
                                 results_b[0].boxes.conf.cpu().numpy()):
                if conf < CONF_PELOTA:
                    continue
                x1, y1, x2, y2 = map(int, box)
                pt_b   = np.array([[[(x1+x2)/2, float(y2)]]], dtype=np.float32)
                pt_b2d = cv2.perspectiveTransform(pt_b, H)
                bx_m = float(pt_b2d[0][0][0])
                by_m = float(pt_b2d[0][0][1])

                bx_kf, by_kf = ball_kf.update(bx_m, by_m)
                bx_px = int(bx_kf * ESCALA)
                by_px = int(by_kf * ESCALA)
                if 0 <= bx_px <= max_x and 0 <= by_px <= max_y:
                    cv2.circle(pitch, (bx_px, by_px), 6, (0, 165, 255), -1)
                    cv2.circle(pitch, (bx_px, by_px), 6, (255, 255, 255), 1)
                ball_found = True
                break  # solo la detección más confiada

        if not ball_found:
            bx_kf, by_kf = ball_kf.predict_only()

        # ── OVERLAY ───────────────────────────────────────────────
        t_seg = frame_idx / fps
        label = f"Frame {frame_idx}  |  {t_seg//60:.0f}m{t_seg%60:04.1f}s"
        cv2.putText(pitch, label, (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)

        if frame_idx in keyframes_H:
            cv2.putText(pitch, "KEY", (max_x - 50, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        writer.write(pitch)
        frames_proc += 1

        if frames_proc % 100 == 0:
            pct = frame_idx / total * 100
            print(f"  ⏳ {frame_idx}/{total}  ({pct:.1f}%)")

        frame_idx += 1

    cap.release()
    writer.release()
    print(f"\n✅ Vídeo táctico guardado: {output_video}")

    df = store.to_dataframe()
    if not df.empty:
        df.to_parquet(output_parquet)
        print(f"✅ Trayectorias guardadas: {output_parquet}  ({len(df)} registros)")
    else:
        print("⚠️  No se registraron trayectorias.")

    return df


# =============================================================================
#  MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Pipeline táctico fútbol — homografía adaptativa"
    )
    parser.add_argument("video",         help="Ruta al vídeo del partido")
    parser.add_argument("--model",       required=True, help="Ruta al modelo YOLO de jugadores (.pt)")
    parser.add_argument("--model_ball",  required=True, help="Ruta al modelo YOLO de balón (.pt)")
    parser.add_argument("--prototypes",  required=True, help="Ruta al .pkl de prototipos de color")
    parser.add_argument("--calibrador",  default="calibrador.py",
                        help="Ruta al calibrador (default: calibrador.py)")
    parser.add_argument("--longitud",    type=float, default=95.0, help="Longitud del campo en metros")
    parser.add_argument("--anchura",     type=float, default=54.0, help="Anchura del campo en metros")
    parser.add_argument("--n_keyframes", type=int,   default=7,    help="Nº de keyframes a calibrar")
    parser.add_argument("--frame_skip",  type=int,   default=2,    help="Procesar 1 de cada N frames")
    parser.add_argument("--frames_dir",  default="keyframes_calibracion",
                        help="Carpeta para guardar frames y matrices")
    parser.add_argument("--output_video",   default="output_tactico.mp4")
    parser.add_argument("--output_parquet", default="trayectorias.parquet")
    parser.add_argument("--solo_analisis",  action="store_true",
                        help="Solo detectar keyframes, sin calibrar ni procesar")
    args = parser.parse_args()

    # ── Validaciones ──────────────────────────────────────────────
    if not os.path.exists(args.video):
        print(f"❌ Vídeo no encontrado: {args.video}")
        sys.exit(1)
    if not os.path.exists(args.calibrador):
        print(f"❌ Calibrador no encontrado: {args.calibrador}")
        print(f"   Asegúrate de que calibrador.py está en el mismo directorio.")
        sys.exit(1)

    # ── PASO 1: Detectar cambios de cámara ────────────────────────
    keyframes = analizar_cambios_camara(
        args.video, n_keyframes=args.n_keyframes
    )

    if args.solo_analisis:
        print("\n✅ Modo solo_analisis: terminando aquí.")
        return

    # ── PASO 2: Calibrar keyframes ────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Vas a calibrar {len(keyframes)} frames manualmente.")
    print(f"  Para cada uno se abrirá la ventana del calibrador.")
    print(f"  Si ya calibraste alguno antes, se reutilizará automáticamente.")
    input("  Presiona ENTER para empezar... ")

    keyframes_H = calibrar_keyframes(
        video_path    = args.video,
        keyframes     = keyframes,
        calibrador_py = args.calibrador,
        frames_dir    = args.frames_dir,
    )

    if not keyframes_H:
        print("❌ No se calibró ningún keyframe. Abortando.")
        sys.exit(1)

    # ── PASO 3: Cargar modelos y prototipos ───────────────────────
    try:
        from ultralytics import YOLO
    except ImportError:
        print("❌ ultralytics no instalado. Ejecuta: pip install ultralytics")
        sys.exit(1)

    print(f"\n📦 Cargando modelos...")
    model      = YOLO(args.model)
    model_ball = YOLO(args.model_ball)

    with open(args.prototypes, "rb") as f:
        class_prototypes = pickle.load(f)
    print(f"   ✅ Modelos y prototipos cargados.")

    # ── PASO 4: Procesar vídeo ────────────────────────────────────
    df = procesar_video(
        video_path       = args.video,
        keyframes_H      = keyframes_H,
        model            = model,
        model_ball       = model_ball,
        class_prototypes = class_prototypes,
        longitud_m       = args.longitud,
        anchura_m        = args.anchura,
        frame_skip       = args.frame_skip,
        output_video     = args.output_video,
        output_parquet   = args.output_parquet,
    )

    # ── PASO 5: Resumen de analíticas ────────────────────────────
    if not df.empty:
        print(f"\n{'='*60}")
        print(f"  RESUMEN POST-PARTIDO")
        print(f"{'='*60}")
        print(f"  Jugadores únicos detectados: "
              f"{df.index.get_level_values('player_id').nunique()}")
        print(f"  Total de registros:          {len(df)}")
        print()

        for pid, group in df.groupby("player_id"):
            xy   = group[["x","y"]].values
            dist = float(np.sqrt(((np.diff(xy,axis=0))**2).sum(axis=1)).sum()) if len(xy)>1 else 0
            print(f"  {pid:<25}  dist={dist:6.1f}m")

    print(f"\n✅ Pipeline completo.")


if __name__ == "__main__":
    main()