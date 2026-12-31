"""
pipeline_tactico_veo.py
========================
Pipeline táctico VEO panorámico: etiquetado manual + mapa 2D.
Sin corrección de distorsión — usa los frames raw directamente.

FASE 1 — Etiquetado (genera / actualiza prototypes.pkl):
  Muestrea N frames del vídeo, detecta jugadores en ambas cámaras y
  muestra cada crop para que el usuario asigne equipo con el teclado:
    1 = Local       2 = Visitante
    3 = GK Local    4 = GK Visitante
    5 = Árbitro     Enter = aceptar sugerencia automática    s = saltar

FASE 2 — Mapa táctico:
  Procesa el vídeo con YOLO + ByteTrack, clasifica jugadores por color,
  proyecta al campo con las homografías y genera salida a 1920×1080.

USO:
  python pipeline_tactico_veo.py --show
  python pipeline_tactico_veo.py --skip_label --show
  python pipeline_tactico_veo.py --reset_pkl --show
  python pipeline_tactico_veo.py --output salida.mp4
  python pipeline_tactico_veo.py --frame_start 5000 --frame_end 10000
  python pipeline_tactico_veo.py --samples 3
"""

import argparse
import os
import pickle
import sys
from collections import defaultdict, deque

import cv2
import numpy as np

# ─── RUTAS ───────────────────────────────────────────────────────────────────

VIDEO    = "data/videos/veo_panoramico.mp4"
H_TOP    = "data/homography/H_veo_top.npy"
H_BOT    = "data/homography/H_veo_bottom.npy"
PKL_PATH = "prototypes.pkl"
PKL_ALT  = "prototypes_CGI_GRA.pkl"
MODEL_P  = "runs/detect/modelo_players_v23/weights/best.pt"
MODEL_B  = "runs/detect/modelo_ball_v33/weights/best.pt"

# ─── CAMPO ───────────────────────────────────────────────────────────────────

FIELD_L     = 95.4
FIELD_W     = 64.6
FIELD_SPLIT = FIELD_L / 2.0

# ─── DETECCIÓN ───────────────────────────────────────────────────────────────

CONF_P = 0.35
CONF_B = 0.25
IMGSZ  = 1280

# ─── LAYOUT SALIDA 1920×1080 ─────────────────────────────────────────────────
# Panel izquierdo: dos cámaras apiladas  (960 × 1080)
# Panel derecho  : mapa 2D              (960 × 1080)

OUT_W       = 1920
OUT_H       = 1080
CAM_PAN_W   = OUT_W // 2          # 960
CAM_H_EACH  = OUT_H // 2          # 540 por cámara

# Escala del mapa para que quepa en el panel derecho (960×1080)
# FIELD_L=95.4 → 95.4*9=859 + 40 margen = 899 px < 960 ✓
# FIELD_W=64.6 → 64.6*9=581 + 40 margen = 621 px < 1080 ✓
MAP_SCALE = 9
MAP_OX    = 20
MAP_OY    = 20

# ─── FUSIÓN CÁMARAS ──────────────────────────────────────────────────────────

DUP_DIST = 2.5   # metros: par más cercano → mismo jugador
CAM_BUFF = 6.0   # metros de solape aceptado más allá de cada mitad

TRAIL_LEN = 90

# ─── CLASES Y COLORES ────────────────────────────────────────────────────────

CLASSES = ["player_home", "player_away", "gk_home", "gk_away", "referee"]

KEY_MAP = {
    '1': "player_home",
    '2': "player_away",
    '3': "gk_home",
    '4': "gk_away",
    '5': "referee",
    's': "SKIP",
}

TEAM_BGR = {               # BGR
    "player_home": (200,  60,  60),
    "player_away": ( 50,  50, 220),
    "gk_home":     (  0, 210, 210),
    "gk_away":     (  0, 140, 255),
    "referee":     ( 60, 200,  60),
    None:          (150, 150, 150),
}

TEAM_ES = {
    "player_home": "Local",
    "player_away": "Visitante",
    "gk_home":     "GK Local",
    "gk_away":     "GK Visit.",
    "referee":     "Árbitro",
    None:          "?",
}


# ══════════════════════════════════════════════════════════════════════════════
# SPLIT DE FRAME (sin corrección de distorsión)
# ══════════════════════════════════════════════════════════════════════════════

def split_raw(frame: np.ndarray):
    """Divide el frame VEO apilado en mitad superior e inferior, sin remap."""
    mid = frame.shape[0] // 2
    return frame[:mid].copy(), frame[mid:].copy()


def resize_cam(img: np.ndarray) -> np.ndarray:
    """Escala una cámara para que quepa en CAM_PAN_W × CAM_H_EACH."""
    h, w = img.shape[:2]
    scale = min(CAM_PAN_W / w, CAM_H_EACH / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (nw, nh))
    canvas = np.zeros((CAM_H_EACH, CAM_PAN_W, 3), np.uint8)
    y0 = (CAM_H_EACH - nh) // 2
    x0 = (CAM_PAN_W - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


# ══════════════════════════════════════════════════════════════════════════════
# COLOR Y CLASIFICACIÓN
# ══════════════════════════════════════════════════════════════════════════════

def get_torso_crop(crop: np.ndarray) -> np.ndarray:
    h, w = crop.shape[:2]
    return crop[int(h * 0.20):int(h * 0.60), int(w * 0.20):int(w * 0.80)]


def get_player_color(crop: np.ndarray):
    crop_rs = cv2.resize(crop, (48, 48))
    hsv = cv2.cvtColor(crop_rs, cv2.COLOR_BGR2HSV)

    mask_green = cv2.inRange(hsv, np.array([35, 40, 40]), np.array([85, 255, 255]))
    mask_skin  = cv2.inRange(hsv, np.array([ 0, 20, 70]), np.array([25, 170, 255]))
    mask_white = (hsv[:, :, 1] < 30) & (hsv[:, :, 2] > 200)

    wmap = np.ones((48, 48), dtype=np.float32)
    wmap[8:40, 12:36] = 2.0
    mask_valid = (~((mask_green > 0) | (mask_skin > 0) | mask_white)).astype(np.float32) * wmap

    if mask_valid.sum() < 20:
        return np.array([128., 128., 128.]), np.array([128., 128., 128.]), []

    flat_w = np.clip((mask_valid.flatten() * 2).astype(int), 0, 4)
    pixels = crop_rs.reshape(-1, 3).astype(np.float32)
    px_w   = np.repeat(pixels, flat_w, axis=0)

    median_c = np.median(px_w, axis=0).astype(np.float32)
    mean_c   = np.mean(px_w,   axis=0).astype(np.float32)

    k = min(3, len(px_w))
    if k >= 2:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, labels, centers = cv2.kmeans(px_w, k, None, criteria, 3,
                                         cv2.KMEANS_RANDOM_CENTERS)
        counts = np.bincount(labels.flatten(), minlength=k)
        top3 = [centers[i].astype(np.float32) for i in np.argsort(-counts)]
    else:
        top3 = [mean_c]

    return median_c, mean_c, top3


def classify_player(crop: np.ndarray, prototypes: dict):
    """Devuelve (clase, score). Score más bajo = más seguro."""
    if not prototypes:
        return None, float("inf")
    torso = get_torso_crop(crop)
    median_c, mean_c, top3 = get_player_color(torso)

    best_cls, best_score = None, float("inf")
    for cls, proto in prototypes.items():
        d_med = np.linalg.norm(median_c - proto["median"])
        d_mea = np.linalg.norm(mean_c   - proto["mean"])
        proto_top3 = proto.get("top3", [])
        if len(top3) > 0 and len(proto_top3) > 0:
            d_clust = min(np.linalg.norm(c - pc)
                          for c in top3 for pc in np.atleast_2d(proto_top3))
        else:
            d_clust = (d_med + d_mea) / 2
        score = 0.1 * d_med + 0.4 * d_mea + 0.5 * d_clust
        if score < best_score:
            best_score, best_cls = score, cls

    return best_cls, best_score


# ══════════════════════════════════════════════════════════════════════════════
# CAMPO 2D
# ══════════════════════════════════════════════════════════════════════════════

_AP  = 16.5
_AW  = 40.32
_A6  =  5.5
_BW  = 18.32
_RCC =  9.15
_PEN = 11.0


def _m2px(X: float, Y: float) -> tuple:
    return int(MAP_OX + X * MAP_SCALE), int(MAP_OY + Y * MAP_SCALE)


def build_field_base() -> np.ndarray:
    W_px = int(FIELD_W * MAP_SCALE) + 2 * MAP_OY
    L_px = int(FIELD_L * MAP_SCALE) + 2 * MAP_OX
    img  = np.zeros((W_px, L_px, 3), np.uint8)

    Lx = int(FIELD_L * MAP_SCALE)
    Ly = int(FIELD_W * MAP_SCALE)
    ox, oy = MAP_OX, MAP_OY
    W = (255, 255, 255)

    cv2.rectangle(img, (ox, oy), (ox + Lx, oy + Ly), (30, 100, 30), -1)
    cv2.rectangle(img, (ox, oy), (ox + Lx, oy + Ly), W, 2)

    cx = ox + Lx // 2
    cv2.line(img, (cx, oy), (cx, oy + Ly), W, 1)

    cym = oy + Ly // 2
    cv2.circle(img, (ox + Lx // 2, cym), int(_RCC * MAP_SCALE), W, 1)
    cv2.circle(img, (ox + Lx // 2, cym), 3, W, -1)

    aw, ad = int(_AW * MAP_SCALE), int(_AP * MAP_SCALE)
    ay1 = oy + (Ly - aw) // 2
    ay2 = ay1 + aw
    cv2.rectangle(img, (ox,           ay1), (ox + ad,      ay2), W, 1)
    cv2.rectangle(img, (ox + Lx - ad, ay1), (ox + Lx,      ay2), W, 1)

    bw, bd = int(_BW * MAP_SCALE), int(_A6 * MAP_SCALE)
    by1 = oy + (Ly - bw) // 2
    by2 = by1 + bw
    cv2.rectangle(img, (ox,           by1), (ox + bd,      by2), W, 1)
    cv2.rectangle(img, (ox + Lx - bd, by1), (ox + Lx,      by2), W, 1)

    pen_r  = int(_RCC * MAP_SCALE)
    pen_xl = ox + int((_AP + _PEN) * MAP_SCALE)
    pen_xr = ox + int((FIELD_L - _AP - _PEN) * MAP_SCALE)
    cv2.ellipse(img, (pen_xl, cym), (pen_r, pen_r), 0, -53,  53, W, 1)
    cv2.ellipse(img, (pen_xr, cym), (pen_r, pen_r), 0, 127, 233, W, 1)
    cv2.circle(img, (pen_xl, cym), 3, W, -1)
    cv2.circle(img, (pen_xr, cym), 3, W, -1)

    r1 = max(1, MAP_SCALE)
    for xc, yc, a0, a1 in [(0, 0, 0, 90), (0, FIELD_W, -90, 0),
                             (FIELD_L, 0, 90, 180), (FIELD_L, FIELD_W, 180, 270)]:
        cv2.ellipse(img, _m2px(xc, yc), (r1, r1), 0, a0, a1, W, 1)

    return img


def draw_legend(img: np.ndarray) -> None:
    x0 = img.shape[1] - 140
    y0 = img.shape[0] - 115
    cv2.rectangle(img, (x0 - 4, y0 - 8), (img.shape[1] - 2, img.shape[0] - 2),
                  (30, 30, 30), -1)
    for i, cls in enumerate(CLASSES):
        col = TEAM_BGR[cls]
        yl  = y0 + i * 21
        cv2.circle(img, (x0 + 7, yl + 6), 7, col, -1)
        cv2.circle(img, (x0 + 7, yl + 6), 8, (200, 200, 200), 1)
        cv2.putText(img, TEAM_ES[cls], (x0 + 20, yl + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)


def draw_map(field_base: np.ndarray, players: list,
             trails: dict, ball_pos, ball_trail: deque) -> np.ndarray:
    img = field_base.copy()

    for key, trail in trails.items():
        if len(trail) < 2:
            continue
        cls = trail[-1][2] if trail else None
        col = TEAM_BGR.get(cls, TEAM_BGR[None])
        for i in range(1, len(trail)):
            alpha = i / len(trail)
            c = tuple(int(v * alpha * 0.4) for v in col)
            cv2.line(img, _m2px(*trail[i-1][:2]), _m2px(*trail[i][:2]), c, 1)

    for X, Y, cls, lbl in players:
        col = TEAM_BGR.get(cls, TEAM_BGR[None])
        pt  = _m2px(X, Y)
        cv2.circle(img, pt, 8, col,            -1)
        cv2.circle(img, pt, 9, (255, 255, 255), 1)
        cv2.putText(img, str(lbl), (pt[0] + 6, pt[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (255, 255, 255), 1, cv2.LINE_AA)

    bt = list(ball_trail)
    for i in range(1, len(bt)):
        alpha = i / len(bt)
        cv2.line(img, _m2px(*bt[i-1]), _m2px(*bt[i]),
                 (int(alpha*40), int(alpha*200), int(alpha*220)), 1)

    if ball_pos is not None:
        bpt = _m2px(*ball_pos)
        cv2.circle(img, bpt, 7,  (0, 220, 240), -1)
        cv2.circle(img, bpt, 9,  (255, 255, 255), 2)

    draw_legend(img)
    return img


def center_map_in_panel(field_map: np.ndarray) -> np.ndarray:
    """Centra el mapa en un panel de OUT_W//2 × OUT_H."""
    panel = np.zeros((OUT_H, OUT_W // 2, 3), np.uint8)
    mh, mw = field_map.shape[:2]
    y0 = (OUT_H - mh) // 2
    x0 = (OUT_W // 2 - mw) // 2
    y0 = max(0, y0); x0 = max(0, x0)
    ph = min(mh, OUT_H - y0)
    pw = min(mw, OUT_W // 2 - x0)
    panel[y0:y0 + ph, x0:x0 + pw] = field_map[:ph, :pw]
    return panel


# ══════════════════════════════════════════════════════════════════════════════
# PROYECCIÓN PÍXEL → CAMPO
# ══════════════════════════════════════════════════════════════════════════════

def px_to_field(pts_px: list, H: np.ndarray) -> np.ndarray:
    if not pts_px:
        return np.empty((0, 2), dtype=np.float32)
    pts = np.array(pts_px, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def foot_pt(x1, y1, x2, y2):
    return (x1 + x2) / 2.0, float(y2)


def ball_pt(x1, y1, x2, y2):
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def in_field(X, Y, margin=3.0) -> bool:
    return (-margin < X < FIELD_L + margin) and (-margin < Y < FIELD_W + margin)


# ══════════════════════════════════════════════════════════════════════════════
# FUSIÓN INTELIGENTE DE CÁMARAS
# ══════════════════════════════════════════════════════════════════════════════

def merge_cam_detections(dets_A: list, dets_B: list) -> list:
    """
    dets_A / dets_B: [(key, X, Y, cls), ...]
    Cam A cubre X ∈ [0, SPLIT+BUFF], cam B cubre X ∈ [SPLIT-BUFF, FIELD_L].
    En la zona de solape, gana la cámara propietaria del territorio.
    """
    filtered_A = [(k, X, Y, c) for k, X, Y, c in dets_A
                  if in_field(X, Y) and X <= FIELD_SPLIT + CAM_BUFF]
    filtered_B = [(k, X, Y, c) for k, X, Y, c in dets_B
                  if in_field(X, Y) and X >= FIELD_SPLIT - CAM_BUFF]

    skip_A, skip_B = set(), set()
    for i, (_, Xa, Ya, _) in enumerate(filtered_A):
        if Xa < FIELD_SPLIT - CAM_BUFF:
            continue
        for j, (_, Xb, Yb, _) in enumerate(filtered_B):
            if Xb > FIELD_SPLIT + CAM_BUFF:
                continue
            if ((Xa - Xb)**2 + (Ya - Yb)**2)**0.5 < DUP_DIST:
                if (Xa + Xb) / 2 < FIELD_SPLIT:
                    skip_B.add(j)
                else:
                    skip_A.add(i)
                break

    result  = [d for i, d in enumerate(filtered_A) if i not in skip_A]
    result += [d for j, d in enumerate(filtered_B) if j not in skip_B]
    return result


# ══════════════════════════════════════════════════════════════════════════════
# KALMAN PARA BALÓN
# ══════════════════════════════════════════════════════════════════════════════

class BallKalman:
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.transitionMatrix    = np.array([[1,0,1,0],[0,1,0,1],
                                                 [0,0,1,0],[0,0,0,1]], np.float32)
        self.kf.measurementMatrix   = np.array([[1,0,0,0],[0,1,0,0]], np.float32)
        self.kf.processNoiseCov     = np.eye(4, dtype=np.float32) * 0.5
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2.0
        self.kf.errorCovPost        = np.eye(4, dtype=np.float32)
        self.initialized = False
        self.lost_frames = 0

    def update(self, X: float, Y: float):
        m = np.array([[X], [Y]], dtype=np.float32)
        if not self.initialized:
            self.kf.statePost = np.array([[X],[Y],[0],[0]], dtype=np.float32)
            self.initialized  = True
        self.kf.correct(m)
        self.lost_frames = 0

    def predict(self):
        if not self.initialized:
            return None
        pred = self.kf.predict()
        self.lost_frames += 1
        if self.lost_frames > 30:
            self.initialized = False
            return None
        return float(pred[0]), float(pred[1])


# ══════════════════════════════════════════════════════════════════════════════
# REGISTRO DE TRACKS
# ══════════════════════════════════════════════════════════════════════════════

class TrackRegistry:
    def __init__(self, prototypes: dict):
        self.prototypes = prototypes
        self._cache: dict  = {}
        self._labels: dict = {}
        self._next = 1

    def get(self, cam: str, tid: int, crop: np.ndarray) -> str:
        key = (cam, tid)
        if key not in self._cache:
            cls, _ = classify_player(crop, self.prototypes)
            self._cache[key] = cls
        if key not in self._labels:
            self._labels[key] = self._next
            self._next += 1
        return self._cache[key]

    def label(self, cam: str, tid: int) -> int:
        return self._labels.get((cam, tid), 0)


# ══════════════════════════════════════════════════════════════════════════════
# DETECCIÓN
# ══════════════════════════════════════════════════════════════════════════════

def detect_track(model, img: np.ndarray, conf: float) -> list:
    res = model.track(img, imgsz=IMGSZ, conf=conf, persist=True,
                       tracker="bytetrack.yaml", verbose=False)
    out = []
    for r in res:
        if r.boxes is None:
            continue
        boxes = r.boxes.xyxy.cpu().numpy().astype(int)
        confs = r.boxes.conf.cpu().numpy()
        ids   = (r.boxes.id.cpu().numpy().astype(int)
                 if r.boxes.id is not None else np.full(len(boxes), -1))
        for box, c, tid in zip(boxes, confs, ids):
            out.append((int(tid), *box.tolist(), float(c)))
    return out


def detect_once(model, img: np.ndarray, conf: float) -> list:
    res = model.predict(img, imgsz=IMGSZ, conf=conf, verbose=False)
    out = []
    for r in res:
        if r.boxes is None:
            continue
        for box, c in zip(r.boxes.xyxy.cpu().numpy().astype(int),
                           r.boxes.conf.cpu().numpy()):
            out.append((-1, *box.tolist(), float(c)))
    return out


# ══════════════════════════════════════════════════════════════════════════════
# FASE 1 — ETIQUETADO INTERACTIVO
# ══════════════════════════════════════════════════════════════════════════════

def _build_label_ui(crop: np.ndarray, suggestion: str, score: float,
                    idx: int, total: int, frame_n: int) -> np.ndarray:
    TARGET_H = 420
    h, w = crop.shape[:2]
    scale  = TARGET_H / h if h > 0 else 1.0
    crop_r = cv2.resize(crop, (max(1, int(w * scale)), TARGET_H))
    cr_h, cr_w = crop_r.shape[:2]

    PANEL_W = max(cr_w + 20, 340)
    PANEL_H = cr_h + 180
    panel   = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)

    x0 = (PANEL_W - cr_w) // 2
    panel[10:10 + cr_h, x0:x0 + cr_w] = crop_r

    y = cr_h + 22
    sug_col = TEAM_BGR.get(suggestion, (200, 200, 200))

    def txt(s, yy, col=(200, 200, 200), sc=0.46, th=1):
        cv2.putText(panel, s, (10, yy),
                    cv2.FONT_HERSHEY_SIMPLEX, sc, col, th, cv2.LINE_AA)

    txt(f"Jugador {idx + 1}/{total}  |  frame {frame_n}", y)
    y += 22
    if suggestion:
        conf_pct = max(0, 100 - int(score / 3))
        txt(f"Sug: {TEAM_ES.get(suggestion,'?')}  ({conf_pct}% confianza)",
            y, col=sug_col, sc=0.52)
    else:
        txt("Sin prototipo — etiqueta manualmente", y, col=(80, 80, 220))
    y += 26
    txt("1=Local  2=Visit.  3=GK-L  4=GK-V  5=Arb  s=Saltar", y)
    y += 18
    txt("Enter=aceptar sugerencia   Esc=terminar etiquetado", y)

    return panel


def phase1_label(video: str, model_p, prototypes: dict, n_samples: int = 5) -> dict:
    cap   = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if total <= 0:
        print("  ⚠  No se pudo leer el vídeo.")
        return prototypes

    idxs = np.linspace(0, total - 1, n_samples, dtype=int)
    print(f"\n  Frames a etiquetar: {idxs.tolist()}")

    team_samples = {cls: [] for cls in CLASSES}

    frames = []
    cap = cv2.VideoCapture(video)
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frames.append((int(idx), frame.copy()))
        else:
            print(f"  ⚠  No se pudo leer frame {idx}")
    cap.release()
    print(f"  Frames cargados: {len(frames)}")

    WIN = "Etiquetado VEO"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    finish = False

    for frame_n, frame in frames:
        if finish:
            break
        print(f"\n  Frame {frame_n}")
        top, bot = split_raw(frame)

        all_crops = []
        for cam_img in (top, bot):
            res = model_p.predict(cam_img, imgsz=IMGSZ, conf=CONF_P, verbose=False)
            if res[0].boxes is None:
                continue
            for box in res[0].boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = map(int, box)
                crop = cam_img[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                all_crops.append(crop)

        for idx, crop in enumerate(all_crops):
            suggestion, score = classify_player(crop, prototypes)
            panel = _build_label_ui(crop, suggestion, score,
                                    idx, len(all_crops), frame_n)
            cv2.resizeWindow(WIN, panel.shape[1], panel.shape[0])
            cv2.imshow(WIN, panel)

            while True:
                k = cv2.waitKey(0) & 0xFF
                if k == 27:
                    finish = True
                    break
                elif k in (13, 10):
                    cls = suggestion
                    break
                key_char = chr(k).lower() if 32 <= k < 128 else ""
                if key_char in KEY_MAP:
                    cls = KEY_MAP[key_char]
                    break

            if finish:
                break
            if cls == "SKIP" or cls is None:
                continue

            torso = get_torso_crop(crop)
            median_c, mean_c, top3 = get_player_color(torso)
            team_samples[cls].append({"median": median_c, "mean": mean_c, "top3": top3})
            print(f"    → {TEAM_ES.get(cls, cls)}")

    cv2.destroyWindow(WIN)

    new_proto = dict(prototypes)
    for cls, samples in team_samples.items():
        if not samples:
            continue
        medians  = np.array([s["median"] for s in samples])
        means    = np.array([s["mean"]   for s in samples])
        top3_all = [c for s in samples for c in s["top3"]]

        if cls in new_proto:
            old = new_proto[cls]
            new_proto[cls] = {
                "median": 0.7 * old["median"] + 0.3 * np.mean(medians, axis=0),
                "mean":   0.7 * old["mean"]   + 0.3 * np.mean(means,   axis=0),
                "top3":   np.array(top3_all) if top3_all else old.get("top3", np.array([])),
            }
        else:
            new_proto[cls] = {
                "median": np.mean(medians, axis=0),
                "mean":   np.mean(means,   axis=0),
                "top3":   np.array(top3_all) if top3_all else np.array([]),
            }
        print(f"  ✓ {cls}: {len(samples)} muestras nuevas")

    return new_proto


# ══════════════════════════════════════════════════════════════════════════════
# FASE 2 — PIPELINE PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

def phase2_map(args, prototypes: dict):
    from ultralytics import YOLO

    for path, name in [(args.h_top, "H_TOP"), (args.h_bot, "H_BOT")]:
        if not os.path.exists(path):
            sys.exit(f"  ✗ No se encontró {name}: {path}")
    H_top = np.load(args.h_top)
    H_bot = np.load(args.h_bot)
    print(f"  Homografías cargadas.")

    print("  Cargando modelos YOLO…")
    m_p = YOLO(args.model_p)
    m_b = YOLO(args.model_b)
    m_p.overrides["verbose"] = False
    m_b.overrides["verbose"] = False

    cap   = cv2.VideoCapture(args.video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0

    field_base = build_field_base()

    writer = None
    if args.output:
        writer = cv2.VideoWriter(
            args.output,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps / max(1, args.step),
            (OUT_W, OUT_H),
        )
        print(f"  Salida: {args.output}  ({OUT_W}×{OUT_H})")

    registry   = TrackRegistry(prototypes)
    trails     = defaultdict(list)
    ball_kf    = BallKalman()
    ball_trail: deque = deque(maxlen=TRAIL_LEN)

    n = args.frame_start
    if n > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, n)

    print(f"\n  Procesando frames {n}…{args.frame_end or total}\n")

    while True:
        ret, full = cap.read()
        if not ret:
            break
        if args.frame_end and n >= args.frame_end:
            break
        n += 1
        if (n - args.frame_start) % args.step != 0:
            continue

        img_top, img_bot = split_raw(full)

        det_p_top = detect_track(m_p, img_top, CONF_P)
        det_p_bot = detect_track(m_p, img_bot, CONF_P)
        det_b_top = detect_once(m_b,  img_top, CONF_B)
        det_b_bot = detect_once(m_b,  img_bot, CONF_B)

        def project_players(dets, cam_img, H, cam_id):
            out = []
            for tid, x1, y1, x2, y2, _ in dets:
                if tid < 0:
                    continue
                crop = cam_img[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                cls = registry.get(cam_id, tid, crop)
                fx, fy = foot_pt(x1, y1, x2, y2)
                pts = px_to_field([[fx, fy]], H)
                if not len(pts):
                    continue
                X, Y = pts[0]
                out.append(((cam_id, tid), X, Y, cls))
            return out

        dets_A = project_players(det_p_top, img_top, H_top, 'A')
        dets_B = project_players(det_p_bot, img_bot, H_bot, 'B')
        merged = merge_cam_detections(dets_A, dets_B)

        active_keys   = set()
        players_draw  = []
        for key, X, Y, cls in merged:
            X = float(np.clip(X, 0, FIELD_L))
            Y = float(np.clip(Y, 0, FIELD_W))
            trails[key].append((X, Y, cls))
            if len(trails[key]) > TRAIL_LEN:
                trails[key].pop(0)
            active_keys.add(key)
            players_draw.append((X, Y, cls, registry.label(*key)))

        ball_dets = []
        for dets, H in [(det_b_top, H_top), (det_b_bot, H_bot)]:
            for _, x1, y1, x2, y2, c in dets:
                bx, by = ball_pt(x1, y1, x2, y2)
                pts = px_to_field([[bx, by]], H)
                if not len(pts):
                    continue
                X, Y = pts[0]
                if in_field(X, Y):
                    ball_dets.append((X, Y, c))

        ball_pos = None
        if ball_dets:
            best = max(ball_dets, key=lambda d: d[2])
            ball_kf.update(best[0], best[1])
        pred = ball_kf.predict()
        if pred:
            ball_pos = pred
            ball_trail.append(pred)

        if args.show or writer:
            # ── Panel cámaras (izquierda) ────────────────────────────────────
            vis_top = img_top.copy()
            vis_bot = img_bot.copy()

            for tid, x1, y1, x2, y2, _ in det_p_top:
                if tid < 0:
                    continue
                crop = img_top[y1:y2, x1:x2]
                cls  = registry.get('A', tid, crop) if crop.size > 0 else None
                col  = TEAM_BGR.get(cls, TEAM_BGR[None])
                cv2.rectangle(vis_top, (x1, y1), (x2, y2), col, 2)
                cv2.putText(vis_top, str(registry.label('A', tid)),
                            (x1, max(y1 - 4, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)

            for tid, x1, y1, x2, y2, _ in det_p_bot:
                if tid < 0:
                    continue
                crop = img_bot[y1:y2, x1:x2]
                cls  = registry.get('B', tid, crop) if crop.size > 0 else None
                col  = TEAM_BGR.get(cls, TEAM_BGR[None])
                cv2.rectangle(vis_bot, (x1, y1), (x2, y2), col, 2)
                cv2.putText(vis_bot, str(registry.label('B', tid)),
                            (x1, max(y1 - 4, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)

            for _, x1, y1, x2, y2, _ in det_b_top:
                cv2.rectangle(vis_top, (x1,y1),(x2,y2),(0,220,240),2)
            for _, x1, y1, x2, y2, _ in det_b_bot:
                cv2.rectangle(vis_bot, (x1,y1),(x2,y2),(0,220,240),2)

            for vis, lbl in [(vis_top, "CAM A"), (vis_bot, "CAM B")]:
                cv2.putText(vis, lbl, (8, 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
                cv2.putText(vis, lbl, (8, 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 1)

            cam_top_r = resize_cam(vis_top)
            cam_bot_r = resize_cam(vis_bot)
            cam_panel = np.zeros((OUT_H, CAM_PAN_W, 3), np.uint8)
            cam_panel[:CAM_H_EACH]                   = cam_top_r
            cam_panel[OUT_H - CAM_H_EACH:OUT_H]      = cam_bot_r

            # ── Panel mapa (derecha) ─────────────────────────────────────────
            active_trails = {k: v for k, v in trails.items() if k in active_keys}
            field_map  = draw_map(field_base, players_draw, active_trails,
                                  ball_pos, ball_trail)
            map_panel  = center_map_in_panel(field_map)

            info = (f"Frame {n}/{total} | "
                    f"Jugadores: {len(players_draw)} | "
                    f"Balon: {'si' if ball_pos else 'no'}")
            for panel in (cam_panel, map_panel):
                cv2.putText(panel, info, (8, OUT_H - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2)
                cv2.putText(panel, info, (8, OUT_H - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

            composite = np.hstack([cam_panel, map_panel])   # 1920×1080

            if args.show:
                cv2.namedWindow("VEO Táctico", cv2.WINDOW_NORMAL)
                cv2.resizeWindow("VEO Táctico", OUT_W, OUT_H)
                cv2.imshow("VEO Táctico", composite)
                if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                    break

            if writer:
                writer.write(composite)

        pct = n / total * 100 if total else 0
        print(f"  Frame {n:>6}/{total} [{pct:5.1f}%]"
              f"  jug={len(players_draw):>2}"
              f"  balon={'OK' if ball_pos else '--'}")

    cap.release()
    if writer:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()
    print(f"\n  Listo. Frames procesados: {n - args.frame_start}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(
        description="Pipeline táctico VEO: etiquetado + mapa 2D (1920×1080)",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--video",       default=VIDEO,    help="Ruta al vídeo VEO")
    p.add_argument("--h_top",       default=H_TOP,    help="Homografía cámara superior")
    p.add_argument("--h_bot",       default=H_BOT,    help="Homografía cámara inferior")
    p.add_argument("--pkl",         default=PKL_PATH, help="Archivo prototypes.pkl")
    p.add_argument("--model_p",     default=MODEL_P,  help="Modelo YOLO jugadores")
    p.add_argument("--model_b",     default=MODEL_B,  help="Modelo YOLO balón")
    p.add_argument("--output",      default=None,     help="Vídeo de salida (.mp4)")
    p.add_argument("--show",        action="store_true")
    p.add_argument("--skip_label",  action="store_true", help="Saltar etiquetado")
    p.add_argument("--reset_pkl",   action="store_true", help="Empezar PKL desde cero")
    p.add_argument("--samples",     type=int, default=5, help="Frames para etiquetar")
    p.add_argument("--frame_start", type=int, default=0)
    p.add_argument("--frame_end",   type=int, default=None)
    p.add_argument("--step",        type=int, default=1,
                   help="Procesar 1 de cada N frames")
    args = p.parse_args()

    if not args.output and not args.show:
        args.show = True

    print("\n" + "═" * 60)
    print("  PIPELINE TÁCTICO VEO  —  salida 1920×1080")
    print("═" * 60)
    print(f"  Vídeo : {args.video}")
    print(f"  H top : {args.h_top}")
    print(f"  H bot : {args.h_bot}")
    print(f"  PKL   : {args.pkl}")

    # ── Cargar prototipos ────────────────────────────────────────────────────
    prototypes = {}
    if args.reset_pkl:
        print("  PKL: empezando desde cero (--reset_pkl)")
    else:
        for pkl_path in (args.pkl, PKL_ALT):
            if os.path.exists(pkl_path):
                with open(pkl_path, "rb") as f:
                    prototypes = pickle.load(f)
                print(f"  Prototipos: {pkl_path} ({len(prototypes)} clases)")
                break
        else:
            print("  Sin prototipos previos.")

    if not os.path.exists(args.video):
        sys.exit(f"\n  ✗ Vídeo no encontrado: {args.video}")

    # ── FASE 1 — Etiquetado ──────────────────────────────────────────────────
    if not args.skip_label:
        from ultralytics import YOLO
        print(f"\n{'─' * 60}")
        print("  FASE 1 — ETIQUETADO")
        print(f"{'─' * 60}")
        print("  1=Local  2=Visit.  3=GK-L  4=GK-V  5=Arb  s=Saltar  Enter=Aceptar  Esc=Fin")
        model_p = YOLO(args.model_p)
        model_p.overrides["verbose"] = False
        prototypes = phase1_label(args.video, model_p, prototypes, args.samples)
        with open(args.pkl, "wb") as f:
            pickle.dump(prototypes, f)
        print(f"\n  Prototipos guardados → {args.pkl}")
        del model_p

    if not prototypes:
        print("\n  ⚠  Sin prototipos — todos los jugadores aparecerán en gris.")

    # ── FASE 2 — Mapa táctico ────────────────────────────────────────────────
    print(f"\n{'─' * 60}")
    print("  FASE 2 — MAPA TÁCTICO")
    print(f"{'─' * 60}")
    phase2_map(args, prototypes)


if __name__ == "__main__":
    main()
