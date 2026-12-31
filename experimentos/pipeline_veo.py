"""
pipeline_veo.py
===============
Pipeline tactico para el panoramico VEO 2048x2048 apilado.

FLUJO POR FRAME:
  frame 2048x2048
    ├─ top = frame[:1024]  (cilindrica 2048x1024)
    │    └─[remap F_OUT=400]─▶ perspectiva 1280x720 (lineas rectas)
    │         └─[YOLO jugadores+bola]─▶ bboxes en espacio perspectiva
    │         └─[H_top · pie/centro]──▶ metros en el campo
    └─ bot = frame[1024:]  (cilindrica 2048x1024)
         └─[remap F_OUT=400]─▶ perspectiva 1280x720
               └─[YOLO jugadores+bola]─▶ bboxes
               └─[H_bot · pie/centro]──▶ metros en el campo
                                              ↓
                                      mapa tactico 2D

PREREQUISITO:
  python veo_calibrate.py --frame 3000   (genera H_veo_top.npy y _bottom.npy)

USO:
  python pipeline_veo.py --show --step 3
  python pipeline_veo.py --output salida.mp4
  python pipeline_veo.py --verify --verify_frame 3000
"""

import argparse
import os
import sys
import cv2
import numpy as np
from collections import defaultdict

# ─── MODELOS ────────────────────────────────────────────────────────────────
MODEL_PLAYERS = "runs/detect/modelo_players_v23/weights/best.pt"
MODEL_BALL    = "runs/detect/modelo_ball_v33/weights/best.pt"

# ─── RUTAS ──────────────────────────────────────────────────────────────────
VIDEO_PATH = "data/videos/veo_panoramico.mp4"
H_TOP_PATH = "data/videos/veo_panoramico_camA_homography.npy"
H_BOT_PATH = "data/videos/veo_panoramico_camB_homography.npy"

# ─── CAMPO ──────────────────────────────────────────────────────────────────
FIELD_LENGTH = 95.4     # metros (tu campo; ajusta si es diferente)
FIELD_WIDTH  = 64.6
FIELD_SPLIT  = FIELD_LENGTH / 2.0

# ─── PARAMETROS DE DETECCION ─────────────────────────────────────────────────
CONF_PLAYER = 0.35
CONF_BALL   = 0.25      # mas bajo: la bola es pequeña y se pierde facilmente
IMGSZ       = 1280

# ─── CORRECCION CILINDRICA -> PERSPECTIVA ────────────────────────────────────
# F_OUT=400 (focal pequeno) garantiza que todas las esquinas del campo
# caben en 1280x720 sin recorte (incluso la esquina cl a ~52 deg del centro).
# Esta correccion se aplica a cada frame antes de detectar y proyectar.
F_CYL   = 1067.0
F_OUT   =  800.0   # ver veo_calibrate.py para explicacion de por que 800
PERSP_W = 1280
PERSP_H =  720

# ─── VISUALIZACION ──────────────────────────────────────────────────────────
# Panel de camara muestra la imagen perspectiva (ya corregida)
DISP_W = PERSP_W   # = 1280
DISP_H = PERSP_H   # = 720

# Mapa 2D del campo
SCALE     = 8       # px/metro
MAP_W     = int(FIELD_LENGTH * SCALE) + 40
MAP_H     = int(FIELD_WIDTH  * SCALE) + 40
MAP_OX    = 20
MAP_OY    = 20
TRAIL_LEN = 90   # frames de trayectoria

# Colores BGR por track_id
_COLORS = [
    (0,0,220), (220,0,0), (0,180,0), (0,140,255),
    (220,0,220), (0,220,220), (100,0,150), (0,100,220),
    (180,90,0), (0,90,180), (90,180,0), (180,0,90),
]
def _col(tid): return _COLORS[int(tid) % len(_COLORS)]


# ─── REMAP CILINDRICO -> PERSPECTIVA (solo visualizacion) ───────────────────

def _build_remap():
    cx_in  = 2048 / 2.0;  cy_in  = 1024 / 2.0
    cx_out = PERSP_W / 2.0; cy_out = PERSP_H / 2.0
    xs, ys = np.meshgrid(np.arange(PERSP_W, dtype=np.float32),
                          np.arange(PERSP_H, dtype=np.float32))
    theta  = np.arctan((xs - cx_out) / F_OUT)
    map_x  = (F_CYL * theta + cx_in).astype(np.float32)
    map_y  = ((ys - cy_out) * (F_CYL / F_OUT) / np.cos(theta) + cy_in).astype(np.float32)
    return map_x, map_y

_MAP_X, _MAP_Y = _build_remap()


# ─── PROYECCION PIXEL -> CAMPO ───────────────────────────────────────────────

def px_to_field(pts_px, H):
    if len(pts_px) == 0:
        return np.empty((0, 2), dtype=np.float32)
    pts = np.array(pts_px, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def foot_pt(x1, y1, x2, y2):
    return (x1 + x2) / 2.0, float(y2)

def ball_pt(x1, y1, x2, y2):
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


# ─── KALMAN PARA BOLA ────────────────────────────────────────────────────────

class BallKalman:
    """Filtro Kalman 2D para suavizar la posicion del balon en metros."""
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

    def update(self, X, Y):
        meas = np.array([[X], [Y]], dtype=np.float32)
        if not self.initialized:
            self.kf.statePost = np.array([[X],[Y],[0],[0]], dtype=np.float32)
            self.initialized  = True
        self.kf.correct(meas)
        self.lost_frames = 0

    def predict(self):
        if not self.initialized:
            return None
        pred = self.kf.predict()
        self.lost_frames += 1
        if self.lost_frames > 30:   # perdida > 30 frames -> resetear
            self.initialized = False
            return None
        return float(pred[0]), float(pred[1])


# ─── MAPA 2D DEL CAMPO ───────────────────────────────────────────────────────

def _m2px(X, Y):
    return int(MAP_OX + X * SCALE), int(MAP_OY + Y * SCALE)


def _draw_lines(img):
    Lx = int(FIELD_LENGTH * SCALE)
    Ly = int(FIELD_WIDTH  * SCALE)
    ox, oy = MAP_OX, MAP_OY
    W = (255,255,255)
    cv2.rectangle(img, (ox,oy), (ox+Lx, oy+Ly), (0,100,0), -1)
    cv2.rectangle(img, (ox,oy), (ox+Lx, oy+Ly), W, 1)
    cx = ox + Lx//2
    cv2.line(img, (cx, oy), (cx, oy+Ly), W, 1)
    cv2.circle(img, (ox+Lx//2, oy+Ly//2), int(9.15*SCALE), W, 1)
    cv2.circle(img, (ox+Lx//2, oy+Ly//2), 2, W, -1)
    aw = int(40.32*SCALE); ad = int(16.5*SCALE)
    ay1 = oy+(Ly-aw)//2;   ay2 = ay1+aw
    cv2.rectangle(img, (ox, ay1),     (ox+ad, ay2),     W, 1)
    cv2.rectangle(img, (ox+Lx-ad,ay1),(ox+Lx, ay2),     W, 1)
    bw = int(18.32*SCALE); bd = int(5.5*SCALE)
    by1 = oy+(Ly-bw)//2;   by2 = by1+bw
    cv2.rectangle(img, (ox, by1),     (ox+bd, by2),     W, 1)
    cv2.rectangle(img, (ox+Lx-bd,by1),(ox+Lx, by2),     W, 1)
    cym = oy+Ly//2
    cv2.circle(img, (ox+int(27.5*SCALE), cym), 2, W, -1)
    cv2.circle(img, (ox+int((FIELD_LENGTH-27.5)*SCALE), cym), 2, W, -1)


def draw_map(positions, trails, ball_pos, ball_trail):
    img = np.zeros((MAP_H, MAP_W, 3), np.uint8)
    _draw_lines(img)

    # Trayectorias jugadores
    for tid, trail in trails.items():
        col = _col(tid)
        for i in range(1, len(trail)):
            a = i / len(trail)
            c = tuple(int(v*a*0.5) for v in col)
            cv2.line(img, _m2px(*trail[i-1]), _m2px(*trail[i]), c, 1)

    # Jugadores
    for tid, (X,Y) in positions.items():
        col = _col(tid)
        pt  = _m2px(X,Y)
        cv2.circle(img, pt, 5, col, -1)
        cv2.circle(img, pt, 7, (255,255,255), 1)
        cv2.putText(img, str(tid), (pt[0]+4, pt[1]-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, col, 1)

    # Trayectoria balon
    for i in range(1, len(ball_trail)):
        a = i / len(ball_trail)
        cv2.line(img, _m2px(*ball_trail[i-1]), _m2px(*ball_trail[i]),
                 (int(a*200), int(a*200), 0), 1)

    # Balon
    if ball_pos:
        bpt = _m2px(*ball_pos)
        cv2.circle(img, bpt, 6, (0,220,220), -1)
        cv2.circle(img, bpt, 8, (255,255,255), 2)
        cv2.putText(img, "O", (bpt[0]-4, bpt[1]+4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,0), 1)
    return img


# ─── CARGAR MODELOS ──────────────────────────────────────────────────────────

def load_models():
    from ultralytics import YOLO
    print("  Cargando modelos...")
    m_players = YOLO(MODEL_PLAYERS)
    m_ball    = YOLO(MODEL_BALL)
    m_players.overrides["verbose"] = False
    m_ball.overrides["verbose"]    = False
    print(f"  Jugadores: {MODEL_PLAYERS}")
    print(f"  Balon:     {MODEL_BALL}")
    return m_players, m_ball


def detect(model, img, conf, imgsz=IMGSZ, track=True):
    """Devuelve lista de (tid, x1, y1, x2, y2, conf)."""
    if track:
        res = model.track(img, imgsz=imgsz, conf=conf,
                           persist=True, tracker="bytetrack.yaml", verbose=False)
    else:
        res = model.predict(img, imgsz=imgsz, conf=conf, verbose=False)
    out = []
    for r in res:
        if r.boxes is None:
            continue
        boxes = r.boxes.xyxy.cpu().numpy().astype(int)
        confs = r.boxes.conf.cpu().numpy()
        ids   = (r.boxes.id.cpu().numpy().astype(int)
                 if r.boxes.id is not None else [-1]*len(boxes))
        for box, c, tid in zip(boxes, confs, ids):
            out.append((int(tid), *box.tolist(), float(c)))
    return out


# ─── PIPELINE PRINCIPAL ──────────────────────────────────────────────────────

def run(args):
    # Homografias
    if not os.path.exists(H_TOP_PATH) or not os.path.exists(H_BOT_PATH):
        print("ERROR: Faltan homografias.")
        print("  Ejecuta: python veo_calibrate.py")
        sys.exit(1)
    H_top = np.load(H_TOP_PATH)
    H_bot = np.load(H_BOT_PATH)
    print(f"  H cargadas: {H_TOP_PATH}, {H_BOT_PATH}")

    # Modelos
    m_players, m_ball = load_models()

    # Video
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"ERROR: no se puede abrir {VIDEO_PATH}")
        sys.exit(1)
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0

    # Writer
    writer = None
    if args.output:
        out_w = DISP_W + MAP_W + 4
        out_h = max(DISP_H * 2 + 4, MAP_H)
        writer = cv2.VideoWriter(args.output,
                                  cv2.VideoWriter_fourcc(*"mp4v"),
                                  fps / max(1, args.step),
                                  (out_w, out_h))
        print(f"  Salida: {args.output} ({out_w}x{out_h})")

    # Estado
    trails     = defaultdict(list)
    ball_kalman= BallKalman()
    ball_trail = []
    n = args.frame_start

    if n > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, n)

    print(f"\n  Procesando {'hasta frame '+str(args.frame_end) if args.frame_end else 'video completo'}...\n")

    while True:
        ret, full = cap.read()
        if not ret:
            break
        if args.frame_end and n >= args.frame_end:
            break
        n += 1
        if (n - args.frame_start) % args.step != 0:
            continue

        mid     = full.shape[0] // 2
        img_top = cv2.remap(full[:mid], _MAP_X, _MAP_Y, cv2.INTER_LINEAR)
        img_bot = cv2.remap(full[mid:], _MAP_X, _MAP_Y, cv2.INTER_LINEAR)

        # ── Deteccion en imagen perspectiva corregida (= espacio donde H calibrada)
        det_pl_top = detect(m_players, img_top, CONF_PLAYER)
        det_pl_bot = detect(m_players, img_bot, CONF_PLAYER)
        det_ba_top = detect(m_ball,    img_top, CONF_BALL, track=False)
        det_ba_bot = detect(m_ball,    img_bot, CONF_BALL, track=False)

        # ── Proyeccion jugadores al campo ────────────────────────────────
        positions = {}
        ID_OFFSET = 1000   # separar IDs camara B de camara A

        for cam, dets, H in [("A", det_pl_top, H_top),
                               ("B", det_pl_bot, H_bot)]:
            for tid, x1, y1, x2, y2, c in dets:
                fx, fy  = foot_pt(x1, y1, x2, y2)
                field   = px_to_field([[fx, fy]], H)
                if not len(field): continue
                X, Y = field[0]
                # Filtrar fuera del campo con margen
                if not (-3 < X < FIELD_LENGTH+3 and -3 < Y < FIELD_WIDTH+3):
                    continue
                # Zona de solapamiento: cada camara es responsable de su mitad
                if cam == "A" and X > FIELD_SPLIT + 3:
                    continue
                if cam == "B" and X < FIELD_SPLIT - 3:
                    continue
                gid = tid if cam == "A" else (tid + ID_OFFSET if tid >= 0 else tid)
                positions[gid] = (float(X), float(Y))

        # ── Actualizacion trayectorias jugadores ─────────────────────────
        for gid, pos in positions.items():
            trails[gid].append(pos)
            if len(trails[gid]) > TRAIL_LEN:
                trails[gid].pop(0)

        # ── Proyeccion balon al campo ─────────────────────────────────────
        ball_detections = []
        for dets, H in [(det_ba_top, H_top), (det_ba_bot, H_bot)]:
            for _, x1, y1, x2, y2, c in dets:
                bx, by = ball_pt(x1, y1, x2, y2)
                field  = px_to_field([[bx, by]], H)
                if not len(field): continue
                X, Y = field[0]
                if -3 < X < FIELD_LENGTH+3 and -3 < Y < FIELD_WIDTH+3:
                    ball_detections.append((X, Y, c))

        ball_pos = None
        if ball_detections:
            # Tomar la deteccion con mayor confianza
            best = max(ball_detections, key=lambda d: d[2])
            ball_kalman.update(best[0], best[1])
        ball_pred = ball_kalman.predict()
        if ball_pred:
            ball_pos = ball_pred
            ball_trail.append(ball_pred)
            if len(ball_trail) > TRAIL_LEN:
                ball_trail.pop(0)

        # ── Visualizacion ─────────────────────────────────────────────────
        if args.show or writer:
            # Panel de camaras: imagen perspectiva ya en DISP_W x DISP_H
            vis_top = img_top.copy()
            vis_bot = img_bot.copy()
            sx = 1.0   # coordenadas ya en espacio perspectiva PERSP_W x PERSP_H
            sy = 1.0

            for tid, x1, y1, x2, y2, c in det_pl_top:
                col = _col(tid) if tid >= 0 else (128,128,128)
                cv2.rectangle(vis_top,
                               (int(x1*sx), int(y1*sy)),
                               (int(x2*sx), int(y2*sy)), col, 2)
                if tid >= 0:
                    cv2.putText(vis_top, str(tid), (int(x1*sx), int(y1*sy)-3),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)

            for tid, x1, y1, x2, y2, c in det_pl_bot:
                col = _col(tid) if tid >= 0 else (128,128,128)
                cv2.rectangle(vis_bot,
                               (int(x1*sx), int(y1*sy)),
                               (int(x2*sx), int(y2*sy)), col, 2)
                if tid >= 0:
                    cv2.putText(vis_bot, str(tid), (int(x1*sx), int(y1*sy)-3),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)

            for _, x1, y1, x2, y2, _ in det_ba_top:
                cv2.rectangle(vis_top, (int(x1*sx), int(y1*sy)),
                               (int(x2*sx), int(y2*sy)), (0,220,220), 2)
            for _, x1, y1, x2, y2, _ in det_ba_bot:
                cv2.rectangle(vis_bot, (int(x1*sx), int(y1*sy)),
                               (int(x2*sx), int(y2*sy)), (0,220,220), 2)

            # Etiqueta de camara
            for vis, label in [(vis_top, "CAM TOP"), (vis_bot, "CAM BOT")]:
                cv2.putText(vis, label, (8,22), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (0,0,0), 3)
                cv2.putText(vis, label, (8,22), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (0,255,255), 1)

            cam_panel = np.vstack([vis_top,
                                    np.zeros((4, DISP_W, 3), np.uint8),
                                    vis_bot])
            field_map = draw_map(positions, trails, ball_pos, ball_trail)

            # Igualar altura
            h_cam = cam_panel.shape[0]
            h_map = field_map.shape[0]
            if h_cam > h_map:
                field_map = np.vstack([field_map,
                                        np.zeros((h_cam-h_map, MAP_W, 3), np.uint8)])
            elif h_map > h_cam:
                cam_panel = np.vstack([cam_panel,
                                        np.zeros((h_map-h_cam, DISP_W, 3), np.uint8)])

            composite = np.hstack([cam_panel,
                                    np.zeros((cam_panel.shape[0], 4, 3), np.uint8),
                                    field_map])

            # Info
            info = (f"Frame {n}/{total}  |  "
                    f"Jugadores: {len(positions)}  |  "
                    f"Balon: {'si' if ball_pos else 'no'}")
            cv2.putText(composite, info, (10, composite.shape[0]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 3)
            cv2.putText(composite, info, (10, composite.shape[0]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)

            if args.show:
                cv2.namedWindow("VEO Tactico", cv2.WINDOW_NORMAL)
                cv2.resizeWindow("VEO Tactico", min(composite.shape[1], 1800),
                                 min(composite.shape[0], 700))
                cv2.imshow("VEO Tactico", composite)
                k = cv2.waitKey(1) & 0xFF
                if k in (27, ord('q')):
                    break

            if writer:
                th, tw = composite.shape[:2]
                out_h = max(DISP_H*2+4, MAP_H)
                out_w = DISP_W + MAP_W + 4
                frame_out = np.zeros((out_h, out_w, 3), np.uint8)
                h_copy = min(th, out_h)
                w_copy = min(tw, out_w)
                frame_out[:h_copy, :w_copy] = composite[:h_copy, :w_copy]
                writer.write(frame_out)

        pct = (n / total * 100) if total else 0
        print(f"  Frame {n:>6}/{total} [{pct:5.1f}%]"
              f"  jug={len(positions):>2}  "
              f"  balon={'OK' if ball_pos else '--'}")

    cap.release()
    if writer:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()
    print(f"\n  Listo. Frames procesados: {n - args.frame_start}")


# ─── VERIFICAR HOMOGRAFIA ─────────────────────────────────────────────────────

def verify(args):
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt

    if not os.path.exists(H_TOP_PATH) or not os.path.exists(H_BOT_PATH):
        print("Faltan homografias. Ejecuta veo_calibrate.py primero.")
        return
    H_top = np.load(H_TOP_PATH)
    H_bot = np.load(H_BOT_PATH)

    cap = cv2.VideoCapture(VIDEO_PATH)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.verify_frame)
    ret, full = cap.read()
    cap.release()
    if not ret:
        print(f"No se pudo leer frame {args.verify_frame}")
        return

    mid     = full.shape[0] // 2
    img_top = cv2.remap(full[:mid], _MAP_X, _MAP_Y, cv2.INTER_LINEAR)
    img_bot = cv2.remap(full[mid:], _MAP_X, _MAP_Y, cv2.INTER_LINEAR)

    # Reproyectar esquinas y puntos clave del campo
    ref_world = np.array([
        [0.0,          0.0],
        [0.0,          FIELD_WIDTH],
        [FIELD_LENGTH, 0.0],
        [FIELD_LENGTH, FIELD_WIDTH],
        [FIELD_LENGTH/2, 0.0],
        [FIELD_LENGTH/2, FIELD_WIDTH],
        [FIELD_LENGTH/2, FIELD_WIDTH/2],
    ], dtype=np.float32)
    labels = ["IZQ-SUP", "IZQ-INF", "DER-SUP", "DER-INF",
              "LC-SUP", "LC-INF", "CENTRO"]

    fig, axes = plt.subplots(1, 2, figsize=(22, 7))
    for ax, img, H, name in [(axes[0], img_top, H_top, "TOP"),
                               (axes[1], img_bot, H_bot, "BOTTOM")]:
        H_inv = np.linalg.inv(H)
        vis   = img.copy()
        h, w  = img.shape[:2]
        pts   = cv2.perspectiveTransform(
            ref_world.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
        for i, (px, py) in enumerate(pts):
            px, py = int(px), int(py)
            if 0 <= px < w and 0 <= py < h:
                cv2.circle(vis, (px, py), 8, (0,140,255), -1)
                cv2.circle(vis, (px, py), 11, (255,255,255), 2)
                cv2.putText(vis, labels[i], (px+8, py-8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"Camara {name} - reproyeccion esquinas", fontsize=11)
        ax.axis("off")

    fig.suptitle(f"Verificacion H_cyl | Frame {args.verify_frame}", fontsize=13)
    plt.tight_layout()
    out = "data/frames/verify_homography.png"
    os.makedirs("data/frames", exist_ok=True)
    plt.savefig(out, dpi=100, bbox_inches="tight")
    print(f"Guardado: {out}")
    plt.show()
    plt.close()


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    global CONF_PLAYER, CONF_BALL
    p = argparse.ArgumentParser()
    p.add_argument("--frame_start",   type=int,   default=0)
    p.add_argument("--frame_end",     type=int,   default=None)
    p.add_argument("--step",          type=int,   default=1)
    p.add_argument("--conf_player",   type=float, default=CONF_PLAYER)
    p.add_argument("--conf_ball",     type=float, default=CONF_BALL)
    p.add_argument("--show",          action="store_true")
    p.add_argument("--output",        type=str,   default=None)
    p.add_argument("--verify",        action="store_true")
    p.add_argument("--verify_frame",  type=int,   default=3000)
    args = p.parse_args()

    CONF_PLAYER = args.conf_player
    CONF_BALL   = args.conf_ball

    if args.verify:
        verify(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
