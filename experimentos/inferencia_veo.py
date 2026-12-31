import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict

# ─── CONFIGURACIÓN ────────────────────────────────────────────────────────────
MODEL_PLAYERS = "runs/detect/modelo_players_v1/weights/best.pt"
MODEL_BALL    = "runs/detect/modelo_ball_v1/weights/best.pt"

SOURCE = "prueba.mp4"
OUTPUT = "output_tracked.mp4"

# ─── CARGAR MODELOS ───────────────────────────────────────────────────────────
print("🔄 Cargando modelos...")
model_players = YOLO(MODEL_PLAYERS)
model_ball    = YOLO(MODEL_BALL)

model_players.overrides["verbose"] = False
model_ball.overrides["verbose"] = False

print("✅ Modelos cargados")

# ─── PARÁMETROS DE TRACKING ───────────────────────────────────────────────────
TRACK_KWARGS = dict(
    source=SOURCE,
    imgsz=1280,
    persist=True,
    tracker="bytetrack.yaml",
    stream=True,
)

CONF_BALL   = 0.20
CONF_PLAYER = 0.40

trail_positions = defaultdict(list)
TRAIL_LENGTH = 30

# ─── INFO DEL VÍDEO ───────────────────────────────────────────────────────────
print(f"\n📹 Abriendo vídeo: {SOURCE}")
cap_props = cv2.VideoCapture(SOURCE)
w   = int(cap_props.get(cv2.CAP_PROP_FRAME_WIDTH))
h   = int(cap_props.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap_props.get(cv2.CAP_PROP_FPS) or 30
total_frames = int(cap_props.get(cv2.CAP_PROP_FRAME_COUNT))
cap_props.release()

writer = cv2.VideoWriter(
    OUTPUT,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (w, h),
)

# ─── INFERENCIA ───────────────────────────────────────────────────────────────
print("🚀 Iniciando tracking...\n")

results_players = model_players.track(**TRACK_KWARGS)
results_ball    = model_ball.track(**TRACK_KWARGS)

frame_idx = 0
total_balls = 0
total_players = 0
ball_lost_frames = 0

for result_p, result_b in zip(results_players, results_ball):
    frame_idx += 1
    frame = result_p.orig_img.copy()

    ball_detected_this_frame = False
    players_this_frame = 0

    # ─── JUGADORES ──────────────────────────────────────────────────────────
    if result_p.boxes is not None:
        boxes_p = result_p.boxes
        confs_p = boxes_p.conf.cpu().numpy()
        xyxy_p  = boxes_p.xyxy.cpu().numpy().astype(int)
        track_ids_p = (
            boxes_p.id.cpu().numpy().astype(int)
            if boxes_p.id is not None else [-1] * len(boxes_p)
        )

        for conf, box, tid in zip(confs_p, xyxy_p, track_ids_p):
            if conf < CONF_PLAYER:
                continue

            x1, y1, x2, y2 = box
            players_this_frame += 1
            total_players += 1

            color = (200, 80, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label = f"P{tid} {conf:.2f}" if tid != -1 else f"P? {conf:.2f}"
            cv2.putText(frame, label, (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    # ─── BALÓN ──────────────────────────────────────────────────────────────
    if result_b.boxes is not None:
        boxes_b = result_b.boxes
        confs_b = boxes_b.conf.cpu().numpy()
        xyxy_b  = boxes_b.xyxy.cpu().numpy().astype(int)
        track_ids_b = (
            boxes_b.id.cpu().numpy().astype(int)
            if boxes_b.id is not None else [-1] * len(boxes_b)
        )

        for conf, box, tid in zip(confs_b, xyxy_b, track_ids_b):
            if conf < CONF_BALL:
                continue

            x1, y1, x2, y2 = box
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            ball_detected_this_frame = True
            total_balls += 1

            color  = (0, 140, 255)
            radius = max((x2 - x1), (y2 - y1)) // 2

            trail_positions[tid].append((cx, cy))
            if len(trail_positions[tid]) > TRAIL_LENGTH:
                trail_positions[tid].pop(0)

            for i in range(1, len(trail_positions[tid])):
                alpha = i / len(trail_positions[tid])
                r = max(1, int(radius * alpha * 0.6))
                cv2.circle(frame, trail_positions[tid][i], r, color, -1)

            cv2.circle(frame, (cx, cy), radius + 2, color, 2)
            cv2.putText(frame, f"ball {conf:.2f}", (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    # ─── MÉTRICAS ───────────────────────────────────────────────────────────
    if not ball_detected_this_frame:
        ball_lost_frames += 1

    writer.write(frame)

    progress  = (frame_idx / total_frames) * 100 if total_frames else 0
    ball_icon = "⚽" if ball_detected_this_frame else "❌"

    print(
        f"  Frame {frame_idx:>5}/{total_frames} [{progress:5.1f}%]"
        f" — {ball_icon} balón"
        f" | 🟦 jugadores: {players_this_frame}"
    )

# ─── RESUMEN FINAL ────────────────────────────────────────────────────────────
writer.release()

ball_detection_rate = ((frame_idx - ball_lost_frames) / frame_idx * 100) if frame_idx else 0

print("\n" + "═" * 50)
print("📊 RESUMEN")
print("═" * 50)
print(f"  Frames procesados   : {frame_idx}")
print(f"  Detecciones balón   : {frame_idx - ball_lost_frames} frames ({ball_detection_rate:.1f}%)")
print(f"  Frames sin balón    : {ball_lost_frames}")
print(f"  Detecciones jugador : {total_players}")
print(f"  Output guardado en  : {OUTPUT}")
print("═" * 50)
print("✅ Proceso completado")