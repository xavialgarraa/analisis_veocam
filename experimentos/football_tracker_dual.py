"""
⚽ Football Tracker — Dual Camera (Split Frame)
===============================================
Acepta un vídeo cuadrado donde:
  - Mitad superior = Cámara A (top)
  - Mitad inferior = Cámara B (bottom)
Cada mitad se analiza de forma independiente con sus propios trackers.

Cambios respecto a v3:
  - Procesamiento frame a frame con cap.read() en vez de streaming.
  - Un modelo de balón compartido (sin IDs YOLO), dos modelos de jugadores
    con instancias separadas para mantener estados ByteTrack independientes.
  - Dos BallTracker + dos PlayerTracker + dos MissedSaver (top/bot).
  - Línea divisoria amarilla y etiqueta de cámara en cada mitad.
"""

import cv2
import numpy as np
import os
import threading
import queue
from dataclasses import dataclass, field
from typing import Optional

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURACIÓN
# ══════════════════════════════════════════════════════════════════════════════
CFG = dict(
    MODEL_BALL    = "runs/detect/modelo_ball_v33/weights/best.pt",
    MODEL_PLAYERS = "runs/detect/modelo_players_v2/weights/best.pt",

    SOURCE = "data/videos/0429(1).mp4",
    OUTPUT = "output_tracked_dual.mp4",

    CONF_BALL    = 0.45,
    CONF_PLAYERS = 0.40,
    IMGSZ        = 1280,

    TRAIL_LENGTH = 45,
    INTERP_MAX   = 20,
    W_CONF       = 0.35,
    W_DIST       = 0.65,

    USE_PLAYERS            = True,
    MAX_LOST_FRAMES_PLAYER = 80,
    MAX_MERGE_DIST         = 60.0,

    SAVE_MISSED_FRAMES = True,
    MISSED_DIR         = "missed_frames",
    MAX_MISSED         = 200,
    SAVE_EVERY_N       = 20,

    ASYNC_WRITER = True,
    WRITER_QUEUE = 8,

    CAM_LABELS = ("CAM A", "CAM B"),  # (top, bottom)
)


# ══════════════════════════════════════════════════════════════════════════════
#  ASYNC WRITER
# ══════════════════════════════════════════════════════════════════════════════
class AsyncWriter:
    def __init__(self, writer: cv2.VideoWriter, maxsize: int = 8):
        self._writer = writer
        self._q: queue.Queue = queue.Queue(maxsize=maxsize)
        self._t = threading.Thread(target=self._worker, daemon=True)
        self._t.start()

    def write(self, frame: np.ndarray):
        self._q.put(frame)

    def release(self):
        self._q.put(None)
        self._t.join()
        self._writer.release()

    def _worker(self):
        while True:
            frame = self._q.get()
            if frame is None:
                break
            self._writer.write(frame)


# ══════════════════════════════════════════════════════════════════════════════
#  KALMAN FILTER (BALÓN)
# ══════════════════════════════════════════════════════════════════════════════
class BallKalman:
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=np.float32)
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float32)
        self.kf.processNoiseCov     = np.eye(4, dtype=np.float32) * 1e-2
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1
        self.kf.errorCovPost        = np.eye(4, dtype=np.float32)
        self.initialized = False

    def init(self, x: float, y: float):
        state = np.array([[x], [y], [0.], [0.]], dtype=np.float32)
        self.kf.statePre = self.kf.statePost = state
        self.initialized = True

    def predict(self) -> tuple:
        p = self.kf.predict()
        return float(p[0]), float(p[1])

    def update(self, x: float, y: float) -> tuple:
        meas = np.array([[x], [y]], dtype=np.float32)
        est  = self.kf.correct(meas)
        self.initialized = True
        return float(est[0]), float(est[1])


# ══════════════════════════════════════════════════════════════════════════════
#  BALL TRACKER
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class BallState:
    trail: list               = field(default_factory=list)
    last_pos: Optional[tuple] = None
    last_det_frame: int       = -1
    last_conf: float          = 0.0
    lost_frames: int          = 0
    gap_start_pos: Optional[tuple] = None
    gap_start_frame: int      = -1
    kalman: BallKalman        = field(default_factory=BallKalman)


class BallTracker:
    def __init__(self, cfg: dict, frame_w: int, frame_h: int, fps: float):
        self.cfg   = cfg
        self.diag  = np.hypot(frame_w, frame_h)
        self.fps   = fps
        self.state = BallState()

    def _select_best(self, candidates: list) -> Optional[dict]:
        if not candidates:
            return None
        st = self.state
        if not st.kalman.initialized:
            return max(candidates, key=lambda c: c["conf"])

        px, py   = st.kalman.predict()
        w_conf   = self.cfg["W_CONF"]
        w_dist   = self.cfg["W_DIST"]
        inv_diag = 1.0 / self.diag

        cxs    = np.array([c["cx"]   for c in candidates], dtype=np.float32)
        cys    = np.array([c["cy"]   for c in candidates], dtype=np.float32)
        confs  = np.array([c["conf"] for c in candidates], dtype=np.float32)
        dists  = np.hypot(cxs - px, cys - py) * inv_diag
        scores = w_conf * confs + w_dist * (1.0 - np.minimum(dists, 1.0))
        return candidates[int(np.argmax(scores))]

    def _backfill_gap(self, cur_pos: tuple, frame_idx: int) -> list:
        st = self.state
        if st.gap_start_pos is None:
            return []
        gap = frame_idx - st.gap_start_frame
        if not (1 < gap <= self.cfg["INTERP_MAX"]):
            st.gap_start_pos = None
            return []
        t   = np.linspace(0, 1, gap + 1)[1:-1]
        xs  = (st.gap_start_pos[0] + t * (cur_pos[0] - st.gap_start_pos[0])).astype(int)
        ys  = (st.gap_start_pos[1] + t * (cur_pos[1] - st.gap_start_pos[1])).astype(int)
        pts = list(zip(xs.tolist(), ys.tolist()))
        st.gap_start_pos = None
        return pts

    def update(self, candidates: list, frame_idx: int) -> dict:
        st   = self.state
        cfg  = self.cfg
        best = self._select_best(candidates)

        if best:
            cx, cy = float(best["cx"]), float(best["cy"])
            kx, ky = st.kalman.update(cx, cy)
            fx, fy = int(kx), int(ky)

            interp = self._backfill_gap((fx, fy), frame_idx)
            st.trail.extend(interp)
            st.trail.append((fx, fy))

            tl = cfg["TRAIL_LENGTH"]
            if len(st.trail) > tl:
                del st.trail[:-tl]

            st.last_pos       = (fx, fy)
            st.last_det_frame = frame_idx
            st.last_conf      = best["conf"]
            st.lost_frames    = 0

            return dict(
                detected=True, cx=fx, cy=fy,
                radius=best["radius"], conf=best["conf"],
                speed=self._speed(), trail=list(st.trail),
                lost_frames=0, ghost_pos=None,
            )

        st.lost_frames += 1
        ghost_pos = None
        if st.kalman.initialized:
            px, py    = st.kalman.predict()
            ghost_pos = (int(px), int(py))
            if st.lost_frames <= cfg["INTERP_MAX"] // 2:
                st.trail.append(ghost_pos)
                tl = cfg["TRAIL_LENGTH"]
                if len(st.trail) > tl:
                    del st.trail[:-tl]

        if st.last_pos is not None and st.gap_start_pos is None:
            st.gap_start_pos  = st.last_pos
            st.gap_start_frame = st.last_det_frame

        return dict(
            detected=False, cx=None, cy=None,
            radius=8, conf=0.0, speed=0.0,
            trail=list(st.trail),
            lost_frames=st.lost_frames, ghost_pos=ghost_pos,
        )

    def _speed(self) -> float:
        t = self.state.trail
        if len(t) < 2:
            return 0.0
        dx = t[-1][0] - t[-2][0]
        dy = t[-1][1] - t[-2][1]
        return np.hypot(dx, dy) * self.fps


# ══════════════════════════════════════════════════════════════════════════════
#  PLAYER TRACKER — CON ID STITCHING
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class PlayerInfo:
    real_id: int
    trail: list = field(default_factory=list)
    speed: float = 0.0
    distance: float = 0.0
    last_pos: Optional[tuple] = None
    peak_speed: float = 0.0
    color: tuple = (255, 255, 255)
    lost_frames: int = 0


class PlayerTracker:
    TRAIL_LEN = 30

    def __init__(self, cfg: dict, fps: float):
        self.cfg     = cfg
        self.fps     = fps
        self.players: dict = {}
        self.id_map: dict  = {}
        self.next_backup_id = 10000

    def _generate_color(self, id_num: int) -> tuple:
        np.random.seed(id_num)
        return tuple(int(x) for x in np.random.randint(50, 255, 3))

    def update(self, result, frame: np.ndarray, frame_idx: int) -> list:
        if result is None or result.boxes is None or len(result.boxes) == 0:
            for p in self.players.values():
                p.lost_frames += 1
            return []

        boxes   = result.boxes
        confs   = boxes.conf.cpu().numpy()
        xyxy    = boxes.xyxy.cpu().numpy().astype(int)
        ids_raw = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

        cfg = self.cfg
        current_yolo_ids = []
        current_centers  = []

        for i, (conf, box) in enumerate(zip(confs, xyxy)):
            if conf < cfg["CONF_PLAYERS"]:
                continue
            yolo_id = int(ids_raw[i]) if ids_raw is not None else self.next_backup_id
            if ids_raw is None:
                self.next_backup_id += 1
            cx = int((box[0] + box[2]) >> 1)
            cy = int((box[1] + box[3]) >> 1)
            current_yolo_ids.append(yolo_id)
            current_centers.append((cx, cy))

        if not current_yolo_ids:
            return []

        new_yolo_ids = [yid for yid in current_yolo_ids if yid not in self.id_map]
        active_real_ids = [self.id_map[yid] for yid in current_yolo_ids if yid in self.id_map]
        lost_real_ids   = [
            pid for pid, p in self.players.items()
            if pid not in active_real_ids and p.lost_frames < cfg["MAX_LOST_FRAMES_PLAYER"]
        ]

        if new_yolo_ids and lost_real_ids:
            new_centers  = np.array([current_centers[current_yolo_ids.index(yid)] for yid in new_yolo_ids])
            lost_centers = np.array([self.players[pid].last_pos for pid in lost_real_ids])
            diff  = new_centers[:, np.newaxis, :] - lost_centers[np.newaxis, :, :]
            dists = np.hypot(diff[..., 0], diff[..., 1])
            for i, yid in enumerate(new_yolo_ids):
                best_idx = int(np.argmin(dists[i]))
                if dists[i, best_idx] < cfg["MAX_MERGE_DIST"]:
                    real_id = lost_real_ids[best_idx]
                    self.id_map[yid] = real_id
                    self.players[real_id].lost_frames = 0
                    dists[:, best_idx] = np.inf

        out = []
        for i, yolo_id in enumerate(current_yolo_ids):
            if yolo_id not in self.id_map:
                self.id_map[yolo_id] = yolo_id
                self.players[yolo_id] = PlayerInfo(
                    real_id=yolo_id,
                    color=self._generate_color(yolo_id),
                )

            real_id = self.id_map[yolo_id]
            p = self.players[real_id]
            p.lost_frames = 0

            cx, cy = current_centers[i]
            x1, y1, x2, y2 = xyxy[i]

            if p.last_pos:
                d = np.hypot(cx - p.last_pos[0], cy - p.last_pos[1])
                p.speed = d * self.fps
                p.distance += d / (self.fps * 3.0)
                if p.speed > p.peak_speed:
                    p.peak_speed = p.speed

            p.last_pos = (cx, cy)
            p.trail.append((cx, cy))
            if len(p.trail) > self.TRAIL_LEN:
                del p.trail[:-self.TRAIL_LEN]

            out.append(dict(
                tid=real_id, box=(x1, y1, x2, y2), cx=cx, cy=cy,
                conf=float(confs[i]), color=p.color,
                speed=p.speed, trail=list(p.trail),
            ))

        # Incrementar lost_frames para los que no aparecen este frame
        active_now = {self.id_map[yid] for yid in current_yolo_ids if yid in self.id_map}
        for pid, p in self.players.items():
            if pid not in active_now:
                p.lost_frames += 1

        return out

    def get_stats(self) -> list:
        return [
            dict(tid=p.real_id,
                 distance=round(p.distance, 1),
                 peak_speed=round(p.peak_speed, 0))
            for p in self.players.values()
            if p.lost_frames < self.cfg["MAX_LOST_FRAMES_PLAYER"]
        ]


# ══════════════════════════════════════════════════════════════════════════════
#  RENDERER
# ══════════════════════════════════════════════════════════════════════════════
class Renderer:
    BALL_COLOR  = (0, 140, 255)
    LOST_COLOR  = (100, 100, 220)
    LABEL_COLOR = (0, 220, 255)
    FONT        = cv2.FONT_HERSHEY_SIMPLEX

    @staticmethod
    def smooth(points: list, window: int = 5) -> list:
        n = len(points)
        if n < window:
            return points
        half = window // 2
        arr  = np.array(points, dtype=np.float32)
        out  = []
        for i in range(n):
            s = max(0, i - half)
            e = min(n, i + half + 1)
            out.append(tuple(arr[s:e].mean(axis=0).astype(int).tolist()))
        return out

    def draw_ball(self, frame: np.ndarray, ball: dict):
        if ball["detected"]:
            cx, cy = ball["cx"], ball["cy"]
            r      = ball["radius"]
            color  = self.BALL_COLOR
            trail  = self.smooth(ball["trail"])
            n      = len(trail)
            for i in range(1, n):
                alpha = i / n
                rad   = max(2, int(r * alpha * 0.6))
                col   = (int(color[0]*alpha), int(color[1]*alpha), int(color[2]*alpha))
                cv2.circle(frame, trail[i], rad, col, -1)
            cv2.circle(frame, (cx, cy), r + 4, color, 2)
            cv2.circle(frame, (cx, cy), r,     color, -1)
            cv2.putText(frame, f"ball {ball['conf']:.2f}",
                        (cx - 20, cy - r - 8),  self.FONT, 0.5,  color, 2)
            cv2.putText(frame, f"{ball['speed']:.0f}px/s",
                        (cx - 20, cy + r + 16), self.FONT, 0.45, color, 1)
        elif ball["ghost_pos"]:
            gx, gy = ball["ghost_pos"]
            alpha  = max(0.15, 1.0 - ball["lost_frames"] / 20)
            r      = max(3, int(10 * alpha))
            cv2.circle(frame, (gx, gy), r + 2, self.LOST_COLOR, 1)
            cv2.circle(frame, (gx, gy), r,     self.LOST_COLOR, -1)
            cv2.putText(frame, f"~{ball['lost_frames']}f",
                        (gx + 12, gy), self.FONT, 0.38, self.LOST_COLOR, 1)

    def draw_players(self, frame: np.ndarray, players: list):
        for p in players:
            x1, y1, x2, y2 = p["box"]
            color = p["color"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"#{p['tid']}", (x1, y1 - 6),
                        self.FONT, 0.55, color, 2)
            trail = p["trail"]
            for i in range(1, len(trail)):
                alpha = i / len(trail)
                col   = (int(color[0]*alpha*0.7), int(color[1]*alpha*0.7), int(color[2]*alpha*0.7))
                cv2.line(frame, trail[i-1], trail[i], col, 1)

    def draw_cam_label(self, frame: np.ndarray, label: str):
        """Etiqueta de cámara en la esquina superior derecha."""
        h, w = frame.shape[:2]
        (tw, th), _ = cv2.getTextSize(label, self.FONT, 0.7, 2)
        cv2.rectangle(frame, (w - tw - 16, 6), (w - 4, th + 14), (0, 0, 0), -1)
        cv2.putText(frame, label, (w - tw - 10, th + 8),
                    self.FONT, 0.7, self.LABEL_COLOR, 2)

    def draw_hud(self, frame: np.ndarray, frame_idx: int, total: int, ball: dict):
        progress = frame_idx / total * 100 if total else 0
        bar_w    = int(frame.shape[1] * progress / 100)
        cv2.rectangle(frame, (0, 0), (bar_w, 3), (0, 180, 80), -1)
        status = "BALL" if ball["detected"] else f"LOST ({ball['lost_frames']}f)"
        color  = (0, 220, 80) if ball["detected"] else (0, 60, 220)
        cv2.putText(frame,
                    f"Frame {frame_idx}/{total}  [{progress:.1f}%]  {status}",
                    (12, 28), self.FONT, 0.62, color, 2)


# ══════════════════════════════════════════════════════════════════════════════
#  MISSED FRAME SAVER
# ══════════════════════════════════════════════════════════════════════════════
class MissedSaver:
    def __init__(self, cfg: dict, suffix: str = ""):
        self.cfg    = cfg
        self.saved  = 0
        self.active = cfg["SAVE_MISSED_FRAMES"]
        dir_name    = cfg["MISSED_DIR"] + (f"_{suffix}" if suffix else "")
        self.dir    = dir_name
        if self.active:
            os.makedirs(dir_name, exist_ok=True)

    def maybe_save(self, clean_frame: np.ndarray, ball: dict, frame_idx: int):
        if not self.active or ball["detected"]:
            return
        if self.saved >= self.cfg["MAX_MISSED"]:
            return
        if frame_idx % self.cfg["SAVE_EVERY_N"] != 0:
            return
        path = os.path.join(self.dir, f"missed_{frame_idx:05d}.jpg")
        cv2.imwrite(path, clean_frame)
        self.saved += 1


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def extract_ball_candidates(res, conf_thr: float) -> list:
    cands = []
    if res is None or res.boxes is None or len(res.boxes) == 0:
        return cands
    boxes_np = res.boxes.xyxy.cpu().numpy().astype(int)
    confs_np = res.boxes.conf.cpu().numpy()
    for conf, box in zip(confs_np, boxes_np):
        if conf >= conf_thr:
            x1, y1, x2, y2 = box
            cands.append(dict(
                cx=(x1 + x2) >> 1, cy=(y1 + y2) >> 1,
                conf=float(conf),
                radius=max(4, max(x2 - x1, y2 - y1) >> 1),
                box=(x1, y1, x2, y2),
            ))
    return cands


# ══════════════════════════════════════════════════════════════════════════════
#  PIPELINE PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════
def main():
    from ultralytics import YOLO

    cfg = CFG
    print("🔄 Cargando modelos...")

    # Un solo modelo de balón — no usamos IDs de YOLO para el balón,
    # así que podemos llamarlo dos veces por frame sin conflicto de tracker.
    model_ball = YOLO(cfg["MODEL_BALL"])
    model_ball.overrides["verbose"] = False

    # Dos instancias de jugadores para que cada cámara tenga su propio
    # estado ByteTrack completamente independiente.
    model_players_top = model_players_bot = None
    if cfg["USE_PLAYERS"]:
        model_players_top = YOLO(cfg["MODEL_PLAYERS"])
        model_players_top.overrides["verbose"] = False
        model_players_bot = YOLO(cfg["MODEL_PLAYERS"])
        model_players_bot.overrides["verbose"] = False

    print("✅ Modelos cargados\n")

    if not os.path.isfile(cfg["SOURCE"]):
        raise FileNotFoundError(f"Vídeo no encontrado: {cfg['SOURCE']}")

    # cv2.CAP_FFMPEG fuerza el backend ffmpeg en Windows (evita problemas de codec)
    cap = cv2.VideoCapture(cfg["SOURCE"], cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError(
            f"OpenCV no pudo abrir el vídeo: {cfg['SOURCE']}\n"
            "  → Comprueba que opencv-python está instalado con soporte ffmpeg:\n"
            "      pip install opencv-python\n"
            "  → O prueba a convertir el vídeo: ffmpeg -i input.mp4 -c copy output_fixed.mp4"
        )

    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    mid   = H // 2
    H_cam = mid

    print(f"📹 {cfg['SOURCE']}  |  {W}x{H}  |  cada cám: {W}x{H_cam}  |  {fps:.1f} fps  |  {total} frames\n")
    print(f"   {cfg['CAM_LABELS'][0]} → filas [0, {mid})   |   {cfg['CAM_LABELS'][1]} → filas [{mid}, {H})\n")

    raw_writer = cv2.VideoWriter(
        cfg["OUTPUT"], cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)
    )
    writer = AsyncWriter(raw_writer, cfg["WRITER_QUEUE"]) if cfg["ASYNC_WRITER"] else raw_writer

    # Trackers independientes por cámara
    ball_top   = BallTracker(cfg, W, H_cam, fps)
    ball_bot   = BallTracker(cfg, W, H_cam, fps)
    player_top = PlayerTracker(cfg, fps)
    player_bot = PlayerTracker(cfg, fps)

    renderer    = Renderer()
    missed_top  = MissedSaver(cfg, suffix="top")
    missed_bot  = MissedSaver(cfg, suffix="bot")

    INFER_KW = dict(imgsz=cfg["IMGSZ"], verbose=False)
    TRACK_KW = dict(persist=True, tracker="bytetrack.yaml", **INFER_KW)

    frame_idx     = 0
    prev_lost_top = prev_lost_bot = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        half_top = frame[:mid, :]
        half_bot = frame[mid:, :]

        # ── Inferencia balón (predict, sin tracker interno de YOLO) ──────────
        rb_top = model_ball.predict(half_top, conf=cfg["CONF_BALL"], **INFER_KW)[0]
        rb_bot = model_ball.predict(half_bot, conf=cfg["CONF_BALL"], **INFER_KW)[0]

        # ── Inferencia jugadores (track/persist en instancias separadas) ─────
        rp_top = rp_bot = None
        if cfg["USE_PLAYERS"]:
            rp_top = model_players_top.track(half_top, conf=cfg["CONF_PLAYERS"], **TRACK_KW)[0]
            rp_bot = model_players_bot.track(half_bot, conf=cfg["CONF_PLAYERS"], **TRACK_KW)[0]

        # ── Actualizar trackers ───────────────────────────────────────────────
        cands_top = extract_ball_candidates(rb_top, cfg["CONF_BALL"])
        cands_bot = extract_ball_candidates(rb_bot, cfg["CONF_BALL"])

        ball_result_top = ball_top.update(cands_top, frame_idx)
        ball_result_bot = ball_bot.update(cands_bot, frame_idx)

        players_result_top = player_top.update(rp_top, half_top, frame_idx)
        players_result_bot = player_bot.update(rp_bot, half_bot, frame_idx)

        # ── Missed frames ─────────────────────────────────────────────────────
        missed_top.maybe_save(half_top, ball_result_top, frame_idx)
        missed_bot.maybe_save(half_bot, ball_result_bot, frame_idx)

        # ── Render en cada mitad ─────────────────────────────────────────────
        render_top = half_top.copy()
        render_bot = half_bot.copy()

        renderer.draw_players(render_top, players_result_top)
        renderer.draw_ball(render_top, ball_result_top)
        renderer.draw_cam_label(render_top, cfg["CAM_LABELS"][0])
        renderer.draw_hud(render_top, frame_idx, total, ball_result_top)

        renderer.draw_players(render_bot, players_result_bot)
        renderer.draw_ball(render_bot, ball_result_bot)
        renderer.draw_cam_label(render_bot, cfg["CAM_LABELS"][1])
        renderer.draw_hud(render_bot, frame_idx, total, ball_result_bot)

        # ── Recombinar + línea divisoria ─────────────────────────────────────
        render_frame = np.vstack([render_top, render_bot])
        cv2.line(render_frame, (0, mid), (W, mid), (0, 220, 255), 2)

        writer.write(render_frame)

        # ── Log de progreso ───────────────────────────────────────────────────
        lost_top = not ball_result_top["detected"]
        lost_bot = not ball_result_bot["detected"]
        if lost_top != prev_lost_top or lost_bot != prev_lost_bot or frame_idx % 100 == 0:
            pct    = frame_idx / total * 100 if total else 0
            icon_t = "⚽" if ball_result_top["detected"] else "❌"
            icon_b = "⚽" if ball_result_bot["detected"] else "❌"
            nt     = len(players_result_top)
            nb     = len(players_result_bot)
            print(f"  Frame {frame_idx:>5}/{total} [{pct:5.1f}%]  "
                  f"{cfg['CAM_LABELS'][0]}:{icon_t}(j={nt})  "
                  f"{cfg['CAM_LABELS'][1]}:{icon_b}(j={nb})")
            prev_lost_top, prev_lost_bot = lost_top, lost_bot

    cap.release()
    writer.release()

    # ── Resumen final ─────────────────────────────────────────────────────────
    print("\n" + "═" * 55)
    for label, tracker in zip(cfg["CAM_LABELS"], [player_top, player_bot]):
        print(f"📊 RESUMEN {label}")
        stats = sorted(tracker.get_stats(), key=lambda x: x["tid"])
        if stats:
            for s in stats:
                print(f"  #{s['tid']:>3}  dist≈{s['distance']:.0f}m  v_max≈{s['peak_speed']:.0f}px/s")
        else:
            print("  (sin jugadores detectados)")
    print(f"\n  Missed TOP: {missed_top.saved} → {missed_top.dir}/")
    print(f"  Missed BOT: {missed_bot.saved} → {missed_bot.dir}/")
    print(f"  Output: {cfg['OUTPUT']}")
    print("═" * 55)
    print("✅ Proceso completado")


if __name__ == "__main__":
    main()
