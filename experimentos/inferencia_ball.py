"""
⚽ Football Tracker — Balón + Jugadores con IDs persistentes (Stitching)
========================================================================
Mejoras v3:
  - Cosedor de IDs (Stitcher): Recupera IDs perdidos por oclusión usando distancia espacial.
  - Colores únicos aleatorios por jugador para auditar visualmente el tracking.
  - Clasificación de equipos desactivada temporalmente para priorizar estabilidad de IDs.
  - Frames "limpios" (sin anotaciones) para missed_frames.
  - Kalman Filter para predecir posición del balón.
  - Async Writer para no bloquear el loop principal.
"""

import cv2
import numpy as np
import os
import threading
import queue
from dataclasses import dataclass, field
from typing import Optional
from collections import defaultdict

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURACIÓN
# ══════════════════════════════════════════════════════════════════════════════
CFG = dict(
    # Modelos
    MODEL_BALL    = "runs/detect/modelo_ball_v33/weights/best.pt",
    MODEL_PLAYERS = "runs/detect/modelo_players_v2/weights/best.pt",

    # Fuente / salida
    SOURCE = "videos/veo-lloret-5.mp4",
    OUTPUT = "output_tracked.mp4",

    # Detección
    CONF_BALL    = 0.45,
    CONF_PLAYERS = 0.40,
    IMGSZ        = 1280,

    # Balón
    TRAIL_LENGTH = 45,
    INTERP_MAX   = 20,
    W_CONF       = 0.35,
    W_DIST       = 0.65,

    # Jugadores (Tracking Avanzado)
    USE_PLAYERS            = True,
    MAX_LOST_FRAMES_PLAYER = 80,    # Cuántos frames recordamos a un jugador perdido
    MAX_MERGE_DIST         = 60.0,  # Distancia máxima (en píxeles) para fusionar IDs tras oclusión

    # Debug — frames LIMPIOS (sin anotaciones)
    SAVE_MISSED_FRAMES = True,
    MISSED_DIR         = "missed_frames",
    MAX_MISSED         = 80,
    SAVE_EVERY_N       = 20,

    # Async writer (hilo secundario para escribir frames sin bloquear el loop)
    ASYNC_WRITER = True,
    WRITER_QUEUE = 8,       # frames en buffer
)


# ══════════════════════════════════════════════════════════════════════════════
#  ASYNC WRITER
# ══════════════════════════════════════════════════════════════════════════════
class AsyncWriter:
    """Desacopla la escritura de vídeo del loop principal."""
    def __init__(self, writer: cv2.VideoWriter, maxsize: int = 8):
        self._writer = writer
        self._q: queue.Queue = queue.Queue(maxsize=maxsize)
        self._t = threading.Thread(target=self._worker, daemon=True)
        self._t.start()

    def write(self, frame: np.ndarray):
        self._q.put(frame)

    def release(self):
        self._q.put(None)   # señal de fin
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

    def predict(self) -> tuple[float, float]:
        p = self.kf.predict()
        return float(p[0]), float(p[1])

    def update(self, x: float, y: float) -> tuple[float, float]:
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
        t    = np.linspace(0, 1, gap + 1)[1:-1]
        xs   = (st.gap_start_pos[0] + t * (cur_pos[0] - st.gap_start_pos[0])).astype(int)
        ys   = (st.gap_start_pos[1] + t * (cur_pos[1] - st.gap_start_pos[1])).astype(int)
        pts  = list(zip(xs.tolist(), ys.tolist()))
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
            st.gap_start_pos   = st.last_pos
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
#  PLAYER TRACKER — CON ID STITCHING (COSEDOR DE IDs)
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
        self.players: dict[int, PlayerInfo] = {}
        
        # Mapeo interno: YOLO_ID -> REAL_ID
        self.id_map: dict[int, int] = {}
        self.next_backup_id = 10000

    def _generate_color(self, id_num: int) -> tuple:
        """Genera un color BGR único y contrastado basado en el ID."""
        np.random.seed(id_num)
        return tuple(int(x) for x in np.random.randint(50, 255, 3))

    def update(self, result, frame: np.ndarray, frame_idx: int) -> list[dict]:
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
            if ids_raw is None: self.next_backup_id += 1
                
            cx = int((box[0] + box[2]) >> 1)
            cy = int((box[1] + box[3]) >> 1)
            
            current_yolo_ids.append(yolo_id)
            current_centers.append((cx, cy))

        if not current_yolo_ids:
            return []

        new_yolo_ids = [yid for yid in current_yolo_ids if yid not in self.id_map]
        
        active_real_ids_today = [self.id_map[yid] for yid in current_yolo_ids if yid in self.id_map]
        lost_real_ids = [
            pid for pid, p in self.players.items() 
            if pid not in active_real_ids_today and p.lost_frames < cfg["MAX_LOST_FRAMES_PLAYER"]
        ]

        if new_yolo_ids and lost_real_ids:
            new_centers = np.array([current_centers[current_yolo_ids.index(yid)] for yid in new_yolo_ids])
            lost_centers = np.array([self.players[pid].last_pos for pid in lost_real_ids])
            
            diff = new_centers[:, np.newaxis, :] - lost_centers[np.newaxis, :, :]
            dists = np.hypot(diff[..., 0], diff[..., 1])
            
            for i, yid in enumerate(new_yolo_ids):
                best_lost_idx = int(np.argmin(dists[i]))
                min_dist = dists[i, best_lost_idx]
                
                if min_dist < cfg["MAX_MERGE_DIST"]:
                    real_id = lost_real_ids[best_lost_idx]
                    self.id_map[yid] = real_id
                    self.players[real_id].lost_frames = 0
                    dists[:, best_lost_idx] = np.inf 

        out = []
        for i, yolo_id in enumerate(current_yolo_ids):
            if yolo_id not in self.id_map:
                self.id_map[yolo_id] = yolo_id 
                self.players[yolo_id] = PlayerInfo(
                    real_id=yolo_id, 
                    color=self._generate_color(yolo_id)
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

        for pid, p in self.players.items():
            if pid not in [self.id_map[yid] for yid in current_yolo_ids if yid in self.id_map]:
                p.lost_frames += 1

        return out

    def get_stats(self) -> list[dict]:
        return [
            dict(tid=p.real_id,
                 distance=round(p.distance, 1),
                 peak_speed=round(p.peak_speed, 0))
            for p in self.players.values() if p.lost_frames < self.cfg["MAX_LOST_FRAMES_PLAYER"]
        ]


# ══════════════════════════════════════════════════════════════════════════════
#  RENDERER
# ══════════════════════════════════════════════════════════════════════════════
class Renderer:
    BALL_COLOR = (0, 140, 255)
    LOST_COLOR = (100, 100, 220)
    FONT       = cv2.FONT_HERSHEY_SIMPLEX

    @staticmethod
    def smooth(points: list, window: int = 5) -> list:
        n = len(points)
        if n < window:
            return points
        half = window // 2
        arr = np.array(points, dtype=np.float32)
        out = []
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
    def __init__(self, cfg: dict):
        self.cfg    = cfg
        self.saved  = 0
        self.active = cfg["SAVE_MISSED_FRAMES"]
        if self.active:
            os.makedirs(cfg["MISSED_DIR"], exist_ok=True)

    def maybe_save(self, clean_frame: np.ndarray, ball: dict, frame_idx: int):
        if not self.active:
            return
        if ball["detected"]:
            return
        if self.saved >= self.cfg["MAX_MISSED"]:
            return
        if frame_idx % self.cfg["SAVE_EVERY_N"] != 0:
            return

        path = os.path.join(self.cfg["MISSED_DIR"], f"missed_{frame_idx:05d}.jpg")
        cv2.imwrite(path, clean_frame)
        self.saved += 1


# ══════════════════════════════════════════════════════════════════════════════
#  PIPELINE PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════
def main():
    from ultralytics import YOLO

    cfg = CFG
    print("🔄 Cargando modelos...")
    model_ball = YOLO(cfg["MODEL_BALL"])
    model_ball.overrides["verbose"] = False

    model_players = None
    if cfg["USE_PLAYERS"]:
        model_players = YOLO(cfg["MODEL_PLAYERS"])
        model_players.overrides["verbose"] = False
    print("✅ Modelos cargados\n")

    cap   = cv2.VideoCapture(cfg["SOURCE"])
    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    print(f"📹 {cfg['SOURCE']}  |  {W}x{H}  |  {fps:.1f} fps  |  {total} frames\n")

    raw_writer = cv2.VideoWriter(
        cfg["OUTPUT"], cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)
    )
    writer = AsyncWriter(raw_writer, cfg["WRITER_QUEUE"]) if cfg["ASYNC_WRITER"] else raw_writer

    ball_tracker   = BallTracker(cfg, W, H, fps)
    player_tracker = PlayerTracker(cfg, fps)
    renderer       = Renderer()
    missed_saver   = MissedSaver(cfg)

    TRACK_KW = dict(imgsz=cfg["IMGSZ"], persist=True,
                    tracker="bytetrack.yaml", stream=True)

    ball_stream = model_ball.track(
        source=cfg["SOURCE"], conf=cfg["CONF_BALL"], **TRACK_KW
    )

    combined = (
        zip(ball_stream, model_players.track(
            source=cfg["SOURCE"], conf=cfg["CONF_PLAYERS"], **TRACK_KW))
        if cfg["USE_PLAYERS"] and model_players
        else ((b, None) for b in ball_stream)
    )

    frame_idx    = 0
    prev_lost    = False 

    for result_b, result_p in combined:
        frame_idx += 1

        clean_frame = result_b.orig_img          
        render_frame = clean_frame.copy()        

        candidates = []
        if result_b.boxes is not None and len(result_b.boxes):
            boxes_np = result_b.boxes.xyxy.cpu().numpy().astype(int)
            confs_np = result_b.boxes.conf.cpu().numpy()
            mask     = confs_np >= cfg["CONF_BALL"]
            for conf, box in zip(confs_np[mask], boxes_np[mask]):
                x1, y1, x2, y2 = box
                candidates.append(dict(
                    cx=(x1 + x2) >> 1, cy=(y1 + y2) >> 1,
                    conf=float(conf),
                    radius=max(4, max(x2 - x1, y2 - y1) >> 1),
                    box=(x1, y1, x2, y2),
                ))

        ball    = ball_tracker.update(candidates, frame_idx)
        players = player_tracker.update(result_p, render_frame, frame_idx)

        missed_saver.maybe_save(clean_frame, ball, frame_idx)

        renderer.draw_players(render_frame, players)
        renderer.draw_ball(render_frame, ball)
        renderer.draw_hud(render_frame, frame_idx, total, ball)

        writer.write(render_frame)

        currently_lost = not ball["detected"]
        if currently_lost != prev_lost or frame_idx % 100 == 0:
            pct  = frame_idx / total * 100 if total else 0
            icon = "⚽" if ball["detected"] else "❌"
            cf   = f"conf={ball['conf']:.2f}" if ball["detected"] else f"lost={ball['lost_frames']}f"
            print(f"  Frame {frame_idx:>5}/{total} [{pct:5.1f}%] {icon}  "
                  f"cands={len(candidates):2d}  {cf}  jugadores={len(players)}")
            prev_lost = currently_lost

    writer.release() if cfg["ASYNC_WRITER"] else writer.release()

    print("\n" + "═" * 55)
    print("📊 RESUMEN JUGADORES (Stitching Activado)")
    print("═" * 55)
    for s in sorted(player_tracker.get_stats(), key=lambda x: x["tid"]):
        print(f"  #{s['tid']:>3}  "
              f"dist≈{s['distance']:.0f}m  "
              f"v_max≈{s['peak_speed']:.0f}px/s")
    print(f"\n  Missed frames guardados: {missed_saver.saved}  →  {cfg['MISSED_DIR']}/")
    print(f"  Output vídeo: {cfg['OUTPUT']}")
    print("═" * 55)
    print("✅ Proceso completado")


if __name__ == "__main__":
    main()