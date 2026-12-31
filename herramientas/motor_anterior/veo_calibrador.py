"""
veo_calibrador.py
=================
Calibración de cámara dual VEO y proyección homográfica a plano 2D.

FLUJO:
  1. División del stream MP4 en Lente Izquierda (mitad superior) y Derecha (inferior).
  2. Corrección de distorsión fisheye mediante cv2.fisheye + sliders interactivos.
  3. Cálculo de H1 (lente izq) y H2 (lente der) hacia el campo 2D compartiendo
     el origen en el centro del campo.
  4. Mapeo de coordenadas: (x,y) en vídeo → posición exacta en el mapa 2D.
  5. Pipeline en tiempo real: frame original + minimapa 2D.

USO:
  # Primera vez — calibrar y guardar:
  python veo_calibrador.py --calibrate

  # Después — usar calibración guardada:
  python veo_calibrador.py

  # Opciones:
  python veo_calibrador.py --video ruta/video.mp4 --calib ruta/calib.json
  python veo_calibrador.py --calibrate --frame 5000 --field_l 105 --field_w 68

CONTROLES (calibración distorsión):
  Sliders k1…k4, focal   — ajustar hasta que líneas queden rectas
  S                       — aceptar y continuar
  Q / ESC                 — cancelar

CONTROLES (calibración homografía):
  Clic izq                — marcar punto (luego introducir coords por terminal)
  U                       — deshacer último punto
  C                       — confirmar y calcular H (mínimo 4 puntos)
  Q / ESC                 — cancelar

CONTROLES (pipeline):
  Clic en frame           — proyectar punto al minimapa
  C                       — limpiar puntos
  N / P                   — frame +30 / -30
  ESPACIO                 — play/pause
  U                       — toggle undistort ON/OFF
  Q / ESC                 — salir
"""

import argparse
import json
import os

import cv2
import numpy as np

# ─── DIMENSIONES DE CAMPO Y MINIMAPA ─────────────────────────────────────────
_DEF_FIELD_L = 105.0   # metros
_DEF_FIELD_W  = 68.0
_MAP_SCALE    = 10     # píxeles / metro  →  mapa de 1050 × 680 px

# Medidas FIFA (metros)
_AP  = 16.5;  _AW = 40.32   # área grande: profundidad, ancho
_A6  =  5.5;  _BW = 18.32   # área chica
_PEN = 11.0;  _RC =  9.15   # punto de penalti, radio círculo central

VIDEO_PATH = "data/videos/veo_panoramico.mp4"
CALIB_PATH = "data/calibration/veo_calib.json"


# ═══════════════════════════════════════════════════════════════════════════════
# CLASE VeoCalibrator
# ═══════════════════════════════════════════════════════════════════════════════

class VeoCalibrator:
    """
    Gestiona los parámetros intrínsecos (distorsión fisheye) y extrínsecos
    (homografía al plano 2D) de las dos lentes de la cámara VEO.

    Convención de lentes:
      lens=0  →  Lente IZQUIERDA  (mitad superior del MP4)
      lens=1  →  Lente DERECHA    (mitad inferior del MP4)

    Sistema de coordenadas del campo:
      (0, 0)              = esquina superior-izquierda del campo
      (field_length, 0)   = esquina superior-derecha
      (0, field_width)    = esquina inferior-izquierda
      Centro del campo    = (field_length/2, field_width/2)
    """

    LENS_NAME = {0: "IZQUIERDA (top)", 1: "DERECHA (bottom)"}

    def __init__(self, video_path=VIDEO_PATH,
                 field_length=_DEF_FIELD_L, field_width=_DEF_FIELD_W):
        self.video_path   = video_path
        self.field_length = field_length
        self.field_width  = field_width

        # Parámetros intrínsecos — uno por lente
        # K: matriz de cámara 3×3 (float64)
        # D: coeficientes de distorsión fisheye (4,) → [k1, k2, k3, k4]
        self.K = [None, None]
        self.D = [None, None]

        # Homografías: píxel_undistorted → metros_campo  (3×3, float64)
        self.H = [None, None]

        # Mapas de remap precalculados con cv2.fisheye.initUndistortRectifyMap
        # Separa el cálculo costoso del procesado de cada frame
        self._map1 = [None, None]   # mapa X (CV_16SC2)
        self._map2 = [None, None]   # mapa Y (CV_16SC2)

        self._video_info = None     # cache de metadatos del vídeo

    # ──────────────────────────────────────────────────────────────────────────
    # UTILIDADES DE VÍDEO
    # ──────────────────────────────────────────────────────────────────────────

    def _get_video_info(self):
        if self._video_info is None:
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                raise FileNotFoundError(f"No se puede abrir: {self.video_path}")
            w     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h_all = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            self._video_info = {"w": w, "h": h_all // 2, "fps": fps, "total": total}
        return self._video_info

    @property
    def lens_size(self):
        """(ancho, alto) de una lente en píxeles."""
        info = self._get_video_info()
        return info["w"], info["h"]

    def get_frame(self, frame_idx, lens):
        """
        Devuelve el frame crudo (sin corrección) de la lente indicada.
        lens: 0 = izquierda (top),  1 = derecha (bottom)
        """
        cap = cv2.VideoCapture(self.video_path)
        info = self._get_video_info()
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(frame_idx, info["total"] - 1))
        ret, frame = cap.read()
        cap.release()
        if not ret:
            raise ValueError(f"No se pudo leer frame {frame_idx}")
        mid = frame.shape[0] // 2
        return frame[:mid] if lens == 0 else frame[mid:]

    # ──────────────────────────────────────────────────────────────────────────
    # CALIBRACIÓN INTRÍNSECA — DISTORSIÓN FISHEYE
    # ──────────────────────────────────────────────────────────────────────────

    def _default_K(self):
        """
        Matriz de cámara inicial para lentes gran angular.
        Focal ≈ 0.5 × ancho de imagen (estimación razonable para fisheye ~180°).
        """
        w, h = self.lens_size
        f = w * 0.5
        return np.array([[f, 0, w / 2.0],
                         [0, f, h / 2.0],
                         [0, 0, 1.0    ]], dtype=np.float64)

    def calibrate_distortion_interactive(self, lens, frame_idx=3000):
        """
        Muestra el frame con sliders para k1…k4 (cv2.fisheye) y focal.
        El usuario ajusta hasta que las líneas de banda queden rectas.
        Actualiza self.K[lens], self.D[lens] y precalcula los mapas de remap.

        Rango de cada coeficiente k: [-0.500, +0.500]
        Rango de focal:              [0.1×, 2.0×] la estimación por defecto
        """
        print(f"\n{'='*60}")
        print(f"  Calibración distorsión — Lente {self.LENS_NAME[lens]}")
        print(f"{'='*60}")
        print("  Ajusta los sliders hasta que las LÍNEAS DE BANDA queden rectas.")
        print("  S = aceptar   Q = cancelar (usa D=0)\n")

        raw   = self.get_frame(frame_idx, lens)
        w, h  = self.lens_size

        if self.K[lens] is None:
            self.K[lens] = self._default_K()

        WIN = f"Distorsion L{lens}"
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        dw = min(w, 1280); dh = min(h, int(h * dw / w))
        cv2.resizeWindow(WIN, dw, dh)

        # Trackbars: valor 0-1000 → coeficiente -0.500…+0.500 (centro=500)
        # Focal: 0-100 → escala 0.1x…2.0x  (centro=26 ≈ 1.0x)
        for name, center in [("k1", 500), ("k2", 500), ("k3", 500), ("k4", 500),
                              ("focal_%", 26)]:
            cv2.createTrackbar(name, WIN, center, 1000 if name != "focal_%" else 100,
                               lambda _: None)

        while True:
            def tb(name):
                return cv2.getTrackbarPos(name, WIN)

            k1 = (tb("k1") - 500) / 1000.0
            k2 = (tb("k2") - 500) / 1000.0
            k3 = (tb("k3") - 500) / 1000.0
            k4 = (tb("k4") - 500) / 1000.0
            f_scale = 0.1 + tb("focal_%") * 0.019

            K_cur = self._default_K().copy()
            K_cur[0, 0] *= f_scale
            K_cur[1, 1] *= f_scale
            D_cur = np.array([k1, k2, k3, k4], dtype=np.float64)

            try:
                m1, m2 = cv2.fisheye.initUndistortRectifyMap(
                    K_cur, D_cur, np.eye(3), K_cur, (w, h), cv2.CV_16SC2)
                undist = cv2.remap(raw, m1, m2, cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT)
            except cv2.error:
                undist = raw.copy()

            info = (f"k1={k1:.3f}  k2={k2:.3f}  k3={k3:.3f}  k4={k4:.3f}  "
                    f"f={f_scale:.2f}x    S=aceptar  Q=cancelar")
            cv2.putText(undist, info, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.48, (0, 0, 0), 3)
            cv2.putText(undist, info, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.48, (0, 230, 255), 1)

            cv2.imshow(WIN, cv2.resize(undist, (dw, dh)))
            key = cv2.waitKey(30) & 0xFF

            if key == ord('s'):
                self.K[lens] = K_cur
                self.D[lens] = D_cur
                print(f"  ✓ Aceptado: focal={K_cur[0,0]:.1f} px  "
                      f"D=[{k1:.3f},{k2:.3f},{k3:.3f},{k4:.3f}]")
                break
            elif key in (27, ord('q')):
                self.K[lens] = self._default_K()
                self.D[lens] = np.zeros(4, dtype=np.float64)
                print("  Cancelado — usando D=0.")
                break

        cv2.destroyWindow(WIN)
        self.init_undistort_maps(lens)

    # ──────────────────────────────────────────────────────────────────────────
    # MAPAS DE REMAP PRECALCULADOS
    # ──────────────────────────────────────────────────────────────────────────

    def init_undistort_maps(self, lens):
        """
        Precalcula los mapas de remap usando cv2.fisheye.initUndistortRectifyMap.
        Debe llamarse una vez tras fijar K[lens] y D[lens].
        El procesado de cada frame usa cv2.remap, que es O(píxeles) sin recalcular
        la transformación (la parte costosa ya está en los mapas).
        """
        if self.K[lens] is None or self.D[lens] is None:
            raise RuntimeError(f"Calibra la distorsión de la lente {lens} primero.")
        w, h = self.lens_size
        m1, m2 = cv2.fisheye.initUndistortRectifyMap(
            self.K[lens], self.D[lens], np.eye(3), self.K[lens],
            (w, h), cv2.CV_16SC2)
        self._map1[lens] = m1
        self._map2[lens] = m2
        print(f"  Mapas remap lente {lens} listos ({w}×{h}).")

    # ──────────────────────────────────────────────────────────────────────────
    # APLICAR CORRECCIÓN DE DISTORSIÓN
    # ──────────────────────────────────────────────────────────────────────────

    def undistort(self, img, lens):
        """
        Aplica la corrección de distorsión a una imagen usando los mapas
        precalculados (muy eficiente para procesado de vídeo).
        """
        if self._map1[lens] is None:
            raise RuntimeError(f"Llama primero a init_undistort_maps({lens}).")
        return cv2.remap(img, self._map1[lens], self._map2[lens],
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def undistort_point(self, x, y, lens):
        """
        Transforma un punto individual del espacio distorsionado al undistorted.
        Usado para proyectar coordenadas de objetos detectados.
        """
        if self.K[lens] is None:
            return float(x), float(y)
        pt = np.array([[[float(x), float(y)]]], dtype=np.float64)
        out = cv2.fisheye.undistortPoints(
            pt, self.K[lens], self.D[lens], P=self.K[lens])
        return float(out[0, 0, 0]), float(out[0, 0, 1])

    # ──────────────────────────────────────────────────────────────────────────
    # CALIBRACIÓN EXTRÍNSECA — HOMOGRAFÍA
    # ──────────────────────────────────────────────────────────────────────────

    def calibrate_homography_interactive(self, lens, frame_idx=3000):
        """
        Muestra el frame undistorted. El usuario hace clic en marcas del campo
        e introduce sus coordenadas reales (en metros) por terminal.
        Calcula H con findHomography + RANSAC.

        Las dos matrices H comparten el mismo sistema de coordenadas (metros):
          - Centro del campo = (field_length/2, field_width/2)
          - H1 cubre preferentemente x ∈ [0, field_length/2]
          - H2 cubre preferentemente x ∈ [field_length/2, field_length]
        """
        print(f"\n{'='*60}")
        print(f"  Calibración homografía — Lente {self.LENS_NAME[lens]}")
        print(f"{'='*60}")
        print(f"  Campo: {self.field_length} × {self.field_width} m")
        print("  Sistema de coordenadas:")
        print("    (0, 0)                      = esquina sup-izq")
        print(f"   ({self.field_length/2:.1f}, {self.field_width/2:.1f})"
              "                = CENTRO del campo")
        print(f"   ({self.field_length:.0f}, {self.field_width:.0f})"
              "               = esquina inf-der\n")
        print("  Clic en el frame → introducir coordenadas X Y (metros)")
        print("  C = calcular H   U = deshacer   Q = cancelar\n")

        raw = self.get_frame(frame_idx, lens)
        if self._map1[lens] is not None:
            base = self.undistort(raw, lens)
        else:
            base = raw.copy()
            print("  AVISO: sin mapas de distorsión, usando imagen cruda.\n")

        w, h = self.lens_size
        dscale = min(1.0, 1280 / w, 700 / h)
        dw, dh = int(w * dscale), int(h * dscale)

        img_pts   = []   # píxel undistorted
        world_pts = []   # metros campo

        _draw = {"img": base.copy()}

        def _redraw_all():
            _draw["img"] = base.copy()
            for i, (ip, wp) in enumerate(zip(img_pts, world_pts)):
                cv2.circle(_draw["img"], tuple(ip), 6, (0, 255, 0), -1)
                cv2.circle(_draw["img"], tuple(ip), 9, (255, 255, 255), 2)
                lbl = f"{i+1}:({wp[0]:.0f},{wp[1]:.0f})"
                cv2.putText(_draw["img"], lbl, (ip[0] + 9, ip[1] - 7),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)

        def mouse_cb(event, x, y, flags, param):
            if event != cv2.EVENT_LBUTTONDOWN:
                return
            xi, yi = int(x / dscale), int(y / dscale)
            print(f"  Punto {len(img_pts)+1}: pixel ({xi}, {yi})")
            raw_in = input("    Coordenadas campo X Y (metros, ej: 52.5 34): ").strip()
            if not raw_in:
                print("    (ignorado)")
                return
            try:
                parts = raw_in.split()
                wx, wy = float(parts[0]), float(parts[1])
            except Exception:
                print("    ✗ Formato inválido.")
                return
            img_pts.append([xi, yi])
            world_pts.append([wx, wy])
            _redraw_all()
            print(f"    ✓ ({wx:.2f}, {wy:.2f}) m registrado.")

        WIN = f"Homografia L{lens}"
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN, dw, dh)
        cv2.setMouseCallback(WIN, mouse_cb)

        while True:
            disp = cv2.resize(_draw["img"], (dw, dh))
            info = (f"Puntos: {len(img_pts)}   "
                    f"C=calcular  U=deshacer  Q=cancelar")
            cv2.putText(disp, info, (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 0, 0), 2)
            cv2.putText(disp, info, (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 220, 255), 1)
            cv2.imshow(WIN, disp)
            key = cv2.waitKey(30) & 0xFF

            if key == ord('c'):
                if len(img_pts) < 4:
                    print(f"  ✗ Mínimo 4 puntos (tienes {len(img_pts)}).")
                    continue
                break
            elif key == ord('u') and img_pts:
                img_pts.pop()
                world_pts.pop()
                _redraw_all()
                print(f"  Deshecho. Quedan {len(img_pts)} puntos.")
            elif key in (27, ord('q')):
                cv2.destroyWindow(WIN)
                print("  Calibración de homografía cancelada.")
                return

        cv2.destroyWindow(WIN)

        src = np.array(img_pts,   dtype=np.float32)
        dst = np.array(world_pts, dtype=np.float32)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is None:
            print("  ✗ findHomography falló. Añade más puntos bien distribuidos.")
            return

        inliers = int(mask.sum()) if mask is not None else len(img_pts)
        src_t = src.reshape(-1, 1, 2)
        proj  = cv2.perspectiveTransform(src_t, H).reshape(-1, 2)
        errs  = [np.linalg.norm(proj[i] - dst[i]) for i in range(len(img_pts))]
        print(f"\n  ✓ H calculada | Inliers: {inliers}/{len(img_pts)}")
        print(f"  Error medio: {np.mean(errs):.3f} m | Máx: {np.max(errs):.3f} m")
        self.H[lens] = H

    # ──────────────────────────────────────────────────────────────────────────
    # PROYECCIÓN DE PUNTOS AL PLANO 2D
    # ──────────────────────────────────────────────────────────────────────────

    def project_point(self, x, y, video_half):
        """
        Proyecta un punto (x, y) del frame original al plano 2D del campo.

        Parámetros:
          x, y        — coordenadas en la LENTE (no en el frame completo apilado)
          video_half  — 'top' (lente izq) o 'bottom' (lente der)

        Lógica de solapamiento en la zona de medio campo:
          Si la proyección de campo cae dentro del ±15% alrededor del centro
          y ambas H están calibradas, se elige la lente donde el punto
          quede más centrado en la imagen (menos distorsión de borde).

        Returns: (x_metros, y_metros) o None si H no está disponible.
        """
        lens = 0 if video_half == 'top' else 1

        # Solapamiento: si ambas H calibradas, evaluar cuál es mejor
        if self.H[0] is not None and self.H[1] is not None:
            lens = self._best_lens(x, y, video_half)

        if self.H[lens] is None:
            return None

        xu, yu = self.undistort_point(x, y, lens)
        pt = np.array([[[xu, yu]]], dtype=np.float32)
        fp = cv2.perspectiveTransform(pt, self.H[lens])
        return float(fp[0, 0, 0]), float(fp[0, 0, 1])

    def _best_lens(self, x, y, video_half):
        """
        Determina la lente óptima para un punto en la zona de solapamiento.
        Prioriza la lente donde el objeto está más centrado horizontalmente,
        ya que los bordes del fisheye tienen mayor distorsión residual.
        """
        w, _ = self.lens_size
        cx   = w / 2.0

        lens_default = 0 if video_half == 'top' else 1

        # Proyectar con ambas lentes para comprobar si cae en zona de solapamiento
        pt_0 = self._project_raw(x, y, 0)
        pt_1 = self._project_raw(x, y, 1)

        if pt_0 is None: return 1
        if pt_1 is None: return 0

        xm_0 = pt_0[0]
        center_m  = self.field_length / 2.0
        overlap_m = self.field_length * 0.15    # ±15% alrededor del centro

        if abs(xm_0 - center_m) > overlap_m:
            # Fuera de la zona de solapamiento: usar lente natural
            return lens_default

        # Dentro del solapamiento: la lente cuyo campo de visión CENTRAL es más próximo
        # al punto proyectado tiene menos distorsión angular
        # Lente 0 cubre [0, L/2], centro óptico en L/4
        # Lente 1 cubre [L/2, L], centro óptico en 3L/4
        dist_0 = abs(xm_0 - self.field_length * 0.25)
        dist_1 = abs(pt_1[0] - self.field_length * 0.75)
        return 0 if dist_0 < dist_1 else 1

    def _project_raw(self, x, y, lens):
        """Proyecta sin lógica de solapamiento."""
        if self.H[lens] is None:
            return None
        xu, yu = self.undistort_point(x, y, lens)
        pt = np.array([[[xu, yu]]], dtype=np.float32)
        fp = cv2.perspectiveTransform(pt, self.H[lens])
        return float(fp[0, 0, 0]), float(fp[0, 0, 1])

    # ──────────────────────────────────────────────────────────────────────────
    # SERIALIZACIÓN — JSON
    # ──────────────────────────────────────────────────────────────────────────

    def save_calibration(self, path=CALIB_PATH):
        """Guarda K, D y H de ambas lentes en un archivo JSON legible."""
        data = {
            "video_path":   self.video_path,
            "field_length": self.field_length,
            "field_width":  self.field_width,
            "lenses": {}
        }
        for lens in [0, 1]:
            entry = {}
            if self.K[lens] is not None:
                entry["K"] = self.K[lens].tolist()
            if self.D[lens] is not None:
                entry["D"] = self.D[lens].tolist()
            if self.H[lens] is not None:
                entry["H"] = self.H[lens].tolist()
            data["lenses"][str(lens)] = entry

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"\n  ✓ Calibración guardada: {os.path.abspath(path)}")

    @classmethod
    def load_calibration(cls, path=CALIB_PATH, video_path=None):
        """Carga calibración desde JSON y reconstruye los mapas de remap."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        vp  = video_path or data.get("video_path", VIDEO_PATH)
        cal = cls(vp, data.get("field_length", _DEF_FIELD_L),
                  data.get("field_width",  _DEF_FIELD_W))

        for lens_str, entry in data.get("lenses", {}).items():
            lens = int(lens_str)
            if "K" in entry:
                cal.K[lens] = np.array(entry["K"], dtype=np.float64)
            if "D" in entry:
                cal.D[lens] = np.array(entry["D"], dtype=np.float64)
            if "H" in entry:
                cal.H[lens] = np.array(entry["H"], dtype=np.float64)
            if cal.K[lens] is not None and cal.D[lens] is not None:
                cal.init_undistort_maps(lens)

        print(f"  ✓ Calibración cargada: {os.path.abspath(path)}")
        return cal

    def is_calibrated(self, lens=None):
        """True si la(s) lente(s) tiene(n) H disponible."""
        if lens is None:
            return all(self.H[i] is not None for i in [0, 1])
        return self.H[lens] is not None


# ═══════════════════════════════════════════════════════════════════════════════
# MINIMAPA DEL CAMPO
# ═══════════════════════════════════════════════════════════════════════════════

def draw_field_map(field_length, field_width, scale=_MAP_SCALE):
    """Genera imagen BGR del campo completo con líneas FIFA estándar."""
    W  = int(field_length * scale)
    H  = int(field_width  * scale)
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (34, 120, 34)

    AY1 = (field_width - _AW) / 2;  AY2 = AY1 + _AW
    BY1 = (field_width - _BW) / 2;  BY2 = BY1 + _BW
    CX, CY = field_length / 2, field_width / 2
    WHITE = (255, 255, 255)
    LW = max(1, scale // 8)

    def p(xm, ym):
        return (int(xm * scale), int(ym * scale))

    def seg(a, b):   cv2.line(img, p(*a), p(*b), WHITE, LW)
    def rect(tl, br): cv2.rectangle(img, p(*tl), p(*br), WHITE, LW)
    def arc(c, r, a0, a1):
        cv2.ellipse(img, p(*c), (int(r*scale),)*2, 0, a0, a1, WHITE, LW)

    rect((0, 0), (field_length, field_width))
    seg((CX, 0), (CX, field_width))
    arc((CX, CY), _RC, 0, 360)
    cv2.circle(img, p(CX, CY), max(3, LW), WHITE, -1)
    rect((0, AY1), (_AP, AY2))
    rect((field_length - _AP, AY1), (field_length, AY2))
    rect((0, BY1), (_A6, BY2))
    rect((field_length - _A6, BY1), (field_length, BY2))
    cv2.circle(img, p(_AP + _PEN, CY), max(3, LW), WHITE, -1)
    cv2.circle(img, p(field_length - _AP - _PEN, CY), max(3, LW), WHITE, -1)
    arc((_AP + _PEN, CY), _RC, -53, 53)
    arc((field_length - _AP - _PEN, CY), _RC, 127, 233)
    for xc, yc, a0, a1 in [(0, 0, 0, 90), (0, field_width, -90, 0),
                             (field_length, 0, 90, 180),
                             (field_length, field_width, 180, 270)]:
        arc((xc, yc), 1.0, a0, a1)
    return img


def world_to_px(xm, ym, scale=_MAP_SCALE):
    """Metros → píxel en el minimapa."""
    return int(xm * scale), int(ym * scale)


# ═══════════════════════════════════════════════════════════════════════════════
# PIPELINE DE VÍDEO
# ═══════════════════════════════════════════════════════════════════════════════

class VeoPipeline:
    """
    Procesa el vídeo frame a frame con las matrices calibradas.
    Muestra:
      - "VEO Original"  : frame con las dos lentes separadas por una línea
      - "VEO Minimapa"  : campo 2D con los puntos proyectados

    Clic izquierdo en cualquier punto del frame original lo proyecta al campo.
    Lente izquierda (top) → punto CIAN    Lente derecha (bottom) → punto AMARILLO
    """

    _COLORS = [
        (0, 220, 255), (0, 255, 120), (50, 150, 255), (200, 80, 255),
        (0, 200, 180), (255, 200, 0), (80, 255, 200), (255, 80, 180),
    ]

    def __init__(self, calibrator):
        self.cal = calibrator
        self._field_base = draw_field_map(calibrator.field_length,
                                          calibrator.field_width)

    def run(self, frame_idx_start=0):
        cal  = self.cal
        info = cal._get_video_info()
        w, h = cal.lens_size
        total = info["total"]

        # Escalas de display
        dscale_v = min(1.0, 1280 / w, 350 / h)
        dw_v = int(w * dscale_v);  dh_v = int(h * dscale_v)

        fmap = self._field_base
        dscale_m = min(1.0, 700 / fmap.shape[1], 680 / fmap.shape[0])
        dw_m = int(fmap.shape[1] * dscale_m)
        dh_m = int(fmap.shape[0] * dscale_m)

        state = {
            "idx":        frame_idx_start,
            "tracked":    [],
            "undistort":  True,
            "playing":    False,
        }

        def mouse_frame(event, x, y, flags, param):
            if event != cv2.EVENT_LBUTTONDOWN:
                return
            # Coordenadas en imagen de lente (dscale aplicado)
            xi = int(x / dscale_v)
            yi = int(y / dscale_v)
            # ¿Clic en lente top (yi < h) o bottom (yi >= h+4)?
            if yi < h:
                half = "top";  yi_lens = yi
            elif yi >= h + 4:
                half = "bottom";  yi_lens = yi - h - 4
            else:
                return  # clic en el separador

            result = cal.project_point(xi, yi_lens, half)
            if result is None:
                print(f"  H no calibrada para lente {half}.")
                return
            xm, ym = result
            if 0 <= xm <= cal.field_length and 0 <= ym <= cal.field_width:
                col = self._COLORS[len(state["tracked"]) % len(self._COLORS)]
                state["tracked"].append((xm, ym, half, col))
                print(f"  → ({xm:.2f}, {ym:.2f}) m  [{half}]")
            else:
                print(f"  Fuera del campo: ({xm:.2f}, {ym:.2f}) m")

        WIN_V = "VEO Original"
        WIN_M = "VEO Minimapa 2D"
        cv2.namedWindow(WIN_V, cv2.WINDOW_NORMAL)
        cv2.namedWindow(WIN_M, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN_V, dw_v, dh_v * 2 + 4)
        cv2.resizeWindow(WIN_M, dw_m, dh_m)
        cv2.moveWindow(WIN_V, 20, 20)
        cv2.moveWindow(WIN_M, dw_v + 50, 20)
        cv2.setMouseCallback(WIN_V, mouse_frame)

        print("\n  Pipeline VEO iniciado.")
        print("  Clic=proyectar | C=limpiar | N/P=±30frames | ESPACIO=play | U=undistort | Q=salir\n")

        sep = np.zeros((4, w, 3), np.uint8)
        sep[:] = (0, 200, 255)  # separador cian entre lentes

        while True:
            idx = state["idx"]
            cap = cv2.VideoCapture(cal.video_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(idx, total - 1))
            ret, full = cap.read()
            cap.release()
            if not ret:
                print("  Fin del vídeo.")
                break

            mid = full.shape[0] // 2
            raw_top = full[:mid]
            raw_bot = full[mid:]

            # Undistort con mapas precalculados
            if state["undistort"]:
                top = cal.undistort(raw_top, 0) if cal._map1[0] is not None else raw_top
                bot = cal.undistort(raw_bot, 1) if cal._map1[1] is not None else raw_bot
            else:
                top, bot = raw_top, raw_bot

            combined = np.vstack([top, sep, bot])

            # Overlay de info
            ud_txt = "ON" if state["undistort"] else "OFF"
            banner = (f"Frame {idx}/{total}  |  Undistort:{ud_txt}  |  "
                      f"Puntos:{len(state['tracked'])}")
            cv2.putText(combined, banner, (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3)
            cv2.putText(combined, banner, (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 1)
            cv2.putText(combined, "LENTE IZQUIERDA", (8, 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 200), 1)
            cv2.putText(combined, "LENTE DERECHA", (8, h + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 0), 1)

            cv2.imshow(WIN_V, cv2.resize(combined, (dw_v, dh_v * 2 + 4)))

            # Minimapa
            field_map = self._field_base.copy()
            for xm, ym, half, col in state["tracked"]:
                px, py = world_to_px(xm, ym)
                cv2.circle(field_map, (px, py), 7, col, -1)
                cv2.circle(field_map, (px, py), 9, (255, 255, 255), 1)
                tag = "IZQ" if half == "top" else "DER"
                cv2.putText(field_map, tag, (px + 8, py - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.30, col, 1)

            cv2.imshow(WIN_M, cv2.resize(field_map, (dw_m, dh_m)))

            # Avance automático en play
            delay = max(1, int(1000 / (info["fps"] or 25)))
            key = cv2.waitKey(delay if state["playing"] else 30) & 0xFF

            if key in (27, ord('q')):
                break
            elif key == ord('n'):
                state["idx"] = min(idx + 30, total - 1)
            elif key == ord('p'):
                state["idx"] = max(idx - 30, 0)
            elif key == ord('c'):
                state["tracked"].clear()
                print("  Puntos limpiados.")
            elif key == ord('u'):
                state["undistort"] = not state["undistort"]
                print(f"  Undistort: {'ON' if state['undistort'] else 'OFF'}")
            elif key == 32:   # ESPACIO
                state["playing"] = not state["playing"]
                print(f"  {'▶ Play' if state['playing'] else '⏸ Pause'}")
            elif state["playing"]:
                state["idx"] = min(idx + 1, total - 1)

        cv2.destroyAllWindows()


# ═══════════════════════════════════════════════════════════════════════════════
# FLUJO DE CALIBRACIÓN GUIADO
# ═══════════════════════════════════════════════════════════════════════════════

def run_calibration(cal, frame_idx, calib_path):
    """Guía al usuario por todo el proceso de calibración para ambas lentes."""
    print(f"\n{'='*60}")
    print(f"  CALIBRACIÓN COMPLETA VEO")
    print(f"  Campo: {cal.field_length} × {cal.field_width} m")
    print(f"{'='*60}\n")

    for lens in [0, 1]:
        name = VeoCalibrator.LENS_NAME[lens]
        print(f"\n{'─'*50}")
        print(f"  LENTE {name}")
        print(f"{'─'*50}")

        # Paso 1: Distorsión
        ans = input(f"  Calibrar distorsión fisheye (lente {lens})? [S/n]: ").strip().lower()
        if ans != "n":
            cal.calibrate_distortion_interactive(lens, frame_idx)
        else:
            cal.K[lens] = cal._default_K()
            cal.D[lens] = np.zeros(4, dtype=np.float64)
            cal.init_undistort_maps(lens)
            print("  Distorsión omitida — D=[0,0,0,0].")

        # Paso 2: Homografía
        ans = input(f"  Calibrar homografía (lente {lens})? [S/n]: ").strip().lower()
        if ans != "n":
            cal.calibrate_homography_interactive(lens, frame_idx)
        else:
            print("  Homografía omitida.")

    cal.save_calibration(calib_path)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="VeoCalibrator — calibración fisheye dual y minimapa 2D")
    parser.add_argument("--video",     default=VIDEO_PATH,
                        help="Ruta al MP4 de la cámara VEO")
    parser.add_argument("--calib",     default=CALIB_PATH,
                        help="Ruta al JSON de calibración")
    parser.add_argument("--calibrate", action="store_true",
                        help="Ejecutar calibración interactiva")
    parser.add_argument("--frame",     type=int,   default=3000,
                        help="Frame a usar para calibración")
    parser.add_argument("--field_l",   type=float, default=_DEF_FIELD_L,
                        help=f"Longitud del campo en metros (default {_DEF_FIELD_L})")
    parser.add_argument("--field_w",   type=float, default=_DEF_FIELD_W,
                        help=f"Anchura del campo en metros (default {_DEF_FIELD_W})")
    args = parser.parse_args()

    if not os.path.exists(args.video):
        print(f"✗ Vídeo no encontrado: {args.video}")
        return

    # ── Modo calibración ──────────────────────────────────────────────────────
    if args.calibrate or not os.path.exists(args.calib):
        print(f"\n  MODO CALIBRACIÓN")
        print(f"  Vídeo : {args.video}")
        print(f"  Campo : {args.field_l} × {args.field_w} m")
        cal = VeoCalibrator(args.video, args.field_l, args.field_w)
        run_calibration(cal, args.frame, args.calib)
    else:
        # ── Modo pipeline: cargar calibración ─────────────────────────────────
        print(f"\n  MODO PIPELINE — cargando calibración…")
        cal = VeoCalibrator.load_calibration(args.calib, args.video)

    # ── Pipeline de vídeo ─────────────────────────────────────────────────────
    if cal.is_calibrated(0) or cal.is_calibrated(1):
        pipeline = VeoPipeline(cal)
        pipeline.run(frame_idx_start=args.frame)
    else:
        print("\n  ⚠  Sin homografías calibradas. Ejecuta con --calibrate primero.")


if __name__ == "__main__":
    main()
