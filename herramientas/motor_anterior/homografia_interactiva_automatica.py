"""
homografia_interactiva_automatica.py  v3
=========================================
Calibrador interactivo con deteccion automatica de marcas del campo.

NOTA sobre el modelo SoccerNet:
  El modelo DeepLabV3 de SoccerNet fue entrenado exclusivamente sobre imagenes
  de retransmision televisiva (camara lateral, encuadre estandar).
  Las imagenes VEO panoramicas (gran angular, vista semiaerea) son un dominio
  diferente y el modelo devuelve todo Background -> NO UTIL para VEO.
  El flag --model se mantiene pero actualmente no aporta mejora sobre OpenCV
  en imagenes VEO.

Detector activo: OpenCVDetector (especifico para imagenes VEO)
  - Segmentacion cesped HSV
  - Deteccion de lineas blancas con Canny + morfologia
  - RANSAC line fitting para cada tipo de linea
  - fitEllipse sobre pixeles del circulo central
  - Intersecciones geometricas para todos los keypoints

MARCAS AUTO-DETECTADAS
  Circulo central y tangentes (7-11) | Medio campo x touchlines (5-6)
  Esquinas del campo (1-4) | Esquinas area grande (12-19) | Area chica (20-23)

CONTROLES
  T  -- re-ejecutar deteccion automatica
  C  -- toggle hints en puntos manuales
  D  -- guardar imagen de debug (lineas detectadas)
  + todos los controles de homografia_interactiva.py

USO
  python homografia_interactiva_automatica.py \\
      --imagen camA-match.png --longitud 100 --anchura 60
"""

from __future__ import annotations
import argparse, os, sys, cv2
import numpy as np
import homografia_interactiva as base

# ── Torch opcional ────────────────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    from torchvision.models.segmentation import deeplabv3_resnet50
    _TORCH_OK = True
except ImportError:
    _TORCH_OK = False

# =============================================================================
#  CONSTANTES MODELO SOCCERNET
# =============================================================================

# Clases semanticas del modelo (indice 0 = Background)
SN_CLASSES = [
    'Background',           # 0
    'Big rect. left bottom',  # 1   area grande izq linea inferior
    'Big rect. left main',    # 2   area grande izq linea vertical
    'Big rect. left top',     # 3   area grande izq linea superior
    'Big rect. right bottom', # 4   area grande der linea inferior
    'Big rect. right main',   # 5   area grande der linea vertical
    'Big rect. right top',    # 6   area grande der linea superior
    'Circle central',         # 7   circulo central completo
    'Circle left',            # 8   mitad izquierda circulo
    'Circle right',           # 9   mitad derecha circulo
    'Goal left crossbar',     # 10
    'Goal left post left',    # 11
    'Goal left post right',   # 12
    'Goal right crossbar',    # 13
    'Goal right post left',   # 14
    'Goal right post right',  # 15
    'Goal unknown',           # 16
    'Line unknown',           # 17
    'Middle line',            # 18  linea de medio campo
    'Side line bottom',       # 19  touchline inferior (cercana camara)
    'Side line left',         # 20  linea de gol izquierda
    'Side line right',        # 21  linea de gol derecha
    'Side line top',          # 22  touchline superior (lejana camara)
    'Small rect. left bottom',# 23  area chica izq linea inferior
    'Small rect. left main',  # 24  area chica izq linea vertical
    'Small rect. left top',   # 25  area chica izq linea superior
    'Small rect. right bottom',# 26 area chica der linea inferior
    'Small rect. right main', # 27  area chica der linea vertical
    'Small rect. right top',  # 28  area chica der linea superior
]
SN_IDX = {name: i for i, name in enumerate(SN_CLASSES)}

# Normalizacion ImageNet (RGB) — fallback si no hay mean.npy/std.npy
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_IMAGENET_STD  = np.array([0.229, 0.224, 0.225], np.float32)

# Resolucion de entrada del modelo
_MODEL_W, _MODEL_H = 640, 360

# =============================================================================
#  GEOMETRIA AUXILIAR
# =============================================================================

def _mask_to_line(mask: np.ndarray, min_px: int = 30):
    """
    Extrae el segmento de linea dominante de una mascara binaria via PCA.
    Devuelve (x1, y1, x2, y2) float o None.
    """
    ys, xs = np.where(mask > 0)
    if len(xs) < min_px:
        return None
    pts = np.column_stack([xs, ys]).astype(np.float32)
    mean = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - mean, full_matrices=False)
    d = vt[0]
    proj = (pts - mean) @ d
    p0 = mean + d * proj.min()
    p1 = mean + d * proj.max()
    return (float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]))


def _mask_to_ellipse(mask: np.ndarray, min_px: int = 50):
    """
    Ajusta una elipse a los pixels de una mascara (circulo).
    Devuelve (cx, cy, rx, ry) int o None.
    """
    ys, xs = np.where(mask > 0)
    if len(xs) < min_px:
        return None
    pts = np.column_stack([xs, ys]).astype(np.float32).reshape(-1, 1, 2)
    try:
        ell = cv2.fitEllipse(pts)
        cx, cy = int(round(ell[0][0])), int(round(ell[0][1]))
        rx, ry = int(round(ell[1][0] / 2)), int(round(ell[1][1] / 2))
        return cx, cy, rx, ry
    except cv2.error:
        return None


def _intersect(seg1, seg2):
    """Interseccion de dos rectas (expresadas como segmentos). None si paralelas."""
    if seg1 is None or seg2 is None:
        return None
    x1, y1, x2, y2 = seg1
    x3, y3, x4, y4 = seg2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    return (int(round(x1 + t * (x2 - x1))),
            int(round(y1 + t * (y2 - y1))))


def _pt_ok(pt, w, h, margin=80):
    if pt is None:
        return False
    return -margin <= pt[0] <= w + margin and -margin <= pt[1] <= h + margin


# =============================================================================
#  DETECTOR SOCCERNET (modelo ML)
# =============================================================================

class SoccerNetDetector:
    """
    Wrapper del modelo DeepLabV3-ResNet50 de SoccerNet (29 clases).
    Carga el modelo en CPU/GPU y extrae keypoints desde la mascara semantica.
    """

    def __init__(self, model_path: str, mean_path: str | None = None,
                 std_path: str | None = None):
        if not _TORCH_OK:
            raise ImportError("torch/torchvision no disponibles. "
                              "Instala con: pip install torch torchvision")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Modelo no encontrado: {model_path}\n"
                                    "Descargalo con: python homografia_interactiva_automatica.py --download_model")

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # Normalizacion
        if mean_path and os.path.exists(mean_path):
            self.mean = np.load(mean_path).astype(np.float32)
            self.std  = np.load(std_path).astype(np.float32)
            print(f"  Normalizacion cargada desde {mean_path}")
        else:
            # ImageNet RGB — close enough para ResNet50 preentrenado
            self.mean = _IMAGENET_MEAN
            self.std  = _IMAGENET_STD

        # Modelo
        model = deeplabv3_resnet50(pretrained=False, num_classes=len(SN_CLASSES))
        ckpt  = torch.load(model_path, map_location='cpu', weights_only=False)
        sd    = ckpt.get('model', ckpt)
        # Limpiar prefijo DataParallel si existe
        sd = {k.replace('module.', ''): v for k, v in sd.items()}
        model.load_state_dict(sd, strict=False)
        model.eval().to(self.device)
        self.model = model
        print(f"  Modelo SoccerNet cargado en {self.device}.")

    def _preprocess(self, frame_bgr: np.ndarray) -> 'torch.Tensor':
        """BGR frame → tensor normalizado listo para el modelo."""
        img = cv2.resize(frame_bgr, (_MODEL_W, _MODEL_H))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        return torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).float().to(self.device)

    def segment(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Devuelve mascara semantica (H x W) con indices de clase [0-28].
        Escala: _MODEL_H x _MODEL_W (360x640).
        """
        with torch.no_grad():
            out   = self.model(self._preprocess(frame_bgr))['out']
            mask  = torch.argmax(out, dim=1)[0].cpu().numpy().astype(np.uint8)
        return mask

    def detect(self, frame_bgr: np.ndarray, selected: list,
               verbose: bool = True) -> tuple[dict, dict]:
        """
        Detecta keypoints en frame_bgr usando segmentacion semantica.
        Devuelve (detected_dict, info_dict).
        """
        fh, fw = frame_bgr.shape[:2]
        sx = fw / _MODEL_W
        sy = fh / _MODEL_H

        mask = self.segment(frame_bgr)
        mark_ids = {s[0] for s in selected}

        # Extraer lineas por clase
        segs = {}
        for cls_name, cls_idx in SN_IDX.items():
            if cls_idx == 0:
                continue
            cls_mask = (mask == cls_idx).astype(np.uint8) * 255
            if cls_mask.sum() < 30 * 255:
                continue
            seg = _mask_to_line(cls_mask)
            if seg:
                segs[cls_name] = seg

        # Escalar segmentos al espacio del frame original
        def scale_seg(s):
            if s is None: return None
            return (s[0]*sx, s[1]*sy, s[2]*sx, s[3]*sy)
        segs_s = {k: scale_seg(v) for k, v in segs.items()}

        # Circulo central: fitEllipse sobre pixels de la clase
        circ_mask = (mask == SN_IDX['Circle central']).astype(np.uint8) * 255
        # Combinar con Circle left/right si el central es escaso
        for c in ('Circle left', 'Circle right'):
            circ_mask = cv2.bitwise_or(circ_mask,
                (mask == SN_IDX[c]).astype(np.uint8) * 255)
        ell = _mask_to_ellipse(circ_mask)
        circle_info = None
        if ell:
            cx0, cy0, rx0, ry0 = ell
            cx, cy = int(cx0 * sx), int(cy0 * sy)
            rx, ry = int(rx0 * sx), int(ry0 * sy)
            circle_info = (cx, cy, rx, ry)

        detected = {}

        # --- Circulo (7-11) --------------------------------------------------
        if circle_info:
            cx, cy, rx, ry = circle_info
            r_avg = (rx + ry) // 2
            if  7 in mark_ids: detected[7]  = (cx,          cy         )
            if  8 in mark_ids: detected[8]  = (cx,          cy - ry    )
            if  9 in mark_ids: detected[9]  = (cx,          cy + ry    )
            if 10 in mark_ids: detected[10] = (cx - rx,     cy         )
            if 11 in mark_ids: detected[11] = (cx + rx,     cy         )

        # --- Helper: interseccion de dos clases semanticas -------------------
        def pt(cls_a, cls_b, mark_n):
            if mark_n not in mark_ids: return
            p = _intersect(segs_s.get(cls_a), segs_s.get(cls_b))
            if _pt_ok(p, fw, fh):
                detected[mark_n] = p

        # --- Medio campo x touchlines (5, 6) ---------------------------------
        pt('Middle line', 'Side line top',    5)
        pt('Middle line', 'Side line bottom', 6)

        # --- Esquinas del campo (1-4) ----------------------------------------
        pt('Side line left',  'Side line top',    1)
        pt('Side line left',  'Side line bottom', 2)
        pt('Side line right', 'Side line top',    3)
        pt('Side line right', 'Side line bottom', 4)

        # --- Esquinas area grande (12-19) ------------------------------------
        pt('Big rect. left main',  'Big rect. left top',    12)
        pt('Big rect. left main',  'Big rect. left bottom', 13)
        pt('Side line left',       'Big rect. left top',    14)
        pt('Side line left',       'Big rect. left bottom', 15)
        pt('Big rect. right main', 'Big rect. right top',   16)
        pt('Big rect. right main', 'Big rect. right bottom',17)
        pt('Side line right',      'Big rect. right top',   18)
        pt('Side line right',      'Big rect. right bottom',19)

        # --- Esquinas area chica (20-23) -------------------------------------
        pt('Small rect. left main',  'Small rect. left top',    20)
        pt('Small rect. left main',  'Small rect. left bottom', 21)
        pt('Small rect. right main', 'Small rect. right top',   22)
        pt('Small rect. right main', 'Small rect. right bottom',23)

        # --- Verbose ---------------------------------------------------------
        if verbose:
            found  = sorted(detected.keys())
            missed = sorted(i for i in mark_ids if i not in detected)
            detected_cls = sorted(segs.keys())
            print(f"\n  [SoccerNet] {len(detected)}/{len(selected)} marcas detectadas")
            print(f"    Clases segmentadas: {detected_cls}")
            if found:  print(f"    Keypoints: {found}")
            if missed: print(f"    No detectados: {missed}")

        info = {
            'mask':        mask,
            'segs':        segs_s,
            'circle_info': circle_info,
            'detector':    'soccernet',
        }
        return detected, info


# =============================================================================
#  DETECTOR OPENCV — especifico para imagenes VEO panoramicas
# =============================================================================

def _ransac_line(pts_xy: np.ndarray, n_iter: int = 200, tol: float = 3.0):
    """
    RANSAC para ajustar una recta a un conjunto de puntos (x,y).
    Devuelve (a, b, c) de ax+by+c=0 normalizado, o None.
    """
    if len(pts_xy) < 10:
        return None
    best_inliers = 0
    best_abc = None
    rng = np.random.default_rng(42)
    for _ in range(n_iter):
        idx = rng.choice(len(pts_xy), 2, replace=False)
        p1, p2 = pts_xy[idx[0]], pts_xy[idx[1]]
        dx, dy = p2[0]-p1[0], p2[1]-p1[1]
        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            continue
        a, b, c = dy, -dx, dx*p1[1] - dy*p1[0]
        norm = np.hypot(a, b)
        dists = np.abs(pts_xy[:,0]*a + pts_xy[:,1]*b + c) / norm
        n_in = int((dists < tol).sum())
        if n_in > best_inliers:
            best_inliers = n_in
            best_abc = (a/norm, b/norm, c/norm)
    # Umbral: al menos 50 inliers o 8% del total (permisivo para imagen ruidosa)
    min_in = max(50, int(len(pts_xy) * 0.08))
    return best_abc if best_inliers >= min_in else None


def _abc_to_seg(abc, fw, fh, margin=200):
    """
    Convierte linea ax+by+c=0 a segmento (x1,y1,x2,y2) que cubra la imagen.
    """
    a, b, c = abc
    pts = []
    if abs(b) > 1e-6:
        # interseccion con x=0 y x=fw
        for x in [-margin, fw+margin]:
            y = -(a*x + c) / b
            pts.append((float(x), float(y)))
    if abs(a) > 1e-6:
        for y in [-margin, fh+margin]:
            x = -(b*y + c) / a
            pts.append((float(x), float(y)))
    pts = [(x,y) for x,y in pts if -margin<=x<=fw+margin and -margin<=y<=fh+margin]
    if len(pts) < 2:
        return None
    pts.sort(); p0, p1 = pts[0], pts[-1]
    return (p0[0], p0[1], p1[0], p1[1])


class OpenCVDetector:
    """
    Detector V3 — lineas blancas directas, sin segmentacion de cesped.

    La segmentacion de cesped era la raiz del problema:
      - HSV del cesped coincide con arboles, gradas, cielo → mascara incorrecta
      - La mascara incorrecta elevaba el umbral adaptativo: lineas del campo
        (V≈175-195) quedaban bajo el umbral resultante (210-230) y no se detectaban
      - El casco convexo de la mascara erronea cubria el fondo, no el campo

    Nuevo pipeline (sin dependencia de cesped):
      1. Mascara blanca global: umbral LAB fijo + ROI geometrico
         (excluye cielo top-27%, borde de gradas left-7%)
      2. HoughLinesP sobre mascara blanca limpia
      3. Clasificacion con priors espaciales + validacion de cesped adyacente
         (discrimina lineas del campo de artefactos de fondo y gradas)
      4. fitEllipse para circulo central (ROI derecho-central)
      5. Intersecciones geometricas → keypoints
      6. fill_via_homography para puntos faltantes con ≥4 detectados
    """

    # ── MASCARA BLANCA (sin cesped) ─────────────────────────────────────────

    def _white_mask(self, frame):
        """
        Detecta pixeles de lineas blancas con umbral fijo en espacio LAB.
        NO depende del cesped: evita que la mascara de cesped incorrecta
        eleve el umbral adaptativo y oculte las lineas del propio campo.

        ROI geometrico fijo:
          - top 27%: excluye cielo, fondo, arboles
          - left 7%: excluye borde extremo de gradas
        """
        fh, fw = frame.shape[:2]

        # LAB white: L alto, a y b cerca de neutro (128 en escala OpenCV 0-255)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2Lab)
        white = cv2.inRange(lab,
                            np.array([158, 108, 108], np.uint8),
                            np.array([255, 150, 150], np.uint8))

        # Complemento HSV: V alto, S bajo (captura lineas menos brillantes)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        white_hsv = cv2.inRange(hsv, (0, 0, 158), (180, 58, 255))
        white = cv2.bitwise_or(white, white_hsv)

        # ROI: excluir cielo/fondo (top 27%) y gradas extrema-izquierda
        white[: int(fh * 0.27), :] = 0
        white[:, : int(fw * 0.07)] = 0

        # Morfologia: eliminar puntos aislados, conectar trazos cercanos
        k_op = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k_cl = cv2.getStructuringElement(cv2.MORPH_RECT,    (7, 2))
        white = cv2.morphologyEx(white, cv2.MORPH_OPEN,  k_op, iterations=1)
        white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, k_cl, iterations=1)

        return white, hsv

    # ── CESPED ADYACENTE ─────────────────────────────────────────────────────

    @staticmethod
    def _green_frac(hsv, y, x0, x1, fh):
        """Fraccion de pixels de cesped en franja horizontal (y, x0:x1)."""
        y  = int(np.clip(y, 0, fh - 1))
        x0 = max(0, int(x0)); x1 = min(hsv.shape[1], int(x1))
        if x1 <= x0:
            return 0.0
        strip = hsv[y: min(y + 6, fh), x0: x1]
        if strip.size == 0:
            return 0.0
        green = cv2.inRange(strip, (26, 20, 35), (94, 255, 225))
        return float(green.mean()) / 255.0

    # ── HOUGH ────────────────────────────────────────────────────────────────

    def _hough_segments(self, white_mask):
        fw      = white_mask.shape[1]
        min_len = max(50, fw // 28)
        segs    = cv2.HoughLinesP(
            white_mask, rho=1, theta=np.pi / 360,
            threshold=38, minLineLength=min_len, maxLineGap=22,
        )
        return (segs.reshape(-1, 4).astype(np.float32)
                if segs is not None else np.empty((0, 4), dtype=np.float32))

    # ── CLUSTERING ──────────────────────────────────────────────────────────

    def _fit_abc(self, pts_list):
        """Ajusta linea (a,b,c) a lista de puntos. None si falla."""
        pts = np.asarray(pts_list, dtype=np.float32)
        if len(pts) < 4:
            return None
        abc = _ransac_line(pts, n_iter=200, tol=5.0)
        if abc:
            return abc
        # Fallback SVD
        m  = pts.mean(0)
        _, _, vt = np.linalg.svd(pts - m, full_matrices=False)
        d  = vt[0]
        a, b = -d[1], d[0]
        c  = -(a * m[0] + b * m[1])
        n  = np.hypot(a, b)
        return (a/n, b/n, c/n) if n > 1e-9 else None

    def _cluster_segs(self, segs, coord_vals, bw):
        """
        Agrupa segmentos por proximidad en coord_vals (1D) usando ventana bw.
        Pondera por longitud del segmento.
        Devuelve lista de (abc, media_coord_ponderada, longitud_total) ordenada.
        """
        if not len(segs):
            return []
        lengths = np.hypot(segs[:,2]-segs[:,0], segs[:,3]-segs[:,1])
        order   = np.argsort(coord_vals)
        used    = np.zeros(len(coord_vals), bool)
        out     = []
        for i in order:
            if used[i]: continue
            close = (np.abs(coord_vals - coord_vals[i]) <= bw) & ~used
            used[close] = True
            idxs = np.where(close)[0]
            w    = lengths[idxs]
            if w.sum() < 10: continue
            pts  = []
            for j in idxs:
                x1, y1, x2, y2 = segs[j]
                pts += [(x1, y1), (x2, y2)]
            abc = self._fit_abc(pts)
            if abc is None: continue
            wm  = float((coord_vals[idxs] * w).sum() / w.sum())
            out.append((abc, wm, float(w.sum())))
        return sorted(out, key=lambda c: c[1])

    def _lines_from_hough(self, segs, hsv, fw, fh):
        """
        Clasifica segmentos Hough en lineas del campo usando:
          1. Angulo: < 22° horizontal, > 58° empinada
          2. Posicion x/y del punto medio
          3. Validacion de cesped adyacente — discrimina lineas de fondo/gradas:
               horizontales: verde debajo (far touchline) o encima (near/penalty)
               empinadas:    verde a izquierda o derecha

        Priors espaciales para vista VEO izquierda:
          top_h  (far touchline):  y < fh*0.47, verde debajo
          bot_h  (near touchline): y > fh*0.55
          area_top/bot:            fh*0.27 < y < fh*0.72
          goal_v:   x < fw*0.30
          area_v:   fw*0.10 < x < fw*0.58
          center_v: x > fw*0.55
        """
        empty = {k: None for k in ['top_h', 'bot_h', 'area_top', 'area_bot',
                                    'goal_v', 'area_v', 'center_v']}
        if not len(segs):
            return empty

        dx    = segs[:,2] - segs[:,0]
        dy    = segs[:,3] - segs[:,1]
        mid_x = (segs[:,0] + segs[:,2]) / 2
        mid_y = (segs[:,1] + segs[:,3]) / 2
        ang   = np.degrees(np.arctan2(np.abs(dy), np.abs(dx) + 1e-6))

        # ── Horizontales (touchlines + lados horizontales del area) ──────
        h_bool = ang < 22
        h_segs = segs[h_bool]
        h_my   = mid_y[h_bool]
        h_mx   = mid_x[h_bool]

        valid_h = []
        for i in range(len(h_segs)):
            y, x = h_my[i], h_mx[i]
            g_below = self._green_frac(hsv, y + 15, x - 80, x + 80, fh)
            g_above = self._green_frac(hsv, y - 20, x - 80, x + 80, fh)
            if g_below > 0.28 or g_above > 0.28:
                valid_h.append(i)

        h_bw = max(20, int(fh * 0.04))
        h_c  = self._cluster_segs(h_segs[valid_h], h_my[valid_h], h_bw)

        top_h = bot_h = area_top = area_bot = None
        if h_c:
            top_cands = [(a, ym, l) for a, ym, l in h_c if ym < fh * 0.47]
            bot_cands = [(a, ym, l) for a, ym, l in h_c if ym > fh * 0.55]
            if top_cands:
                top_h = top_cands[0][0]
            if bot_cands:
                bot_h = bot_cands[-1][0]
            inner = [c for c in h_c
                     if fh * 0.27 < c[1] < fh * 0.72
                     and (top_h is None or c[0] is not top_h)
                     and (bot_h is None or c[0] is not bot_h)]
            if len(inner) >= 2:
                area_top = inner[0][0]
                area_bot = inner[-1][0]
            elif len(inner) == 1:
                if inner[0][1] < fh * 0.48:
                    area_top = inner[0][0]
                else:
                    area_bot = inner[0][0]

        # ── Empinadas (goal, area_v, center) ─────────────────────────────
        sv_bool = ang > 58
        sv_segs = segs[sv_bool]
        sv_mx   = mid_x[sv_bool]
        sv_my   = mid_y[sv_bool]

        valid_sv = []
        for i in range(len(sv_segs)):
            y, x = sv_my[i], sv_mx[i]
            g_r = self._green_frac(hsv, y, x +  8, x + 60, fh)
            g_l = self._green_frac(hsv, y, x - 60, x -  8, fh)
            if g_r > 0.20 or g_l > 0.20:
                valid_sv.append(i)

        sv_bw = max(70, int(fw * 0.07))
        sv_c  = self._cluster_segs(sv_segs[valid_sv], sv_mx[valid_sv], sv_bw)
        sv_c  = [(a, x, l) for a, x, l in sv_c if -fw * 0.08 <= x <= fw * 1.08]

        goal_v = area_v = center_v = None
        left_c   = [(a, x, l) for a, x, l in sv_c if x <  fw * 0.30]
        right_c  = [(a, x, l) for a, x, l in sv_c if x >  fw * 0.55]
        mid_c_sv = [(a, x, l) for a, x, l in sv_c
                    if fw * 0.10 <= x <= fw * 0.58]

        if left_c:
            goal_v = left_c[0][0]
        if right_c:
            center_v = right_c[-1][0]
        if mid_c_sv:
            area_v = mid_c_sv[0][0]
        elif len(sv_c) >= 2 and goal_v is not None:
            rest = sorted([c for c in sv_c if c[0] is not goal_v],
                          key=lambda c: c[1])
            if rest and rest[0][1] < fw * 0.58:
                area_v = rest[0][0]

        return {'top_h': top_h, 'bot_h': bot_h,
                'area_top': area_top, 'area_bot': area_bot,
                'goal_v': goal_v, 'area_v': area_v, 'center_v': center_v}

    # ── CIRCULO CENTRAL ──────────────────────────────────────────────────────

    def _detect_circle(self, white, fw, fh):
        """
        Detecta el circulo central via fitEllipse sobre contornos.
        Para camara LEFT/TOP que cubre la mitad izquierda: el circulo esta
        en el extremo derecho de la imagen (x ≈ 50 m → x > 0.4*fw).
        Devuelve (cx, cy, rx, ry) o None.
        """
        x0 = int(fw * 0.40)
        y0 = int(fh * 0.05)
        y1 = int(fh * 0.72)
        roi = white[y0:y1, x0:fw]

        r_min = max(20, int(min(fw, fh) * 0.03))
        r_max = int(min(fw, fh) * 0.32)

        contours, _ = cv2.findContours(roi, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        best_ell, best_score = None, -1

        for cnt in contours:
            if len(cnt) < 25: continue
            try:
                ell = cv2.fitEllipse(cnt)
            except cv2.error:
                continue
            rx_e  = ell[1][0] / 2
            ry_e  = ell[1][1] / 2
            r_avg = (rx_e + ry_e) / 2
            if not (r_min <= r_avg <= r_max): continue
            ratio = max(rx_e, ry_e) / (min(rx_e, ry_e) + 1e-6)
            if ratio > 6.0: continue
            score = len(cnt) / (ratio + 0.3)
            if score > best_score:
                best_score = score
                best_ell   = (ell, x0, y0)

        if best_ell is None:
            return None
        ell, ox, oy = best_ell
        cx = int(ell[0][0]) + ox
        cy = int(ell[0][1]) + oy
        rx = int(ell[1][0] / 2)
        ry = int(ell[1][1] / 2)
        return cx, cy, rx, ry

    # ── DETECCION PRINCIPAL ──────────────────────────────────────────────────

    def detect(self, frame, selected, verbose=True):
        fh, fw = frame.shape[:2]
        mark_ids = {s[0] for s in selected}

        # 1. Mascara blanca sin segmentacion de cesped
        white, hsv = self._white_mask(frame)

        # 2. Segmentos Hough + clasificacion con validacion de cesped
        segs  = self._hough_segments(white)
        ldict = self._lines_from_hough(segs, hsv, fw, fh)

        # 3. Circulo central
        circle_info = self._detect_circle(white, fw, fh)

        # 4. Keypoints por interseccion
        detected = {}

        if circle_info:
            cx, cy, rx, ry = circle_info
            if  7 in mark_ids: detected[7]  = (cx,      cy     )
            if  8 in mark_ids: detected[8]  = (cx,      cy - ry)
            if  9 in mark_ids: detected[9]  = (cx,      cy + ry)
            if 10 in mark_ids: detected[10] = (cx - rx, cy     )
            if 11 in mark_ids: detected[11] = (cx + rx, cy     )

        def s(abc): return _abc_to_seg(abc, fw, fh) if abc else None

        def add(la, lb, n):
            if n not in mark_ids or n in detected: return
            p = _intersect(s(la), s(lb))
            if _pt_ok(p, fw, fh): detected[n] = p

        top_h    = ldict['top_h'];    bot_h    = ldict['bot_h']
        area_top = ldict['area_top']; area_bot = ldict['area_bot']
        goal_v   = ldict['goal_v'];   area_v   = ldict['area_v']
        center_v = ldict['center_v']

        add(goal_v,   top_h,    1)
        add(goal_v,   bot_h,    2)
        add(center_v, top_h,    3)
        add(center_v, bot_h,    4)
        add(center_v, top_h,    5)
        add(center_v, bot_h,    6)
        add(area_v,   area_top, 12)
        add(area_v,   area_bot, 13)
        add(goal_v,   area_top, 14)
        add(goal_v,   area_bot, 15)
        add(area_v,   top_h,   16)
        add(area_v,   bot_h,   17)
        add(goal_v,   top_h,   18)
        add(goal_v,   bot_h,   19)

        # 5. Estimar puntos faltantes via homografia provisional (≥4 detectados)
        geo_ids  = set(detected.keys())
        detected, h_est_ids = self._fill_via_homography(detected, selected, fw, fh)

        if verbose:
            n_geo  = len(geo_ids)
            n_h    = len(h_est_ids)
            found  = sorted(detected.keys())
            missed = sorted(i for i in mark_ids if i not in detected)
            print(f"\n  [OpenCV-V3] {n_geo} geom + {n_h} H-estim = "
                  f"{len(detected)}/{len(selected)} marcas detectadas")
            if found:  print(f"    Keypoints: {found}")
            if missed: print(f"    No detectados: {missed}")

        segs_out = {nm: s(ldict[nm]) for nm in ldict}
        info = {
            'line_mask':   white,
            'grass_mask':  white,
            'segs':        segs_out,
            'circle_info': circle_info,
            'detector':    'opencv',
            'h_est_ids':   h_est_ids,
        }
        return detected, info

    # ── ESTIMACION POR HOMOGRAFIA ────────────────────────────────────────────

    def _fill_via_homography(self, detected, selected, fw, fh):
        """
        Con los puntos ya detectados geometricamente calcula una homografia
        provisional H (campo→imagen) via RANSAC y la usa para proyectar
        los puntos que siguen sin detectar.

        Solo se aplica si:
          - Hay ≥4 puntos geometricos.
          - El error de reproyeccion medio es < 50 px (H fiable).

        Devuelve (detected_ampliado, set_ids_estimados_por_H).
        """
        catalog = {s[0]: s[3] for s in selected}   # n → (xm, ym) metros
        pairs   = [(n, pt) for n, pt in detected.items() if n in catalog]
        if len(pairs) < 4:
            return detected, set()

        fp = np.array([[catalog[n][0], catalog[n][1]]
                        for n, _ in pairs], dtype=np.float32)
        ip = np.array([[pt[0], pt[1]]
                        for _, pt in pairs], dtype=np.float32)

        try:
            H, mask = cv2.findHomography(fp, ip, cv2.RANSAC, 8.0)
        except Exception:
            return detected, set()
        if H is None:
            return detected, set()

        # Verificar calidad: reproyeccion media < 50 px
        reproj = cv2.perspectiveTransform(fp.reshape(-1, 1, 2), H).reshape(-1, 2)
        err    = float(np.linalg.norm(reproj - ip, axis=1).mean())
        if err > 50.0:
            return detected, set()

        new_det   = dict(detected)
        estimated = set()
        for n, _, _, (xm, ym) in selected:
            if n in detected:
                continue
            p   = cv2.perspectiveTransform(
                      np.array([[[float(xm), float(ym)]]], np.float32), H)
            px  = int(round(float(p[0, 0, 0])))
            py  = int(round(float(p[0, 0, 1])))
            if _pt_ok((px, py), fw, fh, margin=400):
                new_det[n] = (px, py)
                estimated.add(n)

        return new_det, estimated


# =============================================================================
#  VISUALIZACION DE DEBUG
# =============================================================================

def draw_debug(frame: np.ndarray, info: dict, detected: dict,
               selected: list) -> np.ndarray:
    dbg = frame.copy()

    if info.get('detector') == 'soccernet' and info.get('mask') is not None:
        # Colorear mascara semantica con transparencia
        mask = info['mask']
        rng  = np.random.default_rng(42)
        lut  = (rng.random((len(SN_CLASSES), 3)) * 200 + 30).astype(np.uint8)
        lut[0] = [0, 0, 0]
        colored = lut[mask]
        dbg = cv2.addWeighted(dbg, 0.55, colored, 0.45, 0)

        for cls_name, seg in info.get('segs', {}).items():
            if seg is None: continue
            cv2.line(dbg, (int(seg[0]), int(seg[1])), (int(seg[2]), int(seg[3])),
                     (0, 255, 180), 2, cv2.LINE_AA)

    elif info.get('detector') == 'opencv':
        # Mascara de lineas blancas detectadas
        lm = info.get('line_mask')
        if lm is not None:
            overlay = np.zeros_like(dbg)
            overlay[:,:,1] = lm  # verde
            dbg = cv2.addWeighted(dbg, 0.75, overlay, 0.35, 0)
        # Lineas detectadas con colores por tipo
        colors = {
            'top_h':    (0, 200, 255),   # amarillo-azul: touchline lejana
            'bot_h':    (0, 200, 255),   # amarillo-azul: touchline cercana
            'area_top': (0, 255, 180),   # verde-cyan: linea horizontal area
            'area_bot': (0, 255, 180),
            'goal_v':   (80,  80, 255),  # rojo: linea de gol
            'area_v':   (180, 255,  0),  # verde-amarillo: lateral area
            'center_v': (255, 200,  0),  # cyan-amarillo: linea central
        }
        for name, seg in info.get('segs', {}).items():
            if seg is None: continue
            col = colors.get(name, (200,200,200))
            cv2.line(dbg,(int(seg[0]),int(seg[1])),(int(seg[2]),int(seg[3])),col,2,cv2.LINE_AA)
            # Etiqueta
            mx, my = int((seg[0]+seg[2])/2), int((seg[1]+seg[3])/2)
            cv2.putText(dbg, name, (mx+4, my-4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)

    ci = info.get('circle_info')
    if ci:
        cx, cy, rx, ry = ci
        cv2.ellipse(dbg, (cx, cy), (rx, ry), 0, 0, 360, (0, 255, 255), 2)
        cv2.circle(dbg, (cx, cy), 5, (0, 255, 255), -1)

    catalog = {s[0]: s for s in selected}
    for n, pt in detected.items():
        cv2.circle(dbg, pt, 8, (0, 220, 255), -1, cv2.LINE_AA)
        cv2.circle(dbg, pt, 10, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(dbg, str(n), (pt[0]+8, pt[1]-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1)

    return dbg


# =============================================================================
#  INTERFAZ DE USUARIO
# =============================================================================

_AUTO_COL   = (0, 220, 255)    # cyan  — deteccion geometrica
_H_EST_COL  = (0, 180, 255)    # naranja-amarillo — estimado por homografia
_MANUAL_COL = (160, 160, 160)  # gris  — manual


def draw_ui_auto(canvas, drag_pts, selected, selected_idx,
                 auto_ids, h_est_ids, show_hints, pad=0):
    pts_t = [(p[0]+pad, p[1]+pad) for p in drag_pts]
    for i in range(len(pts_t)):
        for j in range(i+1, len(pts_t)):
            xi, yi = selected[i][3]; xj, yj = selected[j][3]
            if ((xi-xj)**2 + (yi-yj)**2)**0.5 < 20:
                cv2.line(canvas, pts_t[i], pts_t[j], (140,140,140), 1, cv2.LINE_AA)

    for i, pt in enumerate(pts_t):
        col   = base._COLORS[i % len(base._COLORS)]
        n_cat = selected[i][0]
        r     = 15 if i == selected_idx else 9
        if n_cat in h_est_ids:
            ring, tag = _H_EST_COL, "H"
        elif n_cat in auto_ids:
            ring, tag = _AUTO_COL,  "A"
        else:
            ring, tag = _MANUAL_COL, "M"
        cv2.circle(canvas, pt, r+5, ring, 2, cv2.LINE_AA)
        cv2.circle(canvas, pt, r,   (0,0,0), 2, cv2.LINE_AA)
        cv2.circle(canvas, pt, r,   col,     1, cv2.LINE_AA)
        cv2.circle(canvas, pt, 5,   col,    -1, cv2.LINE_AA)
        lbl = f"[{tag}]{n_cat}:{selected[i][1]}"
        tx, ty = pt[0]+10, pt[1]-8
        cv2.putText(canvas, lbl, (tx+1,ty+1), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0,0,0), 2)
        cv2.putText(canvas, lbl, (tx,  ty  ), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col,     1)
        if show_hints and n_cat not in auto_ids and n_cat not in h_est_ids:
            cv2.putText(canvas, "posicionar", (tx, ty+14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.30, _MANUAL_COL, 1)


def draw_hud_auto(display, n_pts, sel_idx, selected, alpha,
                  show_field, show_grid, dirty, zoom,
                  auto_ids, h_est_ids, detector_name):
    base.draw_hud(display, n_pts, sel_idx, selected,
                  alpha, show_field, show_grid, dirty, zoom)
    na  = len(auto_ids)
    nh  = len(h_est_ids)
    nm  = n_pts - na - nh
    msg = (f"[{detector_name}] A={na} H={nh} M={nm} | "
           f"T=re-detectar  C=hints  D=debug")
    h = display.shape[0]
    cv2.putText(display, msg, (9,h-28+1), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0,0,0), 2)
    cv2.putText(display, msg, (8,h-28  ), cv2.FONT_HERSHEY_SIMPLEX, 0.34, _AUTO_COL, 1)


# =============================================================================
#  BUCLE PRINCIPAL
# =============================================================================

def run_auto(half, frame_idx, alpha_init, selected,
             image_path=None, homography_output_path=None,
             field_l=None, field_w=None,
             detector=None):

    field_l = field_l or base.FIELD_LENGTH
    field_w = field_w or base.FIELD_WIDTH

    # Cargar frame
    if image_path:
        ext = os.path.splitext(image_path)[1].lower()
        if ext in ('.png', '.jpg', '.jpeg', '.bmp', '.webp'):
            frame = cv2.imread(image_path)
            if frame is None:
                raise ValueError(f"No se pudo cargar: {image_path}")
        elif ext == '.npy':
            frame = np.load(image_path)
            if frame.ndim == 2:   frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            elif frame.shape[2]==4: frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        elif ext in ('.mp4', '.avi', '.mov'):
            cap = cv2.VideoCapture(image_path)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(frame_idx, max(total - 1, 0)))
            ret, frame = cap.read()
            cap.release()
            if not ret:
                raise ValueError(f"No se pudo leer el frame {frame_idx} de: {image_path}")
            if frame.shape[0] >= frame.shape[1] * 0.9:
                mid = frame.shape[0] // 2
                frame = frame[:mid] if half == "top" else frame[mid:]
            cam = 'left' if half == 'top' else 'right'
            frame = base.preprocess_half(frame, cam=cam)
            print(f"  Vídeo → mitad '{half}' + corrección elástica/undistort aplicada (cam='{cam}')")
        else:
            raise ValueError(f"Formato no soportado: {ext}")
        print(f"\nImagen cargada: {image_path}")
    else:
        print(f"\nCargando frame {frame_idx}...")
        frame = base.get_frame_half(frame_idx, half)
        cam = 'left' if half == 'top' else 'right'
        frame = base.preprocess_half(frame, cam=cam)
        print(f"  Corrección elástica/undistort aplicada (cam='{cam}')")

    fh, fw = frame.shape[:2]
    print(f"  Resolucion: {fw}x{fh}")

    if detector is None:
        detector = OpenCVDetector()

    detector_name = ('SoccerNet' if isinstance(detector, SoccerNetDetector)
                     else 'OpenCV')

    # Auto-deteccion inicial
    print(f"\n  Detectando marcas ({detector_name})...")
    detected, det_info = detector.detect(frame, selected)
    auto_ids  = set(detected.keys()) - det_info.get('h_est_ids', set())
    h_est_ids = det_info.get('h_est_ids', set())

    # Fallback a OpenCV si SoccerNet no detecta suficientes marcas.
    # Reemplazamos `detector` para que los sucesivos T tampoco llamen a SoccerNet.
    _MIN_SOCCERNET_MARKS = 2
    if isinstance(detector, SoccerNetDetector) and len(auto_ids) < _MIN_SOCCERNET_MARKS:
        print(f"  [Fallback] SoccerNet detectó solo {len(auto_ids)} marcas → usando OpenCV.")
        detector      = OpenCVDetector()   # sustituye para T-key tambien
        detected, det_info = detector.detect(frame, selected)
        auto_ids      = set(detected.keys()) - det_info.get('h_est_ids', set())
        h_est_ids     = det_info.get('h_est_ids', set())
        detector_name = 'OpenCV'

    # Posiciones iniciales
    init_rough = base.get_initial_drag_points(selected, half, fw, fh,
                                              h_path_override=homography_output_path)
    init_pts = []
    for i, (n, *_) in enumerate(selected):
        if n in detected:
            px, py = detected[n]
            init_pts.append([int(np.clip(px, -300, fw+300)),
                              int(np.clip(py, -300, fh+300))])
        else:
            init_pts.append(init_rough[i])

    field_png = base.draw_full_field_png()
    state = base.state
    state.update({
        "points":   [list(p) for p in init_pts],
        "init_pts": [list(p) for p in init_pts],
        "alpha":    alpha_init,
        "dirty":    False,
    })

    MAX_W, MAX_H = 1280, 700
    dscale = min(1.0, MAX_W/fw, MAX_H/fh)
    dw, dh = int(fw*dscale), int(fh*dscale)
    state.update({"dscale": dscale, "zoom": 1.0,
                  "pan_x": float(base.PAD), "pan_y": float(base.PAD)})

    WIN = f"Homografia Auto ({detector_name})"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, dw, dh)
    cv2.moveWindow(WIN, 20, 20)
    cv2.setMouseCallback(WIN, base.mouse_cb)

    show_hints = True
    PAD = base.PAD
    pc_h, pc_w = fh+2*PAD, fw+2*PAD

    n_geo = len(auto_ids)
    n_h   = len(h_est_ids)
    n_man = len(selected) - n_geo - n_h
    print(f"  {len(selected)} pts  ({n_geo} geom | {n_h} H-estim | {n_man} manual)")
    print("  [A]=geom  [H]=H-estim  [M]=manual  T=re-detectar  C=hints  D=debug  S=guardar  Q=salir\n")

    def _vp(padded):
        z = state["zoom"]
        vw, vh = int(round(dw/(dscale*z))), int(round(dh/(dscale*z)))
        x0, y0 = int(state["pan_x"]), int(state["pan_y"])
        crop = np.zeros((vh, vw, 3), np.uint8)
        sx0, sy0 = max(0,x0), max(0,y0)
        sx1, sy1 = min(pc_w,x0+vw), min(pc_h,y0+vh)
        if sx1>sx0 and sy1>sy0:
            dx, dy = sx0-x0, sy0-y0
            crop[dy:dy+sy1-sy0, dx:dx+sx1-sx0] = padded[sy0:sy1, sx0:sx1]
        return cv2.resize(crop, (dw,dh), interpolation=cv2.INTER_LINEAR)

    while True:
        canvas = frame.copy()
        if state["show_field"]:
            w = base.compute_overlay(field_png, state["points"], selected, fh, fw)
            canvas = base.blend_overlay(canvas, w, state["alpha"])
        if state["show_grid"]:
            base.draw_grid(canvas, state["points"], selected)

        padded = np.zeros((pc_h, pc_w, 3), np.uint8)
        padded[PAD:PAD+fh, PAD:PAD+fw] = canvas
        draw_ui_auto(padded, state["points"], selected, state["selected"],
                     auto_ids, h_est_ids, show_hints, pad=PAD)

        display = _vp(padded)
        draw_hud_auto(display, len(selected), state["selected"], selected,
                      state["alpha"], state["show_field"], state["show_grid"],
                      state["dirty"], state["zoom"], auto_ids, h_est_ids, detector_name)

        cv2.imshow(WIN, display)
        key_full = cv2.waitKey(16)
        key = key_full & 0xFF

        if key in (27, ord('q')):
            break
        elif key == ord('s'):
            ok = base.save_homography(state["points"], selected, half,
                                      output_path=homography_output_path)
            if ok: state["dirty"] = False
        elif key == ord('r'):
            state["points"] = [list(p) for p in state["init_pts"]]
            state["dirty"]  = False
            print("  Reiniciado.")
        elif key == ord('t'):
            print(f"\n  Re-detectando ({detector_name})...")
            detected, det_info = detector.detect(frame, selected)
            h_est_ids = det_info.get('h_est_ids', set())
            auto_ids  = set(detected.keys()) - h_est_ids
            for i, (n, *_) in enumerate(selected):
                if n in detected:
                    px, py = detected[n]
                    state["points"][i] = [int(np.clip(px,-300,fw+300)),
                                          int(np.clip(py,-300,fh+300))]
            state["dirty"] = True
        elif key == ord('c'):
            show_hints = not show_hints
        elif key == ord('d'):
            dbg = draw_debug(frame, det_info, detected, selected)
            path = "auto_detection_debug.png"
            cv2.imwrite(path, dbg)
            print(f"  Debug guardado: {os.path.abspath(path)}")
        elif key == ord('a'): state["alpha"] = min(1.0, state["alpha"]+0.05)
        elif key == ord('z'): state["alpha"] = max(0.0, state["alpha"]-0.05)
        elif key == ord('f'): state["show_field"] = not state["show_field"]
        elif key == ord('g'): state["show_grid"]  = not state["show_grid"]
        else: base.handle_key(key_full, key, len(selected))

    cv2.destroyAllWindows()
    return state["points"], auto_ids | h_est_ids


# =============================================================================
#  DESCARGA DEL MODELO
# =============================================================================

def download_model(dest_dir: str = "."):
    """Descarga el modelo SoccerNet + mean/std via gdown."""
    try:
        import gdown
    except ImportError:
        print("Instala gdown primero:  pip install gdown")
        sys.exit(1)

    os.makedirs(dest_dir, exist_ok=True)

    files = {
        "soccer_pitch_segmentation.pth":
            "https://drive.google.com/uc?id=1dbN7LdMV03BR1Eda8n7iKNIyYp9r07sM",
    }
    for fname, url in files.items():
        out = os.path.join(dest_dir, fname)
        if os.path.exists(out):
            print(f"  Ya existe: {out}")
            continue
        print(f"  Descargando {fname}...")
        gdown.download(url, out, quiet=False)

    print(f"\nModelo en: {os.path.abspath(dest_dir)}")
    print("Usa: --model", os.path.join(dest_dir, "soccer_pitch_segmentation.pth"))


# =============================================================================
#  MAIN
# =============================================================================

def main():
    p = argparse.ArgumentParser(
        description="Calibracion interactiva con auto-deteccion de marcas del campo")
    p.add_argument("--imagen",         type=str,   default=None)
    p.add_argument("imagen_legacy",    nargs="?",  default=None)
    p.add_argument("--half",           choices=["top","bottom"], default=None)
    p.add_argument("--frame",          type=int,   default=3000)
    p.add_argument("--alpha",          type=float, default=0.45)
    p.add_argument("--longitud",       type=float, default=None)
    p.add_argument("--anchura",        type=float, default=None)
    p.add_argument("--model",          type=str,   default=None,
                   help="Ruta al archivo .pth del modelo SoccerNet")
    p.add_argument("--mean",           type=str,   default=None,
                   help="Ruta a mean.npy (opcional, usa ImageNet si no se da)")
    p.add_argument("--std",            type=str,   default=None,
                   help="Ruta a std.npy (opcional)")
    p.add_argument("--download_model", action="store_true",
                   help="Descargar modelo SoccerNet y salir")
    args = p.parse_args()

    if args.download_model:
        download_model()
        return

    image_path = args.imagen or args.imagen_legacy
    half = (args.half or
            (base.infer_half_from_image_path(image_path) if image_path else "top"))

    if (args.longitud is None) ^ (args.anchura is None):
        p.error("Indica --longitud y --anchura juntos.")

    if args.longitud is not None:
        base.FIELD_LENGTH = args.longitud
        base.FIELD_WIDTH  = args.anchura

    print("\nHOMOGRAFIA INTERACTIVA — AUTO-DETECCION")
    print(f"Imagen : {image_path or f'frame {args.frame}'}")
    print(f"Camara : {half.upper()}")

    if args.longitud is not None:
        print(f"Campo  : {base.FIELD_LENGTH} x {base.FIELD_WIDTH} m")
    else:
        base.ask_field_dimensions()

    # Elegir detector
    detector = None
    if args.model:
        if not _TORCH_OK:
            print("  AVISO: torch no instalado. Usando OpenCV.")
        else:
            try:
                detector = SoccerNetDetector(args.model, args.mean, args.std)
                print("  Usando detector: SoccerNet")
            except Exception as e:
                print(f"  AVISO: no se pudo cargar el modelo ({e}). Usando OpenCV.")
    if detector is None:
        detector = OpenCVDetector()
        print("  Usando detector: OpenCV (HoughLinesP + clustering)")

    selected = base.ask_visible_points(half)
    h_out    = base.output_homography_path(image_path, half)

    final_pts, auto_ids = run_auto(
        half=half, frame_idx=args.frame, alpha_init=args.alpha,
        selected=selected, image_path=image_path,
        homography_output_path=h_out,
        field_l=base.FIELD_LENGTH, field_w=base.FIELD_WIDTH,
        detector=detector,
    )

    print("\nPuntos finales:")
    for i, (pt, (n, short, _, (xm, ym))) in enumerate(zip(final_pts, selected)):
        tag = "[A]" if n in auto_ids else "[M]"
        print(f"  {i+1:>2}. {tag} {n:>2}:{short:<20} "
              f"pixel ({pt[0]:5d},{pt[1]:4d}) -> ({xm:.1f},{ym:.2f}) m")

    if base.state["dirty"]:
        print("\n  Aviso: cambios sin guardar.")


if __name__ == "__main__":
    main()
