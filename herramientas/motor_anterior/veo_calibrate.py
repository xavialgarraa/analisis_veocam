"""
veo_calibrate.py
================
Calibrador de homografia para el panoramico VEO 2048x2048.

INPUT:  video VEO con dos camaras cilindricas apiladas (cada una 2048x1024)
OUTPUT: data/homography/H_veo_top.npy  y  H_veo_bottom.npy
        H mapea pixel perspectiva-corregida -> metros en el campo

FLUJO:
  1. Lee el frame indicado y parte en mitad top / bottom
  2. Aplica remap cilindrico->perspectiva (F_OUT=400, FOV ~130 deg)
     Con F_OUT=400 TODAS las esquinas del campo caben en 1280x720
  3. Proyecta las esquinas VEO conocidas al espacio perspectiva
  4. Usuario clicka puntos adicionales sobre la imagen perspectiva
  5. cv2.findHomography (RANSAC) -> H en espacio perspectiva
  6. Guarda H

Uso:
    python veo_calibrate.py                          # ambas camaras, frame 3000
    python veo_calibrate.py --frame 5000 --half top
    python veo_calibrate.py --frame 3000 --half bottom
"""

import argparse
import subprocess
import sys
import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

# ─── VIDEO ───────────────────────────────────────────────────────────────────
VIDEO_PATH = "data/videos/veo_panoramico.mp4"

# ─── CAMPO ───────────────────────────────────────────────────────────────────
FIELD_LENGTH = 95.4    # metros
FIELD_WIDTH  = 64.6

# ─── CORRECCION CILINDRICA -> PERSPECTIVA ────────────────────────────────────
# El VEO ya corrigio el fisheye interno. Su output ES proyeccion cilindrica:
#   - lineas verticales rectas
#   - lineas horizontales curvan en los bordes
# La correccion correcta es el remap cilindrico->perspectiva, NO cv2.undistort.
#
# Por que F_OUT=800:
#   cl esta a theta=-52 deg (pixel x=59). Con F_OUT=400 cl es visible pero
#   los bordes del frame piden angulos >55 deg que no existen en el cilindrico
#   -> esquinas negras enormes (>70% del frame, la "mariposa" que se veia).
#   Con F_OUT=800: cl queda fuera del frame (xp=-377) pero solo 14% de negro
#   en la esquina extrema izquierda donde no hay campo. Imagen limpia y natural.
#   cl se usa igual como ancla matematica pre-calculada (no necesita ser visible).

F_CYL   = 1067.0   # focal cilindrico (px). Estimado: (2048/2)/tan(44 deg) ≈ 1067
F_OUT   =  800.0   # focal perspectiva salida
PERSP_W = 1280
PERSP_H =  720
_CX_IN  = 1024.0   # cx imagen cilindrica (2048/2)
_CY_IN  =  512.0   # cy imagen cilindrica (1024/2)
_CX_OUT = PERSP_W / 2.0   # = 640
_CY_OUT = PERSP_H / 2.0   # = 360


def _build_remap():
    """
    Remap INVERSO para cv2.remap: por cada pixel (x,y) de la imagen perspectiva
    de salida, calcula el pixel (map_x, map_y) a leer de la imagen cilindrica.

    Formula:
        theta  = arctan((x_out - cx_out) / f_out)
        map_x  = f_cyl * theta + cx_in
        map_y  = (y_out - cy_out) * (f_cyl / f_out) / cos(theta) + cy_in
    """
    xs, ys = np.meshgrid(np.arange(PERSP_W, dtype=np.float32),
                          np.arange(PERSP_H, dtype=np.float32))
    theta  = np.arctan((xs - _CX_OUT) / F_OUT)
    map_x  = (F_CYL * theta + _CX_IN).astype(np.float32)
    map_y  = ((ys - _CY_OUT) * (F_CYL / F_OUT) / np.cos(theta) + _CY_IN).astype(np.float32)
    return map_x, map_y

_MAP_X, _MAP_Y = _build_remap()


def cyl_to_persp(x_cyl, y_cyl):
    """
    Mapeo DIRECTO (forward): pixel cilindrico -> pixel perspectiva corregida.

    Formula (inversa del remap):
        theta = (x_cyl - cx_in) / f_cyl
        xp    = f_out * tan(theta) + cx_out
        yp    = (y_cyl - cy_in) * cos(theta) * (f_out / f_cyl) + cy_out
    """
    theta = (float(x_cyl) - _CX_IN) / F_CYL
    xp = F_OUT * np.tan(theta) + _CX_OUT
    yp = (float(y_cyl) - _CY_IN) * np.cos(theta) * (F_OUT / F_CYL) + _CY_OUT
    return float(xp), float(yp)


# ─── ESQUINAS VEO ────────────────────────────────────────────────────────────
# Coordenadas normalizadas del frame apilado 2048x2048 extraidas del .veo
VEO_STACKED = {
    "cl": [0.0288, 0.3160],   # camara top (filas 0-1023)
    "fl": [0.5942, 0.2149],   # camara top
    "cr": [0.8121, 0.7539],   # camara bottom (filas 1024-2047)
    "fr": [0.3613, 0.7151],   # camara bottom
}

# Coordenadas mundo: (0,0)=esquina IZQ lejana, X->longitud, Y->anchura
# La camara esta FUERA de la banda inferior (cercana = Y=FIELD_WIDTH)
VEO_WORLD = {
    "cl": (0.0,          FIELD_WIDTH),   # izq cercana
    "fl": (0.0,          0.0),           # izq lejana
    "cr": (FIELD_LENGTH, FIELD_WIDTH),   # der cercana
    "fr": (FIELD_LENGTH, 0.0),           # der lejana
}


# ─── ESTADO GLOBAL (callback raton) ─────────────────────────────────────────
clicked_pts   = []
clicked_world = []
img_display   = None
puntos_config = []


# ─── UTILIDADES ──────────────────────────────────────────────────────────────

def get_frame_half(frame_idx, half):
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"No se encontro el video en: {os.path.abspath(VIDEO_PATH)}")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {VIDEO_PATH}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_idx >= total_frames:
        print(f"ADVERTENCIA: frame_idx {frame_idx} >= total_frames {total_frames}. Usando ultimo frame.")
        frame_idx = max(0, total_frames - 1)

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise ValueError(f"No se pudo leer frame {frame_idx} de {total_frames} disponibles.")
    mid = frame.shape[0] // 2
    return frame[:mid] if half == "top" else frame[mid:]


def veo_corners_persp(half):
    """
    Devuelve [(xp, yp, wx, wy), ...] de las esquinas VEO ya en espacio
    perspectiva corregida (coordenadas 0..PERSP_W, 0..PERSP_H).
    """
    STACKED = 2048
    result = []
    keys = ["cl", "fl"] if half == "top" else ["cr", "fr"]
    for k in keys:
        sx, sy_n = VEO_STACKED[k]
        px_cyl = sx * STACKED
        py_stacked = sy_n * STACKED
        py_cyl = py_stacked if half == "top" else py_stacked - STACKED / 2
        xp, yp = cyl_to_persp(px_cyl, py_cyl)
        wx, wy = VEO_WORLD[k]
        result.append((xp, yp, wx, wy))
    return result


# ─── CATALOGO DE PUNTOS DEL CAMPO ────────────────────────────────────────────

def build_catalogo():
    Lx, Ly = FIELD_LENGTH, FIELD_WIDTH
    CX, CY = Lx / 2, Ly / 2
    AP, AW = 16.5, 40.32
    A6, BW = 5.5, 18.32
    AY1 = (Ly - AW) / 2;  AY2 = AY1 + AW
    BY1 = (Ly - BW) / 2;  BY2 = BY1 + BW

    return [
        ("ESQ_IZQ_SUP",     f"Esquina IZQ sup  (0, 0)",                   (0.0,      0.0 )),
        ("ESQ_IZQ_INF",     f"Esquina IZQ inf  (0, {Ly})",                (0.0,      Ly  )),
        ("ESQ_DER_SUP",     f"Esquina DER sup  ({Lx}, 0)",                (Lx,       0.0 )),
        ("ESQ_DER_INF",     f"Esquina DER inf  ({Lx}, {Ly})",             (Lx,       Ly  )),
        ("LC_SUP",          f"Linea central sup ({CX:.1f}, 0)",            (CX,       0.0 )),
        ("LC_INF",          f"Linea central inf ({CX:.1f}, {Ly})",         (CX,       Ly  )),
        ("LC_CEN",          f"Centro del campo  ({CX:.1f}, {CY:.1f})",     (CX,       CY  )),
        ("ADG_IZQ_ESQ_SUP", f"Area gde IZQ esq sup ({AP}, {AY1:.1f})",    (AP,       AY1 )),
        ("ADG_IZQ_ESQ_INF", f"Area gde IZQ esq inf ({AP}, {AY2:.1f})",    (AP,       AY2 )),
        ("ADG_DER_ESQ_SUP", f"Area gde DER esq sup ({Lx-AP:.1f},{AY1:.1f})",(Lx-AP, AY1 )),
        ("ADG_DER_ESQ_INF", f"Area gde DER esq inf ({Lx-AP:.1f},{AY2:.1f})",(Lx-AP, AY2 )),
        ("ADG_IZQ_LG_SUP",  f"Area gde IZQ LG sup (0, {AY1:.1f})",        (0.0,     AY1 )),
        ("ADG_IZQ_LG_INF",  f"Area gde IZQ LG inf (0, {AY2:.1f})",        (0.0,     AY2 )),
        ("ADG_DER_LG_SUP",  f"Area gde DER LG sup ({Lx}, {AY1:.1f})",     (Lx,      AY1 )),
        ("ADG_DER_LG_INF",  f"Area gde DER LG inf ({Lx}, {AY2:.1f})",     (Lx,      AY2 )),
        ("AP6_IZQ_ESQ_SUP", f"Area pq IZQ esq sup ({A6}, {BY1:.1f})",     (A6,      BY1 )),
        ("AP6_IZQ_ESQ_INF", f"Area pq IZQ esq inf ({A6}, {BY2:.1f})",     (A6,      BY2 )),
        ("AP6_DER_ESQ_SUP", f"Area pq DER esq sup ({Lx-A6:.1f},{BY1:.1f})",(Lx-A6, BY1 )),
        ("AP6_DER_ESQ_INF", f"Area pq DER esq inf ({Lx-A6:.1f},{BY2:.1f})",(Lx-A6, BY2 )),
        ("PEN_IZQ",         f"Penalti IZQ ({AP+11:.1f}, {CY:.1f})",       (AP+11.0,      CY)),
        ("PEN_DER",         f"Penalti DER ({Lx-AP-11:.1f}, {CY:.1f})",    (Lx-AP-11.0,   CY)),
    ]


# Puntos recomendados (indices 1-based) segun la camara
# top  cubre X=0..47m  → puntos izquierdos + linea central
# bot  cubre X=47..95m → puntos derechos + linea central
RECOMENDADOS = {
    "top":    [1, 2, 5, 6, 7, 8, 9, 12, 13, 20],
    "bottom": [3, 4, 5, 6, 7, 10, 11, 14, 15, 21],
}


def save_field_diagram(catalogo, half, path):
    """Guarda PNG del campo con los puntos del catalogo numerados."""
    scale = 10
    ox, oy = 60, 40
    Lx, Ly = FIELD_LENGTH, FIELD_WIDTH
    W = int(Lx * scale) + ox * 2
    H = int(Ly * scale) + oy * 2 + 60

    img = np.zeros((H, W, 3), np.uint8)
    cv2.rectangle(img, (ox, oy), (ox+int(Lx*scale), oy+int(Ly*scale)), (0, 90, 0), -1)
    cv2.rectangle(img, (ox, oy), (ox+int(Lx*scale), oy+int(Ly*scale)), (255,255,255), 2)
    cx_f = ox + int(Lx/2*scale)
    cv2.line(img, (cx_f, oy), (cx_f, oy+int(Ly*scale)), (255,255,255), 1)
    cv2.circle(img, (ox+int(Lx/2*scale), oy+int(Ly/2*scale)), int(9.15*scale), (255,255,255), 1)

    color_z = (0, 180, 80) if half == "top" else (180, 80, 0)
    if half == "top":
        cv2.rectangle(img, (ox, oy), (cx_f, oy+int(Ly*scale)), color_z, 2)
        cv2.putText(img, "ZONA TOP", (ox+10, oy+22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_z, 1)
    else:
        cv2.rectangle(img, (cx_f, oy), (ox+int(Lx*scale), oy+int(Ly*scale)), color_z, 2)
        cv2.putText(img, "ZONA BOTTOM", (cx_f+10, oy+22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_z, 1)

    recom = RECOMENDADOS[half]
    for i, (_, _, (wx, wy)) in enumerate(catalogo, 1):
        px = ox + int(wx * scale)
        py = oy + int(wy * scale)
        rec = i in recom
        col = (0, 255, 100) if rec else (160, 160, 160)
        r = 6 if rec else 4
        cv2.circle(img, (px, py), r, col, -1)
        cv2.circle(img, (px, py), r+2, (255,255,255), 1)
        cv2.putText(img, str(i), (px+4, py-4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)

    y_leg = H - 50
    cv2.circle(img, (ox, y_leg), 6, (0, 255, 100), -1)
    cv2.putText(img, "RECOMENDADO", (ox+12, y_leg+4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,100), 1)
    cv2.circle(img, (ox, y_leg+22), 4, (160,160,160), -1)
    cv2.putText(img, "disponible", (ox+12, y_leg+26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160,160,160), 1)
    cv2.putText(img, f"Camara {half.upper()} — elige los VERDES", (ox, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,220,255), 1)
    cv2.imwrite(path, img)


# ─── CALLBACK RATON ──────────────────────────────────────────────────────────

def mouse_cb(event, x, y, flags, param):
    global clicked_pts, clicked_world, img_display, puntos_config
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    n = len(clicked_pts)
    if n >= len(puntos_config):
        return
    clicked_pts.append((x, y))
    p = puntos_config[n]
    clicked_world.append(p["coords"])
    cv2.circle(img_display, (x, y), 5, (0, 255, 0), -1)
    cv2.circle(img_display, (x, y), 8, (255, 255, 255), 2)
    cv2.putText(img_display, str(n+1), (x+8, y-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imshow("Calibracion VEO", img_display)
    print(f"  [{n+1}/{len(puntos_config)}] {p['nombre']}  pixel ({x},{y})")
    if n+1 < len(puntos_config):
        print(f"  -> Siguiente: {puntos_config[n+1]['nombre']}")


# ─── CALIBRACION DE UNA MITAD ────────────────────────────────────────────────

def calibrate_half(half, frame_idx):
    global clicked_pts, clicked_world, img_display, puntos_config

    print(f"\n{'='*60}")
    print(f"  Camara: {half.upper()}  |  Frame: {frame_idx}")
    print(f"{'='*60}")

    # 1. Leer frame cilindrico y corregir a perspectiva
    img_cyl  = get_frame_half(frame_idx, half)
    img      = cv2.remap(img_cyl, _MAP_X, _MAP_Y, cv2.INTER_LINEAR)

    # 2. Esquinas VEO ya en espacio perspectiva
    veo_pts  = veo_corners_persp(half)
    pre_img  = [(xp, yp) for xp, yp, _, _ in veo_pts]
    pre_world= [(wx, wy) for _, _, wx, wy in veo_pts]
    keys     = ["cl", "fl"] if half == "top" else ["cr", "fr"]

    # 3. Dibujar esquinas sobre imagen perspectiva
    vis = img.copy()
    for (xp, yp), k in zip(pre_img, keys):
        wx, wy = VEO_WORLD[k]
        xi, yi = int(round(xp)), int(round(yp))
        cv2.circle(vis, (xi, yi), 7, (0, 140, 255), -1)
        cv2.circle(vis, (xi, yi), 10, (255, 255, 255), 2)
        cv2.putText(vis, f"{k}({wx:.0f},{wy:.0f}m)",
                    (xi+8, yi-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

    os.makedirs("data/frames", exist_ok=True)
    cam_png = os.path.abspath(f"data/frames/veo_persp_{half}.png")
    cv2.imwrite(cam_png, vis)

    # 4. Diagrama del campo
    catalogo   = build_catalogo()
    diag_png   = os.path.abspath(f"data/frames/veo_diagram_{half}.png")
    save_field_diagram(catalogo, half, diag_png)

    # Abrir ambas imagenes con el visor del sistema
    for p in [cam_png, diag_png]:
        try: subprocess.Popen(["explorer", p])
        except Exception: pass

    print(f"\n  [IMAGEN CAMARA]  {cam_png}")
    print(f"  [DIAGRAMA CAMPO] {diag_png}  (puntos VERDES = recomendados)")
    print(f"\n  Esquinas VEO ya incluidas (naranja):")
    for k, (xp, yp) in zip(keys, pre_img):
        wx, wy = VEO_WORLD[k]
        print(f"    {k}: persp ({xp:.0f},{yp:.0f}) -> campo ({wx:.0f},{wy:.1f}) m")

    # 5. Seleccion de puntos adicionales
    recom = RECOMENDADOS[half]
    print(f"\n  Puntos disponibles  (VERDES recomendados: {recom}):")
    for i, (k, nombre, coords) in enumerate(catalogo, 1):
        cx_, cy_ = coords
        tag = " <-- RECOMENDADO" if i in recom else ""
        print(f"   {i:>2}. {nombre:<52} ({cx_:6.1f},{cy_:6.1f}){tag}")

    n_extra_min = max(0, 4 - len(pre_img))
    print(f"\n  Introduce numeros separados por coma "
          f"(minimo {n_extra_min}, recomendado 5-7 bien repartidos).")
    print(f"  Ejemplo {half}: {'1,2,5,6,7,8,9' if half=='top' else '3,4,5,6,7,10,11'}\n")

    while True:
        entrada = input("  Tu seleccion: ").strip()
        if entrada == "" and len(pre_img) >= 4:
            extra_cfg = []
            break
        try:
            idxs = [int(x) for x in entrada.split(",") if x.strip()]
            if len(pre_img) + len(idxs) < 4:
                print(f"  Necesitas al menos {n_extra_min - len(idxs)} mas.")
                continue
            fuera = [i for i in idxs if i < 1 or i > len(catalogo)]
            if fuera:
                print(f"  Fuera de rango: {fuera}"); continue
            extra_cfg = [{"nombre": catalogo[i-1][1], "coords": catalogo[i-1][2]}
                         for i in idxs]
            break
        except ValueError:
            print("  Formato invalido. Ejemplo: 5,6,7")

    # 6. Clicks en la imagen perspectiva
    clicked_pts   = []
    clicked_world = []
    puntos_config = extra_cfg

    if extra_cfg:
        img_display = vis.copy()
        cv2.putText(img_display, "CLIC en los puntos indicados  |  Q = salir",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 3)
        cv2.putText(img_display, "CLIC en los puntos indicados  |  Q = salir",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 1)

        win = "Calibracion VEO"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, PERSP_W, PERSP_H)
        cv2.imshow(win, img_display)
        cv2.setMouseCallback(win, mouse_cb)

        print(f"\n  Haz clic EN ORDEN:")
        for i, p in enumerate(extra_cfg, 1):
            print(f"    {i}. {p['nombre']}")
        print(f"\n  -> Empieza: {extra_cfg[0]['nombre']}")

        while len(clicked_pts) < len(extra_cfg):
            k = cv2.waitKey(10) & 0xFF
            if k in (27, ord('q')):
                cv2.destroyAllWindows()
                sys.exit(0)

        cv2.waitKey(500)
        cv2.destroyAllWindows()

    # 7. Homografia
    all_img   = [(float(x), float(y)) for x, y in pre_img]   + \
                [(float(x), float(y)) for x, y in clicked_pts]
    all_world = list(pre_world) + list(clicked_world)

    src = np.array(all_img,   dtype=np.float32)
    dst = np.array(all_world, dtype=np.float32)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 12.0)
    if H is None:
        print("  ERROR: homografia fallida. Repite con mas puntos.")
        return None
    inliers = int(mask.sum()) if mask is not None else "?"
    print(f"\n  Homografia OK  |  Inliers RANSAC: {inliers}/{len(all_img)}")

    # Errores de reproyeccion
    pts_in  = np.array(all_img,   dtype=np.float32).reshape(-1,1,2)
    pts_out = cv2.perspectiveTransform(pts_in, H).reshape(-1,2)
    errs = [np.linalg.norm(pts_out[i] - np.array(all_world[i])) for i in range(len(all_img))]
    print(f"  Error medio: {np.mean(errs):.2f} m  |  Max: {np.max(errs):.2f} m")

    # 8. Guardar
    os.makedirs("data/homography", exist_ok=True)
    path = f"data/homography/H_veo_{half}.npy"
    np.save(path, H)
    print(f"  Guardada: {path}")

    # 9. Reproyeccion visual
    _show_reproj(img, all_img, all_world, H, half, frame_idx)
    return H


def _show_reproj(img, img_pts, world_pts, H, half, frame_idx):
    H_inv = np.linalg.inv(H)
    vis   = img.copy()
    h, w  = img.shape[:2]
    errors = []
    for i, ((px, py), (wx, wy)) in enumerate(zip(img_pts, world_pts)):
        pt_w = np.array([[[wx, wy]]], dtype=np.float32)
        rp   = cv2.perspectiveTransform(pt_w, H_inv)[0][0]
        err  = np.linalg.norm(np.array([px, py]) - rp)
        errors.append(err)
        col = (0, 140, 255) if i < 2 else (0, 220, 0)
        xi, yi = int(px), int(py)
        cv2.circle(vis, (xi, yi), 6, col, -1)
        cv2.putText(vis, f"{i+1}({err:.1f}m)", (xi+5, yi-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,255), 1)

    scale = 6
    fw = int(FIELD_LENGTH*scale)+40;  fh = int(FIELD_WIDTH*scale)+40
    fmap = np.zeros((fh, fw, 3), np.uint8)
    cv2.rectangle(fmap, (20,20), (20+int(FIELD_LENGTH*scale), 20+int(FIELD_WIDTH*scale)),
                  (0,100,0), -1)
    cv2.rectangle(fmap, (20,20), (20+int(FIELD_LENGTH*scale), 20+int(FIELD_WIDTH*scale)),
                  (255,255,255), 1)
    for i, (wx, wy) in enumerate(world_pts):
        col = (0, 140, 255) if i < 2 else (0, 220, 0)
        fx = int(20+wx*scale); fy = int(20+wy*scale)
        cv2.circle(fmap, (fx, fy), 5, col, -1)
        cv2.putText(fmap, str(i+1), (fx+4, fy-4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    axes[0].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"Camara {half} | naranja=VEO anchors | verde=manual", fontsize=11)
    axes[0].axis("off")
    axes[1].imshow(cv2.cvtColor(fmap, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Distribucion puntos en el campo", fontsize=11)
    axes[1].axis("off")
    mean_e = np.mean(errors) if errors else 0
    fig.suptitle(f"Reproyeccion H_veo_{half} | frame {frame_idx} | "
                 f"error medio: {mean_e:.2f} m", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = f"data/frames/veo_reproj_{half}.png"
    plt.savefig(out, dpi=100, bbox_inches="tight")
    print(f"  Reproyeccion guardada: {out}")
    plt.show()
    plt.close()


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frame", type=int, default=3000)
    p.add_argument("--half",  choices=["top", "bottom", "both"], default="both")
    args = p.parse_args()

    halves = ["top", "bottom"] if args.half == "both" else [args.half]
    for h in halves:
        calibrate_half(h, args.frame)

    print("\n  ✓ Calibracion completada.")
    print("  Matrices guardadas en data/homography/")
    print("  Siguiente: python pipeline_veo.py --verify --verify_frame", args.frame)


if __name__ == "__main__":
    main()
