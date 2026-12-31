"""
homografia_universal.py
=======================
Calibrador de homografía para fútbol 11.

Sistema de coordenadas del campo (estándar):
  (0, 0)          = esquina SUPERIOR IZQUIERDA  (lo que ves a la izq en pantalla)
  X crece →       hacia la DERECHA  (máximo = LONGITUD_M)
  Y crece ↓       hacia ABAJO       (máximo = ANCHURA_M)

  Portería IZQUIERDA  → X = 0
  Portería DERECHA    → X = LONGITUD_M
  Banda SUPERIOR      → Y = 0
  Banda INFERIOR      → Y = ANCHURA_M

Uso:
    python homografia_universal.py frames/initial_frame.png
    python homografia_universal.py frames/initial_frame.png --longitud 105 --anchura 68
"""

import os
import sys
import argparse
import cv2
import numpy as np


# =============================================================================
#  CONSTANTES DEL CAMPO
# =============================================================================

def build_field_constants(longitud_m, anchura_m):
    CX = longitud_m / 2.0
    CY = anchura_m  / 2.0
    R  = 9.15

    AREA_ANCHO  = 40.32
    AREA_PROF   = 16.5
    AREA_Y1     = (anchura_m - AREA_ANCHO) / 2
    AREA_Y2     = AREA_Y1 + AREA_ANCHO

    AREA6_ANCHO = 18.32
    AREA6_PROF  = 5.5
    AREA6_Y1    = (anchura_m - AREA6_ANCHO) / 2
    AREA6_Y2    = AREA6_Y1 + AREA6_ANCHO

    PEN_IZQ  = AREA_PROF + 11.0
    PEN_DER  = longitud_m - PEN_IZQ
    _semi_dy = np.sqrt(max(0.0, R**2 - (AREA_PROF - 11.0)**2))   # ≈ 7.32 m
    POSTE_DY = 3.66

    return dict(
        LONGITUD_M=longitud_m, ANCHURA_M=anchura_m,
        CX=CX, CY=CY, R=R,
        AREA_PROF=AREA_PROF, AREA_Y1=AREA_Y1, AREA_Y2=AREA_Y2,
        AREA6_PROF=AREA6_PROF, AREA6_Y1=AREA6_Y1, AREA6_Y2=AREA6_Y2,
        PEN_IZQ=PEN_IZQ, PEN_DER=PEN_DER,
        _semi_dy=_semi_dy, POSTE_DY=POSTE_DY,
    )


# =============================================================================
#  CATÁLOGO COMPLETO DE PUNTOS REGLAMENTARIOS
# =============================================================================

def build_catalogo(f):
    """Construye el catálogo de puntos con las medidas del campo `f`."""
    Lx  = f["LONGITUD_M"]; Ly  = f["ANCHURA_M"]
    CX  = f["CX"];         CY  = f["CY"];    R   = f["R"]
    AP  = f["AREA_PROF"];  AY1 = f["AREA_Y1"]; AY2 = f["AREA_Y2"]
    A6  = f["AREA6_PROF"]; BY1 = f["AREA6_Y1"]; BY2 = f["AREA6_Y2"]
    PI  = f["PEN_IZQ"];    PD  = f["PEN_DER"]
    SD  = f["_semi_dy"];   PD2 = f["POSTE_DY"]

    return {

        # ── ESQUINAS ──────────────────────────────────────────────────────────
        "ESQ_IZQ_SUP": {
            "nombre": "Córner superior izquierdo  (0, 0)",
            "desc":   "Esquina sup de la portería izquierda — X=0, Y=0",
            "coords": (0.0, 0.0),
        },
        "ESQ_IZQ_INF": {
            "nombre": f"Córner inferior izquierdo  (0, {Ly})",
            "desc":   f"Esquina inf de la portería izquierda — X=0, Y={Ly}",
            "coords": (0.0, Ly),
        },
        "ESQ_DER_SUP": {
            "nombre": f"Córner superior derecho  ({Lx}, 0)",
            "desc":   f"Esquina sup de la portería derecha — X={Lx}, Y=0",
            "coords": (Lx, 0.0),
        },
        "ESQ_DER_INF": {
            "nombre": f"Córner inferior derecho  ({Lx}, {Ly})",
            "desc":   f"Esquina inf de la portería derecha — X={Lx}, Y={Ly}",
            "coords": (Lx, Ly),
        },

        # ── LÍNEA CENTRAL ─────────────────────────────────────────────────────
        "LC_SUP": {
            "nombre": f"Línea central — banda superior  ({CX}, 0)",
            "desc":   f"Cruce línea central con banda sup — X={CX}, Y=0",
            "coords": (CX, 0.0),
        },
        "LC_INF": {
            "nombre": f"Línea central — banda inferior  ({CX}, {Ly})",
            "desc":   f"Cruce línea central con banda inf — X={CX}, Y={Ly}",
            "coords": (CX, Ly),
        },
        "LC_CEN": {
            "nombre": f"Centro del campo  ({CX}, {CY})",
            "desc":   f"Punto de saque central — X={CX}, Y={CY}",
            "coords": (CX, CY),
        },

        # ── CÍRCULO CENTRAL ───────────────────────────────────────────────────
        "CIR_SUP": {
            "nombre": f"Círculo central — tangente superior  ({CX}, {CY-R:.2f})",
            "desc":   f"Borde sup del círculo — X={CX}, Y={CY-R:.2f}",
            "coords": (CX, CY - R),
        },
        "CIR_INF": {
            "nombre": f"Círculo central — tangente inferior  ({CX}, {CY+R:.2f})",
            "desc":   f"Borde inf del círculo — X={CX}, Y={CY+R:.2f}",
            "coords": (CX, CY + R),
        },
        "CIR_IZQ": {
            "nombre": f"Círculo central — tangente izquierda  ({CX-R:.2f}, {CY})",
            "desc":   f"Tangente izquierda del círculo — X={CX-R:.2f}, Y={CY}",
            "coords": (CX - R, CY),
        },
        "CIR_DER": {
            "nombre": f"Círculo central — tangente derecha  ({CX+R:.2f}, {CY})",
            "desc":   f"Tangente derecha del círculo — X={CX+R:.2f}, Y={CY}",
            "coords": (CX + R, CY),
        },

        # ── ÁREA GRANDE — portería IZQUIERDA (X pequeña) ──────────────────────
        "ADG_IZQ_LG_SUP": {
            "nombre": f"Área grande IZQ — línea de gol sup  (0, {AY1:.2f})",
            "desc":   f"Cruce área grande izq con línea gol, sup — X=0, Y={AY1:.2f}",
            "coords": (0.0, AY1),
        },
        "ADG_IZQ_LG_INF": {
            "nombre": f"Área grande IZQ — línea de gol inf  (0, {AY2:.2f})",
            "desc":   f"Cruce área grande izq con línea gol, inf — X=0, Y={AY2:.2f}",
            "coords": (0.0, AY2),
        },
        "ADG_IZQ_ESQ_SUP": {
            "nombre": f"Área grande IZQ — esquina exterior sup  ({AP}, {AY1:.2f})",
            "desc":   f"Esquina exterior área grande izq, sup — X={AP}, Y={AY1:.2f}",
            "coords": (AP, AY1),
        },
        "ADG_IZQ_ESQ_INF": {
            "nombre": f"Área grande IZQ — esquina exterior inf  ({AP}, {AY2:.2f})",
            "desc":   f"Esquina exterior área grande izq, inf — X={AP}, Y={AY2:.2f}",
            "coords": (AP, AY2),
        },

        # ── ÁREA GRANDE — portería DERECHA (X grande) ─────────────────────────
        "ADG_DER_LG_SUP": {
            "nombre": f"Área grande DER — línea de gol sup  ({Lx}, {AY1:.2f})",
            "desc":   f"Cruce área grande der con línea gol, sup — X={Lx}, Y={AY1:.2f}",
            "coords": (Lx, AY1),
        },
        "ADG_DER_LG_INF": {
            "nombre": f"Área grande DER — línea de gol inf  ({Lx}, {AY2:.2f})",
            "desc":   f"Cruce área grande der con línea gol, inf — X={Lx}, Y={AY2:.2f}",
            "coords": (Lx, AY2),
        },
        "ADG_DER_ESQ_SUP": {
            "nombre": f"Área grande DER — esquina exterior sup  ({Lx-AP:.2f}, {AY1:.2f})",
            "desc":   f"Esquina exterior área grande der, sup — X={Lx-AP:.2f}, Y={AY1:.2f}",
            "coords": (Lx - AP, AY1),
        },
        "ADG_DER_ESQ_INF": {
            "nombre": f"Área grande DER — esquina exterior inf  ({Lx-AP:.2f}, {AY2:.2f})",
            "desc":   f"Esquina exterior área grande der, inf — X={Lx-AP:.2f}, Y={AY2:.2f}",
            "coords": (Lx - AP, AY2),
        },

        # ── ÁREA PEQUEÑA — portería IZQUIERDA ─────────────────────────────────
        "AP6_IZQ_LG_SUP": {
            "nombre": f"Área pequeña IZQ — línea de gol sup  (0, {BY1:.2f})",
            "desc":   f"Cruce área pequeña izq con línea gol, sup — X=0, Y={BY1:.2f}",
            "coords": (0.0, BY1),
        },
        "AP6_IZQ_LG_INF": {
            "nombre": f"Área pequeña IZQ — línea de gol inf  (0, {BY2:.2f})",
            "desc":   f"Cruce área pequeña izq con línea gol, inf — X=0, Y={BY2:.2f}",
            "coords": (0.0, BY2),
        },
        "AP6_IZQ_ESQ_SUP": {
            "nombre": f"Área pequeña IZQ — esquina exterior sup  ({A6}, {BY1:.2f})",
            "desc":   f"Esquina exterior área pequeña izq, sup — X={A6}, Y={BY1:.2f}",
            "coords": (A6, BY1),
        },
        "AP6_IZQ_ESQ_INF": {
            "nombre": f"Área pequeña IZQ — esquina exterior inf  ({A6}, {BY2:.2f})",
            "desc":   f"Esquina exterior área pequeña izq, inf — X={A6}, Y={BY2:.2f}",
            "coords": (A6, BY2),
        },

        # ── ÁREA PEQUEÑA — portería DERECHA ───────────────────────────────────
        "AP6_DER_LG_SUP": {
            "nombre": f"Área pequeña DER — línea de gol sup  ({Lx}, {BY1:.2f})",
            "desc":   f"Cruce área pequeña der con línea gol, sup — X={Lx}, Y={BY1:.2f}",
            "coords": (Lx, BY1),
        },
        "AP6_DER_LG_INF": {
            "nombre": f"Área pequeña DER — línea de gol inf  ({Lx}, {BY2:.2f})",
            "desc":   f"Cruce área pequeña der con línea gol, inf — X={Lx}, Y={BY2:.2f}",
            "coords": (Lx, BY2),
        },
        "AP6_DER_ESQ_SUP": {
            "nombre": f"Área pequeña DER — esquina exterior sup  ({Lx-A6:.2f}, {BY1:.2f})",
            "desc":   f"Esquina exterior área pequeña der, sup — X={Lx-A6:.2f}, Y={BY1:.2f}",
            "coords": (Lx - A6, BY1),
        },
        "AP6_DER_ESQ_INF": {
            "nombre": f"Área pequeña DER — esquina exterior inf  ({Lx-A6:.2f}, {BY2:.2f})",
            "desc":   f"Esquina exterior área pequeña der, inf — X={Lx-A6:.2f}, Y={BY2:.2f}",
            "coords": (Lx - A6, BY2),
        },

        # ── PUNTOS DE PENALTI ─────────────────────────────────────────────────
        "PEN_IZQ": {
            "nombre": f"Punto de penalti — portería izquierda  ({PI:.2f}, {CY})",
            "desc":   f"11 m desde línea de gol izq — X={PI:.2f}, Y={CY}",
            "coords": (PI, CY),
        },
        "PEN_DER": {
            "nombre": f"Punto de penalti — portería derecha  ({PD:.2f}, {CY})",
            "desc":   f"11 m desde línea de gol der — X={PD:.2f}, Y={CY}",
            "coords": (PD, CY),
        },

        # ── SEMICÍRCULOS DEL ÁREA ─────────────────────────────────────────────
        "SEMI_IZQ_SUP": {
            "nombre": "Semicírculo área IZQ — tangente superior",
            "desc":   f"Arco área izq toca línea del área, sup — X={AP}, Y≈{CY-SD:.2f}",
            "coords": (AP, CY - SD),
        },
        "SEMI_IZQ_INF": {
            "nombre": "Semicírculo área IZQ — tangente inferior",
            "desc":   f"Arco área izq toca línea del área, inf — X={AP}, Y≈{CY+SD:.2f}",
            "coords": (AP, CY + SD),
        },
        "SEMI_DER_SUP": {
            "nombre": "Semicírculo área DER — tangente superior",
            "desc":   f"Arco área der toca línea del área, sup — X={Lx-AP:.2f}, Y≈{CY-SD:.2f}",
            "coords": (Lx - AP, CY - SD),
        },
        "SEMI_DER_INF": {
            "nombre": "Semicírculo área DER — tangente inferior",
            "desc":   f"Arco área der toca línea del área, inf — X={Lx-AP:.2f}, Y≈{CY+SD:.2f}",
            "coords": (Lx - AP, CY + SD),
        },

        # ── POSTES DE PORTERÍA ────────────────────────────────────────────────
        "PORT_IZQ_SUP": {
            "nombre": f"Poste portería IZQ — lado superior  (0, {CY-PD2})",
            "desc":   f"Base poste sup portería izq — X=0, Y={CY-PD2}",
            "coords": (0.0, CY - PD2),
        },
        "PORT_IZQ_INF": {
            "nombre": f"Poste portería IZQ — lado inferior  (0, {CY+PD2})",
            "desc":   f"Base poste inf portería izq — X=0, Y={CY+PD2}",
            "coords": (0.0, CY + PD2),
        },
        "PORT_DER_SUP": {
            "nombre": f"Poste portería DER — lado superior  ({Lx}, {CY-PD2})",
            "desc":   f"Base poste sup portería der — X={Lx}, Y={CY-PD2}",
            "coords": (Lx, CY - PD2),
        },
        "PORT_DER_INF": {
            "nombre": f"Poste portería DER — lado inferior  ({Lx}, {CY+PD2})",
            "desc":   f"Base poste inf portería der — X={Lx}, Y={CY+PD2}",
            "coords": (Lx, CY + PD2),
        },
    }


GRUPOS = [
    ("ESQUINAS",              lambda k: k.startswith("ESQ")),
    ("LÍNEA CENTRAL",         lambda k: k.startswith("LC")),
    ("CÍRCULO CENTRAL",       lambda k: k.startswith("CIR")),
    ("ÁREA GRANDE — IZQ",     lambda k: k.startswith("ADG_IZQ")),
    ("ÁREA GRANDE — DER",     lambda k: k.startswith("ADG_DER")),
    ("ÁREA PEQUEÑA — IZQ",    lambda k: k.startswith("AP6_IZQ")),
    ("ÁREA PEQUEÑA — DER",    lambda k: k.startswith("AP6_DER")),
    ("PUNTOS DE PENALTI",     lambda k: k.startswith("PEN")),
    ("SEMICÍRCULOS",          lambda k: k.startswith("SEMI")),
    ("POSTES DE PORTERÍA",    lambda k: k.startswith("PORT")),
]


def mostrar_catalogo(catalogo):
    ids_ordenados = []
    print()
    for grupo, filtro in GRUPOS:
        claves = [k for k in catalogo if filtro(k)]
        if not claves:
            continue
        sep = "─" * max(1, 48 - len(grupo))
        print(f"  ── {grupo} {sep}")
        for k in claves:
            ids_ordenados.append(k)
            idx    = len(ids_ordenados)
            p      = catalogo[k]
            cx, cy = p["coords"]
            print(f"  {idx:>3}. [{k:<20}]  {p['nombre']:<54}  ({cx:6.2f}, {cy:6.2f}) m")
        print()
    return ids_ordenados


def seleccionar_puntos_interactivo(catalogo, longitud_m, anchura_m):
    print("\n" + "="*76)
    print("  CALIBRADOR DE HOMOGRAFÍA — FÚTBOL 11")
    print(f"  Campo: {longitud_m} m × {anchura_m} m")
    print(f"  (0,0) = esquina superior IZQUIERDA  |  X→derecha  |  Y→abajo")
    print("="*76)
    print("\n  Puntos disponibles:")
    print("-"*76)

    ids_ordenados = mostrar_catalogo(catalogo)

    print("-"*76)
    print("  Escribe los NÚMEROS de los puntos que vas a clickar,")
    print("  separados por comas, EN EL ORDEN en que los clickarás.")
    print("  Mínimo 4 puntos.  Ejemplo: 5,7,8,3,11,16\n")

    while True:
        entrada = input("  Tu selección: ").strip()
        try:
            indices = [int(x.strip()) for x in entrada.split(",") if x.strip()]
            if len(indices) < 4:
                print("Necesitas al menos 4 puntos.\n")
                continue
            fuera = [i for i in indices if i < 1 or i > len(ids_ordenados)]
            if fuera:
                print(f"Índices fuera de rango: {fuera}. Rango válido: 1–{len(ids_ordenados)}.\n")
                continue
            if len(indices) != len(set(indices)):
                print("Hay índices repetidos. Cada punto solo una vez.\n")
                continue
            break
        except ValueError:
            print("Formato inválido. Usa números separados por comas.\n")

    seleccionados = []
    print("\n  Puntos seleccionados (orden de clic):")
    for orden, idx in enumerate(indices, 1):
        k = ids_ordenados[idx - 1]
        p = catalogo[k]
        seleccionados.append({"id": k, **p})
        cx, cy = p["coords"]
        print(f"  {orden:>2}. {p['nombre']:<56}  ({cx:6.2f}, {cy:6.2f}) m")
    print()
    return seleccionados



puntos_imagen = []
img_display   = None
puntos_config = []


def click_event(event, x, y, flags, param):
    global puntos_imagen, img_display, puntos_config
    n_req = len(puntos_config)
    if event == cv2.EVENT_LBUTTONDOWN and len(puntos_imagen) < n_req:
        puntos_imagen.append([x, y])
        idx = len(puntos_imagen)

        cv2.circle(img_display, (x, y), 6, (0, 0, 255), -1)
        cv2.circle(img_display, (x, y), 9, (255, 255, 255), 2)
        cv2.putText(img_display, str(idx), (x + 12, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
        cv2.imshow("Calibracion Homografia", img_display)

        nombre = puntos_config[idx - 1]["nombre"]
        print(f"  ✓ [{idx}/{n_req}] {nombre}  →  píxel ({x}, {y})")

        if idx < n_req:
            sig = puntos_config[idx]
            print(f"  → Siguiente ({idx+1}): {sig['nombre']}")
            print(f"                {sig['desc']}")
        else:
            print("\n  Todos los puntos capturados. Calculando...")


# =============================================================================
#  MAIN
# =============================================================================

def main():
    global puntos_imagen, img_display, puntos_config

    parser = argparse.ArgumentParser(description="Calibrador de homografía — Fútbol 11")
    parser.add_argument("imagen",
                        help="Ruta a la imagen/frame")
    parser.add_argument("--longitud", type=float, default=95.0,
                        help="Longitud del campo en metros (defecto: 95.0)")
    parser.add_argument("--anchura",  type=float, default=54.0,
                        help="Anchura del campo en metros (defecto: 54.0)")
    args = parser.parse_args()

    # 0. Construir constantes y catálogo con las medidas reales del campo
    field           = build_field_constants(args.longitud, args.anchura)
    CATALOGO_PUNTOS = build_catalogo(field)

    # 1. Cargar imagen
    img = cv2.imread(args.imagen)
    if img is None:
        print(f"❌ Error: no se pudo cargar '{args.imagen}'.")
        sys.exit(1)

    img_display = img.copy()

    # 2. Mostrar imagen antes de seleccionar puntos
    cv2.namedWindow("Calibracion Homografia", cv2.WINDOW_NORMAL)
    cv2.imshow("Calibracion Homografia", img_display)
    cv2.resizeWindow("Calibracion Homografia", 1280, 720)
    cv2.waitKey(1)  # importante para que renderice

    # 3. Selección interactiva (viendo la imagen)
    puntos_config = seleccionar_puntos_interactivo(
        CATALOGO_PUNTOS, args.longitud, args.anchura
    )
    n_req = len(puntos_config)

    # 4. Instrucciones
    print("="*76)
    print(f"  Imagen: {args.imagen}")
    print(f"  Clicka {n_req} puntos en el orden indicado.")
    print("  Presiona 'q' o ESC para cancelar.")
    print("="*76)
    print(f"\n  → Empieza con (1): {puntos_config[0]['nombre']}")
    print(f"                     {puntos_config[0]['desc']}\n")

    # 5. Ventana OpenCV con callback de ratón
    cv2.namedWindow("Calibracion Homografia", cv2.WINDOW_NORMAL)
    cv2.imshow("Calibracion Homografia", img_display)
    cv2.setMouseCallback("Calibracion Homografia", click_event)

    while len(puntos_imagen) < n_req:
        k = cv2.waitKey(1) & 0xFF
        if k in (27, ord('q')):
            print("Calibración cancelada.")
            cv2.destroyAllWindows()
            sys.exit(0)

    cv2.waitKey(500)
    cv2.destroyAllWindows()

    # 6. Calcular homografía
    pts_src = np.array(puntos_imagen, dtype=np.float32)
    pts_dst = np.array([p["coords"] for p in puntos_config], dtype=np.float32)

    H, mascara = cv2.findHomography(pts_src, pts_dst, cv2.RANSAC, 5.0)

    if H is None:
        print("No se pudo calcular la homografía. Revisa los puntos.")
        sys.exit(1)

    inliers = int(mascara.sum()) if mascara is not None else "?"
    print(f"\n--- MATRIZ H ---")
    print(H)
    print(f"\nInliers RANSAC: {inliers}/{n_req}")

    # 7. Guardar en la misma carpeta que la imagen y con el sufijo que pide PnLCalib
    directorio_img = os.path.dirname(args.imagen)
    nombre_base = os.path.splitext(os.path.basename(args.imagen))[0]
    
    # Formato exacto para PnLCalib: nombre_imagen_homography.npy
    nombre_npy = f"{nombre_base}_homography.npy"
    
    # Unir la ruta de la carpeta de la imagen con el nuevo nombre
    ruta_guardado = os.path.join(directorio_img, nombre_npy) if directorio_img else nombre_npy
    
    np.save(ruta_guardado, H)

    ids_str = " | ".join(p["id"] for p in puntos_config)
    print(f"\n Guardada: '{ruta_guardado}'")
    print(f"   Campo:    {args.longitud} m × {args.anchura} m")
    print(f"   Puntos:   {ids_str}")
    print(f"   Carga:    H = np.load('{ruta_guardado}')")


if __name__ == "__main__":
    main()