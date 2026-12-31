"""
test_homografias_veo.py
=======================
Prueba visual de las homografías calibradas sobre el vídeo panorámico VEO.

Las H se calibraron sobre los half-frames CRUDOS (sin corrección cilíndrica),
así que este script trabaja directamente sobre la imagen raw, sin remap.

Muestra dos ventanas matplotlib:
  - Cam A (mitad superior): reproyección de puntos del campo sobre la imagen
  - Cam B (mitad inferior): ídem
  + Mapa 2D táctico con los mismos puntos

Uso:
    python test_homografias_veo.py
    python test_homografias_veo.py --segundo 10
    python test_homografias_veo.py --longitud 105 --anchura 68
"""

import argparse
import os
import sys
import cv2
import numpy as np

# ─── RUTAS (ajusta si cambian) ───────────────────────────────────────────────
VIDEO   = "data/videos/veo_panoramico.mp4"
H_A_NPY = "data/videos/veo_panoramico_camA_homography.npy"
H_B_NPY = "data/videos/veo_panoramico_camB_homography.npy"

# ─── CAMPO ───────────────────────────────────────────────────────────────────
LONGITUD_M = 95.4
ANCHURA_M  = 63.6
ESCALA     = 8          # px/metro en el mapa 2D


def puntos_referencia(L, W):
    """Puntos clave del campo en metros para reproyección."""
    cx, cy = L / 2, W / 2
    ay1, ay2 = (W - 40.32) / 2, (W + 40.32) / 2
    return {
        "ESQ IZQ SUP":  (0.0, 0.0),
        "ESQ IZQ INF":  (0.0, W),
        "ESQ DER SUP":  (L,   0.0),
        "ESQ DER INF":  (L,   W),
        "LC SUP":       (cx,  0.0),
        "LC INF":       (cx,  W),
        "CENTRO":       (cx,  cy),
        "ADG IZQ SUP":  (0.0, ay1),
        "ADG IZQ INF":  (0.0, ay2),
        "ADG IZQ ESQ SUP": (16.5, ay1),
        "ADG IZQ ESQ INF": (16.5, ay2),
        "ADG DER SUP":  (L,       ay1),
        "ADG DER INF":  (L,       ay2),
        "ADG DER ESQ SUP": (L-16.5, ay1),
        "ADG DER ESQ INF": (L-16.5, ay2),
        "PEN IZQ":      (27.5, cy),
        "PEN DER":      (L-27.5, cy),
    }


def reproyectar_sobre_imagen(img, H, puntos, color=(0, 200, 255)):
    """Dibuja los puntos del campo reproyectados sobre la imagen raw."""
    vis = img.copy()
    h, w = img.shape[:2]
    H_inv = np.linalg.inv(H)
    pts_world = np.array(list(puntos.values()), dtype=np.float32).reshape(-1, 1, 2)
    pts_img   = cv2.perspectiveTransform(pts_world, H_inv).reshape(-1, 2)

    for (label, _), (px, py) in zip(puntos.items(), pts_img):
        px, py = int(px), int(py)
        dentro = 0 <= px < w and 0 <= py < h
        col = color if dentro else (100, 100, 100)
        cv2.circle(vis, (px, py), 7, col, -1)
        cv2.circle(vis, (px, py), 9, (255, 255, 255), 1)
        if dentro:
            cv2.putText(vis, label, (px + 8, py - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
    return vis, pts_img


def dibujar_campo_2d(L, W, escala):
    mw = int(L * escala) + 40
    mh = int(W * escala) + 40
    img = np.zeros((mh, mw, 3), np.uint8)
    ox, oy = 20, 20
    Lx, Ly = int(L * escala), int(W * escala)
    cx = ox + Lx // 2
    cy = oy + Ly // 2
    bl = (255, 255, 255)

    cv2.rectangle(img, (ox, oy), (ox+Lx, oy+Ly), (0, 100, 0), -1)
    cv2.rectangle(img, (ox, oy), (ox+Lx, oy+Ly), bl, 1)
    cv2.line(img, (cx, oy), (cx, oy+Ly), bl, 1)
    cv2.circle(img, (cx, cy), int(9.15*escala), bl, 1)
    cv2.circle(img, (cx, cy), 3, bl, -1)

    aw = int(40.32*escala); ad = int(16.5*escala)
    ay1 = oy + (Ly - aw) // 2; ay2 = ay1 + aw
    cv2.rectangle(img, (ox,      ay1), (ox+ad,    ay2), bl, 1)
    cv2.rectangle(img, (ox+Lx-ad, ay1), (ox+Lx,    ay2), bl, 1)

    bw = int(18.32*escala); bd = int(5.5*escala)
    by1 = oy + (Ly - bw) // 2; by2 = by1 + bw
    cv2.rectangle(img, (ox,      by1), (ox+bd,    by2), bl, 1)
    cv2.rectangle(img, (ox+Lx-bd, by1), (ox+Lx,   by2), bl, 1)

    cv2.circle(img, (ox + int(27.5*escala), cy), 3, bl, -1)
    cv2.circle(img, (ox + int((L-27.5)*escala), cy), 3, bl, -1)

    return img, ox, oy


def puntos_en_mapa(img_mapa, puntos, ox, oy, escala,
                   color_a=(0, 200, 255), color_b=(0, 255, 150)):
    for cam, col in [("A", color_a), ("B", color_b)]:
        for label, (X, Y) in puntos.items():
            px = ox + int(X * escala)
            py = oy + int(Y * escala)
            cv2.circle(img_mapa, (px, py), 5, col, -1)
    return img_mapa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video",    default=VIDEO)
    parser.add_argument("--h_a",      default=H_A_NPY)
    parser.add_argument("--h_b",      default=H_B_NPY)
    parser.add_argument("--segundo",  type=float, default=5.0,
                        help="Segundo del vídeo para el frame de prueba")
    parser.add_argument("--longitud", type=float, default=LONGITUD_M)
    parser.add_argument("--anchura",  type=float, default=ANCHURA_M)
    parser.add_argument("--escala",   type=int,   default=ESCALA)
    parser.add_argument("--guardar",  action="store_true",
                        help="Guarda las imágenes en data/frames/ además de mostrarlas")
    args = parser.parse_args()

    # ── Cargar H ────────────────────────────────────────────────────────────
    for path in (args.h_a, args.h_b):
        if not os.path.exists(path):
            print(f"❌ No se encontró: {path}")
            print("   Ejecuta primero calibrar_doble_cam.py")
            sys.exit(1)

    H_a = np.load(args.h_a)
    H_b = np.load(args.h_b)
    print(f"  H cam A cargada: {args.h_a}")
    print(f"  H cam B cargada: {args.h_b}")

    # ── Extraer frame ────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"❌ No se pudo abrir: {args.video}")
        sys.exit(1)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.segundo * fps))
    ok, full = cap.read()
    cap.release()
    if not ok:
        print(f"❌ No se pudo leer el frame en t={args.segundo}s")
        sys.exit(1)

    mid   = full.shape[0] // 2
    img_a = full[:mid].copy()
    img_b = full[mid:].copy()
    print(f"  Frame t={args.segundo}s  |  total {full.shape[1]}x{full.shape[0]}  "
          f"|  cada mitad {img_a.shape[1]}x{img_a.shape[0]}")

    # ── Puntos de referencia del campo ──────────────────────────────────────
    puntos = puntos_referencia(args.longitud, args.anchura)

    # ── Reproyectar sobre imágenes raw ──────────────────────────────────────
    vis_a, _ = reproyectar_sobre_imagen(img_a, H_a, puntos, color=(0, 200, 255))
    vis_b, _ = reproyectar_sobre_imagen(img_b, H_b, puntos, color=(0, 255, 150))

    cv2.putText(vis_a, "CAM A (superior)", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(vis_a, "CAM A (superior)", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
    cv2.putText(vis_b, "CAM B (inferior)", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(vis_b, "CAM B (inferior)", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 150), 2)

    # ── Mapa 2D ─────────────────────────────────────────────────────────────
    mapa, ox, oy = dibujar_campo_2d(args.longitud, args.anchura, args.escala)
    for label, (X, Y) in puntos.items():
        px = ox + int(X * args.escala)
        py = oy + int(Y * args.escala)
        cv2.circle(mapa, (px, py), 5, (0, 200, 255), -1)

    # ── Guardar ─────────────────────────────────────────────────────────────
    if args.guardar:
        os.makedirs("data/frames", exist_ok=True)
        cv2.imwrite("data/frames/test_H_camA.png", vis_a)
        cv2.imwrite("data/frames/test_H_camB.png", vis_b)
        cv2.imwrite("data/frames/test_H_mapa2d.png", mapa)
        print("  Guardado: data/frames/test_H_camA.png")
        print("  Guardado: data/frames/test_H_camB.png")
        print("  Guardado: data/frames/test_H_mapa2d.png")

    # ── Mostrar con matplotlib ───────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("TkAgg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(22, 7))
        fig.suptitle(
            f"Verificación homografías VEO  |  t={args.segundo}s  |  "
            f"{args.longitud}×{args.anchura} m",
            fontsize=13
        )

        axes[0].imshow(cv2.cvtColor(vis_a, cv2.COLOR_BGR2RGB))
        axes[0].set_title("Cam A — mitad superior", fontsize=11)
        axes[0].axis("off")

        axes[1].imshow(cv2.cvtColor(vis_b, cv2.COLOR_BGR2RGB))
        axes[1].set_title("Cam B — mitad inferior", fontsize=11)
        axes[1].axis("off")

        axes[2].imshow(cv2.cvtColor(mapa, cv2.COLOR_BGR2RGB))
        axes[2].set_title("Mapa 2D — puntos de referencia", fontsize=11)
        axes[2].axis("off")

        plt.tight_layout()
        plt.show()

    except Exception as e:
        # Fallback: mostrar con OpenCV si matplotlib falla
        print(f"  matplotlib no disponible ({e}), mostrando con OpenCV...")
        h_a, w_a = vis_a.shape[:2]
        h_b, w_b = vis_b.shape[:2]
        max_w = max(w_a, w_b)
        pad_a = cv2.copyMakeBorder(vis_a, 0, 0, 0, max_w - w_a, cv2.BORDER_CONSTANT)
        pad_b = cv2.copyMakeBorder(vis_b, 0, 0, 0, max_w - w_b, cv2.BORDER_CONSTANT)
        stacked = np.vstack([pad_a, pad_b])
        cv2.namedWindow("Test H", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Test H", 1280, 800)
        cv2.imshow("Test H", stacked)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
