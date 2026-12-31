"""
extract_samples.py
Extrae exactamente N imágenes fijas de Cam A y Cam B distribuidas uniformemente
dentro de un intervalo específico de tiempo de un vídeo panorámico VEO.
"""

import argparse
import os
import sys
import cv2
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # raíz del repositorio
from pipeline_core import preprocess_half, init_undistort_maps


def extract_samples(
    input_path: str,
    start_min: float,
    end_min: float,
    num_samples: int,
    output_dir: str,
):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: No se puede abrir el vídeo {input_path}")
        sys.exit(1)

    # 1. Obtener metadatos del vídeo original
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    half_h = height // 2  # Costura horizontal (Cam A / Cam B)

    # 2. Calcular límites del intervalo en frames
    start_frame = int(start_min * 60 * fps)
    end_frame = int(end_min * 60 * fps)

    # Validaciones de seguridad de los márgenes
    if start_frame < 0:
        start_frame = 0
    if end_frame > total_frames or end_frame <= start_frame:
        end_frame = total_frames

    duration_frames = end_frame - start_frame

    if duration_frames < num_samples:
        print(
            f"Error: El rango seleccionado ({duration_frames} frames) es menor que el número de muestras pedidas ({num_samples})."
        )
        sys.exit(1)

    # 3. Calcular el salto (step) exacto para distribuir uniformemente las muestras
    step = duration_frames / num_samples

    # 4. Crear estructura de directorios limpia
    dir_a = os.path.join(output_dir, "left_camA")
    dir_b = os.path.join(output_dir, "right_camB")
    os.makedirs(dir_a, exist_ok=True)
    os.makedirs(dir_b, exist_ok=True)

    print(
        f"Vídeo Origen: {input_path} ({width}x{height} @ {fps:.2f} fps)"
    )
    print(
        f"Intervalo de extracción: {start_min} min → {end_min} min (Frames: {start_frame} a {end_frame})"
    )
    print(
        f"Buscando exactamente {num_samples} muestras distribuidas cada {step:.2f} frames..."
    )

    # Pre-computar mapas de corrección una sola vez
    init_undistort_maps(half_h=half_h, vid_w=width)

    extracted_count = 0

    # 5. Bucle de extracción por posiciones calculadas
    for i in range(num_samples):
        # Calculamos la posición exacta del frame objetivo flotante y redondeamos
        target_frame = int(start_frame + round(i * step))

        if target_frame >= total_frames:
            break

        # Posicionamos el lector de OpenCV directamente en el frame deseado
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, frame = cap.read()
        if not ret:
            print(
                f"Advertencia: No se pudo leer el frame {target_frame}. Saltando..."
            )
            continue

        # Separación + corrección elástica + undistorsión
        img_a = preprocess_half(frame[0:half_h, :],     cam='left')
        img_b = preprocess_half(frame[half_h:height, :], cam='right')

        # Guardar las imágenes con ceros a la izquierda para mantener el orden alfabético
        file_name = f"sample_{i+1:03d}_f{target_frame}.png"
        cv2.imwrite(os.path.join(dir_a, file_name), img_a)
        cv2.imwrite(os.path.join(dir_b, file_name), img_b)

        extracted_count += 1

    cap.release()
    print(f"\n¡Proceso finalizado con éxito!")
    print(f"📁 Cam A (Superior) guardada en: {dir_a} ({extracted_count} imágenes)")
    print(f"📁 Cam B (Inferior) guardada en: {dir_b} ({extracted_count} imágenes)")


def main():
    ap = argparse.ArgumentParser(
        description="Muestrea un vídeo VEO en imágenes fijas para calibración o dataset."
    )
    ap.add_argument(
        "--input", required=True, help="Ruta del vídeo panorámico (.mp4)"
    )
    ap.add_argument(
        "--start",
        type=float,
        default=0.0,
        help="Minuto de inicio del tramo (Ej: 12.5)",
    )
    ap.add_argument(
        "--end",
        type=float,
        default=-1.0,
        help="Minuto de fin del tramo (Ej: 15.0). -1 para ir hasta el final.",
    )
    ap.add_argument(
        "--samples",
        type=int,
        default=100,
        help="Número exacto de imágenes a extraer por cámara.",
    )
    ap.add_argument(
        "--out_dir",
        default="data/dataset_samples",
        help="Carpeta base de salida.",
    )

    args = ap.parse_args()
    extract_samples(
        args.input, args.start, args.end, args.samples, args.out_dir
    )


if __name__ == "__main__":
    main()