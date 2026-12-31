"""
auto_prefill_keypoints.py
==========================
Pide a Claude (vision) que estime en pixeles donde estan las marcas del
campo visibles en un frame VEO ya corregido, y escribe un JSON de prefill
compatible con:

    homografia_interactiva.py --prefill <salida.json>

IMPORTANTE: esto NO calibra nada por si solo. Es solo un punto de partida
automatico para la ventana interactiva -- sigues teniendo que arrastrar y
confirmar (S) cada punto antes de guardar la homografia. Ya hemos visto
que las estimaciones de un modelo de vision pueden fallar por decenas o
cientos de pixeles (incluso caer fuera del campo), asi que no te fies de
estos valores sin revisarlos uno a uno en la ventana.

USO
  python auto_prefill_keypoints.py --imagen video.mp4 --half top --frame 3000 \
      --longitud 105 --anchura 65 --marcas 1,2,12,13,14,15,20,21,24 \
      --salida data/videos/palamos_prefill_top.json
"""

import argparse
import base64
import json
import os

import cv2

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import homografia_interactiva as base


def load_corrected_frame(image_path, half, frame_idx):
    ext = os.path.splitext(image_path)[1].lower()
    if ext in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError(f"No se pudo cargar: {image_path}")
        return frame

    if ext in (".mp4", ".avi", ".mov"):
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
        cam = "left" if half == "top" else "right"
        return base.preprocess_half(frame, cam=cam)

    raise ValueError(f"Formato no soportado: {ext}")


def build_prompt(selected, fw, fh):
    lines = [
        f"Esta es una imagen de {fw}x{fh} px de un campo de futbol, vista "
        f"oblicua desde una grada, ya corregida de distorsion de lente. "
        f"Origen de coordenadas de pixel arriba-izquierda, x hacia la "
        f"derecha, y hacia abajo.",
        "",
        "Para cada marca de la lista, dame su posicion en pixeles si la ves "
        "CLARAMENTE en la imagen. Si una marca no es visible o no estas "
        "razonablemente seguro de su posicion exacta, omitela del JSON -- "
        "no inventes coordenadas.",
        "",
        "Marcas a localizar:",
    ]
    for n, short, desc, _coords in selected:
        lines.append(f"  {n}: {desc}")
    lines.append("")
    lines.append(
        "Responde UNICAMENTE con un JSON de la forma "
        '{"numero_marca": [x, y], ...}, sin texto adicional, sin markdown, '
        "solo las marcas de las que estes razonablemente seguro."
    )
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="Prefill de marcas de campo vía Claude vision")
    p.add_argument("--imagen", required=True)
    p.add_argument("--half", choices=["top", "bottom"], required=True)
    p.add_argument("--frame", type=int, default=3000)
    p.add_argument("--longitud", type=float, default=105.0)
    p.add_argument("--anchura", type=float, default=68.0)
    p.add_argument("--marcas", type=str, default=None,
                    help="Numeros de marca separados por coma. Por defecto usa los recomendados para esa camara.")
    p.add_argument("--salida", type=str, required=True)
    p.add_argument("--model", type=str, default="claude-sonnet-4-6")
    args = p.parse_args()

    base.FIELD_LENGTH = args.longitud
    base.FIELD_WIDTH = args.anchura

    catalog = base.build_catalog()
    catalog_dict = {n: (short, desc, coords) for n, short, desc, coords in catalog}

    if args.marcas:
        ids = [int(x) for x in args.marcas.split(",")]
    else:
        ids = base.RECOMMENDED[args.half]

    selected = [(n, *catalog_dict[n]) for n in ids]

    frame = load_corrected_frame(args.imagen, args.half, args.frame)
    fh, fw = frame.shape[:2]
    print(f"Frame corregido: {fw}x{fh}  |  {len(selected)} marcas solicitadas")

    ok, buf = cv2.imencode(".png", frame)
    if not ok:
        raise RuntimeError("No se pudo codificar el frame a PNG")
    img_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY no encontrada (añádela a .env)")

    import anthropic
    client = anthropic.Anthropic(api_key=api_key)

    prompt = build_prompt(selected, fw, fh)
    print("\nConsultando a Claude...")
    msg = client.messages.create(
        model=args.model,
        max_tokens=1024,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img_b64}},
                {"type": "text", "text": prompt},
            ],
        }],
    )
    raw = msg.content[0].text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw

    try:
        estimated = json.loads(raw)
    except json.JSONDecodeError:
        print("\nRESPUESTA CRUDA (no parseable como JSON):")
        print(raw)
        raise

    valid_ids = {n for n, *_ in selected}
    prefill = {}
    for k, v in estimated.items():
        n = int(k)
        if n not in valid_ids:
            continue
        x, y = v
        if 0 <= x <= fw and 0 <= y <= fh:
            prefill[str(n)] = [int(x), int(y)]

    omitted = valid_ids - {int(k) for k in prefill}
    print(f"\nMarcas estimadas: {len(prefill)}/{len(selected)}")
    if omitted:
        names = [catalog_dict[n][0] for n in sorted(omitted)]
        print(f"No estimadas / descartadas (fuera de la imagen): {names}")

    with open(args.salida, "w", encoding="utf-8") as f:
        json.dump(prefill, f, indent=2)
    print(f"\nGuardado: {args.salida}")
    print("RECUERDA: esto es solo un punto de partida. Revisa y arrastra cada")
    print("punto en la ventana interactiva antes de pulsar S para guardar.")


if __name__ == "__main__":
    main()
