"""
generar_prototipos.py (VERSIÓN MUESTREO UNIFORME)
=================================================
- Divide el vídeo en N segmentos
- Extrae frames equiespaciados
- Etiquetado manual
- Genera prototypes.pkl
"""

import cv2
import sys
import pickle
import argparse
import numpy as np
from ultralytics import YOLO

# ─────────────────────────────────────────────
MODEL_PLAYERS = "runs/detect/modelo_players_v23/weights/best.pt"
OUTPUT_PKL    = "prototypes.pkl"

CLASSES = ["player_home", "player_away", "gk_home", "gk_away", "referee"]

KEY_MAP = {
    '1': "player_home",
    '2': "player_away",
    '3': "gk_home",
    '4': "gk_away",
    '5': "referee",
    's': "SKIP",
}

# ─────────────────────────────────────────────

def get_torso_crop(crop):
    h, w = crop.shape[:2]
    return crop[int(h*0.20):int(h*0.60), int(w*0.20):int(w*0.80)]


def get_player_color(crop):
    crop_rs = cv2.resize(crop, (48, 48))
    hsv = cv2.cvtColor(crop_rs, cv2.COLOR_BGR2HSV)

    mask_green = cv2.inRange(hsv, np.array([35,40,40]), np.array([85,255,255]))
    mask_skin  = cv2.inRange(hsv, np.array([0,20,70]),  np.array([25,170,255]))
    mask_white = (hsv[:,:,1] < 30) & (hsv[:,:,2] > 200)

    wmap = np.ones((48,48), dtype=np.float32)
    wmap[8:40, 12:36] = 2.0

    mask_v = (~((mask_green>0)|(mask_skin>0)|mask_white)).astype(np.float32) * wmap

    if mask_v.sum() < 20:
        return np.array([128.,128.,128.]), np.array([128.,128.,128.]), []

    pixels = crop_rs.reshape(-1, 3).astype(np.float32)

    median_c = np.median(pixels, axis=0)
    mean_c   = np.mean(pixels, axis=0)

    return median_c, mean_c, []


# ─────────────────────────────────────────────

def get_video_frames(video_path, num_samples=5):
    cap = cv2.VideoCapture(video_path)

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    idxs = np.linspace(0, total - 1, num_samples, dtype=int)

    frames = []
    current = 0
    target_i = 0

    print(f"🎬 Total frames: {total}")
    print(f"📍 Sampling frames: {idxs}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if current == idxs[target_i]:
            frames.append((current, frame.copy()))
            target_i += 1
            if target_i >= len(idxs):
                break

        current += 1

    cap.release()
    return frames


# ─────────────────────────────────────────────

def etiquetar_jugadores(frame, model):
    results = model(frame, verbose=False)
    samples = {cls: [] for cls in CLASSES}

    if results[0].boxes is None:
        return samples

    boxes = results[0].boxes.xyxy.cpu().numpy()
    confs = results[0].boxes.conf.cpu().numpy()

    for i, (box, conf) in enumerate(zip(boxes, confs)):
        if conf < 0.35:
            continue

        x1, y1, x2, y2 = map(int, box)
        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        torso = get_torso_crop(crop)

        display_crop = cv2.resize(crop, (150, 300))
        cv2.imshow("Jugador", display_crop)
        cv2.waitKey(1)

        while True:
            k = input(
                f"Jugador {i+1} conf={conf:.2f} [1-5/s]: "
            ).strip().lower()

            if k in KEY_MAP:
                cls = KEY_MAP[k]
                break

            print("❌ inválido")

        if cls == "SKIP":
            continue

        median_c, mean_c, _ = get_player_color(torso)

        samples[cls].append({
            "median": median_c,
            "mean": mean_c,
            "top3": []
        })

    cv2.destroyAllWindows()
    return samples


# ─────────────────────────────────────────────

def calcular_prototipos(samples):
    prototypes = {}

    for cls, items in samples.items():
        if not items:
            print(f"⚠️ {cls} vacío")
            continue

        medians = np.array([x["median"] for x in items])
        means   = np.array([x["mean"] for x in items])

        prototypes[cls] = {
            "median": np.median(medians, axis=0),
            "mean": np.mean(means, axis=0),
            "top3": []
        }

        print(f"✅ {cls}: {len(items)} muestras")

    return prototypes


# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--model", default=MODEL_PLAYERS)
    parser.add_argument("--output", default=OUTPUT_PKL)
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()

    print("📦 cargando modelo...")
    model = YOLO(args.model)

    frames = get_video_frames(args.input, args.samples)

    all_samples = {c: [] for c in CLASSES}

    for idx, frame in frames:
        print(f"\n📸 Frame {idx}")
        new_samples = etiquetar_jugadores(frame, model)

        for c in CLASSES:
            all_samples[c].extend(new_samples[c])

    print("\n📊 calculando prototipos...")
    prototypes = calcular_prototipos(all_samples)

    with open(args.output, "wb") as f:
        pickle.dump(prototypes, f)

    print(f"\n✅ guardado en {args.output}")


if __name__ == "__main__":
    main()