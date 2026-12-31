"""
split_frame.py
Uso: python split_frame.py --video ruta/video.mp4 --frame 0
"""

import argparse
import cv2

parser = argparse.ArgumentParser()
parser.add_argument("--video", required=True)
parser.add_argument("--frame", type=int, default=0)
args = parser.parse_args()

cap = cv2.VideoCapture(args.video)
cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
ret, frame = cap.read()
cap.release()

if not ret:
    print(f"Error: no se pudo leer el frame {args.frame}")
    exit(1)

h = frame.shape[0] // 2
top = frame[:h, :]
bot = frame[h:, :]

stem = args.video.rsplit(".", 1)[0].replace("/", "_").replace("\\", "_")
out_top = f"{stem}_frame{args.frame}_top.jpg"
out_bot = f"{stem}_frame{args.frame}_bot.jpg"

cv2.imwrite(out_top, top)
cv2.imwrite(out_bot, bot)

print(f"Top: {out_top}  ({top.shape[1]}x{top.shape[0]})")
print(f"Bot: {out_bot}  ({bot.shape[1]}x{bot.shape[0]})")
