"""Lectura de vídeo que aguanta tramos dañados: algunas descargas tienen unos segundos que no se pueden decodificar."""
import cv2
import numpy as np

STEP = 30            # salto al buscar dónde vuelve a leerse (≈1 s)
MAX_GAP = 1800       # si en ≈1 min no vuelve, es el final del vídeo


class Reader:
    """read(f), con f creciente, devuelve (ok, imagen). ok=False e imagen None: final del vídeo.
    ok=True e imagen None: fotograma dañado."""

    def __init__(self, path, start):
        self.cap = cv2.VideoCapture(str(path))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))
        self.cur, self.skip_until = int(start), 0

    def read(self, f):
        if f < self.skip_until:
            return True, None
        while self.cur < f and self.cap.grab():
            self.cur += 1
        ok, img = self.cap.read() if self.cur >= f else (False, None)
        self.cur += 1
        if ok:
            return True, img
        for r in range(int(f) + STEP, int(f) + MAX_GAP, STEP):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, r)
            if self.cap.grab():
                print(f'[video] tramo dañado: fotogramas {int(f)}-{r}', flush=True)
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, r)
                self.cur = self.skip_until = r
                return True, None
        return False, None

    def shape(self):
        return int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), 3

    def black(self):
        return np.zeros(self.shape(), np.uint8)

    def release(self):
        self.cap.release()
