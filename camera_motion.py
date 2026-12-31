"""
camera_motion.py — ¿se ha movido la cámara durante la grabación? y qué homografía toca en cada fotograma.

  analyze()      compara el fondo (edificios, árboles, postes) de un fotograma cada 20 s y agrupa el vídeo en POSICIONES de cámara
  Homographies   píxel -> campo según el fotograma; con una sola posición es la pareja Ha/Hb de siempre

auto_homography.py calibra cada posición y deja setup/auto_segments.json; el resto del programa solo usa `Homographies`.
"""
import json
from pathlib import Path

import cv2
import numpy as np

import pipeline_core as core

STEP_S = 20.0          # un fotograma cada 20 s
MOVE_PX = 6.0          # desplazamiento del fondo (sobre 2048 px) a partir del cual es otra posición
MIN_RUN_S = 60.0       # tramos más cortos (alguien tocando la cámara) se unen al siguiente
ROWS = 520             # solo la parte alta de la imagen: el fondo; abajo se mueven los jugadores
GRID = np.array([(x, y) for y in (220, 330, 440) for x in (250, 640, 1024, 1400, 1800)], float)


class _Frames:
    def __init__(self, video):
        self.cap = cv2.VideoCapture(str(video))
        self.fps, self.n = self.cap.get(cv2.CAP_PROP_FPS), int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.sift = cv2.SIFT_create(2500, contrastThreshold=.02)
        self.clahe = cv2.createCLAHE(2.0, (8, 8))

    def read(self, f):
        """-> (imágenes corregidas {'A','B'}, rasgos del fondo {'A','B'}) o None"""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, im = self.cap.read()
        if not ok:
            return None
        h = im.shape[0] // 2
        imgs = {c: core.preprocess_half(p, s) for c, p, s in (('A', im[:h], 'left'), ('B', im[h:], 'right'))}
        ft = {c: self.sift.detectAndCompute(self.clahe.apply(cv2.cvtColor(v[:ROWS], cv2.COLOR_BGR2GRAY)), None) for c, v in imgs.items()}
        return imgs, ft


def _match(a, b):
    """rasgos de a y b -> {cam: (M píxel de a -> píxel de b, desplazamiento en px)} para las cámaras que casan."""
    out = {}
    for c in 'AB':
        (k1, d1), (k2, d2) = a[c], b[c]
        if d1 is None or d2 is None or len(k1) < 40 or len(k2) < 40:
            continue
        m = [x for x, y in cv2.BFMatcher().knnMatch(d1, d2, 2) if x.distance < .75 * y.distance]
        if len(m) < 30:
            continue
        p = np.float32([k1[x.queryIdx].pt for x in m]); q = np.float32([k2[x.trainIdx].pt for x in m])
        M, inl = cv2.findHomography(p, q, cv2.RANSAC, 2.0)
        if M is None or inl.sum() < 30:
            continue
        g = np.c_[GRID, np.ones(len(GRID))] @ M.T
        out[c] = (M, float(np.median(np.linalg.norm(g[:, :2] / g[:, 2:] - GRID, axis=1))))
    return out


def _moved(m):
    return None if not m else max(d for _, d in m.values()) > MOVE_PX


def analyze(video, verbose=True, avance=None):
    """-> {'fps', 'frames', 'runs': [[f0, f1, pos]], 'positions': [{'frames', 'img', 'M': {cam: píxel de la posición -> píxel de la
    principal | None}}], 'main': índice de la posición que más dura}"""
    R = _Frames(video)
    step = int(round(STEP_S * R.fps))
    pos, lab, at = [], [], []                  # posiciones vistas; etiqueta y fotograma de cada muestra
    cur = None
    for f in range(step // 2, R.n, step):
        s = R.read(f)
        if s is None:
            continue
        imgs, ft = s
        new = None
        if cur is None:
            new = 0
        else:
            seen = False
            for i in [cur] + [i for i in range(len(pos)) if i != cur]:
                v = _moved(_match(ft, pos[i]['ref']))
                if v is not False:                              # con otra luz (focos) la referencia casa mal: prueba con lo último visto
                    w = _moved(_match(ft, pos[i]['last']))
                    v = w if w is not None else v
                if v is not None:
                    seen = True
                if v is False:
                    cur, new = i, None
                    break
            else:
                if seen:                                        # se ve bien y no está donde ninguna de las conocidas
                    new = len(pos)
        if new is not None:
            link = _match(ft, pos[cur]['last']) if cur is not None else {}
            pos.append({'ref': ft, 'last': ft, 'img': imgs, 'prev': cur, 'link': {c: v[0] for c, v in link.items()}})
            cur = new
            if verbose and new:
                print(f'   la cámara se mueve hacia el minuto {f / R.fps / 60:.1f}', flush=True)
        else:
            pos[cur]['last'] = ft
        lab.append(cur); at.append(f)
        if avance and len(lab) % 3 == 0:
            avance(f / R.n)
    if not lab:
        raise SystemExit('[cámara] no se puede leer el vídeo')

    # tramos consecutivos; los muy cortos se unen al siguiente (o al anterior si es el último)
    runs = []
    for k, p in enumerate(lab):
        if runs and runs[-1][2] == p:
            runs[-1][1] = k
        else:
            runs.append([k, k, p])
    min_n = max(1, int(round(MIN_RUN_S / STEP_S)))
    k = 0
    while len(runs) > 1 and k < len(runs):
        a, b, _ = runs[k]
        if b - a + 1 < min_n:
            if k + 1 < len(runs):
                runs[k + 1][0] = a
            else:
                runs[k - 1][1] = b
            runs.pop(k)
            k = 0
            continue
        k += 1
    merged = []
    for r in runs:
        if merged and merged[-1][2] == r[2]:
            merged[-1][1] = r[1]
        else:
            merged.append(r)

    # límites exactos (±1 s) por bisección
    cuts = []
    for (_, b, p), (a2, _, q) in zip(merged, merged[1:]):
        lo, hi = at[b], at[a2]
        while hi - lo > R.fps:
            mid = (lo + hi) // 2
            s = R.read(mid)
            if s is None:
                break
            if _moved(_match(s[1], pos[p]['ref'])) is False:
                lo = mid
            else:
                hi = mid
        cuts.append(hi)
    edges = [0] + cuts + [R.n]
    used = []
    for r in merged:
        if r[2] not in used:
            used.append(r[2])
    out_runs = [[int(edges[i]), int(edges[i + 1]), used.index(r[2])] for i, r in enumerate(merged)]
    dur = [sum(b - a for a, b, p in out_runs if p == i) for i in range(len(used))]
    main = int(np.argmax(dur))

    def to_main(i):
        """M por cámara: directa; si no casan, encadenando los saltos anteriores."""
        M = {c: v[0] for c, v in _match(pos[i]['ref'], pos[used[main]]['ref']).items()}
        for c in 'AB':
            if c in M:
                continue
            chain, j = np.eye(3), i
            while j != used[main] and pos[j]['prev'] is not None and c in pos[j]['link']:
                chain, j = pos[j]['link'][c] @ chain, pos[j]['prev']
            M[c] = chain if j == used[main] else None
        return M

    positions = [{'frames': int(dur[k]), 'img': pos[i]['img'], 'M': {'A': np.eye(3), 'B': np.eye(3)} if k == main else to_main(i)}
                 for k, i in enumerate(used)]
    if verbose:
        print(f'[cámara] {len(positions)} posición(es): ' + ' | '.join(
            f'{a / R.fps / 60:.1f}-{b / R.fps / 60:.1f} min = posición {p + 1}' for a, b, p in out_runs), flush=True)
    return {'fps': R.fps, 'frames': R.n, 'runs': out_runs, 'positions': positions, 'main': main}


def sample_times(info, k, n=40):
    """n instantes (s) repartidos por los tramos de la posición k, dejando margen en los bordes."""
    fps = info['fps']
    iv = [(a + 10 * fps, b - 10 * fps) for a, b, p in info['runs'] if p == k]
    iv = [(max(a, .03 * info['frames']), min(b, .97 * info['frames'])) for a, b in iv]
    iv = [(a, b) for a, b in iv if b > a]
    if not iv:
        iv = [(a, b) for a, b, p in info['runs'] if p == k]
    length = np.array([b - a for a, b in iv], float)
    cum = np.r_[0, np.cumsum(length)]
    out = []
    for x in (np.arange(n) + .5) / n * cum[-1]:
        i = min(np.searchsorted(cum, x, 'right') - 1, len(iv) - 1)
        out.append((iv[i][0] + x - cum[i]) / fps)
    return out


class Homographies:
    """Píxel de la imagen corregida -> metros, con la calibración que corresponde al fotograma."""

    def __init__(self, path_a, path_b):
        self.H = [(np.load(path_a), np.load(path_b))]
        self.params = [None]
        self.runs = [[0, 1 << 62, 0]]
        seg = Path(path_a).parent / 'auto_segments.json'
        if Path(path_a).name == 'auto_H_camA.npy' and seg.exists():          # solo con la calibración de este programa
            z = json.load(open(seg, encoding='utf-8'))
            self.H = [(np.array(p['Ha']), np.array(p['Hb'])) for p in z['positions']]
            self.params = [p.get('params') for p in z['positions']]
            self.runs = z['runs']
        self._start = np.array([r[0] for r in self.runs])

    @property
    def moved(self):
        return len(self.H) > 1

    def index(self, frames):
        r = np.clip(np.searchsorted(self._start, frames, 'right') - 1, 0, len(self.runs) - 1)
        return np.array([x[2] for x in self.runs])[r]

    def at(self, frame):
        return self.H[int(self.index(frame))]

    def stack(self, frames, cams):
        """(n,3,3): la matriz de cada observación."""
        all_ = np.array([np.stack(h) for h in self.H])
        return all_[self.index(np.asarray(frames)), np.asarray(cams, int)]

    def to_field(self, frames, cams, uv):
        q = np.einsum('nij,nj->ni', self.stack(frames, cams), np.c_[uv, np.ones(len(uv))])
        return q[:, :2] / q[:, 2:]

    def main_params(self, frames):
        """params de la posición en la que cae la mayoría de estos fotogramas."""
        return self.params[int(np.bincount(self.index(np.asarray(frames))).argmax())]
