# ═══════════════════════════════════════════════════════════
#  FUNCIONES AUXILIARES
#  Descriptor BGR · Clasificacion · Iluminacion · Campo 2D
# ═══════════════════════════════════════════════════════════

# --- Descriptor de color BGR (identico a generar_prototipos_dual.py) ---------

def get_torso_crop(crop):
    h, w = crop.shape[:2]
    return crop[int(h * 0.20):int(h * 0.60), int(w * 0.20):int(w * 0.80)]


def get_player_color(crop, grass_hue=None):
    crop_rs = cv2.resize(crop, (64, 64))
    hsv = cv2.cvtColor(crop_rs, cv2.COLOR_BGR2HSV)
    H = hsv[:, :, 0].astype(np.float32)
    S = hsv[:, :, 1].astype(np.float32)
    V = hsv[:, :, 2].astype(np.float32)
    mask_cesped = (H > 35) & (H < 85) & (S > 50)
    mask_piel   = (H < 20) & (S > 30) & (V > 90)
    mask        = ~(mask_cesped | mask_piel)

    # Work in LAB: perceptually uniform, separates lightness from color
    lab = cv2.cvtColor(crop_rs, cv2.COLOR_BGR2LAB)
    pixels_lab = lab.reshape(-1, 3).astype(np.float32)
    valid = pixels_lab[mask.flatten()]

    gray = np.array([128., 128., 128.])
    if len(valid) < 9:
        return gray, gray, [gray.copy(), gray.copy(), gray.copy()]

    median_c = np.median(valid, axis=0)
    mean_c   = np.mean(valid,   axis=0)

    k        = min(3, len(valid))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, labels, centers = cv2.kmeans(
        valid, k, None, criteria, 10, cv2.KMEANS_PP_CENTERS,
    )
    counts = np.bincount(labels.flatten(), minlength=k)
    order  = np.argsort(-counts)
    top3   = [centers[i] for i in order]
    while len(top3) < 3:
        top3.append(median_c.copy())

    return median_c, mean_c, top3


def color_distance(c1, c2):
    return float(np.linalg.norm(np.array(c1) - np.array(c2)))


_TOP3_WEIGHTS = (0.50, 0.30, 0.20)


def delta_e_cie94(lab1, lab2):
    """Distancia perceptual CIE94. Entrada: LAB en escala uint8 de OpenCV (L:0-255, a:0-255, b:0-255)."""
    L1, a1, b1 = float(lab1[0]) / 2.55, float(lab1[1]) - 128.0, float(lab1[2]) - 128.0
    L2, a2, b2 = float(lab2[0]) / 2.55, float(lab2[1]) - 128.0, float(lab2[2]) - 128.0
    dL = L1 - L2
    C1 = np.sqrt(a1 ** 2 + b1 ** 2)
    C2 = np.sqrt(a2 ** 2 + b2 ** 2)
    dC = C1 - C2
    dH = np.sqrt(max(0.0, (a1 - a2) ** 2 + (b1 - b2) ** 2 - dC ** 2))
    SC = 1.0 + 0.045 * C1
    SH = 1.0 + 0.015 * C1
    return float(np.sqrt(dL ** 2 + (dC / SC) ** 2 + (dH / SH) ** 2))


def classify_player(crop, class_prototypes, grass_hue=None, max_score=None, margin=3.0):
    """
    Clasifica un jugador por color LAB con distancia perceptual Delta-E CIE94.

    Scoring: 15% median + 20% mean + 65% top3 posicional ponderado.
    Devuelve ('unknown', score) si best_score > threshold o si el margen
    entre primer y segundo candidato es menor que margin.
    """
    _threshold = max_score if max_score is not None else CLASSIFY_MAX_SCORE
    median_c, mean_c, top3 = get_player_color(crop, grass_hue)
    scores = {}
    for cls, proto in class_prototypes.items():
        d_median = delta_e_cie94(median_c, proto['median'])
        d_mean   = delta_e_cie94(mean_c,   proto['mean'])
        proto_top3 = proto.get('top3', [])
        if proto_top3:
            n = min(3, len(proto_top3), len(top3))
            d_top3 = sum(_TOP3_WEIGHTS[i] * delta_e_cie94(top3[i], proto_top3[i])
                         for i in range(n))
        else:
            d_top3 = 999.0
        scores[cls] = 0.15 * d_median + 0.20 * d_mean + 0.65 * d_top3

    sorted_scores = sorted(scores.items(), key=lambda x: x[1])
    best_class, best_score = sorted_scores[0]

    if best_score > _threshold:
        return 'unknown', best_score
    if len(sorted_scores) > 1 and (sorted_scores[1][1] - best_score) < margin:
        return 'unknown', best_score
    return best_class, best_score


# --- Cesped y luz -------------------------------------------------------------

def get_grass_hue(frame):
    hsv  = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 0] > 35) & (hsv[:, :, 0] < 85)
            & (hsv[:, :, 1] > 40) & (hsv[:, :, 2] > 40))
    if mask.sum() < 100:
        return None
    return float(np.median(hsv[:, :, 0][mask]))


def frame_brightness(frame):
    return float(np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))


def detect_lighting(frame, bright_thresh=None):
    thresh = bright_thresh if bright_thresh is not None else BRIGHT_THRESH
    return 'day' if frame_brightness(frame) > thresh else 'night'


class BrightnessState:
    """
    Rolling-mean + hysteresis day/night state machine.
    Prevents rapid PKL switching when brightness oscillates near the threshold
    (clouds, stadium floodlights cycling, camera exposure changes).

    thresh_high : brightness required to switch night → day
    thresh_low  : brightness required to switch day → night
    window      : number of frames averaged before deciding
    """
    def __init__(self, thresh_high=None, thresh_low=None, window=7):
        self.thresh_high = thresh_high if thresh_high is not None else BRIGHT_THRESH + 5.0
        self.thresh_low  = thresh_low  if thresh_low  is not None else BRIGHT_THRESH - 5.0
        self.window      = window
        self._history    = []
        self._state      = None

    def update(self, frame):
        """Feed a frame. Returns (state: 'day'|'night', smoothed_brightness)."""
        b = frame_brightness(frame)
        self._history.append(b)
        if len(self._history) > self.window:
            self._history.pop(0)
        avg = sum(self._history) / len(self._history)
        if self._state is None:
            mid = (self.thresh_high + self.thresh_low) / 2.0
            self._state = 'day' if avg > mid else 'night'
        elif self._state == 'day'   and avg < self.thresh_low:
            self._state = 'night'
        elif self._state == 'night' and avg > self.thresh_high:
            self._state = 'day'
        return self._state, avg

    @property
    def state(self):          return self._state or 'day'
    @property
    def brightness(self):     return self._history[-1] if self._history else 0.0
    @property
    def avg_brightness(self): return sum(self._history)/len(self._history) if self._history else 0.0


def select_protos(frame, protos_day, protos_night, bright_thresh=None, state=None):
    """
    Choose prototype dict for the current frame.
    If state (BrightnessState) is provided, uses rolling-mean + hysteresis.
    Returns (protos_dict, cond_str).
    """
    if protos_day is None and protos_night is None:
        raise ValueError('Ningun PKL cargado')
    if protos_day   is None: return protos_night, 'night'
    if protos_night is None: return protos_day,   'day'
    if state is not None:
        cond, _ = state.update(frame)
    else:
        cond = detect_lighting(frame, bright_thresh)
    return (protos_day if cond == 'day' else protos_night), cond


# --- Homografia --------------------------------------------------------------

def esquinas_metros(H, w_px, h_px):
    pts = np.array([[[0, 0], [w_px, 0], [w_px, h_px], [0, h_px]]], dtype=np.float32)
    return cv2.perspectiveTransform(pts, H)[0]


def pixel_to_field(x_px, y_px, H):
    pt = np.array([[[float(x_px), float(y_px)]]], dtype=np.float32)
    pm = cv2.perspectiveTransform(pt, H)[0][0]
    return float(pm[0]), float(pm[1])


# --- Dibujo del campo (matplotlib) ------------------------------------------

def draw_pitch_mpl(ax, lm=None, am=None, limite_x=None):
    lm = lm if lm is not None else L_M
    am = am if am is not None else A_M
    ax.set_facecolor(GRASS_DARK)
    ax.set_xlim(-1, lm + 1)
    ax.set_ylim(am + 1, -1)   # y=0 arriba (coord imagen)
    ax.set_aspect('equal')
    ax.axis('off')

    stripe_w = lm / 12
    for i in range(12):
        c = GRASS_LIGHT if i % 2 == 0 else GRASS_DARK
        ax.add_patch(Rectangle((i * stripe_w, 0), stripe_w, am, color=c, zorder=0))

    lw = 1.4
    kw = dict(color=LINE_COLOR, lw=lw, zorder=2)

    def line(x0, y0, x1, y1): ax.plot([x0, x1], [y0, y1], **kw)
    def rect(x, y, w, h):     ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=LINE_COLOR, lw=lw, zorder=2))
    def circle(cx, cy, r):    ax.add_patch(Circle((cx, cy), r, fill=False, edgecolor=LINE_COLOR, lw=lw, zorder=2))
    def dot(cx, cy, r=0.4):   ax.add_patch(Circle((cx, cy), r, color=LINE_COLOR, zorder=3))
    def arc(cx, cy, r, t1, t2): ax.add_patch(Arc((cx, cy), r*2, r*2, angle=0, theta1=t1, theta2=t2, color=LINE_COLOR, lw=lw, zorder=2))

    rect(0, 0, lm, am)
    line(lm/2, 0, lm/2, am)
    circle(lm/2, am/2, 9.15)
    dot(lm/2, am/2, 0.35)

    for side, x0 in [('L', 0), ('R', lm)]:
        sign = 1 if side == 'L' else -1
        rect(x0 if side == 'L' else x0 - 16.5, am/2 - 40.32/2, 16.5, 40.32)
        rect(x0 if side == 'L' else x0 - 5.5,  am/2 - 18.32/2, 5.5,  18.32)
        px_ = 11 if side == 'L' else lm - 11
        dot(px_, am/2, 0.35)
        a1, a2 = (-53, 53) if side == 'L' else (127, 233)
        arc(px_, am/2, 9.15, a1, a2)

    for cx, cy, t1, t2 in [(0, 0, 0, 90), (lm, 0, 90, 180), (0, am, 270, 360), (lm, am, 180, 270)]:
        arc(cx, cy, 1, t1, t2)

    gw = 7.32 / 2
    for xg, xd in [(0, -2), (lm, lm + 2)]:
        ax.add_patch(Rectangle((min(xg, xd), am/2 - gw), 2, 2*gw,
                               fill=True, facecolor='#aaa', edgecolor=LINE_COLOR, lw=lw, zorder=2))

    if limite_x is not None:
        ax.axvline(limite_x, color='#4488ff', lw=1.5, ls='--', alpha=0.5, zorder=4)
