"""
generar_prototipos_dual.py  ·  VEO PANORAMICA  (top / bottom split)
====================================================================
Modo de uso:

  # Analizar video y generar PKL(s) automaticamente:
  py generar_prototipos_dual.py data/videos/veo_panoramico_banyoles.mp4

  # Solo ver el perfil de iluminacion (sin etiquetar):
  py generar_prototipos_dual.py video.mp4 --analyze-only

  # Forzar un solo PKL aunque haya cambio de luz:
  py generar_prototipos_dual.py video.mp4 --mode single

  # Continuar etiquetado interrumpido:
  py generar_prototipos_dual.py video.mp4 --resume

Flujo automatico:
  1. Analiza el perfil de iluminacion del video (50 frames)
  2. Decide: 1 PKL (luz estable) o 2 PKLs (dia + noche)
  3. Muestra el grafico de brillo con la decision marcada
  4. Etiqueta jugadores interactivamente (1 o 2 sesiones)
  5. Guarda los PKL(s) listos para el notebook
"""

import cv2
import pickle
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from ultralytics import YOLO
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline_core import preprocess_half, init_undistort_maps


# ─── CONFIGURACION ────────────────────────────────────────────────────────────
MODEL_PLAYERS = "runs/detect/modelo_players_v23/weights/best.pt"

CLASSES = ["player_home", "player_away", "gk_home", "gk_away", "referee"]
SHORT   = {"1": "player_home", "2": "player_away",
           "3": "gk_home",    "4": "gk_away", "5": "referee", "s": "SKIP"}
COLORS  = {"player_home": "#3b82f6", "player_away": "#ef4444",
           "gk_home":     "#22c55e", "gk_away":     "#f97316",
           "referee":     "#a855f7", "SKIP":        "#6b7280"}

SOLAP_MARGEN_PX = 60
UMBRAL_DUP_PX   = 80


# ─── DESCRIPTOR BGR ───────────────────────────────────────────────────────────
# IDENTICO a la celda c4 del notebook — NO modificar uno sin el otro

def get_torso_crop(crop):
    h, w = crop.shape[:2]
    return crop[int(h * 0.20):int(h * 0.60), int(w * 0.20):int(w * 0.80)]


def get_player_color(crop, grass_hue=None):
    """
    Descriptor LAB del torso (perceptualmente uniforme).
    Devuelve (median_lab, mean_lab, top3_lab).
    grass_hue ignorado, firma compatible con versiones anteriores.
    """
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


# ─── UTILIDADES ───────────────────────────────────────────────────────────────

def get_grass_hue(frame):
    hsv  = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 0] > 35) & (hsv[:, :, 0] < 85)
            & (hsv[:, :, 1] > 40) & (hsv[:, :, 2] > 40))
    if mask.sum() < 100:
        return None
    return float(np.median(hsv[:, :, 0][mask]))


def frame_brightness(frame):
    return float(np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))


_TOP3_WEIGHTS = (0.50, 0.30, 0.20)


def sugerir_clase(torso, prototypes_parcial, grass_hue=None):
    if not prototypes_parcial:
        return None
    median_c, mean_c, top3 = get_player_color(torso, grass_hue)
    scores = {}
    for cls, proto in prototypes_parcial.items():
        d_med  = delta_e_cie94(median_c, proto["median"])
        d_mean = delta_e_cie94(mean_c,   proto["mean"])
        proto_top3 = proto.get("top3", [])
        if proto_top3:
            n = min(3, len(proto_top3), len(top3))
            d_top3 = sum(_TOP3_WEIGHTS[i] * delta_e_cie94(top3[i], proto_top3[i])
                         for i in range(n))
        else:
            d_top3 = 999.0
        scores[cls] = 0.15 * d_med + 0.20 * d_mean + 0.65 * d_top3
    sorted_scores = sorted(scores.items(), key=lambda x: x[1])
    best_cls, best_score = sorted_scores[0]
    if best_score > 20.0:
        return None
    if len(sorted_scores) > 1 and (sorted_scores[1][1] - best_score) < 3.0:
        return None
    return best_cls


def deduplicar(dets_a, dets_b, half_h, margen=SOLAP_MARGEN_PX, umbral=UMBRAL_DUP_PX):
    borde_a = [(d[0][0] + d[0][2]) / 2 for d in dets_a if d[0][3] > half_h - margen]
    keep_b  = []
    for det in dets_b:
        x_b = (det[0][0] + det[0][2]) / 2
        if det[0][1] < margen:
            if any(abs(x_b - xa) < umbral for xa in borde_a):
                continue
        keep_b.append(det)
    return keep_b


# ─── ANALISIS DE ILUMINACION ──────────────────────────────────────────────────

def analyze_lighting_profile(video_path, n_samples=50, bright_thresh=75.0,
                              min_delta=30.0, min_fraction=0.15, plot=True):
    """
    Analiza el perfil de brillo del video y decide si se necesitan 1 o 2 PKLs.

    Returns dict:
      mode             : 'single' | 'dual'
      condition        : 'day' | 'night'   (solo en single)
      transition_frame : int               (solo en dual)
      day_range        : (start, end)      (solo en dual)
      night_range      : (start, end)      (solo en dual)
      frac_day         : fraccion de frames diurnos
      frac_night       : fraccion de frames nocturnos
      brightness_data  : [(frame_idx, brightness), ...]
      fps              : float
      total            : int
    """
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS)

    print(f"\nAnalizando iluminacion: {n_samples} frames muestreados...")
    print(f"  Video: {total:,} frames  {fps:.1f} fps  {total/fps/60:.1f} min")

    idxs = [int(i) for i in np.linspace(0, total - 1, n_samples)]
    brightness_data = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            brightness_data.append((idx, frame_brightness(frame)))
    cap.release()

    if not brightness_data:
        return {'mode': 'single', 'condition': 'all', 'transition_frame': None,
                'brightness_data': [], 'fps': fps, 'total': total}

    briths  = [b for _, b in brightness_data]
    b_max   = max(briths)
    b_min   = min(briths)
    delta   = b_max - b_min
    n_day   = sum(1 for b in briths if b >  bright_thresh)
    n_night = sum(1 for b in briths if b <= bright_thresh)
    frac_d  = n_day   / len(briths)
    frac_n  = n_night / len(briths)

    print(f"  Brillo  max={b_max:.1f}  min={b_min:.1f}  delta={delta:.1f}")
    print(f"  DIA:   {n_day:3d}/{len(briths)} frames ({frac_d:.0%})")
    print(f"  NOCHE: {n_night:3d}/{len(briths)} frames ({frac_n:.0%})")

    # Decidir modo
    need_dual = (delta >= min_delta
                 and frac_d  >= min_fraction
                 and frac_n  >= min_fraction)

    if not need_dual:
        cond = 'day' if np.mean(briths) > bright_thresh else 'night'
        print(f"\n  Decision: 1 PKL  ({cond})  — luz suficientemente estable")
        result = {
            'mode': 'single', 'condition': cond,
            'transition_frame': None, 'day_range': None, 'night_range': None,
            'frac_day': frac_d, 'frac_night': frac_n,
            'brightness_data': brightness_data, 'fps': fps, 'total': total,
        }
    else:
        # Detectar transicion con brillo suavizado
        smooth_w = min(7, len(briths) // 4 * 2 + 1)  # ventana impar
        kernel   = np.ones(smooth_w) / smooth_w
        padded   = np.pad(briths, smooth_w // 2, mode='edge')
        smooth   = np.convolve(padded, kernel, mode='valid')[:len(briths)]

        # Buscar el cruce mas pronunciado del umbral
        transition_idx = None
        max_grad = 0.0
        for i in range(1, len(smooth)):
            crosses = (smooth[i-1] > bright_thresh) != (smooth[i] > bright_thresh)
            grad    = abs(smooth[i] - smooth[i-1])
            if crosses and grad > max_grad:
                max_grad       = grad
                transition_idx = i

        if transition_idx is None:
            # Fallback: punto de mayor gradiente
            grads = [abs(smooth[i] - smooth[i-1]) for i in range(1, len(smooth))]
            transition_idx = int(np.argmax(grads)) + 1

        transition_frame = brightness_data[transition_idx][0]
        t_min = transition_frame / fps / 60

        print(f"\n  Decision: 2 PKLs — transicion en frame {transition_frame} ({t_min:.1f} min)")
        result = {
            'mode': 'dual', 'condition': None,
            'transition_frame': transition_frame,
            'day_range':   (0, transition_frame),
            'night_range': (transition_frame, total),
            'frac_day': frac_d, 'frac_night': frac_n,
            'brightness_data': brightness_data, 'fps': fps, 'total': total,
        }

    if plot:
        _plot_lighting(result, bright_thresh)

    return result


def _plot_lighting(result, bright_thresh):
    data    = result['brightness_data']
    fps     = result['fps']
    frames  = [d[0] for d in data]
    briths  = [d[1] for d in data]
    mins    = [f / fps / 60 for f in frames]

    fig, ax = plt.subplots(figsize=(14, 4))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#0d1117')

    # Zonas dia/noche
    ax.fill_between(mins, bright_thresh, max(briths) + 10,
                    alpha=0.12, color='#f59e0b', label='zona dia')
    ax.fill_between(mins, 0, bright_thresh,
                    alpha=0.12, color='#3b82f6', label='zona noche')

    # Curva de brillo
    ax.plot(mins, briths, color='#f59e0b', lw=2.5, zorder=4, label='brillo medio')
    ax.fill_between(mins, briths, alpha=0.15, color='#f59e0b')

    # Umbral
    ax.axhline(bright_thresh, color='#ef4444', lw=1.5, ls='--', alpha=0.8,
               label=f'umbral dia/noche ({bright_thresh:.0f})')

    # Transicion (si dual)
    if result['mode'] == 'dual' and result['transition_frame']:
        t_min = result['transition_frame'] / fps / 60
        ax.axvline(t_min, color='#a855f7', lw=2.5, zorder=5,
                   label=f'transicion ({t_min:.1f} min)')
        ax.annotate(
            f"  Transicion\n  {t_min:.1f} min",
            xy=(t_min, bright_thresh),
            xytext=(t_min + max(mins) * 0.03, bright_thresh + 8),
            fontsize=9, color='#a855f7', fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='#a855f7', lw=1.5),
        )
        decision = f"2 PKLs: prototypes_day.pkl + prototypes_night.pkl"
    else:
        cond = result.get('condition', 'single')
        decision = f"1 PKL: prototypes_{cond}.pkl  (luz estable)"

    ax.set_title(f'Perfil de iluminacion  —  Decision: {decision}',
                 fontsize=12, fontweight='bold', color='white', pad=10)
    ax.set_xlabel('Minuto', color='#aaa')
    ax.set_ylabel('Brillo medio (0-255)', color='#aaa')
    ax.set_xlim(0, max(mins))
    ax.set_ylim(0, max(briths) + 15)
    ax.tick_params(colors='#aaa')
    for sp in ax.spines.values():
        sp.set_color('#333')
    ax.legend(fontsize=9, facecolor='#1a1a2e', labelcolor='white',
              edgecolor='#333', framealpha=0.8)
    ax.grid(alpha=0.15, color='#555')
    plt.tight_layout()
    import io as _io
    buf = _io.BytesIO()
    fig.savefig(buf, format='png', facecolor='#0d1117', bbox_inches='tight')
    buf.seek(0)
    plt.close(fig)
    arr = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    cv2.imshow("Perfil de iluminacion", img)
    cv2.waitKey(1)
    input("  Pulsa ENTER para continuar con el etiquetado...")
    cv2.destroyAllWindows()


# ─── MUESTREO DE FRAMES ───────────────────────────────────────────────────────

def sample_frames_for_condition(video_path, n_samples, condition,
                                bright_thresh=75.0, frame_range=None):
    """
    Obtiene n_samples frames del video que cumplan la condicion de luz.
    frame_range: (start, end) para limitar la busqueda (opcional).
    """
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS)

    f_start = frame_range[0] if frame_range else 0
    f_end   = frame_range[1] if frame_range else total

    # Escanear el rango con densidad alta para poder filtrar
    n_scan = max(n_samples * 6, 30)
    scan_idxs = [int(i) for i in np.linspace(f_start, f_end - 1, n_scan)]

    candidates = []
    for idx in scan_idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        b = frame_brightness(frame)
        ok = (condition == 'all'
              or (condition == 'day'   and b >  bright_thresh)
              or (condition == 'night' and b <= bright_thresh))
        if ok:
            candidates.append((idx, frame.copy(), b))
    cap.release()

    if not candidates:
        print(f"  AVISO: ningún frame cumple condicion '{condition}' en el rango dado.")
        return []

    if len(candidates) <= n_samples:
        chosen = candidates
    else:
        step   = len(candidates) / n_samples
        chosen = [candidates[int(i * step)] for i in range(n_samples)]

    print(f"  Frames seleccionados ({condition.upper()}):")
    for idx, _, b in chosen:
        print(f"    frame {idx:>7}  ({idx/fps/60:>5.1f} min)  brillo={b:.0f}")

    return [(idx, frm) for idx, frm, _ in chosen]


# ─── DETECCION ────────────────────────────────────────────────────────────────

def detectar(half_frame, model, conf_thresh=0.35):
    results = model(half_frame, verbose=False)
    dets    = []
    if results[0].boxes is None:
        return dets
    for box, conf in zip(results[0].boxes.xyxy.cpu().numpy(),
                         results[0].boxes.conf.cpu().numpy()):
        if conf < conf_thresh:
            continue
        x1, y1, x2, y2 = map(int, box)
        crop = half_frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        dets.append((np.array([x1, y1, x2, y2]), float(conf),
                     crop, get_torso_crop(crop)))
    return dets


# ─── ETIQUETADO UNO A UNO ─────────────────────────────────────────────────────

_FONT      = cv2.FONT_HERSHEY_SIMPLEX
_DARK_BG   = (30, 20, 17)      # BGR dark background
_GREEN     = (80, 255, 100)
_GRAY      = (180, 180, 180)
_YELLOW    = (80, 220, 255)
_WIN_NAME  = "Etiquetar jugadores  —  escribe en la terminal"


def _lab_to_bgr(lab_vec):
    px = np.array([[[int(np.clip(lab_vec[0], 0, 255)),
                     int(np.clip(lab_vec[1], 0, 255)),
                     int(np.clip(lab_vec[2], 0, 255))]]], dtype=np.uint8)
    return cv2.cvtColor(px, cv2.COLOR_LAB2BGR)[0][0].tolist()


def _build_panel(ctx_frame, crop, torso, box, conf, cam, frame_idx,
                 score_lines, top3, i, n_total, assigned):
    """Construye la imagen compuesta de 4 paneles con cv2 (sin matplotlib)."""
    H = 420

    # ── Panel 1: contexto con bbox ───────────────────────────────────────────
    ctx_h, ctx_w = ctx_frame.shape[:2]
    p1 = cv2.resize(ctx_frame, (560, H))
    sx, sy = 560 / ctx_w, H / ctx_h
    x1, y1, x2, y2 = box
    cv2.rectangle(p1, (int(x1*sx), int(y1*sy)), (int(x2*sx), int(y2*sy)), (0, 255, 80), 3)
    cv2.putText(p1, f"Cam {cam}  frame {frame_idx}", (8, 22), _FONT, 0.6, _GRAY, 1)

    # ── Panel 2: crop completo ───────────────────────────────────────────────
    tgt_w = max(80, int(crop.shape[1] * H / max(crop.shape[0], 1)))
    p2 = cv2.resize(crop, (tgt_w, H))
    cv2.putText(p2, f"conf={conf:.2f}", (4, 22), _FONT, 0.55, _GRAY, 1)

    # ── Panel 3: torso ───────────────────────────────────────────────────────
    p3 = cv2.resize(torso, (130, H))
    cv2.putText(p3, "torso", (4, 22), _FONT, 0.5, _GRAY, 1)

    # ── Panel 4: top3 + scores ───────────────────────────────────────────────
    p4 = np.full((H, 370, 3), _DARK_BG, dtype=np.uint8)

    # color strip (top3)
    seg = 120
    for ci, c in enumerate(top3[:3]):
        color = _lab_to_bgr(c)
        p4[4:64, ci*seg:(ci+1)*seg] = color
    cv2.putText(p4, "top-3 colores LAB", (4, 78), _FONT, 0.42, _GRAY, 1)

    # scores
    y_t = 105
    cv2.putText(p4, "Scores (menor = mejor):", (4, y_t), _FONT, 0.42, _GRAY, 1)
    y_t += 22
    for line in score_lines:
        cv2.putText(p4, line, (4, y_t), _FONT, 0.40, _GREEN, 1)
        y_t += 20

    # historial
    hist = "  ".join(
        f"[{j+1}]{'?' if j not in assigned else assigned[j][:4]}"
        for j in range(max(0, i - 5), i)
    )
    cv2.putText(p4, f"Prev: {hist or '-'}", (4, H - 55), _FONT, 0.36, _YELLOW, 1)
    cv2.putText(p4, "1=home 2=away 3=gk_h 4=gk_a 5=ref", (4, H - 35), _FONT, 0.38, _GRAY, 1)
    cv2.putText(p4, "s=skip  u=undo  q=guardar+salir", (4, H - 15), _FONT, 0.38, _GRAY, 1)

    # header bar above all panels
    header = np.full((36, 560 + tgt_w + 130 + 370, 3), (17, 17, 30), dtype=np.uint8)
    cv2.putText(header, f"Jugador {i+1} / {n_total}", (8, 24), _FONT, 0.65, (255, 255, 255), 2)

    body = np.hstack([p1, p2, p3, p4])
    return np.vstack([header, body])


def etiquetar_uno_a_uno(dets_a, dets_b, frame_a, frame_b,
                        frame_idx, prototypes_parcial, grass_hue=None):
    """
    Muestra cada jugador detectado uno a uno con 4 paneles cv2:
      [Contexto+bbox] [Crop] [Torso] [Top3 colores + scores]

    Teclas (en terminal):  1=home  2=away  3=gk_home  4=gk_away  5=ref
                           s=skip  u=deshacer  q=guardar y salir
    """
    all_dets = [(d, frame_a, "A") for d in dets_a] + \
               [(d, frame_b, "B") for d in dets_b]
    if not all_dets:
        return []

    resultados = []
    assigned   = {}
    i = 0

    while i < len(all_dets):
        (box, conf, crop, torso), ctx_frame, cam = all_dets[i]

        median_c, mean_c, top3 = get_player_color(torso, grass_hue)

        score_lines = []
        if prototypes_parcial:
            scores = {}
            for cls_p, proto in prototypes_parcial.items():
                dm  = delta_e_cie94(median_c, proto['median'])
                dme = delta_e_cie94(mean_c,   proto['mean'])
                pt3 = proto.get('top3', [])
                if pt3:
                    n_t = min(3, len(pt3), len(top3))
                    dt  = sum(_TOP3_WEIGHTS[j] * delta_e_cie94(top3[j], pt3[j])
                              for j in range(n_t))
                else:
                    dt = 999.0
                scores[cls_p] = 0.15 * dm + 0.20 * dme + 0.65 * dt
            for cls_p, sc in sorted(scores.items(), key=lambda x: x[1])[:5]:
                bar = "|" * max(1, min(20, int(20 * sc / 30)))
                score_lines.append(f"{cls_p:<14} {sc:5.1f}  {bar}")

        panel = _build_panel(ctx_frame, crop, torso, box, conf, cam, frame_idx,
                             score_lines, top3, i, len(all_dets), assigned)
        cv2.imshow(_WIN_NAME, panel)
        cv2.waitKey(1)

        while True:
            key = input(f"  [{i+1}/{len(all_dets)}] > ").strip().lower()
            if key in SHORT or key in ('u', 'q'):
                break
            print("  Teclas validas:  1 2 3 4 5 s u q")

        if key == 'q':
            print(f"  Salida anticipada. {len(resultados)} muestras guardadas.")
            break

        if key == 'u':
            if i > 0:
                prev_cls = assigned.pop(i - 1, None)
                if prev_cls and prev_cls != 'SKIP' and resultados:
                    resultados.pop()
                print(f"  Deshecho jugador {i}  ({prev_cls or 'skip'})")
                i -= 1
            else:
                print("  Nada que deshacer.")
            continue

        cls = SHORT[key]
        assigned[i] = cls
        if cls != 'SKIP':
            resultados.append((cls, median_c, mean_c, top3))
            print(f"  ✓  [{i+1}] → {cls}")
        else:
            print(f"  —  [{i+1}] skip")

        i += 1

    cv2.destroyAllWindows()
    return resultados


# ─── CALCULO DE PROTOTIPOS ────────────────────────────────────────────────────

def calcular_prototipos(all_samples):
    prototypes = {}
    for cls in CLASSES:
        items = all_samples.get(cls, [])
        if not items:
            print(f"  {cls}: sin muestras")
            continue

        medians = np.array([x[0] for x in items])
        means   = np.array([x[1] for x in items])
        pool    = np.array([c for x in items for c in x[2]], dtype=np.float32)

        k = min(3, len(pool))
        if k >= 3:
            _, _, centers = cv2.kmeans(
                pool, k, None,
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5),
                10, cv2.KMEANS_PP_CENTERS,
            )
            # Order prototype top3 by cluster dominance (already sorted by pool frequency)
            proto_top3 = [centers[i] for i in range(k)]
        else:
            proto_top3 = list(pool)

        prototypes[cls] = {
            "median": np.median(medians, axis=0),
            "mean":   np.mean(means,    axis=0),
            "top3":   proto_top3,
            "n":      len(items),
        }
        L, a, b = [int(x) for x in prototypes[cls]["median"]]
        print(f"  {cls:<15} {len(items):3d} muestras  median LAB=({L},{a},{b})")

    return prototypes


# ─── SESION DE ETIQUETADO ─────────────────────────────────────────────────────

def run_labeling_session(frames, model, output_path, checkpoint_path, resume=False):
    """
    Ejecuta una sesion completa de etiquetado interactivo (uno a uno).
    frames: lista de (frame_idx, frame_raw) donde frame_raw es panoramico (top+bot apilados).
    Guarda checkpoint tras cada frame y el PKL final al terminar.
    """
    init_undistort_maps()

    all_samples = {c: [] for c in CLASSES}
    if resume and Path(checkpoint_path).exists():
        with open(checkpoint_path, "rb") as f:
            all_samples = pickle.load(f)
        n_prev = sum(len(v) for v in all_samples.values())
        print(f"  Checkpoint cargado: {n_prev} muestras previas")

    prototypes_parcial = {}
    total_frames = len(frames)

    for fi, (frame_idx, frame_raw) in enumerate(frames):
        h     = frame_raw.shape[0]
        cam_a = preprocess_half(frame_raw[0:h // 2, :], 'left')
        cam_b = preprocess_half(frame_raw[h // 2:h,  :], 'right')

        bright    = frame_brightness(frame_raw)
        grass_hue = get_grass_hue(frame_raw)
        dets_a    = detectar(cam_a, model)
        dets_b    = detectar(cam_b, model)
        dets_b    = deduplicar(dets_a, dets_b, h // 2)

        cond_str = "DIA  " if bright > 75 else "NOCHE"
        gstr     = f"{grass_hue:.1f}" if grass_hue is not None else "N/A"
        total_dets = len(dets_a) + len(dets_b)
        print(f"\n{'─'*60}")
        print(f"  Frame {fi+1}/{total_frames}  (idx={frame_idx})  [{cond_str} brillo={bright:.0f}]")
        print(f"  Detecciones: CamA={len(dets_a)}  CamB={len(dets_b)}  total={total_dets}")
        print(f"  Cesped hue: {gstr}")
        print(f"{'─'*60}")

        resultados = etiquetar_uno_a_uno(
            dets_a, dets_b, cam_a, cam_b,
            frame_idx, prototypes_parcial, grass_hue,
        )
        for cls, median_c, mean_c, top3 in resultados:
            all_samples[cls].append((median_c, mean_c, top3))

        with open(checkpoint_path, "wb") as f:
            pickle.dump(all_samples, f)
        print(f"\n  +{len(resultados)} muestras guardadas en checkpoint.")

        n_total = sum(len(v) for v in all_samples.values())
        print(f"  Muestras acumuladas: {n_total}  |  por clase:")
        for cls in CLASSES:
            n = len(all_samples[cls])
            if n:
                print(f"    {cls:<15} {n:3d}")

        if n_total >= 3:
            print("\n  Actualizando prototipos parciales...")
            prototypes_parcial = calcular_prototipos(all_samples)

    print(f"\n{'='*60}")
    print("  PROTOTIPOS FINALES:")
    prototypes = calcular_prototipos(all_samples)

    with open(output_path, "wb") as f:
        pickle.dump(prototypes, f)
    print(f"\n  PKL guardado: {output_path}")
    Path(checkpoint_path).unlink(missing_ok=True)

    return prototypes


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def _derive_stem(input_path, output_arg):
    """Deriva el nombre base de los PKLs."""
    if output_arg:
        return Path(output_arg).stem
    stem = Path(input_path).stem          # "veo_panoramico_banyoles" o "frame_top"
    parts = stem.replace("_top", "").replace("_bot", "").split("_")
    suffix = parts[-1] if len(parts) > 1 else stem
    return f"prototypes_{suffix}"


def _load_frames_from_images(top_path, bot_path):
    """
    Carga un par de imagenes (top + bot) ya extraidas con split_frame.py.
    Devuelve una lista de un solo elemento [(0, panoramic)] compatible con
    run_labeling_session.
    """
    top = cv2.imread(top_path)
    bot = cv2.imread(bot_path)
    if top is None:
        raise FileNotFoundError(f"No se pudo leer: {top_path}")
    if bot is None:
        raise FileNotFoundError(f"No se pudo leer: {bot_path}")
    if top.shape != bot.shape:
        bot = cv2.resize(bot, (top.shape[1], top.shape[0]))
    panoramic = np.vstack([top, bot])
    print(f"  Imagen top: {top_path}  ({top.shape[1]}x{top.shape[0]})")
    print(f"  Imagen bot: {bot_path}  ({bot.shape[1]}x{bot.shape[0]})")
    return [(0, panoramic)]


def _load_frames_from_panoramic(frame_path):
    """
    Carga un frame panoramico unico (ya apilado top+bot en una sola imagen).
    """
    img = cv2.imread(frame_path)
    if img is None:
        raise FileNotFoundError(f"No se pudo leer: {frame_path}")
    print(f"  Frame panoramico: {frame_path}  ({img.shape[1]}x{img.shape[0]})")
    return [(0, img)]


def main():
    parser = argparse.ArgumentParser(
        description="Genera prototipos de color LAB para clasificacion de equipos VEO.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # ── fuentes de entrada (mutuamente exclusivas) ────────────────────────────
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--video",   metavar="VIDEO",
                     help="video VEO panoramico (modo clasico)")
    src.add_argument("--top",     metavar="TOP_JPG",
                     help="imagen top de split_frame.py  (requiere --bot)")
    src.add_argument("--frame",   metavar="PANORAMIC_JPG",
                     help="frame panoramico unico (top+bot apilados)")

    parser.add_argument("--bot",     metavar="BOT_JPG",  default=None,
                        help="imagen bot de split_frame.py  (requerido con --top)")
    parser.add_argument("--model",   default=MODEL_PLAYERS,
                        help="modelo YOLO de jugadores")
    parser.add_argument("--output",  default=None,
                        help="nombre base del PKL  (ej: prototypes_banyoles)")
    parser.add_argument("--samples", type=int, default=8,
                        help="frames a etiquetar (solo modo --video)")
    parser.add_argument("--mode",    choices=["auto", "single", "dual"], default="auto",
                        help="auto/single/dual  (solo modo --video)")
    parser.add_argument("--bright-thresh", type=float, default=75.0)
    parser.add_argument("--min-delta",     type=float, default=30.0)
    parser.add_argument("--analyze-only",  action="store_true",
                        help="solo grafico de iluminacion, sin etiquetar (solo --video)")
    parser.add_argument("--resume",  action="store_true",
                        help="continuar desde checkpoint si existe")
    args = parser.parse_args()

    if args.top and not args.bot:
        parser.error("--top requiere tambien --bot")

    # ── determinar nombre base ────────────────────────────────────────────────
    input_ref = args.video or args.top or args.frame
    stem      = _derive_stem(input_ref, args.output)
    print(f"\nNombre base PKL: {stem}")
    print(f"\nCargando modelo YOLO...")
    model = YOLO(args.model)

    # ══════════════════════════════════════════════════════════════════════════
    #  MODO IMAGEN  (--top/--bot o --frame)
    # ══════════════════════════════════════════════════════════════════════════
    if args.top or args.frame:
        print(f"\n{'='*60}")
        print(f"  MODO IMAGEN — sesion unica")
        print(f"{'='*60}")

        if args.top:
            frames = _load_frames_from_images(args.top, args.bot)
        else:
            frames = _load_frames_from_panoramic(args.frame)

        output = f"{stem}.pkl"
        ckpt   = f"{stem}_checkpoint.pkl"
        run_labeling_session(frames, model, output, ckpt, resume=args.resume)

        print(f"\nListo. PKL guardado: {output}")
        print(f"En el notebook, pon:  PROTO_PATH = '{output}'")
        return

    # ══════════════════════════════════════════════════════════════════════════
    #  MODO VIDEO  (--video)
    # ══════════════════════════════════════════════════════════════════════════
    analysis = analyze_lighting_profile(
        args.video,
        n_samples=50,
        bright_thresh=args.bright_thresh,
        min_delta=args.min_delta,
        plot=True,
    )

    if args.analyze_only:
        return

    mode = analysis['mode'] if args.mode == 'auto' else args.mode
    fps  = analysis['fps']

    print(f"\n{'='*60}")
    print(f"  MODO VIDEO: {mode.upper()}")
    print(f"{'='*60}")

    if mode == 'single':
        cond   = analysis.get('condition', 'all') if args.mode == 'auto' else 'all'
        output = f"{stem}.pkl"
        ckpt   = f"{stem}_checkpoint.pkl"

        frames = sample_frames_for_condition(
            args.video, args.samples,
            condition=cond,
            bright_thresh=args.bright_thresh,
        )
        if not frames:
            print("Sin frames disponibles. Abortando.")
            return

        run_labeling_session(frames, model, output, ckpt, resume=args.resume)
        print(f"\nListo. PKL guardado: {output}")
        print(f"En el notebook, pon:  PROTO_PATH = '{output}'")

    else:  # dual
        trans   = analysis.get('transition_frame')
        total   = analysis['total']
        frac_d  = analysis.get('frac_day',   0.33)
        frac_n  = analysis.get('frac_night', 0.67)
        n_day   = max(3, round(args.samples * frac_d))
        n_night = max(3, round(args.samples * frac_n))
        t_trans = trans / fps / 60 if trans else 0

        out_day   = f"{stem}_day.pkl"
        out_night = f"{stem}_night.pkl"
        ckpt_day  = f"{stem}_day_checkpoint.pkl"
        ckpt_nght = f"{stem}_night_checkpoint.pkl"

        if trans:
            print(f"\n  Rango DIA  : frames 0–{trans}  ({t_trans:.1f} min)  [{n_day} frames]")
            print(f"  Rango NOCHE: frames {trans}–{total}  ({t_trans:.1f}–{total/fps/60:.1f} min)  [{n_night} frames]")

        print(f"\n{'='*60}")
        print(f"  SESION 1/2 — DIA  ({n_day} frames)")
        print(f"{'='*60}")
        frames_day = sample_frames_for_condition(
            args.video, n_day, condition='day',
            bright_thresh=args.bright_thresh,
            frame_range=analysis.get('day_range'),
        )
        if frames_day:
            run_labeling_session(frames_day, model, out_day, ckpt_day, resume=args.resume)
        else:
            print("  Sin frames de dia. Saltando sesion 1.")

        print(f"\n{'='*60}")
        print(f"  SESION 2/2 — NOCHE  ({n_night} frames)")
        print(f"{'='*60}")
        frames_night = sample_frames_for_condition(
            args.video, n_night, condition='night',
            bright_thresh=args.bright_thresh,
            frame_range=analysis.get('night_range'),
        )
        if frames_night:
            run_labeling_session(frames_night, model, out_night, ckpt_nght, resume=args.resume)
        else:
            print("  Sin frames de noche. Saltando sesion 2.")

        print(f"\n{'='*60}")
        print(f"  LISTO — 2 PKLs generados:")
        if Path(out_day).exists():   print(f"    {out_day}")
        if Path(out_night).exists(): print(f"    {out_night}")
        print(f"\n  En el notebook (c2):")
        print(f"    PROTO_DAY_PATH   = '{out_day}'")
        print(f"    PROTO_NIGHT_PATH = '{out_night}'")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
