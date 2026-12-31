# ═══════════════════════════════════════════════════════════
#  BUCLE PRINCIPAL DE PROCESADO
#  ByteTrack x2 camaras → seam dedup → KalmanFieldTracker
#  Balón con Kalman · Trayectorias · Heatmaps · Stats
# ═══════════════════════════════════════════════════════════

# ---------- Inicializacion --------------------------------------------------

tracker = KalmanFieldTracker(fps=FPS,
                              max_dist_m=TRACK_MAX_DIST_M,
                              window_s=TRACK_WINDOW_S)

# Heatmaps: cuadricula por clase (campo en metros, resolución ESCALA px/m)
HM_W = int(L_M * ESCALA)
HM_H = int(A_M * ESCALA)
heatmaps = {cls: np.zeros((HM_H, HM_W), dtype=np.float32)
            for cls in CLASSES_ORDER}
heatmap_ball = np.zeros((HM_H, HM_W), dtype=np.float32)

# Registros tabulares
frame_records = []   # [{frame, gid, cls, x_m, y_m, conf, speed_ms, cam}]
ball_records  = []   # [{frame, x_m, y_m, conf}]

# ── Seam deduplication ────────────────────────────────────────────────────
def _unify_seam(dets_a, dets_b, cut_x, margin=SEAM_MARGIN_M,
                fusion_thr=SEAM_FUSION_M):
    """
    Fusiona detecciones de Cam A y Cam B eliminando duplicados
    en la franja de solapamiento (±margin metros alrededor de cut_x).

    - Detecciones fuera de la zona de solapamiento: pasan directamente.
    - En la zona: asignacion greedy por distancia en metros.
      Si d < fusion_thr → se promedian las posiciones y se queda
      la clase con mayor confianza.
    - Compatibilidad de claves: adapta dict de _track_half
      ('pos_m', 'cls', 'conf') al formato de unify_cameras.
    """
    from scipy.spatial.distance import cdist as _cdist

    finales = []

    # Zonas sin solapamiento
    zone_a_only = [d for d in dets_a
                   if d['pos_m'] is not None and d['pos_m'][0] < cut_x - margin]
    zone_b_only = [d for d in dets_b
                   if d['pos_m'] is not None and d['pos_m'][0] > cut_x + margin]
    finales.extend(zone_a_only)
    finales.extend(zone_b_only)

    # Zona de solapamiento
    front_a = [d for d in dets_a
               if d['pos_m'] is not None
               and abs(d['pos_m'][0] - cut_x) <= margin]
    front_b = [d for d in dets_b
               if d['pos_m'] is not None
               and abs(d['pos_m'][0] - cut_x) <= margin]

    if not front_a and not front_b:
        return finales

    if not front_a:
        finales.extend(front_b)
        return finales
    if not front_b:
        finales.extend(front_a)
        return finales

    pts_a = np.array([d['pos_m'] for d in front_a], dtype=np.float32)
    pts_b = np.array([d['pos_m'] for d in front_b], dtype=np.float32)
    D     = _cdist(pts_a, pts_b)

    used_a, used_b = set(), set()
    while True:
        mask  = np.ones_like(D, dtype=bool)
        for i in used_a: mask[i, :] = False
        for j in used_b: mask[:, j] = False
        if not mask.any():
            break
        d_min = D[mask].min()
        if d_min >= fusion_thr:
            break
        coords = np.argwhere((D == d_min) & mask)
        i, j   = int(coords[0, 0]), int(coords[0, 1])
        used_a.add(i); used_b.add(j)
        da, db = front_a[i], front_b[j]
        # Fusion: media de posiciones, clase de mayor conf, conf maxima
        px = (da['pos_m'][0] + db['pos_m'][0]) / 2.0
        py = (da['pos_m'][1] + db['pos_m'][1]) / 2.0
        merged = dict(da)
        merged['pos_m'] = (px, py)
        merged['cam']   = 'AB'
        if da['cls'] != db['cls']:
            merged['cls']  = da['cls'] if da['conf'] >= db['conf'] else db['cls']
        merged['conf'] = max(da['conf'], db['conf'])
        finales.append(merged)

    # Residuos: los que no se emparejaron
    for i, d in enumerate(front_a):
        if i not in used_a:
            finales.append(d)
    for j, d in enumerate(front_b):
        if j not in used_b:
            finales.append(d)

    return finales


# ── NMS global post-unificacion ───────────────────────────────────────────
def _global_nms(dets, min_dist=GLOBAL_NMS_M, max_dets=MAX_DETS_FRAME):
    """
    Elimina detecciones duplicadas que escaparon al seam dedup.
    Algoritmo: ordena por confianza descendente; descarta cualquier det
    que este a menos de min_dist metros de una ya aceptada.
    Finalmente limita a max_dets (= 26 = 11+11+ref+3 margen).

    Razon para 35-68 IDs: YOLO detecta espectadores/banquillo/fotografos
    cerca de las lineas de banda, y la homografia los proyecta dentro
    del area de campo extendida (-5m, L_M+5m). Con filtro estricto
    (0..L_M, 0..A_M) + NMS + cap → bajamos a 22-26 por frame.
    """
    # Solo dets con posicion valida DENTRO del campo (sin margen extra)
    valid = [d for d in dets
             if d['pos_m'] is not None
             and 0.0 <= d['pos_m'][0] <= L_M
             and 0.0 <= d['pos_m'][1] <= A_M]
    # Ordenar por confianza descendente
    valid = sorted(valid, key=lambda d: -d['conf'])

    kept, kept_pos = [], []
    for d in valid:
        p = np.array(d['pos_m'], dtype=np.float32)
        too_close = any(np.linalg.norm(p - q) < min_dist for q in kept_pos)
        if not too_close:
            kept.append(d)
            kept_pos.append(p)
        if len(kept) >= max_dets:
            break
    return kept


# ── Deteccion en una mitad del frame ─────────────────────────────────────
def _track_half(model, half_img, H, conf=CONF_THRESH):
    """ByteTrack en una mitad; devuelve lista de dets con pos en metros.
    Ahora incluye 'color_desc' (descriptor BGR medio del torso) para
    Re-ID por apariencia en KalmanFieldTracker v2.
    """
    results = model.track(half_img, persist=True, tracker='bytetrack.yaml',
                          conf=conf, verbose=False)
    dets = []
    if results and results[0].boxes is not None:
        boxes = results[0].boxes
        for box in boxes:
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            conf_val = float(box.conf[0])
            crop = half_img[max(0,int(y1)):int(y2), max(0,int(x1)):int(x2)]
            if crop.size == 0:
                continue
            torso    = get_torso_crop(crop)
            cls_name, _ = classify_player(torso, protos)

            # Descriptor de color para Re-ID (media BGR del torso filtrada)
            _, color_mean, _ = get_player_color(torso)

            cx_px = (x1 + x2) / 2.0
            cy_px = float(y2)
            try:
                xm, ym = pixel_to_field(cx_px, cy_px, H)
            except Exception:
                xm, ym = None, None
            dets.append({
                'bbox_px':    (int(x1), int(y1), int(x2), int(y2)),
                'conf':       conf_val,
                'cls':        cls_name,
                'pos_m':      (xm, ym) if xm is not None else None,
                'color_desc': color_mean.tolist(),
            })
    return dets


# ── Deteccion de balon ────────────────────────────────────────────────────
_ball_model = None
_ball_available = False
if os.path.exists(MODEL_BALL):
    try:
        _ball_model   = YOLO(MODEL_BALL)
        _ball_available = True
        print(f"Modelo de balon cargado: {MODEL_BALL}")
    except Exception as _e:
        print(f"AVISO: no se pudo cargar modelo balon ({_e})")
else:
    print(f"AVISO: modelo de balon no encontrado ({MODEL_BALL}) — se omite")

# Kalman para el balon (1D en cada coordenada)
_ball_kf = cv2.KalmanFilter(4, 2)
_ball_kf.transitionMatrix = np.array(
    [[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]], dtype=np.float32)
_ball_kf.measurementMatrix = np.array([[1,0,0,0],[0,1,0,0]], dtype=np.float32)
_ball_kf.processNoiseCov   = np.diag([0.1, 0.1, 1.0, 1.0]).astype(np.float32)
_ball_kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.5
_ball_kf.errorCovPost = np.eye(4, dtype=np.float32)
_ball_initialized = False


def _detect_ball(frame, H_a, H_b, conf=CONF_BALL):
    """Detecta el balon en ambas mitades; devuelve (xm, ym, conf) o None."""
    global _ball_initialized
    if not _ball_available:
        return None

    best_det = None
    for half, H, offset_y in [
        (frame[:HALF_H, :],  H_a, 0),
        (frame[HALF_H:,  :], H_b, HALF_H),
    ]:
        res = _ball_model.predict(half, conf=conf, verbose=False)
        if not res or res[0].boxes is None:
            continue
        for box in res[0].boxes:
            bc = float(box.conf[0])
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            cx  = (x1 + x2) / 2.0
            cy  = (y1 + y2) / 2.0
            try:
                xm, ym = pixel_to_field(cx, cy, H)
                if not (-5 <= xm <= L_M + 5 and -5 <= ym <= A_M + 5):
                    continue
            except Exception:
                continue
            if best_det is None or bc > best_det[2]:
                best_det = (xm, ym, bc)

    if best_det is None:
        # Predecir con Kalman si ya esta inicializado
        if _ball_initialized:
            s = _ball_kf.predict()
            return (float(s[0, 0]), float(s[1, 0]), 0.0)
        return None

    # Corregir Kalman
    if not _ball_initialized:
        _ball_kf.statePost = np.array(
            [[best_det[0]], [best_det[1]], [0.0], [0.0]], dtype=np.float32)
        _ball_initialized = True
    else:
        _ball_kf.predict()
    meas = np.array([[best_det[0]], [best_det[1]]], dtype=np.float32)
    _ball_kf.correct(meas)
    s = _ball_kf.statePost
    return (float(s[0, 0]), float(s[1, 0]), best_det[2])


# ── Bucle principal ───────────────────────────────────────────────────────
cap = cv2.VideoCapture(VIDEO_PATH)
cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)

# BrightnessState: rolling average + hysteresis evita cambios de PKL espúreos
_bright_state = BrightnessState(
    thresh_high=BRIGHT_THRESH + 5.0,
    thresh_low =BRIGHT_THRESH - 5.0,
    window=7,
)
_last_cond = '?'

n_processed = 0
print(f"Procesando {N_FRAMES} frames [{START_FRAME}–{END_FRAME}]…")
print(f"  Balon: {'SI' if _ball_available else 'NO (modelo no encontrado)'}  |  "
      f"Seam fusion: {SEAM_FUSION_M} m  |  Classify threshold: {CLASSIFY_MAX_SCORE}")

while n_processed < N_FRAMES:
    ret, frame = cap.read()
    if not ret:
        break

    frame_idx = START_FRAME + n_processed
    cam_a = frame[:HALF_H, :]
    cam_b = frame[HALF_H:,  :]

    # Actualizar PKL con suavizado + histéresis
    protos, cond = select_protos(frame, protos_day, protos_night, state=_bright_state)
    if cond != _last_cond:
        print(f"\n  [frame {frame_idx}] Condición de luz: {_last_cond} → {cond}"
              f"  (brillo_avg={_bright_state.avg_brightness:.1f})")
        _last_cond = cond

    # Detectar + ByteTrack en cada mitad
    dets_a = _track_half(model_A, cam_a, H_a)
    dets_b = _track_half(model_B, cam_b, H_b)

    # Fusionar con deduplicacion en la costura
    unified = _unify_seam(
        [{**d, 'cam': 'A'} for d in dets_a],
        [{**d, 'cam': 'B'} for d in dets_b],
        cut_x=LIMITE_X,
    )

    # NMS global: elimina duplicados residuales + cap de jugadores
    # (filtra espectadores/banquillo proyectados dentro del campo)
    unified = _global_nms(unified)

    # Re-ID global con Kalman
    tracked = tracker.update(frame_idx, unified)

    # Balón
    ball_det = _detect_ball(frame, H_a, H_b)

    # Acumular heatmaps y registros
    for d in tracked:
        if d['pos_m'] is None:
            continue
        xm, ym = d['pos_m']
        if not (0 <= xm <= L_M and 0 <= ym <= A_M):
            continue
        cls = d['cls']
        px  = int(np.clip(xm * ESCALA, 0, HM_W - 1))
        py  = int(np.clip(ym * ESCALA, 0, HM_H - 1))
        if cls in heatmaps:
            heatmaps[cls][py, px] += 1.0
        frame_records.append({
            'frame':    frame_idx,
            'gid':      d['gid'],
            'cls':      cls,
            'x_m':      round(xm, 2),
            'y_m':      round(ym, 2),
            'conf':     round(d['conf'], 3),
            'speed_ms': round(d.get('speed_ms', 0.0), 2),
            'cam':      d.get('cam', '?'),
        })

    if ball_det is not None:
        bxm, bym, bconf = ball_det
        if 0 <= bxm <= L_M and 0 <= bym <= A_M:
            bpx = int(np.clip(bxm * ESCALA, 0, HM_W - 1))
            bpy = int(np.clip(bym * ESCALA, 0, HM_H - 1))
            heatmap_ball[bpy, bpx] += 1.0
            ball_records.append({
                'frame': frame_idx,
                'x_m':   round(bxm, 2),
                'y_m':   round(bym, 2),
                'conf':  round(bconf, 3),
            })

    n_processed += 1
    if n_processed % 150 == 0 or n_processed == N_FRAMES:
        pct    = 100 * n_processed / N_FRAMES
        unkn   = sum(1 for r in frame_records if r['frame'] == frame_idx
                     and r['cls'] == 'unknown')
        print(f"  [{pct:5.1f}%]  frame {frame_idx}  |  "
              f"IDs activos: {len(tracker.active_ids())}  |  "
              f"unknown: {unkn}  |  registros: {len(frame_records)}")

cap.release()

# ── DataFrame ─────────────────────────────────────────────────────────────
df      = pd.DataFrame(frame_records)
df_ball = pd.DataFrame(ball_records)

if len(df):
    df['time_s'] = (df['frame'] - START_FRAME) / FPS
if len(df_ball):
    df_ball['time_s'] = (df_ball['frame'] - START_FRAME) / FPS

print(f"\nProcesado completado.")
print(f"  Frames procesados : {n_processed}")
print(f"  Registros jugadores: {len(df)}  |  IDs unicos: "
      f"{df['gid'].nunique() if len(df) else 0}")
print(f"  Registros balon   : {len(df_ball)}")
if len(df):
    cls_counts = df.groupby('cls').size()
    print(f"  Distribucion de clases:\n{cls_counts.to_string()}")
    unk_pct = 100 * cls_counts.get('unknown', 0) / len(df)
    print(f"  Detecciones 'unknown': {unk_pct:.1f}%  "
          f"(ideal < 5%; si > 15%, revisar PKL o CLASSIFY_MAX_SCORE)")
