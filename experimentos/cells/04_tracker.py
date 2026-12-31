# ═══════════════════════════════════════════════════════════
#  TRACKER GLOBAL DE CAMPO — KalmanFieldTracker v2
#
#  Mejoras sobre v1:
#    · Color Re-ID: cuando un track lleva >GAP_COLOR frames sin
#      deteccion, se añade distancia de color al coste de asociacion.
#      Esto evita que un jugador reenganchado cree un ID nuevo.
#    · Penalizacion de clase solo se aplica a tracks con suficientes
#      hits (no a tracks recien creados, que aun no tienen clase fiable).
#    · Umbral de creacion de nuevos tracks: solo se crea un ID nuevo
#      si la deteccion no es 'unknown' O lleva >MIN_CONF frames sin
#      asociarse (evita ghost tracks de detecciones dudosas).
# ═══════════════════════════════════════════════════════════

# ── Parametros de Re-ID por color ──────────────────────────
GAP_COLOR_FRAMES = 10   # frames sin deteccion antes de activar Re-ID color
COLOR_WEIGHT_M   = 3.0  # peso maximo del coste de color (en metros equivalentes)
MIN_HITS_CLASS   = 8    # hits minimos para aplicar penalizacion de clase
# Un track 'unknown' solo crea ID nuevo si su confianza de deteccion es alta
MIN_CONF_NEW_UNKNOWN = 0.55   # conf > umbral → crear ID aunque sea unknown


class _KFTrack:
    """
    Track individual con filtro de Kalman 2D [x, y, vx, vy].
    Ahora guarda tambien el descriptor de color medio del jugador
    para Re-ID por apariencia cuando hay gap temporal.
    """
    def __init__(self, gid, pos_m, cls, conf, frame_idx, color_desc=None):
        self.gid        = gid
        self.conf       = conf
        self.last_frame = frame_idx
        self.created    = frame_idx
        self.hits       = 1
        self.class_history = defaultdict(int)
        self.class_history[cls] += 1
        self.cls = cls

        # Descriptor de color (vector BGR de 3 componentes, media rodante)
        # Se actualiza como media exponencial para adaptarse a cambios de luz
        self.color_desc = np.array(color_desc, dtype=np.float32) \
                          if color_desc is not None else None
        self._color_alpha = 0.15   # tasa de actualizacion (EMA)

        # Kalman 4D: estado [x, y, vx, vy], observacion [x, y]
        dt = 1.0
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.transitionMatrix = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1,  0],
            [0, 0, 0,  1],
        ], dtype=np.float32)
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float32)
        self.kf.processNoiseCov = np.diag(
            [0.05, 0.05, 0.5, 0.5]).astype(np.float32)
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.3
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)
        self.kf.statePost = np.array(
            [[pos_m[0]], [pos_m[1]], [0.0], [0.0]], dtype=np.float32)

    def predict(self):
        s = self.kf.predict()
        return np.array([float(s[0, 0]), float(s[1, 0])], dtype=np.float32)

    def correct(self, pos_m, cls, conf, frame_idx, color_desc=None):
        meas = np.array([[pos_m[0]], [pos_m[1]]], dtype=np.float32)
        self.kf.correct(meas)
        self.last_frame = frame_idx
        self.hits      += 1
        self.conf       = conf
        if cls != 'unknown':
            self.class_history[cls] += 1
            self.cls = max(self.class_history.items(),
                           key=lambda kv: kv[1])[0]
        # Actualizar descriptor de color con EMA
        if color_desc is not None:
            c = np.array(color_desc, dtype=np.float32)
            if self.color_desc is None:
                self.color_desc = c
            else:
                self.color_desc = ((1 - self._color_alpha) * self.color_desc
                                   + self._color_alpha * c)

    def color_dist(self, color_desc):
        """Distancia euclidea normalizada al descriptor de color almacenado."""
        if self.color_desc is None or color_desc is None:
            return 0.0   # sin info de color, no penalizar
        c = np.array(color_desc, dtype=np.float32)
        raw = float(np.linalg.norm(self.color_desc - c))
        # Normalizar a [0, COLOR_WEIGHT_M]:
        # distancia BGR maxima es sqrt(3)*255 ≈ 441
        return min(raw / 441.0 * COLOR_WEIGHT_M, COLOR_WEIGHT_M)

    @property
    def pos(self):
        return np.array([float(self.kf.statePost[0, 0]),
                         float(self.kf.statePost[1, 0])], dtype=np.float32)

    @property
    def velocity(self):
        return np.array([float(self.kf.statePost[2, 0]),
                         float(self.kf.statePost[3, 0])], dtype=np.float32)

    @property
    def speed_ms(self):
        return float(np.linalg.norm(self.velocity)) * FPS


# ══════════════════════════════════════════════════════════════════
class KalmanFieldTracker:
    """
    Tracker global multi-camara basado en posicion de campo.

    v2: añade Re-ID por apariencia de color cuando hay gap temporal
    y controla la creacion de ghost tracks de detecciones 'unknown'.
    """

    def __init__(self, fps=30.0, max_dist_m=TRACK_MAX_DIST_M,
                 window_s=TRACK_WINDOW_S, class_weight=TRACK_CLASS_W):
        self._next_id    = 1
        self._tracks     = {}
        self.fps         = fps
        self.max_dist    = max_dist_m
        self.window      = int(fps * window_s)
        self.class_weight = class_weight
        self.history     = defaultdict(list)

    def update(self, frame_idx, unified_dets):
        """
        unified_dets: lista de dicts con 'pos_m', 'cls', 'conf', 'cam'
                      y opcionalmente 'color_desc' (descriptor BGR medio)

        Returns lista de dicts + 'gid', 'cls' (votada), 'speed_ms'.
        """
        # 1. Expirar tracks sin actividad
        expired = [gid for gid, tr in self._tracks.items()
                   if frame_idx - tr.last_frame > self.window]
        for gid in expired:
            del self._tracks[gid]

        valid_dets = [d for d in unified_dets if d.get('pos_m') is not None]

        if not self._tracks or not valid_dets:
            result = []
            for d in valid_dets:
                if not self._should_create(d):
                    continue
                gid = self._new_track(frame_idx, d)
                result.append({**d, 'gid': gid,
                               'cls': self._tracks[gid].cls,
                               'speed_ms': 0.0})
            return result

        # 2. Prediccion de todos los tracks activos
        track_ids = list(self._tracks.keys())
        pred_pos  = {gid: self._tracks[gid].predict() for gid in track_ids}

        # 3. Matriz de coste
        det_pos   = [np.array(d['pos_m'], dtype=np.float32) for d in valid_dets]
        det_cls   = [d['cls'] for d in valid_dets]
        det_color = [d.get('color_desc') for d in valid_dets]

        cost = np.full((len(valid_dets), len(track_ids)), np.inf)
        for i, (dp, dc, dcolor) in enumerate(
                zip(det_pos, det_cls, det_color)):
            for j, gid in enumerate(track_ids):
                tr   = self._tracks[gid]
                dist = float(np.linalg.norm(dp - pred_pos[gid]))
                if dist > self.max_dist:
                    continue

                # Penalizacion de clase (solo tracks consolidados)
                class_pen = 0.0
                if (dc != 'unknown' and dc != tr.cls
                        and tr.hits >= MIN_HITS_CLASS):
                    class_pen = self.class_weight

                # Penalizacion de color (solo cuando hay gap temporal)
                color_pen = 0.0
                gap = frame_idx - tr.last_frame
                if gap >= GAP_COLOR_FRAMES:
                    color_pen = tr.color_dist(dcolor)

                cost[i, j] = dist + class_pen + color_pen

        # 4. Asignacion greedy (Hungarian simplificado)
        assigned_dets = {}
        assigned_ids  = set()
        while True:
            if cost.size == 0 or cost.min() == np.inf:
                break
            idx = np.unravel_index(np.argmin(cost), cost.shape)
            i, j = int(idx[0]), int(idx[1])
            if cost[i, j] == np.inf:
                break
            gid = track_ids[j]
            assigned_dets[i] = gid
            assigned_ids.add(j)
            cost[i, :] = np.inf
            cost[:, j] = np.inf

        # 5. Actualizar / crear
        result = []
        for i, d in enumerate(valid_dets):
            if i in assigned_dets:
                gid = assigned_dets[i]
                self._tracks[gid].correct(
                    d['pos_m'], d['cls'], d['conf'], frame_idx,
                    color_desc=d.get('color_desc'))
            else:
                # Deteccion sin match: ¿crear nuevo track?
                if not self._should_create(d):
                    continue
                gid = self._new_track(frame_idx, d)

            voted_cls = self._tracks[gid].cls
            speed     = self._tracks[gid].speed_ms
            self._record(gid, frame_idx, d['pos_m'], voted_cls)
            result.append({**d, 'gid': gid,
                           'cls': voted_cls, 'speed_ms': speed})

        # 6. Avanzar prediccion de tracks no detectados
        for j, gid in enumerate(track_ids):
            if j not in assigned_ids:
                self._tracks[gid].predict()

        return result

    # ── Helpers ────────────────────────────────────────────────────
    def _should_create(self, d):
        """
        Evita crear IDs para detecciones 'unknown' de baja confianza.
        Estas son la fuente principal de ghost tracks (espectadores,
        lineas, sombras proyectadas dentro del campo).
        """
        if d['cls'] != 'unknown':
            return True
        return d.get('conf', 0.0) >= MIN_CONF_NEW_UNKNOWN

    def _new_track(self, frame_idx, d):
        gid = self._next_id
        self._next_id += 1
        self._tracks[gid] = _KFTrack(
            gid, d['pos_m'], d['cls'], d['conf'], frame_idx,
            color_desc=d.get('color_desc'))
        self._record(gid, frame_idx, d['pos_m'], self._tracks[gid].cls)
        return gid

    def _record(self, gid, frame_idx, pos_m, cls):
        speed = self._tracks[gid].speed_ms if gid in self._tracks else 0.0
        self.history[gid].append(
            (frame_idx, float(pos_m[0]), float(pos_m[1]),
             cls, round(speed, 2)))

    def get_trajectory(self, gid):
        return self.history.get(gid, [])

    def active_ids(self):
        return list(self._tracks.keys())

    def get_speed(self, gid):
        tr = self._tracks.get(gid)
        return tr.speed_ms if tr else 0.0
