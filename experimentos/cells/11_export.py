# ═══════════════════════════════════════════════════════════
#  EXPORTACION
#  CSV de trayectorias · Video anotado (opcional)
# ═══════════════════════════════════════════════════════════

import os as _os

# ── 1. CSV de trayectorias ────────────────────────────────────────────────
CSV_PATH = f"tracking_{Path(VIDEO_PATH).stem}_f{START_FRAME}-{END_FRAME}.csv"

if len(df):
    df.to_csv(CSV_PATH, index=False)
    print(f"CSV guardado: {CSV_PATH}  ({len(df)} filas, {df['gid'].nunique()} IDs)")
else:
    print("Sin datos — CSV no generado.")

# ── 2. Video anotado (opcional — puede tardar varios minutos) ─────────────
EXPORT_VIDEO = False   # Cambia a True para exportar

if EXPORT_VIDEO and len(df):
    OUT_VIDEO = f"tracking_{Path(VIDEO_PATH).stem}_f{START_FRAME}-{END_FRAME}.mp4"
    _fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    _out    = cv2.VideoWriter(OUT_VIDEO, _fourcc, FPS, (VID_W, VID_H))

    cap_exp = cv2.VideoCapture(VIDEO_PATH)
    cap_exp.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)

    print(f"Exportando video anotado → {OUT_VIDEO}  ({N_FRAMES} frames)…")
    for _fi in range(N_FRAMES):
        _ret, _frame = cap_exp.read()
        if not _ret:
            break
        _fidx = START_FRAME + _fi
        _protos_e = select_protos(_frame, protos_day, protos_night)

        # Anotar Cam A
        _cam_a = _frame[:HALF_H, :]
        _res_a = model_A.predict(_cam_a, conf=CONF_THRESH, verbose=False)
        if _res_a and _res_a[0].boxes is not None:
            for _box in _res_a[0].boxes:
                _x1, _y1, _x2, _y2 = [int(v) for v in _box.xyxy[0]]
                _crop = _cam_a[max(0,_y1):_y2, max(0,_x1):_x2]
                if _crop.size == 0: continue
                _cn, _ = classify_player(get_torso_crop(_crop), _protos_e)
                _bgr   = COLOR_MAP_BGR.get(_cn, (200, 200, 200))
                cv2.rectangle(_frame, (_x1, _y1), (_x2, _y2), _bgr, 2)
                # Buscar gid
                _df_row = df[(df['frame'] == _fidx) & (df['cam'] == 'A')]
                if len(_df_row):
                    _cx = (_x1+_x2)/2; _cy = float(_y2)
                    try: _xm, _ym = pixel_to_field(_cx, _cy, H_a)
                    except: _xm, _ym = None, None
                    if _xm:
                        _dists = np.sqrt((_df_row['x_m']-_xm)**2 + (_df_row['y_m']-_ym)**2)
                        if _dists.min() < 3.0:
                            _gid = int(_df_row.iloc[_dists.argmin()]['gid'])
                            cv2.putText(_frame, f"#{_gid}", (_x1, _y1-5),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, _bgr, 2)

        # Anotar Cam B (mismo patron, offset Y)
        _cam_b = _frame[HALF_H:, :]
        _res_b = model_B.predict(_cam_b, conf=CONF_THRESH, verbose=False)
        if _res_b and _res_b[0].boxes is not None:
            for _box in _res_b[0].boxes:
                _x1, _y1, _x2, _y2 = [int(v) for v in _box.xyxy[0]]
                _y1o, _y2o = _y1 + HALF_H, _y2 + HALF_H   # offset en frame completo
                _crop = _cam_b[max(0,_y1):_y2, max(0,_x1):_x2]
                if _crop.size == 0: continue
                _cn, _ = classify_player(get_torso_crop(_crop), _protos_e)
                _bgr   = COLOR_MAP_BGR.get(_cn, (200, 200, 200))
                cv2.rectangle(_frame, (_x1, _y1o), (_x2, _y2o), _bgr, 2)

        _out.write(_frame)
        if (_fi + 1) % 150 == 0:
            print(f"  {100*(_fi+1)/N_FRAMES:.0f}%  frame {_fidx}")

    cap_exp.release()
    _out.release()
    print(f"Video exportado: {OUT_VIDEO}  ({_os.path.getsize(OUT_VIDEO)//1024} KB)")

elif EXPORT_VIDEO:
    print("Sin datos de tracking — exportacion cancelada.")
else:
    print("Exportacion de video desactivada (EXPORT_VIDEO=False).")
