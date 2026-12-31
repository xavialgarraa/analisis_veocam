import json, sys
sys.stdout.reconfigure(encoding='utf-8')

with open('veo_banyoles_pipeline.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

def get_src(c):
    s = c.get('source', '')
    return ''.join(s) if isinstance(s, list) else s

fixed = []

for c in nb['cells']:
    cid = c.get('id', '')
    src = get_src(c)

    # ── c2: rutas day/night + BRIGHT_THRESH ──────────────────────────────────
    if cid == 'c2':
        old = 'PROTO_PATH    = "prototypes_banyoles.pkl"'
        new = (
            'PROTO_PATH       = "prototypes_banyoles.pkl"      # fallback/legacy\n'
            'PROTO_DAY_PATH   = "prototypes_banyoles_day.pkl"   # --condition day\n'
            'PROTO_NIGHT_PATH = "prototypes_banyoles_night.pkl" # --condition night\n'
            'BRIGHT_THRESH    = 75.0   # umbral brillo dia/noche (0-255)'
        )
        if old in src:
            src = src.replace(old, new)
            fixed.append('c2')
        else:
            print(f'WARN c2: patron no encontrado')

    # ── c4: detect_lighting + select_protos ──────────────────────────────────
    if cid == 'c4':
        insert_before = 'class GrassHueTracker:'
        addition = (
            '\n'
            '# --- DETECCION CONDICION DE LUZ ---------------------------------\n'
            '\n'
            'def detect_lighting(frame, bright_thresh=None):\n'
            '    """Devuelve day o night segun brillo medio del frame."""\n'
            '    thresh = bright_thresh if bright_thresh is not None else BRIGHT_THRESH\n'
            '    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)\n'
            '    return "day" if np.mean(gray) > thresh else "night"\n'
            '\n'
            '\n'
            'def select_protos(frame, protos_day, protos_night, bright_thresh=None):\n'
            '    """\n'
            '    Selecciona el PKL correcto segun iluminacion del frame.\n'
            '    Si un PKL no esta disponible (None), usa el otro como fallback.\n'
            '    """\n'
            '    if protos_day is None and protos_night is None:\n'
            '        raise ValueError("Ningun PKL cargado")\n'
            '    if protos_day is None:   return protos_night\n'
            '    if protos_night is None: return protos_day\n'
            '    cond = detect_lighting(frame, bright_thresh)\n'
            '    return protos_day if cond == "day" else protos_night\n'
            '\n'
            '\n'
        )
        if insert_before in src:
            src = src.replace(insert_before, addition + insert_before)
            fixed.append('c4')
        else:
            print('WARN c4: GrassHueTracker no encontrado')

    # ── c8: cargar ambos PKL ──────────────────────────────────────────────────
    if cid == 'c8':
        old = (
            "model      = YOLO(MODEL_PLAYERS)\n"
            "model_ball = YOLO(MODEL_BALL)\n"
            "H_a        = np.load(H_A_PATH)\n"
            "H_b        = np.load(H_B_PATH)\n"
            "protos     = pickle.load(open(PROTO_PATH,'rb'))"
        )
        new = (
            "model      = YOLO(MODEL_PLAYERS)\n"
            "model_ball = YOLO(MODEL_BALL)\n"
            "H_a        = np.load(H_A_PATH)\n"
            "H_b        = np.load(H_B_PATH)\n"
            "\n"
            "# --- Cargar PKL dual (dia / noche) con fallback ------------------\n"
            "import os as _os\n"
            "protos_day   = pickle.load(open(PROTO_DAY_PATH,   'rb')) if _os.path.exists(PROTO_DAY_PATH)   else None\n"
            "protos_night = pickle.load(open(PROTO_NIGHT_PATH, 'rb')) if _os.path.exists(PROTO_NIGHT_PATH) else None\n"
            "protos_legacy= pickle.load(open(PROTO_PATH,       'rb')) if _os.path.exists(PROTO_PATH)       else None\n"
            "\n"
            "if protos_day is None and protos_night is None:\n"
            "    print('AVISO: sin PKL dia/noche, usando legacy')\n"
            "    protos_day = protos_night = protos_legacy\n"
            "else:\n"
            "    if protos_day   is None: print('AVISO: sin PKL dia  -> fallback noche')\n"
            "    if protos_night is None: print('AVISO: sin PKL noche -> fallback dia')\n"
            "\n"
            "protos = protos_day or protos_night  # placeholder hasta leer frame\n"
            "print(f\"PKL dia:   {'OK' if protos_day   else 'NO'}  ({PROTO_DAY_PATH})\")\n"
            "print(f\"PKL noche: {'OK' if protos_night else 'NO'}  ({PROTO_NIGHT_PATH})\")"
        )
        if old in src:
            src = src.replace(old, new)
            fixed.append('c8')
        else:
            print('WARN c8: patron no encontrado')
            for line in src.split('\n'):
                if 'protos' in line and 'pickle' in line:
                    print('  ->', repr(line))

    # ── c9: detect + select al cargar el frame ───────────────────────────────
    if cid == 'c9':
        old = 'print(f"Limite automático: {LIMITE_X:.2f} m")'
        new = (
            'print(f"Limite automatico: {LIMITE_X:.2f} m")\n'
            '\n'
            '# --- Auto-seleccionar PKL segun iluminacion del frame -----------\n'
            'protos  = select_protos(frame_raw, protos_day, protos_night)\n'
            '_cond   = detect_lighting(frame_raw)\n'
            '_bright = float(np.mean(cv2.cvtColor(frame_raw, cv2.COLOR_BGR2GRAY)))\n'
            'print(f"Condicion: {_cond.upper()}  brillo={_bright:.1f}  -> usando PKL_{_cond}")'
        )
        if old in src:
            src = src.replace(old, new)
            fixed.append('c9')
        else:
            print('WARN c9: patron no encontrado')

    # ── c11: comentario sobre protos ya seleccionado ─────────────────────────
    if cid == 'c11':
        old = (
            "result = process_frame_dual(\n"
            "    frame_raw, H_a, H_b, model, model_ball, protos,\n"
            "    grass_tracker, LIMITE_X, frame_idx=FRAME_IDX,\n"
            "    longitud_m=L_M, anchura_m=A_M, conf_thresh=CONF_THRESH,\n"
            ")"
        )
        new = (
            "# protos seleccionado automaticamente en c9 segun brillo del frame\n"
            "result = process_frame_dual(\n"
            "    frame_raw, H_a, H_b, model, model_ball, protos,\n"
            "    grass_tracker, LIMITE_X, frame_idx=FRAME_IDX,\n"
            "    longitud_m=L_M, anchura_m=A_M, conf_thresh=CONF_THRESH,\n"
            ")"
        )
        if old in src:
            src = src.replace(old, new)
            fixed.append('c11')
        else:
            print('WARN c11: patron no encontrado')

    # ── c14: select_protos por frame dentro del bucle ─────────────────────────
    if cid == 'c14':
        # Buscar la llamada a process_frame_dual dentro del bucle
        old = (
            "        res = process_frame_dual(frame, H_a, H_b, model, model_ball,\n"
            "                                 class_prototypes, grass_tr, limite_x,"
        )
        new = (
            "        # Seleccionar PKL dia/noche segun iluminacion del frame\n"
            "        _protos_f = select_protos(frame, protos_day, protos_night)\n"
            "        res = process_frame_dual(frame, H_a, H_b, model, model_ball,\n"
            "                                 _protos_f, grass_tr, limite_x,"
        )
        if old in src:
            src = src.replace(old, new)
            fixed.append('c14')
        else:
            print('WARN c14: patron no encontrado, buscando...')
            for i, line in enumerate(src.split('\n')):
                if 'process_frame_dual' in line:
                    print(f'  [{i}] {repr(line)}')

    c['source'] = src

print('Fixes aplicados:', fixed)
with open('veo_banyoles_pipeline.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print('Guardado.')
