# ═══════════════════════════════════════════════════════════
#  CARGA DE MODELOS, HOMOGRAFIAS Y PKLs
# ═══════════════════════════════════════════════════════════

# --- Modelos YOLO (2 instancias independientes: una por camara) ----------
model_A = YOLO(MODEL_PLAYERS)
model_B = YOLO(MODEL_PLAYERS)
print(f"Modelos YOLO cargados: {MODEL_PLAYERS}")

# --- Homografias -----------------------------------------------------------
H_a = np.load(H_A_PATH)   # Cam A (mitad superior)
H_b = np.load(H_B_PATH)   # Cam B (mitad inferior)
print(f"Homografias cargadas:  H_a {H_a.shape}  H_b {H_b.shape}")

# --- PKLs de color (dual dia/noche con fallback) --------------------------
protos_day   = pickle.load(open(PROTO_DAY_PATH,   'rb')) if os.path.exists(PROTO_DAY_PATH)   else None
protos_night = pickle.load(open(PROTO_NIGHT_PATH, 'rb')) if os.path.exists(PROTO_NIGHT_PATH) else None

if protos_day is None and protos_night is None:
    if os.path.exists(PROTO_PATH):
        protos_day = protos_night = pickle.load(open(PROTO_PATH, 'rb'))
        print(f"AVISO: usando PKL legacy ({PROTO_PATH})")
    else:
        raise FileNotFoundError(
            "No se encontro ningun PKL. Ejecuta generar_prototipos_dual.py"
        )
elif protos_day   is None: print("AVISO: PKL dia no encontrado -> fallback noche")
elif protos_night is None: print("AVISO: PKL noche no encontrado -> fallback dia")

# Placeholder hasta leer el primer frame
protos = protos_day or protos_night

# Resumen
print(f"\n{'PKL':<12}  {'Estado':<5}  {'Clases'}  Ruta")
print("─" * 55)
for lbl, pk, path in [('PKL dia', protos_day, PROTO_DAY_PATH),
                       ('PKL noche', protos_night, PROTO_NIGHT_PATH)]:
    if pk:
        ns = '  '.join(f"{c[:3]}:{pk[c]['n']}" for c in pk)
        print(f"{lbl:<12}  OK     {len(pk):<5}  {path}")
        print(f"{'':12}         {ns}")
    else:
        print(f"{lbl:<12}  --            {path}")

# --- Video info -----------------------------------------------------------
cap_info = cv2.VideoCapture(VIDEO_PATH)
TOTAL_FRAMES = int(cap_info.get(cv2.CAP_PROP_FRAME_COUNT))
FPS          = cap_info.get(cv2.CAP_PROP_FPS)
VID_W        = int(cap_info.get(cv2.CAP_PROP_FRAME_WIDTH))
VID_H        = int(cap_info.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap_info.release()

HALF_H   = VID_H // 2   # altura de cada camara (frame completo dividido por 2)
END_FRAME = min(START_FRAME + N_FRAMES, TOTAL_FRAMES)

# Limite X en metros entre zonas A y B (para visualizacion)
# Se calcula proyectando las esquinas de ambas camaras
corners_a = esquinas_metros(H_a, VID_W, HALF_H)
corners_b = esquinas_metros(H_b, VID_W, HALF_H)
LIMITE_X  = float(np.mean([corners_a[:, 0].max(), corners_b[:, 0].min()]))

print(f"\nVideo:  {VID_W}x{VID_H}  |  {TOTAL_FRAMES} frames  |  {FPS:.1f} fps")
print(f"Camara: mitad superior ({HALF_H}px) = Cam A  |  mitad inferior = Cam B")
print(f"Segmento: frames {START_FRAME}–{END_FRAME}  ({N_FRAMES/FPS:.1f} s)")
print(f"Limite X campo (A/B): {LIMITE_X:.1f} m")
print(f"Opciones: CLASSIFY_MAX_SCORE={CLASSIFY_MAX_SCORE}  SEAM_FUSION={SEAM_FUSION_M}m")
