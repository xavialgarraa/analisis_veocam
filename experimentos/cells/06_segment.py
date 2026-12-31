# ═══════════════════════════════════════════════════════════
#  PREVIEW DEL SEGMENTO A ANALIZAR
#  Muestra el frame inicial con las 2 camaras y el mapa 2D
# ═══════════════════════════════════════════════════════════

cap_prev = cv2.VideoCapture(VIDEO_PATH)
cap_prev.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)
ret, frame_prev = cap_prev.read()
cap_prev.release()

if not ret:
    print(f"No se pudo leer el frame {START_FRAME}")
else:
    cam_a_prev = frame_prev[:HALF_H, :]
    cam_b_prev = frame_prev[HALF_H:, :]

    brightness = frame_brightness(frame_prev)
    cond       = 'DAY' if brightness > BRIGHT_THRESH else 'NIGHT'
    protos_sel = select_protos(frame_prev, protos_day, protos_night)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5),
                              gridspec_kw={'width_ratios': [2, 2, 1.5]})
    fig.patch.set_facecolor(DARK_BG)

    for ax, img, title in [
        (axes[0], cam_a_prev, 'Cam A — mitad superior'),
        (axes[1], cam_b_prev, 'Cam B — mitad inferior'),
    ]:
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, color='white', fontsize=10)
        ax.axis('off')

    draw_pitch_mpl(axes[2], L_M, A_M, LIMITE_X)
    axes[2].set_title('Campo 2D', color='white', fontsize=10)

    fig.suptitle(
        f"Frame {START_FRAME}  |  brillo={brightness:.1f}  |  condicion={cond}  |  PKL={cond.lower()}",
        color='white', fontsize=11, fontweight='bold'
    )
    plt.tight_layout()
    plt.show()
    print(f"Segmento: {START_FRAME} → {END_FRAME}  ({N_FRAMES} frames, {N_FRAMES/FPS:.1f} s)")
    print(f"Condicion de luz detectada: {cond}  (brillo={brightness:.1f}, umbral={BRIGHT_THRESH})")
