# ═══════════════════════════════════════════════════════════
#  VISOR INTERACTIVO DE FRAME
#  Muestra frame + detecciones + IDs + mapa tactico 2D
# ═══════════════════════════════════════════════════════════

# ── Widgets ────────────────────────────────────────────────────────────────
slider_frame = widgets.IntSlider(
    value=START_FRAME, min=START_FRAME, max=END_FRAME - 1, step=1,
    description='Frame:', continuous_update=False,
    layout=widgets.Layout(width='600px'),
    style={'description_width': '60px'}
)
chk_ids      = widgets.Checkbox(value=True,  description='Mostrar IDs',     indent=False)
chk_bbox     = widgets.Checkbox(value=True,  description='Mostrar bboxes',  indent=False)
chk_map      = widgets.Checkbox(value=True,  description='Mapa tactico',    indent=False)
chk_traj     = widgets.Checkbox(value=False, description='Trayectorias',    indent=False)
TRAJ_FRAMES  = widgets.IntSlider(value=60, min=10, max=300, step=10,
                                  description='Traj (f):', continuous_update=False,
                                  style={'description_width': '70px'})

out_viewer = widgets.Output()

def _render_viewer(frame_idx, show_ids, show_bbox, show_map, show_traj, traj_len):
    # Leer frame del disco
    cap_v = cv2.VideoCapture(VIDEO_PATH)
    cap_v.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame_v = cap_v.read()
    cap_v.release()
    if not ret:
        print(f"No se pudo leer frame {frame_idx}")
        return

    cam_a_v = frame_v[:HALF_H, :].copy()
    cam_b_v = frame_v[HALF_H:,  :].copy()

    # Detecciones del frame en el DataFrame
    df_f = df[df['frame'] == frame_idx] if len(df) else pd.DataFrame()

    # Dibujar sobre cada mitad
    for _, row in df_f.iterrows():
        cam_img = cam_a_v if row['cam'] == 'A' else cam_b_v
        # Recuperar bbox del tracker history (usamos registro)
        # Nota: guardamos en el DataFrame solo posicion, no bbox px.
        # Re-ejecutamos deteccion ligera solo para la visualizacion:
        # Para evitar re-YOLO, almacenamos bbox en frame_records durante c7.
        # (ver nota al pie)
        pass

    # Reconstruir bbox del history para este frame
    # Las bbox_px NO se guardan en el DataFrame (solo pos_m).
    # Ejecutamos YOLO inference (sin tracker, rapido) solo para preview.
    _protos_v = select_protos(frame_v, protos_day, protos_night)

    def _annotate(half, H, model_v):
        res = model_v.predict(half, conf=CONF_THRESH, verbose=False)
        if not res or res[0].boxes is None:
            return
        boxes = res[0].boxes
        for box in boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
            crop = half[max(0,y1):y2, max(0,x1):x2]
            if crop.size == 0:
                continue
            cls_name, _ = classify_player(get_torso_crop(crop), _protos_v)
            color = COLOR_MAP_BGR.get(cls_name, (200, 200, 200))
            if show_bbox:
                cv2.rectangle(half, (x1, y1), (x2, y2), color, 2)
            # Buscar gid en df para este frame/posicion
            cx_px = (x1 + x2) / 2.0; cy_px = float(y2)
            try:
                xm, ym = pixel_to_field(cx_px, cy_px, H)
            except Exception:
                xm, ym = None, None
            if show_ids and xm is not None and len(df_f):
                # Buscar el gid mas cercano en campo
                mask = (df_f['cam'] == ('A' if H is H_a else 'B'))
                sub  = df_f[mask]
                if len(sub):
                    dists = np.sqrt((sub['x_m'] - xm)**2 + (sub['y_m'] - ym)**2)
                    best  = sub.iloc[dists.argmin()]
                    if dists.min() < 3.0:
                        label = f"#{int(best['gid'])}"
                        cv2.putText(half, label, (x1, y1 - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2,
                                    cv2.LINE_AA)

    _annotate(cam_a_v, H_a, model_A)
    _annotate(cam_b_v, H_b, model_B)

    # ── Figura ────────────────────────────────────────────────────────────
    ncols = 3 if show_map else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 5))
    fig.patch.set_facecolor(DARK_BG)

    for ax, img, title in zip(axes[:2],
                               [cam_a_v, cam_b_v],
                               ['Cam A', 'Cam B']):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, color='white', fontsize=9)
        ax.axis('off')

    if show_map:
        ax_map = axes[2]
        draw_pitch_mpl(ax_map, L_M, A_M, LIMITE_X)

        # Trayectorias
        if show_traj and len(df):
            df_traj = df[(df['frame'] >= frame_idx - traj_len) &
                         (df['frame'] <= frame_idx)]
            for gid, grp in df_traj.groupby('gid'):
                grp = grp.sort_values('frame')
                if len(grp) < 2:
                    continue
                cls_t = grp.iloc[-1]['cls']
                hex_c = COLOR_MAP_HEX.get(cls_t, '#aaaaaa')
                ax_map.plot(grp['x_m'], grp['y_m'],
                            color=hex_c, alpha=0.4, lw=1.5, zorder=3)

        # Posiciones actuales
        for _, row in df_f.iterrows():
            hex_c = COLOR_MAP_HEX.get(row['cls'], '#aaaaaa')
            ax_map.scatter(row['x_m'], row['y_m'],
                           color=hex_c, s=90, zorder=5,
                           edgecolors='white', linewidths=0.8)
            if show_ids:
                ax_map.text(row['x_m'], row['y_m'] - 1.5,
                            f"#{int(row['gid'])}", color='white',
                            fontsize=7, ha='center', zorder=6,
                            fontweight='bold')

        ax_map.set_title('Mapa tactico', color='white', fontsize=9)

    # Leyenda
    handles = [mpatches.Patch(color=COLOR_MAP_HEX.get(c, '#aaa'), label=c)
               for c in CLASSES_ORDER]
    axes[0].legend(handles=handles, loc='lower left', fontsize=7,
                   facecolor='#1a1a2e', labelcolor='white',
                   edgecolor='#333', framealpha=0.8, ncol=2)

    t_s = (frame_idx - START_FRAME) / FPS
    fig.suptitle(f"Frame {frame_idx}  |  t={t_s:.1f} s", color='white',
                 fontsize=10, fontweight='bold')
    plt.tight_layout()
    with out_viewer:
        out_viewer.clear_output(wait=True)
        display(fig)
        plt.close(fig)


# ── Observadores ───────────────────────────────────────────────────────────
def _on_change(_):
    _render_viewer(slider_frame.value, chk_ids.value, chk_bbox.value,
                   chk_map.value, chk_traj.value, TRAJ_FRAMES.value)

for w in [slider_frame, chk_ids, chk_bbox, chk_map, chk_traj, TRAJ_FRAMES]:
    w.observe(_on_change, names='value')

# ── Layout y primer render ──────────────────────────────────────────────────
controls = widgets.VBox([
    slider_frame,
    widgets.HBox([chk_ids, chk_bbox, chk_map, chk_traj, TRAJ_FRAMES]),
])
display(widgets.VBox([controls, out_viewer]))
_render_viewer(START_FRAME, True, True, True, False, 60)
