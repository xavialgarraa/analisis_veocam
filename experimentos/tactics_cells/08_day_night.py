# ═══════════════════════════════════════════════════════════
#  COMPARATIVA DIA VS NOCHE
#  Unico en este dataset — analiza como cambia el juego
#  con el cambio de iluminacion (~min 38)
# ═══════════════════════════════════════════════════════════

# ── Parametros del corte ──────────────────────────────────
# El frame de transicion dia/noche (segun analisis PKL, ~frame 69000)
# Aqui lo calculamos con la columna time_s relativa al segmento.
# Si el segmento empieza en frame 18000 (t=0) y la transicion esta
# en frame 69000, la transicion en tiempo relativo es:
TRANSITION_FRAME = 69000   # frame absoluto del video (ajustar si es necesario)

df_known['condition'] = np.where(
    df_known['frame'] < TRANSITION_FRAME, 'day', 'night')

has_both = df_known['condition'].nunique() == 2
if not has_both:
    cond_only = df_known['condition'].iloc[0]
    print(f"El segmento analizado es solo de condicion '{cond_only}'.")
    print(f"Para la comparativa dia/noche, procesa un segmento que incluya "
          f"el frame de transicion (~{TRANSITION_FRAME}).")
else:
    # ── Metricas por condicion ──────────────────────────────
    def _metrics_condition(df_c):
        out = {}
        for cond, grp in df_c.groupby('condition'):
            n_ids = grp['gid'].nunique()
            unk   = (grp['cls'] == 'unknown').mean() * 100
            spd   = grp['speed_ms'].mean() if 'speed_ms' in grp.columns else 0
            home  = grp[grp['cls'].isin(TEAM_HOME)]
            away  = grp[grp['cls'].isin(TEAM_AWAY)]
            hull_h, hull_a = 0.0, 0.0
            for _, sub in home.groupby('frame'):
                pts = sub[['x_m','y_m']].values
                if len(pts) >= 3:
                    try: hull_h += ConvexHull(pts).volume
                    except: pass
            for _, sub in away.groupby('frame'):
                pts = sub[['x_m','y_m']].values
                if len(pts) >= 3:
                    try: hull_a += ConvexHull(pts).volume
                    except: pass
            n_frames = grp['frame'].nunique()
            out[cond] = {
                'frames':       n_frames,
                'ids_unicos':   n_ids,
                'unknown_pct':  round(unk, 1),
                'vel_media':    round(spd, 2),
                'hull_home_m2': round(hull_h / max(n_frames, 1), 1),
                'hull_away_m2': round(hull_a / max(n_frames, 1), 1),
            }
        return out

    metrics = _metrics_condition(df_known)

    # ── Tabla comparativa ──────────────────────────────────
    print("\n" + "═"*55)
    print(f"  {'Metrica':<25}  {'DIA':>10}  {'NOCHE':>10}")
    print("─"*55)
    labels_map = {
        'frames':       'Frames procesados',
        'ids_unicos':   'IDs unicos',
        'unknown_pct':  'Detec. unknown (%)',
        'vel_media':    'Velocidad media (m/s)',
        'hull_home_m2': 'Hull local (m²/frame)',
        'hull_away_m2': 'Hull visitante (m²/frame)',
    }
    for key, lbl in labels_map.items():
        d = metrics.get('day', {}).get(key, 'N/A')
        n = metrics.get('night', {}).get(key, 'N/A')
        print(f"  {lbl:<25}  {str(d):>10}  {str(n):>10}")
    print("═"*55)

    # ── Figura: heatmaps dia vs noche ──────────────────────
    from scipy.ndimage import gaussian_filter as _gf

    def _make_heatmap(df_c, cls_list, sigma=8):
        w, h = int(L_M * 10), int(A_M * 10)
        hm   = np.zeros((h, w), dtype=np.float32)
        sub  = df_c[df_c['cls'].isin(cls_list)]
        for _, row in sub.iterrows():
            px = int(np.clip(row['x_m'] * 10, 0, w-1))
            py = int(np.clip(row['y_m'] * 10, 0, h-1))
            hm[py, px] += 1.0
        if hm.max() > 0:
            hm = hm / hm.max()
        return _gf(hm, sigma=sigma)

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.patch.set_facecolor(DARK_BG)

    pairs = [
        (axes[0,0], 'day',   TEAM_HOME, 'Local — DIA',   'Reds'),
        (axes[0,1], 'night', TEAM_HOME, 'Local — NOCHE', 'Reds'),
        (axes[1,0], 'day',   TEAM_AWAY, 'Visitante — DIA',   'Blues'),
        (axes[1,1], 'night', TEAM_AWAY, 'Visitante — NOCHE', 'Blues'),
    ]
    for ax, cond, cls_list, title, cmap in pairs:
        draw_pitch(ax, alpha_lines=0.5)
        sub = df_known[df_known['condition'] == cond]
        hm  = _make_heatmap(sub, cls_list)
        ax.imshow(hm, extent=[0, L_M, A_M, 0], origin='upper',
                  cmap=cmap, alpha=0.65, vmin=0, vmax=1, zorder=4)
        ax.set_title(title, color='white', fontsize=10, fontweight='bold')

    fig.suptitle('Comparativa DIA vs NOCHE — zonas de ocupacion',
                 color='white', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.show()
