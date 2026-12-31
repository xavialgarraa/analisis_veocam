# ═══════════════════════════════════════════════════════════
#  ESTADISTICAS DE JUGADORES
#  Distancia recorrida · Ocupacion por zona · Distribucion
# ═══════════════════════════════════════════════════════════

if len(df) == 0:
    print("Sin datos para estadísticas. Ejecuta primero la celda de procesado.")
else:
    # ── 1. Distancia total por jugador ────────────────────────────────────
    def _total_distance(grp):
        grp = grp.sort_values('frame')
        dx  = grp['x_m'].diff().fillna(0)
        dy  = grp['y_m'].diff().fillna(0)
        # Filtrar saltos grandes (teleportaciones entre camaras/frames perdidos)
        dist = np.sqrt(dx**2 + dy**2)
        dist[dist > TRACK_MAX_DIST_M * 2] = 0
        return dist.sum()

    dist_df = (df.groupby(['gid', 'cls'])
                 .apply(_total_distance)
                 .reset_index(name='dist_m'))
    dist_df = dist_df.sort_values('dist_m', ascending=False)

    # ── 2. Ocupacion de zonas (tercio del campo) ──────────────────────────
    def _zone(x_m):
        if x_m < L_M / 3:          return 'Zona defensiva'
        elif x_m < 2 * L_M / 3:    return 'Zona media'
        else:                       return 'Zona ofensiva'

    df['zone'] = df['x_m'].apply(_zone)
    zone_df = (df.groupby(['cls', 'zone'])
                 .size()
                 .reset_index(name='count'))

    # ── 3. Figura con 3 paneles ───────────────────────────────────────────
    fig = plt.figure(figsize=(18, 10))
    fig.patch.set_facecolor(DARK_BG)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    ax_dist  = fig.add_subplot(gs[0, :2])   # Distancia top-N jugadores
    ax_kde   = fig.add_subplot(gs[0, 2])    # Distribucion de distancias
    ax_zone  = fig.add_subplot(gs[1, :])    # Ocupacion por zona

    # Panel 1: distancia top-20
    top_n = dist_df.head(20)
    colors_bar = [COLOR_MAP_HEX.get(c, '#aaa') for c in top_n['cls']]
    bars = ax_dist.barh(
        [f"#{int(r.gid)} ({r.cls[:3]})" for r in top_n.itertuples()],
        top_n['dist_m'],
        color=colors_bar, edgecolor='#333', linewidth=0.5
    )
    ax_dist.set_xlabel('Distancia recorrida (m)', color='#aaa')
    ax_dist.set_title('Top 20 — Distancia por jugador', color='white',
                       fontsize=10, fontweight='bold')
    ax_dist.set_facecolor(DARK_BG)
    ax_dist.tick_params(colors='#aaa', labelsize=8)
    ax_dist.invert_yaxis()
    ax_dist.grid(axis='x', alpha=0.15, color='#555')
    for sp in ax_dist.spines.values(): sp.set_color('#333')

    # Panel 2: distribucion de distancias por clase (violinplot approx)
    cls_list  = [c for c in CLASSES_ORDER if c in dist_df['cls'].values]
    cls_data  = [dist_df[dist_df['cls'] == c]['dist_m'].values for c in cls_list]
    cls_data  = [d for d in cls_data if len(d) > 0]
    cls_names = [c for c, d in zip(cls_list, cls_data) if len(d) > 0]

    if cls_data:
        vp = ax_kde.violinplot(cls_data, showmedians=True, showextrema=True)
        for i, (body, cls_n) in enumerate(zip(vp['bodies'], cls_names)):
            body.set_facecolor(COLOR_MAP_HEX.get(cls_n, '#aaa'))
            body.set_alpha(0.7)
        ax_kde.set_xticks(range(1, len(cls_names) + 1))
        ax_kde.set_xticklabels([c[:4] for c in cls_names],
                                fontsize=8, color='#aaa')
    ax_kde.set_ylabel('Distancia (m)', color='#aaa')
    ax_kde.set_title('Distribucion por clase', color='white',
                      fontsize=10, fontweight='bold')
    ax_kde.set_facecolor(DARK_BG)
    ax_kde.tick_params(colors='#aaa', labelsize=8)
    ax_kde.grid(axis='y', alpha=0.15, color='#555')
    for sp in ax_kde.spines.values(): sp.set_color('#333')

    # Panel 3: ocupacion de zonas (barras apiladas)
    zones  = ['Zona defensiva', 'Zona media', 'Zona ofensiva']
    z_colors = ['#ef4444', '#f59e0b', '#22c55e']
    bottom = np.zeros(len(CLASSES_ORDER))
    cls_idx = {c: i for i, c in enumerate(CLASSES_ORDER)}

    for zone, zcolor in zip(zones, z_colors):
        vals = []
        for cls_n in CLASSES_ORDER:
            sub = zone_df[(zone_df['cls'] == cls_n) & (zone_df['zone'] == zone)]
            vals.append(sub['count'].sum() if len(sub) else 0)
        vals = np.array(vals, dtype=float)
        # Normalizar a % dentro de cada clase
        totals = zone_df.groupby('cls')['count'].sum()
        for i, cls_n in enumerate(CLASSES_ORDER):
            if cls_n in totals.index and totals[cls_n] > 0:
                vals[i] = 100.0 * vals[i] / totals[cls_n]
        ax_zone.bar(CLASSES_ORDER, vals, bottom=bottom,
                    color=zcolor, label=zone, alpha=0.85)
        bottom += vals

    ax_zone.set_ylim(0, 100)
    ax_zone.set_ylabel('% de detecciones', color='#aaa')
    ax_zone.set_title('Ocupacion por zona del campo (% de tiempo)', color='white',
                       fontsize=10, fontweight='bold')
    ax_zone.set_facecolor(DARK_BG)
    ax_zone.tick_params(colors='#aaa', labelsize=9)
    ax_zone.legend(fontsize=8, facecolor='#1a1a2e', labelcolor='white',
                   edgecolor='#333', framealpha=0.8)
    ax_zone.grid(axis='y', alpha=0.15, color='#555')
    for sp in ax_zone.spines.values(): sp.set_color('#333')
    # Colorear ticks por clase
    for tick, cls_n in zip(ax_zone.get_xticklabels(), CLASSES_ORDER):
        tick.set_color(COLOR_MAP_HEX.get(cls_n, 'white'))

    total_s = N_FRAMES / FPS
    fig.suptitle(
        f"Estadisticas de tracking  —  {total_s:.0f} s  "
        f"({df['gid'].nunique()} IDs unicos)",
        color='white', fontsize=13, fontweight='bold'
    )
    plt.show()

    # ── Resumen textual ────────────────────────────────────────────────────
    print("\n── Distancia media por clase (m) ──")
    print(dist_df.groupby('cls')['dist_m'].mean().round(1).to_string())
    print(f"\n── Total IDs detectados: {df['gid'].nunique()} ──")
    print(df.groupby('cls')['gid'].nunique().to_string())
