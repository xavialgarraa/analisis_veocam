# ═══════════════════════════════════════════════════════════
#  COMPACIDAD Y CENTROIDE POR EQUIPO
#  Convex Hull · Centroide · Linea defensiva · Ancho efectivo
# ═══════════════════════════════════════════════════════════

def _team_metrics_per_frame(df_k, cls_list):
    """
    Para cada frame calcula:
      - centroid_x, centroid_y
      - hull_area  (area del convex hull en m2)
      - def_line_x (media X de los 4 jugadores mas retrasados)
      - width_m    (rango Y de los jugadores del equipo)
    """
    rows = []
    for frame, grp in df_k[df_k['cls'].isin(cls_list)].groupby('frame'):
        pts = grp[['x_m', 'y_m']].values
        if len(pts) < 2:
            continue
        cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
        hull_area = 0.0
        if len(pts) >= 3:
            try:
                hull_area = ConvexHull(pts).volume   # volume = area en 2D
            except Exception:
                pass
        # Linea defensiva: los 3 jugadores de campo mas retrasados en X
        sorted_x = np.sort(pts[:, 0])
        def_line = float(sorted_x[:min(3, len(sorted_x))].mean())
        width_m  = float(pts[:, 1].max() - pts[:, 1].min())
        rows.append({
            'frame':      frame,
            'time_s':     grp['time_s'].iloc[0],
            'centroid_x': round(cx, 2),
            'centroid_y': round(cy, 2),
            'hull_area':  round(hull_area, 1),
            'def_line_x': round(def_line, 2),
            'width_m':    round(width_m, 2),
            'n_players':  len(pts),
        })
    return pd.DataFrame(rows)


home_metrics = _team_metrics_per_frame(df_known, TEAM_HOME)
away_metrics = _team_metrics_per_frame(df_known, TEAM_AWAY)

# ── Figura: compacidad y centroide en el tiempo ────────────
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
fig.patch.set_facecolor(DARK_BG)

for ax in axes:
    ax.set_facecolor(DARK_BG)
    ax.tick_params(colors='#aaa')
    ax.grid(alpha=0.15, color='#555')
    for sp in ax.spines.values(): sp.set_color('#333')

# Panel 1: area del convex hull
axes[0].plot(home_metrics['time_s'], home_metrics['hull_area'],
             color=COLOR_MAP['player_home'], lw=1.5, label='Local')
axes[0].plot(away_metrics['time_s'], away_metrics['hull_area'],
             color=COLOR_MAP['player_away'], lw=1.5, label='Visitante')
axes[0].fill_between(home_metrics['time_s'], home_metrics['hull_area'],
                      alpha=0.12, color=COLOR_MAP['player_home'])
axes[0].fill_between(away_metrics['time_s'], away_metrics['hull_area'],
                      alpha=0.12, color=COLOR_MAP['player_away'])
axes[0].set_ylabel('Compacidad\n(hull m²)', color='#aaa')
axes[0].legend(fontsize=9, facecolor='#1a1a2e', labelcolor='white',
               edgecolor='#333', framealpha=0.8)
axes[0].set_title('Compacidad del equipo (convex hull)', color='white',
                   fontsize=10, fontweight='bold')

# Panel 2: centroide X (posicion media horizontal)
axes[1].plot(home_metrics['time_s'], home_metrics['centroid_x'],
             color=COLOR_MAP['player_home'], lw=1.5)
axes[1].plot(away_metrics['time_s'], away_metrics['centroid_x'],
             color=COLOR_MAP['player_away'], lw=1.5)
axes[1].axhline(L_M / 2, color='white', lw=0.8, ls='--', alpha=0.4,
                label='Linea de medio')
axes[1].set_ylabel('Centroide X\n(m desde porteria)', color='#aaa')
axes[1].set_ylim(0, L_M)
axes[1].legend(fontsize=8, facecolor='#1a1a2e', labelcolor='white',
               edgecolor='#333', framealpha=0.8)
axes[1].set_title('Posicion media del equipo (eje X)', color='white',
                   fontsize=10, fontweight='bold')

# Panel 3: linea defensiva
axes[2].plot(home_metrics['time_s'], home_metrics['def_line_x'],
             color=COLOR_MAP['player_home'], lw=1.5, label='Local')
axes[2].plot(away_metrics['time_s'], away_metrics['def_line_x'],
             color=COLOR_MAP['player_away'], lw=1.5, label='Visitante')
axes[2].set_ylabel('Linea defensiva\n(X media, m)', color='#aaa')
axes[2].set_xlabel('Tiempo (s)', color='#aaa')
axes[2].set_ylim(0, L_M)
axes[2].set_title('Altura de linea defensiva (3 jugadores mas retrasados)',
                   color='white', fontsize=10, fontweight='bold')

fig.suptitle('Metricas de bloque de equipo', color='white',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()

# Resumen estadístico
print("\n── Compacidad media (hull m²) ──")
print(f"  Local    : {home_metrics['hull_area'].mean():.0f} m²  "
      f"(min {home_metrics['hull_area'].min():.0f} – max {home_metrics['hull_area'].max():.0f})")
print(f"  Visitante: {away_metrics['hull_area'].mean():.0f} m²  "
      f"(min {away_metrics['hull_area'].min():.0f} – max {away_metrics['hull_area'].max():.0f})")
print(f"\n── Posicion media (centroide X, m) ──")
print(f"  Local    : {home_metrics['centroid_x'].mean():.1f}")
print(f"  Visitante: {away_metrics['centroid_x'].mean():.1f}")
