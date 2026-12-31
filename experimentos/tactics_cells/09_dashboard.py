# ═══════════════════════════════════════════════════════════
#  DASHBOARD RESUMEN DE PARTIDO
#  1 figura con todas las metricas clave en 12 paneles
# ═══════════════════════════════════════════════════════════

fig = plt.figure(figsize=(22, 16))
fig.patch.set_facecolor(DARK_BG)
gs  = gridspec.GridSpec(4, 4, figure=fig, hspace=0.45, wspace=0.35)

# ── Helper para estilo de eje ─────────────────────────────
def _style(ax, title=''):
    ax.set_facecolor('#111827')
    ax.tick_params(colors='#aaa', labelsize=8)
    ax.grid(alpha=0.12, color='#555')
    for sp in ax.spines.values(): sp.set_color('#333')
    if title:
        ax.set_title(title, color='white', fontsize=9, fontweight='bold')

# ─────────────────────────────────────────────────────────
# [0,0-1]  Campo con posiciones medias (formacion)
ax_form = fig.add_subplot(gs[:2, :2])
draw_pitch(ax_form, alpha_lines=0.5)
for _, row in avg_home.iterrows():
    ax_form.scatter(row['mean_x'], row['mean_y'],
                    color=COLOR_MAP['player_home'], s=90, zorder=5,
                    edgecolors='white', lw=0.8)
for _, row in avg_away.iterrows():
    ax_form.scatter(row['mean_x'], row['mean_y'],
                    color=COLOR_MAP['player_away'], s=90, zorder=5,
                    edgecolors='white', lw=0.8)
ax_form.set_title('Posicion media', color='white', fontsize=9, fontweight='bold')

# ─────────────────────────────────────────────────────────
# [0,2]  Heatmap local
ax_hm_h = fig.add_subplot(gs[0, 2])
draw_pitch(ax_hm_h, alpha_lines=0.4)
hm_h = np.zeros((int(A_M*10), int(L_M*10)), dtype=np.float32)
for _, row in df_known[df_known['cls'].isin(TEAM_HOME)].iterrows():
    px = int(np.clip(row['x_m']*10, 0, int(L_M*10)-1))
    py = int(np.clip(row['y_m']*10, 0, int(A_M*10)-1))
    hm_h[py, px] += 1.0
if hm_h.max() > 0: hm_h /= hm_h.max()
hm_h = gaussian_filter(hm_h, 8)
ax_hm_h.imshow(hm_h, extent=[0, L_M, A_M, 0], origin='upper',
               cmap='Reds', alpha=0.65, vmin=0, vmax=1, zorder=4)
_style(ax_hm_h, 'Heatmap Local')

# ─────────────────────────────────────────────────────────
# [0,3]  Heatmap visitante
ax_hm_a = fig.add_subplot(gs[0, 3])
draw_pitch(ax_hm_a, alpha_lines=0.4)
hm_a = np.zeros((int(A_M*10), int(L_M*10)), dtype=np.float32)
for _, row in df_known[df_known['cls'].isin(TEAM_AWAY)].iterrows():
    px = int(np.clip(row['x_m']*10, 0, int(L_M*10)-1))
    py = int(np.clip(row['y_m']*10, 0, int(A_M*10)-1))
    hm_a[py, px] += 1.0
if hm_a.max() > 0: hm_a /= hm_a.max()
hm_a = gaussian_filter(hm_a, 8)
ax_hm_a.imshow(hm_a, extent=[0, L_M, A_M, 0], origin='upper',
               cmap='Blues', alpha=0.65, vmin=0, vmax=1, zorder=4)
_style(ax_hm_a, 'Heatmap Visitante')

# ─────────────────────────────────────────────────────────
# [1,2-3]  Compacidad en el tiempo
ax_compact = fig.add_subplot(gs[1, 2:])
if len(home_metrics) and len(away_metrics):
    ax_compact.plot(home_metrics['time_s'], home_metrics['hull_area'],
                    color=COLOR_MAP['player_home'], lw=1.4, label='Local')
    ax_compact.plot(away_metrics['time_s'], away_metrics['hull_area'],
                    color=COLOR_MAP['player_away'], lw=1.4, label='Visitante')
    ax_compact.legend(fontsize=7, facecolor='#1a1a2e', labelcolor='white',
                      edgecolor='#333', framealpha=0.8)
_style(ax_compact, 'Compacidad (hull m²)')

# ─────────────────────────────────────────────────────────
# [2,0]  Velocidad media por clase
ax_vel = fig.add_subplot(gs[2, 0])
if 'speed_kmh' in df_known.columns or 'speed_ms' in df_known.columns:
    _spd_col = 'speed_kmh' if 'speed_kmh' in df_known.columns else 'speed_ms'
    _factor  = 1.0 if _spd_col == 'speed_kmh' else MS_TO_KMH
    vel_by_cls = (df_known.groupby('cls')[_spd_col].mean() * _factor
                  ).reindex(CLASSES_ORDER).dropna()
    bar_colors = [COLOR_MAP.get(c, '#aaa') for c in vel_by_cls.index]
    ax_vel.barh(vel_by_cls.index, vel_by_cls.values,
                color=bar_colors, edgecolor='#333', lw=0.5)
    ax_vel.axvline(SPRINT_KMH, color='#f59e0b', lw=1, ls='--', alpha=0.7)
    ax_vel.invert_yaxis()
    ax_vel.set_xlabel('km/h', color='#aaa', fontsize=8)
    for tick in ax_vel.get_yticklabels():
        cls_n = tick.get_text()
        tick.set_color(COLOR_MAP.get(cls_n, 'white'))
_style(ax_vel, 'Velocidad media (km/h)')

# ─────────────────────────────────────────────────────────
# [2,1]  Sprints por equipo
ax_sp = fig.add_subplot(gs[2, 1])
if len(df_sprints):
    sp_cls = df_sprints.groupby('cls').size().reindex(CLASSES_ORDER).fillna(0)
    ax_sp.bar(sp_cls.index, sp_cls.values,
              color=[COLOR_MAP.get(c,'#aaa') for c in sp_cls.index],
              edgecolor='#333', lw=0.5)
    ax_sp.set_xticklabels([c[:4] for c in sp_cls.index], rotation=30,
                           ha='right', fontsize=7, color='#aaa')
_style(ax_sp, 'Sprints por clase')

# ─────────────────────────────────────────────────────────
# [2,2-3]  Distribucion de zonas
ax_zone = fig.add_subplot(gs[2, 2:])
if len(df_known):
    def _zone(x):
        return 'Defensa' if x < L_M/3 else ('Medio' if x < 2*L_M/3 else 'Ataque')
    df_known['zone_d'] = df_known['x_m'].apply(_zone)
    zone_pct = df_known.groupby(['cls','zone_d']).size().unstack(fill_value=0)
    zone_pct = zone_pct.div(zone_pct.sum(axis=1), axis=0) * 100
    zones    = ['Defensa', 'Medio', 'Ataque']
    zcolors  = ['#ef4444', '#f59e0b', '#22c55e']
    bottom   = np.zeros(len(CLASSES_ORDER))
    for zone, zcol in zip(zones, zcolors):
        vals = [zone_pct.loc[c, zone] if c in zone_pct.index and zone in zone_pct.columns
                else 0 for c in CLASSES_ORDER]
        ax_zone.bar(CLASSES_ORDER, vals, bottom=bottom, color=zcol,
                    label=zone, alpha=0.85)
        bottom += np.array(vals)
    ax_zone.set_ylim(0, 100)
    ax_zone.set_xticklabels([c[:4] for c in CLASSES_ORDER], rotation=30,
                             ha='right', fontsize=7, color='#aaa')
    ax_zone.legend(fontsize=7, facecolor='#1a1a2e', labelcolor='white',
                   edgecolor='#333', framealpha=0.8, ncol=3)
_style(ax_zone, 'Ocupacion de zonas (%)')

# ─────────────────────────────────────────────────────────
# [3,:]  Centroide X en el tiempo (ambos equipos)
ax_centroid = fig.add_subplot(gs[3, :])
if len(home_metrics) and len(away_metrics):
    ax_centroid.plot(home_metrics['time_s'], home_metrics['centroid_x'],
                     color=COLOR_MAP['player_home'], lw=1.5, label='Local')
    ax_centroid.plot(away_metrics['time_s'], away_metrics['centroid_x'],
                     color=COLOR_MAP['player_away'], lw=1.5, label='Visitante')
    ax_centroid.axhline(L_M/2, color='white', lw=0.8, ls='--', alpha=0.4)
    ax_centroid.set_ylim(0, L_M)
    ax_centroid.set_xlabel('Tiempo (s)', color='#aaa', fontsize=8)
    ax_centroid.set_ylabel('Posicion X (m)', color='#aaa', fontsize=8)
    ax_centroid.legend(fontsize=8, facecolor='#1a1a2e', labelcolor='white',
                       edgecolor='#333', framealpha=0.8)
_style(ax_centroid, 'Centro de gravedad del equipo (eje X)')

# ─────────────────────────────────────────────────────────
t_s = df['time_s'].max() - df['time_s'].min() if len(df) else 0
fig.suptitle(
    f"Dashboard Tactico — {t_s:.0f} s analizados  |  "
    f"{df['gid'].nunique()} IDs  |  {len(df)} detecciones",
    color='white', fontsize=14, fontweight='bold'
)
plt.savefig('dashboard_tactico.png', dpi=150, bbox_inches='tight',
            facecolor=DARK_BG)
plt.show()
print("Dashboard guardado: dashboard_tactico.png")
