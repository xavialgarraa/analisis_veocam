# ═══════════════════════════════════════════════════════════
#  VELOCIDAD Y SPRINTS (todas las velocidades en km/h)
#  Distribucion · Mapa de velocidad · Sprints detectados
# ═══════════════════════════════════════════════════════════

# ── Calcular velocidad si no viene en el CSV ──────────────
if 'speed_ms' not in df_known.columns or df_known['speed_ms'].max() < 0.01:
    _speeds = []
    for gid, grp in df_known.groupby('gid'):
        grp = grp.sort_values('frame').copy()
        dx  = grp['x_m'].diff().fillna(0)
        dy  = grp['y_m'].diff().fillna(0)
        dt  = grp['frame'].diff().fillna(1) / FPS
        v   = np.sqrt(dx**2 + dy**2) / dt.replace(0, np.nan)
        v   = v.fillna(0).clip(0, 12.0)
        grp['speed_ms'] = v.rolling(3, min_periods=1, center=True).mean().values
        _speeds.append(grp)
    df_known = pd.concat(_speeds).sort_values(['frame','gid']).reset_index(drop=True)

# Columna auxiliar en km/h
df_known['speed_kmh'] = df_known['speed_ms'] * MS_TO_KMH


# ── Deteccion de sprints ───────────────────────────────────
def _detect_sprints(df_g, sprint_ms=SPRINT_MS, min_frames=8):
    sprints = []
    for gid, grp in df_g.groupby('gid'):
        grp  = grp.sort_values('frame').reset_index(drop=True)
        cls  = grp['cls'].mode()[0]
        in_s, start_i = False, 0
        for i, row in grp.iterrows():
            if row['speed_ms'] >= sprint_ms:
                if not in_s: in_s, start_i = True, i
            else:
                if in_s:
                    dur = i - start_i
                    if dur >= min_frames:
                        seg  = grp.iloc[start_i:i]
                        dx   = seg['x_m'].iloc[-1] - seg['x_m'].iloc[0]
                        dy   = seg['y_m'].iloc[-1] - seg['y_m'].iloc[0]
                        sprints.append({
                            'gid':          gid,
                            'cls':          cls,
                            'start_frame':  int(grp.iloc[start_i]['frame']),
                            'end_frame':    int(grp.iloc[i-1]['frame']),
                            'duration_s':   round(dur / FPS, 2),
                            'max_kmh':      round(seg['speed_ms'].max() * MS_TO_KMH, 1),
                            'dist_m':       round(np.sqrt(dx**2 + dy**2), 1),
                        })
                    in_s = False
    return pd.DataFrame(sprints)

df_sprints = _detect_sprints(df_known)

# Zonas de intensidad
def _intensity_zone(kmh):
    if kmh < 7:    return 'Parado / Andando'
    if kmh < JOG_KMH:  return 'Trote lento'
    if kmh < RUN_KMH:  return 'Carrera'
    if kmh < SPRINT_KMH: return 'Carrera rapida'
    return 'Sprint'

df_known['intensity'] = df_known['speed_kmh'].apply(_intensity_zone)

INTENSITY_ORDER  = ['Parado / Andando', 'Trote lento', 'Carrera',
                    'Carrera rapida', 'Sprint']
INTENSITY_COLORS = ['#374151', '#6366f1', '#22c55e', '#f59e0b', '#ef4444']

# ── Figura 1: distribucion por intensidad + top sprints ──
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.patch.set_facecolor(DARK_BG)

# Panel izquierdo: violinplot velocidad km/h
ax_v = axes[0]
ax_v.set_facecolor(DARK_BG)
for sp in ax_v.spines.values(): sp.set_color('#333')

data_v, labels_v, colors_v = [], [], []
for cls_list, lbl, col in [(TEAM_HOME,'Local',COLOR_MAP['player_home']),
                            (TEAM_AWAY,'Visitante',COLOR_MAP['player_away'])]:
    spds = df_known[df_known['cls'].isin(cls_list)]['speed_kmh'].values
    spds = spds[spds > 0.5]
    if len(spds):
        data_v.append(spds); labels_v.append(lbl); colors_v.append(col)

if data_v:
    vp = ax_v.violinplot(data_v, showmedians=True)
    for body, col in zip(vp['bodies'], colors_v):
        body.set_facecolor(col); body.set_alpha(0.7)
    ax_v.axhline(SPRINT_KMH, color='#ef4444', lw=1.5, ls='--',
                 label=f'Sprint ({SPRINT_KMH:.0f} km/h)')
    ax_v.axhline(RUN_KMH,    color='#f59e0b', lw=1.0, ls=':',
                 label=f'Carrera rapida ({RUN_KMH:.0f} km/h)')
    ax_v.set_xticks(range(1, len(labels_v)+1))
    ax_v.set_xticklabels(labels_v, color='#aaa', fontsize=10)

ax_v.set_ylabel('Velocidad (km/h)', color='#aaa')
ax_v.tick_params(colors='#aaa')
ax_v.grid(axis='y', alpha=0.15, color='#555')
ax_v.legend(fontsize=8, facecolor='#1a1a2e', labelcolor='white',
            edgecolor='#333', framealpha=0.8)
ax_v.set_title('Distribucion de velocidades por equipo', color='white',
               fontsize=10, fontweight='bold')

# Panel derecho: barras de sprints por clase
ax_s = axes[1]
ax_s.set_facecolor(DARK_BG)
for sp in ax_s.spines.values(): sp.set_color('#333')

if len(df_sprints):
    sp_cnt = df_sprints.groupby(['gid','cls']).size().reset_index(name='n')
    sp_cnt = sp_cnt.sort_values('n', ascending=False).head(15)
    ax_s.barh(
        [f"#{int(r.gid)} ({r.cls[:3]})" for r in sp_cnt.itertuples()],
        sp_cnt['n'],
        color=[COLOR_MAP.get(r.cls,'#aaa') for r in sp_cnt.itertuples()],
        edgecolor='#333', lw=0.5
    )
    ax_s.invert_yaxis()
    ax_s.set_xlabel('Numero de sprints', color='#aaa')
    ax_s.tick_params(colors='#aaa', labelsize=8)
    ax_s.grid(axis='x', alpha=0.15, color='#555')

ax_s.set_title(f'Sprints por jugador — top 15  (>{SPRINT_KMH:.0f} km/h)',
               color='white', fontsize=10, fontweight='bold')

fig.suptitle(f'Analisis de velocidad  (umbral sprint: {SPRINT_KMH:.0f} km/h)',
             color='white', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.show()


# ── Figura 2: barras apiladas de intensidad por clase ────
fig2, ax2 = plt.subplots(figsize=(13, 5))
fig2.patch.set_facecolor(DARK_BG)
ax2.set_facecolor(DARK_BG)
for sp in ax2.spines.values(): sp.set_color('#333')

# % tiempo en cada zona por clase
inten_pct = (df_known.groupby(['cls','intensity']).size()
             .unstack(fill_value=0)
             .reindex(columns=INTENSITY_ORDER, fill_value=0))
inten_pct = inten_pct.div(inten_pct.sum(axis=1), axis=0) * 100

bottom = np.zeros(len(CLASSES_ORDER))
for zone, zcol in zip(INTENSITY_ORDER, INTENSITY_COLORS):
    vals = [inten_pct.loc[c, zone] if c in inten_pct.index else 0
            for c in CLASSES_ORDER]
    ax2.bar(CLASSES_ORDER, vals, bottom=bottom, color=zcol, label=zone, alpha=0.88)
    bottom += np.array(vals)

ax2.set_ylim(0, 100)
ax2.set_ylabel('% tiempo', color='#aaa')
ax2.tick_params(colors='#aaa', labelsize=9)
ax2.set_xticklabels(CLASSES_ORDER, rotation=25, ha='right')
for tick, cls_n in zip(ax2.get_xticklabels(), CLASSES_ORDER):
    tick.set_color(COLOR_MAP.get(cls_n, 'white'))
ax2.grid(axis='y', alpha=0.15, color='#555')
ax2.legend(fontsize=8, facecolor='#1a1a2e', labelcolor='white',
           edgecolor='#333', framealpha=0.8, loc='lower right', ncol=2)
ax2.set_title('Perfil de intensidad por clase (% tiempo en cada zona)',
              color='white', fontsize=10, fontweight='bold')
fig2.patch.set_facecolor(DARK_BG)
plt.tight_layout()
plt.show()


# ── Figura 3: mapa de velocidad sobre el campo ───────────
fig3, ax3 = plt.subplots(figsize=(13, 7))
fig3.patch.set_facecolor(DARK_BG)
draw_pitch(ax3, alpha_lines=0.5)

sc_data = df_known[df_known['speed_kmh'] > 2]
sc = ax3.scatter(sc_data['x_m'], sc_data['y_m'],
                 c=sc_data['speed_kmh'], cmap='plasma',
                 s=4, alpha=0.35, vmin=0, vmax=30, zorder=5)
cbar = fig3.colorbar(sc, ax=ax3, fraction=0.02, pad=0.02)
cbar.set_label('Velocidad (km/h)', color='white')
cbar.ax.yaxis.set_tick_params(color='white')
plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')

# Flechas de sprints
if len(df_sprints):
    for _, sp in df_sprints.iterrows():
        seg = df_known[(df_known['gid'] == sp['gid']) &
                       (df_known['frame'] >= sp['start_frame']) &
                       (df_known['frame'] <= sp['end_frame'])]
        if len(seg) >= 2:
            x0, y0 = seg.iloc[0][['x_m','y_m']]
            x1, y1 = seg.iloc[-1][['x_m','y_m']]
            ax3.annotate('', xy=(x1,y1), xytext=(x0,y0),
                         arrowprops=dict(arrowstyle='->',
                                         color=COLOR_MAP.get(sp['cls'],'#aaa'),
                                         lw=1.5, alpha=0.65), zorder=6)

ax3.set_title(f'Mapa de velocidad y trayectorias de sprint  '
              f'({len(df_sprints)} sprints >{SPRINT_KMH:.0f} km/h)',
              color='white', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.show()


# ── Resumen estadístico ───────────────────────────────────
print(f"\n{'═'*55}")
print(f"  {'Clase':<14}  {'V.media':>8}  {'V.max':>6}  {'Sprints':>8}")
print(f"  {'─'*42}")
for cls_n in CLASSES_ORDER:
    sub = df_known[df_known['cls'] == cls_n]
    if len(sub) == 0: continue
    vm  = sub['speed_kmh'].mean()
    vx  = sub['speed_kmh'].max()
    nsp = len(df_sprints[df_sprints['cls'] == cls_n]) if len(df_sprints) else 0
    print(f"  {cls_n:<14}  {vm:>6.1f} kmh  {vx:>5.1f}  {nsp:>8}")
print(f"{'═'*55}")

if len(df_sprints):
    print(f"\n  Max velocidad registrada: "
          f"{df_sprints['max_kmh'].max():.1f} km/h  "
          f"(ID #{int(df_sprints.loc[df_sprints['max_kmh'].idxmax(),'gid'])})")
    print(f"  Sprint mas largo: "
          f"{df_sprints['dist_m'].max():.0f} m  "
          f"({df_sprints['duration_s'].max():.1f} s)")
