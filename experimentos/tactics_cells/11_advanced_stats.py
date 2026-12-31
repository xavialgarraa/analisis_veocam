# ═══════════════════════════════════════════════════════════
#  ESTADISTICAS AVANZADAS — FUTBOL MODESTO
#
#  1. Indice de esfuerzo por jugador (distancia/min por posicion)
#  2. Cobertura defensiva (anchura de la linea defensiva en el tiempo)
#  3. Periodos de alta intensidad (ventanas de 30s con mas accion)
#  4. Proximidad entre jugadores (parejas que mas tiempo juntas)
#  5. Zona de peligro: entradas al area rival por equipo
# ═══════════════════════════════════════════════════════════
from scipy.spatial.distance import cdist as _cdist
import warnings; warnings.filterwarnings('ignore')

# ── Constantes locales (no vienen del notebook de tracking) ──
# Umbral para filtrar saltos de homografia (teletransportaciones)
_MAX_JUMP_M = 9.0    # si un jugador se mueve >9m entre frames, ignorar
# Tiempo total analizado
_t_seg = float(df['time_s'].max() - df['time_s'].min()) if len(df) else 30.0

# ── Asegurar columna speed_kmh ────────────────────────────
if 'speed_kmh' not in df_known.columns:
    if 'speed_ms' in df_known.columns:
        df_known['speed_kmh'] = df_known['speed_ms'] * MS_TO_KMH
    else:
        df_known['speed_kmh'] = 0.0

# ── 1. INDICE DE ESFUERZO ─────────────────────────────────
# Distancia total recorrida por jugador (filtrada de saltos)
def _player_distance(df_g):
    rows = []
    t_min = df_g['time_s'].max() / 60.0 if 'time_s' in df_g.columns else 1.0
    for gid, grp in df_g.groupby('gid'):
        grp = grp.sort_values('frame')
        cls = grp['cls'].mode()[0]
        dx  = grp['x_m'].diff().fillna(0)
        dy  = grp['y_m'].diff().fillna(0)
        d   = np.sqrt(dx**2 + dy**2)
        d[d > _MAX_JUMP_M] = 0   # filtrar teletransportaciones / gaps de homografia
        dist = d.sum()
        rows.append({
            'gid':        gid,
            'cls':        cls,
            'dist_m':     round(dist, 1),
            'dist_km':    round(dist / 1000, 3),
            'n_frames':   len(grp),
            'time_min':   round(len(grp) / FPS / 60, 2),
            'dist_min':   round(dist / max(len(grp)/FPS/60, 0.01), 1),
            'max_kmh':    round(grp['speed_kmh'].max(), 1) if 'speed_kmh' in grp else 0,
            'team':       'home' if cls in TEAM_HOME else 'away' if cls in TEAM_AWAY else 'ref',
        })
    return pd.DataFrame(rows).sort_values('dist_m', ascending=False)

df_effort = _player_distance(df_known)

# Referenciar con benchmark reales (futbol profesional ~10-12 km/partido)
# En 30s de muestreo, proporcional: ~83m/30s = un jugador activo normal
BENCH_MS  = 83.0   # metros esperados en 30s de juego activo
t_seg     = _t_seg                       # segundos totales del segmento analizado
bench_seg = BENCH_MS * (t_seg / 30.0)   # referencia proporcional al tiempo

# ── 2. COBERTURA DEFENSIVA ────────────────────────────────
# Ancho de la linea defensiva = rango Y de los 4 mas retrasados
def _defensive_coverage(df_k, cls_list, attack_right=True, n_def=4):
    rows = []
    for frame, grp in df_k[df_k['cls'].isin(cls_list)].groupby('frame'):
        pts = grp.sort_values('x_m' if attack_right else 'x_m',
                               ascending=attack_right)
        defenders = pts.head(n_def)
        if len(defenders) < 2:
            continue
        width = defenders['y_m'].max() - defenders['y_m'].min()
        depth = defenders['x_m'].std()
        rows.append({
            'frame':  frame,
            'time_s': grp['time_s'].iloc[0],
            'width':  round(width, 2),
            'depth_std': round(depth, 2),
        })
    return pd.DataFrame(rows)

_cx_h = df_known[df_known['cls'].isin(TEAM_HOME)]['x_m'].mean()
_cx_a = df_known[df_known['cls'].isin(TEAM_AWAY)]['x_m'].mean()
_home_right = _cx_h > _cx_a

cov_home = _defensive_coverage(df_known, TEAM_HOME, attack_right=_home_right)
cov_away = _defensive_coverage(df_known, TEAM_AWAY, attack_right=(not _home_right))

# ── 3. PERIODOS DE ALTA INTENSIDAD ───────────────────────
# Ventanas de 30s (900 frames) con mayor densidad de accion
WINDOW_S   = 15.0   # ventana en segundos
WINDOW_F   = int(WINDOW_S * FPS)
STEP_F     = int(5 * FPS)    # cada 5s

def _activity_score(df_g, start_f, end_f):
    """
    Score de actividad en una ventana de frames:
      - Numero de detecciones
      - Velocidad media
      - Jugadores en tercios extremos
    """
    sub = df_g[(df_g['frame'] >= start_f) & (df_g['frame'] < end_f)]
    if len(sub) == 0:
        return 0.0
    n_dets  = len(sub)
    v_mean  = sub['speed_kmh'].mean() if 'speed_kmh' in sub else 0.0
    extreme = ((sub['x_m'] < L_M * 0.2) | (sub['x_m'] > L_M * 0.8)).sum()
    return round(n_dets * 0.3 + v_mean * 0.5 + extreme * 0.2, 2)

# Inicializacion por si el segmento es demasiado corto para las ventanas
df_windows  = pd.DataFrame()
top_periods = pd.DataFrame()

frames_sorted = sorted(df_known['frame'].unique())
if len(frames_sorted) > WINDOW_F:
    f_min, f_max = frames_sorted[0], frames_sorted[-1]
    windows = []
    for f_start in range(f_min, f_max - WINDOW_F, STEP_F):
        score = _activity_score(df_known, f_start, f_start + WINDOW_F)
        t_s = (f_start - f_min) / FPS
        windows.append({'f_start': f_start, 'time_s': round(t_s, 1),
                        'score': score})
    df_windows = pd.DataFrame(windows).sort_values('score', ascending=False)
    top_periods = df_windows.head(5).reset_index(drop=True)
else:
    df_windows = pd.DataFrame()
    top_periods = pd.DataFrame()

# ── 4. PROXIMIDAD ENTRE JUGADORES ────────────────────────
# Top 10 parejas que mas tiempo pasan cerca (< 5m)
PROX_DIST  = 5.0
def _player_proximity(df_g, prox_m=PROX_DIST):
    counts = {}
    for frame, grp in df_g.groupby('frame'):
        players = grp[['gid', 'x_m', 'y_m', 'cls']].values
        for i in range(len(players)):
            for j in range(i+1, len(players)):
                d = np.sqrt((players[i,1]-players[j,1])**2 +
                            (players[i,2]-players[j,2])**2)
                if d < prox_m:
                    key = (int(players[i,0]), int(players[j,0]))
                    counts[key] = counts.get(key, 0) + 1
    rows = [{'gid_a': k[0], 'gid_b': k[1],
             'frames_close': v, 'time_s': round(v/FPS, 1)}
            for k, v in counts.items()]
    return pd.DataFrame(rows).sort_values('frames_close', ascending=False) \
           if rows else pd.DataFrame()

df_prox = _player_proximity(df_known)

# ── 5. ENTRADAS AL AREA RIVAL ────────────────────────────
AREA_W  = 40.32 / 2   # semi-anchura del area grande
def _box_entries(df_g, cls_list, attack_right=True):
    """Detecta cada vez que un jugador entra al area rival."""
    entries = []
    for gid, grp in df_g[df_g['cls'].isin(cls_list)].groupby('gid'):
        grp = grp.sort_values('frame')
        in_box = False
        for _, row in grp.iterrows():
            xm, ym = row['x_m'], row['y_m']
            if attack_right:
                inside = xm > L_M - 16.5 and abs(ym - A_M/2) < AREA_W
            else:
                inside = xm < 16.5 and abs(ym - A_M/2) < AREA_W
            if inside and not in_box:
                entries.append({'gid': gid, 'cls': row['cls'],
                                'frame': row['frame'], 'time_s': row['time_s'],
                                'x_m': xm, 'y_m': ym})
                in_box = True
            elif not inside:
                in_box = False
    return pd.DataFrame(entries)

entries_home = _box_entries(df_known, TEAM_HOME, attack_right=_home_right)
entries_away = _box_entries(df_known, TEAM_AWAY, attack_right=(not _home_right))


# ════════════════════════════════════════════════════════
# FIGURA 1: Esfuerzo por jugador
# ════════════════════════════════════════════════════════
fig1, axes = plt.subplots(1, 2, figsize=(16, 6))
fig1.patch.set_facecolor(DARK_BG)

# Panel A: distancia total por jugador (top 20)
ax_d = axes[0]
ax_d.set_facecolor(DARK_BG)
for sp in ax_d.spines.values(): sp.set_color('#333')

top20 = df_effort.head(20)
bar_c = [COLOR_MAP.get(r.cls, '#aaa') for r in top20.itertuples()]
ax_d.barh([f"#{int(r.gid)} · {r.cls[:3]}" for r in top20.itertuples()],
          top20['dist_m'], color=bar_c, edgecolor='#333', lw=0.5)
ax_d.axvline(bench_seg, color='#f59e0b', lw=1.5, ls='--',
             label=f'Referencia actividad ({bench_seg:.0f} m/{t_seg:.0f}s)')
ax_d.invert_yaxis()
ax_d.set_xlabel('Distancia recorrida (m)', color='#aaa')
ax_d.tick_params(colors='#aaa', labelsize=8)
ax_d.grid(axis='x', alpha=0.15, color='#555')
ax_d.legend(fontsize=8, facecolor='#1a1a2e', labelcolor='white',
            edgecolor='#333', framealpha=0.8)
ax_d.set_title('Top 20 jugadores — distancia recorrida', color='white',
               fontsize=10, fontweight='bold')

# Panel B: distancia/min por clase (intensidad normalizada)
ax_i = axes[1]
ax_i.set_facecolor(DARK_BG)
for sp in ax_i.spines.values(): sp.set_color('#333')

dm_cls = df_effort.groupby('cls')['dist_min'].mean().reindex(CLASSES_ORDER).dropna()
ax_i.bar(dm_cls.index, dm_cls.values,
         color=[COLOR_MAP.get(c,'#aaa') for c in dm_cls.index],
         edgecolor='#333', lw=0.5, alpha=0.85)
ax_i.set_ylabel('Distancia / min (m/min)', color='#aaa')
ax_i.tick_params(colors='#aaa', labelsize=9)
ax_i.set_xticklabels(dm_cls.index, rotation=25, ha='right')
ax_i.grid(axis='y', alpha=0.15, color='#555')
ax_i.set_title('Intensidad media por posicion (m/min)', color='white',
               fontsize=10, fontweight='bold')
# Referencia: ~120 m/min = jugador profesional activo
ax_i.axhline(120, color='#f59e0b', lw=1, ls='--', alpha=0.6,
             label='Ref. profesional (~120 m/min)')
ax_i.legend(fontsize=8, facecolor='#1a1a2e', labelcolor='white',
            edgecolor='#333', framealpha=0.8)
for tick, c in zip(ax_i.get_xticklabels(), dm_cls.index):
    tick.set_color(COLOR_MAP.get(c, 'white'))

fig1.suptitle('Indice de esfuerzo fisico', color='white',
              fontsize=12, fontweight='bold')
plt.tight_layout()
plt.show()


# ════════════════════════════════════════════════════════
# FIGURA 2: Cobertura defensiva + periodos de intensidad
# ════════════════════════════════════════════════════════
fig2, axes2 = plt.subplots(2, 1, figsize=(14, 9), sharex=False)
fig2.patch.set_facecolor(DARK_BG)

# Panel A: cobertura defensiva en el tiempo
ax_cov = axes2[0]
ax_cov.set_facecolor(DARK_BG)
for sp in ax_cov.spines.values(): sp.set_color('#333')

if len(cov_home):
    roll_h = cov_home['width'].rolling(15, min_periods=1, center=True).mean()
    ax_cov.plot(cov_home['time_s'], roll_h,
                color=COLOR_MAP['player_home'], lw=1.5, label='Local (ancho linea)')
if len(cov_away):
    roll_a = cov_away['width'].rolling(15, min_periods=1, center=True).mean()
    ax_cov.plot(cov_away['time_s'], roll_a,
                color=COLOR_MAP['player_away'], lw=1.5, label='Visitante (ancho linea)')

ax_cov.axhline(40.32, color='white', lw=0.8, ls='--', alpha=0.3,
               label='Ancho total del area grande (40m)')
ax_cov.set_ylabel('Ancho linea defensiva (m)', color='#aaa')
ax_cov.set_xlabel('Tiempo (s)', color='#aaa')
ax_cov.tick_params(colors='#aaa')
ax_cov.grid(alpha=0.12, color='#555')
ax_cov.legend(fontsize=8, facecolor='#1a1a2e', labelcolor='white',
              edgecolor='#333', framealpha=0.8)
ax_cov.set_title('Cobertura de la linea defensiva (4 mas retrasados)',
                 color='white', fontsize=10, fontweight='bold')

# Panel B: score de actividad por ventana de 15s
ax_act = axes2[1]
ax_act.set_facecolor(DARK_BG)
for sp in ax_act.spines.values(): sp.set_color('#333')

if len(df_windows):
    ax_act.bar(df_windows['time_s'], df_windows['score'],
               width=WINDOW_S * 0.8, color='#6366f1', alpha=0.7,
               edgecolor='#333', lw=0.3)
    # Marcar top 3 periodos
    if len(top_periods) >= 3:
        for i, row in top_periods.head(3).iterrows():
            ax_act.axvspan(row['time_s'], row['time_s'] + WINDOW_S,
                           alpha=0.25, color='#f59e0b', zorder=0)
            ax_act.text(row['time_s'] + WINDOW_S/2, row['score'] * 1.02,
                        f"Top {i+1}", color='#f59e0b', fontsize=8,
                        ha='center', fontweight='bold')

ax_act.set_xlabel('Tiempo (s)', color='#aaa')
ax_act.set_ylabel('Score de actividad', color='#aaa')
ax_act.tick_params(colors='#aaa')
ax_act.grid(alpha=0.12, color='#555')
ax_act.set_title(f'Periodos de alta intensidad (ventanas de {WINDOW_S:.0f}s)',
                 color='white', fontsize=10, fontweight='bold')

fig2.suptitle('Cobertura defensiva e intensidad del juego',
              color='white', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.show()


# ════════════════════════════════════════════════════════
# FIGURA 3: Entradas al area + proximidad de jugadores
# ════════════════════════════════════════════════════════
fig3, axes3 = plt.subplots(1, 2, figsize=(16, 6))
fig3.patch.set_facecolor(DARK_BG)

# Panel A: mapa de entradas al area
ax_ent = axes3[0]
draw_pitch(ax_ent, alpha_lines=0.5)

for entries, col, lbl in [
    (entries_home, COLOR_MAP['player_home'], 'Local'),
    (entries_away, COLOR_MAP['player_away'], 'Visitante'),
]:
    if len(entries):
        ax_ent.scatter(entries['x_m'], entries['y_m'],
                       color=col, s=60, alpha=0.7, zorder=5,
                       edgecolors='white', lw=0.5,
                       label=f'{lbl}: {len(entries)} entradas')

# Dibujar areas
for xg, w in [(0, 16.5), (L_M - 16.5, 16.5)]:
    ax_ent.add_patch(plt.Rectangle((xg, A_M/2 - AREA_W), w, 2*AREA_W,
                                    fill=False, edgecolor='#f59e0b',
                                    lw=2, ls='--', zorder=4, alpha=0.6))

ax_ent.legend(fontsize=9, facecolor='#1a1a2e', labelcolor='white',
              edgecolor='#333', framealpha=0.85)
ax_ent.set_title('Entradas al area rival (peligro ofensivo)',
                 color='white', fontsize=10, fontweight='bold')

# Panel B: top 10 parejas de jugadores que mas tiempo juntos
ax_prx = axes3[1]
ax_prx.set_facecolor(DARK_BG)
for sp in ax_prx.spines.values(): sp.set_color('#333')

if len(df_prox) >= 2:
    top_prox = df_prox.head(10)
    ax_prx.barh(
        [f"#{int(r.gid_a)}–#{int(r.gid_b)}" for r in top_prox.itertuples()],
        top_prox['time_s'],
        color='#6366f1', edgecolor='#333', lw=0.5, alpha=0.8
    )
    ax_prx.invert_yaxis()
    ax_prx.set_xlabel('Tiempo juntos (s)', color='#aaa')
    ax_prx.tick_params(colors='#aaa', labelsize=9)
    ax_prx.grid(axis='x', alpha=0.15, color='#555')
ax_prx.set_title(f'Parejas mas tiempo cerca (< {PROX_DIST}m)',
                 color='white', fontsize=10, fontweight='bold')

fig3.suptitle('Peligro ofensivo y relaciones entre jugadores',
              color='white', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.show()


# ── Resumen textual ───────────────────────────────────────
print(f"\n{'═'*58}")
print(f"  RESUMEN DE ESFUERZO FISICO")
print(f"  {'─'*52}")
print(f"  {'Clase':<14} {'Dist.media':>10} {'Dist.max':>9} {'m/min':>7}")
print(f"  {'─'*52}")
for cls_n in CLASSES_ORDER:
    sub = df_effort[df_effort['cls'] == cls_n]
    if not len(sub): continue
    print(f"  {cls_n:<14} {sub['dist_m'].mean():>8.0f}m  "
          f"{sub['dist_m'].max():>7.0f}m  {sub['dist_min'].mean():>6.0f}")

print(f"\n  Referencia (30s activos): ~{bench_seg:.0f}m")
print(f"\n  Entradas al area rival")
print(f"  Local    : {len(entries_home)}")
print(f"  Visitante: {len(entries_away)}")

if len(top_periods):
    print(f"\n  Top 3 periodos de mayor intensidad:")
    for i, row in top_periods.head(3).iterrows():
        print(f"    {i+1}. t={row['time_s']:.0f}s–{row['time_s']+WINDOW_S:.0f}s  "
              f"(score={row['score']:.1f})")
print(f"{'═'*58}")
