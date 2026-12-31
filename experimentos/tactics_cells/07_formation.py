# ═══════════════════════════════════════════════════════════
#  FORMACION TACTICA
#  Deteccion automatica de formacion (4-3-3, 4-4-2, etc.)
#  Posiciones medias · Lineas · Distancias entre lineas
# ═══════════════════════════════════════════════════════════
from sklearn.cluster import KMeans as _KMeans
import warnings as _w; _w.filterwarnings('ignore')

# ── Parametros ────────────────────────────────────────────
MIN_FRAMES_PLAYER = 20    # minimo de frames para considerar un jugador
N_LINES           = 4     # numero de lineas de clustering (GK + DEF + MED + ATK)
MAX_PLAYERS_TEAM  = 11    # tomar solo los 11 con mas presencia (= once titular)

# Nombres de formaciones canonicas (se busca el mas cercano)
_FORMATION_NAMES = {
    (1, 4, 4, 2): '4-4-2',
    (1, 4, 3, 3): '4-3-3',
    (1, 4, 2, 3, 1): '4-2-3-1',
    (1, 3, 5, 2): '3-5-2',
    (1, 3, 4, 3): '3-4-3',
    (1, 5, 3, 2): '5-3-2',
    (1, 4, 1, 4, 1): '4-1-4-1',
    (1, 4, 5, 1): '4-5-1',
    (1, 3, 3, 3, 1): '3-3-3-1',
    (1, 4, 4, 1, 1): '4-4-1-1',
}

def _closest_formation(line_counts):
    """Devuelve el nombre de formacion mas parecido al vector de lineas."""
    counts = tuple(line_counts)
    if counts in _FORMATION_NAMES:
        return _FORMATION_NAMES[counts]
    # Buscar el mas cercano por distancia L1
    best, best_d = '?', 999
    for canon, name in _FORMATION_NAMES.items():
        # Alinear por longitud (comparar solo lineas comunes)
        n = min(len(canon), len(counts))
        d = sum(abs(a - b) for a, b in zip(canon[:n], counts[:n]))
        d += abs(len(canon) - len(counts)) * 2   # penalizar lineas extra/faltantes
        if d < best_d:
            best_d, best = d, name
    return best


def _avg_positions(df_k, cls_list, min_frames=MIN_FRAMES_PLAYER,
                   max_players=MAX_PLAYERS_TEAM):
    """
    Calcula la posicion media de cada jugador.
    Luego recorta a los `max_players` con mas presencia (frames detectados),
    que corresponden al once titular real.

    Prioridad: porteros primero (gk_home / gk_away), luego campo por presencia.
    """
    rows = []
    for gid, grp in df_k[df_k['cls'].isin(cls_list)].groupby('gid'):
        if len(grp) < min_frames:
            continue
        cls_mode = grp['cls'].mode()[0]
        rows.append({
            'gid':    gid,
            'cls':    cls_mode,
            'mean_x': round(grp['x_m'].mean(), 2),
            'mean_y': round(grp['y_m'].mean(), 2),
            'std_x':  round(grp['x_m'].std(), 2),
            'std_y':  round(grp['y_m'].std(), 2),
            'n':      len(grp),
        })
    df_out = pd.DataFrame(rows)
    if len(df_out) == 0:
        return df_out

    # Ordenar: porteros primero, luego por n descendente
    is_gk = df_out['cls'].str.startswith('gk')
    df_gk  = df_out[is_gk].nlargest(1, 'n')        # max 1 portero
    df_field = df_out[~is_gk].nlargest(max_players - len(df_gk), 'n')
    df_out = pd.concat([df_gk, df_field]).reset_index(drop=True)

    print(f"  Jugadores seleccionados: {len(df_out)} "
          f"(de {len(rows)} con >{min_frames} frames)")
    return df_out


def _detect_formation(avg_df, team_name='Equipo', n_lines=N_LINES,
                      is_inverted=False):
    """
    Detecta la formacion de un equipo a partir de las posiciones medias.

    Parametros
    ----------
    avg_df      : DataFrame con columnas mean_x, mean_y, gid, cls
    team_name   : nombre para los prints
    n_lines     : numero de lineas a detectar (normalmente 4 = GK+DEF+MED+ATK)
    is_inverted : True si el equipo ataca hacia la derecha (X invertido)

    Devuelve
    --------
    dict con: formation_str, lines, inter_line_distances, avg_df_with_line
    """
    if len(avg_df) < 4:
        print(f"  {team_name}: insuficientes jugadores ({len(avg_df)})")
        return None

    pts = avg_df[['mean_x']].values
    k   = min(n_lines, len(avg_df))
    km  = _KMeans(n_clusters=k, n_init=20, random_state=42)
    km.fit(pts)

    avg_df = avg_df.copy()
    avg_df['line_raw'] = km.labels_

    # Ordenar lineas por X (de menor a mayor = del portero al delantero)
    line_centers = {i: km.cluster_centers_[i][0] for i in range(k)}
    sorted_lines = sorted(line_centers.keys(), key=lambda i: line_centers[i])
    line_rank    = {old: new for new, old in enumerate(sorted_lines)}
    avg_df['line'] = avg_df['line_raw'].map(line_rank)

    # Si el equipo ataca hacia la derecha, invertir el orden de lineas
    if is_inverted:
        max_line = avg_df['line'].max()
        avg_df['line'] = max_line - avg_df['line']

    # Resumen por linea
    lines = []
    for line_idx in sorted(avg_df['line'].unique()):
        grp = avg_df[avg_df['line'] == line_idx]
        lines.append({
            'line':     line_idx,
            'n':        len(grp),
            'mean_x':   round(grp['mean_x'].mean(), 1),
            'mean_y':   round(grp['mean_y'].mean(), 1),
            'players':  list(grp['gid'].values),
        })
    lines_df = pd.DataFrame(lines).sort_values('mean_x').reset_index(drop=True)

    # Distancias entre lineas consecutivas
    inter_dists = []
    for i in range(len(lines_df) - 1):
        d = abs(lines_df.iloc[i+1]['mean_x'] - lines_df.iloc[i]['mean_x'])
        inter_dists.append(round(d, 1))

    line_counts  = list(lines_df['n'])
    formation_str = _closest_formation(line_counts)
    raw_str       = '-'.join(str(n) for n in line_counts)

    return {
        'formation':        formation_str,
        'raw':              raw_str,
        'lines_df':         lines_df,
        'inter_dists':      inter_dists,
        'avg_df':           avg_df,
    }


# ── Calcular posiciones medias ────────────────────────────
avg_home = _avg_positions(df_known, TEAM_HOME)
avg_away = _avg_positions(df_known, TEAM_AWAY)

# Detectar si los equipos atacan a izquierda o derecha segun centroide
home_cx = avg_home['mean_x'].mean() if len(avg_home) else L_M / 2
away_cx = avg_away['mean_x'].mean() if len(avg_away) else L_M / 2
# El equipo con menor X medio ataca hacia la derecha (invertido en nuestra convencion)
home_inv = home_cx < away_cx

form_home = _detect_formation(avg_home, 'Local',     is_inverted=home_inv)
form_away = _detect_formation(avg_away, 'Visitante', is_inverted=(not home_inv))


# ── Print de resultados ───────────────────────────────────
def _print_formation(result, team_name):
    if result is None:
        return
    print(f"\n{'═'*50}")
    print(f"  {team_name}  —  Formacion detectada: {result['formation']}")
    print(f"  (distribucion real de lineas: {result['raw']})")
    print(f"  {'Linea':<8} {'X medio':>8} {'N jugadores':>12}  IDs")
    print(f"  {'─'*45}")
    line_names = {0: 'Portero', 1: 'Defensa', 2: 'Medio', 3: 'Ataque', 4: 'Segunda'}
    for i, row in result['lines_df'].iterrows():
        lname = line_names.get(i, f'L{i}')
        ids_str = ' '.join(f'#{int(g)}' for g in row['players'])
        print(f"  {lname:<8} {row['mean_x']:>7.1f}m {row['n']:>8}  {ids_str}")
    print(f"\n  Distancias entre lineas:")
    lnames = list(line_names.values())
    for i, d in enumerate(result['inter_dists']):
        ln1 = lnames[i] if i < len(lnames) else f'L{i}'
        ln2 = lnames[i+1] if i+1 < len(lnames) else f'L{i+1}'
        print(f"    {ln1} → {ln2}: {d:.1f} m")

_print_formation(form_home, 'Local')
_print_formation(form_away, 'Visitante')


# ── Figura: posiciones medias con formacion ───────────────
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
fig.patch.set_facecolor(DARK_BG)

LINE_COLORS = ['#6366f1', '#22c55e', '#f59e0b', '#ef4444', '#a855f7']

for ax, avg_df, result, team_cls, team_name, main_col in [
    (axes[0], avg_home, form_home, TEAM_HOME, 'Local',     COLOR_MAP['player_home']),
    (axes[1], avg_away, form_away, TEAM_AWAY, 'Visitante', COLOR_MAP['player_away']),
]:
    draw_pitch(ax, alpha_lines=0.55)

    if result is None or len(avg_df) == 0:
        ax.set_title(f'{team_name} — sin datos', color='white', fontsize=10)
        continue

    av = result['avg_df']

    # Dibujar lineas verticales (posicion media de cada linea)
    for _, lrow in result['lines_df'].iterrows():
        lcol = LINE_COLORS[int(lrow['line']) % len(LINE_COLORS)]
        ax.axvline(lrow['mean_x'], color=lcol, lw=1.0, ls='--', alpha=0.5, zorder=2)

    # Conectar jugadores de la misma linea con una linea horizontal
    for line_idx, grp in av.groupby('line'):
        lcol = LINE_COLORS[int(line_idx) % len(LINE_COLORS)]
        if len(grp) > 1:
            grp_s = grp.sort_values('mean_y')
            ax.plot(grp_s['mean_x'], grp_s['mean_y'],
                    color=lcol, lw=1.5, alpha=0.6, zorder=3)

    # Jugadores: elipse de dispersion + punto + ID + nombre de linea
    line_label_names = {0: 'PT', 1: 'DF', 2: 'MC', 3: 'DL', 4: '2a'}
    for _, row in av.iterrows():
        col   = COLOR_MAP.get(row['cls'], main_col)
        lcol  = LINE_COLORS[int(row['line']) % len(LINE_COLORS)]
        from matplotlib.patches import Ellipse as _E
        ell = _E((row['mean_x'], row['mean_y']),
                 width=row['std_x'] * 2, height=row['std_y'] * 2,
                 fill=True, facecolor=col, alpha=0.15,
                 edgecolor=lcol, lw=1.2, zorder=4)
        ax.add_patch(ell)
        ax.scatter(row['mean_x'], row['mean_y'],
                   color=col, s=130, zorder=6,
                   edgecolors='white', lw=0.8)
        ax.text(row['mean_x'], row['mean_y'] - 2.2,
                f"#{int(row['gid'])}", color='white', fontsize=7.5,
                ha='center', fontweight='bold', zorder=7)
        # Etiqueta de linea encima del jugador
        lname = line_label_names.get(int(row['line']), '')
        ax.text(row['mean_x'], row['mean_y'] + 1.8,
                lname, color=lcol, fontsize=6.5,
                ha='center', alpha=0.85, zorder=7)

    form_str = result['formation'] if result else '?'
    raw_str  = result['raw'] if result else ''
    ax.set_title(
        f"{team_name}  —  {form_str}  ({raw_str})  ·  {len(av)} jugadores",
        color='white', fontsize=10, fontweight='bold'
    )

    # Leyenda de lineas
    handles = [mpatches.Patch(color=LINE_COLORS[i], label=f"Linea {i+1}  "
                              f"(x̄={result['lines_df'].iloc[i]['mean_x']:.0f}m)")
               for i in range(len(result['lines_df']))]
    ax.legend(handles=handles, loc='lower right', fontsize=7.5,
              facecolor='#1a1a2e', labelcolor='white',
              edgecolor='#333', framealpha=0.85)

fig.suptitle('Formacion tactica — posicion media de jugadores',
             color='white', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('formacion_tactica.png', dpi=150, bbox_inches='tight',
            facecolor=DARK_BG)
plt.show()
print("\nFigura guardada: formacion_tactica.png")


# ── Tabla comparativa de distancias entre lineas ─────────
def _print_inter_table(result_h, result_a):
    if result_h is None or result_a is None:
        return
    lnames = ['PT→DEF', 'DEF→MC', 'MC→DL', 'DL→2a']
    print(f"\n{'─'*48}")
    print(f"  {'Tramo':<12}  {'Local':>8}  {'Visitante':>10}")
    print(f"  {'─'*36}")
    max_lines = max(len(result_h['inter_dists']), len(result_a['inter_dists']))
    for i in range(max_lines):
        dh = f"{result_h['inter_dists'][i]:.1f} m" if i < len(result_h['inter_dists']) else '—'
        da = f"{result_a['inter_dists'][i]:.1f} m" if i < len(result_a['inter_dists']) else '—'
        lbl = lnames[i] if i < len(lnames) else f'L{i}→L{i+1}'
        print(f"  {lbl:<12}  {dh:>8}  {da:>10}")
    print(f"  {'─'*36}")
    # Profundidad total (portero a delantero)
    tot_h = sum(result_h['inter_dists'])
    tot_a = sum(result_a['inter_dists'])
    print(f"  {'TOTAL':<12}  {tot_h:>6.1f} m  {tot_a:>8.1f} m")

_print_inter_table(form_home, form_away)
