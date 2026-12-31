# ═══════════════════════════════════════════════════════════
#  POST-PROCESO: CONSOLIDACION DE IDs FRAGMENTADOS
#
#  Problema: el tracker puede asignar IDs nuevos cuando pierde
#  temporalmente un jugador (oclusion, fallo del modelo, jitter
#  de homografia). Resultado: 90 IDs para 22 jugadores reales.
#
#  Esta celda lee el CSV ya exportado y fusiona IDs que
#  claramente pertenecen al mismo jugador usando tres criterios:
#
#    1. Continuidad temporal: el gap entre el ultimo frame del
#       track A y el primer frame del track B es pequeño.
#    2. Continuidad espacial: la posicion final de A y la inicial
#       de B estan cerca (teniendo en cuenta la velocidad).
#    3. Coherencia de clase: ambos tienen la misma clase votada.
#
#  El resultado se guarda como un CSV nuevo con IDs limpios.
#  IMPORTANTE: ejecuta esta celda ANTES de las demas de tacticas.
# ═══════════════════════════════════════════════════════════

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings; warnings.filterwarnings('ignore')

# ── Parametros de consolidacion ───────────────────────────
# Gap maximo (frames) entre el fin de un track y el inicio del siguiente
# para que se consideren "el mismo jugador"
MAX_GAP_FRAMES = 90          # 3s a 30fps — amplio para cubrir oclusiones largas

# Distancia maxima (m) entre la ultima posicion de A y la primera de B
# Ampliado para cubrir el movimiento durante el gap:
# un jugador puede moverse ~6 m/s → en 3s = 18m. Pero queremos conservadores.
MAX_GAP_DIST_M = 12.0        # metros

# Minimo de frames para que un track sea considerado "real"
# Los ghost tracks (espectadores, detecciones falsas) suelen durar <5 frames
MIN_FRAMES_REAL = 5

# Activar debug: muestra los merges realizados
CONSOLIDATE_DEBUG = True

# ── Carga del CSV ──────────────────────────────────────────
# (ya cargado por 01_load_data.py — aqui lo recargamos por si
#  esta celda se ejecuta sola)
if 'df' not in dir() or len(df) == 0:
    import os
    CSV_PATH = "tracking_veo_panoramico_banyoles_f18000-18900.csv"
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"No se encontro {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    if 'time_s' not in df.columns:
        df['time_s'] = (df['frame'] - df['frame'].min()) / FPS
    print(f"CSV recargado: {len(df)} filas, {df['gid'].nunique()} IDs")


# ── Analisis previo: duracion de cada track ───────────────
def _track_summary(df_in):
    rows = []
    for gid, grp in df_in.groupby('gid'):
        grp_s = grp.sort_values('frame')
        cls_v = grp_s['cls'].mode()[0]
        rows.append({
            'gid':        gid,
            'cls':        cls_v,
            'n_frames':   len(grp_s),
            'f_start':    int(grp_s['frame'].min()),
            'f_end':      int(grp_s['frame'].max()),
            'x_start':    float(grp_s.iloc[0]['x_m']),
            'y_start':    float(grp_s.iloc[0]['y_m']),
            'x_end':      float(grp_s.iloc[-1]['x_m']),
            'y_end':      float(grp_s.iloc[-1]['y_m']),
        })
    return pd.DataFrame(rows).sort_values('f_start').reset_index(drop=True)


df_tracks = _track_summary(df)
n_ids_orig = df['gid'].nunique()

print(f"\n{'═'*55}")
print(f"  DIAGNOSTICO DE IDS")
print(f"  {'─'*50}")
print(f"  IDs totales           : {n_ids_orig}")
print(f"  IDs ≥ {MIN_FRAMES_REAL} frames (reales) : "
      f"{(df_tracks['n_frames'] >= MIN_FRAMES_REAL).sum()}")
print(f"  IDs ghost (<{MIN_FRAMES_REAL} frames)   : "
      f"{(df_tracks['n_frames'] < MIN_FRAMES_REAL).sum()}")
print(f"  Duracion media (frames): {df_tracks['n_frames'].mean():.1f}")
print(f"  Duracion mediana       : {df_tracks['n_frames'].median():.0f}")
print(f"  Track mas largo        : {df_tracks['n_frames'].max()} frames "
      f"(ID #{df_tracks.loc[df_tracks['n_frames'].idxmax(),'gid']})")


# ── Figura 1: histograma de duracion de tracks ────────────
fig_diag, axes_d = plt.subplots(1, 2, figsize=(14, 5))
fig_diag.patch.set_facecolor(DARK_BG)

ax_hist = axes_d[0]
ax_hist.set_facecolor(DARK_BG)
for sp in ax_hist.spines.values(): sp.set_color('#333')
bins = np.arange(0, min(df_tracks['n_frames'].max() + 10, 300), 5)
col_real  = np.where(
    df_tracks['n_frames'] >= MIN_FRAMES_REAL, '#22c55e', '#ef4444')
ax_hist.hist(df_tracks['n_frames'], bins=bins,
             color='#6366f1', edgecolor='#1a1a2e', lw=0.4, alpha=0.85)
ax_hist.axvline(MIN_FRAMES_REAL, color='#f59e0b', lw=1.5, ls='--',
                label=f'Umbral ghost ({MIN_FRAMES_REAL} frames)')
ax_hist.set_xlabel('Duracion del track (frames)', color='#aaa')
ax_hist.set_ylabel('Numero de IDs', color='#aaa')
ax_hist.tick_params(colors='#aaa')
ax_hist.grid(alpha=0.12, color='#555')
ax_hist.legend(fontsize=8, facecolor='#1a1a2e', labelcolor='white',
               edgecolor='#333', framealpha=0.8)
ax_hist.set_title('Distribucion de duracion de tracks', color='white',
                  fontsize=10, fontweight='bold')

# Diagrama de Gantt: tracks por ID (top 40 mas largos)
ax_gtt = axes_d[1]
ax_gtt.set_facecolor(DARK_BG)
for sp in ax_gtt.spines.values(): sp.set_color('#333')
top40 = df_tracks.nlargest(40, 'n_frames').sort_values('f_start')
colors_gtt = [COLOR_MAP.get(r.cls, '#888') for r in top40.itertuples()]
for i, (_, row) in enumerate(top40.iterrows()):
    ax_gtt.barh(i, row['f_end'] - row['f_start'],
                left=row['f_start'],
                height=0.7, color=colors_gtt[i], alpha=0.8)
ax_gtt.set_yticks(range(len(top40)))
ax_gtt.set_yticklabels([f"#{int(r.gid)}·{r.cls[:3]}" for r in top40.itertuples()],
                        fontsize=6.5, color='#aaa')
ax_gtt.set_xlabel('Frame', color='#aaa')
ax_gtt.tick_params(axis='x', colors='#aaa')
ax_gtt.grid(axis='x', alpha=0.12, color='#555')
ax_gtt.set_title('Gantt: 40 tracks mas largos', color='white',
                 fontsize=10, fontweight='bold')
# Leyenda de clases
handles_cls = [mpatches.Patch(color=COLOR_MAP.get(c,'#888'), label=c)
               for c in CLASSES_ORDER]
ax_gtt.legend(handles=handles_cls, fontsize=7, facecolor='#1a1a2e',
              labelcolor='white', edgecolor='#333', framealpha=0.8,
              loc='lower right')

fig_diag.suptitle('Diagnostico de fragmentacion de IDs', color='white',
                  fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('diagnostico_ids.png', dpi=130, bbox_inches='tight',
            facecolor=DARK_BG)
plt.show()
print("Figura guardada: diagnostico_ids.png")


# ── Algoritmo de consolidacion ────────────────────────────
def consolidate_ids(df_in, max_gap=MAX_GAP_FRAMES,
                    max_dist=MAX_GAP_DIST_M,
                    min_frames=MIN_FRAMES_REAL,
                    debug=CONSOLIDATE_DEBUG):
    """
    Fusiona IDs fragmentados en el DataFrame de tracking.

    Algoritmo:
    1. Para cada par de tracks (A termina antes que B):
       - Misma clase votada
       - Gap temporal <= max_gap frames
       - Distancia espacial entre pos_final(A) y pos_inicial(B) <= max_dist
    2. Se fusionan: todos los registros de B reciben el ID de A.
    3. Se repite hasta que no haya mas fusiones posibles (convergencia).

    Returns
    -------
    df_out : DataFrame con IDs consolidados
    merge_log : lista de tuplas (gid_a, gid_b, gap, dist, cls)
    """
    df_out   = df_in.copy()
    merge_log = []
    iteration = 0

    while True:
        iteration += 1
        tracks = _track_summary(df_out)
        # Filtrar ghost tracks (demasiado cortos para ser reales)
        real_tracks = tracks[tracks['n_frames'] >= min_frames].copy()

        merged_this_round = False

        # Ordenar por inicio para eficiencia
        real_tracks = real_tracks.sort_values('f_start')

        id_mapping = {}  # viejo_gid -> nuevo_gid

        for i, row_a in real_tracks.iterrows():
            # Candidatos B: empiezan despues de que A termina
            candidates = real_tracks[
                (real_tracks['f_start'] > row_a['f_end']) &
                (real_tracks['f_start'] - row_a['f_end'] <= max_gap) &
                (real_tracks['cls'] == row_a['cls'])
            ]

            best_b, best_score = None, np.inf
            for j, row_b in candidates.iterrows():
                dist = np.sqrt(
                    (row_b['x_start'] - row_a['x_end'])**2 +
                    (row_b['y_start'] - row_a['y_end'])**2
                )
                gap  = row_b['f_start'] - row_a['f_end']
                # Score combinado: distancia + fraccion del gap
                score = dist + gap / max_gap * 2.0
                if dist <= max_dist and score < best_score:
                    best_score = score
                    best_b     = row_b

            if best_b is not None:
                gid_a = int(row_a['gid'])
                gid_b = int(best_b['gid'])
                if gid_a != gid_b and gid_b not in id_mapping:
                    id_mapping[gid_b] = gid_a
                    gap  = int(best_b['f_start'] - row_a['f_end'])
                    dist = np.sqrt(
                        (best_b['x_start'] - row_a['x_end'])**2 +
                        (best_b['y_start'] - row_a['y_end'])**2
                    )
                    merge_log.append((gid_a, gid_b, gap, round(dist,1),
                                      row_a['cls']))
                    merged_this_round = True

        if not id_mapping:
            break

        # Aplicar el mapeo
        df_out['gid'] = df_out['gid'].apply(
            lambda g: id_mapping.get(g, g))

        if debug:
            print(f"  Iter {iteration}: fusionados {len(id_mapping)} pares "
                  f"→ IDs activos: {df_out['gid'].nunique()}")

        if not merged_this_round:
            break

    return df_out, merge_log


print(f"\nConsolidando IDs...")
df_consolidated, merge_log = consolidate_ids(df)

n_ids_final = df_consolidated['gid'].nunique()
print(f"\n{'═'*55}")
print(f"  RESULTADO DE CONSOLIDACION")
print(f"  {'─'*50}")
print(f"  IDs antes : {n_ids_orig}")
print(f"  IDs despues: {n_ids_final}  "
      f"(reduccion del {100*(n_ids_orig-n_ids_final)/n_ids_orig:.0f}%)")
print(f"  Fusiones realizadas: {len(merge_log)}")

if merge_log and CONSOLIDATE_DEBUG:
    print(f"\n  Detalle de fusiones:")
    print(f"  {'ID_A':>5} ← {'ID_B':>5}  {'Gap':>6}  {'Dist':>6}  Clase")
    print(f"  {'─'*40}")
    for a, b, gap, dist, cls in merge_log[:20]:
        print(f"  #{a:>4} ← #{b:>4}  {gap:>5}f  {dist:>5.1f}m  {cls}")
    if len(merge_log) > 20:
        print(f"  ... y {len(merge_log)-20} fusiones mas")


# ── Guardar CSV consolidado ───────────────────────────────
CSV_OUT = CSV_PATH.replace('.csv', '_consolidated.csv')
df_consolidated.to_csv(CSV_OUT, index=False)
print(f"\nCSV consolidado guardado: {CSV_OUT}")

# Reasignar df_known para que las celdas siguientes usen el consolidado
df       = df_consolidated
df_known = df[df['cls'].isin(CLASSES_ORDER)].copy()
print(f"df y df_known actualizados con IDs consolidados.")


# ── Figura 2: comparativa antes/despues ──────────────────
fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))
fig2.patch.set_facecolor(DARK_BG)

for ax, df_ref, title, n_ids in [
    (axes2[0], _track_summary(pd.read_csv(CSV_PATH)),
     f'ANTES — {n_ids_orig} IDs', n_ids_orig),
    (axes2[1], _track_summary(df_consolidated),
     f'DESPUES — {n_ids_final} IDs', n_ids_final),
]:
    ax.set_facecolor(DARK_BG)
    for sp in ax.spines.values(): sp.set_color('#333')
    # Gantt de todos los tracks, coloreados por clase
    df_ref_s = df_ref.sort_values('n_frames', ascending=False).head(50)
    for i, (_, row) in enumerate(df_ref_s.iterrows()):
        col = COLOR_MAP.get(row['cls'], '#888')
        ax.barh(i, row['f_end'] - row['f_start'],
                left=row['f_start'],
                height=0.8, color=col, alpha=0.75)
    ax.set_xlabel('Frame', color='#aaa', fontsize=8)
    ax.tick_params(colors='#aaa', labelsize=7)
    ax.set_yticks([])
    ax.grid(axis='x', alpha=0.12, color='#555')
    ax.set_title(title, color='white', fontsize=10, fontweight='bold')

fig2.suptitle('Consolidacion de IDs — comparativa', color='white',
              fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('consolidacion_ids.png', dpi=130, bbox_inches='tight',
            facecolor=DARK_BG)
plt.show()
print("Figura guardada: consolidacion_ids.png")
