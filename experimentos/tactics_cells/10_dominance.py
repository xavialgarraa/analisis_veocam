# ═══════════════════════════════════════════════════════════
#  DOMINANCIA TERRITORIAL Y PRESION
#
#  Barras verticales: azul hacia arriba = local dominando
#                     rojo hacia abajo  = visitante dominando
#
#  El indice combina:
#    1. Territorio: posicion media de cada equipo en el campo
#    2. Presion ofensiva: jugadores en el tercio rival
#    3. Peligro: jugadores dentro del area rival (16.5m)
#    4. Posicion del balon (si disponible)
# ═══════════════════════════════════════════════════════════

import ipywidgets as widgets
from IPython.display import display

# ── Parametros ────────────────────────────────────────────
WINDOW_FRAMES  = 15    # suavizado temporal (frames por barra)
AREA_DEPTH     = 16.5  # profundidad del area grande (m)
THIRD_W        = L_M / 3.0  # anchura de cada tercio

# Pesos del indice compuesto (suman 1.0)
W_TERRITORY    = 0.40   # posicion media del equipo
W_ATTACK_THIRD = 0.35   # jugadores en tercio atacante
W_BOX          = 0.15   # jugadores dentro del area
W_BALL         = 0.10   # posicion del balon (solo si disponible)

# ── Detectar direccion de ataque ──────────────────────────
# El equipo con mayor centroid_x ataca hacia la derecha (porteria en x=L_M)
# El equipo con menor centroid_x ataca hacia la izquierda (porteria en x=0)
_cx_home = df_known[df_known['cls'].isin(TEAM_HOME)]['x_m'].mean()
_cx_away = df_known[df_known['cls'].isin(TEAM_AWAY)]['x_m'].mean()

# home_attack_x: coordenada X de la porteria que ataca el local
if _cx_home > _cx_away:
    home_attack_x = L_M    # local ataca hacia la porteria en x=L_M
    away_attack_x = 0.0
else:
    home_attack_x = 0.0    # local ataca hacia la porteria en x=0
    away_attack_x = L_M

print(f"Deteccion de direccion de ataque:")
print(f"  Local    centroide X = {_cx_home:.1f} m  → ataca hacia x={home_attack_x:.0f}")
print(f"  Visitante centroide X = {_cx_away:.1f} m → ataca hacia x={away_attack_x:.0f}")


# ── Calcular indice de dominancia por frame ───────────────
def _dominance_per_frame(df_k, df_b,
                          home_attack=home_attack_x,
                          away_attack=away_attack_x):
    """
    Devuelve DataFrame con una fila por frame:
      dom_index  : [-1, +1]  positivo = local domina, negativo = visitante
      dom_smooth : version suavizada
      + componentes individuales para desglose
    """
    rows = []
    frames_all = sorted(df_k['frame'].unique())

    for frame in frames_all:
        df_f  = df_k[df_k['frame'] == frame]
        home  = df_f[df_f['cls'].isin(TEAM_HOME)]
        away  = df_f[df_f['cls'].isin(TEAM_AWAY)]
        if len(home) == 0 and len(away) == 0:
            continue

        n_home = max(len(home), 1)
        n_away = max(len(away), 1)

        # 1. TERRITORIO: posicion normalizada centroide
        #    Si home ataca a la derecha (x=L_M): cuanto mas alto sea cx_home, mejor
        #    Si home ataca a la izquierda (x=0):  cuanto mas bajo sea cx_home, mejor
        cx_h = home['x_m'].mean() if len(home) else L_M / 2
        cx_a = away['x_m'].mean() if len(away) else L_M / 2

        if home_attack == L_M:
            terr_home = (cx_h / L_M - 0.5) * 2          # [-1, +1]
            terr_away = (0.5 - cx_a / L_M) * 2
        else:
            terr_home = (0.5 - cx_h / L_M) * 2
            terr_away = (cx_a / L_M - 0.5) * 2

        terr = np.clip(terr_home - terr_away, -1, 1)

        # 2. TERCIO ATACANTE: fraccion de jugadores de campo en el tercio rival
        if home_attack == L_M:
            home_atk_third = (home['x_m'] > 2 * THIRD_W).sum()
            away_atk_third = (away['x_m'] < THIRD_W).sum()
        else:
            home_atk_third = (home['x_m'] < THIRD_W).sum()
            away_atk_third = (away['x_m'] > 2 * THIRD_W).sum()

        atk3 = np.clip(
            home_atk_third / n_home - away_atk_third / n_away, -1, 1)

        # 3. DENTRO DEL AREA: jugadores a menos de AREA_DEPTH de la porteria rival
        if home_attack == L_M:
            home_box = (home['x_m'] > L_M - AREA_DEPTH).sum()
            away_box = (away['x_m'] < AREA_DEPTH).sum()
        else:
            home_box = (home['x_m'] < AREA_DEPTH).sum()
            away_box = (away['x_m'] > L_M - AREA_DEPTH).sum()

        box_idx = np.clip(
            home_box / n_home - away_box / n_away, -1, 1)

        # 4. BALON (si disponible)
        ball_idx = 0.0
        if len(df_b):
            bf = df_b[df_b['frame'] == frame]
            if len(bf):
                bx = bf.iloc[0]['x_m']
                if home_attack == L_M:
                    ball_idx = np.clip((bx / L_M - 0.5) * 2, -1, 1)
                else:
                    ball_idx = np.clip((0.5 - bx / L_M) * 2, -1, 1)

        # INDICE COMPUESTO
        w_ball_eff = W_BALL if len(df_b) else 0.0
        w_rest     = 1.0 - w_ball_eff
        dom = (W_TERRITORY * terr +
               W_ATTACK_THIRD * atk3 +
               W_BOX * box_idx +
               w_ball_eff * ball_idx)
        # Renormalizar si no hay balon
        if w_ball_eff == 0.0:
            dom = dom / (W_TERRITORY + W_ATTACK_THIRD + W_BOX)

        rows.append({
            'frame':     frame,
            'time_s':    df_f['time_s'].iloc[0],
            'dom_index': round(float(dom), 4),
            'terr':      round(float(terr), 3),
            'atk3':      round(float(atk3), 3),
            'box':       round(float(box_idx), 3),
            'ball':      round(float(ball_idx), 3),
            'n_home_box': int(home_box),
            'n_away_box': int(away_box),
        })

    df_dom = pd.DataFrame(rows)
    if len(df_dom):
        df_dom['dom_smooth'] = (df_dom['dom_index']
                                .rolling(WINDOW_FRAMES, min_periods=1, center=True)
                                .mean()
                                .round(4))
    return df_dom


df_dom = _dominance_per_frame(df_known, df_ball)
print(f"\nDominancia calculada: {len(df_dom)} frames")
print(f"  Dominio local    : {(df_dom['dom_index'] > 0).mean()*100:.1f}% del tiempo")
print(f"  Dominio visitante: {(df_dom['dom_index'] < 0).mean()*100:.1f}% del tiempo")
print(f"  Indice medio: {df_dom['dom_index'].mean():+.3f}  "
      f"({'local' if df_dom['dom_index'].mean() > 0 else 'visitante'} domina globalmente)")


# ── FIGURA PRINCIPAL: barras de dominancia ───────────────
fig = plt.figure(figsize=(16, 11))
fig.patch.set_facecolor(DARK_BG)
gs  = plt.GridSpec(3, 1, figure=fig, height_ratios=[3, 1.2, 1.2],
                   hspace=0.12)

# ── Panel 1: barras verticales de dominancia ─────────────
ax_main = fig.add_subplot(gs[0])
ax_main.set_facecolor('#0a0f1a')
for sp in ax_main.spines.values(): sp.set_color('#222')

t   = df_dom['time_s'].values
dom = df_dom['dom_index'].values
smo = df_dom['dom_smooth'].values

# Barras coloreadas por signo
colors_bar = np.where(dom >= 0,
                      COLOR_MAP['player_home'],
                      COLOR_MAP['player_away'])
dt = np.diff(t).mean() if len(t) > 1 else 1.0
ax_main.bar(t, dom, width=dt * 0.85, color=colors_bar, alpha=0.55,
            align='center', zorder=2)

# Linea suavizada
ax_main.plot(t, smo, color='white', lw=2.0, zorder=4, alpha=0.9,
             label='Tendencia suavizada')

# Zona de relleno
ax_main.fill_between(t, smo, 0,
                     where=(smo >= 0), alpha=0.18,
                     color=COLOR_MAP['player_home'], zorder=3)
ax_main.fill_between(t, smo, 0,
                     where=(smo < 0),  alpha=0.18,
                     color=COLOR_MAP['player_away'], zorder=3)

# Linea de equilibrio
ax_main.axhline(0, color='white', lw=1.2, alpha=0.5, zorder=3)
ax_main.set_ylim(-1.05, 1.05)
ax_main.set_xlim(t[0] - 0.5, t[-1] + 0.5)
ax_main.set_ylabel('Indice de dominancia', color='#aaa', fontsize=10)
ax_main.tick_params(colors='#aaa', labelbottom=False)
ax_main.grid(axis='y', alpha=0.1, color='#555')

# Etiquetas de los extremos
ax_main.text(0.01, 0.97, 'LOCAL domina ▲',
             transform=ax_main.transAxes, color=COLOR_MAP['player_home'],
             fontsize=9, fontweight='bold', va='top')
ax_main.text(0.01, 0.03, '▼ VISITANTE domina',
             transform=ax_main.transAxes, color=COLOR_MAP['player_away'],
             fontsize=9, fontweight='bold', va='bottom')

# Marcar picos de presion (top 3 de cada equipo)
def _mark_peaks(ax, t, dom, color, n=3, positive=True):
    sign   = 1 if positive else -1
    signed = dom * sign
    idx    = np.argsort(-signed)[:n * 5]   # tomar mas para filtrar cercanos
    marked = []
    for i in idx:
        if signed[i] < 0.3:
            continue
        too_close = any(abs(t[i] - t[j]) < 3.0 for j in marked)
        if not too_close:
            marked.append(i)
        if len(marked) == n:
            break
    for i in marked:
        ax.annotate(f'{dom[i]:+.2f}',
                    xy=(t[i], dom[i]),
                    xytext=(t[i], dom[i] + sign * 0.18),
                    color=color, fontsize=7.5, ha='center',
                    fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color=color,
                                    lw=0.8, alpha=0.7))

_mark_peaks(ax_main, t, dom, COLOR_MAP['player_home'], positive=True)
_mark_peaks(ax_main, t, dom, COLOR_MAP['player_away'], positive=False)

ax_main.legend(fontsize=8, facecolor='#1a1a2e', labelcolor='white',
               edgecolor='#333', loc='upper right', framealpha=0.8)

# ── Panel 2: jugadores en el area ────────────────────────
ax_box = fig.add_subplot(gs[1], sharex=ax_main)
ax_box.set_facecolor('#0a0f1a')
for sp in ax_box.spines.values(): sp.set_color('#222')

t_b   = df_dom['time_s'].values
nh_b  = df_dom['n_home_box'].rolling(WINDOW_FRAMES, min_periods=1,
                                       center=True).mean().values \
        if hasattr(df_dom['n_home_box'], 'rolling') \
        else df_dom['n_home_box'].values
na_b  = df_dom['n_away_box'].rolling(WINDOW_FRAMES, min_periods=1,
                                       center=True).mean().values \
        if hasattr(df_dom['n_away_box'], 'rolling') \
        else df_dom['n_away_box'].values

# Recalcular rolling correctamente
nh_r = df_dom['n_home_box'].rolling(WINDOW_FRAMES, min_periods=1, center=True).mean()
na_r = df_dom['n_away_box'].rolling(WINDOW_FRAMES, min_periods=1, center=True).mean()

ax_box.fill_between(t_b, nh_r, alpha=0.5,
                     color=COLOR_MAP['player_home'], label='Local en area rival')
ax_box.fill_between(t_b, na_r, alpha=0.5,
                     color=COLOR_MAP['player_away'], label='Visitante en area rival')
ax_box.plot(t_b, nh_r, color=COLOR_MAP['player_home'], lw=1.2)
ax_box.plot(t_b, na_r, color=COLOR_MAP['player_away'], lw=1.2)
ax_box.set_ylabel('Jugadores\nen area', color='#aaa', fontsize=8)
ax_box.tick_params(colors='#aaa', labelbottom=False, labelsize=8)
ax_box.grid(alpha=0.1, color='#555')
ax_box.legend(fontsize=7.5, facecolor='#1a1a2e', labelcolor='white',
              edgecolor='#333', loc='upper right', framealpha=0.8, ncol=2)
ax_box.set_ylim(bottom=0)

# ── Panel 3: desglose de componentes ────────────────────
ax_comp = fig.add_subplot(gs[2], sharex=ax_main)
ax_comp.set_facecolor('#0a0f1a')
for sp in ax_comp.spines.values(): sp.set_color('#222')

roll = lambda s: df_dom[s].rolling(WINDOW_FRAMES, min_periods=1, center=True).mean()

ax_comp.plot(df_dom['time_s'], roll('terr'),
             color='#22c55e', lw=1.2, alpha=0.85, label='Territorio')
ax_comp.plot(df_dom['time_s'], roll('atk3'),
             color='#f59e0b', lw=1.2, alpha=0.85, label='3er tercio')
ax_comp.plot(df_dom['time_s'], roll('box'),
             color='#ef4444', lw=1.2, alpha=0.85, label='Area')
if df_dom['ball'].abs().sum() > 0:
    ax_comp.plot(df_dom['time_s'], roll('ball'),
                 color='#a855f7', lw=1.2, alpha=0.85, label='Balon')

ax_comp.axhline(0, color='white', lw=0.8, alpha=0.4)
ax_comp.set_ylim(-1.05, 1.05)
ax_comp.set_ylabel('Componentes', color='#aaa', fontsize=8)
ax_comp.set_xlabel('Tiempo (s)', color='#aaa', fontsize=9)
ax_comp.tick_params(colors='#aaa', labelsize=8)
ax_comp.grid(alpha=0.1, color='#555')
ax_comp.legend(fontsize=7.5, facecolor='#1a1a2e', labelcolor='white',
               edgecolor='#333', loc='upper right', framealpha=0.8, ncol=4)

dom_pct_h = (df_dom['dom_index'] > 0).mean() * 100
dom_pct_a = 100 - dom_pct_h
mean_idx  = df_dom['dom_index'].mean()
winner    = 'Local' if mean_idx > 0 else 'Visitante'

fig.suptitle(
    f'Dominancia territorial  —  '
    f'Local {dom_pct_h:.0f}%  vs  Visitante {dom_pct_a:.0f}%   '
    f'│  Indice medio: {mean_idx:+.2f}  ({winner} domina)',
    color='white', fontsize=12, fontweight='bold'
)
plt.savefig('dominancia_territorial.png', dpi=150,
            bbox_inches='tight', facecolor=DARK_BG)
plt.show()
print("Figura guardada: dominancia_territorial.png")


# ── FIGURA 2: mapa de campo con intensidad de presion ────
# Cuadriculado 6x4 — color = dominancia local acumulada en esa zona
fig2, ax2 = plt.subplots(figsize=(14, 7))
fig2.patch.set_facecolor(DARK_BG)
draw_pitch(ax2, alpha_lines=0.6)

NX, NY = 12, 8   # celdas de la cuadricula
zone_home = np.zeros((NY, NX), dtype=np.float32)
zone_away = np.zeros((NY, NX), dtype=np.float32)

for _, row in df_known[df_known['cls'].isin(TEAM_HOME)].iterrows():
    ix = int(np.clip(row['x_m'] / L_M * NX, 0, NX - 1))
    iy = int(np.clip(row['y_m'] / A_M * NY, 0, NY - 1))
    zone_home[iy, ix] += 1.0

for _, row in df_known[df_known['cls'].isin(TEAM_AWAY)].iterrows():
    ix = int(np.clip(row['x_m'] / L_M * NX, 0, NX - 1))
    iy = int(np.clip(row['y_m'] / A_M * NY, 0, NY - 1))
    zone_away[iy, ix] += 1.0

# Indice de zona: +1 = solo local, -1 = solo visitante
total = zone_home + zone_away + 1e-6
zone_idx = (zone_home - zone_away) / total   # [-1, +1]

# Colormap personalizado: rojo = visitante, blanco = equilibrio, azul = local
from matplotlib.colors import TwoSlopeNorm
norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
cmap = plt.cm.RdBu

im = ax2.imshow(zone_idx, extent=[0, L_M, A_M, 0],
                origin='upper', aspect='auto',
                cmap=cmap, norm=norm, alpha=0.55, zorder=4,
                interpolation='bilinear')
cbar2 = fig2.colorbar(im, ax=ax2, fraction=0.02, pad=0.02)
cbar2.set_label('← Visitante  |  Local →', color='white', fontsize=9)
cbar2.ax.yaxis.set_tick_params(color='white')
plt.setp(cbar2.ax.yaxis.get_ticklabels(), color='white')

ax2.set_title('Mapa de dominancia territorial por zona de campo',
              color='white', fontsize=11, fontweight='bold')
fig2.patch.set_facecolor(DARK_BG)
plt.tight_layout()
plt.show()


# ── Resumen estadistico ───────────────────────────────────
print(f"\n{'═'*55}")
print(f"  Dominio temporal")
print(f"  {'─'*40}")
print(f"  Local domina   : {dom_pct_h:.1f}% del tiempo")
print(f"  Visitante domina: {dom_pct_a:.1f}% del tiempo")
print(f"  Indice medio   : {mean_idx:+.3f}")
print(f"\n  Pico maximo local    : +{df_dom['dom_smooth'].max():.3f}  "
      f"(t={df_dom.loc[df_dom['dom_smooth'].idxmax(),'time_s']:.1f}s)")
print(f"  Pico maximo visitante: {df_dom['dom_smooth'].min():.3f}  "
      f"(t={df_dom.loc[df_dom['dom_smooth'].idxmin(),'time_s']:.1f}s)")
if df_dom['n_home_box'].max() > 0 or df_dom['n_away_box'].max() > 0:
    print(f"\n  Jugadores en area rival (media)")
    print(f"  Local    : {df_dom['n_home_box'].mean():.2f} jugadores")
    print(f"  Visitante: {df_dom['n_away_box'].mean():.2f} jugadores")
print(f"{'═'*55}")
