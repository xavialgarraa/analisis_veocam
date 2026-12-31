# ═══════════════════════════════════════════════════════════
#  ZONAS DE CONTROL — DIAGRAMA DE VORONOI
#  Muestra quien controla cada zona del campo en un instante
# ═══════════════════════════════════════════════════════════

import ipywidgets as widgets
from IPython.display import display

# ── Colores Voronoi ───────────────────────────────────────
VORONOI_ALPHA = 0.35

def _fill_voronoi_on_field(ax, players, lm=L_M, am=A_M, res=200):
    """
    Rasteriza el diagrama de Voronoi sobre el campo usando
    nearest-neighbor en una cuadricula (no depende de scipy.Voronoi
    para evitar problemas con pocos puntos).
    """
    if len(players) < 2:
        return
    xs = np.linspace(0, lm, res)
    ys = np.linspace(0, am, res)
    xx, yy = np.meshgrid(xs, ys)
    grid   = np.stack([xx.ravel(), yy.ravel()], axis=1)  # (res², 2)

    pts  = np.array([[p['x'], p['y']] for p in players])
    cols = np.array([p['color'] for p in players])

    # Distancia de cada punto del grid a cada jugador
    dists   = np.linalg.norm(grid[:, None, :] - pts[None, :, :], axis=2)
    nearest = np.argmin(dists, axis=1)

    # Renderizar como imagen RGBA
    from matplotlib.colors import to_rgba
    img_flat = np.array([to_rgba(cols[idx], alpha=VORONOI_ALPHA)
                          for idx in nearest])
    img = img_flat.reshape(res, res, 4)
    ax.imshow(img, extent=[0, lm, am, 0], origin='upper',
              aspect='auto', zorder=3, interpolation='nearest')


def _draw_voronoi_frame(frame_idx):
    df_f = df_known[df_known['frame'] == frame_idx]
    if len(df_f) == 0:
        print(f"Sin datos para frame {frame_idx}")
        return

    players = []
    for _, row in df_f.iterrows():
        players.append({
            'x':     row['x_m'],
            'y':     row['y_m'],
            'cls':   row['cls'],
            'gid':   int(row['gid']),
            'color': COLOR_MAP.get(row['cls'], '#888'),
        })

    fig, ax = plt.subplots(figsize=(13, 7))
    fig.patch.set_facecolor(DARK_BG)
    draw_pitch(ax, alpha_lines=0.7)

    _fill_voronoi_on_field(ax, players)

    # Posiciones de jugadores encima
    for p in players:
        col = COLOR_MAP.get(p['cls'], '#888')
        ax.scatter(p['x'], p['y'], color=col, s=120, zorder=7,
                   edgecolors='white', linewidths=0.8)
        ax.text(p['x'], p['y'] - 1.8, f"#{p['gid']}", color='white',
                fontsize=7, ha='center', fontweight='bold', zorder=8)

    # Balon si hay datos
    if len(df_ball):
        ball_f = df_ball[df_ball['frame'] == frame_idx]
        if len(ball_f):
            bx, by = ball_f.iloc[0][['x_m', 'y_m']]
            ax.scatter(bx, by, color=COLOR_MAP['ball'], s=180,
                       marker='o', zorder=9, edgecolors='white', lw=1.5)

    # Leyenda
    handles = [mpatches.Patch(color=COLOR_MAP[c], label=c, alpha=0.8)
               for c in ['player_home', 'player_away', 'gk_home', 'gk_away', 'referee']
               if c in df_f['cls'].values]
    ax.legend(handles=handles, loc='lower right', fontsize=8,
              facecolor='#1a1a2e', labelcolor='white',
              edgecolor='#333', framealpha=0.8)

    t_s = df_f['time_s'].iloc[0]
    ax.set_title(f'Zonas de control (Voronoi)  —  frame {frame_idx}  |  t={t_s:.1f} s',
                 color='white', fontsize=11, fontweight='bold')
    plt.tight_layout()
    with out_vor:
        out_vor.clear_output(wait=True)
        display(fig)
        plt.close(fig)


# ── Widget ────────────────────────────────────────────────
frames_avail = sorted(df_known['frame'].unique())
slider_vor   = widgets.IntSlider(
    value=frames_avail[0], min=frames_avail[0],
    max=frames_avail[-1], step=1,
    description='Frame:', continuous_update=False,
    layout=widgets.Layout(width='600px'),
    style={'description_width': '60px'}
)
out_vor = widgets.Output()

def _on_vor(_): _draw_voronoi_frame(slider_vor.value)
slider_vor.observe(_on_vor, names='value')

display(widgets.VBox([slider_vor, out_vor]))
_draw_voronoi_frame(frames_avail[len(frames_avail)//2])
