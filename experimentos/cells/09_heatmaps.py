# ═══════════════════════════════════════════════════════════
#  MAPAS DE CALOR POR EQUIPO / ROL
# ═══════════════════════════════════════════════════════════

import cv2 as _cv2_hm
from scipy.ndimage import gaussian_filter

# ── Parametros de suavizado ───────────────────────────────────────────────
SIGMA_PX = 8    # suavizado gaussiano (en px del mapa, 1 px = 1/ESCALA metros)

# ── Agrupar heatmaps por equipo ───────────────────────────────────────────
def _combine(*keys):
    out = np.zeros((HM_H, HM_W), dtype=np.float32)
    for k in keys:
        if k in heatmaps:
            out += heatmaps[k]
    return gaussian_filter(out, sigma=SIGMA_PX)

hm_home  = _combine('player_home', 'gk_home')
hm_away  = _combine('player_away', 'gk_away')
hm_ref   = _combine('referee')

groups = [
    ('Local',     hm_home,  'Reds',    'player_home'),
    ('Visitante', hm_away,  'Blues',   'player_away'),
    ('Arbitro',   hm_ref,   'Greens',  'referee'),
]
# Filtrar grupos vacios
groups = [(lbl, hm, cmap, cls)
          for lbl, hm, cmap, cls in groups if hm.max() > 0]

if not groups:
    print("No hay datos suficientes para mapas de calor.")
else:
    ncols = len(groups)
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 6))
    fig.patch.set_facecolor(DARK_BG)
    if ncols == 1:
        axes = [axes]

    for ax, (lbl, hm, cmap, cls) in zip(axes, groups):
        draw_pitch_mpl(ax, L_M, A_M)

        # Normalizar y superponer heatmap
        hm_norm = hm / hm.max() if hm.max() > 0 else hm
        extent = [0, L_M, A_M, 0]   # xmin, xmax, ymax, ymin (y=0 arriba)
        ax.imshow(hm_norm, extent=extent, origin='upper',
                  cmap=cmap, alpha=0.65, vmin=0, vmax=1, zorder=4)

        # Punto caliente
        idx = np.unravel_index(np.argmax(hm), hm.shape)
        hotx = (idx[1] + 0.5) / ESCALA
        hoty = (idx[0] + 0.5) / ESCALA
        ax.scatter(hotx, hoty, marker='*', s=200,
                   color=COLOR_MAP_HEX.get(cls, 'white'),
                   edgecolors='white', lw=0.8, zorder=6,
                   label=f'Max ({hotx:.0f},{hoty:.0f}) m')

        ax.set_title(f'Equipo {lbl}', color='white', fontsize=11,
                     fontweight='bold')
        ax.legend(fontsize=8, facecolor='#1a1a2e', labelcolor='white',
                  edgecolor='#333', framealpha=0.8)

    total_s = N_FRAMES / FPS
    fig.suptitle(
        f"Mapas de calor  —  {total_s:.0f} s procesados  "
        f"({START_FRAME}–{END_FRAME})",
        color='white', fontsize=12, fontweight='bold'
    )
    plt.tight_layout()
    plt.show()
