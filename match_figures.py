"""
match_figures.py — figuras de resultados de un partido (estilo oscuro de la memoria).

Genera, para cada periodo (total / 1T / 2T) en ``outputs/<name>/figures/``:
  heatmaps_<p>.png · bloque_posicional_<p>.png · presion_ofensiva_<p>.png
  dominancia_<p>.png · fisico_<p>.png · formacion_<p>.png
y, para el partido completo, ``tracking_ids.png`` y ``resumen_partido.png``.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Arc
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

import pipeline_core as core
import match_analysis as ma

BG, PANEL, GRID, TXT = '#050a14', '#0c1628', '#1c2a44', '#cfd8ea'
GRASS = '#173d26'
HOME_C, AWAY_C = '#ff5470', '#3ea0ff'
DPI = 150


def _cmap(c):
    from matplotlib.colors import LinearSegmentedColormap, to_rgb
    r = np.array(to_rgb(c))
    return LinearSegmentedColormap.from_list('equipo', [(.96, .96, .96), tuple(.5 + .5 * r), tuple(r), tuple(.4 * r)])


def _style(ax, title=None):
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors='#8fa0c0', labelsize=9)
    ax.grid(alpha=.15, color='#5a6c92')
    if title:
        ax.set_title(title, color=TXT, fontsize=11, fontweight='bold')


def _fig(w, h):
    f = plt.figure(figsize=(w, h))
    f.patch.set_facecolor(BG)
    return f


def pitch(ax, L, A, lw=1.4, alpha=.9, fill=True):
    ax.set_xlim(-2, L + 2)
    ax.set_ylim(A + 2, -2)
    ax.set_aspect('equal')
    ax.axis('off')
    if fill:
        ax.add_patch(Rectangle((0, 0), L, A, color=GRASS, zorder=0))
    c = dict(color='white', lw=lw, alpha=alpha, zorder=2)
    ax.add_patch(Rectangle((0, 0), L, A, fill=False, **c))
    ax.plot([L / 2] * 2, [0, A], **c)
    ax.add_patch(Circle((L / 2, A / 2), 9.15, fill=False, **c))
    for sx in (0, L):
        d = 1 if sx == 0 else -1
        ax.add_patch(Rectangle((sx if d == 1 else sx - 16.5, A / 2 - 20.16), 16.5, 40.32, fill=False, **c))
        ax.add_patch(Rectangle((sx if d == 1 else sx - 5.5, A / 2 - 9.16), 5.5, 18.32, fill=False, **c))
        ax.add_patch(Arc((sx + d * 11, A / 2), 18.3, 18.3, theta1=-53 if d == 1 else 127,
                         theta2=53 if d == 1 else 233, **c))


def _period_data(df, dfb, rng):
    d = ma.slice_period(df, rng)
    b = ma.slice_period(dfb, rng) if len(dfb) else dfb
    return d, b


def fig_heatmaps(cfg, d, name, out, L, A):
    f = _fig(15, 5.2)
    for i, (cls, cm, col, team) in enumerate((
            (ma.HOME_T, _cmap(HOME_C), HOME_C, cfg['home_team']), (ma.AWAY_T, _cmap(AWAY_C), AWAY_C, cfg['away_team']))):
        ax = f.add_subplot(1, 2, i + 1)
        pitch(ax, L, A, fill=True)
        s = d[d['cls'].isin(cls[:1])]
        H, _, _ = np.histogram2d(s['y_m'], s['x_m'], bins=[int(A * 2), int(L * 2)], range=[[0, A], [0, L]])
        H = gaussian_filter(H, 4)
        if H.max() > 0:
            H = H / H.max()
        ax.imshow(H, extent=[0, L, A, 0], cmap=cm, alpha=.8, vmin=0, vmax=1, zorder=1)
        ax.set_title(f'{team}', color=col, fontsize=13, fontweight='bold')
    f.suptitle(f'Mapas de calor — {name}', color=TXT, fontsize=14, fontweight='bold')
    f.savefig(out, dpi=DPI, bbox_inches='tight', facecolor=BG)
    plt.close(f)


def fig_bloque(cfg, d, name, out, L, A, pc):
    """% de detecciones por celda 5x3, en coordenadas reales; flecha = sentido de ataque."""
    f = _fig(15, 5.6)
    ht = pc['halftime_frame']
    for i, (cls, team, col, home) in enumerate(((ma.HOME_T[:1], cfg['home_team'], HOME_C, True),
                                                (ma.AWAY_T[:1], cfg['away_team'], AWAY_C, False))):
        ax = f.add_subplot(1, 2, i + 1)
        pitch(ax, L, A)
        s = d[d['cls'].isin(cls)]
        H, _, _ = np.histogram2d(s['y_m'], s['x_m'], bins=[3, 5], range=[[0, A], [0, L]])
        H = 100 * H / max(H.sum(), 1)
        ax.imshow(H, extent=[0, L, A, 0], cmap=_cmap(col), alpha=.65,
                  vmin=0, vmax=max(H.max(), 1) * 1.2, zorder=1, aspect='auto')
        for r in range(3):
            for c in range(5):
                ax.text((c + .5) * L / 5, (r + .5) * A / 3, f'{H[r, c]:.1f}%', color='white',
                        ha='center', va='center', fontsize=11, fontweight='bold', zorder=5)
        right = home                                 # los datos llegan girados: el local siempre hacia la derecha
        ax.annotate('', xy=(L * .9 if right else L * .1, -3.2), xytext=(L * .1 if right else L * .9, -3.2),
                    arrowprops=dict(arrowstyle='->', color=col, lw=2.2), annotation_clip=False)
        ax.set_title(f'{team} — bloque posicional (ataca →)' if right else f'{team} — bloque posicional (← ataca)',
                     color=col, fontsize=12, fontweight='bold', pad=26)
    f.suptitle(f'Distribución espacial por celda (5x3) — {name}', color=TXT, fontsize=13, fontweight='bold', y=1.08)
    f.savefig(out, dpi=DPI, bbox_inches='tight', facecolor=BG)
    plt.close(f)


def _partes(frames):
    """Índices de cada parte: se cortan donde hay un salto de fotogramas (el descanso)."""
    cut = np.where(np.diff(frames) > 3000)[0] + 1
    return np.split(np.arange(len(frames)), cut)


HUECO = 4.0                                                        # ancho del descanso en el eje, en minutos


def _eje(frames, minute):
    """Posición de cada fotograma en el eje: la 2.ª parte empieza después del añadido de la 1.ª y de un hueco."""
    partes = _partes(frames)
    m = np.asarray(minute(frames), float)
    if len(partes) < 2:
        return m, lambda f: float(minute([f])[0]), None
    ini2 = partes[1][0]
    fin1, m2 = m[partes[0][-1]], m[ini2]
    salto = fin1 + HUECO - m2
    x = m.copy()
    x[ini2:] += salto
    return x, lambda f: float(minute([f])[0]) + (salto if f >= frames[ini2] else 0), (fin1, fin1 + HUECO, m2)


def _descanso_y_minutos(ax, x, desc):
    """Banda del descanso y marcas del eje con el minuto de partido de cada parte."""
    if desc is None:
        return
    a, b, m2 = desc
    ax.axvspan(a, b, color='#e8edf7', alpha=.95, zorder=5)
    ax.text((a + b) / 2, .5, 'DESCANSO', transform=ax.get_xaxis_transform(), rotation=90, ha='center', va='center',
            color=BG, fontsize=10, fontweight='bold', zorder=6)
    t1 = [t for t in range(0, int(a) + 1, 15)]
    t2 = [t for t in range(int(round(m2)), int(m2 + x[-1] - b) + 1, 15)]
    ax.set_xticks(t1 + [b + t - m2 for t in t2])
    ax.set_xticklabels([f"{t}'" for t in t1 + t2])


def _marcar_goles(ax, goals, frames, donde, y):
    for g in goals:
        if frames.min() <= g['goal_frame'] <= frames.max():
            gm = donde(g['goal_frame'])
            col = HOME_C if g['team'] == 'home' else AWAY_C
            ax.axvline(gm, color=col, lw=1.4, ls=':', zorder=1)
            ax.text(gm, y, f"Gol {g['score']}", color='white', fontsize=9, fontweight='bold', ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=.3', fc=BG, ec=col, lw=1.8), zorder=6)


def fig_presion(cfg, tact_pf, name, out, minute, goals=()):
    """Media de jugadores en campo rival en tramos de 5 minutos: una barra por equipo."""
    if tact_pf is None or tact_pf.empty:
        return
    f = _fig(13, 4.4)
    ax = f.add_subplot(111)
    _style(ax, f'Cuántos jugadores tiene cada equipo en campo rival (media cada 5 minutos) — {name}')
    frames = tact_pf['frame'].values
    m, donde, desc = _eje(frames, minute)
    partes = _partes(frames)
    for n, idx in enumerate(partes):
        ini, fin = m[idx[0]], m[idx[-1]]
        cortes = list(np.arange(ini, fin, 5.0))
        if len(cortes) > 1 and fin - cortes[-1] < 2.5:               # un resto corto se une al tramo anterior
            cortes.pop()
        cortes.append(fin)
        for a, b in zip(cortes[:-1], cortes[1:]):
            sel = idx[(m[idx] >= a) & (m[idx] <= b)]
            if not len(sel):
                continue
            w = (b - a) * .42
            for j, (col, c, lab) in enumerate((('home_in_att_half', HOME_C, cfg['home_team']),
                                               ('away_in_att_half', AWAY_C, cfg['away_team']))):
                v = tact_pf[col].values[sel].mean()
                x = (a + b) / 2 + (j - .5) * w
                ax.bar(x, v, width=w, color=c, zorder=3, label=lab if (n == 0 and a == cortes[0]) else None)
                ax.text(x, v + .12, f'{v:.0f}', color=c, ha='center', va='bottom', fontsize=8, zorder=4)
    _marcar_goles(ax, goals, frames, donde, 9.5)
    _descanso_y_minutos(ax, m, desc)
    ax.set_ylim(0, 10.4)
    ax.set_xlim(m[0] - 1, m[-1] + 1)
    ax.set_xlabel('Minuto de partido', color='#8fa0c0')
    ax.set_ylabel('Jugadores (de 10 de campo)', color='#8fa0c0')
    ax.legend(facecolor=PANEL, labelcolor='white', edgecolor=GRID, loc='upper center', ncol=2,
              bbox_to_anchor=(.5, -.14), frameon=False)
    f.savefig(out, dpi=DPI, bbox_inches='tight', facecolor=BG)
    plt.close(f)


def fig_dominancia(cfg, dom, name, out, minute, res, goals=()):
    """Un punto por minuto: hacia arriba domina el local y hacia abajo el visitante."""
    if dom is None or dom.empty:
        return
    f = _fig(15, 4.4)
    ax = f.add_subplot(111)
    _style(ax)
    ax.grid(False)
    frames = dom['frame'].values
    m, donde, desc = _eje(frames, minute)
    v = np.nan_to_num(dom['dom_smooth'].values.astype(float))
    series = []
    for idx in _partes(frames):
        bloque = np.floor(m[idx] - m[idx[0]]).astype(int)
        x = np.array([m[idx][bloque == b].mean() for b in np.unique(bloque)])
        y = np.array([v[idx][bloque == b].mean() for b in np.unique(bloque)])
        series.append((np.r_[m[idx[0]], x, m[idx[-1]]], np.r_[y[0], y, y[-1]]))
    tope = max([.2] + [np.abs(y).max() for _, y in series]) * 1.05
    for x, y in series:
        ax.fill_between([x[0], x[-1]], 0, tope, color=HOME_C, alpha=.18, lw=0)
        ax.fill_between([x[0], x[-1]], -tope, 0, color=AWAY_C, alpha=.18, lw=0)
        ax.fill_between(x, 0, y, where=y >= 0, interpolate=True, color=HOME_C, lw=0)
        ax.fill_between(x, 0, y, where=y <= 0, interpolate=True, color=AWAY_C, lw=0)
    _marcar_goles(ax, goals, frames, donde, -tope * 1.14)
    ax.set_ylim(-tope * 1.28, tope)
    _descanso_y_minutos(ax, m, desc)
    ax.set_xlim(m[0], m[-1])
    ax.set_yticks([])
    ax.set_xlabel('Minuto de partido', color='#8fa0c0')
    ax.text(.008, .92, f'▲ domina {cfg["home_team"]}', transform=ax.transAxes, color='white', fontweight='bold')
    ax.text(.008, .16, f'▼ domina {cfg["away_team"]}', transform=ax.transAxes, color='white', fontweight='bold')
    t = res['tactical']
    ax.set_title(f'Dominancia minuto a minuto — {name} — territorio: {cfg["home_team"]} {t.get("territory_home_pct", 0):.0f}% · '
                 f'{cfg["away_team"]} {t.get("territory_away_pct", 0):.0f}%', color='white', fontsize=12, fontweight='bold')
    f.savefig(out, dpi=DPI, bbox_inches='tight', facecolor=BG)
    plt.close(f)


def fig_fisico(cfg, res, name, out):
    p = res['physical']
    f = _fig(15, 8)
    gs = f.add_gridspec(2, 3, hspace=.45, wspace=.3)
    items = (('dist_per_player_m', 'Distancia media por jugador (m)'),
             ('sprint_dist_per_player_m', 'Distancia de sprint por jugador (m)'),
             ('vmax_kmh', 'Velocidad máxima (km/h, p95)'))
    for i, (k, t) in enumerate(items):
        ax = f.add_subplot(gs[0, i])
        _style(ax, t)
        vals = [p['home'][k] or 0, p['away'][k] or 0]
        b = ax.bar([cfg['home_team'], cfg['away_team']], vals, color=[HOME_C, AWAY_C], width=.55)
        for r, v in zip(b, vals):
            ax.text(r.get_x() + r.get_width() / 2, v, f'{v:,.0f}' if v > 100 else f'{v:.1f}', ha='center',
                    va='bottom', color='white', fontsize=10)
        ax.tick_params(axis='x', labelsize=8)
    for j, (side, col) in enumerate((('home', HOME_C), ('away', AWAY_C))):
        ax = f.add_subplot(gs[1, j])
        _style(ax, f'Distancia por tercio — {cfg[side + "_team"]}')
        v = [p[side]['dist_def_m'], p[side]['dist_mid_m'], p[side]['dist_att_m']]
        b = ax.bar(['Defensivo', 'Medio', 'Atacante'], v, color=col, alpha=.8, width=.6)
        for r, x in zip(b, v):
            ax.text(r.get_x() + r.get_width() / 2, x, f'{x:,.0f}', ha='center', va='bottom', color='white')
    ax = f.add_subplot(gs[1, 2])
    ax.axis('off')
    ax.text(0, .9, f'{name}', color=TXT, fontsize=14, fontweight='bold')
    ax.text(0, .72, f'{res["minutes"]:.1f} min analizados', color='#8fa0c0')
    ax.text(0, .55, 'Distancias = suma de todos los IDs / 10 jugadores de campo', color='#8fa0c0', fontsize=8)
    f.suptitle(f'Métricas físicas — {name}', color=TXT, fontsize=14, fontweight='bold')
    f.savefig(out, dpi=DPI, bbox_inches='tight', facecolor=BG)
    plt.close(f)


def fig_formacion(cfg, df_c, res, name, out, L, A, pc, fps):
    f = _fig(15, 5.6)
    for i, (cls, side, col) in enumerate((('player_home', 'home', HOME_C), ('player_away', 'away', AWAY_C))):
        ax = f.add_subplot(1, 2, i + 1)
        pitch(ax, L, A)
        s = df_c[df_c['cls'] == cls]
        g = s.groupby('gid').agg(n=('frame', 'size'), x=('x_m', 'mean'), y=('y_m', 'mean')).sort_values('n', ascending=False)
        g = g[g['n'] >= fps * 45].head(10)
        ax.scatter(g['x'], g['y'], s=180, color=col, edgecolors='white', lw=1.2, zorder=5)
        for gid, r in g.iterrows():
            ax.text(r['x'], r['y'] - 3, f'#{gid}', color='white', fontsize=7, ha='center', zorder=6)
        form = res['formation'].get(side)
        ax.set_title(f'{cfg[side + "_team"]} — posiciones medias · formación estimada: {form}', color=col,
                     fontsize=11, fontweight='bold')
    f.suptitle(f'Formación — {name}', color=TXT, fontsize=13, fontweight='bold')
    f.savefig(out, dpi=DPI, bbox_inches='tight', facecolor=BG)
    plt.close(f)


def fig_tracking_ids(cfg, df, df_c, fps, out):
    f = _fig(15, 4.8)
    for i, (d, t) in enumerate(((df, 'IDs del tracker (crudo)'), (df_c, 'Tras consolidación'))):
        ax = f.add_subplot(1, 2, i + 1)
        _style(ax, f'{t}: {d["gid"].nunique()} IDs')
        tr = d.groupby('gid')['frame'].agg(['min', 'max'])
        dur = (tr['max'] - tr['min'] + 1) / fps
        ax.hist(dur.clip(upper=300), bins=60, color='#6366f1', edgecolor=BG)
        ax.axvline(dur.median(), color='#f59e0b', ls='--', label=f'mediana {dur.median():.1f} s')
        ax.set_xlabel('Duración del track (s, recortado a 300)', color='#8fa0c0')
        ax.set_ylabel('Nº de IDs', color='#8fa0c0')
        ax.legend(facecolor=PANEL, labelcolor='white', edgecolor=GRID)
    f.suptitle('Fragmentación de identidades', color=TXT, fontsize=13, fontweight='bold')
    f.savefig(out, dpi=DPI, bbox_inches='tight', facecolor=BG)
    plt.close(f)


def _local_a_la_derecha(cfg, df, meta, L, A):
    """Gira la mitad en la que el local ataca hacia x bajo: así los mapas del partido no mezclan los dos sentidos."""
    hal, ht = bool(cfg['home_attacks_left']), meta.get('halftime_frame')      # hal: en la 1.ª parte ataca hacia x alto
    alto = np.full(len(df), hal) if ht is None else np.where(df['frame'].values < ht, hal, not hal)
    out = df.copy()
    out.loc[~alto, 'x_m'] = L - out.loc[~alto, 'x_m']
    out.loc[~alto, 'y_m'] = A - out.loc[~alto, 'y_m']
    return out


def make_all(cfg, df, df_c, dfb, fps, meta, od: Path):
    global HOME_C, AWAY_C
    HOME_C, AWAY_C = cfg['colors']['home'], cfg['colors']['away']         # mismos colores que los clips y el informe
    fdir = od / 'figures'
    fdir.mkdir(exist_ok=True)
    L, A = cfg['field']['length'], cfg['field']['width']
    minute = ma.match_minute_fn(meta, fps)
    import json
    import match_goals as mg
    sp = od / 'metrics' / 'summary.json'
    summary = json.load(open(sp, encoding='utf-8')) if sp.exists() else {}
    derecha = _local_a_la_derecha(cfg, df_c, meta, L, A)
    for name, rng in ma.periods(cfg, meta).items():
        pc = ma.period_cfg(cfg, meta, name)
        d, b = _period_data(df_c, dfb, rng)
        if d.empty:
            continue
        res = summary.get(name)
        if res is None:
            print(f'[aviso] falta metrics/summary.json -> ejecuta la etapa metrics antes ({name})')
            continue
        tag = {'total': 'total', '1T': '1T', '2T': '2T'}[name]
        label = {'total': 'partido completo', '1T': 'primera parte', '2T': 'segunda parte'}[name]
        girado = _period_data(derecha, dfb, rng)[0]
        fig_heatmaps(cfg, girado, label, fdir / f'heatmaps_{tag}.png', L, A)
        fig_bloque(cfg, girado, label, fdir / f'bloque_posicional_{tag}.png', L, A, pc)
        fig_fisico(cfg, res, label, fdir / f'fisico_{tag}.png')
        fig_formacion(cfg, df_c, res, label, fdir / f'formacion_{tag}.png', L, A, pc, fps)
        pf = od / 'metrics' / f'tactical_perframe_{name}.csv'
        if pf.exists():
            fig_presion(cfg, pd.read_csv(pf), label, fdir / f'presion_ofensiva_{tag}.png', minute, mg.load(od))
        dp = od / 'metrics' / f'dominance_{name}.csv'
        if dp.exists():
            fig_dominancia(cfg, pd.read_csv(dp), label, fdir / f'dominancia_{tag}.png', minute, res, mg.load(od))
        print(f'[fig] {name}')
    fig_tracking_ids(cfg, df, df_c, fps, fdir / 'tracking_ids.png')
    print(f'[ok] figuras en {fdir}')
