"""
match_formation.py — formación con balón y sin balón por equipo.

Por fotograma, los jugadores de campo se asignan a 10 puestos según su posición RESPECTO AL CENTRO del equipo
(asignación húngara iterativa); la forma media se coloca donde suele estar el equipo en esa fase. Promediar posiciones
absolutas amontonaba a todos en el centro. Todo se expresa con el equipo atacando hacia la derecha.
La fase sale de la posesión (jugador más cercano al balón), así que necesita el balón ampliado.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

FASES = ('ataque', 'defensa')
ZONAS = ('balon_propio', 'balon_medio', 'balon_rival')      # tercio del campo en el que está el balón
TITULOS = {'ataque': 'CON balón', 'defensa': 'SIN balón', 'balon_propio': 'balón en SU tercio',
           'balon_medio': 'balón en el CENTRO', 'balon_rival': 'balón en el tercio RIVAL'}
NOUT = 10
MINP = 9                # jugadores de campo visibles para usar un fotograma
REACH = 2.5             # m: distancia al balón para darlo por controlado
HOLD_S = 8.0            # la posesión se mantiene como mucho este tiempo sin volver a ver un control


def possession(df, dfb, fps):
    """Serie frame -> 'home' | 'away' (equipo que tiene el balón). Un cambio necesita dos controles seguidos en 1,5 s."""
    if not len(dfb):
        return pd.Series(dtype=object)
    b = dfb[dfb['z_m'] < 2.0] if 'z_m' in dfb else dfb
    p = df[df['cls'].isin(['player_home', 'player_away', 'gk_home', 'gk_away'])]
    m = p[['frame', 'cls', 'x_m', 'y_m']].merge(b[['frame', 'x_m', 'y_m']], on='frame', suffixes=('', '_b'))
    m['d'] = np.hypot(m.x_m - m.x_m_b, m.y_m - m.y_m_b)
    near = m.loc[m.groupby('frame')['d'].idxmin()]
    near = near[near.d < REACH].sort_values('frame')
    teams = np.where(near.cls.str.endswith('home'), 'home', 'away')
    fr = near.frame.values
    ev_f, ev_t, cur, cand = [], [], None, None
    for f, t in zip(fr, teams):
        if t == cur:
            cand = None
        elif cand and cand[0] == t and f - cand[1] <= 1.5 * fps:
            cur, cand = t, None
        else:
            cand = (t, f)
            continue
        ev_f.append(f); ev_t.append(cur)
    frames = np.unique(df['frame'].values)
    if not ev_f:
        return pd.Series(dtype=object)
    ev_f = np.array(ev_f)
    i = np.searchsorted(ev_f, frames, 'right') - 1
    ok = (i >= 0) & (frames - ev_f[np.maximum(i, 0)] <= HOLD_S * fps)
    return pd.Series(np.array(ev_t, object)[i[ok]], index=frames[ok])


def normalise(df, meta, L, W, team):
    """Coordenadas con el equipo atacando hacia +x (giro de 180° cuando ataca hacia el otro lado)."""
    iv = meta.get('match_intervals') or [[meta['start_frame'], meta['end_frame']]]
    hi1 = bool(meta['home_attacks_high_x']) == (team == 'home')
    keep = np.zeros(len(df), bool)
    flip = np.zeros(len(df), bool)
    for k, (s, e) in enumerate(iv):
        m = (df.frame.values >= s) & (df.frame.values <= e)
        keep |= m
        flip |= m & (hi1 == bool(k % 2))
    out = df.assign(x=np.where(flip, L - df.x_m, df.x_m), y=np.where(flip, W - df.y_m, df.y_m),
                    half=np.where(df.frame.values >= iv[-1][0], 2, 1) if len(iv) > 1 else 1)
    return out[keep]


def _assign(rel, roles):
    cost = ((rel[:, None, :] - roles[None, :, :]) ** 2).sum(2)
    return linear_sum_assignment(cost)


def role_shape(frames, iters=6):
    """frames: lista de (n,2) relativas al centro, 9 <= n <= 10. -> (10,2) puestos, (10,) nº de muestras."""
    full = [f for f in frames if len(f) == NOUT]
    seed = full if len(full) >= 30 else frames
    # arranque: orden por profundidad y banda de los fotogramas completos
    roles = np.mean([f[np.lexsort((f[:, 1], f[:, 0]))] for f in seed if len(f) == NOUT] or [np.zeros((NOUT, 2))], 0)
    roles = roles + np.random.default_rng(0).normal(0, 3, roles.shape)
    for _ in range(iters):
        s, n = np.zeros((NOUT, 2)), np.zeros(NOUT)
        for f in frames:
            r, c = _assign(f, roles)
            np.add.at(s, c, f[r]); np.add.at(n, c, 1)
        roles = s / np.maximum(n, 1)[:, None]
        roles -= roles.mean(0)
    return roles, n


def lines(x):
    """Reparte 10 puestos en 3 o 4 líneas por profundidad. -> lista de índices por línea, de atrás adelante."""
    from itertools import combinations
    o = np.argsort(x)
    best = {}
    for k in (3, 4):
        for cut in combinations(range(1, NOUT), k - 1):
            g = np.split(o, cut)
            size = [len(a) for a in g]
            if size[0] < 3 or size[0] > 5 or max(size) > 5 or (k == 3 and min(size) < 2):
                continue
            v = sum(((x[a] - x[a].mean()) ** 2).sum() for a in g)
            if k not in best or v < best[k][0]:
                best[k] = (v, g)
    return best[4][1] if best[4][0] < 0.45 * best[3][0] else best[3][1]


def compute(df, dfb, fps, meta, L, W):
    pos = possession(df, dfb, fps)
    stp = int(np.median(np.diff(np.unique(df.frame.values))))
    every = max(1, int(round(0.5 * fps / stp)))                      # un fotograma cada ~0,5 s
    out = {'posesion_cubierta': round(float(len(pos) / df.frame.nunique()), 2)}
    for team, other in (('home', 'away'), ('away', 'home')):
        d = normalise(df[df['cls'].isin([f'player_{team}', f'gk_{team}'])], meta, L, W, team)
        d = d.assign(fase=d.frame.map(pos).map({team: 'ataque', other: 'defensa'}))
        ball = normalise(dfb.groupby('frame', as_index=False)[['x_m', 'y_m']].first(), meta, L, W, team)
        bx = d.frame.map(ball.set_index('frame').x)
        d = d.assign(zona=pd.cut(bx, [-np.inf, L / 3, 2 * L / 3, np.inf], labels=list(ZONAS)))
        field, gk = d[d.cls == f'player_{team}'], d[d.cls == f'gk_{team}']
        out[team] = {}
        for fase, col in [(f, 'fase') for f in FASES] + [(z, 'zona') for z in ZONAS]:
            out[team][fase] = {}
            for per, half in (('total', None), ('1T', 1), ('2T', 2)):
                s = field[(field[col] == fase) & ((field.half == half) if half else True)]
                groups = [g[['x', 'y']].values for _, g in s.groupby('frame') if MINP <= len(g) <= NOUT]
                if len(groups) < 300:
                    continue
                cen = np.array([g.mean(0) for g in groups])
                roles, _ = role_shape([g - g.mean(0) for g in groups[::every]])
                P = np.clip(roles + cen.mean(0), [1, 1], [L - 1, W - 1])
                ln = lines(P[:, 0])
                xs = [np.sort(g[:, 0]) for g in groups]
                gx = gk[(gk[col] == fase) & ((gk.half == half) if half else True)]
                out[team][fase][per] = {
                    'puestos': np.round(P, 1).tolist(),
                    'lineas': [[int(i) for i in a] for a in ln],
                    'dibujo': '-'.join(str(len(a)) for a in ln),
                    'portero': np.round(gx[['x', 'y']].median().values, 1).tolist() if len(gx) > 100 else None,
                    'linea_defensiva': round(float(np.median([v[:2].mean() for v in xs])), 1),
                    'linea_ofensiva': round(float(np.median([v[-3:].mean() for v in xs])), 1),
                    'largo': round(float(np.median([v[-1] - v[0] for v in xs])), 1),
                    'ancho': round(float(np.median([np.ptp(g[:, 1]) for g in groups])), 1),
                    'minutos': round(len(groups) * stp / fps / 60, 1),
                }
    return out


def figure(res, names, colors, path, L, W, period='total', keys=FASES, fs=1.6):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
    fig, ax = plt.subplots(len(keys), 2, figsize=(14, 5.3 * len(keys)), facecolor='white')     # una columna por equipo
    for r, team in enumerate(('home', 'away')):
        for c, fase in enumerate(keys):
            a = ax[c, r]
            a.set_xlim(-1, L + 1); a.set_ylim(W + 8, -1); a.set_aspect('equal'); a.axis('off')
            a.add_patch(Rectangle((0, 0), L, W, fc='#3b7d46', ec='white', lw=1.5))
            a.plot([L / 2, L / 2], [0, W], c='white', lw=1.2)
            a.add_patch(Circle((L / 2, W / 2), 9.15, fill=False, ec='white', lw=1.2))
            for x0 in (0, L - 16.5):
                a.add_patch(Rectangle((x0, W / 2 - 20.15), 16.5, 40.3, fill=False, ec='white', lw=1.2))
            a.text(1.5, W / 2, 'PORTERÍA\nPROPIA', color='white', fontsize=7 * fs, rotation=90, va='center', ha='left', alpha=.8)
            a.text(L - 1.5, W / 2, 'PORTERÍA RIVAL', color='white', fontsize=7 * fs, rotation=90, va='center', ha='right', alpha=.8)
            a.annotate('', xy=(L * .72, W + 4), xytext=(L * .28, W + 4), arrowprops=dict(arrowstyle='-|>', lw=2.2, color='#14171c'))
            a.text(L / 2, W + 7.2, 'ataca hacia aquí →', ha='center', fontsize=9 * fs, color='#14171c')
            s = res[team][fase].get(period)
            if not s:
                a.text(L / 2, W / 2, 'sin datos suficientes', color='white', ha='center'); continue
            a.set_title(f"{names[team]} · {s['dibujo']}\n{TITULOS[fase]}", fontsize=12 * fs, fontweight='bold')
            P = np.array(s['puestos'])
            for ln in s['lineas']:
                q = P[ln][np.argsort(P[ln][:, 1])]
                a.plot(q[:, 0], q[:, 1], c=colors[team], lw=2, alpha=.65)
            for key, lab in (('linea_defensiva', '2 últimos'), ('linea_ofensiva', '3 de arriba')):
                a.plot([s[key]] * 2, [0, W], c='#ffd54a', lw=1.6, ls='--')
                a.text(s[key], 3, f'{lab} {s[key]:.0f} m', color='#14171c', fontsize=8 * fs, ha='center',
                       bbox=dict(fc='#ffd54a', ec='none', boxstyle='round,pad=.2'))
            a.scatter(P[:, 0], P[:, 1], s=230, c=colors[team], edgecolors='white', linewidths=1.8, zorder=3)
            if s['portero']:
                a.scatter(*s['portero'], s=230, c=colors[team], marker='s', edgecolors='#ffd54a', linewidths=2, zorder=3)
            a.text(L / 2, W - 2, f"largo {s['largo']:.0f} m · ancho {s['ancho']:.0f} m · {s['minutos']:.0f} min de datos",
                   color='white', ha='center', fontsize=8.5 * fs)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def for_report(df, dfb, fps, meta, L, W):
    """Lo que dibuja el informe: formación por zona del balón. None si el partido no tiene balón ampliado."""
    if 'z_m' not in dfb:
        return None
    res = compute(df, dfb, fps, meta, L, W)
    return {t: {z: res[t][z] for z in ZONAS} for t in ('home', 'away')}
