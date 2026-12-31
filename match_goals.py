"""
match_goals.py — goles a partir de los SAQUES DE CENTRO en mitad de cada parte.

Tras un gol los dos equipos vuelven a su campo y se saca de centro. Eso no pasa en ningún otro momento del juego.
 1. Saque: casi todos los jugadores de ambos equipos en su mitad durante ~2 s (lejos del inicio de cada parte).
 2. Quién marcó: saca el equipo que encaja; el rival debe estar a 9,15 m. El que tiene gente en el punto central, encajó.
 3. Momento del gol: el equipo que marca tiene más gente en el área rival justo antes; es una estimación (±15 s).
No ve: un gol en la última jugada de una parte (no se vuelve a sacar). Se puede corregir a mano en el YAML:
    goals: [{video_min: 45.75, team: home}, ...]      # sustituye a la detección
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OWN_MIN = 0.86        # fracción mínima (del equipo peor colocado) en su propia mitad
MIN_PLAYERS = 7       # jugadores vistos por equipo
SKIP_START_S = 90     # s desde el inicio de la parte que se ignoran (es el saque inicial)
GAP_S = 60            # dos saques más juntos que esto son el mismo


def _halves(meta):
    iv = meta.get('match_intervals')
    return [tuple(x) for x in iv] if iv else [(meta['start_frame'], meta['end_frame'])]


def detect_goals(cfg, df, meta, fps):
    """Lista de goles: equipo, fotograma del saque y del gol (estimado), minuto de partido y confianza."""
    L, W = float(cfg['field']['length']), float(cfg['field']['width'])
    hv = _halves(meta)
    high_1 = bool(cfg['home_attacks_left'])              # True = el local ataca hacia x alto en la 1.ª parte
    if cfg.get('goals') is not None:                     # corrección a mano
        out = []
        for g in cfg['goals']:
            f = int(g['video_min'] * 60 * fps)
            h = 1 if len(hv) > 1 and f >= hv[1][0] else 0
            out.append(_pack(h, f, None, g['team'], 1.0, hv, fps, 'manual'))
            out[-1]['exacto'] = bool(g.get('exacto'))
        return _score(out)
    d = df[df['cls'].isin(['player_home', 'player_away'])]
    d = d[(d['y_m'] > 1.0) & (d['y_m'] < W - 1.5)]       # sin la gente de las bandas
    out = []
    for h, (s, e) in enumerate(hv):
        q = d[(d['frame'] >= s) & (d['frame'] <= e)]
        if q.empty:
            continue
        high = high_1 if h == 0 else not high_1
        f, x, y = q['frame'].values, q['x_m'].values, q['y_m'].values
        home = q['cls'].values == 'player_home'
        ax = np.where(home == high, x, L - x)            # cada equipo ataca hacia ax = L
        t = pd.DataFrame({'frame': f, 'home': home, 'own': ax < L / 2 + 1.0, 'box': ax > L - 16.5,
                          'c': np.hypot(x - L / 2, y - W / 2)})
        g = t.groupby(['frame', 'home']).agg(own=('own', 'mean'), n=('own', 'size'), box=('box', 'sum'),
                                              c=('c', 'min')).unstack()
        ok = (g['n'].min(axis=1) >= MIN_PLAYERS)
        r = g['own'].min(axis=1).where(ok).rolling(20, center=True, min_periods=8).mean()
        hit = r[(r > OWN_MIN) & (r.index > s + SKIP_START_S * fps)].index.values
        if not len(hit):
            continue
        for ep in np.split(hit, np.where(np.diff(hit) > GAP_S * fps)[0] + 1):
            if len(ep) < 5:
                continue
            a, z = int(ep[0]), int(ep[-1])
            w = g.loc[a:z]
            ch, ca = w['c'][True].median(), w['c'][False].median()
            conceded_home = ch < ca
            team = 'away' if conceded_home else 'home'
            pre = g['box'][team == 'home'].fillna(0).loc[a - int(100 * fps):a - int(25 * fps)]
            pre = pre.rolling(20, center=True, min_periods=1).mean()
            gf = int(pre.index[len(pre) - 1 - int(np.argmax(pre.values[::-1]))]) if len(pre) else a - int(50 * fps)
            out.append(_pack(h, gf, a, team, min(1.0, abs(ch - ca) / 5.0), hv, fps, 'saque'))
            out[-1]['kickoff_dist_m'] = [round(float(ch), 1), round(float(ca), 1)]
    return _score(out)


def _pack(h, gf, kf, team, conf, hv, fps, src):
    base = 0 if h == 0 else 45
    m = (gf - hv[h][0]) / fps / 60
    lab = f'{base + int(m) + 1}' if m < 45 else f'{base + 45}+{int(m - 45) + 1}'
    return {'half': h + 1, 'team': team, 'goal_frame': int(gf), 'kickoff_frame': kf, 'minute': lab,
            'video_min': round(gf / fps / 60, 2), 'conf_team': round(float(conf), 2), 'source': src}


def _score(goals):
    sc = {'home': 0, 'away': 0}
    for g in sorted(goals, key=lambda v: v['goal_frame']):
        sc[g['team']] += 1
        g['score'] = f"{sc['home']}-{sc['away']}"
    return sorted(goals, key=lambda v: v['goal_frame'])


def run(cfg, df, meta, fps, od):
    goals = detect_goals(cfg, df, meta, fps)
    (Path(od) / 'metrics').mkdir(exist_ok=True)
    json.dump(goals, open(Path(od) / 'metrics' / 'goals.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    n = {'home': cfg['home_team'], 'away': cfg['away_team']}
    print('[goles] ' + ('; '.join(f"{g['score']} {n[g['team']]} min {g['minute']}" for g in goals) or 'ninguno')
          + '  (revisar: no ve goles en la última jugada de una parte)')
    return goals


def load(od):
    p = Path(od) / 'metrics' / 'goals.json'
    return json.load(open(p, encoding='utf-8')) if p.exists() else []
