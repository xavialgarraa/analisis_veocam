"""
match_analysis.py
=================
Post-proceso de un partido ya trackeado (records.pkl):

  * parche de porteros manuales (gk_manual)
  * consolidación de IDs fragmentados   (portada de veo_tactics_banyoles.ipynb, celda 1b)
  * índice de dominancia                (portada de la celda 8, ahora consciente del descanso)
  * métricas físicas / tácticas / zonales / formación  (pipeline_core.compute_*)
  * resumen por periodo (total, 1T, 2T) en JSON, CSV y tabla LaTeX
  * figuras de la memoria

Todo vectorizado para que escale a partidos completos (~3 M de filas).
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import pipeline_core as core

HOME_T = ['player_home', 'gk_home']
AWAY_T = ['player_away', 'gk_away']
KNOWN = ['player_home', 'player_away', 'gk_home', 'gk_away', 'referee']

# Parámetros del índice de dominancia (idénticos al notebook / memoria cap. 9)
W_TERR, W_ATK3, W_BOX, W_BALL = 0.40, 0.35, 0.15, 0.10
AREA_DEPTH = 16.5
DOM_WINDOW = 15


# ─────────────────────────────────────────────────────────────────────────────
#  Preparación de datos
# ─────────────────────────────────────────────────────────────────────────────
def apply_gk_manual(df: pd.DataFrame, gk: dict) -> pd.DataFrame:
    """gk_manual: {home: gid, away: gid} -> fuerza la clase portero en esos IDs."""
    if not gk:
        return df
    df = df.copy()
    if gk.get('home') is not None:
        m = (df['gid'] == gk['home']) & df['cls'].isin(['unknown', 'player_home'])
        df.loc[m, 'cls'] = 'gk_home'
    if gk.get('away') is not None:
        m = (df['gid'] == gk['away']) & df['cls'].isin(['unknown', 'player_away'])
        df.loc[m, 'cls'] = 'gk_away'
    return df


def periods(cfg, meta):
    """{nombre: (f_ini, f_fin)} con 'total', y '1T'/'2T' si hay descanso."""
    iv = meta.get('match_intervals')
    if iv:
        return {'total': (iv[0][0], iv[1][1]), '1T': tuple(iv[0]), '2T': tuple(iv[1])}
    return {'total': (meta['start_frame'], meta['end_frame'])}


def period_cfg(cfg, meta, name):
    """cfg para core.compute_*: dirección de ataque y descanso según el periodo."""
    hal = bool(cfg['home_attacks_left'])
    ht = meta.get('halftime_frame')
    if name == '2T':
        return {'home_attacks_left': not hal, 'halftime_frame': None}
    if name == '1T':
        return {'home_attacks_left': hal, 'halftime_frame': None}
    return {'home_attacks_left': hal, 'halftime_frame': ht}


def match_minute_fn(meta, fps):
    iv = meta.get('match_intervals')
    if not iv:
        s = meta['start_frame']
        return lambda f: (np.asarray(f) - s) / fps / 60.0
    (s1, _), (s2, _) = iv
    return lambda f: np.where(np.asarray(f) < s2, (np.asarray(f) - s1) / fps / 60.0,
                              45.0 + (np.asarray(f) - s2) / fps / 60.0)


def slice_period(df, rng):
    return df[(df['frame'] >= rng[0]) & (df['frame'] <= rng[1])]


# ─────────────────────────────────────────────────────────────────────────────
#  Consolidación de IDs (portada del notebook, misma lógica)
# ─────────────────────────────────────────────────────────────────────────────
def _track_summary(df):
    d = df.sort_values(['gid', 'frame'])
    g = d.groupby('gid', sort=False)
    t = pd.DataFrame({
        'n_frames': g.size(),
        'f_start': g['frame'].min(), 'f_end': g['frame'].max(),
        'x_start': g['x_m'].first(), 'y_start': g['y_m'].first(),
        'x_end': g['x_m'].last(), 'y_end': g['y_m'].last(),
    })
    cnt = d.groupby(['gid', 'cls'], sort=False).size().reset_index(name='n')
    t['cls'] = cnt.loc[cnt.groupby('gid')['n'].idxmax()].set_index('gid')['cls']
    return t.reset_index().sort_values('f_start').reset_index(drop=True)


def consolidate_ids(df, max_gap=90, max_dist=12.0, min_frames=5):
    """Fusiona IDs fragmentados: misma clase, hueco <= max_gap frames y <= max_dist m."""
    out = df.copy()
    log = []
    while True:
        tr = _track_summary(out)
        rt = tr[tr['n_frames'] >= min_frames].sort_values('f_start').reset_index(drop=True)
        fs, fe = rt['f_start'].values, rt['f_end'].values
        xs, ys = rt['x_start'].values, rt['y_start'].values
        xe, ye = rt['x_end'].values, rt['y_end'].values
        cl, gi = rt['cls'].values, rt['gid'].values
        mapping = {}
        for i in range(len(rt)):
            m = (fs > fe[i]) & (fs - fe[i] <= max_gap) & (cl == cl[i])
            if not m.any():
                continue
            j = np.where(m)[0]
            dist = np.hypot(xs[j] - xe[i], ys[j] - ye[i])
            gap = fs[j] - fe[i]
            score = dist + gap / max_gap * 2.0
            ok = dist <= max_dist
            if not ok.any():
                continue
            k = j[np.argmin(np.where(ok, score, np.inf))]
            ga, gb = int(gi[i]), int(gi[k])
            if ga != gb and gb not in mapping:
                mapping[gb] = ga
                log.append((ga, gb, int(fs[k] - fe[i]), round(float(np.hypot(xs[k] - xe[i], ys[k] - ye[i])), 1), cl[i]))
        if not mapping:
            break
        out['gid'] = out['gid'].map(lambda g: mapping.get(g, g))
    return out, log


def track_quality(df_raw, df_con, fps):
    """Estadísticas de continuidad de tracks (para tablas de ablación del tracker)."""
    def stats(d):
        t = d.groupby('gid')['frame'].agg(['min', 'max', 'size'])
        dur = (t['max'] - t['min'] + 1) / fps
        real = t[t['size'] >= 5]
        return {
            'ids': int(d['gid'].nunique()), 'ids_ge5f': int(len(real)),
            'dur_median_s': round(float(dur.median()), 1), 'dur_mean_s': round(float(dur.mean()), 1),
            'dur_max_s': round(float(dur.max()), 1),
            'n_ge_10s': int((dur >= 10).sum()), 'n_ge_30s': int((dur >= 30).sum()),
            'n_ge_60s': int((dur >= 60).sum()),
        }
    n_f = df_raw['frame'].nunique()
    return {
        'raw': stats(df_raw), 'consolidated': stats(df_con),
        'unknown_pct': round(100 * float((df_raw['cls'] == 'unknown').mean()), 2),
        'mean_dets_per_frame': round(len(df_raw) / max(n_f, 1), 2),
        'mean_dets_per_frame_nonref': round(
            len(df_raw[df_raw['cls'].isin(['player_home', 'player_away', 'gk_home', 'gk_away'])]) / max(n_f, 1), 2),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Índice de dominancia (vectorizado)
# ─────────────────────────────────────────────────────────────────────────────
def dominance_series(df, df_ball, fl, hal, ht, fps):
    """
    Índice compuesto [-1, +1] por frame: + local domina, - visitante domina.
    Territorio 40 % · tercio ofensivo 35 % · área 15 % · balón 10 %.
    A diferencia del notebook, la dirección de ataque sale de la configuración
    (y cambia en el descanso), no del centroide medio.
    """
    d = df[df['cls'].isin(KNOWN[:4])][['frame', 'cls', 'x_m']].copy()
    third = fl / 3.0
    high_home = (np.full(len(d), hal) if ht is None else
                 np.where(d['frame'].values < ht, hal, not hal))
    is_h = d['cls'].isin(HOME_T).values
    x = d['x_m'].values
    # dirección en la que ataca el equipo de cada fila
    atk_high = np.where(is_h, high_home, ~high_home)
    atk3 = np.where(atk_high, x > 2 * third, x < third)
    box = np.where(atk_high, x > fl - AREA_DEPTH, x < AREA_DEPTH)
    d['h'] = is_h
    d['a'] = ~is_h
    d['atk3'] = atk3
    d['box'] = box
    d['xh'] = np.where(is_h, x, 0.0)
    d['xa'] = np.where(~is_h, x, 0.0)
    for c in ('atk3', 'box'):
        d[c + '_h'] = d[c] & d['h']
        d[c + '_a'] = d[c] & d['a']
    g = d.groupby('frame').agg(nh=('h', 'sum'), na=('a', 'sum'), sxh=('xh', 'sum'), sxa=('xa', 'sum'),
                               a3h=('atk3_h', 'sum'), a3a=('atk3_a', 'sum'),
                               bh=('box_h', 'sum'), ba=('box_a', 'sum'))
    g = g[(g['nh'] + g['na']) > 0]
    nh, na = g['nh'].clip(lower=1), g['na'].clip(lower=1)
    cxh = np.where(g['nh'] > 0, g['sxh'] / nh, fl / 2)
    cxa = np.where(g['na'] > 0, g['sxa'] / na, fl / 2)
    hh = (np.full(len(g), hal) if ht is None else np.where(g.index.values < ht, hal, not hal))
    terr_h = np.where(hh, (cxh / fl - 0.5) * 2, (0.5 - cxh / fl) * 2)
    terr_a = np.where(hh, (0.5 - cxa / fl) * 2, (cxa / fl - 0.5) * 2)
    terr = np.clip(terr_h - terr_a, -1, 1)
    atk = np.clip(g['a3h'] / nh - g['a3a'] / na, -1, 1)
    bx = np.clip(g['bh'] / nh - g['ba'] / na, -1, 1)
    ball = np.zeros(len(g))
    have_ball = df_ball is not None and len(df_ball)
    if have_ball:
        b = df_ball.drop_duplicates('frame').set_index('frame')['x_m'].reindex(g.index)
        bv = np.where(hh, (b.values / fl - 0.5) * 2, (0.5 - b.values / fl) * 2)
        ball = np.nan_to_num(np.clip(bv, -1, 1))
    w_ball = W_BALL if have_ball else 0.0
    dom = W_TERR * terr + W_ATK3 * atk + W_BOX * bx + w_ball * ball
    if w_ball == 0.0:
        dom = dom / (W_TERR + W_ATK3 + W_BOX)
    out = pd.DataFrame({'frame': g.index.values, 'dom_index': np.round(dom, 4), 'terr': terr,
                        'atk3': atk.values, 'box': bx.values, 'ball': ball})
    out['dom_smooth'] = out['dom_index'].rolling(DOM_WINDOW, min_periods=1, center=True).mean()
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Métricas por periodo
# ─────────────────────────────────────────────────────────────────────────────
def _team_physical(phys, fl):
    """Agrega por equipo como en el capítulo 9 (suma de todos los IDs / 10 jugadores de campo)."""
    out = {}
    for side, cls in (('home', 'player_home'), ('away', 'player_away')):
        p = phys[phys['cls'] == cls]
        out[side] = {
            'dist_total_m': round(float(p['dist_m'].sum()), 0),
            'dist_per_player_m': round(float(p['dist_m'].sum() / 10.0), 0),
            'sprint_dist_per_player_m': round(float(p['sprint_dist_m'].sum() / 10.0), 0),
            'hsr_dist_per_player_m': round(float(p['hsr_dist_m'].sum() / 10.0), 0),
            'sprints_total': int(p['sprint_count'].sum()),
            'vmax_kmh': round(float(p['max_speed_ms'].max() * 3.6), 1) if len(p) else None,
            'dist_def_m': round(float(p['dist_def_m'].sum()), 0),
            'dist_mid_m': round(float(p['dist_mid_m'].sum()), 0),
            'dist_att_m': round(float(p['dist_att_m'].sum()), 0),
        }
    return out


def _low_ball(brec, z_max=2.0):
    """Para asignar posesión: un balón por alto no es de quien pasa por debajo."""
    return [r for r in brec if not r.get('z_m', 0) > z_max]


def compute_period(cfg, name, df, df_ball, rng, meta, fps):
    fl, fw = cfg['field']['length'], cfg['field']['width']
    pc = period_cfg(cfg, meta, name)
    cc = {**pc, 'home_team': cfg['home_team'], 'away_team': cfg['away_team'],
          'field_length': fl, 'field_width': fw}
    d = slice_period(df, rng)
    b = slice_period(df_ball, rng) if len(df_ball) else df_ball
    recs = d.to_dict('records')
    brec = b.to_dict('records') if len(b) else []
    res = {'frames': int(d['frame'].nunique()), 'minutes': round(d['frame'].nunique() * core.frame_step(d['frame'].values) / fps / 60, 2)}
    t = time.time()
    phys = core.compute_physical_stats(recs, fps, fl, cfg=cc)
    tact = core.compute_tactical_stats(recs, _low_ball(brec), fps, fl, fw, cfg=cc)
    zones = core.compute_zone_stats(recs, fl, fw, cfg=cc)
    try:
        lineup = core.compute_lineup_and_formation(recs, fps, fl, cfg=cc)
    except Exception as e:                      # no debe tumbar todo el análisis
        lineup = {'error': str(e)}
    forms = {}
    for team in ('home', 'away'):
        try:
            f, _ = core.extract_formation_density(d, team=team, field_length=fl, field_width=fw,
                                                  home_attacks_left=pc['home_attacks_left'],
                                                  halftime_frame=pc['halftime_frame'])
            forms[team] = f
        except Exception as e:
            forms[team] = f'error: {e}'
    dom = dominance_series(d, b, fl, pc['home_attacks_left'], pc['halftime_frame'], fps)
    res['dominance_mean'] = round(float(dom['dom_index'].mean()), 3) if len(dom) else None
    res['dominance_home_pct'] = round(100 * float((dom['dom_index'] > 0).mean()), 1) if len(dom) else None
    summ = {k: v for k, v in tact.items() if k != 'per_frame'} if tact else {}
    res['tactical'] = summ
    res['physical'] = _team_physical(phys, fl)
    res['formation'] = forms
    res['ball'] = {'detections': len(brec), 'det_per_s': round(len(brec) / max(res['minutes'] * 60, 1e-9), 2)}
    res['_secs_metrics'] = round(time.time() - t, 1)
    return res, phys, tact, zones, lineup, dom


def _num(v, nd=1):
    """Decimal con coma para LaTeX (convención del tutor)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '--'
    if isinstance(v, (int, np.integer)):
        return f'{v:,}'.replace(',', '\\,')
    s = f'{v:,.{nd}f}'.replace(',', '\\,').replace('.', '{,}')
    return s


def latex_table(cfg, res, label):
    h, a = cfg['home_team'], cfg['away_team']
    t, p = res['tactical'], res['physical']
    rows = [
        ('Posesión del balón\\,\\textsuperscript{\\dag} (\\%)', t.get('possession_home_pct'), t.get('possession_away_pct'), 1),
        ('Territorio ocupado (\\%)', t.get('territory_home_pct'), t.get('territory_away_pct'), 1),
        ('Juego en campo propio (\\% del tiempo)', t.get('home_play_own_pct'), t.get('away_play_own_pct'), 1),
        ('Defensa replegada (m, juego en campo propio)', t.get('home_def_line_low'), t.get('away_def_line_low'), 1),
        ('Defensa adelantada (m, juego en campo rival)', t.get('home_def_line_high'), t.get('away_def_line_high'), 1),
        ('Compacidad media (m)', t.get('home_avg_compact'), t.get('away_avg_compact'), 1),
        ('Amplitud horizontal media (m)', t.get('home_avg_width'), t.get('away_avg_width'), 1),
        ('Asimetría lateral (m)', t.get('home_avg_y_bias'), t.get('away_avg_y_bias'), 1),
        ('Distancia media por jugador (m)', p['home']['dist_per_player_m'], p['away']['dist_per_player_m'], 0),
        ('Distancia de sprint por jugador (m)', p['home']['sprint_dist_per_player_m'], p['away']['sprint_dist_per_player_m'], 0),
        ('Velocidad máxima registrada (km/h)', p['home']['vmax_kmh'], p['away']['vmax_kmh'], 1),
    ]
    L = ['\\begin{table}[H]', '\\centering', '\\renewcommand{\\arraystretch}{1.25}',
         '\\begin{tabular}{p{7.2cm}cc}', '\\toprule',
         f'\\textbf{{Métrica}} & \\textbf{{Local ({h})}} & \\textbf{{Visitante ({a})}} \\\\', '\\midrule']
    for name, hv, av, nd in rows:
        L.append(f'{name} & {_num(hv, nd)} & {_num(av, nd)} \\\\')
    dm = res.get('dominance_mean')
    L.append(f'Índice de dominancia \\textnormal{{[$-1$, $+1$]}} & \\multicolumn{{2}}{{c}}{{{_num(dm, 3).replace("-", "$-$")}}} \\\\')
    L += ['\\bottomrule', '\\end{tabular}',
          f'\\caption{{\\textbf{{Métricas tácticas y físicas --- {h} vs. {a} ({label}).}} '
          'Valores extraídos automáticamente. (\\dag) Dependiente de la detección del balón.}',
          f'\\label{{tab:res_{cfg["name"]}_{label.lower().replace(" ", "")}}}', '\\end{table}']
    return '\n'.join(L)


def flat_rows(res, prefix):
    t, p = res['tactical'], res['physical']
    r = {
        f'{prefix}.minutes': res['minutes'],
        f'{prefix}.possession_home_pct': t.get('possession_home_pct'),
        f'{prefix}.territory_home_pct': t.get('territory_home_pct'),
        f'{prefix}.dominance_mean': res.get('dominance_mean'),
        f'{prefix}.avg_pressing_dist': t.get('avg_pressing_dist'),
        f'{prefix}.ball_det_per_s': res['ball']['det_per_s'],
    }
    for side in ('home', 'away'):
        for k in ('avg_def_line', 'play_own_pct', 'def_line_low', 'def_line_low_ci', 'def_line_high', 'def_line_high_ci', 'avg_compact', 'avg_width', 'avg_y_bias', 'transition_s',
                  'high_press_pct', 'box_occ', 'def_stability'):
            r[f'{prefix}.{side}.{k}'] = t.get(f'{side}_{k}')
        for k, v in p[side].items():
            r[f'{prefix}.{side}.{k}'] = v
        r[f'{prefix}.{side}.formation'] = res['formation'].get(side)
    return r


# ─────────────────────────────────────────────────────────────────────────────
#  Orquestación de las etapas
# ─────────────────────────────────────────────────────────────────────────────
def load_frames(cfg, d):
    fps = d['fps']
    df = pd.DataFrame(d['frame_records'])
    if df.empty:
        raise SystemExit('[error] no hay registros de jugadores')
    df = apply_gk_manual(df, cfg.get('gk_manual'))
    # lo que cae justo en la línea de banda cercana es gente de fuera (banquillo, técnicos) recortada al borde
    w = cfg['field']['width']
    df = df[~(df['cls'].isin(['player_home', 'player_away']) & (df['y_m'] >= w - 0.05))].reset_index(drop=True)
    dfb = pd.DataFrame(d['ball_records'])
    return df, dfb, fps, d['meta']


def check_attack_direction(cfg, df, meta, fps):
    """Compara home_attacks_high_x con la posición real de los porteros en la 1.ª parte."""
    iv = meta.get('match_intervals')
    rng = tuple(iv[0]) if iv else (meta['start_frame'], meta['end_frame'])
    d = slice_period(df, rng)
    fl = cfg['field']['length']
    gh = d.loc[d['cls'] == 'gk_home', 'x_m']
    ga = d.loc[d['cls'] == 'gk_away', 'x_m']
    configured = bool(cfg['home_attacks_left'])
    out = {'configured_home_attacks_high_x': configured, 'gk_home_mean_x': None, 'gk_away_mean_x': None}
    votes = []
    if len(gh) > 200:
        out['gk_home_mean_x'] = round(float(gh.mean()), 1)
        votes.append(gh.mean() < fl / 2)      # local defiende x bajo -> ataca x alto
    if len(ga) > 200:
        out['gk_away_mean_x'] = round(float(ga.mean()), 1)
        votes.append(ga.mean() > fl / 2)
    if not votes:
        out['status'] = 'sin_porteros: no verificable'
        return out
    inferred = sum(votes) * 2 > len(votes) if len(votes) != 2 or votes[0] == votes[1] else None
    out['inferred_home_attacks_high_x'] = None if inferred is None else bool(inferred)
    out['status'] = ('inconsistente_entre_porteros' if inferred is None else
                     'OK' if inferred == configured else 'ERROR_DIRECCION')
    return out


def run_metrics(cfg, d, od: Path):
    df, dfb, fps, meta = load_frames(cfg, d)
    mdir = od / 'metrics'
    mdir.mkdir(exist_ok=True)
    print(f'[datos] {len(df):,} filas  {df["frame"].nunique():,} frames  {df["gid"].nunique()} IDs crudos')

    t = time.time()
    # el motor v5 ya enlaza con posición, velocidad y color; unir después solo por cercanía juntaba jugadores distintos
    df_c, log = (df.copy(), []) if meta.get('engine') == 'v5' else consolidate_ids(df)
    print(f'[ids]   consolidación: {df["gid"].nunique()} -> {df_c["gid"].nunique()} IDs '
          f'({len(log)} fusiones, {time.time()-t:.0f}s)')
    df_c.to_pickle(od / 'records_consolidated.pkl')
    q = track_quality(df, df_c, fps)
    q['merges'] = len(log)
    q['tracker_ids_raw_reported'] = meta.get('tracker_ids_raw')
    json.dump(q, open(mdir / 'tracking_quality.json', 'w'), indent=2)

    dchk = check_attack_direction(cfg, df, meta, fps)
    if dchk['status'] == 'OK':
        print(f'[dir]   OK: porteros coherentes con home_attacks_high_x={dchk["configured_home_attacks_high_x"]} '
              f'(gk_home x={dchk["gk_home_mean_x"]}, gk_away x={dchk["gk_away_mean_x"]})')
    else:
        print('\n' + '!' * 78 + f'\n[AVISO] direccion de ataque: {dchk}\n'
              '        Las metricas de territorio, linea defensiva y dominancia dependen de ella.\n'
              + '!' * 78 + '\n')
    import match_goals as mg
    mg.run(cfg, df, meta, fps, od)                # goles por los saques de centro -> metrics/goals.json
    allres, flat, tex = {}, {}, []
    for name, rng in periods(cfg, meta).items():
        t = time.time()
        # físicas por jugador: sobre IDs consolidados; el resto no depende de IDs
        res, phys, tact, zones, lineup, dom = compute_period(cfg, name, df_c, dfb, rng, meta, fps)
        print(f'[{name:5s}] {res["minutes"]:6.1f} min  poses={res["tactical"].get("possession_home_pct")}%  '
              f'terr={res["tactical"].get("territory_home_pct")}%  dom={res["dominance_mean"]}  '
              f'({time.time()-t:.0f}s)')
        allres[name] = res
        flat.update(flat_rows(res, name))
        phys.to_csv(mdir / f'physical_{name}.csv', index=False)
        dom.to_csv(mdir / f'dominance_{name}.csv', index=False)
        if tact and 'per_frame' in tact:
            tact['per_frame'].to_csv(mdir / f'tactical_perframe_{name}.csv', index=False)
        json.dump(_jsonable({'zones': zones, 'lineup': lineup}), open(mdir / f'zones_lineup_{name}.json', 'w'),
                  indent=1, ensure_ascii=False)
        tex.append(latex_table(cfg, res, {'total': 'partido completo', '1T': '1T', '2T': '2T'}[name]))
    allres['_direction_check'] = dchk
    json.dump(_jsonable(allres), open(mdir / 'summary.json', 'w'), indent=2, ensure_ascii=False)
    pd.Series(flat).to_frame('value').to_csv(mdir / 'summary_flat.csv')
    open(mdir / 'tablas_metricas.tex', 'w', encoding='utf-8').write('\n\n'.join(tex))
    print(f'[ok] métricas en {mdir}')


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, pd.DataFrame):
        return _jsonable(o.to_dict('records'))
    if isinstance(o, float) and np.isnan(o):
        return None
    return o


def run_figures(cfg, d, od: Path):
    import match_figures as mf
    df, dfb, fps, meta = load_frames(cfg, d)
    pc = od / 'records_consolidated.pkl'
    df_c = pd.read_pickle(pc) if pc.exists() else (df if meta.get('engine') == 'v5' else consolidate_ids(df)[0])
    mf.make_all(cfg, df, df_c, dfb, fps, meta, od)


def run_ai_report(cfg, d, od: Path):
    df, dfb, fps, meta = load_frames(cfg, d)
    if meta.get('engine') == 'v5' and (od / 'metrics' / 'summary.json').exists():
        import match_extra
        try:
            match_extra.reading(cfg, d, od)
        except Exception as e:                                    # no se toca el informe anterior
            raise SystemExit(f'[error] informe IA: {e}')
        return
    fl, fw = cfg['field']['length'], cfg['field']['width']
    pc = period_cfg(cfg, meta, 'total')
    cc = {**pc, 'home_team': cfg['home_team'], 'away_team': cfg['away_team'], 'field_length': fl,
          'field_width': fw, 'start_frame': meta['start_frame'],
          'n_frames': meta['end_frame'] - meta['start_frame']}
    iv = meta.get('match_intervals')
    dz, cz = df, cc
    if iv and meta.get('engine') == 'v5':
        cc.update(play_minutes=[(b - a) / fps / 60 for a, b in iv], show_possession=False, zones_normalized=True)
        dz = df.copy(); m = dz['frame'].values >= iv[1][0]        # mapa de zonas: 2.ª parte girada a la orientación de la 1.ª
        dz.loc[m, 'x_m'] = fl - dz.loc[m, 'x_m']; dz.loc[m, 'y_m'] = fw - dz.loc[m, 'y_m']
        cz = {**cc, 'halftime_frame': None}
    recs, brec = df.to_dict('records'), dfb.to_dict('records')
    phys = core.compute_physical_stats(recs, fps, fl, cfg=cc)
    tact = core.compute_tactical_stats(recs, _low_ball(brec), fps, fl, fw, cfg=cc)
    zones = core.compute_zone_stats(dz.to_dict('records') if dz is not df else recs, fl, fw, cfg=cz)
    lineup = core.compute_lineup_and_formation(recs, fps, fl, cfg=cc)
    sm = od / 'metrics' / 'summary.json'                          # misma formación que en métricas e informe
    if sm.exists():
        S = json.load(open(sm, encoding='utf-8'))
        forms = S.get('total', {}).get('formation', {})
        if '1T' in S and '2T' in S:                               # evolución entre partes
            t1, t2 = S['1T']['tactical'], S['2T']['tactical']
            cc['halves_table'] = [(n, *(t.get(k) for k in (h, a) for t in (t1, t2))) for n, h, a in (
                ('Territorio (%)', 'territory_home_pct', 'territory_away_pct'),
                ('Juego en su campo (%)', 'home_play_own_pct', 'away_play_own_pct'),
                ('Defensa replegada (m)', 'home_def_line_low', 'away_def_line_low'),
                ('Anchura (m)', 'home_avg_width', 'away_avg_width'),
                ('Compacidad (m)', 'home_avg_compact', 'away_avg_compact'),
                ('Ocupación área rival (jug/frame)', 'home_box_occ', 'away_box_occ'))]
        for t in ('home', 'away'):
            if forms.get(t) and isinstance(lineup.get(t), dict): lineup[t] = {'formation': forms[t], 'players': [], 'lines': []}
    prompt = core.build_ai_prompt(phys, tact, zones, cc, fps, lineup)
    try:
        txt = core.ask_claude_cli(prompt, model=(cfg.get('report') or {}).get('model', 'opus'))
    except Exception as e:                                        # no se toca el informe anterior
        raise SystemExit(f'[error] informe IA: {e}')
    (od / 'informe_ia.md').write_text(txt, encoding='utf-8')
    print(f'[ok] informe IA -> {od / "informe_ia.md"}')
