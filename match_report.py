"""
match_report.py — informe INTERACTIVO de un partido (un único HTML autocontenido, sin internet).

    python run_match.py configs/mi_partido.yaml --stages report_html
    python match_report.py configs/mi_partido.yaml

Genera outputs/<name>/informe/index.html (+ enlaces relativos a ../clips_panoramic y ../figures).
Todo lo que se ve depende de un rango de minutos que el usuario elige (barra / botones 1T·2T·Total / arrastrando
sobre la gráfica): KPIs, curva de dominancia, forma del equipo, mapas de calor y tabla de jugadores.
Los datos se agregan aquí (bins de 15 s y 1 min) y se incrustan como JSON; el resto es JavaScript sin librerías.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

GX, GY = 25, 15            # rejilla de mapas de calor
BIN_S = 15                 # resolución de las curvas (s)


def _play_minute_fn(meta, fps):
    """Minutos de JUEGO acumulados (sin el descanso): 1T continúa en 2T."""
    iv = meta.get('match_intervals')
    if not iv:
        s = meta['start_frame']
        return (lambda f: (np.asarray(f, float) - s) / fps / 60.0), None
    (s1, e1), (s2, _) = iv
    len1 = (e1 - s1) / fps / 60.0
    fn = lambda f: np.where(np.asarray(f) < s2, (np.asarray(f, float) - s1) / fps / 60.0,
                            len1 + (np.asarray(f, float) - s2) / fps / 60.0)
    return fn, len1


def _heat(df, cls_set, mfn, L, W, nmin):
    d = df[df['cls'].isin(cls_set)]
    m = np.floor(mfn(d['frame'].values)).astype(int)
    ok = (m >= 0) & (m < nmin)
    gx = np.clip((d['x_m'].values / L * GX).astype(int), 0, GX - 1)
    gy = np.clip((d['y_m'].values / W * GY).astype(int), 0, GY - 1)
    out = np.zeros((nmin, GY, GX), dtype=np.int32)
    np.add.at(out, (m[ok], gy[ok], gx[ok]), 1)
    return out


def _series(df, mfn, nbin, cols):
    """media por bin de 15 s de columnas con 'frame'."""
    b = np.floor(mfn(df['frame'].values) * 60 / BIN_S).astype(int)
    ok = (b >= 0) & (b < nbin)
    out = {}
    for c in cols:
        v = pd.to_numeric(df[c], errors='coerce').values
        s = np.bincount(b[ok & ~np.isnan(v)], weights=v[ok & ~np.isnan(v)], minlength=nbin)
        n = np.bincount(b[ok & ~np.isnan(v)], minlength=nbin)
        out[c] = [None if k == 0 else round(float(a / k), 3) for a, k in zip(s, n)]
    return out


def _players(dfc, mfn, fps, nmin, top=15):
    """Distancia por minuto y jugador (IDs consolidados), solo campo + porteros, top por tiempo en pantalla."""
    d = dfc[dfc['cls'].isin(['player_home', 'player_away', 'gk_home', 'gk_away'])].sort_values(['gid', 'frame'])
    g = d['gid'].values
    f = d['frame'].values
    x = d['x_m'].values.astype(float)
    y = d['y_m'].values.astype(float)
    same = g[1:] == g[:-1]
    step = np.hypot(x[1:] - x[:-1], y[1:] - y[:-1])
    ok = same & ((f[1:] - f[:-1]) <= 9) & (step < 3.0)
    seg_g = g[1:][ok]
    seg_d = step[ok]
    seg_m = np.floor(mfn(f[1:][ok])).astype(int)
    from pipeline_core import frame_step
    stp = frame_step(f)
    keep = (seg_m >= 0) & (seg_m < nmin)
    dist = pd.DataFrame({'gid': seg_g[keep], 'm': seg_m[keep], 'd': seg_d[keep]}).groupby(['gid', 'm'])['d'].sum()
    pres = pd.DataFrame({'gid': g, 'm': np.floor(mfn(f)).astype(int)})
    pres = pres[(pres['m'] >= 0) & (pres['m'] < nmin)].groupby(['gid', 'm']).size()
    cls = d.groupby('gid')['cls'].agg(lambda s: s.value_counts().index[0])
    tot = pres.groupby('gid').sum()
    out = []
    for team, cset in (('home', ('player_home', 'gk_home')), ('away', ('player_away', 'gk_away'))):
        gids = [gid for gid in tot.sort_values(ascending=False).index if cls.get(gid) in cset][:top]
        for gid in gids:
            dm = np.zeros(nmin)
            pm = np.zeros(nmin)
            if gid in dist.index.get_level_values(0):
                s = dist.loc[gid]
                dm[s.index.values] = s.values
            s = pres.loc[gid]
            pm[s.index.values] = s.values / fps * stp      # filas->segundos
            out.append({'id': int(gid) % 100000, 'team': team, 'gk': cls[gid].startswith('gk'),
                        'dist': [round(float(v), 1) for v in dm], 'sec': [round(float(v), 1) for v in pm]})
    return out


CLS_CODE = {'player_home': 0, 'player_away': 1, 'gk_home': 2, 'gk_away': 3, 'referee': 4}


def _snapshots(dfc, dfb, meta, fps, total_min):
    """Una foto por segundo de juego: [gid, clase, x*10, y*10] por jugador + balón. Base64 de int32."""
    import base64
    iv = meta.get('match_intervals')
    nsec = int(total_min * 60)
    if iv:
        (s1, e1), (s2, _) = iv
        len1 = (e1 - s1) / fps
        tgt = np.array([s1 + i * fps if i < len1 else s2 + (i - len1) * fps for i in range(nsec)])
    else:
        tgt = meta['start_frame'] + np.arange(nsec) * fps
    d = dfc[dfc['cls'].isin(CLS_CODE)].sort_values('frame')
    fr = d['frame'].values
    uniq = np.unique(fr)
    near = uniq[np.clip(np.searchsorted(uniq, tgt), 0, len(uniq) - 1)]
    code = d['cls'].map(CLS_CODE).values.astype(np.int32)
    gid = (d['gid'].values % 100000).astype(np.int32)
    x10 = np.clip(np.round(d['x_m'].values * 10), 0, 32000).astype(np.int32)
    y10 = np.clip(np.round(d['y_m'].values * 10), 0, 32000).astype(np.int32)
    lo = np.searchsorted(fr, near, 'left')
    hi = np.searchsorted(fr, near, 'right')
    ok = np.abs(near - tgt) <= fps * 2          # sin dato cercano -> foto vacía
    offs = [0]
    rows = []
    for i in range(nsec):
        if ok[i]:
            sl = slice(lo[i], hi[i])
            rows.append(np.stack([gid[sl], code[sl], x10[sl], y10[sl]], 1))
        offs.append(offs[-1] + (len(rows[-1]) if ok[i] else 0))
        if not ok[i]:
            rows.append(np.zeros((0, 4), np.int32))
    arr = np.concatenate(rows).astype(np.int32) if rows else np.zeros((0, 4), np.int32)
    ball = np.full((nsec, 2), -1, np.int32)
    if len(dfb):
        b = dfb.sort_values('frame')
        bf = b['frame'].values
        j = np.clip(np.searchsorted(bf, tgt), 0, len(bf) - 1)
        good = np.abs(bf[j] - tgt) <= fps * 1.5
        ball[good, 0] = np.round(b['x_m'].values[j][good] * 10)
        ball[good, 1] = np.round(b['y_m'].values[j][good] * 10)
    enc = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
    return {'n': nsec, 'offs': enc(np.array(offs, np.int32)), 'rows': enc(arr), 'ball': enc(ball)}


def build_data(cfg, d, od):
    import match_analysis as ma
    df, dfb, fps, meta = ma.load_frames(cfg, d)
    L, W = cfg['field']['length'], cfg['field']['width']
    mfn, len1 = _play_minute_fn(meta, fps)
    iv = meta.get('match_intervals')
    end_f = iv[1][1] if iv else meta['end_frame']
    total_min = float(mfn(end_f))
    nmin = int(np.ceil(total_min))
    nbin = int(np.ceil(total_min * 60 / BIN_S))
    mdir = od / 'metrics'

    dom = pd.read_csv(mdir / 'dominance_total.csv')
    tac = pd.read_csv(mdir / 'tactical_perframe_total.csv')
    ser = _series(dom, mfn, nbin, ['dom_smooth', 'terr', 'atk3', 'box', 'ball'])
    ser.update(_series(tac, mfn, nbin, ['home_compact', 'away_compact', 'home_def_line', 'away_def_line',
                                        'home_def_line_low', 'away_def_line_low', 'home_def_line_high', 'away_def_line_high',
                                        'home_play_own', 'away_play_own',
                                        'home_width', 'away_width', 'pressing_dist']))
    ser['dom_smooth'] = [None if v is None else round(v, 3) for v in ser['dom_smooth']]
    dfb = dfb[(dfb['x_m'] > 0.5) & (dfb['y_m'] > 0.5)] if len(dfb) else dfb
    heat_h = _heat(df, ['player_home', 'gk_home'], mfn, L, W, nmin)
    heat_a = _heat(df, ['player_away', 'gk_away'], mfn, L, W, nmin)
    ball = _heat(dfb.assign(cls='ball') if len(dfb) else pd.DataFrame({'frame': [], 'x_m': [], 'y_m': [], 'cls': []}),
                 ['ball'], mfn, L, W, nmin) if len(dfb) else np.zeros((nmin, GY, GX), np.int32)

    cons = od / 'records_consolidated.pkl'
    dfc = pd.read_pickle(cons) if cons.exists() else df
    players = _players(dfc, mfn, fps, nmin)
    snaps = _snapshots(dfc, dfb, meta, fps, total_min)

    summ = json.load(open(mdir / 'summary.json', encoding='utf-8'))
    clips = []
    idx = od / 'clips_panoramic' / 'index.json'
    cdir = 'clips_panoramic'
    if not idx.exists():
        idx, cdir = od / 'clips' / 'index.json', 'clips'
    if idx.exists():
        for c in json.load(open(idx, encoding='utf-8')):
            clips.append({'name': c['name'], 'file': f'../{cdir}/{c["file"]}',
                          'min': round(float(mfn(c['start_frame'])), 2),
                          'dur': round(c['frames'] / fps, 1)})
    import match_goals as mg
    goals = [{'min': round(float(mfn(g['goal_frame'])), 2), 'team': g['team'], 'score': g['score'],
              'label': g['minute']} for g in mg.load(od)]
    figs = {}
    for k, label in (('heatmaps', 'Mapas de calor'), ('bloque_posicional', 'Bloque posicional'),
                     ('presion_ofensiva', 'Presión'), ('dominancia', 'Dominancia'), ('fisico', 'Físico')):
        figs[label] = {p: f'../figures/{k}_{p}.png' for p in ('total', '1T', '2T')
                       if (od / 'figures' / f'{k}_{p}.png').exists()}
    import match_extra
    extra = match_extra.compute(cfg, d, od)
    ia = od / 'informe_ia.md'
    lectura = match_extra.md_to_html(ia.read_text(encoding='utf-8')) if ia.exists() else ''
    forma = None
    try:
        import match_formation
        _df, _dfb, _, _ = ma.load_frames(cfg, d)
        forma = match_formation.for_report(_df, _dfb, fps, meta, L, W)
    except Exception as e:                                     # la sección es un extra: no debe tumbar el informe
        print(f'[informe] sin formación por zonas: {e!r}')
    if forma:
        figs.pop('Formación', None)                            # la figura antigua amontonaba a todos en el centro
    return {
        'extra': extra, 'lectura': lectura, 'forma': forma,
        'video': [[t, f'../video_completo/{f}.mp4'] for t, f in (('1.ª parte', 'primera_parte'), ('2.ª parte', 'segunda_parte'))
                  if (od / 'video_completo' / f'{f}.mp4').exists()],
        'title': f"{cfg['home_team']} – {cfg['away_team']}",
        'competition': cfg.get('competition', ''), 'venue': cfg.get('venue', ''),
        'home': cfg['home_team'], 'away': cfg['away_team'],
        'colors': cfg.get('colors', {'home': '#e63946', 'away': '#1d70b8'}),
        'L': L, 'W': W, 'GX': GX, 'GY': GY, 'binS': BIN_S, 'nmin': nmin, 'total': round(total_min, 2),
        'half1': None if len1 is None else round(float(len1), 2),
        'home_high_x_1T': bool(cfg['home_attacks_left']),
        'def_rank': 2 if forma else int(__import__('pipeline_core').DEF_LINE_RANK),
        'series': ser,
        'heat': {'home': heat_h.reshape(nmin, -1).tolist(), 'away': heat_a.reshape(nmin, -1).tolist(),
                 'ball': ball.reshape(nmin, -1).tolist()},
        'snaps': snaps, 'players': players, 'clips': clips, 'goals': goals, 'figs': figs,
        'summary': {k: summ[k] for k in ('total', '1T', '2T') if k in summ},
        'direction': summ.get('_direction_check', {}),
    }


def render(cfg, d, od):
    data = build_data(cfg, d, od)
    out = od / 'informe'
    out.mkdir(exist_ok=True)
    html = (ROOT / 'report_template.html').read_text(encoding='utf-8')
    html = html.replace('/*__DATA__*/null', json.dumps(data, ensure_ascii=False, separators=(',', ':')))
    (out / 'index.html').write_text(html, encoding='utf-8')
    print(f'[informe] {out / "index.html"}  ({(out / "index.html").stat().st_size / 1e6:.1f} MB)')
    return out / 'index.html'


if __name__ == '__main__':
    import run_match as rm
    cfg = rm.load_config(sys.argv[1])
    render(cfg, rm.load_records(cfg), rm.out_dir(cfg))
