"""
match_extra.py — datos añadidos al informe y lectura final del partido con `claude -p`.

compute(cfg, d, od) -> outputs/<name>/metrics/extra.json
    * físico por equipo y parte (distancia, alta intensidad ≥20 km/h, sprint ≥25 km/h, velocidad máxima)
    * tramos de 15 min: territorio, dominancia, llegadas, distancia y sprints
    * llegadas al último tercio y al área, profundidad y anchura del bloque
    * goles: contexto de los segundos previos
reading(cfg, d, od) -> outputs/<name>/informe_ia.md
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import match_analysis as ma
import match_goals as mg
import pipeline_core as core

TEAMS = ('home', 'away')
BOX_D, BOX_HALF_W = 16.5, 20.16
BALL_OK = 3.0      # detecciones de balón por segundo a partir de las que la posesión se puede publicar


def _episodes(flag, t, min_s, gap_s=6.0):
    """Instantes (s) en que empieza cada racha de `flag` de al menos min_s; rachas separadas menos de gap_s son una."""
    on = t[flag]
    if not len(on):
        return []
    cut = np.r_[True, np.diff(on) > gap_s]
    ini = on[cut]
    fin = on[np.r_[cut[1:], True]]
    return [float(a) for a, b in zip(ini, fin) if b - a >= min_s]


def _per_second(cfg, df, meta, fps):
    """Una fila por segundo de juego y equipo, con la x girada para que cada equipo ataque hacia x = L."""
    L, W = float(cfg['field']['length']), float(cfg['field']['width'])
    iv = meta.get('match_intervals') or [(meta['start_frame'], meta['end_frame'])]
    high = bool(cfg['home_attacks_left'])
    out = []
    for h, (s, e) in enumerate(iv):
        frames = np.unique(df.loc[(df['frame'] >= s) & (df['frame'] <= e), 'frame'].values)
        if not len(frames):
            continue
        pick = frames[np.clip(np.searchsorted(frames, np.arange(s, e, fps)), 0, len(frames) - 1)]
        q = df[df['frame'].isin(np.unique(pick)) & df['cls'].isin(['player_home', 'player_away'])]
        home = q['cls'].values == 'player_home'
        up = home == (high if h == 0 else not high)
        ax = np.where(up, q['x_m'].values, L - q['x_m'].values)
        y = q['y_m'].values
        t = pd.DataFrame({'frame': q['frame'].values, 'team': np.where(home, 'home', 'away'), 'ax': ax, 'y': y,
                          'third': ax > 2 * L / 3, 'box': (ax > L - BOX_D) & (np.abs(y - W / 2) < BOX_HALF_W)})
        g = t.groupby(['frame', 'team']).agg(n=('ax', 'size'), third=('third', 'sum'), box=('box', 'sum'), cx=('ax', 'mean'),
                                              back=('ax', 'min'), front=('ax', 'max'), y0=('y', 'min'), y1=('y', 'max')).reset_index()
        g['half'] = h + 1
        g['t'] = (g['frame'] - s) / fps
        out.append(g)
    return pd.concat(out, ignore_index=True)


def _physical(cfg, meta, df, fps, rng, pc):
    d = ma.slice_period(df, rng)
    d = d[d['cls'].isin(['player_home', 'player_away'])]
    p = core.compute_physical_stats(d.to_dict('records'), fps, cfg['field']['length'], cfg=pc)
    out = {}
    for side in TEAMS:
        q = p[p['cls'] == f'player_{side}']
        out[side] = {'km_jug': round(float(q['dist_m'].sum()) / 10000, 2), 'alta_int_m_jug': round(float(q['hsr_dist_m'].sum()) / 10),
                     'sprint_m_jug': round(float(q['sprint_dist_m'].sum()) / 10), 'sprints_equipo': int(q['sprint_count'].sum()),
                     'vmax_kmh': round(float(q['max_speed_ms'].max()) * 3.6, 1) if len(q) else None}
    return out


def compute(cfg, d, od: Path):
    df, dfb, fps, meta = ma.load_frames(cfg, d)
    L = float(cfg['field']['length'])
    iv = meta.get('match_intervals') or [(meta['start_frame'], meta['end_frame'])]
    sec = _per_second(cfg, df, meta, fps)
    dom = pd.read_csv(od / 'metrics' / 'dominance_total.csv')
    names = [f'{i + 1}T' for i in range(len(iv))]

    fisico = {nm: _physical(cfg, meta, df, fps, tuple(iv[i]), ma.period_cfg(cfg, meta, nm)) for i, nm in enumerate(names)}
    tot = {}
    for side in TEAMS:
        v = [fisico[n][side] for n in names]
        tot[side] = {'km_jug': round(sum(x['km_jug'] for x in v), 2), 'alta_int_m_jug': sum(x['alta_int_m_jug'] for x in v),
                     'sprint_m_jug': sum(x['sprint_m_jug'] for x in v), 'sprints_equipo': sum(x['sprints_equipo'] for x in v),
                     'vmax_kmh': max(x['vmax_kmh'] or 0 for x in v)}
    fisico['total'] = tot

    llegadas, bloque, ep = {}, {}, {}
    for side in TEAMS:
        llegadas[side], bloque[side] = {}, {}
        for i, nm in enumerate(names):
            q = sec[(sec['half'] == i + 1) & (sec['team'] == side)]
            t = q['t'].values
            tercio = _episodes(q['third'].values >= 4, t, 3)
            area = _episodes(q['box'].values >= 2, t, 2)
            ep[(side, i)] = (tercio, area)
            llegadas[side][nm] = {'ultimo_tercio': len(tercio), 'area': len(area)}
            full = q[q['n'] >= 8]
            bloque[side][nm] = {'profundidad_m': round(float((full['front'] - full['back']).median()), 1),
                                'anchura_m': round(float((full['y1'] - full['y0']).median()), 1),
                                'centro_m_desde_su_porteria': round(float(full['cx'].mean()), 1)}

    tramos = []
    base = 0
    for i, (s, e) in enumerate(iv):
        dur = (e - s) / fps / 60
        cortes = [0, 15, 30, dur]
        if dur < 33:
            cortes = [0, 15, dur]
        for a, b in zip(cortes[:-1], cortes[1:]):
            rng = (int(s + a * 60 * fps), int(s + b * 60 * fps) - 1)
            q = dom[(dom['frame'] >= rng[0]) & (dom['frame'] <= rng[1])]
            ph = _physical(cfg, meta, df, fps, rng, ma.period_cfg(cfg, meta, names[i]))
            fin = "45+" if b >= dur and dur > 30 else str(int(base + b))
            tr = {'tramo': f"{int(base + a)}-{int(base + b) if fin != '45+' else int(base + max(45, b))}'", 'parte': names[i],
                  'minutos': round(b - a, 1),
                  'dominancia': round(float(q['dom_index'].mean()), 3), 'territorio_local': round(50 + 50 * float(q['terr'].mean()), 1)}
            for side in TEAMS:
                tercio, area = ep[(side, i)]
                tr[side] = {'llegadas_tercio': sum(a * 60 <= x < b * 60 for x in tercio), 'llegadas_area': sum(a * 60 <= x < b * 60 for x in area),
                            'metros_min_jug': round(ph[side]['km_jug'] * 1000 / max(b - a, 1)), 'sprints': ph[side]['sprints_equipo']}
            tramos.append(tr)
        base += 45

    goles = []
    for g in mg.load(od):
        h = g['half'] - 1
        t = (g['goal_frame'] - iv[h][0]) / fps
        q = sec[(sec['half'] == g['half']) & (sec['t'] >= t - 15) & (sec['t'] <= t + 1)]
        at, de = q[q['team'] == g['team']], q[q['team'] != g['team']]
        src = next((c for c in (cfg.get('goals') or []) if int(c['video_min'] * 60 * fps) == g['goal_frame']), {})
        goles.append({'marcador': g['score'], 'equipo': g['team'], 'minuto': g['minute'], 'instante_exacto': bool(g.get('exacto')),
                      'nota': src.get('nota'),
                      'atacantes_en_area_max': int(at['box'].max()) if len(at) else None,
                      'atacantes_en_ultimo_tercio_max': int(at['third'].max()) if len(at) else None,
                      'defensas_en_su_area_max': None if not len(de) else int(_in_own_box(df, cfg, meta, g, fps))})

    for g in goles:                                             # sin instante comprobado no se sabe qué 15 s mirar
        if not g['instante_exacto']:
            for k in ('atacantes_en_area_max', 'atacantes_en_ultimo_tercio_max', 'defensas_en_su_area_max'):
                g[k] = None
    secs = sum((e - s) for s, e in iv) / fps
    ball_rate = len(dfb) / max(secs, 1)
    marcador = goles[-1]['marcador'] if goles else '0-0'
    out = {'marcador': marcador, 'fisico': fisico, 'llegadas': llegadas, 'bloque': bloque, 'tramos': tramos, 'goles': goles,
           'balon_det_por_s': round(ball_rate, 2), 'posesion_fiable': bool(ball_rate >= BALL_OK)}
    json.dump(out, open(od / 'metrics' / 'extra.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(f'[extra] marcador {marcador} | balón {ball_rate:.1f}/s | {len(tramos)} tramos')
    return out


def _in_own_box(df, cfg, meta, g, fps):
    """Máximo de jugadores del equipo que encaja dentro de su área en los 15 s previos."""
    L, W = float(cfg['field']['length']), float(cfg['field']['width'])
    iv = meta.get('match_intervals') or [(meta['start_frame'], meta['end_frame'])]
    high = bool(cfg['home_attacks_left']) if g['half'] == 1 else not bool(cfg['home_attacks_left'])
    rival = 'away' if g['team'] == 'home' else 'home'
    rival_up = (rival == 'home') == high                        # True = ataca hacia x alto, defiende x bajo
    q = df[(df['frame'] >= g['goal_frame'] - 15 * fps) & (df['frame'] <= g['goal_frame']) & (df['cls'] == f'player_{rival}')]
    own = q['x_m'] < BOX_D if rival_up else q['x_m'] > L - BOX_D
    own &= (q['y_m'] - W / 2).abs() < BOX_HALF_W
    n = q[own].groupby('frame').size()
    return n.max() if len(n) else 0


def reading(cfg, d, od: Path):
    """Lectura final: se le da a `claude -p` solo lo que es fiable."""
    ex = compute(cfg, d, od)
    S = json.load(open(od / 'metrics' / 'summary.json', encoding='utf-8'))
    keys = ['territory_{s}_pct', '{s}_play_own_pct', '{s}_avg_compact', '{s}_avg_width', '{s}_box_occ']
    if ex['posesion_fiable']:
        keys.append('possession_{s}_pct')
    tactica = {p: {side: {k.replace('{s}_', '').replace('_{s}', ''): S[p]['tactical'].get(k.format(s=side)) for k in keys} for side in TEAMS}
               for p in ('total', '1T', '2T') if p in S}
    forms = S.get('total', {}).get('formation', {})
    import match_formation                                        # las mismas líneas que dibuja el informe
    df, dfb, fps, meta = ma.load_frames(cfg, d)
    zonas = match_formation.for_report(df, dfb, fps, meta, float(cfg['field']['length']), float(cfg['field']['width']))
    lineas = {side: {z: {p: {k: v[k] for k in ('linea_defensiva', 'linea_ofensiva', 'largo', 'ancho', 'minutos')} for p, v in per.items()}
                     for z, per in zonas[side].items()} for side in TEAMS} if zonas else None
    datos = {'local': cfg['home_team'], 'visitante': cfg['away_team'], 'competicion': cfg.get('competition'), 'marcador': ex['marcador'],
             'goles': ex['goles'], 'formacion_estimada': forms, 'tactica': tactica, 'bloque': ex['bloque'], 'llegadas': ex['llegadas'],
             'tramos_de_15_min': ex['tramos'], 'fisico': ex['fisico'], 'lineas_por_zona_del_balon': lineas}
    prompt = f"""Escribe la lectura final de un partido de fútbol amateur para el cuerpo técnico. Los datos salen del seguimiento
automático de una cámara panorámica VEO. "home" es {cfg['home_team']} (local) y "away" es {cfg['away_team']} (visitante).

DATOS (JSON):
{json.dumps(datos, ensure_ascii=False, separators=(',', ':'))}

QUÉ SIGNIFICAN
- lineas_por_zona_del_balon: según el balón esté en el tercio propio, medio o rival de cada equipo. linea_defensiva: metros desde
  su portería de sus 2 jugadores de campo más retrasados; linea_ofensiva: de sus 3 más adelantados. Son las únicas alturas de línea
  que puedes citar. "minutos" es cuánto dato hay detrás: con pocos, no saques conclusiones.
- play_own: % del tiempo con el juego en su campo. box_occ: jugadores propios en el área rival, de media.
- llegadas: rachas con 4+ jugadores en el último tercio, o 2+ en el área rival. No son tiros ni ocasiones.
- dominancia: de -1 (visitante) a +1 (local). Alta intensidad ≥20 km/h; sprint ≥25 km/h.
- En los goles, los campos de jugadores describen los 15 s previos. Si "instante_exacto" es false, esos campos van vacíos y el minuto
  es aproximado: di solo quién marcó, cuándo (aprox.) y cómo estaba el partido en ese tramo.

REGLAS
- Usa solo estos datos. No inventes jugadores, dorsales, tiros, pases, tarjetas, cambios ni el tipo de jugada salvo que venga en "nota".
- No hay datos {"fiables de posesión, " if not ex['posesion_fiable'] else ""}de pases ni de tiros: no los cites ni los deduzcas.
- Las causas y los consejos son hipótesis para revisar en vídeo: dilo así.
- Menos de 2 m o de 2 puntos de diferencia es un empate. El físico es aproximado (cámara, no GPS): compara equipos y tramos, sin juzgar
  cifras absolutas.
- Coma decimal. Frases cortas y lenguaje de entrenador. Entre 450 y 650 palabras.

FORMATO (Markdown, exactamente estas secciones):
## El partido en tres líneas
## Cómo llegaron los goles
## Evolución por tramos
## {cfg['home_team']}
## {cfg['away_team']}
## Físico
## Para la próxima semana
(3 puntos por equipo, cada uno con el dato que lo motiva)
"""
    txt = core.ask_claude_cli(prompt, model=(cfg.get('report') or {}).get('model', 'opus'))
    (od / 'informe_ia.md').write_text(txt, encoding='utf-8')
    print(f'[ok] lectura -> {od / "informe_ia.md"}')
    return txt


def md_to_html(md: str) -> str:
    """Markdown mínimo (títulos, negrita, listas, párrafos) para incrustar la lectura en el informe."""
    import html
    import re
    out, ul, tabla = [], False, []

    def cierra_tabla():
        if not tabla:
            return
        filas = [f for f in tabla if not all(re.fullmatch(r':?-{2,}:?', c) for c in f)]        # fuera la línea |---|
        row = lambda f, t: '<tr>' + ''.join(f'<{t}>{c}</{t}>' for c in f) + '</tr>'
        out.append('<div class="tscroll"><table><thead>' + row(filas[0], 'th') + '</thead><tbody>'
                   + ''.join(row(f, 'td') for f in filas[1:]) + '</tbody></table></div>')
        tabla.clear()

    for ln in md.splitlines():
        s = html.escape(ln.strip(), quote=False)
        s = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', s)
        if s.startswith('|') and s.endswith('|') and len(s) > 1:
            if ul:
                out.append('</ul>')
                ul = False
            tabla.append([c.strip() for c in s[1:-1].split('|')])
            continue
        cierra_tabla()
        li = re.match(r'(?:[-*]|\d+\.)\s+(.*)', s)
        if li:
            if not ul:
                out.append('<ul>')
                ul = True
            out.append(f'<li>{li.group(1)}</li>')
            continue
        if ul:
            out.append('</ul>')
            ul = False
        h = re.match(r'(#{1,4})\s+(.*)', s)
        if h:
            out.append(f'<h3>{h.group(2)}</h3>')
        elif s:
            out.append(f'<p>{s}</p>')
    cierra_tabla()
    if ul:
        out.append('</ul>')
    return '\n'.join(out)
