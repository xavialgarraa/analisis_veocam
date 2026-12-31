"""
team_repair.py — decisión de equipo / portero / árbitro POR TRACK (post-proceso, sin reprocesar vídeo).

El clasificador decide fotograma a fotograma, así que un mismo jugador parpadea entre equipos o se
convierte en "portero" unos segundos. Aquí cada track (gid) recibe una secuencia de estados coherente:

  estados: 0 local · 1 visitante · 2 portero local · 3 portero visitante · 4 árbitro
  - emisión: coste 0 si la etiqueta observada coincide; 0,4 si es el mismo equipo con/sin guantes;
    1 si contradice. 'unknown' no aporta evidencia.
  - portero: SOLO permitido dentro de GK_ZONE_M de la portería propia (depende de la parte: cambia en el descanso).
  - transición: cambiar de equipo o de rol cuesta LAMBDA observaciones (≈ 2,5 s); ir jugador<->portero del mismo
    equipo cuesta poco. Así un cambio real de identidad (track que salta a otro jugador) sigue pudiendo
    reflejarse si dura más que LAMBDA, pero el ruido de 1–20 frames desaparece.
  - un solo portero por equipo y frame: si dos tracks compiten, se queda el más cercano a su portería.
"""
import numpy as np
import pandas as pd

GK_ZONE_M = 19.5
LAMBDA = 25.0          # coste de cambio de equipo/rol (en observaciones; con skip 3 a 30 fps ≈ 10 obs/s)
LAMBDA_GK = 4.0        # jugador <-> portero del mismo equipo
MISMATCH = 1.0
SAME_TEAM = 0.4
OUT_ZONE = 1e4
CLS = ['player_home', 'player_away', 'gk_home', 'gk_away', 'referee']
IDX = {c: i for i, c in enumerate(CLS)}

# matriz de coste de emisión [observado][estado]; observado -1 (unknown) = 0
_EM = np.full((5, 5), MISMATCH)
for i in range(5):
    _EM[i, i] = 0.0
_EM[0, 2] = _EM[2, 0] = SAME_TEAM
_EM[1, 3] = _EM[3, 1] = SAME_TEAM
# transición
_TR = np.full((5, 5), LAMBDA)
np.fill_diagonal(_TR, 0.0)
_TR[0, 2] = _TR[2, 0] = _TR[1, 3] = _TR[3, 1] = LAMBDA_GK


GK_PRIOR = 0.6        # bonificación por fila a ser portero si el track vive en su área
GK_MIN_FRAC = 0.80    # fracción mínima del track dentro de su área para considerarlo portero
GK_SLACK_M = 6.0      # el portero puede salir un poco más allá del área
GK_WIN = 450          # ventana (frames de vídeo ≈ 15 s)
GK_MIN_ZONE_OBS = 60  # observaciones mínimas del candidato dentro del área en la ventana
GK_OWN_FRAC = 0.85    # un track etiquetado como jugador propio solo cuenta como portero si vive >=85 % en el área


def _viterbi(obs, allow, prior=None):
    """obs: int[T] (-1 unknown); allow: bool[T,5] -> estados óptimos int[T]."""
    T = len(obs)
    em = np.zeros((T, 5))
    m = obs >= 0
    em[m] = _EM[obs[m]]
    em[~allow] += OUT_ZONE
    if prior is not None:
        em -= prior
    cost = em[0].copy()
    back = np.zeros((T, 5), dtype=np.int8)
    for t in range(1, T):
        c = cost[:, None] + _TR            # [prev, cur]
        back[t] = c.argmin(0)
        cost = c.min(0) + em[t]
    s = np.empty(T, dtype=np.int8)
    s[-1] = cost.argmin()
    for t in range(T - 1, 0, -1):
        s[t - 1] = back[t, s[t]]
    return s


def _own_goal_low(frame, home, hal_1t, f_2t):
    """True si la portería propia del equipo `home` (bool) está en x bajo en ese frame."""
    first = frame < f_2t
    home_attacks_high = np.where(first, hal_1t, not hal_1t)
    return np.where(home, home_attacks_high, ~home_attacks_high)


def repair_teams(df, home_attacks_high_x, field_length, f_2t, verbose=True):
    """df con columnas frame,gid,cls,x_m,... -> copia con `cls` reparada y columna `cls_raw`."""
    out = df.sort_values(['gid', 'frame']).reset_index(drop=True)
    out['cls_raw'] = out['cls']
    obs_all = out['cls'].map(IDX).fillna(-1).astype(int).values
    fr = out['frame'].values
    x = out['x_m'].values.astype(float)
    # zona de portero permitida por estado para cada fila
    allow = np.ones((len(out), 5), dtype=bool)
    for gk_state, is_home in ((2, True), (3, False)):
        low = _own_goal_low(fr, np.full(len(out), is_home), home_attacks_high_x, f_2t)
        in_zone = np.where(low, x < GK_ZONE_M, x > field_length - GK_ZONE_M)
        allow[:, gk_state] = in_zone
    # --- A) portero por ventanas: el track con más tiempo en su área (el color no basta: el portero local
    #        va de negro, como el árbitro, y se confunde con el visitante azul marino) ---
    gk_rows = np.zeros(len(out), dtype=np.int8)            # 0 nada, 2 gk_home, 3 gk_away
    win = (fr // GK_WIN).astype(np.int64)
    gid_arr = out['gid'].values
    raw = out['cls_raw'].values
    for gk_state, own_player in ((2, 'player_home'), (3, 'player_away')):
        in_zone = allow[:, gk_state]
        if not in_zone.any():
            continue
        # candidatos: tracks NO etiquetados como jugador propio (portero visto con otro color) ...
        zone = in_zone & (raw != own_player)
        cand = pd.DataFrame({'w': win[zone], 'g': gid_arr[zone]})
        cnt = cand.groupby(['w', 'g']).size().rename('n').reset_index()
        cnt = cnt[cnt['n'] >= GK_MIN_ZONE_OBS]
        # ... y tracks etiquetados como jugador propio que VIVEN en el área (portero con camiseta parecida al equipo):
        # >= GK_OWN_FRAC de sus observaciones de la ventana dentro de la zona (un defensa sale de ella).
        zw = pd.DataFrame({'w': win, 'g': gid_arr, 'z': in_zone, 'own': raw == own_player})
        zw = zw[zw['own']]
        agg = zw.groupby(['w', 'g'])['z'].agg(['sum', 'size']).reset_index()
        own_ok = agg[(agg['sum'] >= GK_MIN_ZONE_OBS * 1.5) & (agg['sum'] / agg['size'] >= GK_OWN_FRAC)]
        own_ok = own_ok.rename(columns={'sum': 'n'})[['w', 'g', 'n']]
        cnt = pd.concat([cnt, own_ok]).groupby(['w', 'g'], as_index=False)['n'].max()
        if cnt.empty:
            continue
        if cnt.empty:
            continue
        best = cnt.loc[cnt.groupby('w')['n'].idxmax()]
        keyset = set(zip(best['w'].tolist(), best['g'].tolist()))
        sel = np.fromiter(((w, g) in keyset for w, g in zip(win.tolist(), gid_arr.tolist())), bool, len(out))
        low = _own_goal_low(fr, np.full(len(out), gk_state == 2), home_attacks_high_x, f_2t)
        near = np.where(low, x < GK_ZONE_M + GK_SLACK_M, x > field_length - GK_ZONE_M - GK_SLACK_M)
        gk_rows[sel & near & (gk_rows == 0)] = gk_state
    obs_all = np.where(gk_rows > 0, -1, obs_all)
    allow[:, 2:4] = False                                   # en B no se decide portero
    new = np.empty(len(out), dtype=np.int8)
    bounds = np.flatnonzero(np.r_[True, out['gid'].values[1:] != out['gid'].values[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        o = obs_all[a:b]
        if (o >= 0).sum() == 0:
            new[a:b] = -1
            continue
        new[a:b] = _viterbi(o, allow[a:b])
    new = np.where(gk_rows > 0, gk_rows, new)
    keep_unknown = (new < 0)
    res = np.array(CLS, dtype=object)[np.clip(new, 0, 4)]
    res[keep_unknown] = 'unknown'
    # los 'unknown' dentro de un track con estado equipo/rol heredan ese estado solo si el track es de jugador/portero
    out['cls'] = res
    # un solo portero por equipo y frame: el más cercano a su portería; el resto pasa a jugador de su equipo
    for gk, is_home in (('gk_home', True), ('gk_away', False)):
        sel = out['cls'] == gk
        if not sel.any():
            continue
        g = out.loc[sel, ['frame', 'x_m']].copy()
        low = _own_goal_low(g['frame'].values, np.full(len(g), is_home), home_attacks_high_x, f_2t)
        g['d'] = np.where(low, g['x_m'], field_length - g['x_m'])
        dup = g.duplicated('frame', keep=False)
        if dup.any():
            order = g[dup].sort_values(['frame', 'd'])
            losers = order[order.duplicated('frame', keep='first')].index
            out.loc[losers, 'cls'] = 'player_home' if is_home else 'player_away'
    if verbose:
        ch = (out['cls'] != out['cls_raw']).mean() * 100
        print(f'[repair] {ch:.1f} % de filas reetiquetadas')
    return out


def audit(df, label, home_attacks_high_x, field_length, f_2t):
    """Métricas de estabilidad (sin verdad de campo)."""
    t = df[df['cls'].isin(['player_home', 'player_away'])]
    g = t.groupby('gid')['cls']
    mixed = (g.nunique() > 1).sum()
    ntr = g.ngroups
    # cambios de etiqueta consecutivos dentro de un track
    d = df.sort_values(['gid', 'frame'])
    same = d['gid'].values[1:] == d['gid'].values[:-1]
    sw = (d['cls'].values[1:] != d['cls'].values[:-1]) & same
    flips_per_100 = sw.sum() / len(d) * 100
    res = {'label': label, 'tracks_team_mixed': int(mixed), 'tracks': int(ntr),
           'label_switches_per_100_rows': round(float(flips_per_100), 2)}
    fr_n = df['frame'].nunique()
    for gk, is_home in (('gk_home', True), ('gk_away', False)):
        s = df[df['cls'] == gk]
        low = _own_goal_low(s['frame'].values, np.full(len(s), is_home), home_attacks_high_x, f_2t)
        out_zone = ~np.where(low, s['x_m'] < GK_ZONE_M, s['x_m'] > field_length - GK_ZONE_M)
        res[f'{gk}_frames_pct'] = round(s['frame'].nunique() / fr_n * 100, 1)
        res[f'{gk}_out_zone_pct'] = round(float(out_zone.mean() * 100) if len(s) else 0, 1)
        res[f'{gk}_distinct_ids'] = int(s['gid'].nunique())
    return res
