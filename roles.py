"""
roles.py — quién es quién, enseñado con personas reales y no con nombres de color.

  candidates()  del vistazo rápido (setup/scan.npz) saca grupos para que la persona diga qué es cada uno:
                  porteros   por POSICIÓN (último hombre, aislado, dentro del área), por portería y antes/después del descanso
                  equipos    camisetas + pantalón vistos con el juego en marcha, con una propuesta de equipo 1 / equipo 2 / árbitro
  save()        lo elegido -> setup/roles.json (la ropa de esas personas, con la luz de cada momento del partido)
  classifier()  lo que usan tiempos, repaso de equipos y seguimiento en lugar de los nombres de color

Clases: 0 local, 1 visitante, 2 árbitro, 3 portero local, 4 portero visitante, 5 otros (técnicos, petos).
"""
import json
from pathlib import Path

import cv2
import numpy as np

import match_scan as ms
import match_track as mt
import pipeline_core as core

ROLE_ID = {'home': 0, 'away': 1, 'referee': 2, 'gk_home': 3, 'gk_away': 4, 'other': 5}
N_CROPS, CW, CH = 12, 60, 120


def features(kit, lab):
    """Los mismos rasgos que usa match_track.team_model."""
    return np.c_[np.sqrt(np.clip(kit, 0, None)), lab[:, :1] / 255, (lab[:, 1:] - 128) / 60].astype(np.float32)


def _halftime(people, t):
    """Instante que separa las partes: el centro del hueco más largo sin juego en la zona media del partido."""
    busy = np.flatnonzero(people >= 17)
    if len(busy) < 50:
        return float(np.median(t))
    a, b = t[busy[0]], t[busy[-1]]
    gaps = [(t[j] - t[i], (t[i] + t[j]) / 2) for i, j in zip(busy[:-1], busy[1:]) if a + .3 * (b - a) < (t[i] + t[j]) / 2 < a + .7 * (b - a)]
    return float(max(gaps)[1]) if gaps else float((a + b) / 2)


def propose(C, label, frame, keepers):
    """Propuesta para cada grupo de ropa ('team1', 'team2', 'referee' o '' = no sé). La luz cambia los colores, así que además del
    parecido se usa lo que no cambia: en cualquier tramo del partido hay tantos jugadores de un equipo como del otro."""
    k = len(C)
    edges = np.quantile(frame, np.linspace(0, 1, 13))
    win = np.clip(np.searchsorted(edges, frame, 'right') - 1, 0, 11)
    n_fr = np.maximum([len(np.unique(frame[win == w])) for w in range(12)], 1)
    cnt = np.array([np.bincount(win[label == g], minlength=12) for g in range(k)]) / n_fr     # personas por foto en cada tramo
    per = np.bincount(label, minlength=k) / max(1, len(np.unique(frame)))
    dist = np.linalg.norm(C[:, None] - C[None], axis=2)
    like_gk = np.array([min((np.linalg.norm(c - q) for q in keepers), default=9.) for c in C])
    big = np.argsort(-per)[:4]
    guess = [''] * k
    # árbitro: grupo pequeño, distinto de los jugadores y de los porteros; con otra luz puede ser un segundo grupo que no coincide en el tiempo
    small = [g for g in range(k) if g not in big and .15 <= per[g] and np.quantile(cnt[g], .9) <= 1.6 and (like_gk[g] > .45 or per[g] >= .45)]      # el portero casi no pisa el centro
    small.sort(key=lambda g: -dist[g, big].min() * min(per[g], 1.0))
    total = np.zeros(12)
    for g in small:
        if dist[g, big].min() > .55 and np.quantile(total + cnt[g], .9) <= 1.6 and (not total.any() or np.corrcoef(total, cnt[g])[0, 1] < -.2):
            guess[g] = 'referee'; total += cnt[g]
    players = [g for g in range(k) if not guess[g] and not (per[g] < 1.0 and like_gk[g] <= .45)]
    best = None
    w = per[players]
    for m in range(1, 2 ** (len(players) - 1)):
        side = np.array([(m >> i) & 1 for i in range(len(players))], bool)
        a, b_ = [np.array(players)[side == s] for s in (True, False)]
        balance = np.abs(cnt[a].sum(0) - cnt[b_].sum(0)).sum() / max(cnt[players].sum(), 1e-6)
        spread = sum((per[t] * np.linalg.norm(C[t] - np.average(C[t], axis=0, weights=per[t]), axis=1)).sum() for t in (a, b_)) / w.sum()
        score = balance + 1.2 * spread
        if best is None or score < best[0]:
            best = (score, a, b_)
    if best:
        a, b_ = sorted(best[1:], key=lambda t: -per[t].max())
        for g in a: guess[g] = 'team1'
        for g in b_: guess[g] = 'team2'
        for g in players:
            if per[g] < 1.2: guess[g] = ''          # grupos pequeños (técnicos, petos, mezclas): que lo diga la persona
    return guess, per


def candidates(cfg, od, seed=0):
    from sklearn.cluster import KMeans
    D, F, frames, L, W, z = ms._load(cfg, od)
    fps = cv2.VideoCapture(str(cfg['video_pan'])).get(cv2.CAP_PROP_FPS) or 29.97
    x, y, fr = F['xy'][:, 0], F['xy'][:, 1], F['frame']
    st, en = np.searchsorted(fr, frames, 'left'), np.searchsorted(fr, frames, 'right')
    people = en - st
    half = _halftime(people, frames / fps / 60)
    play = np.repeat(people >= 17, people)                       # filas vistas con el juego en marcha
    rng = np.random.default_rng(seed)

    keepers = [[], []]                                           # por portería: x bajo (izquierda) y x alto (derecha)
    for a, b in zip(st, en):
        if b - a < 14:
            continue
        i = np.arange(a, b)
        for side in (0, 1):
            d = x[i] if side == 0 else L - x[i]
            o = np.argsort(d)
            if d[o[0]] < 14 and abs(y[i[o[0]]] - W / 2) < 11 and d[o[1]] - d[o[0]] > 6:
                keepers[side].append(i[o[0]])

    X = features(F['kit'], F['lab'])
    groups = []

    def add(key, kind, rows, per=None, guess=''):
        t = fr[rows] / fps / 60
        groups.append({'key': key, 'kind': kind, 'guess': guess, 'per': per, 'rows': rows,
                       'minutes': [round(float(t.min()), 0), round(float(t.max()), 0)]})

    for half_no, in_half in ((1, fr / fps / 60 < half), (2, fr / fps / 60 >= half)):
        for side, name in ((0, 'left'), (1, 'right')):
            rows = np.array([k for k in keepers[side] if in_half[k]], int)
            if len(rows) < 8:
                continue
            c = X[rows, :30].mean(0)                             # fuera los que no visten como la mayoría (un defensa suelto)
            d = np.linalg.norm(X[rows, :30] - c, axis=1)
            add(f'gk_{name}_{half_no}', 'keeper', rows[d <= np.quantile(d, .75)])

    mid = np.flatnonzero(play & (x > 18) & (x < L - 18) & (y > 4) & (y < W - 4))
    if len(mid) < 200:
        mid = np.flatnonzero((x > 18) & (x < L - 18) & (y > 4) & (y < W - 4))
    km = KMeans(8, n_init=4, random_state=seed).fit(X[mid, :30])
    C = km.cluster_centers_
    gk = [X[g['rows'], :30].mean(0) for g in groups]
    guess, per = propose(C, km.labels_, fr[mid], gk)
    order = {'team1': 0, 'team2': 1, 'referee': 2}
    for g in sorted(range(8), key=lambda g: (order.get(guess[g], 3), -per[g])):
        rows = mid[km.labels_ == g]
        if len(rows) < 30:
            continue
        d = np.linalg.norm(X[rows, :30] - C[g], axis=1)
        add(f'kit_{g}', 'player', rows[d <= np.quantile(d, .7)], round(float(per[g]), 1), guess[g])

    # recortes grandes, repartidos en el tiempo para que se vea cómo cambia la luz
    want = {}
    for k, gr in enumerate(groups):
        rows = gr['rows']
        order = rows[np.argsort(fr[rows])]
        pick = [rng.choice(s) for s in np.array_split(order, min(N_CROPS, len(order)))]
        for j, r in enumerate(pick):
            src = int(F['src'][r])
            want.setdefault(int(z['p_frame'][src]), []).append((k, j, src))
    sheet = [np.full((CH, CW * N_CROPS, 3), 30, np.uint8) for _ in groups]
    cap = cv2.VideoCapture(str(cfg['video_pan']))
    boxes, cams = z['p_box'], z['p_cam']
    for n, (f, items) in enumerate(sorted(want.items())):
        if n % 10 == 0:
            print(f'[proc] sacando recortes de jugadores: {100 * n / len(want):.0f} %', flush=True)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        if not ok:
            continue
        h = im.shape[0] // 2
        halves = {}
        for k, j, src in items:
            c = int(cams[src])
            if c not in halves:
                halves[c] = core.preprocess_half(im[:h] if c == 0 else im[h:], 'left' if c == 0 else 'right')
            q = boxes[src]
            cx, cy, hh = (q[0] + q[2]) / 2, (q[1] + q[3]) / 2, max(q[3] - q[1], 20) * .62
            p = halves[c][max(0, int(cy - hh)):int(cy + hh), max(0, int(cx - hh / 2)):int(cx + hh / 2)]
            if p.size:
                sheet[k][:, j * CW:(j + 1) * CW] = cv2.resize(p, (CW, CH), interpolation=cv2.INTER_CUBIC)
    sd = od / 'setup'
    cv2.imwrite(str(sd / 'roles.png'), np.vstack(sheet))
    out = {'halftime_min': round(half, 1), 'groups': []}
    for gr in groups:
        rows = gr.pop('rows')
        keep = rng.permutation(rows)[:600]
        med = F['kit'][rows][:, :15].mean(0)
        out['groups'].append({**gr, 'n': int(len(rows)), 'color': ms._name(med), 'src': [int(s) for s in F['src'][keep]]})
    json.dump(out, open(sd / 'roles_cand.json', 'w', encoding='utf-8'))
    print(f'[roles] {len(out["groups"])} grupos (descanso hacia el min {half:.0f}) -> setup/roles.png', flush=True)
    return out


def save(od, choice):
    """choice: {clave de grupo: rol}. -> (kits por nombre de color para informes y clips, el local ataca hacia x alto | None)"""
    sd = od / 'setup'
    cand = json.load(open(sd / 'roles_cand.json', encoding='utf-8'))
    z = np.load(sd / 'scan.npz')
    src, lab, kits, votes = [], [], {}, []
    for g in cand['groups']:
        role = choice.get(g['key'])
        if not role:
            continue
        src += g['src']; lab += [ROLE_ID[role]] * len(g['src'])
        if role != 'other':
            kits.setdefault(role, {}); kits[role][g['color']] = kits[role].get(g['color'], 0) + g['n']
        if g['kind'] == 'keeper' and role in ('gk_home', 'gk_away'):
            _, side, half = g['key'].split('_')
            # el local ataca hacia x alto en la 1.ª parte si su portero está a la izquierda en la 1.ª (o a la derecha en la 2.ª)
            votes.append((role == 'gk_home') == ((side == 'left') == (half == '1')))
    src = np.array(src, int)
    json.dump({'src': src.tolist(), 'cls': lab, 'choice': choice}, open(sd / 'roles.json', 'w', encoding='utf-8'))
    np.savez_compressed(sd / 'roles.npz', X=features(z['p_kit'][src].astype(np.float32), z['p_lab'][src]), y=np.array(lab, np.int8))
    top = {r: max(c, key=c.get) for r, c in kits.items()}
    high = None if not votes or sum(votes) * 2 == len(votes) else sum(votes) * 2 > len(votes)
    return top, high


def classifier(od):
    """Regresión logística sobre lo que la persona ha señalado, o None si no se ha usado este paso."""
    p = Path(od) / 'setup' / 'roles.npz'
    if not p.exists():
        return None
    from sklearn.linear_model import LogisticRegression
    z = np.load(p)
    if not {0, 1} <= set(z['y'].tolist()):
        return None
    return LogisticRegression(C=3.0, max_iter=500, class_weight='balanced').fit(z['X'], z['y'])


def proba(clf, kit, lab):
    """(n, 6) probabilidad de cada clase; las que no se señalaron quedan a 0."""
    out = np.zeros((len(kit), 6), np.float32)
    if len(kit):
        out[:, clf.classes_.astype(int)] = clf.predict_proba(features(kit, lab))
    return out
