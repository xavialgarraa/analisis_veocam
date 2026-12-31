"""
match_scan.py — lo que se deduce del vistazo rápido (setup/scan.npz, ~1 fotograma cada 2 s de TODO el vídeo).

  kits_board()   qué colores de camiseta hay en el campo -> setup/kits.png + propuesta para `kits:` del YAML
  find_halves()  saques y finales de cada parte -> setup/times_auto.json + setup/times_auto.png

Saque inicial = muchos jugadores dentro y CADA EQUIPO EN SU CAMPO (en el calentamiento y en el juego están mezclados).
"""
import json

import cv2
import numpy as np

import camera_motion
import match_track as mt

NAMES = [(k, v) for k, v in mt.COLOR_BINS.items() if k not in ('granate', 'azul_marino', 'morado', 'amarillo_neon')]


def _load(cfg, od, margin=0.7):
    HS = camera_motion.Homographies(cfg['homography_a'], cfg['homography_b'])
    L, W = float(cfg['field']['length']), float(cfg['field']['width'])
    p = od / 'setup' / 'scan.npz'
    D, _, frames = mt.load_part(p, HS, L, W, conf_min=.40, margin=margin)
    return D, mt.fuse(D, frames), frames, L, W, np.load(p)


def _name(shirt):
    """nombre del color dominante de una firma de camiseta (15 casillas)"""
    best = max(NAMES, key=lambda kv: shirt[kv[1]].sum() / len(kv[1]) ** .5)
    return best[0]


def kits_board(cfg, od, k=7, seed=0):
    """Agrupa las camisetas vistas dentro del campo. Los dos grupos grandes son los equipos; cuál es el local lo dice la persona."""
    from sklearn.cluster import KMeans
    D, F, frames, L, W, z = _load(cfg, od, margin=0)
    inn = (F['xy'][:, 1] > 2) & (F['xy'][:, 1] < W - 2)
    X = np.sqrt(np.clip(F['kit'][inn][:, :15], 0, None))
    km = KMeans(k, n_init=4, random_state=seed).fit(X)
    src = F['src'][inn]
    pos = {int(i): j for j, i in enumerate(z['t_idx'])}; thumb = z['thumb']
    rows, out = [], []
    rng = np.random.default_rng(seed)
    for c in np.argsort(-np.bincount(km.labels_, minlength=k)):
        m = np.flatnonzero(km.labels_ == c)
        sh = F['kit'][inn][m][:, :15].mean(0)
        nm = _name(sh); pct = 100 * len(m) / len(X)
        out.append({'color': nm, 'pct': round(pct, 1)})
        near = m[np.argsort(km.transform(X[m])[:, c])[:max(200, len(m) // 2)]]
        th = [thumb[pos[int(src[i])]] for i in rng.permutation(near)[:26] if int(src[i]) in pos]
        th = [cv2.resize(t, (40, 80), interpolation=cv2.INTER_CUBIC) for t in th] + [np.zeros((80, 40, 3), np.uint8)] * (26 - len(th))
        lab = np.full((80, 190, 3), 30, np.uint8)
        cv2.putText(lab, nm, (8, 34), 0, .7, (255, 255, 255), 2, cv2.LINE_AA); cv2.putText(lab, f'{pct:.0f} %', (8, 64), 0, .6, (180, 180, 180), 1, cv2.LINE_AA)
        rows.append(np.hstack([lab] + th))
    cv2.imwrite(str(od / 'setup' / 'kits.png'), np.vstack(rows))
    json.dump(out, open(od / 'setup' / 'kits.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print('[kits] colores en el campo:', ', '.join(f'{o["color"]} {o["pct"]:.0f} %' for o in out), '-> mira setup/kits.png')
    return out


def _runs(on, t, gap):
    r = []
    for i in np.flatnonzero(on):
        if r and t[i] - t[r[-1][1]] <= gap: r[-1][1] = i
        else: r.append([i, i])
    return r


def _teams(F, bins, iters=5, seed=0):
    """0 local, 1 visitante, 2 otros, -1 dudoso. Semillas por nombre de color; luego se autoentrena con camiseta, pantalón y brillo,
    de modo que aprende cómo se ve cada equipo también con focos, sol o sombra."""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    k = F['kit']; sh = k[:, :15] / np.maximum(k[:, :15].sum(1, keepdims=True), 1e-6)
    m = np.stack([sh[:, bins[c]].sum(1) if c in bins else np.zeros(len(sh)) for c in (0, 1, 2)], 1)
    o = np.sort(m, 1)
    lab = np.where((o[:, 2] > .55) & (o[:, 2] - o[:, 1] > .3), m.argmax(1), -1)
    X = np.c_[np.sqrt(np.clip(k, 0, None)), F['lab'][:, :1] / 255, (F['lab'][:, 1:] - 128) / 60]
    for it in range(iters):
        idx = [rng.choice(r, min(len(r), 5000), replace=False) for r in (np.flatnonzero(lab == c) for c in (0, 1, 2)) if len(r) >= 60]
        if len(idx) < 2: break
        idx = np.concatenate(idx)
        clf = LogisticRegression(C=1.0, max_iter=300, class_weight='balanced').fit(X[idx], lab[idx])
        p = clf.predict_proba(X)
        lab = np.where(p.max(1) > (.8 if it < iters - 1 else .6), clf.classes_[p.argmax(1)], -1)
    return lab


def team_board(path, rows, n=26):
    """Lámina de recortes: una fila por (texto, subtítulo, recortes). Sirve para ver de un vistazo si alguien está en el equipo equivocado."""
    img = []
    for name, sub, th in rows:
        th = [cv2.resize(t, (40, 80), interpolation=cv2.INTER_CUBIC) for t in list(th)[:n]]
        th += [np.zeros((80, 40, 3), np.uint8)] * (n - len(th))
        lab = np.full((80, 250, 3), 30, np.uint8)
        cv2.putText(lab, name, (8, 34), 0, .62, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(lab, sub, (8, 62), 0, .5, (180, 180, 180), 1, cv2.LINE_AA)
        img.append(np.hstack([lab] + th))
    cv2.imwrite(str(path), np.vstack(img))


def check_teams(cfg, od, halves, fps, seed=0):
    """ANTES de detectar: a quién mete cada color de `kits:` en cada equipo, por partes (con sol y con focos no se ve igual)."""
    D, F, frames, L, W, z = _load(cfg, od, margin=0)
    thumb = z['thumb']; pos = {int(i): j for j, i in enumerate(z['t_idx'])}; rng = np.random.default_rng(seed)
    inn = (F['xy'][:, 1] > 2) & (F['xy'][:, 1] < W - 2) & (F['xy'][:, 0] > 18) & (F['xy'][:, 0] < L - 18)      # sin porteros ni banquillos
    rows, avisos = [], []
    # mismo modelo que `track`, con cada detección por separado
    part = np.full(len(F['frame']), -1)
    for h, (a, b) in enumerate((halves['t1'], halves['t2'])):
        part[inn & (F['frame'] >= a * 60 * fps) & (F['frame'] <= b * 60 * fps)] = h
    k = np.flatnonzero(part >= 0); G = {q: v[k] for q, v in F.items()}; G['part'] = part[k]
    import roles
    seeds = roles.classifier(od)
    prior = None if seeds is None else roles.proba(seeds, G['kit'], G['lab'])
    if prior is not None: prior[:, 3:5] = 0                      # aquí no hay porteros (se ha recortado a x 18..L-18)
    logp, inf, _ = mt.team_model(G, np.arange(len(k)), {c: b for c, b in mt.parse_kits(cfg['kits']).items() if c < 3}, L, W, verbose=False, min_n=1, prior=prior)
    srt = np.sort(logp, 1); lab = np.full(len(part), -1); lab[k] = np.where(srt[:, -1] - srt[:, -2] > .4, logp.argmax(1), -1)
    for h, (a, b) in enumerate((halves["t1"], halves["t2"])):
        a, b = a * 60 * fps, b * 60 * fps; nf = max(1, ((frames >= a) & (frames <= b)).sum())
        m = inn & (F['frame'] >= a) & (F['frame'] <= b); tot = max(1, m.sum())
        for c, (k, nm) in enumerate((('home', 'local'), ('away', 'visitante'), ('referee', 'arbitro'))):
            i = np.flatnonzero(m & (lab == c)); pf = len(i) / nf
            rows.append((f'{h+1}T {nm}', f'{pf:.1f} por foto', [thumb[pos[int(s)]] for s in F['src'][rng.permutation(i)[:26]] if int(s) in pos]))
            if c < 2 and len(i) / tot < .3: avisos.append(f'{h+1}.ª parte: pocos jugadores con el color `{k}` ({pf:.1f} por foto)')
            if c == 2 and pf > 2.6: avisos.append(f'{h+1}.ª parte: el color del árbitro se lleva a jugadores ({pf:.1f} por foto)')
            if c == 2 and 'referee' in cfg['kits'] and pf < .3: avisos.append(f'{h+1}.ª parte: casi no se reconoce al árbitro ({pf:.2f} por foto)')
        i = np.flatnonzero(m & (lab < 0))
        rows.append((f'{h+1}T dudosos', f'{100*len(i)/tot:.0f} %', [thumb[pos[int(s)]] for s in F['src'][rng.permutation(i)[:26]] if int(s) in pos]))
        if len(i) / tot > .25: avisos.append(f'{h+1}.ª parte: {100*len(i)/tot:.0f} % de camisetas dudosas')
    for t, b in inf['ajuste_composicion'].items():                 # el modelo cuadra 10+10: si ha tenido que forzarlo mucho, los colores no son esos
        if max(abs(b[0]), abs(b[1])) > 1.5: avisos.append(f'{t}: para que salgan 10 por equipo hay que forzar los colores; probablemente alguno está mal')
    team_board(od / 'setup' / 'equipos.png', rows)
    print('[equipos] ' + ' | '.join(f'{r[0]}: {r[1]}' for r in rows) + '  -> mira setup/equipos.png')
    for t in avisos:
        print('[AVISO]', t + '. Añade a `kits:` el color con el que se le ve en esa parte (con focos, turquesa -> verde, blanco -> amarillo)')
    return avisos


def _border_frames(cfg, od, halves):
    """setup/times_frames.jpg: cada fila es una frontera (12 s antes, en el momento, 12 s después)."""
    v = cfg.get('video_std') or cfg['video_pan']
    cap = cv2.VideoCapture(v); f = cap.get(cv2.CAP_PROP_FPS) or 29.97; rows = []
    for lab, m in (('saque 1T', halves['t1'][0]), ('final 1T', halves['t1'][1]), ('saque 2T', halves['t2'][0]), ('final 2T', halves['t2'][1])):
        r = []
        for d in (-.2, 0, .2):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(max(0, m + d) * 60 * f)); ok, im = cap.read()
            im = cv2.resize(im, (640, 360)) if ok else np.zeros((360, 640, 3), np.uint8)
            cv2.putText(im, f'{lab}  {m + d:.2f}', (8, 30), 0, .9, (0, 255, 255), 2, cv2.LINE_AA); r.append(im)
        rows.append(np.hstack(r))
    cap.release(); cv2.imwrite(str(od / 'setup' / 'times_frames.jpg'), np.vstack(rows))


def find_halves(cfg, od, fps, half_min=45.0):
    D, F, frames, L, W, _ = _load(cfg, od)
    t = frames / fps / 60
    bins = mt.parse_kits(cfg.get('kits'))
    import roles
    seeds = roles.classifier(od)
    if seeds is None:
        team = _teams(F, bins)
    else:                                                        # 0 local, 1 visitante, 2 otros, -1 dudoso
        P = roles.proba(seeds, F['kit'], F['lab']); best = P.argmax(1)
        team = np.where(P.max(1) > .6, np.where(best <= 1, best, 2), -1)
    st, en = np.searchsorted(F['frame'], frames, 'left'), np.searchsorted(F['frame'], frames, 'right')
    n = np.zeros(len(frames)); own = np.zeros(len(frames)); wide = np.zeros(len(frames)); sgn = np.zeros(len(frames))
    for i, (u, v) in enumerate(zip(st, en)):
        x, y, c = F['xy'][u:v, 0], F['xy'][u:v, 1], team[u:v]
        n[i] = v - u
        nh, na = (c == 0).sum(), (c == 1).sum()
        # desplegados a lo ancho: descarta la fila del saludo y los corros
        if nh >= 5 and na >= 5:
            wide[i] = min(np.ptp(np.percentile(y[c == q], [10, 90])) for q in (0, 1)) / W
            # fracción de jugadores en su propio campo, en el mejor de los dos sentidos (tolerancia 1,5 m)
            r = ((x[c == 0] < L / 2 + 1.5).sum() + (x[c == 1] > L / 2 - 1.5).sum()) / (nh + na)
            l = ((x[c == 0] > L / 2 - 1.5).sum() + (x[c == 1] < L / 2 + 1.5).sum()) / (nh + na)
            own[i] = max(r, l); sgn[i] = 1 if r > l else -1        # +1: el local defiende x bajo = ataca hacia x alto
    med = lambda v, w: np.array([np.median(v[max(0, i - w):i + w + 1]) for i in range(len(v))])
    dt = np.median(np.diff(t)); w = max(1, int(round(.25 / dt)))
    busy = med(n, w) >= 17
    runs = [r for r in _runs(busy, t, 2.0) if t[r[1]] - t[r[0]] >= 20]
    res = {'halves': None, 'avisos': [], 'tramos_min': [[round(t[a], 2), round(t[b], 2)] for a, b in runs]}
    # saques: cada equipo en su campo durante >= 3 muestras y con casi todos dentro
    # (medido en 4 partidos: 0,90-1,00 hasta el instante del saque, <0,80 dos segundos después)
    ko = (med(own, 1) >= .88) & (own >= .80) & (med(n, 2) >= 16) & (med(wide, 2) >= .27)
    groups = [g for g in _runs(ko, t, .15) if g[1] - g[0] >= 3]
    kick = [(t[g[1]], int(np.sign(sgn[g[0]:g[1] + 1].sum())), g[1] - g[0] + 1) for g in groups]
    # dos formaciones seguidas en el mismo sentido (saque retrasado o repetido): vale la última
    kick = [k_ for i, k_ in enumerate(kick) if not any(o[1] == k_[1] and 0 < o[0] - k_[0] <= 2.5 for o in kick[i + 1:])]
    res['formaciones_de_saque_min'] = [[round(float(x[0]), 2), x[1], int(x[2])] for x in kick]
    best = None
    end_all = t[-1]
    for i, (t1, s1, m1) in enumerate(kick):
        for (t2, s2, m2) in kick[i + 1:]:
            if s2 != -s1 or not 45 + 7 <= t2 - t1 <= 80:            # cambian de campo tras el descanso
                continue
            # tras el saque se juega: ocupación alta ~45 min; y antes del 2.º saque hay un descanso con el campo vacío
            p1 = busy[(t >= t1) & (t <= t1 + half_min)].mean(); p2 = busy[(t >= t2) & (t <= min(t2 + half_min, end_all))].mean()
            rest = (~busy[(t > t1 + half_min - 1) & (t < t2)]).mean() if t2 - t1 > half_min else 0
            q = p1 + p2 + rest + .02 * min(m1, 10) + .02 * min(m2, 10)
            if best is None or q > best[0]: best = (q, t1, t2, s1, p1, p2, rest)
    if best:
        _, t1, t2, s1, p1, p2, rest = best
        lim = t2 - 3
        def end(ts, stop):
            i = np.flatnonzero((t >= ts + half_min - 1) & (t <= min(stop, ts + half_min + 14)))
            off = [j for j in i if not busy[j:j + max(2, int(1.0 / dt))].any()]
            raw = float(t[off[0]]) if off else float(t[i[-1]] if len(i) else t[-1])
            # tras el pitido entra gente al césped (suplentes, técnicos): bastantes más personas de lo normal en esa parte
            base = np.median(n[(t >= ts) & (t <= ts + half_min)]); nm = med(n, 2)
            m = [j for j in np.flatnonzero((t >= ts + half_min) & (t <= raw)) if (nm[j:j + 4] >= base + 4).all()]
            for j in m:                                        # una lesión también mete gente: solo vale si después no se vuelve a jugar
                if (nm[(t >= t[j]) & (t <= raw)] >= base + 3).mean() >= .6:
                    return float(t[j])
            return raw
        e1, e2 = end(t1, lim), end(t2, 1e9)
        res['halves'] = {'t1': [round(t1, 2), round(e1, 2)], 't2': [round(t2, 2), round(e2, 2)]}
        res['home_attacks_high_x'] = bool(s1 > 0)
        res['calidad'] = {'ocupacion_1T': round(float(p1), 2), 'ocupacion_2T': round(float(p2), 2), 'campo_vacio_descanso': round(float(rest), 2)}
        if min(p1, p2) < .8: res['avisos'].append('ocupación baja en alguna parte: revisa times_auto.png')
        if rest < .3: res['avisos'].append('no se ve claro el descanso: revisa times_auto.png')
    else:
        res['avisos'].append('no se han encontrado dos saques coherentes: escribe `halves:` a mano en el YAML')
    json.dump(res, open(od / 'setup' / 'times_auto.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 14})                       # legible al encajarla en una página
    fig, ax = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True)
    ax[0].plot(t, med(n, w), lw=1); ax[0].axhline(17, ls='--', c='gray', lw=.8); ax[0].set_ylabel('personas\nen el campo')
    ax[1].plot(t, med(own, 1), lw=.8); ax[1].axhline(.88, ls='--', c='gray', lw=.8); ax[1].set_ylabel('fracción\nen su campo'); ax[1].set_xlabel('minuto de vídeo')
    if res['halves']:
        for u, v in res['halves'].values():
            for x in ax: x.axvspan(u, v, alpha=.15, color='green')
    fig.tight_layout(); fig.savefig(od / 'setup' / 'times_auto.png', dpi=140); plt.close(fig)
    plt.rcdefaults()
    if res['halves']:
        _border_frames(cfg, od, res['halves'])
    print('[tiempos]', json.dumps({k: v for k, v in res.items() if k not in ('formaciones_de_saque_min', 'tramos_min')}, ensure_ascii=False))
    return res
