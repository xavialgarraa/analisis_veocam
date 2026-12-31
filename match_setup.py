"""
match_setup.py — comprobaciones previas a gastar horas de GPU en un partido.

  check : proyecta el campo (homografía) sobre frames reales, detecta jugadores, los clasifica con
          los prototipos y los dibuja en vista cenital. Responde a: ¿la calibración y los colores
          son correctos?  ->  outputs/<name>/setup/check.png + check_stats.json
  times : muestrea el vídeo cada N s, cuenta jugadores dentro del campo y propone los intervalos de
          juego (1T/2T). Genera la curva de actividad y miniaturas del vídeo estándar en cada
          frontera para confirmarlos visualmente  ->  outputs/<name>/setup/times.png + times.json
"""
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pickle
import torch

import pipeline_core as core
import match_figures as mf


def _abs(cfg_path, root):
    p = Path(cfg_path)
    return str(p if p.is_absolute() else root / p)


def _setup(cfg, root):
    from ultralytics import YOLO
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev == 'cuda' and cfg['processing'].get('gpu_preprocess', True):
        import fast_preprocess
        fast_preprocess.install(core, dev)
    Ha = np.load(_abs(cfg['homography_a'], root))
    Hb = np.load(_abs(cfg['homography_b'], root))
    pd_ = pickle.load(open(_abs(cfg['prototypes_day'], root), 'rb'))
    pn_ = pickle.load(open(_abs(cfg['prototypes_night'], root), 'rb')) if cfg.get('prototypes_night') else pd_
    model = YOLO(_abs(cfg['models']['players'], root))
    cap = cv2.VideoCapture(_abs(cfg['video_pan'], root))
    return dev, Ha, Hb, pd_, pn_, model, cap


def validate_prototypes(protos: dict, name='prototipos'):
    """Avisos sobre prototipos de color que darán mala clasificación. Devuelve lista de textos."""
    w = []
    need = ['player_home', 'player_away']
    for c in need:
        if c not in protos:
            w.append(f'{name}: falta {c} (imprescindible)')
    for c in ('gk_home', 'gk_away', 'referee'):
        if c not in protos:
            w.append(f'{name}: falta {c} -> sus detecciones se mezclarán con jugadores / quedarán unknown')
    for c, p in protos.items():
        md = p.get('max_dist')
        if md is not None and md > 0.5:
            w.append(f'{name}: {c} tiene max_dist={md:.2f} (>0,5): umbral tan laxo que casi todo encaja; '
                     'suele indicar clústeres mezclados -> regenerar')
        if 'hue_sig' not in p:
            w.append(f'{name}: {c} sin hue_sig (formato antiguo v1/v2: peor clasificación)')
    if 'player_home' in protos and 'player_away' in protos and 'hue_sig' in protos['player_home'] \
            and 'hue_sig' in protos['player_away']:
        d = core.hue_sig_distance(np.asarray(protos['player_home']['hue_sig'], np.float32),
                                  np.asarray(protos['player_away']['hue_sig'], np.float32))
        if d < 0.25:
            w.append(f'{name}: local y visitante muy parecidos (distancia {d:.2f} < 0,25): clasificación poco fiable')
    # pares confundibles (misma métrica que el clasificador). Cualquier par < 0,25 NO se separa por color.
    import itertools
    ks = [k for k, v in protos.items() if isinstance(v, dict) and 'hue_sig' in v and k != 'skip']
    for a, b in itertools.combinations(ks, 2):
        d = core.hue_sig_distance(np.asarray(protos[a]['hue_sig'], np.float32), np.asarray(protos[b]['hue_sig'], np.float32))
        if d < 0.25 and {a, b} != {'player_home', 'player_away'}:
            gk = [x for x in (a, b) if x.startswith('gk')]
            how = ('el portero se decide por POSICIÓN (team_repair), el color solo confirma' if gk else
                   'no se pueden separar por color; revisa la galería (¿clúster mezclado?)')
            w.append(f'{name}: {a} y {b} casi iguales (distancia {d:.2f} < 0,25) -> {how}')
        if protos[a].get('max_dist_metric') is None and a in ks:
            pass
    old_scale = [k for k in ks if protos[k].get('max_dist') is not None and not protos[k].get('max_dist_metric')]
    if old_scale:
        w.append(f'{name}: max_dist en escala antigua (norma euclídea) en {old_scale}: regenerar con generar_prototipos_v3.py '
                 'actual para que el umbral use la misma métrica que el clasificador')
    return w


def validate_inputs(cfg, root, strict=True):
    """Comprueba que existen todos los ficheros del YAML antes de gastar horas de GPU."""
    keys = ['video_pan', 'homography_a', 'homography_b', 'prototypes_day']
    keys += [k for k in ('prototypes_night',) if cfg.get(k)]
    miss = [f'{k}: {cfg[k]}' for k in keys if not Path(_abs(cfg[k], root)).exists()]
    for k in ('players', 'ball'):
        p = cfg['models'].get(k)
        if p and not Path(_abs(p, root)).exists():
            miss.append(f'models.{k}: {p}')
    if cfg.get('video_std') and not Path(_abs(cfg['video_std'], root)).exists():
        print(f'[aviso] video_std no existe ({cfg["video_std"]}): los clips saldrán en estilo "tactical"')
    if miss and strict:
        raise SystemExit('[error] faltan ficheros:\n  ' + '\n  '.join(miss))
    return miss


def _field_lines(L, A):
    """Polilíneas del campo en metros."""
    ln = [np.array([[0, 0], [L, 0], [L, A], [0, A], [0, 0]], float),
          np.array([[L / 2, 0], [L / 2, A]], float)]
    t = np.linspace(0, 2 * np.pi, 60)
    ln.append(np.stack([L / 2 + 9.15 * np.cos(t), A / 2 + 9.15 * np.sin(t)], 1))
    for x0, d in ((0, 1), (L, -1)):
        ln.append(np.array([[x0, A / 2 - 20.16], [x0 + d * 16.5, A / 2 - 20.16], [x0 + d * 16.5, A / 2 + 20.16],
                            [x0, A / 2 + 20.16]], float))
        ln.append(np.array([[x0, A / 2 - 9.16], [x0 + d * 5.5, A / 2 - 9.16], [x0 + d * 5.5, A / 2 + 9.16],
                            [x0, A / 2 + 9.16]], float))
    return ln


def _overlay(img, H, L, A, col=(0, 255, 0)):
    Hi = np.linalg.inv(H)
    out = img.copy()
    for pl in _field_lines(L, A):
        pts = cv2.perspectiveTransform(pl.reshape(-1, 1, 2).astype(np.float32), Hi).reshape(-1, 2)
        cv2.polylines(out, [pts.astype(np.int32)], False, col, 3, cv2.LINE_AA)
    return out


def _read(cap, frame):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
    ok, f = cap.read()
    return f if ok else None


def run_check(cfg, root, od: Path, minutes=None, n=4):
    L, A = cfg['field']['length'], cfg['field']['width']
    validate_inputs(cfg, root)
    dev, Ha, Hb, pd_, pn_, model, cap = _setup(cfg, root)
    fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    warns = validate_prototypes(pd_, 'prototypes_day')
    if cfg.get('prototypes_night'):
        warns += validate_prototypes(pn_, 'prototypes_night')
    for w_ in warns:
        print(f'[AVISO prototipos] {w_}')
    if not minutes:
        h = cfg.get('halves')
        if h:
            a, b = h['t1']; c, d = h['t2']
            minutes = [a + (b - a) * .2, a + (b - a) * .7, c + (d - c) * .3, c + (d - c) * .8]
        else:
            minutes = list(np.linspace(0.25, 0.7, n) * total / fps / 60)
    conf, imgsz = cfg['processing']['conf_thresh'], cfg['processing']['imgsz']
    hc, ac = mf.HOME_C, mf.AWAY_C
    cls_col = {'player_home': (60, 60, 255), 'player_away': (255, 160, 40), 'gk_home': (0, 255, 255),
               'gk_away': (0, 140, 255), 'referee': (0, 215, 255), 'unknown': (160, 160, 160)}
    rows, stats = [], []
    for m in minutes:
        f = _read(cap, round(m * 60 * fps))
        if f is None:
            continue
        hh = f.shape[0] // 2
        bthr = cfg.get('bright_thresh', core.BRIGHT_THRESH)
        protos = core.select_protos(f, pd_, pn_, bthr)
        bright = core.frame_brightness(f)
        imgs, pts = [], []
        counts = {'dets': 0, 'in_field': 0}
        cl = {}
        for cam, half, H in (('left', f[:hh], Ha), ('right', f[hh:], Hb)):
            pre = core.preprocess_half(half, cam)
            gh = core.get_grass_hue(pre) or 55.0
            r = model.predict(pre, conf=conf, verbose=False, imgsz=imgsz, device=dev, half=dev == 'cuda')[0]
            vis = _overlay(pre, H, L, A)
            for b in r.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = [int(v) for v in b]
                crop = pre[max(0, y1):y2, max(0, x1):x2]
                if crop.size == 0:
                    continue
                c = core.classify_player_v3(crop, protos, grass_hue=gh, mask=None)[0] if any(
                    'hue_sig' in p for p in protos.values()) else core.classify_player(core.get_torso_crop(crop), protos, gh)[0]
                xm, ym = core.pixel_to_field((x1 + x2) / 2, y2, H)
                inside = -1 <= xm <= L + 1 and -1 <= ym <= A + 1
                counts['dets'] += 1
                counts['in_field'] += int(inside)
                cl[c] = cl.get(c, 0) + int(inside)
                cv2.rectangle(vis, (x1, y1), (x2, y2), cls_col.get(c, (160, 160, 160)), 3 if inside else 1)
                if inside:
                    pts.append((xm, ym, c))
            imgs.append(cv2.resize(vis, None, fx=.5, fy=.5))
        stats.append({'minute': round(m, 2), **counts, 'classes_in_field': cl,
                      'brightness': round(bright, 1), 'protos_used': 'day' if bright > bthr else 'night',
                      'pts': [(round(float(x), 1), round(float(y), 1), c) for x, y, c in pts],
                      'in_field_pct': round(100 * counts['in_field'] / max(counts['dets'], 1), 1),
                      'unknown_pct': round(100 * cl.get('unknown', 0) / max(counts['in_field'], 1), 1)})
        rows.append((m, imgs, pts))
    if not rows:
        raise SystemExit('[check] no se pudo leer ningún frame')
    fig = plt.figure(figsize=(21, 4.6 * len(rows)))
    fig.patch.set_facecolor(mf.BG)
    gs = fig.add_gridspec(len(rows), 3, width_ratios=[1, 1, 0.9], wspace=.04, hspace=.12)
    cmap = {'player_home': hc, 'player_away': ac, 'gk_home': '#ffee00', 'gk_away': '#ff8c00',
            'referee': '#00e0ff', 'unknown': '#999999'}
    for i, (m, imgs, pts) in enumerate(rows):
        for j in range(2):
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(cv2.cvtColor(imgs[j], cv2.COLOR_BGR2RGB))
            ax.axis('off')
            if j == 0:
                ax.set_title(f'min {m:.1f} — cámara A (arriba)    {stats[i]["in_field_pct"]}% dets dentro del campo',
                             color='white', loc='left', fontsize=11)
            else:
                ax.set_title('cámara B (abajo)', color='white', loc='left', fontsize=11)
        ax = fig.add_subplot(gs[i, 2])
        mf.pitch(ax, L, A)
        for x, y, c in pts:
            ax.scatter(x, y, s=70, color=cmap.get(c, '#999'), edgecolors='white', lw=.8, zorder=5)
    fig.suptitle(f'Comprobación de calibración y colores — {cfg["name"]}  (verde = campo proyectado; '
                 f'rojo=local · naranja/azul=visitante · amarillo/cian=portero/árbitro · gris=unknown)',
                 color='white', fontsize=12, y=.995)
    sd = od / 'setup'
    sd.mkdir(exist_ok=True)
    fig.savefig(sd / 'check.png', dpi=70, bbox_inches='tight', facecolor=mf.BG)
    plt.close(fig)
    for s in stats:
        print(f'[check] min {s["minute"]:6.1f}: {s["dets"]:3d} dets, {s["in_field_pct"]:5.1f}% en campo, '
              f'unknown {s["unknown_pct"]:5.1f}%, brillo {s["brightness"]:5.1f} ({s["protos_used"]})  '
              f'{s["classes_in_field"]}')
    # --- veredicto automático de calibración ---------------------------------------------------
    tot = sum(s['dets'] for s in stats)
    inf = 100 * sum(s['in_field'] for s in stats) / max(tot, 1)
    allp = [(x, y) for s in stats for x, y, _ in s['pts']]
    sx = float(np.std([p[0] for p in allp])) if len(allp) > 5 else 0.0
    sy = float(np.std([p[1] for p in allp])) if len(allp) > 5 else 0.0
    verdict = []
    if inf < 85:
        verdict.append(f'solo {inf:.0f}% de detecciones dentro del campo (<85%): homografía o medidas del campo dudosas')
    if sx < 14:
        verdict.append(f'jugadores poco dispersos en x (σ={sx:.1f} m < 14 m): suele indicar homografía incorrecta')
    unk = 100 * sum(s['classes_in_field'].get('unknown', 0) for s in stats) / max(sum(s['in_field'] for s in stats), 1)
    if unk > 10:
        verdict.append(f'{unk:.0f}% de unknown: prototipos de color insuficientes')
    # equilibrio de equipos (en una foto con ~11 por equipo)
    nh = sum(s['classes_in_field'].get('player_home', 0) for s in stats)
    na = sum(s['classes_in_field'].get('player_away', 0) for s in stats)
    if nh and na and max(nh, na) / min(nh, na) > 1.6:
        verdict.append(f'equipos descompensados ({nh} local vs {na} visitante): revisar prototipos')
    if cfg.get('prototypes_night') is None and any(s['protos_used'] == 'night' for s in stats):
        verdict.append('algunas muestras son "noche" (brillo bajo) pero no hay prototypes_night: se usarán los de día')
    # dirección de ataque sugerida a partir de los porteros (solo muestras de la 1.ª parte)
    direction = None
    h = cfg.get('halves')
    if h:
        t1 = [s for s in stats if h['t1'][0] <= s['minute'] <= h['t1'][1]]
        gx = {'gk_home': [], 'gk_away': []}
        for s in t1:
            for x, y, c in s['pts']:
                # un portero real está cerca de una portería (el color solo puede confundir con jugadores de campo)
                if c in gx and (x < 25 or x > L - 25):
                    gx[c].append(x)
        votes = []
        if len(gx['gk_home']) >= 2:
            votes.append(np.mean(gx['gk_home']) < L / 2)
        if len(gx['gk_away']) >= 2:
            votes.append(np.mean(gx['gk_away']) > L / 2)
        if votes and all(v == votes[0] for v in votes):
            direction = bool(votes[0])
    out = {'in_field_pct': round(inf, 1), 'sx': round(sx, 1), 'sy': round(sy, 1), 'unknown_pct': round(unk, 1),
           'warnings': verdict, 'prototype_warnings': warns, 'suggested_home_attacks_high_x': direction,
           'samples': stats}
    json.dump(out, open(sd / 'check_stats.json', 'w'), indent=2)
    print(f'[check] resumen: {inf:.0f}% en campo · σx={sx:.1f} m · σy={sy:.1f} m · unknown {unk:.0f}%')
    if direction is not None:
        print(f'[check] dirección sugerida por porteros: home_attacks_high_x: {str(direction).lower()}')
    elif h:
        print('[check] dirección: no hay porteros suficientes en las muestras de la 1.ª parte para sugerirla')
    for v in verdict:
        print(f'[AVISO calibración] {v}')
    print(f'[check] VEREDICTO: ' + ('OK' if not verdict else f'REVISAR ({len(verdict)} aviso/s) — mira {sd / "check.png"}'))
    print(f'[ok] {sd / "check.png"}')


def run_times(cfg, root, od: Path, step_s=15.0, thr=16, min_gap_s=240, min_len_min=15):
    """Propone intervalos de juego a partir de cuántos jugadores hay dentro del campo."""
    L, A = cfg['field']['length'], cfg['field']['width']
    dev, Ha, Hb, pd_, pn_, model, cap = _setup(cfg, root)
    fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = np.arange(0, total, int(step_s * fps))
    act = np.zeros(len(frames))
    for i, fr in enumerate(frames):
        f = _read(cap, fr)
        if f is None:
            continue
        hh = f.shape[0] // 2
        n = 0
        for cam, half, H in (('left', f[:hh], Ha), ('right', f[hh:], Hb)):
            pre = core.preprocess_half(half, cam)
            r = model.predict(pre, conf=0.4, verbose=False, imgsz=960, device=dev, half=dev == 'cuda')[0]
            for b in r.boxes.xyxy.cpu().numpy():
                xm, ym = core.pixel_to_field((b[0] + b[2]) / 2, b[3], H)
                n += int(0 <= xm <= L and 0 <= ym <= A)
        act[i] = n
        if i % 40 == 0:
            print(f'\r[times] {i}/{len(frames)}  ({fr/fps/60:.0f} min)', end='', flush=True)
    print()
    # el solape de cámaras duplica detecciones: mediana móvil como estimador de jugadores presentes
    k = 5
    sm = np.array([np.median(act[max(0, i - k // 2): i + k // 2 + 1]) for i in range(len(act))])
    on = sm >= thr
    runs, s = [], None
    for i, v in enumerate(on):
        if v and s is None:
            s = i
        if (not v or i == len(on) - 1) and s is not None:
            runs.append([s, i if v else i - 1]); s = None
    merged = []
    gap_n = int(min_gap_s / step_s)
    for r in runs:
        if merged and r[0] - merged[-1][1] <= gap_n:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    dur = lambda r: (r[1] - r[0]) * step_s / 60
    cand = [r for r in merged if dur(r) >= min_len_min]
    cand = sorted(sorted(cand, key=dur, reverse=True)[:2])
    tm = lambda i: float(frames[i] / fps / 60)
    prop = {'t1': [round(tm(cand[0][0]), 2), round(tm(cand[0][1]), 2)],
            't2': [round(tm(cand[1][0]), 2), round(tm(cand[1][1]), 2)]} if len(cand) == 2 else None
    sd = od / 'setup'
    sd.mkdir(exist_ok=True)
    json.dump({'proposal_minutes': prop, 'all_runs_min': [[round(tm(a), 1), round(tm(b), 1)] for a, b in merged],
               'step_s': step_s, 'thr': thr}, open(sd / 'times.json', 'w'), indent=2)
    fig, ax = plt.subplots(figsize=(16, 4))
    fig.patch.set_facecolor(mf.BG)
    mf._style(ax, f'Jugadores dentro del campo — {cfg["name"]}')
    t = frames / fps / 60
    ax.plot(t, act, color='#556', lw=.6)
    ax.plot(t, sm, color='#3ea0ff', lw=1.6)
    ax.axhline(thr, color='#f59e0b', ls='--', lw=1)
    if prop:
        for lab, (a, b) in prop.items():
            ax.axvspan(a, b, color='#22c55e', alpha=.18)
            ax.text((a + b) / 2, ax.get_ylim()[1] * .9, lab.upper(), ha='center', color='white', fontweight='bold')
    ax.set_xlabel('minuto de vídeo', color='#8fa0c0')
    fig.savefig(sd / 'times.png', dpi=100, bbox_inches='tight', facecolor=mf.BG)
    plt.close(fig)
    # miniaturas del vídeo estándar en las fronteras
    std = cfg.get('video_std')
    if prop and std:
        cs = cv2.VideoCapture(_abs(std, root))
        sfps = cs.get(cv2.CAP_PROP_FPS) or fps
        pts = [('inicio 1T', prop['t1'][0]), ('fin 1T', prop['t1'][1]), ('inicio 2T', prop['t2'][0]), ('fin 2T', prop['t2'][1])]
        tiles = []
        for lab, mn in pts:
            fr = _read(cs, round((mn + 0.15) * 60 * sfps))
            if fr is not None:
                im = cv2.resize(fr, (640, 360))
                cv2.putText(im, f'{lab}  ({mn:.1f} min)', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .9, (0, 255, 255), 2, cv2.LINE_AA)
                tiles.append(im)
        if len(tiles) == 4:
            cv2.imwrite(str(sd / 'times_frames.jpg'), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
    print('[times] propuesta (min de vídeo):', prop)
    print('[times] todos los tramos activos:', [[round(tm(a), 1), round(tm(b), 1)] for a, b in merged])
    print(f'[ok] revisa {sd / "times.png"} y {sd / "times_frames.jpg"}')
