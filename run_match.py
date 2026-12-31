#!/usr/bin/env python
"""
run_match.py — Procesado completo de un partido por línea de comandos (la app app_partido.py lanza estas mismas etapas)
=============================================================

Un partido = un fichero YAML en ``configs/``. Todo el procesado queda en
``outputs/<name>/`` y es reproducible (se guarda config, versiones, git hash,
constantes del pipeline y hash de los modelos).

Etapas (se pueden lanzar por separado o encadenadas):

    setup     (partido nuevo) homografía automática, colores, saques y finales -> outputs/<name>/setup/
    process   vídeo panorámico -> records.pkl + tracking.csv + ball.csv   (= detect en GPU, una vez + track en CPU, minutos)
    metrics   records -> metrics/*.json|csv|tex (total, 1T, 2T)
    figures   metrics -> figures/*.png
    clips     records + vídeo std -> clips/*.mp4
    report    métricas -> informe táctico con IA (opcional, usa `claude -p`)

Ejemplos:
    python run_match.py configs/banyoles_demo.yaml                 # todo
    python run_match.py configs/mi_partido.yaml --stages process   # solo detectar/trackear
    python run_match.py configs/mi_partido.yaml --stages metrics,figures,clips
    python run_match.py configs/mi_partido.yaml --max-minutes 3    # prueba rápida

El procesado pesado está pensado para correr en segundo plano (varias horas por
partido completo); escribe ``partial.pkl`` cada ``checkpoint_min`` minutos.
"""
import argparse
import hashlib
import json
import os
import pickle
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import yaml

ALL_STAGES = ['process', 'metrics', 'figures', 'clips', 'informe', 'report']
SETUP_STAGES = ['homography', 'scan', 'check', 'times', 'detect', 'ball', 'track']      # comprobaciones previas (no entran en 'all')


# ─────────────────────────────────────────────────────────────────────────────
#  Configuración
# ─────────────────────────────────────────────────────────────────────────────
def _abs(p):
    if p in (None, ''):
        return None
    p = Path(p)
    return str(p if p.is_absolute() else ROOT / p)


def _auto_colors(cfg) -> dict:
    """Color representativo de cada equipo (para figuras/clips) a partir de los prototipos de color.
    Se satura/aclara para que se vea sobre el césped oscuro; blancos y negros salen gris claro/blanco."""
    import colorsys
    try:
        pk = pickle.load(open(_abs(cfg['prototypes_day']), 'rb'))
    except Exception:
        return {}
    out = {}
    for side, key in (('home', 'player_home'), ('away', 'player_away')):
        p = pk.get(key)
        if not p:
            continue
        b, g, r = [float(v) / 255 for v in (p.get('top3') or [p['mean']])[0]]
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        if s < 0.18:
            r2, g2, b2 = (0.55, 0.62, 0.71) if v > 0.45 else (0.62,) * 3
        else:
            r2, g2, b2 = colorsys.hsv_to_rgb(h, max(s, 0.6), max(v, 0.85))
        out[side] = '#%02x%02x%02x' % (int(r2 * 255), int(g2 * 255), int(b2 * 255))
    return out


KIT_HEX = {'rojo': '#e63946', 'granate': '#9b2335', 'naranja': '#f77f00', 'amarillo': '#ffd60a', 'amarillo_neon': '#d4ff00', 'lima': '#b5e61d',
           'verde': '#2dc653', 'turquesa': '#2ec4b6', 'celeste': '#56b4ff', 'azul': '#2f7bff', 'azul_marino': '#4a69bd', 'lila': '#b58cff',
           'morado': '#8e5bd0', 'rosa': '#ff7eb6', 'negro': '#9aa0a6', 'gris': '#c0c4c8', 'blanco': '#8d9db6'}      # blanco: gris azulado, para que se lea sobre fondo claro y oscuro


def _resolve_auto(cfg):
    """Rellena lo que esté en 'auto' (o ausente) con lo que dejó la etapa `setup` en outputs/<name>/setup/."""
    sd = ROOT / 'outputs' / str(cfg.get('name')) / 'setup'
    isauto = lambda v: v in (None, '', 'auto')
    aj = sd / 'auto_homography.json'
    cal = json.load(open(aj, encoding='utf-8')) if aj.exists() else None
    for k, c in (('homography_a', 'A'), ('homography_b', 'B')):
        if isauto(cfg.get(k)):
            cfg[k] = str(sd / f'auto_H_cam{c}.npy')
            cfg['_auto_h'] = True
    if isinstance(cfg.get('field'), dict) and cal and cfg.get('_auto_h'):      # medidas dadas a mano: la calibración ya las respetó
        cfg['field'] = {'length': cfg['field'].get('length') or round(cal['length'], 1), 'width': cfg['field'].get('width') or round(cal['width'], 1)}
    if isauto(cfg.get('field')):
        cfg['field'] = {'length': round(cal['length'], 1), 'width': round(cal['width'], 1)} if cal and cfg.get('_auto_h') else {}
        cfg['_auto_field'] = True
    if isauto(cfg.get('halves')) and not cfg.get('segment') and not cfg.get('tiempos_json'):
        tj = sd / 'times_auto.json'
        cfg['halves'] = json.load(open(tj, encoding='utf-8'))['halves'] if tj.exists() else None
        cfg['_auto_halves'] = True
    if cfg.get('home_attacks_high_x') in (None, 'auto'):
        cfg.pop('home_attacks_high_x', None)


def load_config(path: str) -> dict:
    with open(path, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    v5 = (cfg.get('processing') or {}).get('engine') == 'v5' or not cfg.get('prototypes_day')
    if v5:                                    # motor nuevo: homografía, medidas, tiempos y dirección pueden ser 'auto'
        cfg.setdefault('processing', {})
        cfg['processing'] = {**(cfg['processing'] or {}), 'engine': 'v5'}
        _resolve_auto(cfg)
    for req in ('name', 'video_pan') + (() if v5 else ('homography_a', 'homography_b', 'prototypes_day')):
        if not cfg.get(req):
            raise SystemExit(f'[config] falta el campo obligatorio "{req}" en {path}')
    # Tiempos: o bien `halves:` en el YAML, o `tiempos_json:` (salida de herramientas/motor_anterior/marcar_tiempos.py)
    if not cfg.get('halves') and cfg.get('tiempos_json'):
        tj = json.load(open(_abs(cfg['tiempos_json']), encoding='utf-8'))
        cfg['halves'] = {'t1': [tj['t1_inicio_min'], tj['t1_fin_min']],
                         't2': [tj['t2_inicio_min'], tj['t2_fin_min']]}
    cfg.setdefault('home_team', 'Local')
    cfg.setdefault('away_team', 'Visitante')
    cfg.setdefault('field', {})
    cfg['field'].setdefault('length', 98.0)
    cfg['field'].setdefault('width', 61.0)
    # `home_attacks_high_x` = el local ataca hacia x alto (portería en x=L) en la 1.ª parte.
    # Es el significado real de `home_attacks_left` en pipeline_core (el nombre induce a error; la
    # etiqueta de la app, 'defiende la portería izquierda', es lo contrario). Se verifica con los porteros.
    if 'home_attacks_high_x' in cfg:
        cfg['home_attacks_left'] = bool(cfg['home_attacks_high_x'])
    cfg.setdefault('home_attacks_left', True)
    cfg.setdefault('colors', {})
    if cfg['colors'] in ('auto', None):
        cfg['colors'] = {}
    if 'home' not in cfg['colors'] or 'away' not in cfg['colors']:
        kit = lambda k: next((KIT_HEX[str(n).split('/')[0].strip().lower().replace(' ', '_')] for n in
                              (lambda v: v if isinstance(v, list) else [v])((cfg.get('kits') or {}).get(k)) if n), None)
        auto = {'home': kit('home'), 'away': kit('away')} if cfg.get('kits') else _auto_colors(cfg)            # color de equipación real, leído de los prototipos
        cfg['colors'].setdefault('home', auto.get('home', '#e63946'))
        cfg['colors'].setdefault('away', auto.get('away', '#1d70b8'))
    # árbitro: amarillo, salvo que un equipo ya vista de amarillo, naranja o lima
    if 'referee' not in cfg['colors']:
        yel = any((lambda r, g, b: r > 170 and g > 110 and b < 90)(*(int(cfg['colors'][k][i:i + 2], 16) for i in (1, 3, 5))) for k in ('home', 'away'))
        cfg['colors']['referee'] = '#ff4fd8' if yel else '#ffd60a'
    cfg.setdefault('models', {})
    cfg['models'].setdefault('players', 'runs/detect/modelo_players_v24_panoramic2/weights/best.pt')
    cfg['models'].setdefault('ball', 'runs/detect/modelo_ball_v33/weights/best.pt')
    cfg['models'].setdefault('sam', None)
    cfg.setdefault('processing', {})
    pr = cfg['processing']
    pr.setdefault('skip_frames', 3)
    pr.setdefault('conf_thresh', 0.35)
    pr.setdefault('imgsz', 1280)
    pr.setdefault('tracker', 'strongkalman')
    pr.setdefault('gpu_preprocess', True)
    pr.setdefault('seek_breaks', True)
    pr.setdefault('nms_m', 1.5)   # antes 2,5 m fijo: fundía en una sola a jugadores distintos en duelos/marcajes
    pr.setdefault('checkpoint_min', 10)
    pr.setdefault('device', 'cuda')
    cfg.setdefault('tracking', {})
    cfg.setdefault('gk_manual', {})
    cfg.setdefault('clips', {})
    cfg['clips'].setdefault('style', 'panoramic')    # las dos cámaras del panorámico (evidencia sin desfase)
    cfg['clips'].setdefault('seconds', 20)
    cfg['clips'].setdefault('n_auto', 4)
    cfg['clips'].setdefault('list', [])
    cfg.setdefault('ai', {})
    cfg['ai'].setdefault('enabled', False)
    cfg['_config_path'] = str(path)
    return cfg


def out_dir(cfg) -> Path:
    d = ROOT / 'outputs' / cfg['name']
    d.mkdir(parents=True, exist_ok=True)
    return d


def intervals_frames(cfg, fps, total_frames, max_minutes=None):
    """Devuelve (start_f, end_f, match_intervals|None, halftime_f|None)."""
    h = cfg.get('halves')
    seg = cfg.get('segment')
    m2f = lambda m: int(round(float(m) * 60.0 * fps))
    if h:
        f1s, f1e = m2f(h['t1'][0]), m2f(h['t1'][1])
        f2s, f2e = m2f(h['t2'][0]), m2f(h['t2'][1])
        iv = [(f1s, f1e), (f2s, f2e)]
        if max_minutes:                      # recorta cada parte (pruebas)
            lim = m2f(max_minutes)
            iv = [(s, min(e, s + lim)) for s, e in iv]
        return iv[0][0], iv[1][1], iv, iv[1][0]
    if seg:
        s, e = m2f(seg['start_min']), m2f(seg['end_min'])
    else:
        s, e = 0, total_frames
    if max_minutes:
        e = min(e, s + m2f(max_minutes))
    return s, e, None, None


# ─────────────────────────────────────────────────────────────────────────────
#  Metadatos de reproducibilidad
# ─────────────────────────────────────────────────────────────────────────────
def _sha(path, n=12):
    try:
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        return h.hexdigest()[:n]
    except Exception:
        return None


def _git():
    try:
        rev = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain', '--', '*.py'],
                                             cwd=ROOT, text=True).strip())
        return {'commit': rev, 'py_files_modified': dirty}
    except Exception:
        return {}


def build_meta(cfg, core, extra):
    import torch, cv2
    try:
        import ultralytics
        ul = ultralytics.__version__
    except Exception:
        ul = None
    consts = {k: getattr(core, k) for k in dir(core)
              if k.isupper() and isinstance(getattr(core, k), (int, float, str, bool, dict))
              and k.startswith(('CONF', 'GLOBAL', 'SEAM', 'TRACK', 'V3_', 'BT_', 'BRIGHT',
                                'MAX_DETS', 'CLASSIFY', 'SPRINT', 'HSR', 'GAP_', 'MIN_', 'ALPHA',
                                'L_M', 'A_M', 'COLOR_W', 'CLASS_'))}
    return {
        'created': time.strftime('%Y-%m-%d %H:%M:%S'),
        'git': _git(),
        'python': platform.python_version(),
        'torch': torch.__version__, 'opencv': cv2.__version__, 'ultralytics': ul,
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'models_sha256_12': {k: _sha(_abs(v)) for k, v in cfg['models'].items() if v},
        'pipeline_constants': consts,
        'config': {k: v for k, v in cfg.items() if not k.startswith('_')},
        **extra,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  ETAPA 1 — procesado
# ─────────────────────────────────────────────────────────────────────────────
GID_OFFSET_T2 = 100000      # los IDs de la 2.ª parte se desplazan para no chocar con los de la 1.ª


def stage_detect(cfg, args):
    """FASE 1 (GPU, una sola vez): detecciones en píxeles + firma de color -> detections_<parte>.npz"""
    import match_detect as md
    od = out_dir(cfg)
    part = getattr(args, 'part', None)
    if cfg.get('_auto_halves') and not cfg.get('halves'):
        raise SystemExit('[detect] faltan los tiempos: ejecuta antes --stages setup, o escribe `halves:` en el YAML')
    if not part and cfg.get('halves') and args.parallel and cfg['processing'].get('parallel_halves', True):
        return _spawn_parts(cfg, args, od, 'detect')
    import pipeline_core as core
    pr = cfg['processing']
    vid = _abs(cfg['video_pan'])
    info = core.get_video_info(vid)
    s, e, iv, _ = intervals_frames(cfg, info['fps'], info['frames'], args.max_minutes)
    jobs = [('full', s, e)] if not iv else [(k, *iv[i]) for i, k in enumerate(('t1', 't2')) if part in (None, k)]
    for k, a, b in jobs:
        dst = od / f'detections_{k}.npz'
        if dst.exists() and not args.force:
            fr = np.load(dst)['frames']; tol = 5 * info['fps']
            if fr[0] > a + tol or fr[-1] < min(b, info['frames']) - tol:
                raise SystemExit(f'[detect] {dst.name} cubre {fr[0]}–{fr[-1]} pero ahora se piden {a}–{b} (¿has cambiado `halves`?). '
                                 'Usa --force para rehacerlo')
            print(f'[ok] {dst.name} ya existe: no se repite (usa --force para rehacerlo)')
            continue
        tmp = od / f'_tmp_detections_{k}.npz'
        md.run_detect(vid, _abs(cfg['models']['players']), _abs(cfg['models']['ball']), a, b, tmp, skip=pr['skip_frames'],
                      phase0=s, imgsz=pr['imgsz'], device=pr['device'])
        os.replace(tmp, dst)


def stage_scan(cfg, args):
    """Vistazo rápido al vídeo ENTERO (~1 fotograma cada 2 s): sirve para tiempos, colores y dirección de ataque."""
    import match_detect as md
    od = out_dir(cfg); (od / 'setup').mkdir(exist_ok=True)
    dst = od / 'setup' / 'scan.npz'
    if dst.exists() and not args.force:
        print('[ok] scan.npz ya existe'); return
    md.run_detect(_abs(cfg['video_pan']), _abs(cfg['models']['players']), None, 0, 10 ** 9, dst, skip=1, imgsz=1280,
                  device=cfg['processing']['device'], thumbs_every=1, keyframes_s=2.0)


def stage_homography(cfg, args):
    """Calibración automática a partir de las líneas del campo (auto_homography.py). Si el YAML trae homografías, no toca nada."""
    od = out_dir(cfg); sd = od / 'setup'; sd.mkdir(exist_ok=True)
    if not cfg.get('_auto_h'):
        print('[ok] el YAML ya indica las homografías'); return
    if not (sd / 'auto_homography.json').exists() or args.force:
        raw = yaml.safe_load(open(args.config, encoding='utf-8')) or {}
        f = raw.get('field') if isinstance(raw.get('field'), dict) else {}
        cmd = [sys.executable, '-X', 'utf8', str(ROOT / 'auto_homography.py'), '--video', _abs(cfg['video_pan']), '--out', str(sd)]
        for k in ('length', 'width'):
            if f.get(k): cmd += [f'--{k}', str(f[k])]
        subprocess.run(cmd, check=True)
    rep = json.load(open(sd / 'auto_homography.json', encoding='utf-8'))
    print(f'[homografía] {rep["verdict"]}: campo {rep["length"]:.1f} x {rep["width"]:.1f} m. Comprueba setup/auto_overlay_A.jpg y _B.jpg')
    if rep['verdict'] == 'MAL':
        raise SystemExit('[homografía] no fiable: ' + '; '.join(rep['motivos']) +
                         '\n  Opciones: indica field: {length, width} reales en el YAML, o marca el campo a mano en la aplicación (calibrar_clics.py)')
    cfg.update(load_config(args.config))


def stage_times_v5(cfg, args):
    import match_scan as ms
    od = out_dir(cfg)
    if not (od / 'setup' / 'scan.npz').exists():
        stage_scan(cfg, args)
    ms.kits_board(cfg, od)
    if not cfg.get('kits'):
        raise SystemExit('[kits] añade al YAML los colores de camiseta, p. ej.  kits: {home: azul, away: rojo, referee: amarillo_neon}\n'
                         '       (la imagen setup/kits.png muestra los colores que hay en el campo)')
    import pipeline_core as core
    r = ms.find_halves(cfg, od, core.get_video_info(_abs(cfg['video_pan']))['fps'])
    if cfg.get('_auto_halves') and not r['halves']:
        raise SystemExit('[tiempos] ' + '; '.join(r['avisos']))
    cfg.update(load_config(args.config))
    if cfg.get('halves'):
        ms.check_teams(cfg, od, cfg['halves'], core.get_video_info(_abs(cfg['video_pan']))['fps'])


def _spawn_parts(cfg, args, od, stage):
    procs, logs = {}, {}
    for part in ('t1', 't2'):
        cmd = [sys.executable, '-X', 'utf8', str(ROOT / 'run_match.py'), cfg['_config_path'], '--stages', stage, '--part', part]
        if args.max_minutes:
            cmd += ['--max-minutes', str(args.max_minutes)]
        if args.force:
            cmd += ['--force']
        logs[part] = od / f'log_{stage}_{part}.txt'
        procs[part] = subprocess.Popen(cmd, stdout=open(logs[part], 'w', encoding='utf-8'), stderr=subprocess.STDOUT, cwd=ROOT)
    print(f'[paralelo] 1T y 2T en procesos separados (logs: {od}/log_{stage}_t*.txt)')
    try:
        while any(p.poll() is None for p in procs.values()):
            time.sleep(10)
            print('\r[paralelo] ' + ' | '.join(f'{k}: {_tail_progress(logs[k])[:62]}' for k in procs) + '   ', end='', flush=True)
    except KeyboardInterrupt:
        for p in procs.values():
            p.terminate()
        raise SystemExit('\n[!] interrumpido')
    print()
    bad = [k for k, p in procs.items() if p.returncode != 0]
    if bad:
        raise SystemExit(f'[error] fallaron las partes {bad}; revisa {od}/log_{stage}_t*.txt')


def stage_ball(cfg, args):
    """Balón ampliado desde el vídeo std (match_ball.py): detección en GPU y encaje de cámara en CPU, a la vez. Se reanuda solo."""
    od = out_dir(cfg)
    if not cfg.get('video_std') or not Path(_abs(cfg['video_std'])).exists():
        print('[ball] sin video_std: se queda el balón del panorámico'); return
    import cv2, shutil                                             # sin torch en este proceso: solo vigila a los otros dos
    def info(v):
        c = cv2.VideoCapture(_abs(v)); d = {'frames': int(c.get(7)), 'fps': c.get(5)}; c.release(); return d
    a, b = info(cfg['video_std']), info(cfg['video_pan'])
    if shutil.disk_usage(od).free < 1.5e9:
        raise SystemExit('[ball] queda menos de 1,5 GB de disco: libera espacio antes de empezar')
    if abs(a['frames'] - b['frames']) > 2 or abs(a['fps'] - b['fps']) > .01:
        raise SystemExit(f'[ball] los dos vídeos no van a la par ({a["frames"]} y {b["frames"]} fotogramas)')
    parts = [k for k in ('t1', 't2', 'full') if (od / f'detections_{k}.npz').exists()]
    if not parts: raise SystemExit('[ball] ejecuta antes --stages detect')
    (od / 'ball').mkdir(exist_ok=True)
    # detección y encaje a la vez (uno de cada: juntos ya piden ~7 GB de memoria); después, los balones altos por movimiento
    for jobs in ({m: (m, ','.join(parts)) for m in ('det', 'align')}, {f'mov_{p}': ('mov', p) for p in parts}):
        procs = {}
        try:
            for k, (mode, ps) in jobs.items():
                procs[k] = subprocess.Popen([sys.executable, '-X', 'utf8', str(ROOT / 'match_ball.py'), mode, cfg['_config_path'], ps], cwd=ROOT,
                                            stdout=open(od / 'ball' / f'log_{k}.txt', 'a', encoding='utf-8'), stderr=subprocess.STDOUT)
            while any(p.poll() is None for p in procs.values()): time.sleep(5)
        except BaseException:
            for p in procs.values(): p.terminate()
            raise
        bad = [k for k, p in procs.items() if p.returncode]
        if bad: raise SystemExit(f'[error] fallaron {bad}; revisa {od}/ball/log_*.txt (al repetir, sigue donde estaba)')


def stage_track(cfg, args):
    """FASE 2 (CPU, minutos): metros, equipos, fusión de cámaras y seguimiento -> records.pkl"""
    import match_track as mt
    mt.run_track(cfg, ROOT, out_dir(cfg), max_minutes=args.max_minutes)


def stage_process(cfg, args):
    if cfg['processing'].get('engine') == 'v5':
        stage_detect(cfg, args)
        return stage_track(cfg, args)
    return stage_process_v3(cfg, args)


def stage_process_v3(cfg, args):
    part = getattr(args, 'part', None)
    if (not part and cfg.get('halves') and getattr(args, 'parallel', True)
            and cfg['processing'].get('parallel_halves', True)):
        return _process_parallel(cfg, args)
    return _process_core(cfg, args, part)


def _process_core(cfg, args, part=None):
    import torch
    import pipeline_core as core
    from ultralytics import YOLO

    od = out_dir(cfg)
    pr = cfg['processing']
    if not part:                                  # los hijos paralelos ya fueron validados por el padre
        import match_setup as su
        su.validate_inputs(cfg, ROOT)
        _pp = pickle.load(open(_abs(cfg['prototypes_day']), 'rb'))
        for w_ in su.validate_prototypes(_pp, 'prototypes_day'):
            print(f'[AVISO prototipos] {w_}')
    device = pr['device'] if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        print('[aviso] CUDA no disponible: se procesa en CPU (muy lento)')
    if pr['gpu_preprocess'] and device == 'cuda':
        import fast_preprocess
        fast_preprocess.install(core, device)
        print('[ok] preprocesado VEO en GPU')

    vid = _abs(cfg['video_pan'])
    info = core.get_video_info(vid)
    fps = info['fps']
    start_f, end_f, intervals, halftime = intervals_frames(cfg, fps, info['frames'], args.max_minutes)
    full_intervals = intervals
    phase_origin = start_f          # origen del ritmo de detección: inicio del partido completo
    if part and intervals:
        intervals = [intervals[{'t1': 0, 't2': 1}[part]]]
        start_f, end_f = intervals[0]
    n_frames = end_f - start_f
    tag = f'[{part}] ' if part else ''
    print(f'[video] {Path(vid).name}  {info["width"]}x{info["height"]}  {fps:.2f} fps  '
          f'{info["frames"]} frames ({info["duration_s"]/60:.1f} min)')
    if intervals:
        play = sum(e - s for s, e in intervals) / fps / 60
        print(f'[plan]  {tag}' + ' | '.join(f'{a}-{b}' for a, b in intervals) +
              f' | {play:.1f} min de juego | descanso saltado={pr["seek_breaks"]}')
    else:
        print(f'[plan]  frames {start_f}-{end_f} ({n_frames/fps/60:.1f} min)')

    Ha, Hb = np.load(_abs(cfg['homography_a'])), np.load(_abs(cfg['homography_b']))
    protos_day = pickle.load(open(_abs(cfg['prototypes_day']), 'rb'))
    protos_night = (pickle.load(open(_abs(cfg['prototypes_night']), 'rb'))
                    if cfg.get('prototypes_night') else protos_day)

    m_players = _abs(cfg['models']['players'])
    m_ball = _abs(cfg['models']['ball'])
    model_A, model_B = YOLO(m_players), YOLO(m_players)
    model_ball = YOLO(m_ball) if m_ball and os.path.exists(m_ball) else None
    model_sam = None
    if cfg['models'].get('sam'):
        from ultralytics import SAM
        model_sam = SAM(_abs(cfg['models']['sam']))

    L, A = cfg['field']['length'], cfg['field']['width']
    half_h = info['height'] // 2
    limite_x = cfg.get('limite_x')
    if limite_x in (None, 'auto'):
        limite_x = core.compute_limite_x(Ha, Hb, info['width'], half_h)
    print(f'[geom]  limite_x(costura)={limite_x:.2f} m   campo={L}x{A} m')

    tr = cfg['tracking']
    core_cfg = {
        'start_frame': start_f, 'n_frames': n_frames,
        'skip_frames': pr['skip_frames'], 'conf_thresh': pr['conf_thresh'],
        'conf_ball': tr.get('conf_ball', core.CONF_BALL),
        'limite_x': float(limite_x),
        'home_attacks_left': cfg['home_attacks_left'],
        'halftime_frame': halftime, 'match_intervals': intervals,
        'tracker_type': pr['tracker'],
        'bt_high_thresh': 0.38, 'bt_match_thresh_m': 5.0, 'bt_max_lost_s': 3.0,
        'bt_gallery_ttl_s': 20.0, 'bt_reid_hue_thresh': 0.33,
        'track_max_dist_m': tr.get('max_dist_m', core.TRACK_MAX_DIST_M),
        'track_window_s': tr.get('window_s', 7.0),
        'track_class_w': tr.get('class_w', 8.0),
        'v3_lost_s': tr.get('lost_s', core.V3_LOST_S),
        'track_gallery_ttl_s': tr.get('gallery_ttl_s', core.V3_GALLERY_TTL_S),
        'track_reid_hue_thresh': tr.get('reid_hue_thresh', core.V3_REID_HUE_THRESH),
        'device': device, 'half_precision': device == 'cuda', 'imgsz': pr['imgsz'],
        'field_length': L, 'field_width': A,
        'bright_thresh': cfg.get('bright_thresh', core.BRIGHT_THRESH),
        'seek_breaks': pr['seek_breaks'], 'phase_origin': phase_origin,
        'nms_m': float(pr['nms_m']),   # distancia mínima entre dos detecciones del mismo fotograma (m)
        # lógica de equipos: 'v3' (la de la memoria) o 'v4' (Pase 2 BGR restringido, porteros solo junto a
        # la portería, votos de equipo con olvido). Ver docs/NUEVO_PARTIDO.md §Clasificación.
        'classifier': pr.get('classifier', 'v3'),
        'track_class_decay': tr.get('class_decay', 0.98 if pr.get('classifier', 'v3') == 'v4' else 1.0),
    }
    if cfg.get('gk_color_lab'):
        core_cfg['gk_home_color_lab'] = cfg['gk_color_lab'].get('home')
        core_cfg['gk_away_color_lab'] = cfg['gk_color_lab'].get('away')

    # Calentamiento (carga de kernels CUDA) para que la medida de fps sea limpia
    core.process_segment(vid, vid, Ha, Hb, protos_day, protos_night,
                         {**core_cfg, 'n_frames': 6, 'match_intervals': None, 'halftime_frame': None},
                         model_A, model_B, model_ball, {}, model_sam)

    progress = {}
    th = threading.Thread(
        target=core.process_segment, daemon=True,
        args=(vid, vid, Ha, Hb, protos_day, protos_night, core_cfg,
              model_A, model_B, model_ball, progress, model_sam))
    t0 = time.time()
    th.start()
    last_ck, ck_every = t0, pr['checkpoint_min'] * 60
    interrupted = False
    try:
        while th.is_alive():
            time.sleep(10)
            el = time.time() - t0
            fi = progress.get('frame_idx', start_f)
            done = max(1, fi - start_f)
            # ETA sobre los frames de juego aún por recorrer (el descanso se salta)
            tot_play = (sum(e - s for s, e in intervals) if intervals else n_frames)
            played = (sum(max(0, min(fi, e) - s) for s, e in intervals) if intervals else done)
            eta = el / max(played, 1) * max(tot_play - played, 0)
            print(f'\r[proc] frame {fi}/{end_f}  {100*played/max(tot_play,1):5.1f}%  '
                  f'{played/el:5.1f} fps  transcurrido {el/60:6.1f} min  ETA {eta/60:6.1f} min   ',
                  end='', flush=True)
            if time.time() - last_ck > ck_every:
                pickle.dump({'frame_records': list(progress.get('frame_records', [])),
                             'ball_records': list(progress.get('ball_records', [])),
                             'fps': fps, 'last_frame': fi}, open(od / (f'partial_{part}.pkl' if part else 'partial.pkl'), 'wb'))
                last_ck = time.time()
    except KeyboardInterrupt:
        interrupted = True
        print('\n[!] Interrumpido: guardando lo procesado hasta ahora (partial.pkl)')
    print()
    if progress.get('error'):
        print(progress['error'])
        raise SystemExit('[error] el procesado falló (ver traza)')
    wall = time.time() - t0
    fr = list(progress.get('frame_records', []))
    br = list(progress.get('ball_records', []))
    name = (f'partial_{part}.pkl' if part else 'partial.pkl') if interrupted else (f'records_{part}.pkl' if part else 'records.pkl')
    meta = build_meta(cfg, core, {
        'fps': fps, 'video_info': info, 'start_frame': start_f, 'end_frame': end_f,
        'match_intervals': full_intervals, 'halftime_frame': halftime, 'part': part,
        'limite_x': float(limite_x), 'wall_time_s': round(wall, 1),
        'processing_fps': round((n_frames if not intervals else
                                 sum(e - s for s, e in intervals)) / wall, 2),
        'interrupted': interrupted, 'gk_errors': progress.get('gk_errors', 0),
        'tracker_ids_raw': len({r['gid'] for r in fr}),
    })
    pickle.dump({'frame_records': fr, 'ball_records': br, 'fps': fps, 'meta': meta},
                open(od / name, 'wb'))
    if part:                                   # el padre fusiona y escribe CSV/meta
        print(f'[ok] parte {part}: {len(fr):,} registros, {len(br):,} balón | {wall/60:.1f} min ({meta["processing_fps"]} fps)')
        return
    _write_outputs(od, fr, br, fps, meta)
    print(f'[ok] {len(fr):,} registros de jugador, {len(br):,} de balón, '
          f'{meta["tracker_ids_raw"]} IDs  |  {wall/60:.1f} min  ({meta["processing_fps"]} fps)  -> {od}')



def _write_outputs(od, fr, br, fps, meta):
    json.dump(meta, open(od / 'meta.json', 'w', encoding='utf-8'), indent=2, ensure_ascii=False, default=str)
    df = pd.DataFrame(fr)
    if len(df):
        df['time_s'] = df['frame'] / fps
        df.to_csv(od / 'tracking.csv', index=False)
    if br:
        pd.DataFrame(br).assign(time_s=lambda d: d['frame'] / fps).to_csv(od / 'ball.csv', index=False)


def _tail_progress(path):
    try:
        with open(path, 'rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 400))
            txt = f.read().decode('utf-8', 'ignore')
        last = [x for x in txt.replace('\r', '\n').split('\n') if '[proc]' in x]
        return last[-1].replace('[proc] ', '').strip() if last else 'iniciando...'
    except Exception:
        return '...'


def _process_parallel(cfg, args):
    """Lanza 1T y 2T en procesos separados (la GPU se usa ~35 % en un solo proceso) y fusiona."""
    od = out_dir(cfg)
    parts = ['t1', 't2']
    procs, logs = {}, {}
    t0 = time.time()
    for part in parts:
        cmd = [sys.executable, '-X', 'utf8', str(ROOT / 'run_match.py'), cfg['_config_path'],
               '--stages', 'process', '--part', part]
        if args.max_minutes:
            cmd += ['--max-minutes', str(args.max_minutes)]
        logs[part] = od / f'log_{part}.txt'
        procs[part] = subprocess.Popen(cmd, stdout=open(logs[part], 'w', encoding='utf-8'),
                                       stderr=subprocess.STDOUT, cwd=ROOT)
    print(f'[paralelo] 1T y 2T en procesos separados (logs: {od}/log_t*.txt)')
    try:
        while any(p.poll() is None for p in procs.values()):
            time.sleep(30)
            print('\r[paralelo] ' + ' | '.join(f'{k}: {_tail_progress(logs[k])[:62]}' for k in parts) + '   ',
                  end='', flush=True)
    except KeyboardInterrupt:
        for p in procs.values():
            p.terminate()
        raise SystemExit('\n[!] interrumpido (los parciales de cada parte, si existen, están en partial_t*.pkl)')
    print()
    bad = [k for k, p in procs.items() if p.returncode != 0]
    if bad:
        raise SystemExit(f'[error] fallaron las partes {bad}; revisa {od}/log_t*.txt')
    _merge_parts(cfg, od, time.time() - t0)


def _merge_parts(cfg, od, wall):
    d1 = pickle.load(open(od / 'records_t1.pkl', 'rb'))
    d2 = pickle.load(open(od / 'records_t2.pkl', 'rb'))
    fr2 = [{**r, 'gid': r['gid'] + GID_OFFSET_T2} for r in d2['frame_records']]
    fr = d1['frame_records'] + fr2
    br = d1['ball_records'] + d2['ball_records']
    fps = d1['fps']
    m1, m2 = d1['meta'], d2['meta']
    meta = {**m1, 'part': None, 'parallel': True, 'wall_time_s': round(wall, 1),
            'wall_time_parts_s': [m1['wall_time_s'], m2['wall_time_s']],
            'processing_fps': round(sum(e - s for s, e in m1['match_intervals']) / wall, 2),
            'processing_fps_per_part': [m1['processing_fps'], m2['processing_fps']],
            'gk_errors': m1.get('gk_errors', 0) + m2.get('gk_errors', 0),
            'tracker_ids_raw': len({r['gid'] for r in fr}), 'gid_offset_t2': GID_OFFSET_T2}
    pickle.dump({'frame_records': fr, 'ball_records': br, 'fps': fps, 'meta': meta}, open(od / 'records.pkl', 'wb'))
    _write_outputs(od, fr, br, fps, meta)
    print(f'[ok] fusionado: {len(fr):,} registros, {len(br):,} balón, {meta["tracker_ids_raw"]} IDs | '
          f'{wall/60:.1f} min de reloj ({meta["processing_fps"]} fps efectivos)  -> {od}')


# ─────────────────────────────────────────────────────────────────────────────
#  ETAPAS 2-5
# ─────────────────────────────────────────────────────────────────────────────
def load_records(cfg):
    od = out_dir(cfg)
    p = od / 'records.pkl'
    if not p.exists():
        p = od / 'partial.pkl'
        if not p.exists():
            raise SystemExit(f'[error] no hay records.pkl en {od}; ejecuta la etapa "process"')
        print('[aviso] usando partial.pkl (procesado incompleto)')
    d = pickle.load(open(p, 'rb'))
    if d.get('meta', {}).get('engine') == 'v5':                    # ya decidido por tramo en match_track.py
        d['frame_records'] = pd.DataFrame(d['frame_records'])
        if 'home_attacks_high_x' not in cfg:                       # deducida de los saques iniciales
            cfg['home_attacks_left'] = bool(d['meta'].get('home_attacks_high_x', True))
        return d
    d = _decimate_v3(cfg, d)
    if (cfg.get('processing') or {}).get('team_repair', True) and p.name == 'records.pkl':
        d['frame_records'] = _repaired_frames(cfg, d, od, p)
    return d


def _decimate_v3(cfg, d):
    """El motor antiguo guarda los fotogramas intermedios repitiendo la última detección: 3 filas por observación real.
    Se conserva la última de cada grupo (el filtro ya ha asentado la posición); así velocidad, sprints y ventanas
    temporales usan el ritmo real de análisis (10 por segundo)."""
    m = d.get('meta') or {}
    step = int(((m.get('config') or {}).get('processing') or {}).get('skip_frames', cfg['processing']['skip_frames']))
    if step <= 1 or not m:
        return d
    s0 = int(m.get('start_frame', 0))
    k = lambda r: (r['frame'] - s0) % step == step - 1
    d['frame_records'] = [r for r in d['frame_records'] if k(r)]
    d['ball_records'] = [{**r, 'frame': r['frame'] - (r['frame'] - s0) % step + step - 1} for r in d['ball_records']]
    seen, br = set(), []
    for r in d['ball_records']:
        if r['frame'] not in seen:
            seen.add(r['frame']); br.append(r)
    d['ball_records'] = br
    return d


def _repaired_frames(cfg, d, od, src):
    """Decisión de equipo/portero/árbitro por track (team_repair.py). Cacheado junto a records.pkl."""
    import pandas as pd
    import team_repair as tr
    cache = od / 'records_repaired.pkl'
    dep = max(src.stat().st_mtime, Path(tr.__file__).stat().st_mtime, Path(cfg['_config_path']).stat().st_mtime
              if cfg.get('_config_path') else 0)
    key = (cfg.get('home_attacks_left'), cfg['field']['length'], '10hz')
    if cache.exists() and cache.stat().st_mtime >= dep:
        c = pickle.load(open(cache, 'rb'))
        if c.get('key') == key:
            return c['df']
    iv = d['meta'].get('match_intervals')
    f2 = iv[1][0] if iv and len(iv) > 1 else 10 ** 12
    print('[repair] decisión de equipo por track ...', flush=True)
    df = tr.repair_teams(pd.DataFrame(d['frame_records']), bool(cfg['home_attacks_left']), cfg['field']['length'], f2)
    pickle.dump({'key': key, 'df': df}, open(cache, 'wb'))
    return df


def _team_quality(cfg, d, od):
    """Chequeo de la decisión de equipo: estabilidad, cobertura de porteros y % reetiquetado. Avisa si algo es sospechoso."""
    import json
    import team_repair as tr
    df = d['frame_records']
    if not hasattr(df, 'columns') or 'cls_raw' not in df.columns:
        return
    iv = d['meta'].get('match_intervals')
    f2 = iv[1][0] if iv and len(iv) > 1 else 10 ** 12
    a = tr.audit(df, 'repaired', bool(cfg['home_attacks_left']), cfg['field']['length'], f2)
    a['rows_relabeled_pct'] = round(float((df['cls'] != df['cls_raw']).mean() * 100), 1)
    a['referee_frames_pct'] = round(df.loc[df['cls'] == 'referee', 'frame'].nunique() / df['frame'].nunique() * 100, 1)
    (od / 'metrics').mkdir(exist_ok=True)
    json.dump(a, open(od / 'metrics' / 'team_quality.json', 'w'), indent=1)
    warn = []
    for k in ('gk_home', 'gk_away'):
        if a[f'{k}_frames_pct'] < 50:
            warn.append(f'{k} solo en el {a[f"{k}_frames_pct"]} % de los fotogramas (¿prototipo/portería mal?)')
    if a['rows_relabeled_pct'] > 15:
        warn.append(f'{a["rows_relabeled_pct"]} % de filas reetiquetadas: los prototipos de color no encajan con este partido')
    if a['referee_frames_pct'] < 20:
        warn.append('árbitro casi nunca detectado como tal (color confundible con un portero)')
    print('[calidad equipos]', {k: v for k, v in a.items() if k != 'label'})
    for w in warn:
        print('[AVISO]', w)


def stage_metrics(cfg, args):
    import match_analysis as ma
    d = load_records(cfg)
    _team_quality(cfg, d, out_dir(cfg))
    ma.run_metrics(cfg, d, out_dir(cfg))


def stage_figures(cfg, args):
    import match_analysis as ma
    d = load_records(cfg)
    ma.run_figures(cfg, d, out_dir(cfg))


def stage_clips(cfg, args):
    import match_clips as mc
    d = load_records(cfg)
    if getattr(args, 'style', None):
        cfg['clips']['style'] = args.style
    mc.run_clips(cfg, d, out_dir(cfg), only=args.clip)


def stage_informe(cfg, args):
    import match_report as mr
    mr.render(cfg, load_records(cfg), out_dir(cfg))


def stage_report(cfg, args):
    import match_analysis as ma
    d = load_records(cfg)
    ma.run_ai_report(cfg, d, out_dir(cfg))


def stage_check(cfg, args):
    import match_setup as su
    su.run_check(cfg, ROOT, out_dir(cfg), minutes=args.at)


def stage_times(cfg, args):
    if cfg['processing'].get('engine') == 'v5':
        return stage_times_v5(cfg, args)
    import match_setup as su
    su.run_times(cfg, ROOT, out_dir(cfg))


STAGES = {'homography': stage_homography, 'scan': stage_scan, 'check': stage_check, 'times': stage_times, 'detect': stage_detect, 'ball': stage_ball, 'track': stage_track, 'process': stage_process, 'metrics': stage_metrics, 'figures': stage_figures,
          'clips': stage_clips, 'informe': stage_informe, 'report': stage_report}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config', help='YAML del partido (ver configs/TEMPLATE.yaml)')
    ap.add_argument('--stages', default='process,metrics,figures,clips',
                    help=f'lista separada por comas de {SETUP_STAGES + ALL_STAGES}, o "all"')
    ap.add_argument('--max-minutes', type=float, default=None,
                    help='procesa solo N min (por parte) — para pruebas')
    ap.add_argument('--clip', default=None, help='renderiza solo el clip con este nombre')
    ap.add_argument('--style', choices=['broadcast', 'panoramic', 'panoramic_follow', 'tactical'], default=None,
                    help='(clips) sobrescribe clips.style del YAML')
    ap.add_argument('--at', type=lambda v: [float(x) for x in v.split(',')], default=None,
                    help='(check) minutos de vídeo a comprobar, separados por comas')
    ap.add_argument('--part', choices=['t1', 't2'], default=None, help='(interno) procesa solo una parte')
    ap.add_argument('--no-parallel', dest='parallel', action='store_false',
                    help='procesa 1T y 2T en un único proceso (por defecto van en paralelo)')
    ap.add_argument('--force', action='store_true', help='(detect) rehace las detecciones aunque existan')
    args = ap.parse_args()

    cfg = load_config(args.config)
    stages = ALL_STAGES if args.stages == 'all' else [s.strip() for s in args.stages.split(',') if s.strip()]
    if 'setup' in stages:                                         # preparación completa de un partido nuevo
        i = stages.index('setup'); stages[i:i + 1] = ['homography', 'scan', 'times']
    for s in stages:
        if s not in STAGES:
            raise SystemExit(f'etapa desconocida: {s}')
    print(f'=== {cfg["name"]}: {cfg["home_team"]} vs {cfg["away_team"]}  |  etapas: {", ".join(stages)} ===')
    for s in stages:
        t = time.time()
        print(f'\n--- {s} ---')
        STAGES[s](cfg, args)
        print(f'--- {s} terminado en {(time.time()-t)/60:.1f} min ---')


if __name__ == '__main__':
    main()
