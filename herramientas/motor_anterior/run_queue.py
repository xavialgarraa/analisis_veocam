#!/usr/bin/env python
"""
run_queue.py — encadena varios partidos para dejarlos procesando toda la noche.

    python run_queue.py configs/partido_a.yaml configs/partido_b.yaml
    python run_queue.py configs/a.yaml configs/b.yaml --stages process,metrics,figures,clips

- Los partidos van UNO DETRÁS DE OTRO (la GPU ya se satura con las dos partes de un solo partido, así que
  lanzar varios a la vez no ahorra tiempo total).
- Si un partido falla, se anota y se continúa con el siguiente.
- Antes de empezar valida todos los ficheros de todos los YAML, para no descubrir a las 3 h que falta uno.
- Al terminar escribe outputs/queue_report.txt con duración y estado de cada partido.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('configs', nargs='+')
    ap.add_argument('--stages', default='process,metrics,figures,clips')
    a = ap.parse_args()

    import run_match as rm
    import match_setup as su
    ok = True
    for c in a.configs:                                     # validación previa de todos
        cfg = rm.load_config(c)
        miss = su.validate_inputs(cfg, ROOT, strict=False)
        if miss:
            ok = False
            print(f'[error] {c}: faltan ficheros -> ' + '; '.join(miss))
    if not ok:
        raise SystemExit('Corrige los ficheros que faltan y relanza.')

    rep = []
    t_all = time.time()
    for c in a.configs:
        cfg = rm.load_config(c)
        t0 = time.time()
        print(f'\n########## {cfg["name"]} ({time.strftime("%H:%M:%S")}) ##########', flush=True)
        r = subprocess.run([sys.executable, '-X', 'utf8', '-u', str(ROOT / 'run_match.py'), c, '--stages', a.stages],
                           cwd=ROOT)
        mins = (time.time() - t0) / 60
        rep.append(f'{cfg["name"]:32s} {"OK " if r.returncode == 0 else "FALLÓ"}  {mins:7.1f} min  '
                   f'({time.strftime("%H:%M:%S")})')
        print(rep[-1], flush=True)
    out = ROOT / 'outputs'
    out.mkdir(exist_ok=True)
    txt = '\n'.join(rep) + f'\n\nTotal: {(time.time() - t_all) / 60:.1f} min\n'
    (out / 'queue_report.txt').write_text(txt, encoding='utf-8')
    print('\n' + txt)


if __name__ == '__main__':
    main()
