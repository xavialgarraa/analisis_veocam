#!/usr/bin/env python
"""
run_ablation.py — ablación del tracker sobre un fragmento de partido
====================================================================

Corre el MISMO fragmento con distintas configuraciones de seguimiento y compara
continuidad de identidades (nº de IDs, duración de tracks, fusiones necesarias).
Es la evidencia cuantitativa del aporte del Re-ID y del tracker V3 frente a
ByteTrack / Kalman base.  No necesita ground truth (métricas de fragmentación);
si más adelante hay GT anotado a mano se pueden añadir IDF1/MOTA sobre estos mismos records.

    python run_ablation.py configs/banyoles_demo.yaml --start-min 20 --minutes 3
    python run_ablation.py configs/mi_partido.yaml --variants v3_full,v3_noreid,bytetrack

Salida: outputs/<name>__ablation/{table.csv,table.tex,summary.json}
(y outputs/<name>__abl_<variante>/ con los records de cada variante).
"""
import argparse
import copy
import json
import pickle
from types import SimpleNamespace

import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # raíz del repositorio
import run_match as rm
import match_analysis as ma

# nombre -> (processing overrides, tracking overrides)
VARIANTS = {
    'v3_full':       ({'tracker': 'strongkalman'}, {}),
    'v3_noreid':     ({'tracker': 'strongkalman'}, {'gallery_ttl_s': 0.01}),
    'v3_lost4':      ({'tracker': 'strongkalman'}, {'lost_s': 4.0}),
    'bytetrack':     ({'tracker': 'bytetrack'}, {}),
    'kalman_base':   ({'tracker': 'kalman'}, {}),
}
LABEL = {'v3_full': 'StrongKalman V3 (completo)', 'v3_noreid': 'V3 sin galería Re-ID',
         'v3_lost4': 'V3 con buffer 4 s', 'bytetrack': 'ByteTrack (métrico)', 'kalman_base': 'Kalman base'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config')
    ap.add_argument('--start-min', type=float, required=True, help='minuto de VÍDEO donde empieza el fragmento')
    ap.add_argument('--minutes', type=float, default=3.0)
    ap.add_argument('--variants', default=','.join(VARIANTS))
    ap.add_argument('--reuse', action='store_true', help='no reprocesa variantes que ya tienen records.pkl')
    a = ap.parse_args()

    base = rm.load_config(a.config)
    names = [v.strip() for v in a.variants.split(',')]
    rows, summ = [], {}
    for v in names:
        proc_o, trk_o = VARIANTS[v]
        cfg = copy.deepcopy(base)
        cfg['name'] = f'{base["name"]}__abl_{v}'
        cfg['halves'] = None
        cfg['segment'] = {'start_min': a.start_min, 'end_min': a.start_min + a.minutes}
        cfg['processing'].update(proc_o)
        cfg['tracking'] = {**cfg.get('tracking', {}), **trk_o}
        od = rm.out_dir(cfg)
        if not (a.reuse and (od / 'records.pkl').exists()):
            print(f'\n===== variante {v} =====')
            rm.stage_process(cfg, SimpleNamespace(max_minutes=None))
        d = pickle.load(open(od / 'records.pkl', 'rb'))
        df = ma.apply_gk_manual(pd.DataFrame(d['frame_records']), cfg.get('gk_manual'))
        dc, log = ma.consolidate_ids(df)
        q = ma.track_quality(df, dc, d['fps'])
        meta = d['meta']
        summ[v] = {**q, 'merges': len(log), 'proc_fps': meta['processing_fps'], 'wall_s': meta['wall_time_s']}
        rows.append({
            'variante': LABEL.get(v, v),
            'IDs crudos': q['raw']['ids'], 'IDs >=5f': q['raw']['ids_ge5f'],
            'IDs tras consolidar': q['consolidated']['ids'],
            'mediana duración (s)': q['raw']['dur_median_s'],
            'tracks >=30 s': q['raw']['n_ge_30s'], 'tracks >=60 s': q['raw']['n_ge_60s'],
            '% unknown': q['unknown_pct'], 'det/frame': q['mean_dets_per_frame_nonref'],
            'fps': meta['processing_fps'],
        })

    out = rm.ROOT / 'outputs' / f'{base["name"]}__ablation'
    out.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(rows)
    if 'v3_noreid' in names and 'v3_full' in names:
        a0 = t.loc[t['variante'] == LABEL['v3_noreid'], 'IDs crudos'].iloc[0]
        t['reducción IDs vs sin Re-ID (%)'] = ((1 - t['IDs crudos'] / a0) * 100).round(1)
    t.to_csv(out / 'table.csv', index=False)
    json.dump(summ, open(out / 'summary.json', 'w'), indent=2)

    num = lambda x: (f'{x:.1f}'.replace('.', '{,}') if isinstance(x, float) else str(x))
    cols = list(t.columns)
    L = ['\\begin{table}[H]', '\\centering', '\\small',
         '\\begin{tabular}{l' + 'c' * (len(cols) - 1) + '}', '\\toprule',
         ' & '.join(f'\\textbf{{{c.replace("%", chr(92) + "%")}}}' for c in cols) + ' \\\\', '\\midrule']
    for _, r in t.iterrows():
        L.append(' & '.join(num(r[c]) if c != cols[0] else str(r[c]) for c in cols) + ' \\\\')
    L += ['\\bottomrule', '\\end{tabular}',
          f'\\caption{{\\textbf{{Ablación del tracker}} sobre {a.minutes:g}\\,min de {base["home_team"]} vs. {base["away_team"]}.}}',
          '\\label{tab:ablation_tracker}', '\\end{table}']
    open(out / 'table.tex', 'w', encoding='utf-8').write('\n'.join(L))
    print('\n' + t.to_string(index=False))
    print(f'\n[ok] {out}')


if __name__ == '__main__':
    main()
