"""
calibrar_clics.py — calibración manual del campo a partir de unos pocos clics (la usa app_partido.py).

Las dos cámaras de VEO van en el mismo cuerpo, así que basta UNA pose para las dos imágenes: con 6 marcas o más, repartidas entre
la cámara A (izquierda) y la B (derecha), se obtienen la posición de la cámara y las medidas del campo. Después las líneas se
ajustan solas a las del césped (`auto_homography.polish`); si ese ajuste se aleja de los clics, se descarta.

    python calibrar_clics.py --setup outputs/<name>/setup --clics clics.json [--length 100 --width 64]
    clics.json: {"A": {"centro": [u, v], ...}, "B": {...}}     píxeles sobre la imagen corregida (2048 x 1024)

Escribe los mismos ficheros que la calibración automática (auto_H_cam*.npy, auto_overlay_*.jpg, auto_homography.json), con veredicto MANUAL.
"""
import argparse
import json
from pathlib import Path

A_D, A_W, G_D, G_W, PEN, R = 16.5, 40.32, 5.5, 18.32, 11.0, 9.15
# clave: (nombre, x = a + b·largo, y = c + d·ancho). y = 0 es la banda LEJANA; x = 0, la portería de la izquierda
MARCAS = {
    'esq_il': ('Esquina izquierda, banda lejana', 0, 0, 0, 0), 'esq_ic': ('Esquina izquierda, banda cercana', 0, 0, 0, 1),
    'esq_dl': ('Esquina derecha, banda lejana', 0, 1, 0, 0), 'esq_dc': ('Esquina derecha, banda cercana', 0, 1, 0, 1),
    'med_l': ('Línea central con la banda lejana', 0, .5, 0, 0), 'med_c': ('Línea central con la banda cercana', 0, .5, 0, 1),
    'centro': ('Punto central', 0, .5, 0, .5), 'cir_l': ('Círculo central con la línea central, lado lejano', 0, .5, -R, .5),
    'cir_c': ('Círculo central con la línea central, lado cercano', 0, .5, R, .5),
    'cir_i': ('Círculo central, extremo izquierdo', -R, .5, 0, .5), 'cir_d': ('Círculo central, extremo derecho', R, .5, 0, .5),
}
for _s, _n, _k, _g in (('i', 'izquierda', 0, 1), ('d', 'derecha', 1, -1)):
    for _t, _m, _q in (('l', 'lejana', -1), ('c', 'cercana', 1)):
        MARCAS |= {f'ag_{_s}{_t}': (f'Área grande {_n}, esquina {_m}', _g * A_D, _k, _q * A_W / 2, .5),
                   f'agf_{_s}{_t}': (f'Área grande {_n} con la línea de fondo, {_m}', 0, _k, _q * A_W / 2, .5),
                   f'ap_{_s}{_t}': (f'Área pequeña {_n}, esquina {_m}', _g * G_D, _k, _q * G_W / 2, .5),
                   f'apf_{_s}{_t}': (f'Área pequeña {_n} con la línea de fondo, {_m}', 0, _k, _q * G_W / 2, .5)}
    MARCAS[f'pen_{_s}'] = (f'Punto de penalti {_n[:-1]}o' if _s == 'i' else 'Punto de penalti derecho', _g * PEN, _k, 0, .5)


def metros(k, L, W):
    _, a, b, c, d = MARCAS[k]
    return a + b * L, c + d * W


def resolver(clics, L=None, W=None):
    """clics {'A': {marca: (u, v)}, 'B': ...} -> (p de auto_homography, error por marca en px)."""
    import numpy as np
    from scipy.optimize import least_squares
    import auto_homography as ah
    import veo_geometry as vg
    it = [(c, k, np.asarray(uv, float)) for c in 'AB' for k, uv in clics.get(c, {}).items()]
    if len(it) < 4:
        raise SystemExit('[clics] hacen falta al menos 4 marcas (mejor 6 o más, entre las dos cámaras)')
    fix = lambda q: np.r_[q[:6], L or q[6], W or q[7], q[8:]]

    def err(p):
        out = []
        for c in 'AB':
            j = [(k, uv) for c2, k, uv in it if c2 == c]
            if j:
                xy = np.array([metros(k, p[6], p[7]) for k, _ in j])
                out.append(np.nan_to_num(vg.project(ah.make_P(p, c), xy) - np.array([uv for _, uv in j]), nan=3000.))
        return np.concatenate(out)

    # las medidas y la lente solo se mueven si los clics lo piden
    f = lambda q: np.r_[err(fix(q)).ravel() / 3, (q[6] - 102) / 6, (q[7] - 64) / 6, ah.lens_prior(q, 3)]
    best = None
    for h in (4, 8, 14):
        for back in (4, 15):
            s = np.r_[0, 0, 0, (L or 102) / 2, back, h, L or 102, W or 64, ah.LENS_DR0, .99]
            r = least_squares(f, s, x_scale=ah.X_SCALE[:12], loss='soft_l1', f_scale=5., max_nfev=300)
            if best is None or r.cost < best.cost: best = r
    p = fix(best.x)
    return p, {f'{c}:{k}': float(np.hypot(*e)) for (c, k, _), e in zip(it, err(p))}


def main():
    import cv2
    import numpy as np
    import auto_homography as ah
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--setup', required=True); ap.add_argument('--clics', required=True)
    ap.add_argument('--length', type=float); ap.add_argument('--width', type=float)
    a = ap.parse_args()
    sd = Path(a.setup)
    clics = json.load(open(a.clics, encoding='utf-8'))
    z = np.load(sd / 'auto_lines.npz')
    ev = {c: (z[f'E{c}'].astype(np.float32), z[f'G{c}'], z[f'M{c}']) for c in 'AB'}
    p, e = resolver(clics, a.length, a.width)
    rms = lambda d: float(np.sqrt(np.mean(np.square(list(d.values())))))
    motivos, q = [], {}
    try:                                                          # ajuste fino a las líneas reales, partiendo de los clics
        import veo_geometry as vg
        masks = ah.build_masks(ev); ridge = ah.ridge_image(ev, masks); L, W = a.length, a.width
        dist = lambda p2: {k: float(np.hypot(*(vg.project(ah.make_P(p2, k[0]), [metros(k[2:], p2[6], p2[7])])[0] - clics[k[0]][k[2:]]))) for k in e}
        cand = []
        for s in (p, ah.refine(p, masks, L, W, n_px=1200)[0], ah.refine(p, masks, L, W, n_px=1200, tols=(40., 20., 8., 3.))[0]):
            s = ah.polish(s, ridge, L, W, windows=(24, 16, 10, 6), w_out=.15)[0]      # primero mandan las líneas interiores
            for s2 in (s, ah.rescan_outer(s, ridge, L, W)):
                p2, q2 = ah.polish(s2, ridge, L, W, windows=(8, 5, 3, 3)); e2 = dist(p2)
                if np.isfinite(list(e2.values())).all() and rms(e2) < rms(e) + 6 and q2['match_inner'] > .4:
                    cand.append((.65 * q2['match_inner'] + .35 * q2['match_outer'] - .05 * q2['rms_px'] - .01 * rms(e2), p2, e2, q2))
        if cand:
            _, p2, e2, q2 = max(cand, key=lambda t: t[0])
            p, e, q = p2, e2, q2
        else:
            motivos.append('las líneas del césped no se ven bastante para el ajuste fino: manda lo que has marcado')
    except Exception as x:
        motivos.append(f'sin ajuste fino ({x})')
    malos = [f'{MARCAS[k[2:]][0]} (cámara {k[0]}, {v:.0f} px)' for k, v in e.items() if v > max(12, 3 * np.median(list(e.values())))]
    if malos: motivos.append('revisa estas marcas, no cuadran con las demás: ' + '; '.join(malos))
    old = sd / 'auto_homography.json'
    if old.exists() and json.load(open(old, encoding='utf-8')).get('verdict') != 'MANUAL':    # se guarda la automática, por si se quiere volver
        for n in ('auto_homography.json', 'auto_H_camA.npy', 'auto_H_camB.npy'):
            if (sd / n).exists(): (sd / n.replace('auto_', 'previa_', 1)).write_bytes((sd / n).read_bytes())
    for c in 'AB':
        H = np.linalg.inv(ah.make_P(p, c)[:, [0, 1, 3]]); np.save(sd / f'auto_H_cam{c}.npy', H / H[2, 2])
        cv2.imwrite(str(sd / f'auto_overlay_{c}.jpg'), ah.overlay(ev[c][2], p, c))
    rep = {'verdict': 'MANUAL', 'motivos': motivos, 'length': round(float(p[6]), 2), 'width': round(float(p[7]), 2), 'camera_x': round(float(p[3]), 2),
           'camera_back': round(float(p[4]), 2), 'camera_height': round(float(p[5]), 2), 'clics_px': {k: round(v, 1) for k, v in e.items()},
           'clics_rms_px': round(rms(e), 2), **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in q.items()}, 'params': np.asarray(p).tolist()}
    json.dump(rep, open(old, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    json.dump(clics, open(sd / 'clics.json', 'w', encoding='utf-8'), indent=1)
    seg = sd / 'auto_segments.json'                               # la cámara se movió: las otras posiciones se deducen de lo marcado
    if seg.exists():
        z2 = json.load(open(seg, encoding='utf-8')); H0 = {c: np.load(sd / f'auto_H_cam{c}.npy') for c in 'AB'}
        for k, x in enumerate(z2['positions']):
            for c, key in (('A', 'Ha'), ('B', 'Hb')):
                H = H0[c] if k == z2['main'] or x['M'][c] is None else H0[c] @ np.array(x['M'][c])
                x[key] = (H / H[2, 2]).tolist()
            x['params'] = rep['params']; x['como'] = 'principal' if k == z2['main'] else 'deducida'
        json.dump(z2, open(seg, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
        for f in sd.glob('auto_overlay_pos*.jpg'): f.unlink()
    print(f'[clics] campo {rep["length"]:.1f} x {rep["width"]:.1f} m | error medio de las marcas {rep["clics_rms_px"]:.1f} px'
          + (f' | líneas interiores encontradas {100 * q["match_inner"]:.0f} %' if q else ''))
    for m in motivos: print('[AVISO]', m)


if __name__ == '__main__':
    main()
