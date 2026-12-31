"""
portada.py — la página ABRIR.html del ZIP (lista de partidos) y la barra para moverse entre informes.
"""
import html
import json

MESES = 'enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre'.split()
E = html.escape


def datos_informe(texto):
    """El bloque de datos que el informe lleva dentro (`const D = {...}`)."""
    return json.JSONDecoder().raw_decode(texto, texto.index('const D = ') + len('const D = '))[0]


def _fecha(f):
    try:
        a, m, d = f.split('-')
        return f'{int(d)} de {MESES[int(m) - 1]} de {a}'
    except (ValueError, IndexError):
        return f


def _dominancia(D):
    """La misma gráfica que el informe, en SVG: media por minuto, arriba el local y abajo el visitante."""
    v, k, c = D['series']['dom_smooth'], round(60 / D['binS']), D['colors']
    pts = []
    for m in range((len(v) + k - 1) // k):
        t = [x for x in v[m * k:(m + 1) * k] if x is not None]
        pts.append((m + .5, sum(t) / len(t) if t else 0))
    total, medio = D['total'], D.get('half1')
    W, H = 400, 34
    X = lambda m: 16 + m / total * (W - 24)
    esc = H / max([.2] + [abs(y) for _, y in pts])
    uid = f'd{abs(hash((D["title"], total)))}'
    partes = [f'<clipPath id="{uid}a"><rect x="0" y="0" width="{W}" height="{H}"/></clipPath>'
              f'<clipPath id="{uid}b"><rect x="0" y="{H}" width="{W}" height="{H}"/></clipPath>']
    tramos = [(0, medio), (medio, total)] if medio else [(0, total)]
    for i, (m0, m1) in enumerate(tramos):
        x0, x1 = X(m0) + (4 if i else 0), X(m1) - (4 if i < len(tramos) - 1 else 0)
        q = [(m, y) for m, y in pts if m0 < m <= m1]
        if not q:
            continue
        linea = ' '.join(f'{X(m):.1f},{H - y * esc:.1f}' for m, y in q)
        area = f'{x0:.1f},{H} {x0:.1f},{H - q[0][1] * esc:.1f} {linea} {x1:.1f},{H - q[-1][1] * esc:.1f} {x1:.1f},{H}'
        for color, y, lado in ((c['home'], 0, 'a'), (c['away'], H, 'b')):
            partes.append(f'<rect x="{x0:.1f}" y="{y}" width="{x1 - x0:.1f}" height="{H}" fill="{color}" opacity=".22"/>'
                          f'<polygon points="{area}" fill="{color}" clip-path="url(#{uid}{lado})"/>')
    for color, y in ((c['home'], H / 2), (c['away'], H * 1.5)):
        partes.append(f'<circle cx="6" cy="{y}" r="5" fill="{color}" stroke="#8a93a0"/>')
    if medio:
        x = X(medio)
        partes.append(f'<rect x="{x - 1.5:.1f}" y="0" width="3" height="{2 * H}" style="fill:var(--ink)"/>'
                      f'<text x="{x:.1f}" y="-3" text-anchor="middle" font-size="8" font-weight="700" style="fill:var(--ink)">DESCANSO</text>')
    ultimo = -99
    for g in D.get('goals', []):
        x = max(X(g['min']), ultimo + 12)
        ultimo = x
        color = c[g['team']]
        partes.append(f'<g><title>{E(str(g["score"]))} · min {E(str(g["label"]))}</title>'
                      f'<circle cx="{x:.1f}" cy="{2 * H + 9}" r="5.5" fill="#fff" stroke="{color}" stroke-width="1.8"/>'
                      f'<circle cx="{x:.1f}" cy="{2 * H + 9}" r="2.2" fill="{color}"/></g>')
    return f'<svg viewBox="0 -11 {W} {2 * H + 28}" width="100%" role="img" aria-label="Dominancia minuto a minuto">{"".join(partes)}</svg>'


def _tarjeta(p):
    D, c = p['D'], p['D']['colors']
    return f"""<a class="card" href="{p['carpeta']}/informe/index.html" >
<div class="meta"><span>{E(_fecha(p['fecha']))}</span><span>{E(p['competicion'])}</span></div>
<div class="res"><div class="eq"><i style="background:{c['home']}"></i>{E(p['local'])}</div>
<div class="mar">{E(p['gl'])}<em>–</em>{E(p['gv'])}</div>
<div class="eq"><i style="background:{c['away']}"></i>{E(p['visitante'])}</div></div>
<div class="et">Dominancia minuto a minuto</div>{_dominancia(D)}
<div class="ir">Ver informe →</div></a>"""


def portada(partidos):
    """`partidos`: lista de dicts, ya ordenada del más reciente al más antiguo."""
    goles = sum(int(p['gl']) + int(p['gv']) for p in partidos)
    return f"""<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Partidos analizados</title><style>
:root{{--bg:#f3f5f8;--card:#fff;--ink:#14171c;--mute:#5d6674;--line:#dde1e7;--accent:#0b6bcb}}
@media (prefers-color-scheme:dark){{:root{{--bg:#0e1116;--card:#171b22;--ink:#e8ebf0;--mute:#9aa4b2;--line:#2a313c;--accent:#5aa6ff}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}}
header{{background:linear-gradient(135deg,#12351f,#2f7d46);color:#fff;padding:36px 16px 64px}}
.in{{max-width:980px;margin:0 auto}}h1{{margin:0;font-size:2rem;letter-spacing:-.02em}}header p{{margin:6px 0 0;opacity:.85}}
main{{max-width:980px;margin:-40px auto 40px;padding:0 16px;display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:16px}}
.card{{display:block;background:var(--card);border:1px solid var(--line);border-radius:16px;padding:16px 18px;color:inherit;text-decoration:none;box-shadow:0 4px 14px rgba(0,0,0,.07);transition:transform .12s,box-shadow .12s}}
.card:hover,.card:focus-visible{{transform:translateY(-3px);box-shadow:0 10px 26px rgba(0,0,0,.16)}}
.meta{{display:flex;justify-content:space-between;gap:8px;font-size:.78rem;color:var(--mute)}}
.res{{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;gap:10px;margin:14px 0}}
.eq{{text-align:center;font-weight:650}}.eq i{{display:block;width:26px;height:26px;border-radius:50%;margin:0 auto 6px;border:2px solid var(--line)}}
.mar{{font-size:2.3rem;font-weight:750;white-space:nowrap;font-variant-numeric:tabular-nums}}.mar em{{font-style:normal;color:var(--mute);padding:0 8px}}
.et{{font-size:.75rem;color:var(--mute);margin-bottom:4px}}svg{{display:block}}
.ir{{margin-top:12px;text-align:right;color:var(--accent);font-weight:600;font-size:.9rem}}
footer{{max-width:980px;margin:0 auto 32px;padding:0 16px;color:var(--mute);font-size:.8rem}}
</style></head><body>
<header><div class="in"><h1>Partidos analizados</h1><p>{len(partidos)} partidos · {goles} goles · análisis táctico con cámara VEO</p></div></header>
<main>{''.join(_tarjeta(p) for p in partidos)}</main>
<footer>En cada gráfica, hacia arriba domina el local y hacia abajo el visitante; los balones son los goles. Los datos salen de un seguimiento automático: sirven para comparar, no son medidas exactas.</footer>
</body></html>"""


def con_navegacion(texto):
    """Pone en el menú del informe el enlace para volver a la lista."""
    assert '<!--volver-->' in texto, 'informe antiguo: repite la etapa informe'
    return texto.replace('<!--volver-->', '<a class="volver" href="../../ABRIR.html">← Todos los partidos</a>', 1)
