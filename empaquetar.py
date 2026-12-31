"""
empaquetar.py — un ZIP con los informes de varios partidos, para verlos en cualquier ordenador sin instalar nada.

    python empaquetar.py banyoles_v5 figueres_v5 ...   ->  entrega/partidos_analizados.zip
"""
import json
import re
import sys
import unicodedata
import zipfile
from pathlib import Path

import yaml

import portada

ROOT = Path(__file__).resolve().parent
RAIZ = 'partidos_analizados'

LEEME = """CÓMO VER LOS PARTIDOS ANALIZADOS

1. Descomprime el ZIP entero: botón derecho > «Extraer todo». No lo abras desde dentro del ZIP: los vídeos no se verían.
2. Entra en la carpeta «partidos_analizados» y haz doble clic en ABRIR.html.
3. Se abre en el navegador (Chrome o Edge). No hace falta internet ni instalar nada.

En cada informe:
- Arriba: marcador, goles y botones Partido / 1.ª parte / 2.ª parte.
- «Lectura del partido»: resumen redactado por Claude a partir de los datos. Las causas son hipótesis: revisadlas en vídeo.
- «Más datos»: físico, llegadas y evolución cada 15 minutos.
- «Repetición táctica»: las posiciones en el campo, segundo a segundo.
- «Goles y momentos en vídeo»: los clips.
- «Partido completo»: la 1.ª y la 2.ª parte enteras (solo en el ZIP grande).

Qué fiabilidad tiene
- Es seguimiento automático con la cámara VEO, no GPS: el físico sirve para comparar equipos y partes, no como cifra exacta.
- La posesión solo aparece cuando el balón se detecta lo bastante.
- Los números de jugador (ID) no son dorsales.

Los vídeos muestran a los jugadores: compartidlo solo con quien deba verlos.
"""


def limpio(s):
    s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode()
    return re.sub(r'[^A-Za-z0-9.-]+', '_', s).strip('_')


def main(names, video=True):
    dest = ROOT / 'entrega'
    dest.mkdir(exist_ok=True)
    out = dest / (f'{RAIZ}.zip' if video else f'{RAIZ}_sin_grabaciones.zip')
    partidos = []
    for n in names:
        cfg = yaml.safe_load(open(ROOT / 'configs' / f'{n}.yaml', encoding='utf-8'))
        od = ROOT / 'outputs' / n
        ex = json.load(open(od / 'metrics' / 'extra.json', encoding='utf-8'))
        tac = json.load(open(od / 'metrics' / 'summary.json', encoding='utf-8'))['total']['tactical']
        gl, gv = ex['marcador'].split('-')
        fecha = str(cfg.get('date') or '')
        texto = (od / 'informe' / 'index.html').read_text(encoding='utf-8')
        partidos.append({'n': n, 'od': od, 'fecha': fecha, 'gl': gl, 'gv': gv, 'local': cfg['home_team'],
                         'visitante': cfg['away_team'], 'competicion': cfg.get('competition') or '',
                         'carpeta': limpio(f"{fecha}_{cfg['home_team']}_{ex['marcador']}_{cfg['away_team']}"),
                         'territorio': tac.get('territory_home_pct'), 'texto': texto, 'D': portada.datos_informe(texto)})
    partidos.sort(key=lambda p: p['fecha'], reverse=True)
    paginas = {f'{RAIZ}/ABRIR.html': portada.portada(partidos)}
    for p in partidos:
        paginas[f"{RAIZ}/{p['carpeta']}/informe/index.html"] = portada.con_navegacion(p['texto'])
    with zipfile.ZipFile(dest / f'{RAIZ}_solo_html.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for nombre, texto in paginas.items():           # para pegar encima de una carpeta ya descomprimida
            z.writestr(nombre, texto)
    with zipfile.ZipFile(out, 'w') as z:
        for p in partidos:
            od, carpeta = p['od'], p['carpeta']
            ficheros = sorted((od / 'figures').glob('*.png'))
            if (od / 'informe_ia.md').exists():
                ficheros.append(od / 'informe_ia.md')
            idx = od / 'clips' / 'index.json'
            if idx.exists():
                ficheros += [od / 'clips' / c['file'] for c in json.load(open(idx, encoding='utf-8'))]
            if video:
                ficheros += sorted((od / 'video_completo').glob('*_parte.mp4'))
            for f in ficheros:
                z.write(f, f'{RAIZ}/{carpeta}/{f.relative_to(od).as_posix()}',
                        compress_type=zipfile.ZIP_STORED if f.suffix in ('.mp4', '.png') else zipfile.ZIP_DEFLATED)
            print(f'[zip] {carpeta}: {len(ficheros) + 1} ficheros')
        for nombre, texto in paginas.items():
            z.writestr(nombre, texto, compress_type=zipfile.ZIP_DEFLATED)
        z.writestr(f'{RAIZ}/LEEME.txt', LEEME.replace('\n', '\r\n'), compress_type=zipfile.ZIP_DEFLATED)
    print(f'[ok] {out}  ({out.stat().st_size / 1e6:.0f} MB)')


if __name__ == '__main__':
    main(sys.argv[1:])
    main(sys.argv[1:], video=False)                 # copia ligera, para enviar
