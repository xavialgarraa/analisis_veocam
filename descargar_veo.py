"""
descargar_veo.py — baja el vídeo panorámico y el normal de un partido de VEO.

    python descargar_veo.py <enlace del partido> --pano <URL panorámica> [--std <URL normal>] [--dir data/videos]

El normal se pide a la API de VEO sin sesión (si falla, se usa --std). El panorámico solo lo recibe tu sesión del navegador:
su URL se copia con el marcador «Veo URLs» y caduca. Solo necesita la biblioteca estándar; repetir el comando reanuda.
"""
import argparse
import json
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

CDN = 'https://c.veocdn.com/'
AGENTE = {'User-Agent': 'analizar-partido/1.0'}


def abrir(url, cabeceras=None):
    return urllib.request.urlopen(urllib.request.Request(url, headers={**AGENTE, **(cabeceras or {})}), timeout=60)


def url_normal(partido):
    try:
        with abrir(f'https://app.veo.co/api/app/matches/{partido}/videos/') as r:
            return next((v['url'] for v in json.load(r) if v.get('render_type') == 'standard'), None)
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f'La API de VEO no ha respondido ({e}); uso la URL del marcador.')


def bajar(url, destino, nombre):
    """Descarga a destino.part y renombra al terminar. Reanuda si ya hay un trozo."""
    if destino.exists():
        print(f'{destino.name} ya está descargado.')
        return
    parte = destino.with_name(destino.name + '.part')
    ya = parte.stat().st_size if parte.exists() else 0
    try:
        r = abrir(url, {'Range': f'bytes={ya}-'} if ya else None)
    except urllib.error.HTTPError as e:
        if e.code == 416 and (e.headers.get('Content-Range') or '').endswith(f'/{ya}'):
            parte.replace(destino)
            return
        sys.exit(f'VEO responde {e.code} al pedir el vídeo {nombre}.' + (' La URL habrá caducado: vuelve a pulsar el marcador.' if e.code == 403 else ''))
    with r:
        if r.status != 206: ya = 0
        total = ya + int(r.headers['Content-Length'])
        libre = shutil.disk_usage(destino.parent).free
        if total - ya > libre - 1e9: sys.exit(f'No cabe: faltan {(total - ya) / 1e9:.1f} GB y quedan {libre / 1e9:.1f} GB libres.')
        hecho, aviso = ya, 0.0
        with open(parte, 'ab' if ya else 'wb') as f:
            while True:
                trozo = r.read(1 << 20)
                if not trozo: break
                f.write(trozo)
                hecho += len(trozo)
                if time.time() - aviso > 2:
                    aviso = time.time()
                    print(f'[proc] {nombre}: {100 * hecho / total:.1f} % de {total / 1e9:.2f} GB', flush=True)
    if hecho != total: sys.exit(f'La descarga del vídeo {nombre} se ha cortado. Repítela para reanudarla.')
    parte.replace(destino)
    print(f'{destino.name} descargado ({total / 1e9:.2f} GB).')


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser(description='Baja los vídeos de un partido de VEO')
    ap.add_argument('enlace')
    ap.add_argument('--pano', required=True)
    ap.add_argument('--std')
    ap.add_argument('--dir', default=str(Path(__file__).resolve().parent / 'data' / 'videos'))
    a = ap.parse_args()
    m = re.match(r'^https://app\.veo\.co/matches/([\w-]+)/?$', a.enlace.strip())
    if not m: sys.exit('El enlace no es de un partido de VEO.')
    partido = m[1]
    std = url_normal(partido) or a.std
    if not (a.pano.startswith(CDN) and '/panorama/' in a.pano): sys.exit('La URL panorámica no es válida.')
    if not (std and std.startswith(CDN)): sys.exit('No tengo la URL del vídeo normal.')
    grabacion = lambda u: u[len(CDN):].split('/')[0]
    if grabacion(std) != grabacion(a.pano): sys.exit('La URL panorámica es de otro partido: pulsa el marcador en la página de este.')
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    bajar(a.pano, d / f'{partido}_panorama.mp4', 'panorámico')
    bajar(std, d / f'{partido}_standard.mp4', 'normal')


if __name__ == '__main__':
    main()
