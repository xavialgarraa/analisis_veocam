"""
separar_camaras.py — comprueba un panorámico VEO (dos lentes apiladas) y lo separa en dos vídeos.

    python separar_camaras.py partido_pan.mp4                 -> partido_pan_cam_arriba.mp4 y partido_pan_cam_abajo.mp4
    python separar_camaras.py partido_pan.mp4 --comprobar     solo mira que el archivo esté entero
    python separar_camaras.py partido_pan.mp4 --segundos 20   solo el principio

El análisis NO lo necesita: run_match.py lee directamente el vídeo apilado.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def datos(p):
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height,codec_name:format=duration',
                        '-of', 'json', str(p)], capture_output=True, text=True, encoding='utf-8', errors='replace')
    try:
        j = json.loads(r.stdout); s = j['streams'][0]
        return {'w': s['width'], 'h': s['height'], 'codec': s['codec_name'], 'dur': float(j['format']['duration'])}
    except (ValueError, KeyError, IndexError):
        sys.exit(f'No puedo leer {p.name}: está incompleto o no es un vídeo. {r.stderr.strip()[:200]}')


def comprobar(p):
    d = datos(p)
    if d['w'] != d['h'] or d['h'] % 4:
        sys.exit(f'{p.name} no es el panorámico de dos cámaras: mide {d["w"]} x {d["h"]} y tiene que ser cuadrado (2048 x 2048).')
    # un archivo cortado conserva la duración en la cabecera, pero no se puede decodificar cerca del final
    for t in (0, d['dur'] / 2, max(0, d['dur'] - 5)):
        r = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-ss', f'{t:.2f}', '-i', str(p), '-frames:v', '1', '-f', 'framemd5', '-'],
                           capture_output=True, text=True, encoding='utf-8', errors='replace')
        if r.returncode or not any(l and l[0] != '#' for l in r.stdout.splitlines()):
            sys.exit(f'{p.name} está cortado o dañado: no hay imagen en el minuto {t / 60:.1f} de {d["dur"] / 60:.1f}.')
    print(f'{p.name}: correcto, {d["w"]} x {d["h"]}, {d["dur"] / 60:.1f} min, {d["codec"]}', flush=True)
    return d


def separar(p, d, segundos=None):
    fin = [p.with_name(f'{p.stem}_cam_{x}.mp4') for x in ('arriba', 'abajo')]
    ya = [f.name for f in fin if f.exists()]
    if ya: sys.exit(f'Ya existe {" y ".join(ya)}. No lo sobrescribo: muévelo o bórralo antes.')
    dur = min(segundos or d['dur'], d['dur'])
    hace_falta = p.stat().st_size * dur / d['dur'] * 2                      # a crf 17 puede ocupar más que el original
    if shutil.disk_usage(p.parent).free < hace_falta: sys.exit(f'No hay sitio: hacen falta unos {hace_falta / 1e9:.0f} GB libres.')
    tmp = [f.with_name(f.stem + '.parcial.mp4') for f in fin]
    w, h = d['w'], d['h'] // 2
    cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-y', '-i', str(p), '-filter_complex',
           f'[0:v]split=2[a][b];[a]crop={w}:{h}:0:0[x];[b]crop={w}:{h}:0:{h}[y]', '-progress', 'pipe:1']
    for et, t in zip('xy', tmp):
        cmd += ['-map', f'[{et}]', '-t', str(dur), '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '17', '-pix_fmt', 'yuv420p', '-an', str(t)]
    q = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, encoding='utf-8', errors='replace')
    for l in q.stdout:
        k, _, v = l.strip().partition('=')
        if k == 'out_time_us' and v.isdigit(): print(f'[proc] separando cámaras: {min(100, int(v) / 1e4 / dur):.0f} %', flush=True)
    if q.wait(): sys.exit('ffmpeg ha fallado; los archivos .parcial.mp4 no sirven.')
    for t, f in zip(tmp, fin): t.rename(f); print(f'Creado {f}', flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('video', type=Path)
    a.add_argument('--comprobar', action='store_true'); a.add_argument('--segundos', type=float)
    a = a.parse_args()
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'): sys.exit('Falta ffmpeg. Instálalo con:  winget install Gyan.FFmpeg')
    if not a.video.is_file(): sys.exit(f'No existe {a.video}')
    d = comprobar(a.video)
    if not a.comprobar: separar(a.video, d, a.segundos)
