"""
match_video.py — grabación completa del partido (un archivo por parte, sin el descanso) con las marcas de match_overlay.

    python match_video.py configs/mi_partido.yaml   ->  outputs/<name>/video_completo/{primera,segunda}_parte.mp4

Se hace por tramos de 5 minutos: si se corta, al repetir sigue donde estaba.
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRAMO_S = 300


def main(conf):
    import match_overlay
    import run_match as rm
    cfg = rm.load_config(conf)
    od = Path(rm.out_dir(cfg))
    flag = od / '_rehaciendo'                              # se está recalculando el partido: esperar (máx. 4 h)
    while flag.exists() and time.time() - flag.stat().st_mtime < 4 * 3600:
        time.sleep(60)
    d = rm.load_records(cfg)
    fps, iv = d['fps'], d['meta']['match_intervals']
    out = od / 'video_completo'
    out.mkdir(exist_ok=True)
    for nombre, (s, e) in zip(('primera_parte', 'segunda_parte'), iv):
        parte(cfg, od, d, out, nombre, s, e, fps)


def parte(cfg, od, d, out, nombre, s, e, fps):
    import match_overlay
    final = out / f'{nombre}.mp4'
    if final.exists():
        print('[ok] ya estaba', final)
        return
    n = int(TRAMO_S * fps)
    wins = [(f, min(n, e - f)) for f in range(s, e, n)]
    parts = []
    for i, (f0, k) in enumerate(wins):
        p = out / f'{nombre}_{i:02d}.mp4'
        parts.append(p)
        if p.exists():
            continue
        t = time.time()
        tmp = out / f'_tmp_{nombre}_{i:02d}.mp4'
        match_overlay.render(cfg, ROOT, od, d, f0, k, tmp, preset='veryfast', crf=28, min_track=0)
        tmp.replace(p)
        print(f'[video] {nombre} tramo {i + 1}/{len(wins)}: {time.time() - t:.0f} s', flush=True)
    lst = out / 'lista.txt'
    lst.write_text(''.join(f"file '{p.name}'\n" for p in parts), encoding='utf-8')
    subprocess.run([shutil.which('ffmpeg'), '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', str(lst),
                    '-c', 'copy', '-movflags', '+faststart', str(out / f'_tmp_{nombre}.mp4')], check=True)
    (out / f'_tmp_{nombre}.mp4').replace(final)
    for p in parts + [lst]:
        p.unlink()
    print(f'[ok] {final}  ({final.stat().st_size / 1e9:.1f} GB)')


if __name__ == '__main__':
    main(sys.argv[1])
