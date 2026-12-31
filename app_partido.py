"""
app_partido.py — aplicación de escritorio para analizar un partido de principio a fin (se abre con «Analizar partido.bat»).

  1 Partido    enlace de VEO, vídeos y equipos          4 Tiempos     saques y finales + comprobación de equipos
  2 Campo      calibración automática, o con clics      5 Análisis    detección, seguimiento, métricas, clips e informe
  3 Quién      porteros, equipos y árbitro               6 Resultados  informe, carpeta para entregar y corrección de goles

No calcula nada: escribe `configs/<name>.yaml` y lanza las etapas de `run_match.py` en otro proceso, así que todo lo que hace la
app se puede repetir por línea de comandos. Se puede cerrar y volver a abrir: cada paso sabe qué hay hecho en `outputs/<name>/`.
"""
import ctypes
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
import unicodedata
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import yaml
from PIL import Image, ImageTk

import calibrar_clics as cc

ROOT = Path(__file__).resolve().parent
PY = [sys.executable.replace('pythonw.exe', 'python.exe'), '-X', 'utf8', '-u']
NOWIN = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
URL_VEO = re.compile(r'^https://app\.veo\.co/matches/([\w-]+)/?$')

BG, PANEL, CARD, LINE = '#10161d', '#0b1016', '#18212b', '#2a3643'
TXT, SUB, ACC, OK, WARN, BAD = '#e8edf2', '#93a1af', '#3ddc84', '#3ddc84', '#ffc857', '#ff6b6b'
COLORES = {'rojo': '#d62839', 'granate': '#7b1e2b', 'naranja': '#f77f00', 'amarillo': '#ffd60a', 'amarillo_neon': '#d4ff00', 'lima': '#b5e61d',
           'verde': '#2a9d4a', 'turquesa': '#2ec4b6', 'celeste': '#7cc6ff', 'azul': '#1d5fd0', 'azul_marino': '#1b2a56', 'lila': '#b58cff',
           'morado': '#7a3fc0', 'rosa': '#ff7eb6', 'negro': '#111111', 'gris': '#8d949b', 'blanco': '#f4f4f4'}
ROLES = [('', 'No lo sé / ignorar'), ('home', 'Local'), ('away', 'Visitante'), ('referee', 'Árbitro'),
         ('gk_home', 'Portero local'), ('gk_away', 'Portero visitante')]
PASOS = ['Partido', 'Campo', 'Quién es quién', 'Tiempos', 'Análisis', 'Resultados']
# minutos aproximados de cada etapa en este portátil: reparten la barra cuando se encadenan varias
PESOS = {'detect': 60, 'ball': 120, 'track': 4, 'metrics': 2, 'figures': 2, 'clips': 5, 'informe': 1, 'report': 3}


def porcentaje(t):
    """Lo que lleva la tarea en marcha según una línea de avance (0-100), o None."""
    v = [float(x) for x in re.findall(r'(\d+(?:\.\d+)?) ?%', t)]
    if not v: return None
    if '[paralelo]' in t: return sum(v) / len(v)                       # las dos partes a la vez
    if 'panorámico:' in t: return .64 * v[0]                            # descarga: 7,7 GB de 12
    if 'normal:' in t: return 64 + .36 * v[0]
    return v[0]


# ───────────────────────── utilidades sin ventana ─────────────────────────
def slug(s):
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'[^a-z0-9]+', '_', s).strip('_')


def datos_del_enlace(url):
    """20260927-palamos-vs-ue-can-gibert-vb04d599 -> fecha, equipos (si el enlace los separa con «vs»)."""
    m = URL_VEO.match(url.strip())
    if not m: return None
    s = re.sub(r'-v[0-9a-f]{6,}$', '', m[1])
    d = {}
    f = re.match(r'(20\d\d)(\d\d)(\d\d)-(.*)', s)
    if f: d['date'], s = f'{f[1]}-{f[2]}-{f[3]}', f[4]
    if '-vs-' in s:
        d['home_team'], d['away_team'] = (' '.join(w.upper() if len(w) <= 2 else w.capitalize() for w in t.split('-')) for t in s.split('-vs-', 1))
    return d


def poner_clave(texto, clave, valor):
    """Cambia una clave de primer nivel del YAML sin tocar el resto ni los comentarios. valor None = quitarla."""
    linea = '' if valor is None else f'{clave}: ' + yaml.safe_dump(valor, default_flow_style=True, allow_unicode=True, width=10 ** 6).replace('\n...', '').strip() + '\n'
    pat = re.compile(rf'^{re.escape(clave)}:.*\n?(?:(?:[ \t]+|- ).*\n?)*', re.M)
    if pat.search(texto): return pat.sub(lambda m: linea, texto, count=1)
    return texto + ('' if not texto or texto.endswith('\n') else '\n') + linea


def mmss(minutos):
    s = int(round(minutos * 60))
    return f'{s // 60}:{s % 60:02d}'


def a_minutos(t):
    """«51:35», «1:07:39» o «51,58» -> minutos"""
    t = t.strip().replace(',', '.')
    if ':' not in t: return float(t)
    v = [float(x) for x in t.split(':')]
    if len(v) > 3 or any(x >= 60 for x in v[1:]) or min(v) < 0: raise ValueError(t)
    return v[0] * 60 + v[1] + v[2] / 60 if len(v) == 3 else v[0] + v[1] / 60


def info_video(p):
    import cv2
    c = cv2.VideoCapture(str(p))
    d = {'w': int(c.get(3)), 'h': int(c.get(4)), 'n': int(c.get(7)), 'fps': c.get(5)}
    c.release()
    return d if d['w'] and d['n'] and d['fps'] else None


def es_panoramico(d):
    return bool(d) and d['h'] >= d['w'] * .9


def leer_json(p):
    try: return json.load(open(p, encoding='utf-8'))
    except (OSError, ValueError): return None


def avisos_kits(kits):
    """(errores, avisos) de un reparto de colores"""
    from match_track import COLOR_BINS
    err, av = [], []
    nom = dict(ROLES)
    for k, v in kits.items():
        for n in v:
            if n not in COLOR_BINS: err.append(f'«{n}» no es un color que conozca el programa')
    for k in ('home', 'away'):
        if not kits.get(k): err.append(f'falta el color del equipo {nom[k].lower()}')
    if err: return err, av
    b = {k: {c for n in v for c in COLOR_BINS[n]} for k, v in kits.items() if v}
    if b['home'] <= b['away'] or b['away'] <= b['home']:
        err.append('los dos equipos tienen el mismo color: deja en cada uno solo el que lo distingue del otro')
    elif b['home'] & b['away']: av.append('los dos equipos comparten algún tono: revisa bien la lámina de equipos en el paso 4')
    for k in ('home', 'away'):
        if b.get('referee', set()) & b[k]: av.append(f'el árbitro comparte tono con el equipo {nom[k].lower()}')
    if not b.get('referee'): av.append('no has dicho el color del árbitro: se puede seguir, pero se distinguirá peor')
    return err, av


def preparar_entrega(od, dst):
    """Copia lo que se entrega (informe, clips, figuras y tablas), con los enlaces del informe intactos."""
    dst.mkdir(parents=True, exist_ok=True)
    for d in ('informe', 'clips', 'clips_panoramic', 'figures', 'metrics'):
        if (od / d).is_dir(): shutil.copytree(od / d, dst / d, dirs_exist_ok=True)
    for f in ('meta.json', 'informe_ia.md'):
        if (od / f).exists(): shutil.copy2(od / f, dst)
    (dst / 'LEEME.txt').write_text('Abre informe/index.html con el navegador (no necesita internet).\n'
                                   'No separes las carpetas: el informe enlaza los clips y las figuras.\n'
                                   'metrics/tablas_metricas.tex: tablas para la memoria. metrics/summary.json: todos los números.\n', encoding='utf-8')
    return dst


# ───────────────────────── procesos ─────────────────────────
class Motor:
    """Lanza un proceso cada vez y pasa su salida a la ventana. Solo puede parar lo que ha lanzado él."""
    def __init__(self, app):
        self.app, self.q, self.p, self.cola, self.parado = app, queue.Queue(), None, [], False
        self.tramo = (0.0, 100.0)                                       # parte de la barra que ocupa el proceso actual
        app.after(100, self._mirar)

    @property
    def ocupado(self): return self.p is not None or bool(self.cola)

    def lanzar(self, titulo, args, fin=None):
        self.cola.append((titulo, args, fin))
        if self.p is None: self._siguiente()

    def _siguiente(self):
        if not self.cola: return
        titulo, args, fin = self.cola.pop(0)
        self.parado, self.salida, self.t0, self.titulo, self.fin = False, [], time.time(), titulo, fin
        self.app.log(f'\n▶ {titulo}\n')
        self.p = subprocess.Popen(PY + [str(a) for a in args], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                  creationflags=NOWIN, env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
        if os.name == 'nt': ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)      # que el portátil no se duerma a medias
        threading.Thread(target=self._leer, args=(self.p,), daemon=True).start()
        self.app.estado(titulo + '…')
        if self.tramo != (0.0, 100.0): self.app.avance(0)

    def _leer(self, p):
        buf = b''
        while True:
            c = p.stdout.read1(4096)
            if not c: break
            buf += c
            *ls, buf = re.split(rb'[\r\n]+', buf)
            for l in ls: self.q.put(('l', l.decode('utf-8', 'replace')))
        if buf: self.q.put(('l', buf.decode('utf-8', 'replace')))
        self.q.put(('f', p.wait()))

    def _mirar(self):
        try:
            for _ in range(300):
                k, v = self.q.get_nowait()
                if k == 'l':
                    if not v.strip(): continue
                    self.salida.append(v); self.salida = self.salida[-400:]
                    prog = '[proc]' in v or '[paralelo] t1' in v or 'it/s' in v
                    if prog: self.app.progreso(v.strip())
                    else: self.app.log(v + '\n')
                else:
                    self._acabar(v)
        except queue.Empty: pass
        if self.p is not None: self.app.reloj(time.time() - self.t0)
        self.app.after(100, self._mirar)

    def _acabar(self, cod):
        self.p = None
        if os.name == 'nt': ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        seg = time.time() - self.t0
        bien = cod == 0 and not self.parado
        self.tramo = (0.0, 100.0)
        self.app.log(f'{"✔" if bien else "■ Parado:" if self.parado else "✖"} {self.titulo} ({mmss(seg / 60)} min)\n')
        self.app.estado(f'{self.titulo}: ' + ('listo' if bien else 'parado' if self.parado else 'ha fallado, mira el registro'))
        if not bien: self.cola.clear()
        fin, sal = self.fin, self.salida
        if fin: fin(bien, sal)
        if self.p is None: self._siguiente()

    def parar(self):
        if self.p is None: return
        self.parado = True; self.cola.clear()
        if os.name == 'nt': subprocess.run(['taskkill', '/T', '/F', '/PID', str(self.p.pid)], capture_output=True, creationflags=NOWIN)
        else: self.p.terminate()


# ───────────────────────── ventana ─────────────────────────
class App(tk.Tk):
    def __init__(self, config=None):
        super().__init__()
        self.title('Análisis de partido'); self.configure(bg=BG)
        w, h = min(1380, self.winfo_screenwidth() - 40), min(860, self.winfo_screenheight() - 90)
        self.geometry(f'{w}x{h}+{(self.winfo_screenwidth() - w) // 2}+10'); self.minsize(1080, 640)
        self._estilo()
        self.cfg_path, self.cfg, self.imgs, self.paso = None, {}, [], 0
        lat = tk.Frame(self, bg=PANEL, width=210); lat.pack(side='left', fill='y'); lat.pack_propagate(False)
        tk.Label(lat, text='Análisis\nde partido', bg=PANEL, fg=TXT, font=('Segoe UI Semibold', 17), justify='left').pack(anchor='w', padx=20, pady=(22, 4))
        self.l_nom = tk.Label(lat, text='', bg=PANEL, fg=SUB, font=('Segoe UI', 9), justify='left', wraplength=175); self.l_nom.pack(anchor='w', padx=20, pady=(0, 16))
        self.b_pasos = []
        for i, t in enumerate(PASOS):
            b = tk.Label(lat, text='', bg=PANEL, fg=SUB, font=('Segoe UI', 12), anchor='w', padx=20, pady=9, cursor='hand2'); b.pack(fill='x')
            b.bind('<Button-1>', lambda e, i=i: self.ir(i)); self.b_pasos.append(b)
        ttk.Button(lat, text='Partido nuevo', command=self.nuevo).pack(side='bottom', fill='x', padx=16, pady=(4, 18))
        ttk.Button(lat, text='Abrir un partido…', command=self.abrir).pack(side='bottom', fill='x', padx=16, pady=4)
        der = tk.Frame(self, bg=BG); der.pack(side='left', fill='both', expand=True)
        pie = tk.Frame(der, bg=PANEL); pie.pack(side='bottom', fill='x')
        fila = tk.Frame(pie, bg=PANEL); fila.pack(fill='x', padx=16, pady=(8, 4))
        self.l_est = tk.Label(fila, text='Listo', bg=PANEL, fg=TXT, font=('Segoe UI', 10), anchor='w'); self.l_est.pack(side='left')
        self.l_rel = tk.Label(fila, text='', bg=PANEL, fg=SUB, font=('Segoe UI', 10)); self.l_rel.pack(side='left', padx=10)
        self.b_parar = ttk.Button(fila, text='Parar', command=self._parar)
        self.b_log = ttk.Button(fila, text='Ver registro', command=self._ver_log); self.b_log.pack(side='right')
        self.barra = ttk.Progressbar(pie, maximum=100, style='Av.Horizontal.TProgressbar')
        self.l_pro = tk.Label(pie, text='', bg=PANEL, fg=TXT, font=('Segoe UI', 10), anchor='w'); self.l_pro.pack(fill='x', padx=16, pady=(0, 6))
        self.t_log = tk.Text(pie, height=11, bg='#070a0e', fg='#c6d0da', font=('Consolas', 9), relief='flat', wrap='word', state='disabled')
        self.lienzo = tk.Canvas(der, bg=BG, highlightthickness=0); sb = ttk.Scrollbar(der, command=self.lienzo.yview)
        self.lienzo.configure(yscrollcommand=sb.set); sb.pack(side='right', fill='y'); self.lienzo.pack(fill='both', expand=True)
        self.zona = tk.Frame(self.lienzo, bg=BG); self._z = self.lienzo.create_window(0, 0, window=self.zona, anchor='nw')
        self.zona.bind('<Configure>', lambda e: self.lienzo.configure(scrollregion=self.lienzo.bbox('all')))
        self.lienzo.bind('<Configure>', lambda e: self.lienzo.itemconfigure(self._z, width=e.width))
        self.bind_all('<MouseWheel>', self._rueda)
        self.protocol('WM_DELETE_WINDOW', self._cerrar)
        self.motor = Motor(self)
        self.report_callback_exception = self._fallo
        if config: self.cargar(config)
        else: self.ir(0)

    def _estilo(self):
        s = ttk.Style(self); s.theme_use('clam')
        s.configure('.', background=BG, foreground=TXT, fieldbackground=CARD, bordercolor=LINE, lightcolor=LINE, darkcolor=LINE, font=('Segoe UI', 10))
        s.configure('TButton', background=CARD, foreground=TXT, padding=(12, 6), relief='flat')
        s.map('TButton', background=[('disabled', PANEL), ('active', LINE)], foreground=[('disabled', '#55616d')])
        s.configure('P.TButton', background=ACC, foreground='#06230f', font=('Segoe UI Semibold', 11), padding=(18, 8))
        s.map('P.TButton', background=[('disabled', LINE), ('active', '#62e89d')], foreground=[('disabled', '#7b8793')])
        s.configure('Av.Horizontal.TProgressbar', background=ACC, troughcolor=CARD, thickness=10)
        s.configure('TEntry', insertcolor=TXT, padding=5); s.configure('TCheckbutton', background=BG); s.map('TCheckbutton', background=[('active', BG)])
        s.configure('TCombobox', arrowcolor=TXT, padding=4); s.map('TCombobox', fieldbackground=[('readonly', CARD)], foreground=[('readonly', TXT)])
        s.configure('Vertical.TScrollbar', background=CARD, troughcolor=BG, arrowcolor=SUB)
        for k, v in (('background', CARD), ('foreground', TXT), ('selectBackground', LINE)): self.option_add(f'*TCombobox*Listbox.{k}', v)

    # ── estado general ──
    def _fallo(self, *a):
        import traceback
        self.log(''.join(traceback.format_exception(*a))); self.estado('Algo ha fallado en la ventana, mira el registro')

    def _rueda(self, e):
        if str(e.widget).startswith(str(self.t_log)) or isinstance(e.widget, str): return
        if self.zona.winfo_height() > self.lienzo.winfo_height(): self.lienzo.yview_scroll(int(-e.delta / 120) * 2, 'units')

    def _cerrar(self):
        if self.motor.ocupado and not messagebox.askyesno('Cerrar', 'Hay un proceso en marcha y se parará. Lo que ya esté terminado se conserva.\n\n¿Cerrar?'): return
        self.motor.parar(); self.destroy()

    def _parar(self):
        if messagebox.askyesno('Parar', '¿Parar lo que está en marcha? Las etapas ya terminadas se conservan.'): self.motor.parar()

    def _ver_log(self):
        if self.t_log.winfo_ismapped(): self.t_log.pack_forget(); self.b_log['text'] = 'Ver registro'
        else: self.t_log.pack(fill='x', padx=16, pady=(0, 10)); self.b_log['text'] = 'Ocultar registro'; self.t_log.see('end')

    def log(self, t):
        self.t_log['state'] = 'normal'; self.t_log.insert('end', t)
        if int(self.t_log.index('end').split('.')[0]) > 3000: self.t_log.delete('1.0', '1000.0')
        self.t_log.see('end'); self.t_log['state'] = 'disabled'

    def estado(self, t):
        self.l_est['text'] = t; self.l_pro['text'] = ''
        if self.motor.p is not None:                            # en marcha: la barra se mueve sola hasta que llega un porcentaje
            self.b_parar.pack(side='right', padx=8)
            self.barra.pack(fill='x', padx=16, pady=(0, 4), before=self.l_pro)
            self.barra.configure(mode='indeterminate'); self.barra.start(12)
        else:
            self.b_parar.pack_forget(); self.barra.stop(); self.barra.pack_forget()

    def progreso(self, t):
        p = porcentaje(t)
        t = re.sub(r'\s+', ' ', t.replace('[proc]', '').replace('[paralelo]', '')).strip()
        if p is None: self.l_pro['text'] = t[:190]; return
        que = re.sub(r':? ?\d+(?:\.\d+)? ?%.*', '', t)                       # la frase, sin las cifras sueltas
        self.avance(p, que)

    def avance(self, p, que=''):
        """Barra con el total: hecho, lo que falta y cuánto tiempo."""
        base, span = self.motor.tramo
        tot = max(0.0, min(100.0, base + span * p / 100))
        self.barra.stop(); self.barra.configure(mode='determinate', value=tot)
        if base == 0 and span == 100: self._ini = self.motor.t0
        seg = time.time() - getattr(self, '_ini', self.motor.t0)
        queda = f' · unos {max(1, round(seg * (100 - tot) / tot / 60))} min' if tot >= 8 and seg > 30 else ''
        self.l_pro['text'] = f'{tot:.0f} % hecho · falta {100 - tot:.0f} %{queda}' + (f'   —   {que[:120]}' if que else '')

    def reloj(self, s): self.l_rel['text'] = mmss(s / 60)

    @property
    def od(self): return ROOT / 'outputs' / self.cfg['name'] if self.cfg.get('name') else None

    def hecho(self, i):
        if not self.cfg_path: return False
        a = leer_json(self.od / 'setup' / 'app.json') or {}
        if not a and (self.od / 'records.pkl').exists(): a = {'campo': True, 'tiempos': True}      # analizado por línea de comandos
        return [bool(self.cfg.get('video_pan')), a.get('campo') or bool(self.cfg.get('homography_a')), bool(self.cfg.get('kits')), a.get('tiempos') or bool(self.cfg.get('halves')),
                (self.od / 'informe' / 'index.html').exists(), (self.od / 'informe' / 'index.html').exists()][i]

    def marcar(self, **k):
        p = self.od / 'setup' / 'app.json'; p.parent.mkdir(parents=True, exist_ok=True)
        json.dump({**(leer_json(p) or {}), **k}, open(p, 'w', encoding='utf-8'))

    def guardar(self, **claves):
        t = self.cfg_path.read_text(encoding='utf-8')
        for k, v in claves.items():
            if self.cfg.get(k) != v: t = poner_clave(t, k, v)
        nuevo = yaml.safe_load(t)
        assert all(nuevo.get(k) == v for k, v in claves.items()), 'el YAML no ha quedado como debía; no se guarda'
        self.cfg_path.write_text(t, encoding='utf-8'); self.cfg = nuevo

    def cargar(self, p):
        c = yaml.safe_load(open(p, encoding='utf-8')) or {}
        if (c.get('processing') or {}).get('engine') != 'v5':
            return messagebox.showinfo('Abrir partido', 'Ese partido usa el motor antiguo y no se puede abrir aquí. Sigue funcionando con run_match.py.')
        self.cfg_path, self.cfg = Path(p), c
        self.ir(next((i for i in range(5) if not self.hecho(i)), 5) if (self.od / 'setup').exists() else 0)

    def abrir(self):
        if self._libre():
            p = filedialog.askopenfilename(title='Abrir un partido', initialdir=ROOT / 'configs', filetypes=[('Partidos', '*.yaml')])
            if p: self.cargar(p)

    def nuevo(self):
        if self._libre(): self.cfg_path, self.cfg = None, {}; self.ir(0)

    def _libre(self):
        if self.motor.ocupado: messagebox.showinfo('Un momento', 'Hay un proceso en marcha. Espera a que acabe o páralo.')
        return not self.motor.ocupado

    def ir(self, i):
        if i and not self.cfg_path: return self.estado('Primero rellena los datos del partido')
        for j in range(i):
            if not self.hecho(j) and j < 4: i = j; self.estado(f'Antes hay que terminar el paso «{PASOS[j]}»'); break
        self.paso = i; self.imgs = []
        for w in self.zona.winfo_children(): w.destroy()
        self.lienzo.yview_moveto(0)
        for j, b in enumerate(self.b_pasos):
            h = self.hecho(j)
            b.configure(text=f'{"✓" if h else j + 1}   {PASOS[j]}', bg=CARD if j == i else PANEL, fg=TXT if j == i else OK if h else SUB)
        self.l_nom['text'] = f'{self.cfg.get("home_team", "")} – {self.cfg.get("away_team", "")}' if self.cfg_path else 'Partido nuevo'
        [self.p_partido, self.p_campo, self.p_colores, self.p_tiempos, self.p_analisis, self.p_resultados][i]()

    def refrescar(self, i):
        if self.paso == i: self.ir(i)
        else: self.ir_marcas()

    def ir_marcas(self):
        for j, b in enumerate(self.b_pasos):
            if self.hecho(j): b.configure(text=f'✓   {PASOS[j]}', fg=TXT if j == self.paso else OK)

    # ── piezas ──
    def titulo(self, t, sub=''):
        tk.Label(self.zona, text=t, bg=BG, fg=TXT, font=('Segoe UI Semibold', 20)).pack(anchor='w', padx=28, pady=(22, 2))
        if sub: self.nota(sub, pady=(0, 12))

    def nota(self, t, color=SUB, padre=None, pady=3):
        l = tk.Label(padre or self.zona, text=t, bg=(padre or self.zona)['bg'], fg=color, justify='left', wraplength=1010, font=('Segoe UI', 10)); l.pack(anchor='w', padx=28 if not padre else 0, pady=pady)
        return l

    def fila(self, pady=6):
        f = tk.Frame(self.zona, bg=BG); f.pack(fill='x', padx=28, pady=pady); return f

    def boton(self, padre, t, f, principal=False, lado='left'):
        b = ttk.Button(padre, text=t, command=f, style='P.TButton' if principal else 'TButton'); b.pack(side=lado, padx=(0, 10)); return b

    def imagen(self, p, ancho=1060, padre=None):
        """Imagen a lo ancho; con un clic se abre a tamaño completo."""
        if not Path(p).exists(): return None
        im = Image.open(p); e = min(1, ancho / im.width); im = im.convert('RGB').resize((int(im.width * e), int(im.height * e)), Image.LANCZOS)
        ph = ImageTk.PhotoImage(im); self.imgs.append(ph)
        l = tk.Label(padre or self.zona, image=ph, bg=BG, cursor='hand2'); l.bind('<Button-1>', lambda ev: os.startfile(p)); l.pack(anchor='w', padx=0 if padre else 28, pady=4)
        return l

    def etapas(self, titulo, st, fin, extra=()):
        self.motor.lanzar(titulo, ['run_match.py', self.cfg_path, '--stages', st, *extra], fin)

    # ── 1. partido ──
    def p_partido(self):
        self.titulo('El partido', 'Pega el enlace de VEO y elige los vídeos. Hace falta el panorámico (el de las dos cámaras, 2048 × 2048).')
        c = self.cfg; self.v = {}

        def campo(k, t, ancho=46, boton=None):
            f = self.fila(4); tk.Label(f, text=t, bg=BG, fg=SUB, width=20, anchor='w').pack(side='left')
            self.v[k] = tk.StringVar(value=str(c.get(k) or '')); ttk.Entry(f, textvariable=self.v[k], width=ancho).pack(side='left')
            for tt, ff in boton or (): ttk.Button(f, text=tt, command=ff).pack(side='left', padx=(8, 0))
        campo('veo_url', 'Enlace de VEO', 72, [('Abrir en VEO', self._abrir_veo)])
        self.v['veo_url'].trace_add('write', self._del_enlace)
        f = self.fila(2); tk.Label(f, text='', bg=BG, width=20).pack(side='left')
        self.boton(f, 'Descargar los dos vídeos', self._descargar)
        self.l_veo = self.nota('')
        campo('video_pan', 'Vídeo panorámico', 72, [('Elegir…', lambda: self._elegir('video_pan'))])
        f = self.fila(2); tk.Label(f, text='', bg=BG, width=20).pack(side='left')
        self.boton(f, 'Comprobar que está entero', lambda: self._panoramico(True)); self.boton(f, 'Separar las dos cámaras', self._panoramico)
        self.l_pan = self.nota('Separarlas es opcional: el análisis usa el vídeo apilado tal cual.')
        campo('video_std', 'Vídeo normal (opcional)', 72, [('Elegir…', lambda: self._elegir('video_std'))])
        self.nota('El vídeo normal, el que sigue la jugada, solo hace falta para el balón ampliado.')
        campo('home_team', 'Equipo local'); campo('away_team', 'Equipo visitante')
        campo('date', 'Fecha (AAAA-MM-DD)', 16); campo('competition', 'Competición'); campo('venue', 'Campo')
        self.boton(self.fila((16, 6)), 'Guardar y seguir', self._guardar_partido, True)
        self.l_err = self.nota('', BAD)

    def _del_enlace(self, *_):
        d = datos_del_enlace(self.v['veo_url'].get())
        for k, x in (d or {}).items():
            if not self.v[k].get(): self.v[k].set(x)

    def _elegir(self, k, p=None):
        p = p or filedialog.askopenfilename(title='Elegir vídeo', initialdir=ROOT / 'data' / 'videos', filetypes=[('Vídeo', '*.mp4 *.mov *.mkv'), ('Todo', '*.*')])
        if p:
            self.l_err['text'] = ''
            p = Path(p); self.v[k].set(p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.as_posix())

    def _panoramico(self, solo_mirar=False):
        """Comprueba el panorámico elegido y, si se pide, lo separa en cámara de arriba y de abajo."""
        s = self.v['video_pan'].get().strip()
        if not s or not (ROOT / s).is_file(): self.l_pan.configure(text='Elige antes el vídeo panorámico.', fg=BAD); return
        if not self._libre(): return
        nota = self.l_pan

        def fin(bien, sal):
            if nota.winfo_exists():
                nota.configure(fg=OK if bien else BAD, text='\n'.join(l for l in sal if not l.startswith('[proc]')) or 'Parado: no se ha terminado.')
        nota.configure(fg=SUB, text='Comprobando el vídeo…' if solo_mirar else 'Separando las cámaras: recodifica el partido entero y puede tardar bastante…')
        self.motor.lanzar('Comprobar panorámico' if solo_mirar else 'Separar cámaras', ['separar_camaras.py', ROOT / s, *(['--comprobar'] if solo_mirar else [])], fin)

    def _abrir_veo(self):
        u = self.v['veo_url'].get().strip()
        if not URL_VEO.match(u): self.l_veo.configure(text='Ese enlace no es de un partido de VEO (https://app.veo.co/matches/…)', fg=BAD); return
        libre = shutil.disk_usage(ROOT).free / 1e9
        webbrowser.open(u)
        self.l_veo.configure(fg=WARN if libre < 13 else SUB, text='En VEO activa la vista interactiva (4 flechas), pulsa el marcador «Veo URLs», vuelve aquí y pulsa «Descargar los dos vídeos».\n'
                             f'Espacio libre: {libre:.0f} GB. Un partido ocupa unos 8 GB el panorámico y 4 GB el normal.')
        self._desde = time.time()
        if not getattr(self, '_vigilando', False): self._vigilando = True; self.after(4000, self._vigilar)

    def _descargar(self):
        """Baja los dos vídeos con las URL que el marcador «Veo URLs» ha dejado en el portapapeles."""
        u = self.v['veo_url'].get().strip()
        m = URL_VEO.match(u)
        if not m: self.l_veo.configure(text='Pega antes el enlace del partido (https://app.veo.co/matches/…)', fg=BAD); return
        try: urls = self.clipboard_get().split()
        except tk.TclError: urls = []
        pano = next((x for x in urls if x.startswith('https://c.veocdn.com/') and '/panorama/' in x), None)
        if not pano: self._abrir_veo(); return                          # abre el partido y explica qué hacer
        if not self._libre(): return
        std = next((x for x in urls if x.startswith('https://c.veocdn.com/') and '/standard/' in x), None)
        nota, casillas = self.l_veo, self.v
        d = ROOT / 'data' / 'videos'

        def fin(bien, sal):
            if not nota.winfo_exists(): return                          # se ha cambiado de paso: al repetir no se vuelve a bajar
            if not bien:
                nota.configure(fg=BAD, text=next((l for l in reversed(sal) if not l.startswith('[proc]')), 'Parado: no se ha terminado.')); return
            for k, s in (('video_pan', 'panorama'), ('video_std', 'standard')):
                casillas[k].set((d / f'{m[1]}_{s}.mp4').relative_to(ROOT).as_posix())
            self.l_err['text'] = ''
            nota.configure(fg=OK, text='Los dos vídeos están en data/videos.')
        nota.configure(fg=SUB, text='Descargando. El avance sale abajo.')
        self.motor.lanzar('Descargar de VEO', ['descargar_veo.py', u, '--pano', pano, *(['--std', std] if std else []), '--dir', d], fin)

    def _vigilar(self):
        """Busca en Descargas un vídeo nuevo ya completo y lo pone en su casilla."""
        if self.paso != 0 or not self.zona.winfo_children(): self._vigilando = False; return
        d = Path.home() / 'Downloads'
        try:
            for p in d.glob('*.mp4') if d.exists() else ():
                s = p.stat()
                if s.st_ctime < self._desde or time.time() - s.st_mtime < 5 or p.as_posix() in (self.v['video_pan'].get(), self.v['video_std'].get()): continue
                i = info_video(p)
                if i and i['n'] / i['fps'] > 1200:                          # más de 20 min: es un partido, no un clip
                    k = 'video_pan' if es_panoramico(i) else 'video_std'
                    if not self.v[k].get():
                        self._elegir(k, p); self.l_veo.configure(fg=OK, text=f'Ha llegado {p.name}: es el vídeo {"panorámico" if k == "video_pan" else "normal"}.')
        except OSError: pass
        self.after(4000, self._vigilar)

    def _guardar_partido(self):
        if self.motor.ocupado: self.l_err['text'] = 'Espera a que acabe lo que está en marcha.'; return
        v = {k: x.get().strip() for k, x in self.v.items()}
        abs_ = lambda s: Path(s) if Path(s).is_absolute() else ROOT / s
        e = []
        if v['veo_url'] and not URL_VEO.match(v['veo_url']): e.append('el enlace no es de un partido de VEO')
        if not v['home_team'] or not v['away_team']: e.append('faltan los nombres de los equipos')
        if v['date'] and not re.fullmatch(r'20\d\d-\d\d-\d\d', v['date']): e.append('la fecha va como 2026-09-27')
        ip = info_video(abs_(v['video_pan'])) if v['video_pan'] and abs_(v['video_pan']).exists() else None
        if not v['video_pan']: e.append('falta el vídeo panorámico')
        elif not ip: e.append('no puedo abrir el vídeo panorámico')
        elif not es_panoramico(ip): e.append(f'ese vídeo no es el panorámico: mide {ip["w"]} × {ip["h"]} y tiene que ser 2048 × 2048')
        if v['video_std']:
            i = info_video(abs_(v['video_std'])) if abs_(v['video_std']).exists() else None
            if not i: e.append('no puedo abrir el vídeo normal')
            elif ip and (abs(i['n'] - ip['n']) > 2 or abs(i['fps'] - ip['fps']) > .01): e.append('los dos vídeos no duran lo mismo: ¿son del mismo partido?')
        if e: self.l_err['text'] = 'Revisa: ' + '; '.join(e) + '.'; return
        d = {k: (x or None) for k, x in v.items()}
        if not self.cfg_path:
            n = slug(f'{v["home_team"]}_{v["away_team"]}' + (f'_{v["date"]}' if v['date'] else ''))
            while (ROOT / 'configs' / f'{n}.yaml').exists() or (ROOT / 'outputs' / n).exists(): n += '_b'
            self.cfg_path = ROOT / 'configs' / f'{n}.yaml'
            self.cfg_path.write_text(f'# {v["home_team"]} vs {v["away_team"]} — creado con app_partido.py\nname: {n}\nprocessing: {{engine: v5}}\n'
                                     'clips: {style: panoramic, seconds: 20, n_auto: 4}\n', encoding='utf-8')
            self.cfg = yaml.safe_load(self.cfg_path.read_text(encoding='utf-8'))
        elif d['video_pan'] != self.cfg.get('video_pan') and (self.od / 'setup').exists():
            self.l_err['text'] = 'Este partido ya está analizado con otro vídeo. Para cambiarlo, crea un partido nuevo.'; return
        if d['date'] and str(self.cfg.get('date')) == d['date']: d.pop('date')      # YAML ya la tiene como fecha
        self.guardar(**{k: x for k, x in d.items() if x or k in self.cfg})
        self.ir(1)

    # ── 2. campo ──
    def p_campo(self):
        self.titulo('El campo', 'El programa busca las líneas y calcula dónde está la cámara y cuánto mide el campo.')
        if self.cfg.get('homography_a'):
            self.nota('Este partido usa una calibración puesta a mano en el YAML.'); self.boton(self.fila(), 'Seguir', lambda: self.ir(2), True); return
        sd = self.od / 'setup'; r = leer_json(sd / 'auto_homography.json')
        f = self.fila(); tk.Label(f, text='Medidas reales, si las sabes (m):', bg=BG, fg=SUB).pack(side='left')
        m = self.cfg.get('field') if isinstance(self.cfg.get('field'), dict) else {}
        self.v_l, self.v_w = tk.StringVar(value=m.get('length', '')), tk.StringVar(value=m.get('width', ''))
        for v, t in ((self.v_l, '×'), (self.v_w, '')):
            ttk.Entry(f, textvariable=v, width=7).pack(side='left', padx=6); tk.Label(f, text=t, bg=BG, fg=SUB).pack(side='left')
        f = self.fila()
        if not r:
            b = self.boton(f, 'Calibrar el campo', self._calibrar, True)
            if (sd / 'auto_lines.npz').exists(): self.boton(f, 'Marcar el campo a mano', lambda: Marcador(self)); self.nota('La calibración automática no ha encontrado solución: márcalo a mano, son unos 8 clics.', WARN)
            if self.motor.ocupado: b['state'] = 'disabled'
            self.nota('Tarda unos minutos. Se puede saltar lo de las medidas: normalmente las calcula bien.'); return
        vd = r['verdict']; col = {'OK': OK, 'MANUAL': OK, 'REVISAR': WARN}.get(vd, BAD)
        txt = {'OK': 'Calibración correcta', 'MANUAL': 'Calibrado con tus marcas', 'REVISAR': 'Hay que mirarla bien', 'MAL': 'No es fiable: márcalo a mano'}[vd]
        tk.Label(self.zona, text=f'{txt}  ·  campo de {r["length"]:.1f} × {r["width"]:.1f} m'.replace('.', ','), bg=BG, fg=col, font=('Segoe UI Semibold', 13)).pack(anchor='w', padx=28, pady=(4, 0))
        for t in r['motivos']: self.nota('· ' + t, WARN)
        self.nota('Mira las dos fotos: el dibujo rojo tiene que caer encima de las líneas del campo, también en el círculo y las áreas. Clic para ampliar.', TXT)
        if vd != 'MAL': self.boton(f, 'Está bien, seguir', self._campo_ok, True)
        self.boton(f, 'No cuadra: marcar a mano', lambda: Marcador(self)); self.boton(f, 'Repetir automática', lambda: self._calibrar(True))
        for c, t in (('A', 'Cámara A (mitad izquierda)'), ('B', 'Cámara B (mitad derecha)')):
            self.nota(t); self.imagen(sd / f'auto_overlay_{c}.jpg')
        seg = leer_json(sd / 'auto_segments.json')
        if seg:                                                  # la cámara se movió: una calibración por posición
            fps = seg['fps']
            self.nota(f'La cámara se movió durante la grabación: hay {len(seg["positions"])} posiciones y cada momento usa la suya. '
                      'Lo de arriba es la posición que más dura.', WARN, pady=(12, 3))
            for k, p in enumerate(seg['positions']):
                tramos = ', '.join(f'{mmss(a / fps / 60)}–{mmss(b / fps / 60)}' for a, b, q in seg['runs'] if q == k)
                self.nota(f'Posición {k + 1} ({p["como"]}): {tramos}', TXT)
                if p['minutos'] >= 10:
                    for c in 'AB': self.imagen(sd / f'auto_overlay_pos{k + 1}_{c}.jpg', 520)

    def _medidas(self):
        try: l, w = (float(x.get().replace(',', '.')) if x.get().strip() else None for x in (self.v_l, self.v_w))
        except ValueError: messagebox.showinfo('Medidas', 'Las medidas van en metros, por ejemplo 100 y 64.'); return False
        if (l and not 85 < l < 125) or (w and not 44 < w < 95): messagebox.showinfo('Medidas', 'Esas medidas no son de un campo de fútbol 11.'); return False
        d = {k: v for k, v in (('length', l), ('width', w)) if v}
        self.guardar(field=d or None) if d or isinstance(self.cfg.get('field'), dict) else None
        return True

    def _calibrar(self, otra=False):
        if not self._libre() or not self._medidas(): return
        a = self.od / 'setup' / 'auto_homography.json'
        if otra and a.exists(): a.replace(a.with_name('auto_homography_anterior.json'))

        def fin(bien, sal):
            self.refrescar(1)
            if a.exists() and not (self.od / 'setup' / 'scan.npz').exists() and not self.motor.parado:      # adelanta trabajo mientras se mira el campo
                self.etapas('Vistazo rápido al vídeo (para los colores)', 'scan', self._fin_scan)
        self.etapas('Calibrando el campo', 'homography', fin); self.refrescar(1)

    def _campo_ok(self): self.marcar(campo=True); self.ir(2)

    def calibrado_a_mano(self, clics):
        sd = self.od / 'setup'; tmp = sd / 'clics_nuevos.json'; json.dump(clics, open(tmp, 'w'))
        m = self.cfg.get('field') if isinstance(self.cfg.get('field'), dict) else {}
        ex = [x for k in ('length', 'width') if m.get(k) for x in (f'--{k}', m[k])]

        def fin(bien, sal):
            if not bien: messagebox.showwarning('Calibración a mano', 'No ha salido. ' + (sal[-1] if sal else ''))
            self.refrescar(1)
        self.motor.lanzar('Calibrando con tus marcas', ['calibrar_clics.py', '--setup', sd, '--clics', tmp, *ex], fin)

    # ── 3. colores ──
    def _fin_scan(self, bien, sal):
        if bien: self.motor.lanzar('Agrupando camisetas', ['app_partido.py', '--lamina', self.cfg_path], lambda b, s: self.refrescar(2))
        else: self.refrescar(2)

    def p_colores(self):
        self.titulo('Quién es quién', 'Son personas reales del partido, de principio a fin de izquierda a derecha, para que se vea cómo cambia la luz. Di qué es cada fila.')
        sd = self.od / 'setup'; g = leer_json(sd / 'roles_cand.json')
        if not g or not (sd / 'roles.png').exists():
            if self.motor.ocupado: self.nota('Leyendo el vídeo entero para ver quién hay. Tarda unos minutos; al acabar salen aquí.', TXT); return
            self.boton(self.fila(), 'Buscar jugadores, porteros y árbitro', lambda: (self.etapas('Vistazo rápido al vídeo (para saber quién hay)', 'scan', self._fin_scan), self.ir(2)), True); return
        loc, vis = self.cfg.get('home_team', ''), self.cfg.get('away_team', '')
        porteros = {'': 'No lo sé', 'gk_home': f'Portero de {loc}', 'gk_away': f'Portero de {vis}', 'other': 'No es un portero'}
        campo = {'': 'No lo sé', 'home': f'Jugadores de {loc}', 'away': f'Jugadores de {vis}', 'referee': 'Árbitro', 'other': 'Otros (técnicos, petos, mezcla)'}
        antes = (leer_json(sd / 'roles.json') or {}).get('choice', {})
        im = Image.open(sd / 'roles.png').convert('RGB'); self.roles = []
        for i, o in enumerate(g['groups']):
            es_gk = o['kind'] == 'keeper'
            if i == 0 and es_gk: self._cabecera('Porteros', 'El último hombre dentro de cada área. Con elegir uno se rellenan los demás.')
            if not es_gk and (not self.roles or self.roles[-1][0]['kind'] == 'keeper'):
                self._cabecera('Jugadores y árbitro', 'Elige un equipo en una fila «Equipo A» o «Equipo B» y se rellenan las demás del mismo grupo.')
            if es_gk:
                _, lado, parte = o['key'].split('_'); texto = f'Portería {"izquierda" if lado == "left" else "derecha"}\n{parte}.ª parte'
            else:
                nombre = {'team1': 'Equipo A', 'team2': 'Equipo B', 'referee': 'Parece el árbitro'}.get(o['guess'], 'Sin propuesta')
                texto = f'{nombre}\n{o["per"]:.1f} por foto'.replace('.', ',')
            f = tk.Frame(self.zona, bg=CARD); f.pack(fill='x', padx=28, pady=2)
            tk.Label(f, text=texto, bg=CARD, fg=TXT, width=17, justify='left', anchor='w').pack(side='left', padx=10)
            ph = ImageTk.PhotoImage(im.crop((0, i * 120, 720, i * 120 + 120)).resize((630, 105), Image.LANCZOS)); self.imgs.append(ph)
            tk.Label(f, image=ph, bg=CARD).pack(side='left', pady=4)
            nom = porteros if es_gk else campo
            v = tk.StringVar(value=nom[antes.get(o['key'], 'referee' if o['guess'] == 'referee' else '')])
            cb = ttk.Combobox(f, textvariable=v, values=list(nom.values()), state='readonly', width=29); cb.pack(side='left', padx=10)
            cb.bind('<<ComboboxSelected>>', lambda e, i=i: self._elegido(i)); cb.bind('<MouseWheel>', lambda e: 'break')
            self.roles.append((o, v, nom))
        self.boton(self.fila((12, 4)), 'Guardar y seguir', self._guardar_roles, True); self.l_err = self.nota('', BAD)

    def _cabecera(self, t, sub):
        tk.Label(self.zona, text=t, bg=BG, fg=TXT, font=('Segoe UI Semibold', 14)).pack(anchor='w', padx=28, pady=(14, 0))
        self.nota(sub)

    def _elegido(self, i):
        """Rellena las filas que se deducen de la elegida, sin pisar lo que ya esté puesto."""
        o, v, nom = self.roles[i]
        rol = next(k for k, x in nom.items() if x == v.get())
        otro = {'home': 'away', 'away': 'home', 'gk_home': 'gk_away', 'gk_away': 'gk_home'}.get(rol)
        if not otro: return
        for o2, v2, nom2 in self.roles:
            if v2.get() != nom2[''] or o2['kind'] != o['kind']: continue
            if o['kind'] == 'keeper':                             # el mismo portero cambia de portería en el descanso
                (_, l1, p1), (_, l2, p2) = o['key'].split('_'), o2['key'].split('_')
                v2.set(nom2[rol if (l1 == l2) == (p1 == p2) else otro])
            elif o['guess'].startswith('team') and o2['guess'].startswith('team'):
                v2.set(nom2[rol if o2['guess'] == o['guess'] else otro])

    def _guardar_roles(self):
        if self.motor.ocupado: self.l_err['text'] = 'Espera a que acabe lo que está en marcha.'; return
        eleccion = {o['key']: k for o, v, nom in self.roles for k, x in nom.items() if x == v.get() and k}
        faltan = [n for k, n in (('home', self.cfg.get('home_team')), ('away', self.cfg.get('away_team'))) if k not in eleccion.values()]
        if faltan: self.l_err['text'] = 'Revisa: di al menos una fila de jugadores de ' + ' y de '.join(faltan) + '.'; return
        av = [t for k, t in (('referee', 'el árbitro'), ('gk_home', 'el portero local'), ('gk_away', 'el portero visitante')) if k not in eleccion.values()]
        if av and not messagebox.askyesno('Quién es quién', 'No has señalado ' + ', '.join(av) + '. Se puede seguir, pero se distinguirá peor.\n\n¿Seguir así?'): return
        import roles
        kits, alto = roles.save(self.od, eleccion)
        cambia = kits != self.cfg.get('kits') or alto != self.cfg.get('home_attacks_high_x')
        self.guardar(kits=kits, **({'home_attacks_high_x': alto} if alto is not None else {}))
        self.marcar(tiempos=False)
        self.ir(3)
        self._buscar_tiempos()

    # ── 4. tiempos ──
    def _buscar_tiempos(self):
        self.etapas('Buscando saques y finales, y comprobando equipos', 'times', self._fin_tiempos); self.ir(3)

    def _fin_tiempos(self, bien, sal):
        self.marcar(avisos=[re.sub(r'^\[AVISO\]\s*', '', s) for s in sal if s.startswith('[AVISO]')]); self.refrescar(3)

    def p_tiempos(self):
        self.titulo('Los tiempos', 'Minuto de vídeo en que empieza y acaba cada parte. Se buscan solos por los saques de centro; corrígelos si hace falta.')
        sd = self.od / 'setup'
        if self.motor.ocupado: self.nota('Trabajando. Tarda un par de minutos.', TXT); return
        r = leer_json(sd / 'times_auto.json')
        if not r: self.boton(self.fila(), 'Buscar los tiempos', self._buscar_tiempos, True); return
        h = self.cfg.get('halves') if isinstance(self.cfg.get('halves'), dict) else r.get('halves')
        if not r.get('halves'): self.nota('No he encontrado los dos saques. Escribe los minutos a mano.', WARN)
        for t in r.get('avisos', []): self.nota('· ' + t, WARN)
        f = self.fila(); self.v_t = []
        for j, t in enumerate(('Empieza la 1.ª parte', 'Acaba la 1.ª parte', 'Empieza la 2.ª parte', 'Acaba la 2.ª parte')):
            q = tk.Frame(f, bg=BG); q.pack(side='left', padx=(0, 18)); tk.Label(q, text=t, bg=BG, fg=SUB).pack(anchor='w')
            v = tk.StringVar(value=mmss(h[('t1', 't2')[j // 2]][j % 2]) if h else ''); self.v_t.append(v); ttk.Entry(q, textvariable=v, width=12, font=('Segoe UI', 13)).pack()
        self.h0 = h; self.t0 = [v.get() for v in self.v_t]
        self.nota('Minutos y segundos del vídeo (por ejemplo 51:35 o 1:07:39).')
        f = self.fila(); self.boton(f, 'Está bien, seguir', self._tiempos_ok, True); self.boton(f, 'Aplicar cambios y volver a mirar', self._tiempos_cambiar)
        self.l_err = self.nota('', BAD)
        if self.imagen(sd / 'times_frames.jpg'): self.nota('Cada fila: 12 segundos antes, el momento justo y 12 segundos después.')
        if (sd / 'equipos.png').exists():
            tk.Label(self.zona, text='¿Está cada uno en su equipo?', bg=BG, fg=TXT, font=('Segoe UI Semibold', 14)).pack(anchor='w', padx=28, pady=(14, 0))
            for t in (leer_json(sd / 'app.json') or {}).get('avisos', []): self.nota('· ' + t, WARN)
            self.nota('Cada fila debería tener solo gente de ese equipo. Si no, vuelve al paso «Quién es quién».'); self.imagen(sd / 'equipos.png')

    def _leer_tiempos(self):
        """Los tiempos escritos; los que no se han tocado conservan su valor exacto (la casilla redondea al segundo)."""
        try: t = [a_minutos(v.get()) if v.get() != o or not self.h0 else self.h0[('t1', 't2')[j // 2]][j % 2] for j, (v, o) in enumerate(zip(self.v_t, self.t0))]
        except ValueError: self.l_err['text'] = 'Escribe los cuatro tiempos como 51:35.'; return None
        if not (t[0] < t[1] <= t[2] < t[3]) or min(t[1] - t[0], t[3] - t[2]) < 5: self.l_err['text'] = 'Los tiempos no van en orden.'; return None
        d = info_video(ROOT / self.cfg['video_pan'])
        if d and t[3] > d['n'] / d['fps'] / 60 + .1: self.l_err['text'] = 'El último tiempo se pasa de la duración del vídeo.'; return None
        return {'t1': [round(t[0], 2), round(t[1], 2)], 't2': [round(t[2], 2), round(t[3], 2)]}

    def _guardar_tiempos(self):
        h = self._leer_tiempos()
        if h and h != self.h0: self.guardar(halves=h)
        return h

    def _tiempos_cambiar(self):
        if self._libre() and self._guardar_tiempos(): self._buscar_tiempos()

    def _tiempos_ok(self):
        if self._guardar_tiempos(): self.marcar(tiempos=True); self.ir(4)

    # ── 5. análisis ──
    def p_analisis(self):
        self.titulo('El análisis', 'Ya no hace falta nada más de ti. Deja el portátil enchufado y con la tapa abierta.')
        od = self.od; det = all((od / f'detections_{k}.npz').exists() for k in ('t1', 't2'))
        std = self.cfg.get('video_std'); std = bool(std) and (ROOT / std).exists(); balon = (od / 'ball').is_dir()
        self.v_b, self.v_ia = tk.BooleanVar(value=balon), tk.BooleanVar(value=False)
        b = ttk.Checkbutton(self.zona, variable=self.v_b, text='Balón ampliado con el vídeo normal: unas 2 horas más, mucho mejor balón'); b.pack(anchor='w', padx=28, pady=3)
        if not std or balon: b['state'] = 'disabled'
        ttk.Checkbutton(self.zona, variable=self.v_ia, text='Crónica escrita por la IA (usa tu sesión de Claude Code)').pack(anchor='w', padx=28, pady=3)
        f = self.fila((14, 6)); b = self.boton(f, 'Volver a calcular' if self.hecho(4) else 'Empezar el análisis', self._empezar, True)
        if self.motor.ocupado: b['state'] = 'disabled'
        if self.hecho(4): self.boton(f, 'Ver resultados', lambda: self.ir(5))
        self.nota('La detección ya está hecha y no se repite; lo demás son unos minutos.' if det else 'La detección tarda alrededor de una hora en este portátil; lo demás, unos minutos.')
        self.l_et = {}
        for k, t in (('detect', 'Detectar jugadores'), ('ball', 'Balón ampliado'), ('track', 'Seguir a cada jugador y asignar equipos'), ('metrics', 'Métricas'),
                     ('figures', 'Figuras'), ('clips', 'Clips de vídeo'), ('informe', 'Informe'), ('report', 'Crónica')):
            l = tk.Label(self.zona, text=f'○   {t}', bg=BG, fg=SUB, font=('Segoe UI', 12)); l.pack(anchor='w', padx=28, pady=2); self.l_et[k] = (l, t)
        for k, e in getattr(self, 'est_et', {}).items():
            if self.motor.ocupado: self._et(k, e)

    def _et(self, k, e):
        self.est_et[k] = e
        if self.paso == 4 and k in getattr(self, 'l_et', {}):
            l, t = self.l_et[k]; s, c = {'va': ('▶', ACC), 'ok': ('✓', OK), 'mal': ('✖', BAD), 'no': ('–', SUB)}[e]
            l.configure(text=f'{s}   {t}', fg=c)

    def _empezar(self, rehacer=False):
        if not self._libre(): return
        if self.hecho(4) and not messagebox.askyesno('Volver a calcular', 'Este partido ya tiene resultados y se van a sustituir. ¿Seguir?'): return
        if shutil.disk_usage(ROOT).free < 1.5e9: messagebox.showwarning('Disco lleno', 'Queda menos de 1,5 GB libre. Haz sitio antes de empezar.'); return
        et = ['detect'] + ['ball'] * self.v_b.get() + ['track', 'metrics', 'figures', 'clips', 'informe'] + ['report'] * self.v_ia.get()
        self.est_et = {k: 'no' for k in ('ball', 'report') if k not in et}
        self._total = None
        self._seguir(et, ['--force'] if rehacer else [])

    def _seguir(self, et, extra=()):
        if not et:
            d = preparar_entrega(self.od, ROOT / 'entregas' / self.cfg['name']); self.log(f'Carpeta para entregar: {d}\n')
            self.estado('Partido terminado'); self.bell(); self.ir(5); return
        k, resto = et[0], et[1:]
        if not getattr(self, '_total', None) or len(et) > len(self._quedan): self._total, self._ini = sum(PESOS[x] for x in et), time.time()
        self._quedan = et
        hecho = self._total - sum(PESOS[x] for x in et)
        self.motor.tramo = (100 * hecho / self._total, 100 * PESOS[k] / self._total)

        def fin(bien, sal):
            self._et(k, 'ok' if bien else 'mal')
            if bien: return self._seguir(resto)
            if k == 'detect' and any('--force' in s for s in sal) and not self.motor.parado:
                if messagebox.askyesno('Han cambiado los tiempos', 'La detección que hay es de otros minutos. ¿La rehago? Tarda alrededor de una hora.'):
                    if (self.od / 'ball').is_dir(): (self.od / 'ball').rename(self.od / f'ball_anterior_{int(time.time())}')     # iba con la detección vieja
                    self._seguir(et, ['--force'])
        self.etapas({'detect': 'Detectando jugadores', 'ball': 'Balón ampliado', 'track': 'Siguiendo jugadores', 'metrics': 'Calculando métricas', 'figures': 'Dibujando figuras',
                     'clips': 'Montando clips', 'informe': 'Creando el informe', 'report': 'Escribiendo la crónica'}[k], k, fin, extra)
        self._et(k, 'va')
        if self.paso == 4:
            for w in self.zona.winfo_children():
                for b in w.winfo_children():
                    if isinstance(b, ttk.Button): b['state'] = 'disabled'

    # ── 6. resultados ──
    def p_resultados(self):
        inf = self.od / 'informe' / 'index.html'; ent = ROOT / 'entregas' / self.cfg['name']
        gs = leer_json(self.od / 'metrics' / 'goals.json') or []
        h, a = (sum(g['team'] == k for g in gs) for k in ('home', 'away'))
        self.titulo('Resultados', f'{self.cfg.get("home_team")} {h} – {a} {self.cfg.get("away_team")}')
        if not inf.exists(): self.nota('Todavía no hay informe. Lanza el análisis en el paso anterior.', WARN); return
        f = self.fila(); self.boton(f, 'Abrir el informe', lambda: os.startfile(inf), True)
        self.boton(f, 'Abrir la carpeta para entregar', lambda: os.startfile(ent if ent.exists() else preparar_entrega(self.od, ent)))
        self.boton(f, 'Abrir todos los datos', lambda: os.startfile(self.od))
        tk.Label(self.zona, text='Goles', bg=BG, fg=TXT, font=('Segoe UI Semibold', 14)).pack(anchor='w', padx=28, pady=(16, 0))
        self.nota('Se deducen de los saques de centro, así que se puede escapar el de la última jugada de una parte. El minuto es el del vídeo.')
        self.z_g = tk.Frame(self.zona, bg=BG); self.z_g.pack(anchor='w', padx=28); self.v_goles = []
        for g in gs: self._gol(mmss(g['video_min']), g['team'], g['video_min'])
        f = self.fila(); self.boton(f, 'Añadir gol', self._gol); self.boton(f, 'Guardar goles y actualizar el informe', self._guardar_goles); self.l_err = self.nota('', BAD)
        for n, t in (('equipos_final.png', 'Equipos, decisión final'), ('auto_overlay_A.jpg', 'Calibración')):
            if (self.od / 'setup' / n).exists(): self.nota(t, TXT, pady=(12, 0)); self.imagen(self.od / 'setup' / n)

    def _gol(self, t='', eq='home', exacto=None):
        f = tk.Frame(self.z_g, bg=BG); f.pack(anchor='w', pady=2)
        v, e = tk.StringVar(value=t), tk.StringVar(value=self.cfg[f'{eq}_team']); ttk.Entry(f, textvariable=v, width=9).pack(side='left')
        ttk.Combobox(f, textvariable=e, values=[self.cfg['home_team'], self.cfg['away_team']], state='readonly', width=24).pack(side='left', padx=8)
        it = (v, e, t, exacto); self.v_goles.append(it)
        ttk.Button(f, text='Quitar', command=lambda: (self.v_goles.remove(it), f.destroy())).pack(side='left')

    def _guardar_goles(self):
        if not self._libre(): return
        try: g = sorted(({'video_min': x if x is not None and v.get() == t else round(a_minutos(v.get()), 2), 'team': 'home' if e.get() == self.cfg['home_team'] else 'away'} for v, e, t, x in self.v_goles), key=lambda d: d['video_min'])
        except ValueError: self.l_err['text'] = 'Escribe el minuto de cada gol como 51:35.'; return
        if any(p['video_min'] + .5 > q['video_min'] for q, p in zip(g[1:], g)): self.l_err['text'] = 'Hay dos goles en el mismo minuto: quita uno.'; return
        self.guardar(goals=g); self.est_et = {}; self._total = None
        self._seguir(['metrics', 'figures', 'informe']); self.l_err.configure(text='Actualizando el informe…', fg=SUB)


# ───────────────────────── marcar el campo a mano ─────────────────────────
class Marcador(tk.Toplevel):
    """Se elige una marca en el dibujo del campo y se hace clic donde está en la foto. Las dos cámaras a la vez."""
    ESC, LUPA = .5, 4

    def __init__(self, app):
        super().__init__(app, bg=BG); self.app = app; self.title('Marcar el campo a mano'); self.geometry('1340x800+20+10')
        z = np.load(app.od / 'setup' / 'auto_lines.npz'); self.foto = {c: Image.fromarray(z[f'M{c}'][..., ::-1]) for c in 'AB'}
        self.clics = leer_json(app.od / 'setup' / 'clics.json') or {'A': {}, 'B': {}}; self.cam, self.sel = 'A', 'centro'
        izq = tk.Frame(self, bg=BG); izq.pack(side='left', padx=12, pady=10, anchor='n')
        f = tk.Frame(izq, bg=BG); f.pack(fill='x', pady=(0, 6)); self.b_cam = {}
        for c, t in (('A', 'Cámara A (izquierda)'), ('B', 'Cámara B (derecha)')):
            self.b_cam[c] = ttk.Button(f, text=t, command=lambda c=c: self.camara(c)); self.b_cam[c].pack(side='left', padx=(0, 8))
        self.l_sel = tk.Label(f, bg=BG, fg=ACC, font=('Segoe UI Semibold', 11)); self.l_sel.pack(side='left', padx=8)
        self.cv = tk.Canvas(izq, width=1024, height=512, bg='black', highlightthickness=0, cursor='crosshair'); self.cv.pack()
        self.cv.bind('<Button-1>', self.poner); self.cv.bind('<B1-Motion>', self.poner); self.cv.bind('<Motion>', self.mirar)
        self.cv.bind('<Button-3>', lambda e: self.quitar())
        for k, d in (('Left', (-1, 0)), ('Right', (1, 0)), ('Up', (0, -1)), ('Down', (0, 1))): self.bind(f'<{k}>', lambda e, d=d: self.mover(*d))
        tk.Label(izq, bg=BG, fg=SUB, justify='left', wraplength=1000, font=('Segoe UI', 10),
                 text='1. Elige una marca en el dibujo de la derecha.   2. Haz clic en ella en la foto (arrastra o usa las flechas para afinar; clic derecho la quita).\n'
                      'Con 8 marcas repartidas entre las dos cámaras va bien; mejor si están separadas. Después el programa ajusta las líneas solo.').pack(anchor='w', pady=8)
        f = tk.Frame(izq, bg=BG); f.pack(anchor='w', pady=4)
        self.b_ok = ttk.Button(f, text='Calcular', style='P.TButton', command=self.calcular); self.b_ok.pack(side='left')
        ttk.Button(f, text='Borrar todas', command=self.borrar).pack(side='left', padx=10); self.l_n = tk.Label(f, bg=BG, fg=SUB); self.l_n.pack(side='left')
        der = tk.Frame(self, bg=BG); der.pack(side='left', padx=6, pady=10, anchor='n')
        self.plano = tk.Canvas(der, width=262, height=400, bg='#1f5a38', highlightthickness=0); self.plano.pack(); self.plano.bind('<Button-1>', self.elegir)
        tk.Label(der, text='Arriba: portería izquierda. Izquierda: banda cercana.', bg=BG, fg=SUB, wraplength=250, justify='left', font=('Segoe UI', 9)).pack(anchor='w', pady=4)
        self.lupa = tk.Canvas(der, width=240, height=240, bg='black', highlightthickness=1, highlightbackground=LINE); self.lupa.pack(pady=6)
        self.transient(app); self.camara('A')

    # el plano se dibuja de pie: hacia abajo el largo (x), hacia la izquierda la banda cercana (y = W)
    def _pp(self, k): x, y = cc.metros(k, 100, 64); return 15 + (64 - y) * 232 / 64, 15 + x * 3.7

    def camara(self, c):
        self.cam = c; self.ph = ImageTk.PhotoImage(self.foto[c].resize((1024, 512), Image.LANCZOS))
        if self.sel in ('centro',) or not self.clics[c]: self.sel = 'centro'
        self.pintar()

    def pintar(self):
        self.cv.delete('all'); self.cv.create_image(0, 0, image=self.ph, anchor='nw')
        for k, (u, v) in self.clics[self.cam].items():
            x, y = u * self.ESC, v * self.ESC; c = ACC if k == self.sel else '#ff4d4d'
            self.cv.create_line(x - 9, y, x + 9, y, fill=c); self.cv.create_line(x, y - 9, x, y + 9, fill=c); self.cv.create_oval(x - 5, y - 5, x + 5, y + 5, outline=c)
        p = self.plano; p.delete('all'); q = lambda x, y: (15 + (64 - y) * 232 / 64, 15 + x * 3.7)
        for (x0, y0, x1, y1) in ((0, 0, 100, 64), (0, 0, 50, 64), (0, 11.84, 16.5, 52.16), (83.5, 11.84, 100, 52.16), (0, 22.84, 5.5, 41.16), (94.5, 22.84, 100, 41.16)):
            p.create_rectangle(*q(x0, y0), *q(x1, y1), outline='#dfe')
        p.create_oval(*q(50 - 9.15, 32 - 9.15), *q(50 + 9.15, 32 + 9.15), outline='#dfe')
        for k in cc.MARCAS:
            x, y = self._pp(k); en = [c for c in 'AB' if k in self.clics[c]]
            p.create_oval(x - 5, y - 5, x + 5, y + 5, fill=ACC if k == self.sel else '#ff4d4d' if self.cam in en else '#ffb3b3' if en else '#12331f', outline='white')
        for c, b in self.b_cam.items(): b.configure(style='P.TButton' if c == self.cam else 'TButton')
        a, b = (len(self.clics[c]) for c in 'AB'); self.l_n['text'] = f'Marcas: {a} en A, {b} en B' + ('' if a + b >= 6 else '  (mínimo 6)')
        self.b_ok['state'] = 'normal' if a + b >= 6 else 'disabled'; self.l_sel['text'] = cc.MARCAS[self.sel][0]

    def elegir(self, e): self.sel = min(cc.MARCAS, key=lambda k: (self._pp(k)[0] - e.x) ** 2 + (self._pp(k)[1] - e.y) ** 2); self.pintar()

    def poner(self, e):
        if 0 <= e.x < 1024 and 0 <= e.y < 512: self.clics[self.cam][self.sel] = [e.x / self.ESC, e.y / self.ESC]; self.pintar(); self.mirar(e)

    def mover(self, dx, dy):
        p = self.clics[self.cam].get(self.sel)
        if p: p[0] += dx; p[1] += dy; self.pintar(); self._lupa(*p)

    def quitar(self): self.clics[self.cam].pop(self.sel, None); self.pintar()

    def borrar(self): self.clics = {'A': {}, 'B': {}}; self.pintar()

    def mirar(self, e): self._lupa(e.x / self.ESC, e.y / self.ESC)

    def _lupa(self, u, v):
        r = 120 / self.LUPA; self.ph2 = ImageTk.PhotoImage(self.foto[self.cam].crop((int(u - r), int(v - r), int(u + r), int(v + r))).resize((240, 240), Image.BICUBIC))
        self.lupa.delete('all'); self.lupa.create_image(0, 0, image=self.ph2, anchor='nw')
        self.lupa.create_line(120, 0, 120, 240, fill=ACC); self.lupa.create_line(0, 120, 240, 120, fill=ACC)

    def calcular(self):
        if self.app._libre(): self.app.calibrado_a_mano(self.clics); self.destroy()


def main():
    if len(sys.argv) > 2 and sys.argv[1] == '--lamina':             # tarea interna: lámina de colores
        import roles
        import run_match as rm
        cfg = rm.load_config(sys.argv[2]); roles.candidates(cfg, rm.out_dir(cfg)); return
    if os.name == 'nt': ctypes.windll.user32.SetProcessDPIAware()
    App(sys.argv[1] if len(sys.argv) > 1 else None).mainloop()


if __name__ == '__main__':
    main()