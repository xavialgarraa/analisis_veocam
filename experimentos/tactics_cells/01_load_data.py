# ═══════════════════════════════════════════════════════════
#  CARGA DEL CSV DE TRAYECTORIAS
#  Generado por veo_tracking_banyoles.ipynb (celda 11)
# ═══════════════════════════════════════════════════════════

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle, Circle, Arc, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull, Voronoi, voronoi_plot_2d
from collections import defaultdict
import warnings, os
warnings.filterwarnings('ignore')

# ── Parametros — edita aqui ────────────────────────────────
CSV_PATH    = "tracking_veo_panoramico_banyoles_f18000-18900.csv"
L_M         = 98.0    # longitud del campo (m)
A_M         = 61.0    # anchura del campo (m)
FPS         = 30.0    # fps del video original
# Velocidad — todo se muestra en km/h en las graficas
# 1 m/s = 3.6 km/h
MS_TO_KMH   = 3.6
SPRINT_KMH  = 25.0    # umbral sprint en km/h  (~7 m/s)
SPRINT_MS   = SPRINT_KMH / MS_TO_KMH   # equivalente en m/s (usado internamente)
JOG_KMH     = 11.0    # trote (11-18 km/h)
RUN_KMH     = 18.0    # carrera (18-25 km/h)
PRESS_DIST  = 5.0     # distancia (m) para considerar presion al portador
BALL_DIST   = 2.0     # distancia (m) jugador-balon para posesion

DARK_BG     = '#0d1117'
GRASS_DARK  = '#1a472a'
GRASS_LIGHT = '#215732'
LINE_COLOR  = 'white'

COLOR_MAP = {
    'player_home': '#DC143C',
    'player_away': '#1E90FF',
    'gk_home':     '#FF00FF',
    'gk_away':     '#00CED1',
    'referee':     '#FFD700',
    'unknown':     '#888888',
    'ball':        '#FF6B35',
}
CLASSES_ORDER = ['player_home', 'player_away', 'gk_home', 'gk_away', 'referee']
TEAM_HOME = ['player_home', 'gk_home']
TEAM_AWAY = ['player_away', 'gk_away']

# ── Carga ──────────────────────────────────────────────────
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(
        f"No se encontro {CSV_PATH}.\n"
        "Ejecuta primero veo_tracking_banyoles.ipynb (celda 11 - Exportacion)."
    )

df = pd.read_csv(CSV_PATH)
# Asegurarse de que la columna time_s existe
if 'time_s' not in df.columns and 'frame' in df.columns:
    df['time_s'] = (df['frame'] - df['frame'].min()) / FPS

# CSV opcional del balon
CSV_BALL = CSV_PATH.replace('.csv', '_ball.csv')
df_ball = pd.read_csv(CSV_BALL) if os.path.exists(CSV_BALL) else pd.DataFrame()
if len(df_ball) and 'time_s' not in df_ball.columns:
    df_ball['time_s'] = (df_ball['frame'] - df_ball['frame'].min()) / FPS

# ── Resumen ─────────────────────────────────────────────────
t_total = df['time_s'].max() - df['time_s'].min() if len(df) else 0
print(f"Datos cargados: {len(df)} registros  |  "
      f"{df['gid'].nunique()} IDs  |  {t_total:.1f} s")
print(f"Columnas: {list(df.columns)}")
if len(df_ball):
    print(f"Balon: {len(df_ball)} registros")
else:
    print("Balon: sin datos (ejecuta con MODEL_BALL configurado)")

# Filtrar 'unknown' para metricas (mantener en df original)
df_known = df[df['cls'].isin(CLASSES_ORDER)].copy()
print(f"\nSin 'unknown': {len(df_known)} registros "
      f"({100*len(df_known)/len(df):.1f}% del total)")
