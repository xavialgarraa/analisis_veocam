# ═══════════════════════════════════════════════════════════
#  CONFIGURACION — edita solo este bloque
# ═══════════════════════════════════════════════════════════

# --- Rutas -------------------------------------------------------
VIDEO_PATH       = "data/videos/veo_panoramico_banyoles.mp4"
H_A_PATH         = "data_videos_veo_panoramico_banyoles_frame18000_top_homography.npy"
H_B_PATH         = "data_videos_veo_panoramico_banyoles_frame18000_bot_homography.npy"
MODEL_PLAYERS    = "runs/detect/modelo_players_v23/weights/best.pt"
PROTO_DAY_PATH   = "prototypes_banyoles_day.pkl"
PROTO_NIGHT_PATH = "prototypes_banyoles_night.pkl"
PROTO_PATH       = "prototypes_banyoles.pkl"   # fallback si no hay dual

# --- Campo -------------------------------------------------------
L_M   = 98.0    # longitud (m)
A_M   = 61.0    # anchura  (m)
ESCALA = 10     # px por metro en el mapa 2D

# --- Modelos -----------------------------------------------------
MODEL_BALL       = "runs/detect/modelo_ball_v33/weights/best.pt"

# --- Deteccion ---------------------------------------------------
# Sube CONF_THRESH si hay demasiadas detecciones falsas (espectadores,
# banquillo, fotografos). Con 0.50-0.55 se eliminan la mayoria.
CONF_THRESH        = 0.52   # subido de 0.45 para filtrar falsos positivos
CONF_BALL          = 0.40
BRIGHT_THRESH      = 75.0   # umbral brillo dia/noche
CLASSIFY_MAX_SCORE = 80.0   # score color > umbral → clase 'unknown'

# --- Filtros post-deteccion --------------------------------------
# NMS global: si 2 detecciones estan a menos de GLOBAL_NMS_M metros
# en el campo se fusionan (la de mayor confianza se queda).
# Elimina duplicados de la costura que escapan al seam dedup.
GLOBAL_NMS_M   = 2.5    # metros minimos entre detecciones distintas
MAX_DETS_FRAME = 26     # maximo de jugadores por frame (11+11+ref+3 margen)

# --- Costura A/B (seam deduplication) ----------------------------
SEAM_MARGIN_M  = 6.0   # margen ampliado (era 4.0) — mas solapamiento cubierto
SEAM_FUSION_M  = 2.5   # distancia ampliada (era 1.5) — absorbe error de homografia

# --- Tracking ----------------------------------------------------
TRACK_MAX_DIST_M  = 6.0
TRACK_WINDOW_S    = 7.0   # segundos sin deteccion antes de expirar un ID
TRACK_CLASS_W     = 8.0   # penalizacion (m) si clase no coincide

# --- Segmento a procesar -----------------------------------------
START_FRAME = 18000   # frame de inicio  (cambia libremente)
N_FRAMES    = 900     # frames a procesar  (900 = 30 s a 30 fps)

# --- Colores -----------------------------------------------------
CLASSES_ORDER = ['player_home', 'player_away', 'gk_home', 'gk_away', 'referee']
COLOR_MAP_BGR = {
    'player_home': (0,   0,   220),
    'player_away': (220, 60,  0),
    'gk_home':     (230, 0,   230),
    'gk_away':     (0,   200, 200),
    'referee':     (0,   220, 220),
}
COLOR_MAP_HEX = {
    'player_home': '#DC143C',
    'player_away': '#1E90FF',
    'gk_home':     '#FF00FF',
    'gk_away':     '#00CED1',
    'referee':     '#FFD700',
}
TEAM_COLORS = COLOR_MAP_HEX
BALL_COLOR  = '#FF6B35'
DARK_BG     = '#0d1117'
GRASS_DARK  = '#1a472a'
GRASS_LIGHT = '#215732'
LINE_COLOR  = 'white'
