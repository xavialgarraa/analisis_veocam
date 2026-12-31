# Flujo anterior (motor v3, con PKL de prototipos)

> Histórico. Solo se usa si el YAML tiene `prototypes_day` y no `engine: v5` (configs en `configs/motor_anterior/`).
> Los guiones que se citan están en `herramientas/motor_anterior/`: antepón esa ruta a sus órdenes.
> El flujo actual está en [NUEVO_PARTIDO.md](NUEVO_PARTIDO.md).


Se usa si el YAML tiene `prototypes_day` y no `engine: v5`. Se conserva para reproducir los partidos ya procesados.


Todo el procesado sale de **un YAML por partido** (`configs/`) y deja los resultados en
`outputs/<name>/`. Se lanza con `run_match.py`. Usa siempre el entorno con CUDA:

```bash
./venv/Scripts/python.exe -X utf8 run_match.py configs/mi_partido.yaml
```

## 0. Qué hace falta por partido

| Cosa | Cómo se obtiene | Frecuencia |
|---|---|---|
| Vídeo panorámico (2048×2048) y estándar (1080p) | descarga de VEO → `data/videos/` | por partido |
| Tiempos de juego (inicio/fin de cada parte) | `marcar_tiempos.py` | por partido |
| Homografía de cada cámara (A=top, B=bottom) | `homografia_interactiva.py` | **por campo** (se reutiliza) |
| Prototipos de color de equipos/porteros/árbitro | `generar_prototipos_v3.py` | por partido |
| Medidas reales del campo (largo × ancho) | medir / preguntar al club | por campo |

## 1. Calibración desde cero (≈ 30–40 min de trabajo manual por partido nuevo)

**1.1 Tiempos de juego** (sobre el vídeo *estándar*):
```bash
python marcar_tiempos.py data/videos/mi_partido_std.mp4     # teclas 1-4, S guarda tiempos_partido.json
mv tiempos_partido.json data/videos/mi_partido_tiempos.json
```

**1.2 Homografías** (una por cámara; elige un frame con el campo bien visible, p. ej. durante el partido):
```bash
python homografia_interactiva.py --video data/videos/mi_partido_pan.mp4 --half top    --frame 20000 \
    --longitud 98 --anchura 61 --salida data/videos/miCampo_camA_homography.npy
python homografia_interactiva.py --video data/videos/mi_partido_pan.mp4 --half bottom --frame 20000 \
    --longitud 98 --anchura 61 --salida data/videos/miCampo_camB_homography.npy
```
Opcional: `--usar_ia` pre-coloca las marcas con visión de Claude (hay que revisarlas y confirmar con `S`).
Apunta el error de reproyección que imprime — es un resultado a reportar (cap. 9, Tabla de calibración).
Marca **≥ 8 puntos** por cámara y reparte bien (líneas de banda, área, círculo central).

**1.3 Prototipos de color** (hacerlo DESPUÉS de rellenar `halves:` y `home_attacks_high_x` en el YAML):
```bash
python generar_prototipos_v3.py --config configs/mi_partido.yaml
```
Con `--config` el generador toma del YAML el vídeo, el modelo, las homografías, las medidas del campo y la salida, y
**muestrea las dos partes enteras** (≈300 instantes × 2 cámaras; `--n_frames` lo cambia). Así entran sol/sombra, el cambio
de luz y los dos lados del campo. (Sin `--config` solo mira los 180 s iniciales: no lo uses para un partido real.)
**Modo automático (sin ventanas):** si ya hay un PKL aproximado con los colores de los dos equipos,
`python generar_prototipos_v3.py --config configs/mi_partido.yaml --auto_from PKL_PREVIO.pkl --n_frames 150` (~2,5 min).
El PKL previo solo dice qué color es cada equipo; árbitro y porteros se separan por tono de camiseta y por posición. Guarda
`<prototypes_day>.galeria.png`: **revísala siempre** (una fila por clase, recortes al azar). No sobrescribe un PKL existente.
Un prototipo puede llevar `variants` (misma camiseta con otra luz); el clasificador usa la más cercana.

Modo interactivo: valida los clústeres en la galería (S aceptar · D dividir · X saltar). Etiqueta local/visitante, porteros y árbitro.
Si hay cambio de luz (día→noche) genera dos PKL (`_day`/`_night`) y pon el segundo en `prototypes_night`.
El `max_dist` de los PKL nuevos usa la misma métrica que el clasificador (antes era euclídeo y daba umbrales absurdos).

Qué esperar y cómo se compensa:
- El **portero de campo** (negro, gris…) y el **árbitro** suelen parecerse al equipo visitante oscuro o entre sí
  (en Torroella: distancia 0,15–0,23 entre gk_home, gk_away y árbitro). `check` lo avisa. No es un fallo del PKL:
  por eso el portero se decide por **posición** (§Decisión de equipo por track) y el color solo confirma.
- Si local y visitante salen con distancia < 0,25, la clasificación de jugadores de campo será poco fiable: rehaz clústeres.

## 2. Configurar y comprobar (hacerlo SIEMPRE antes de lanzar 3 h de GPU)

```bash
cp configs/TEMPLATE.yaml configs/mi_partido.yaml     # rellena rutas, equipos, medidas del campo
python run_match.py configs/mi_partido.yaml --stages times    # 1.º: propone inicio/fin de cada parte (~2 min)
#   -> rellena `halves:` en el YAML tras revisar las miniaturas
python run_match.py configs/mi_partido.yaml --stages check    # 2.º: calibración + colores + dirección sugerida (~1 min)
```
(El orden importa: `check` sugiere la dirección de ataque usando los porteros de la 1.ª parte, así que necesita `halves`.)
- **`check`** → `outputs/<name>/setup/check.png`: el campo proyectado (verde) debe caer sobre las líneas del césped en
  las dos cámaras, y la vista cenital debe mostrar jugadores repartidos por todo el campo, con ~11 por equipo.
  Si todos los jugadores salen amontonados o el campo proyectado cae en el cielo, la homografía no sirve
  (típico si se calculó con otro preprocesado: debe hacerse sobre el frame ya corregido, que es lo que hace `homografia_interactiva.py`).
  Los cuadros de color indican la clase de cada detección: si hay muchos `unknown` o equipos descompensados, hay que rehacer prototipos.
- **`times`** → `setup/times.png` (jugadores dentro del campo en el tiempo), `times.json` y `times_frames.jpg`
  (miniaturas del vídeo estándar en inicio/fin de cada parte). **Revisa las miniaturas**: el inicio debe ser el saque
  de centro. Copia los minutos propuestos a `halves:` del YAML (o usa `marcar_tiempos.py`).
- **Dirección de ataque** (`home_attacks_high_x`): `true` = el local ataca hacia x alto (portería en x=L) en el 1T.
  OJO: en `pipeline_core` el parámetro histórico `home_attacks_left` significa exactamente eso, y la etiqueta de la app
  ("defiende la portería izquierda") es lo contrario. Afecta a territorio, línea defensiva, dominancia **y** a la detección
  de porteros por posición. Para acertar: haz una prueba corta (`--max-minutes 3`) y mira el aviso `[dir]` de la etapa
  `metrics`, que compara el valor configurado con la posición real de los porteros.

```bash
python run_match.py configs/mi_partido.yaml --stages process --max-minutes 2   # prueba de 4 min
python run_match.py configs/mi_partido.yaml --stages metrics,figures,clips
```

## Decisión de equipo / portero / árbitro por track (`team_repair.py`)

El clasificador decide fotograma a fotograma y por color; el resultado crudo parpadea y confunde porteros. Al cargar los
registros (`run_match.load_records`, activado por defecto, `processing.team_repair: false` lo desactiva) cada track pasa por:
1. **Porteros por posición**: en ventanas de 15 s, el track con más tiempo dentro del área propia (19,5 m, + 6 m de margen)
   que no sea del color de campo de su equipo es el portero. Un solo portero por equipo y frame.
2. **Equipo/árbitro por Viterbi** por track: cambiar de equipo cuesta ≈ 2,5 s de evidencia contraria; el ruido corto desaparece.
Se cachea en `records_repaired.pkl`. Todas las etapas (métricas, figuras, clips, informe) usan la etiqueta reparada.
Valida el resultado mirando los clips: portero (color y que sea uno), árbitro y colores estables.

## 3. Lanzar el partido completo

```bash
./venv/Scripts/python.exe -X utf8 run_match.py configs/mi_partido.yaml     # process,metrics,figures,clips
```
- **1T y 2T se procesan en paralelo** en dos procesos (el tracker se reinicia en el descanso, así que son independientes).
  Con un solo proceso la GPU se usa ~35 %; en paralelo se llega a ~18 fps efectivos. Un partido completo (~85–95 min de
  juego) tarda **≈ 2,3 h**. Si lanzas dos partidos a la vez, la GPU se reparte (~19 fps en total).
  Resultado idéntico al secuencial (se valida: 1T idéntico, 2T con el mismo ritmo de detección). `--no-parallel` fuerza un solo proceso.
- Los IDs de la 2.ª parte se desplazan +100000 para no chocar con los de la 1.ª.
- Logs en `outputs/<name>/log_t1.txt` y `log_t2.txt` (la línea `[proc]` da fps y ETA).
- Escribe `partial_t*.pkl` cada 10 min; Ctrl-C guarda lo procesado.
- Es un portátil: pon el equipo a **no suspender con corriente**, no cierres la tapa y conéctalo a la red.
- Las etapas se pueden repetir sin reprocesar: `--stages metrics,figures,clips` (minutos).
- El informe narrativo con IA es opcional: `--stages report`. Usa `claude -p` con tu sesión de Claude Code (sin API key; gasta de tu plan). Modelo: `report: {model: opus}` en el YAML.


## Cola nocturna (varios partidos seguidos)

```bash
./venv/Scripts/python.exe -X utf8 run_queue.py configs/partido_a.yaml configs/partido_b.yaml
```
Valida primero los ficheros de todos los YAML, procesa los partidos **uno detrás de otro** (la GPU ya se satura con las dos
partes de un solo partido), sigue con el siguiente si uno falla y escribe `outputs/queue_report.txt`.

## Estimación de tiempos (RTX 5050 portátil, medido)

| Fase | Tiempo | Quién |
|---|---|---|
| Copiar vídeos a `data/videos/` | 5–15 min | tú (**ojo al disco**: 11–16 GB por partido) |
| `marcar_tiempos.py` (o `times` + revisar miniaturas) | 5 min | tú |
| Homografía, 2 cámaras (`homografia_interactiva.py`) | 10–15 min cada una | tú (manual) |
| Prototipos de color (`generar_prototipos_v3.py`) | 10–15 min | tú (manual) |
| `check` + corregir lo que avise | 2–10 min | tú + máquina |
| **Procesado del partido (1T+2T en paralelo)** | **≈ 2,5 h** (partido de ~95 min de juego a ~18 fps) | máquina |
| Métricas (3 periodos) + figuras + clips | 10–20 min | máquina |
| **Total por partido** | **≈ 3 h de máquina + ≈ 45–60 min manuales** | |

Dos partidos nuevos seguidos: **≈ 6 h de máquina** (los 4 procesos comparten una GPU saturada; no hay ahorro en paralelo).
Prepara a mano los dos partidos primero (calibración + prototipos + `check` OK) y lanza `run_queue.py` al irte a dormir.

## 4. Qué sale en `outputs/<name>/`

```
records.pkl              registros crudos (frame, gid, cls, x_m, y_m, conf, speed, cam) + meta
tracking.csv · ball.csv  lo mismo en CSV
meta.json                reproducibilidad: git commit, versiones, hash de modelos, constantes del pipeline, config, tiempos
metrics/
  summary.json           métricas por periodo (total, 1T, 2T)  ← fuente de verdad de los números
  summary_flat.csv       lo mismo en plano, una fila por métrica
  tablas_metricas.tex    tablas LaTeX con coma decimal, listas para el capítulo de resultados
  tracking_quality.json  IDs crudos/consolidados, duraciones de track, % unknown, det/frame
  physical_*.csv · dominance_*.csv · tactical_perframe_*.csv · zones_lineup_*.json
figures/                 heatmaps, bloque posicional, presión, dominancia, físico, formación, fragmentación de IDs
clips/ clips_panoramic/  mp4 H.264; por defecto estilo `panoramic`: cámaras A y B del panorámico + panel táctico (index.json)
informe/index.html       INFORME INTERACTIVO autocontenido (ver abajo)
```

## Informe interactivo (`--stages informe`, o `python match_report.py configs/x.yaml`)

Un único HTML sin internet (funciona en móvil y en el navegador del analista). Se entrega la carpeta del partido con
`informe/`, `clips_panoramic/` y `figures/` juntas (los vídeos y figuras se enlazan en relativo). Contiene:
barra de minutos (Partido/1T/2T o arrastrando) que recalcula KPIs, dominancia, forma del equipo, mapas de calor y tabla
de jugadores; **repetición táctica** segundo a segundo con líneas defensivas, IDs y balón; clips; figuras; CSV e impresión a PDF.
Posesión/territorio/sprints «oficiales» solo existen por periodo completo (vienen de `summary.json`).

## 5. Ablación del tracker (evidencia cuantitativa)

```bash
python run_ablation.py configs/mi_partido.yaml --start-min 25 --minutes 5
```
Corre el mismo fragmento con V3 completo, V3 sin Re-ID, V3 con buffer corto, ByteTrack y Kalman base y
escribe `outputs/<name>__ablation/table.tex`. (~10 min de GPU por variante y 5 min de vídeo.)

## 6. Qué entregar por partido (propuesta)

1. `tablas_metricas.tex` + `summary.json` (números exactos citables).
2. 6 figuras × (total, 1T, 2T) — usar total + 1 de cada parte en la memoria.
3. 2–4 clips (`n_auto` + los que se marquen a mano en `clips.list`): goles, ocasiones, una fase de presión alta.
4. `meta.json` como apéndice de reproducibilidad (versión del código, modelos, parámetros).
5. Tabla de ablación del tracker y `tracking_quality.json`.
6. Error de reproyección de la homografía de ese campo.

## Notas de metodología (para que cuadre con la memoria)

- El procesado es el mismo que la app (`pipeline_core.process_segment`, config de la app: `conf=0,35`, `imgsz=1280`,
  `skip=3`, tracker V3). Solo cambian dos optimizaciones **equivalentes**: preprocesado VEO en GPU
  (diferencia media 0,15/255 por píxel; distancia mediana entre detecciones 0,000 m) y salto del descanso.
- La **consolidación de IDs** y el **índice de dominancia** estaban solo en el notebook `veo_tactics_banyoles.ipynb`;
  ahora están en `match_analysis.py` con los mismos parámetros. Diferencia: la dirección de ataque sale de la
  configuración y cambia en el descanso (el notebook la deducía del centroide medio, válido solo para una parte).
- **Línea defensiva** = media de los 3 jugadores de campo más retrasados de cada equipo (sin portero), solo en los instantes
  con 9 o más vistos, suavizada con mediana temporal de ~2,5 s (`DEF_LINE_RANK`, `DEF_LINE_MIN_N` y `DEF_LINE_SMOOTH_OBS` en
  `pipeline_core`). Hasta el 26-12-2026 era el 3.er jugador más retrasado. El cap. 8 define la zaga de cuatro (4.º): documentar
  la diferencia. Desde el 26-12-2026 se publica en dos valores, `def_line_low` (juego en campo propio) y `def_line_high` (campo rival),
  con margen `_ci` y el tiempo en campo propio `play_own_pct`. `avg_def_line` (todo el partido) se conserva, pero no se enseña.
- **Detección: `processing.nms_m`** (por defecto 1,5 m; antes 2,5 m fijo). El NMS global del pipeline fundía en una sola
  a jugadores distintos a <2,5 m (duelos, marcajes: ~4 pares por fotograma). En 3 min de Torroella 1T: 14,9 -> 15,9 filas por
  fotograma (+7 %) con el mismo nº de IDs. El detector YOLO ya ve ~22 jugadores/fotograma en campo; el resto se perdía aquí.
  Bajar `conf_thresh` o subir `imgsz` casi no ayuda (22,6 -> 24,4 con conf 0,25) y mete falsos positivos. Los partidos ya
  procesados (Torroella, Banyoles) usaron 2,5 m; solo se benefician si se reprocesan.
- `generar_prototipos_v3.py --config` usa ahora conf, imgsz y SAM **del YAML** (sin SAM por defecto, como el procesado), la
  zona de portero `GK_ZONE_M` (19,5 m) y al final imprime la distancia entre prototipos con avisos.
- `metrics/team_quality.json` (y aviso por consola) resume la decisión de equipo: % de filas reetiquetadas, cobertura de porteros
  y árbitro, cambios de etiqueta por track. Avisa si un portero aparece en <50 % de los fotogramas (suele indicar prototipos o
  `home_attacks_high_x` mal).
- Las distancias por jugador se calculan como en el cap. 9: suma de metros de todos los IDs del equipo ÷ 10.
