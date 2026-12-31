# Análisis táctico de fútbol amateur con cámara VEO

Sistema de visión por computador que, a partir del vídeo panorámico de una cámara VEO, obtiene métricas colectivas de un partido
completo de fútbol 11 y las presenta en un informe interactivo con clips y la grabación anotada.

Trabajo de Fin de Grado de Javier Algarra Pérez, Escuela de Ingeniería, 2026. Tutor: Antonio Agudo.

## Qué hace

1. **Calibra la cámara y mide el campo** a partir de las líneas pintadas, sin marcar puntos (las dos lentes como una sola pose).
2. **Prepara el partido**: inicio y final de cada parte y dirección de ataque.
3. **Detecta** jugadores y balón con YOLO y guarda la firma de color de cada camiseta.
4. **Asigna equipos**: aprende cómo se ve cada equipación en ese partido, a partir del nombre del color o de ejemplos señalados.
5. **Sigue** a los jugadores en metros, fusionando las dos cámaras.
6. **Calcula** territorio, líneas según la zona del balón, amplitud y dominancia, y localiza los goles por los saques de centro.
7. **Genera** un informe HTML que se abre sin instalar nada, clips y la grabación completa con las marcas.

Evaluado en seis partidos de Primera Catalana: error de calibración inferior a 1 px, más de 20 de 22 jugadores seguidos de media en
cinco partidos (18,8 en el sexto) y 15 de 16 goles en los cuatro con resultado contrastado. No hay datos GPS, así que las
comprobaciones miden coherencia y no exactitud absoluta. La identidad individual y la posesión no están validadas.

## Requisitos

- Windows 10/11 y Python 3.11
- GPU con CUDA (en CPU funciona, pero es muy lento)
- ffmpeg en el PATH
- Vídeo VEO **panorámico** (2048 × 2048). El vídeo normal 1080p es opcional: mejora el balón y sirve de fondo a los clips
- Unos 12 GB de disco por partido

```bash
python -m venv venv
venv\Scripts\pip install -r requirements.txt
```

El modelo de balón está incluido (`runs/detect/modelo_ball_v33/weights/best.pt`). El de jugadores ocupa demasiado para GitHub y se espera en
`runs/detect/modelo_players_v24_panoramic2/weights/best.pt`; se puede entrenar con los conjuntos enlazados abajo.

## Uso

**Aplicación de escritorio:** doble clic en `Analizar partido.bat`. Seis pasos: partido, campo, quién es quién, tiempos, análisis y
resultados. Se puede cerrar y retomar.

**Línea de comandos** (lo mismo que hace la aplicación):

```bash
python run_match.py configs/mi_partido.yaml --stages setup        # campo, colores y tiempos
python run_match.py configs/mi_partido.yaml --stages detect,ball  # GPU
python run_match.py configs/mi_partido.yaml --stages all          # seguimiento, métricas, figuras, clips e informe
python match_video.py configs/mi_partido.yaml                     # grabación anotada
```

La etapa `all` incluye `report`, un comentario escrito por un modelo de lenguaje con `claude -p`. Si no se quiere, se indican las
etapas una a una. Guía completa en [docs/NUEVO_PARTIDO.md](docs/NUEVO_PARTIDO.md).

## Estructura

```
Analizar partido.bat     Abre la aplicación
app_partido.py           Aplicación de escritorio
run_match.py             Ejecuta las etapas de un partido
configs/                 Un YAML por partido (TEMPLATE.yaml para empezar)

Calibración     auto_homography.py, veo_geometry.py, calibrar_clics.py, camera_motion.py
Preparación     match_scan.py, roles.py, match_setup.py
Detección       match_detect.py, match_ball.py, fast_preprocess.py, veo_pipeline.py
Seguimiento     match_track.py, team_repair.py
Métricas        pipeline_core.py, match_analysis.py, match_extra.py, match_formation.py, match_goals.py
Salidas         match_figures.py, match_report.py, report_template.html, match_clips.py, match_overlay.py, match_video.py
Utilidades      video_io.py, descargar_veo.py, separar_camaras.py, empaquetar.py, portada.py

docs/            Guías
herramientas/    Entrenamiento de los detectores y utilidades del motor anterior
experimentos/    Versiones previas del sistema, solo como referencia
```

Los resultados quedan en `outputs/<partido>/`. Vídeos y resultados no se versionan.

## Entrenar el detector

Conjuntos en Roboflow: [jugadores, vídeo estándar](https://universe.roboflow.com/javiers-workspace-osouu/analisis-tactico-futbol) y
[panorámica corregida](https://universe.roboflow.com/javiers-workspace-osouu/panoramic-cam).

```bash
set ROBOFLOW_API_KEY=tu_clave
python herramientas/entrenamiento/prepare_dataset.py
python herramientas/entrenamiento/finetune_players_panoramic.py
```

## Licencia

MIT
