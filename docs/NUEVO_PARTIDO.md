# Procesar un partido nuevo

Un YAML por partido (`configs/`), resultados en `outputs/<name>/`. Entorno: `./venv/Scripts/python.exe -X utf8`.

## Con la aplicación (lo normal)

Doble clic en `Analizar partido.bat` y seguir los seis pasos: partido, campo, quién es quién, tiempos, análisis y resultados. La app
(`app_partido.py`) escribe el YAML y lanza las etapas de abajo, así que las dos formas dan lo mismo y se pueden mezclar.
Si la calibración automática falla, «marcar a mano» usa `calibrar_clics.py`: unas 8 marcas (mínimo 6) entre las dos cámaras y el ajuste fino a las
líneas es automático. Probado en los cinco partidos con marcas simuladas con 4-6 px de error: vuelve a la calibración automática con
un máximo de 0,07 m de diferencia (percentil 95). No es una prueba con clics de una persona ni con un campo sin líneas visibles.

## Flujo actual (motor v5)

```bash
cp configs/TEMPLATE.yaml configs/mi_partido.yaml          # nombre, vídeos y colores de camiseta
python run_match.py configs/mi_partido.yaml --stages setup       # calibración, colores, saques y finales
python run_match.py configs/mi_partido.yaml --stages detect,ball   # opcional: balón ampliado desde el vídeo std (~2 h; se reanuda solo). Antes de `all`
python run_match.py configs/mi_partido.yaml --stages all         # detección + seguimiento + métricas + figuras + clips + informe
```

**Tras `setup`, mirar cuatro imágenes de `outputs/<name>/setup/`:**
1. `auto_overlay_A.jpg` y `auto_overlay_B.jpg`: las líneas dibujadas deben caer sobre las del campo.
2. `kits.png`: los colores de `kits:` son los de los equipos.
3. `times_auto.png`: las dos franjas verdes son las dos partes.
4. `equipos.png`: en cada fila solo debe haber gente de ese equipo, en las dos partes. Si sale un `[AVISO]`, se añade a `kits:` el color
   que se ve en esa parte (con focos el blanco amarillea y el turquesa pasa a verde): `referee: [turquesa, verde]`.

Al terminar `track` queda `equipos_final.png`, la misma lámina con la decisión definitiva.

Si algo falla, se escribe a mano en el YAML (`field`, `homography_a/b`, `halves`, `goals`) y manda sobre lo automático.

| Etapa | Qué hace | Se repite si cambia… |
|---|---|---|
| `homography` | líneas del campo -> pose única de la cámara + medidas (`auto_homography.py`) | la cámara o el campo |
| `scan`, `times` | vistazo a todo el vídeo -> colores, saques, finales (`match_scan.py`) | — |
| `detect` | GPU, una vez: detecciones en píxeles + color (`match_detect.py`) | `halves` (con `--force`) |
| `track` | CPU, minutos: metros, equipos, porteros, identidades (`match_track.py`) | calibración o `kits` |
| `metrics`, `figures`, `clips`, `informe` | igual que antes | — |

Decisiones del motor v5:
- **Sin PKL de prototipos**: los colores se aprenden del propio partido, con todas sus luces, a partir de los nombres de `kits`.
- **Equipo por tramo**, no por fotograma. Un árbitro central y como mucho 10 jugadores de campo por equipo (son límites impuestos:
  no sirven como prueba de calidad).
- **Portero** = trayectoria más probable junto a cada portería durante toda la parte; una identidad por parte.
- **Una fila por observación real (10 por segundo)**. El motor antiguo escribía 30 repitiendo la detección, y las ventanas pensadas
  para 10 Hz duraban un tercio (línea defensiva 0,8 s en vez de 2,5 s; sprint mínimo 0,1 s). Al recalcular métricas de partidos
  antiguos se toma una de cada tres filas.
- `homography` da un veredicto: OK, REVISAR o MAL. Con MAL se detiene. Caso conocido: banda cercana tapada por un muro.
  Si el primer cálculo no da OK, prueba solo con un zoom distinto en cada lente (visto en Lloret, ±4 %); ese segundo intento
  nunca pasa de REVISAR: mira que el dibujo caiga también sobre el círculo central y las áreas. Dar `field: {length, width}` ayuda.

## Grabación anotada y entrega

```bash
python match_video.py configs/mi_partido.yaml        # grabación completa por partes, con las marcas (~1 h)
python empaquetar.py mi_partido otro_partido         # entrega/*.zip con los informes, clips y grabaciones
```

Cómo se descarga de VEO: ver `descargar_veo.py` y el marcador de `docs/marcador_veo.txt` (se guarda como marcador del navegador;
solo funciona con una cuenta con permiso sobre el partido).

El flujo antiguo (motor v3, con prototipos de color en `.pkl`) está en [MOTOR_ANTERIOR.md](MOTOR_ANTERIOR.md).
