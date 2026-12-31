import sys
import cv2
import os
import subprocess
from pathlib import Path

def crear_estructura(base_dir, video_name):
    """Crea las carpetas necesarias para imitar a TS-WorldCup"""
    left_dir = os.path.join(base_dir, "left", f"{video_name}_left")
    right_dir = os.path.join(base_dir, "right", f"{video_name}_right")
    
    os.makedirs(left_dir, exist_ok=True)
    os.makedirs(right_dir, exist_ok=True)
    
    return left_dir, right_dir

def actualizar_txt(base_dir, left_dir, right_dir):
    """Añade las secuencias creadas al train.txt si no están ya"""
    train_path = os.path.join(base_dir, "train.txt")
    
    # Extraemos solo la ruta relativa (ej: left/video_name_left)
    left_rel = os.path.relpath(left_dir, base_dir).replace('\\', '/')
    right_rel = os.path.relpath(right_dir, base_dir).replace('\\', '/')
    
    lineas_existentes = []
    if os.path.exists(train_path):
        with open(train_path, 'r') as f:
            lineas_existentes = [line.strip() for line in f.readlines()]
            
    with open(train_path, 'a') as f:
        if left_rel not in lineas_existentes and os.listdir(left_dir):
            f.write(f"{left_rel}\n")
        if right_rel not in lineas_existentes and os.listdir(right_dir):
            f.write(f"{right_rel}\n")

def main():
    # --- CONFIGURACIÓN ---
    video_path = "data/videos/veo-lloret/veo_lloret_4.mp4"  # <-- CAMBIA ESTO
    base_dir = "dataset_VEO"
    frames_a_saltar = 120  # Salta 30 frames (aprox 2 segundos) para que haya variedad
    longitud_campo = "95.4"
    anchura_campo = "63.6"  
    # ---------------------

    video_name = Path(video_path).stem
    left_dir, right_dir = crear_estructura(base_dir, video_name)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error al abrir el vídeo: {video_path}")
        return

    frame_count = 0
    img_counter = 1

    print("--- CONTROLES ---")
    print("[L] -> Enviar a LEFT y Calibrar")
    print("[R] -> Enviar a RIGHT y Calibrar")
    print("[S] o [Espacio] -> Saltar este frame (Skip)")
    print("[Q] -> Guardar txts y Salir (Quit)")
    print("-----------------")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Fin del vídeo.")
            break
            
        frame_count += 1
        
        # Solo procesamos 1 de cada X frames para no saturar
        if frame_count % frames_a_saltar != 0:
            continue
            
        # Redimensionar para que quepa en pantalla si es muy grande
        display_frame = cv2.resize(frame, (1280, 720))
        cv2.imshow("Orquestador VEO - [L]eft, [R]ight, [S]kip, [Q]uit", display_frame)
        
        # Esperar tecla
        key = cv2.waitKey(0) & 0xFF
        
        if key == ord('q'):
            print("Saliendo...")
            break
        elif key == ord('s') or key == 32: # 32 es el espacio
            print(f"Frame {frame_count} saltado.")
            continue
        elif key == ord('l') or key == ord('r'):
            # Determinar carpeta destino
            carpeta_destino = left_dir if key == ord('l') else right_dir
            lado_str = "LEFT" if key == ord('l') else "RIGHT"
            
            # Formatear nombre de imagen (ej: IMG_0001.jpg)
            img_filename = f"IMG_{img_counter:04d}.jpg"
            img_path = os.path.join(carpeta_destino, img_filename)
            
            # Guardar la imagen
            cv2.imwrite(img_path, frame)
            print(f"Guardado {img_filename} en {lado_str}. Abriendo calibrador...")
            
            # Llamar a tu calibrador por terminal
            comando = [
                sys.executable, "calibrador.py", 
                img_path, 
                "--longitud", longitud_campo, 
                "--anchura", anchura_campo
            ]
            
            # Esto pausa el script y te abre tu calibrador. Cuando acabes allí, sigue aquí.
            subprocess.run(comando)
            
            img_counter += 1

    # Limpiar y actualizar los ficheros de texto
    cap.release()
    cv2.destroyAllWindows()
    actualizar_txt(base_dir, left_dir, right_dir)
    print("\n¡Dataset actualizado con éxito!")

if __name__ == "__main__":
    main()