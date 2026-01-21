"""
Script para crear un video de prueba sintético para VigIA Ecuador
Genera un video con movimiento simulado para probar el sistema
"""

import cv2
import numpy as np
from pathlib import Path

def create_test_video(output_path: str, duration_seconds: int = 10, fps: int = 30):
    """
    Crea un video de prueba con movimiento simulado.
    
    Args:
        output_path: Ruta donde guardar el video
        duration_seconds: Duración del video en segundos
        fps: Frames por segundo
    """
    # Configuración
    width, height = 640, 480
    total_frames = duration_seconds * fps
    
    # Crear writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"🎬 Creando video de prueba: {output_path}")
    print(f"   Duración: {duration_seconds}s @ {fps} FPS")
    
    # Estado de los "personajes" simulados
    persons = [
        {"x": 100, "y": 200, "vx": 3, "vy": 1, "color": (0, 255, 0)},
        {"x": 400, "y": 300, "vx": -2, "vy": 2, "color": (255, 0, 0)},
        {"x": 300, "y": 150, "vx": 1, "vy": -1, "color": (0, 0, 255)},
    ]
    
    for frame_num in range(total_frames):
        # Crear frame base
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:] = (30, 30, 40)  # Fondo oscuro
        
        # Simular escena de vigilancia
        # Líneas de cuadrícula
        for i in range(0, width, 50):
            cv2.line(frame, (i, 0), (i, height), (50, 50, 50), 1)
        for i in range(0, height, 50):
            cv2.line(frame, (0, i), (width, i), (50, 50, 50), 1)
        
        # Mover y dibujar "personas" (círculos simulados)
        for person in persons:
            # Actualizar posición
            person["x"] += person["vx"]
            person["y"] += person["vy"]
            
            # Rebotar en bordes
            if person["x"] <= 30 or person["x"] >= width - 30:
                person["vx"] *= -1
            if person["y"] <= 30 or person["y"] >= height - 30:
                person["vy"] *= -1
            
            # Dibujar persona (círculo con "cuerpo")
            x, y = int(person["x"]), int(person["y"])
            cv2.circle(frame, (x, y - 30), 15, person["color"], -1)  # Cabeza
            cv2.rectangle(frame, (x - 15, y - 15), (x + 15, y + 40), person["color"], -1)  # Cuerpo
        
        # Agregar HUD
        cv2.rectangle(frame, (0, 0), (width, 50), (0, 0, 0), -1)
        cv2.putText(frame, "VIGIA ECUADOR - TEST", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # Timestamp simulado
        time_str = f"Frame: {frame_num:04d} / {total_frames}"
        cv2.putText(frame, time_str, (width - 200, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Indicador de "cámara"
        cv2.circle(frame, (width - 30, 25), 8, (0, 0, 255), -1)  # LED rojo
        
        # Simular evento en ciertos frames
        if 100 < frame_num < 150 or 250 < frame_num < 280:
            cv2.putText(frame, "⚠ EVENTO DETECTADO", (width // 2 - 100, height - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.rectangle(frame, (5, 5), (width - 5, height - 5), (0, 0, 255), 3)
        
        out.write(frame)
        
        if (frame_num + 1) % 100 == 0:
            print(f"   Procesando: {frame_num + 1}/{total_frames} frames...")
    
    out.release()
    print(f"✅ Video creado exitosamente!")
    return output_path


if __name__ == "__main__":
    # Crear directorio si no existe
    videos_dir = Path(__file__).parent.parent / "data" / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    
    # Crear video de prueba
    output_path = str(videos_dir / "test_video.mp4")
    create_test_video(output_path, duration_seconds=10, fps=30)
    
    print(f"\n📁 Video guardado en: {output_path}")
    print("   Puedes usarlo con: pipeline.process_video('data/videos/test_video.mp4')")
