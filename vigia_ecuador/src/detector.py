"""
VigIA Ecuador - Módulo de Detección de Objetos
===============================================

Utiliza YOLOv8 para detectar:
- Personas
- Armas (pistolas, cuchillos)
- Objetos abandonados
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
from dataclasses import dataclass
from ultralytics import YOLO

import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import DETECTOR_CONFIG, COLORS


@dataclass
class Detection:
    """Clase para almacenar una detección individual."""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    center: Tuple[int, int]
    
    def to_dict(self) -> Dict:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "bbox": self.bbox,
            "center": self.center
        }


class ObjectDetector:
    """
    Detector de objetos usando YOLOv8.
    
    Detecta personas, armas y objetos sospechosos en frames de video.
    
    Ejemplo de uso:
    --------------
    detector = ObjectDetector()
    detections = detector.detect(frame)
    annotated_frame = detector.draw_detections(frame, detections)
    """
    
    # Mapeo de clases COCO relevantes
    COCO_CLASSES = {
        0: "persona",
        43: "cuchillo",  # knife en COCO
        # Las armas de fuego no están en COCO estándar,
        # se pueden agregar con un modelo fine-tuneado
    }
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence_threshold: float = None,
        device: str = None
    ):
        """
        Inicializa el detector YOLO.
        
        Args:
            model_path: Ruta al modelo YOLO (default: yolov8n.pt)
            confidence_threshold: Umbral de confianza mínima
            device: Dispositivo de cómputo ('cuda' o 'cpu')
        """
        self.model_path = model_path or DETECTOR_CONFIG["model_name"]
        self.confidence_threshold = confidence_threshold or DETECTOR_CONFIG["confidence_threshold"]
        self.device = device or DETECTOR_CONFIG["device"]
        
        # Cargar modelo YOLO
        print(f"[VigIA] Cargando modelo YOLO: {self.model_path}")
        print(f"[VigIA] Dispositivo: {self.device}")
        self.model = YOLO(self.model_path)
        
        # Estadísticas
        self.total_detections = 0
        self.frames_processed = 0
        
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Detecta objetos en un frame.
        
        Args:
            frame: Imagen en formato BGR (OpenCV)
            
        Returns:
            Lista de objetos Detection encontrados
        """
        detections = []
        
        # Ejecutar inferencia
        results = self.model(
            frame,
            conf=self.confidence_threshold,
            device=self.device,
            verbose=False
        )
        
        # Procesar resultados
        for result in results:
            boxes = result.boxes
            
            for box in boxes:
                # Extraer información
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Solo procesar clases de interés
                if class_id in self.COCO_CLASSES or class_id in DETECTOR_CONFIG["classes_of_interest"]:
                    # Calcular centro
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    
                    # Obtener nombre de clase
                    class_name = self.COCO_CLASSES.get(class_id, f"clase_{class_id}")
                    
                    detection = Detection(
                        class_id=class_id,
                        class_name=class_name,
                        confidence=confidence,
                        bbox=(x1, y1, x2, y2),
                        center=(center_x, center_y)
                    )
                    detections.append(detection)
        
        self.total_detections += len(detections)
        self.frames_processed += 1
        
        return detections
    
    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Detection]]:
        """
        Detecta objetos en múltiples frames (batch processing).
        
        Args:
            frames: Lista de imágenes
            
        Returns:
            Lista de listas de detecciones (una por frame)
        """
        return [self.detect(frame) for frame in frames]
    
    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        show_confidence: bool = True,
        show_center: bool = False
    ) -> np.ndarray:
        """
        Dibuja las detecciones sobre el frame.
        
        Args:
            frame: Imagen original
            detections: Lista de detecciones
            show_confidence: Mostrar porcentaje de confianza
            show_center: Mostrar punto central
            
        Returns:
            Frame con anotaciones
        """
        annotated = frame.copy()
        
        for det in detections:
            # Obtener color según clase
            color = COLORS.get(det.class_name, (255, 255, 255))
            
            # Dibujar bounding box
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            # Preparar texto
            label = det.class_name
            if show_confidence:
                label += f" {det.confidence:.0%}"
            
            # Dibujar etiqueta con fondo
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(
                annotated,
                (x1, y1 - text_height - 10),
                (x1 + text_width + 5, y1),
                color,
                -1
            )
            cv2.putText(
                annotated,
                label,
                (x1 + 2, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2
            )
            
            # Dibujar centro si se requiere
            if show_center:
                cv2.circle(annotated, det.center, 5, color, -1)
        
        return annotated
    
    def count_by_class(self, detections: List[Detection]) -> Dict[str, int]:
        """
        Cuenta detecciones por clase.
        
        Args:
            detections: Lista de detecciones
            
        Returns:
            Diccionario {clase: cantidad}
        """
        counts = {}
        for det in detections:
            counts[det.class_name] = counts.get(det.class_name, 0) + 1
        return counts
    
    def get_statistics(self) -> Dict:
        """Retorna estadísticas del detector."""
        return {
            "frames_processed": self.frames_processed,
            "total_detections": self.total_detections,
            "avg_detections_per_frame": (
                self.total_detections / self.frames_processed 
                if self.frames_processed > 0 else 0
            )
        }
    
    def reset_statistics(self):
        """Reinicia las estadísticas."""
        self.total_detections = 0
        self.frames_processed = 0


# =============================================================================
# FUNCIÓN DE PRUEBA
# =============================================================================
def test_detector():
    """Prueba básica del detector."""
    print("=" * 60)
    print("VigIA Ecuador - Test del Detector de Objetos")
    print("=" * 60)
    
    # Crear detector
    detector = ObjectDetector()
    
    # Crear imagen de prueba (negro con texto)
    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(
        test_frame,
        "VigIA Ecuador - Test Frame",
        (120, 240),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )
    
    # Detectar
    detections = detector.detect(test_frame)
    print(f"\nDetecciones encontradas: {len(detections)}")
    
    for det in detections:
        print(f"  - {det.class_name}: {det.confidence:.2%}")
    
    # Estadísticas
    stats = detector.get_statistics()
    print(f"\nEstadísticas:")
    print(f"  - Frames procesados: {stats['frames_processed']}")
    print(f"  - Total detecciones: {stats['total_detections']}")
    
    print("\n✅ Test completado exitosamente!")
    return True


if __name__ == "__main__":
    test_detector()
