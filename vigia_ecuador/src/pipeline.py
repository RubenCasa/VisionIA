"""
VigIA Ecuador - Pipeline de Procesamiento Completo
===================================================

Integra todos los módulos del sistema:
1. Detector de objetos (YOLO)
2. Clasificador de eventos (CNN+LSTM)
3. Agente de decisiones (RL)

Procesa video en tiempo real o archivos de video.
"""

import cv2
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Generator
from dataclasses import dataclass, field
from datetime import datetime
import time
import json

import sys
sys.path.append(str(Path(__file__).parent.parent))

from config import VIDEO_CONFIG, COLORS, PROJECT_ROOT
from src.detector import ObjectDetector, Detection
from src.classifier import EventClassifier, SimpleEventClassifier, EventPrediction
from src.rl_agent import SecurityAgent
from src.environment import SurveillanceEnv


@dataclass
class Alert:
    """Representa una alerta del sistema."""
    timestamp: str
    level: str  # IGNORAR, MONITOREAR, ALERTA_BAJA, ALERTA_MEDIA, ALERTA_ALTA
    event_type: str
    confidence: float
    num_persons: int
    weapon_detected: bool
    details: Dict = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            "timestamp": self.timestamp,
            "level": self.level,
            "event_type": self.event_type,
            "confidence": self.confidence,
            "num_persons": self.num_persons,
            "weapon_detected": self.weapon_detected,
            "details": self.details
        }
    
    def __str__(self) -> str:
        return f"[{self.timestamp}] {self.level}: {self.event_type} ({self.confidence:.0%})"


@dataclass
class FrameAnalysis:
    """Resultado del análisis de un frame."""
    frame: np.ndarray
    frame_number: int
    detections: List[Detection]
    event: Optional[EventPrediction]
    alert: Optional[Alert]
    processing_time_ms: float
    
    def get_annotated_frame(self) -> np.ndarray:
        """Retorna frame con anotaciones visuales."""
        return self.frame


class VigIAPipeline:
    """
    Pipeline completo de VigIA Ecuador.
    
    Procesa videos o streams en tiempo real, detectando objetos,
    clasificando eventos y generando alertas usando RL.
    
    Ejemplo de uso:
    --------------
    pipeline = VigIAPipeline()
    
    # Procesar video
    for analysis in pipeline.process_video("video.mp4"):
        cv2.imshow("VigIA", analysis.get_annotated_frame())
        if analysis.alert:
            print(analysis.alert)
    
    # Procesar webcam
    pipeline.run_live()
    """
    
    # Niveles de alerta y sus colores
    ALERT_COLORS = {
        "IGNORAR": (128, 128, 128),      # Gris
        "MONITOREAR": (255, 255, 0),     # Cyan
        "ALERTA_BAJA": (0, 255, 255),    # Amarillo
        "ALERTA_MEDIA": (0, 165, 255),   # Naranja
        "ALERTA_ALTA": (0, 0, 255),      # Rojo
    }
    
    def __init__(
        self,
        use_classifier: bool = True,
        use_rl_agent: bool = True,
        detector_model: str = None,
        classifier_path: str = None,
        agent_path: str = None,
        verbose: bool = True
    ):
        """
        Inicializa el pipeline.
        
        Args:
            use_classifier: Usar clasificador de eventos
            use_rl_agent: Usar agente RL para decisiones
            detector_model: Path al modelo YOLO
            classifier_path: Path al modelo clasificador
            agent_path: Path al agente RL entrenado
            verbose: Imprimir información de debug
        """
        self.verbose = verbose
        self.use_classifier = use_classifier
        self.use_rl_agent = use_rl_agent
        
        if self.verbose:
            print("=" * 60)
            print("VigIA Ecuador - Inicializando Pipeline")
            print("=" * 60)
        
        # Inicializar detector
        if self.verbose:
            print("\n[1/3] Cargando detector de objetos...")
        self.detector = ObjectDetector(model_path=detector_model)
        
        # Inicializar clasificador
        self.classifier = None
        if use_classifier:
            if self.verbose:
                print("[2/3] Cargando clasificador de eventos...")
            self.classifier = SimpleEventClassifier()
            if classifier_path and Path(classifier_path).exists():
                self.classifier.load_state_dict(torch.load(classifier_path))
        else:
            if self.verbose:
                print("[2/3] Clasificador deshabilitado")
        
        # Inicializar agente RL
        self.agent = None
        if use_rl_agent:
            if self.verbose:
                print("[3/3] Cargando agente de decisiones...")
            self.agent = SecurityAgent()
            if agent_path and Path(agent_path).exists():
                self.agent.load(agent_path)
        else:
            if self.verbose:
                print("[3/3] Agente RL deshabilitado")
        
        # Estadísticas
        self.stats = {
            "frames_processed": 0,
            "total_detections": 0,
            "alerts_generated": 0,
            "start_time": None,
            "alert_history": []
        }
        
        if self.verbose:
            print("\n✅ Pipeline inicializado correctamente")
            print("=" * 60)
    
    def analyze_frame(self, frame: np.ndarray, frame_number: int = 0) -> FrameAnalysis:
        """
        Analiza un frame individual.
        
        Args:
            frame: Imagen BGR
            frame_number: Número de frame
            
        Returns:
            FrameAnalysis con resultados
        """
        start_time = time.time()
        
        # 1. Detección de objetos
        detections = self.detector.detect(frame)
        
        # 2. Clasificación de eventos
        event = None
        if self.classifier:
            event = self.classifier.predict_frame(frame)
        
        # 3. Decisión del agente RL
        alert = None
        if self.agent and (detections or event):
            # Construir estado para el agente
            state = self._build_state(detections, event)
            action = self.agent.select_action(state, training=False)
            action_name = self.agent.get_action_name(action)
            
            # Generar alerta si corresponde
            if action >= 1:  # Cualquier cosa excepto IGNORAR
                alert = Alert(
                    timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    level=action_name,
                    event_type=event.event_class if event else "detección",
                    confidence=event.confidence if event else 0.5,
                    num_persons=sum(1 for d in detections if d.class_name == "persona"),
                    weapon_detected=any(d.class_name in ["arma", "cuchillo"] for d in detections),
                    details={"frame": frame_number}
                )
                self.stats["alerts_generated"] += 1
                self.stats["alert_history"].append(alert.to_dict())
        
        # 4. Anotar frame
        annotated_frame = self._annotate_frame(frame, detections, event, alert)
        
        # Actualizar estadísticas
        processing_time = (time.time() - start_time) * 1000
        self.stats["frames_processed"] += 1
        self.stats["total_detections"] += len(detections)
        
        return FrameAnalysis(
            frame=annotated_frame,
            frame_number=frame_number,
            detections=detections,
            event=event,
            alert=alert,
            processing_time_ms=processing_time
        )
    
    def _build_state(self, detections: List[Detection], event: Optional[EventPrediction]) -> np.ndarray:
        """Construye vector de estado para el agente RL."""
        num_persons = sum(1 for d in detections if d.class_name == "persona")
        weapon_detected = any(d.class_name in ["arma", "cuchillo"] for d in detections)
        
        # Probabilidades del clasificador
        prob_violencia = 0.0
        prob_robo = 0.0
        if event:
            prob_violencia = event.probabilities.get("violencia", 0.0)
            prob_robo = event.probabilities.get("robo", 0.0)
        
        state = np.array([
            min(num_persons, 20),
            float(weapon_detected),
            prob_violencia,
            prob_robo,
            0,  # tiempo_evento (placeholder)
            0,  # zona (placeholder)
            datetime.now().hour,
            min(len(self.stats.get("alert_history", [])), 10)
        ], dtype=np.float32)
        
        return state
    
    def _annotate_frame(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        event: Optional[EventPrediction],
        alert: Optional[Alert]
    ) -> np.ndarray:
        """Anota el frame con detecciones, predicción y alertas."""
        annotated = self.detector.draw_detections(frame, detections)
        h, w = annotated.shape[:2]
        
        # Panel superior de información
        panel_height = 80
        cv2.rectangle(annotated, (0, 0), (w, panel_height), (0, 0, 0), -1)
        cv2.rectangle(annotated, (0, 0), (w, panel_height), (0, 255, 255), 2)
        
        # Logo/título
        cv2.putText(
            annotated, "VIGIA ECUADOR",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
        )
        
        # Timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(
            annotated, timestamp,
            (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
        )
        
        # Estadísticas
        stats_text = f"Personas: {sum(1 for d in detections if d.class_name == 'persona')} | "
        stats_text += f"FPS: {1000/max(1, self.stats.get('last_processing_time', 30)):.1f}"
        cv2.putText(
            annotated, stats_text,
            (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1
        )
        
        # Evento detectado
        if event:
            event_color = COLORS.get(event.event_class, (255, 255, 255))
            event_text = f"Evento: {event.event_class.upper()} ({event.confidence:.0%})"
            cv2.putText(
                annotated, event_text,
                (w - 350, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, event_color, 2
            )
        
        # Alerta
        if alert and alert.level != "IGNORAR":
            alert_color = self.ALERT_COLORS.get(alert.level, (255, 255, 255))
            
            # Banner de alerta
            cv2.rectangle(annotated, (w - 350, 40), (w - 10, 75), alert_color, -1)
            cv2.putText(
                annotated, f"⚠ {alert.level}",
                (w - 340, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2
            )
            
            # Borde rojo si es alerta alta
            if alert.level == "ALERTA_ALTA":
                cv2.rectangle(annotated, (5, 5), (w-5, h-5), (0, 0, 255), 4)
        
        return annotated
    
    def process_video(
        self,
        video_path: str,
        output_path: str = None,
        show_preview: bool = True,
        max_frames: int = None
    ) -> Generator[FrameAnalysis, None, None]:
        """
        Procesa un archivo de video.
        
        Args:
            video_path: Ruta al video
            output_path: Ruta para guardar video procesado
            show_preview: Mostrar ventana de preview
            max_frames: Límite de frames a procesar
            
        Yields:
            FrameAnalysis para cada frame
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"No se pudo abrir el video: {video_path}")
        
        # Obtener propiedades del video
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if self.verbose:
            print(f"\n[VigIA] Procesando video: {video_path}")
            print(f"        Resolución: {width}x{height} @ {fps} FPS")
            print(f"        Total frames: {total_frames}")
        
        # Configurar writer si se requiere output
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        self.stats["start_time"] = time.time()
        frame_number = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if max_frames and frame_number >= max_frames:
                    break
                
                # Analizar frame
                analysis = self.analyze_frame(frame, frame_number)
                self.stats["last_processing_time"] = analysis.processing_time_ms
                
                # Guardar si hay writer
                if writer:
                    writer.write(analysis.frame)
                
                # Mostrar preview
                if show_preview:
                    cv2.imshow("VigIA Ecuador", analysis.frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                frame_number += 1
                yield analysis
                
        finally:
            cap.release()
            if writer:
                writer.release()
            if show_preview:
                cv2.destroyAllWindows()
            
            if self.verbose:
                self._print_summary()
    
    def run_live(self, camera_id: int = 0):
        """
        Procesa video en vivo desde webcam.
        
        Args:
            camera_id: ID de la cámara (default: 0)
        """
        if self.verbose:
            print(f"\n[VigIA] Iniciando captura en vivo (cámara {camera_id})")
            print("        Presiona 'q' para salir")
        
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            raise ValueError(f"No se pudo abrir la cámara: {camera_id}")
        
        self.stats["start_time"] = time.time()
        frame_number = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                analysis = self.analyze_frame(frame, frame_number)
                self.stats["last_processing_time"] = analysis.processing_time_ms
                
                cv2.imshow("VigIA Ecuador - En Vivo", analysis.frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                frame_number += 1
                
        finally:
            cap.release()
            cv2.destroyAllWindows()
            
            if self.verbose:
                self._print_summary()
    
    def _print_summary(self):
        """Imprime resumen del procesamiento."""
        elapsed = time.time() - self.stats["start_time"]
        fps_avg = self.stats["frames_processed"] / max(elapsed, 0.001)
        
        print("\n" + "=" * 60)
        print("VigIA Ecuador - Resumen de Procesamiento")
        print("=" * 60)
        print(f"  Frames procesados: {self.stats['frames_processed']}")
        print(f"  Tiempo total: {elapsed:.2f}s")
        print(f"  FPS promedio: {fps_avg:.1f}")
        print(f"  Detecciones totales: {self.stats['total_detections']}")
        print(f"  Alertas generadas: {self.stats['alerts_generated']}")
        print("=" * 60)
    
    def get_statistics(self) -> Dict:
        """Retorna estadísticas del procesamiento."""
        return self.stats.copy()
    
    def save_alerts(self, path: str):
        """Guarda historial de alertas en JSON."""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.stats["alert_history"], f, indent=2, ensure_ascii=False)
        print(f"[VigIA] Alertas guardadas en: {path}")


# =============================================================================
# FUNCIÓN DE PRUEBA
# =============================================================================
def test_pipeline():
    """Prueba básica del pipeline."""
    print("=" * 60)
    print("VigIA Ecuador - Test del Pipeline")
    print("=" * 60)
    
    # Crear pipeline (sin RL para test rápido)
    pipeline = VigIAPipeline(
        use_classifier=False,  # Deshabilitado para test rápido
        use_rl_agent=False,
        verbose=True
    )
    
    # Crear frame de prueba
    test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    cv2.putText(
        test_frame,
        "VigIA Ecuador - Frame de Prueba",
        (100, 240),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )
    
    # Analizar frame
    print("\n[Test] Analizando frame de prueba...")
    analysis = pipeline.analyze_frame(test_frame, frame_number=0)
    
    print(f"  Detecciones: {len(analysis.detections)}")
    print(f"  Tiempo de procesamiento: {analysis.processing_time_ms:.2f}ms")
    print(f"  Alerta: {analysis.alert}")
    
    # Estadísticas
    stats = pipeline.get_statistics()
    print(f"\n  Estadísticas: {stats}")
    
    print("\n✅ Test completado exitosamente!")
    return True


if __name__ == "__main__":
    test_pipeline()
