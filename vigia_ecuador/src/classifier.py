"""
VigIA Ecuador - Clasificador de Eventos de Seguridad
====================================================

Red neuronal CNN + LSTM para clasificación temporal de eventos:
- Normal
- Violencia
- Robo
- Persona caída
- Objeto abandonado
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from collections import deque

import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import CLASSIFIER_CONFIG


@dataclass
class EventPrediction:
    """Resultado de clasificación de evento."""
    event_class: str
    confidence: float
    probabilities: Dict[str, float]
    
    def to_dict(self) -> Dict:
        return {
            "event_class": self.event_class,
            "confidence": self.confidence,
            "probabilities": self.probabilities
        }


class FeatureExtractor(nn.Module):
    """
    Extractor de características usando ResNet pre-entrenado.
    Extrae un vector de features de cada frame.
    """
    
    def __init__(self, backbone: str = "resnet18", pretrained: bool = True):
        super().__init__()
        
        # Cargar backbone pre-entrenado
        if backbone == "resnet18":
            base_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
            self.feature_dim = 512
        elif backbone == "resnet34":
            base_model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT if pretrained else None)
            self.feature_dim = 512
        elif backbone == "resnet50":
            base_model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
            self.feature_dim = 2048
        else:
            raise ValueError(f"Backbone '{backbone}' no soportado")
        
        # Remover última capa (clasificador original)
        self.features = nn.Sequential(*list(base_model.children())[:-1])
        
        # Congelar capas del backbone para transfer learning
        for param in self.features.parameters():
            param.requires_grad = False
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extrae features de una imagen o batch de imágenes.
        
        Args:
            x: Tensor de forma (B, C, H, W) o (C, H, W)
            
        Returns:
            Features de forma (B, feature_dim) o (feature_dim,)
        """
        features = self.features(x)
        return features.view(features.size(0), -1)
    
    def unfreeze(self, num_layers: int = 2):
        """Descongela las últimas N capas para fine-tuning."""
        children = list(self.features.children())
        for layer in children[-num_layers:]:
            for param in layer.parameters():
                param.requires_grad = True


class EventClassifier(nn.Module):
    """
    Clasificador de eventos de seguridad usando CNN + LSTM.
    
    Procesa secuencias de frames para clasificar eventos temporales.
    
    Arquitectura:
    - ResNet (feature extraction) → LSTM (temporal) → FC (clasificación)
    
    Ejemplo de uso:
    --------------
    classifier = EventClassifier()
    classifier.load_model("models/classifier.pth")
    
    # Agregar frames secuencialmente
    for frame in video_frames:
        prediction = classifier.predict_from_frame(frame)
        if prediction:
            print(f"Evento: {prediction.event_class}")
    """
    
    def __init__(
        self,
        num_classes: int = None,
        backbone: str = None,
        sequence_length: int = None,
        lstm_hidden_size: int = None,
        lstm_num_layers: int = None,
        dropout: float = None,
        device: str = None
    ):
        super().__init__()
        
        # Configuración
        self.num_classes = num_classes or CLASSIFIER_CONFIG["num_classes"]
        self.class_names = CLASSIFIER_CONFIG["class_names"]
        self.sequence_length = sequence_length or CLASSIFIER_CONFIG["sequence_length"]
        self.lstm_hidden_size = lstm_hidden_size or CLASSIFIER_CONFIG["lstm_hidden_size"]
        self.lstm_num_layers = lstm_num_layers or CLASSIFIER_CONFIG["lstm_num_layers"]
        self.dropout = dropout or CLASSIFIER_CONFIG["dropout"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Feature extractor (CNN)
        backbone_name = backbone or CLASSIFIER_CONFIG["backbone"]
        self.feature_extractor = FeatureExtractor(
            backbone=backbone_name,
            pretrained=CLASSIFIER_CONFIG["pretrained"]
        )
        self.feature_dim = self.feature_extractor.feature_dim
        
        # LSTM para análisis temporal
        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=self.lstm_hidden_size,
            num_layers=self.lstm_num_layers,
            batch_first=True,
            dropout=self.dropout if self.lstm_num_layers > 1 else 0
        )
        
        # Clasificador final
        self.classifier = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.lstm_hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(self.dropout / 2),
            nn.Linear(128, self.num_classes)
        )
        
        # Buffer para acumular frames
        self.frame_buffer = deque(maxlen=self.sequence_length)
        
        # Preprocesamiento de imágenes
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        # Mover a dispositivo
        self.to(self.device)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass para secuencia de frames.
        
        Args:
            x: Tensor de forma (B, T, C, H, W)
               B = batch size
               T = sequence length
               C, H, W = imagen
               
        Returns:
            Logits de forma (B, num_classes)
        """
        batch_size, seq_len, C, H, W = x.shape
        
        # Extraer features de cada frame
        # Reshape para procesar todos los frames de una vez
        x = x.view(batch_size * seq_len, C, H, W)
        features = self.feature_extractor(x)
        
        # Reshape de vuelta a secuencia
        features = features.view(batch_size, seq_len, -1)
        
        # Procesar con LSTM
        lstm_out, (h_n, c_n) = self.lstm(features)
        
        # Usar último hidden state para clasificación
        last_hidden = h_n[-1]  # Última capa del LSTM
        
        # Clasificar
        logits = self.classifier(last_hidden)
        
        return logits
    
    def predict(self, sequence: torch.Tensor) -> EventPrediction:
        """
        Predice el evento para una secuencia de frames.
        
        Args:
            sequence: Tensor (T, C, H, W) o (B, T, C, H, W)
            
        Returns:
            EventPrediction con clase y probabilidades
        """
        self.eval()
        
        with torch.no_grad():
            # Asegurar dimensiones correctas
            if sequence.dim() == 4:
                sequence = sequence.unsqueeze(0)  # Agregar batch dim
            
            sequence = sequence.to(self.device)
            
            # Forward
            logits = self.forward(sequence)
            probs = F.softmax(logits, dim=1)[0]
            
            # Obtener predicción
            pred_idx = probs.argmax().item()
            pred_class = self.class_names[pred_idx]
            confidence = probs[pred_idx].item()
            
            # Diccionario de probabilidades
            prob_dict = {
                self.class_names[i]: probs[i].item()
                for i in range(self.num_classes)
            }
            
            return EventPrediction(
                event_class=pred_class,
                confidence=confidence,
                probabilities=prob_dict
            )
    
    def predict_from_frame(self, frame: np.ndarray) -> Optional[EventPrediction]:
        """
        Agrega un frame al buffer y predice cuando hay suficientes frames.
        
        Args:
            frame: Imagen BGR de OpenCV
            
        Returns:
            EventPrediction si hay suficientes frames, None si no
        """
        # Convertir BGR a RGB
        frame_rgb = frame[:, :, ::-1].copy()
        
        # Preprocesar
        tensor = self.transform(frame_rgb)
        self.frame_buffer.append(tensor)
        
        # Verificar si tenemos suficientes frames
        if len(self.frame_buffer) < self.sequence_length:
            return None
        
        # Crear secuencia
        sequence = torch.stack(list(self.frame_buffer))
        
        return self.predict(sequence)
    
    def reset_buffer(self):
        """Limpia el buffer de frames."""
        self.frame_buffer.clear()
    
    def save_model(self, path: str):
        """Guarda el modelo."""
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': {
                'num_classes': self.num_classes,
                'sequence_length': self.sequence_length,
                'lstm_hidden_size': self.lstm_hidden_size,
                'lstm_num_layers': self.lstm_num_layers,
            }
        }, path)
        print(f"[VigIA] Modelo guardado en: {path}")
    
    def load_model(self, path: str):
        """Carga el modelo."""
        checkpoint = torch.load(path, map_location=self.device)
        self.load_state_dict(checkpoint['model_state_dict'])
        print(f"[VigIA] Modelo cargado desde: {path}")


class SimpleEventClassifier(nn.Module):
    """
    Versión simplificada del clasificador (sin LSTM).
    Útil para pruebas rápidas o clasificación frame-by-frame.
    """
    
    def __init__(self, num_classes: int = 5):
        super().__init__()
        
        self.class_names = CLASSIFIER_CONFIG["class_names"]
        
        # ResNet18 como backbone
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        
        # Reemplazar última capa
        num_features = resnet.fc.in_features
        resnet.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, num_classes)
        )
        
        self.model = resnet
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.to(self.device)
        
        # Preprocesamiento
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
    
    def predict_frame(self, frame: np.ndarray) -> EventPrediction:
        """Predice evento para un solo frame."""
        self.eval()
        
        with torch.no_grad():
            # BGR a RGB
            frame_rgb = frame[:, :, ::-1].copy()
            tensor = self.transform(frame_rgb).unsqueeze(0).to(self.device)
            
            logits = self.forward(tensor)
            probs = F.softmax(logits, dim=1)[0]
            
            pred_idx = probs.argmax().item()
            
            return EventPrediction(
                event_class=self.class_names[pred_idx],
                confidence=probs[pred_idx].item(),
                probabilities={
                    self.class_names[i]: probs[i].item()
                    for i in range(len(self.class_names))
                }
            )


# =============================================================================
# FUNCIÓN DE PRUEBA
# =============================================================================
def test_classifier():
    """Prueba básica del clasificador."""
    print("=" * 60)
    print("VigIA Ecuador - Test del Clasificador de Eventos")
    print("=" * 60)
    
    # Crear clasificador simple
    print("\n[Test 1] Clasificador Simple (por frame)...")
    simple_classifier = SimpleEventClassifier()
    
    # Crear imagen de prueba
    test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    prediction = simple_classifier.predict_frame(test_frame)
    print(f"  Predicción: {prediction.event_class} ({prediction.confidence:.2%})")
    print(f"  Probabilidades: {prediction.probabilities}")
    
    # Crear clasificador temporal
    print("\n[Test 2] Clasificador Temporal (CNN + LSTM)...")
    temporal_classifier = EventClassifier()
    
    # Simular secuencia de frames
    print(f"  Procesando {CLASSIFIER_CONFIG['sequence_length']} frames...")
    for i in range(CLASSIFIER_CONFIG['sequence_length']):
        test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        prediction = temporal_classifier.predict_from_frame(test_frame)
        
        if prediction:
            print(f"  Predicción final: {prediction.event_class} ({prediction.confidence:.2%})")
    
    print("\n✅ Test completado exitosamente!")
    return True


if __name__ == "__main__":
    test_classifier()
