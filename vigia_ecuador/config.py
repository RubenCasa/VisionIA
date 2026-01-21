"""
VigIA Ecuador - Configuración del Sistema
Sistema de Videovigilancia Inteligente con IA
"""

import os
from pathlib import Path

# =============================================================================
# RUTAS DEL PROYECTO
# =============================================================================
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
VIDEOS_DIR = DATA_DIR / "videos"

# =============================================================================
# CONFIGURACIÓN DEL DETECTOR (YOLO)
# =============================================================================
DETECTOR_CONFIG = {
    "model_name": "yolov8n.pt",  # nano para velocidad, cambiar a 's' o 'm' para mejor precisión
    "confidence_threshold": 0.5,
    "iou_threshold": 0.45,
    "classes_of_interest": [0],  # 0 = persona en COCO
    "device": "cuda" if os.environ.get("USE_GPU", "0") == "1" else "cpu",
}

# =============================================================================
# CONFIGURACIÓN DEL CLASIFICADOR DE EVENTOS
# =============================================================================
CLASSIFIER_CONFIG = {
    "backbone": "resnet18",
    "pretrained": True,
    "num_classes": 5,
    "class_names": [
        "normal",
        "violencia", 
        "robo",
        "persona_caida",
        "objeto_abandonado"
    ],
    "sequence_length": 16,  # frames para análisis temporal
    "lstm_hidden_size": 256,
    "lstm_num_layers": 2,
    "dropout": 0.5,
}

# =============================================================================
# CONFIGURACIÓN DEL AGENTE DE REINFORCEMENT LEARNING
# =============================================================================
RL_CONFIG = {
    # Acciones del agente
    "actions": {
        0: "IGNORAR",
        1: "MONITOREAR", 
        2: "ALERTA_BAJA",
        3: "ALERTA_MEDIA",
        4: "ALERTA_ALTA",
    },
    
    # Recompensas
    "rewards": {
        "correct_alert": 10.0,      # Alerta correcta
        "correct_ignore": 5.0,       # Ignorar correctamente
        "false_alarm": -3.0,         # Falsa alarma
        "missed_event": -15.0,       # Evento perdido
    },
    
    # Hiperparámetros DQN
    "learning_rate": 1e-4,
    "gamma": 0.99,
    "epsilon_start": 1.0,
    "epsilon_end": 0.05,
    "epsilon_decay": 0.995,
    "buffer_size": 10000,
    "batch_size": 64,
    "target_update": 10,
    
    # Entrenamiento
    "total_episodes": 1000,
    "max_steps_per_episode": 200,
}

# =============================================================================
# CONFIGURACIÓN DE VIDEO
# =============================================================================
VIDEO_CONFIG = {
    "frame_width": 640,
    "frame_height": 480,
    "fps": 30,
    "display_detections": True,
    "save_alerts": True,
}

# =============================================================================
# CONFIGURACIÓN DEL DASHBOARD
# =============================================================================
DASHBOARD_CONFIG = {
    "host": "127.0.0.1",
    "port": 5000,
    "debug": True,
}

# =============================================================================
# COLORES PARA VISUALIZACIÓN (BGR para OpenCV)
# =============================================================================
COLORS = {
    "normal": (0, 255, 0),       # Verde
    "violencia": (0, 0, 255),    # Rojo
    "robo": (0, 165, 255),       # Naranja
    "persona_caida": (255, 0, 0), # Azul
    "objeto_abandonado": (255, 255, 0),  # Cyan
    "persona": (0, 255, 0),      # Verde
    "arma": (0, 0, 255),         # Rojo
}

# Crear directorios si no existen
for directory in [DATA_DIR, MODELS_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, VIDEOS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
