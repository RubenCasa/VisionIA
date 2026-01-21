"""
VigIA Ecuador - Sistema de Videovigilancia Inteligente
======================================================

Módulos:
- detector: Detección de objetos con YOLO
- classifier: Clasificación de eventos con CNN+LSTM
- rl_agent: Agente de Reinforcement Learning para decisiones
- environment: Ambiente de simulación para RL
- pipeline: Pipeline completo de procesamiento
"""

from .detector import ObjectDetector
from .classifier import EventClassifier
from .rl_agent import SecurityAgent
from .environment import SurveillanceEnv
from .pipeline import VigIAPipeline

__version__ = "1.0.0"
__author__ = "VigIA Ecuador Team"

__all__ = [
    "ObjectDetector",
    "EventClassifier", 
    "SecurityAgent",
    "SurveillanceEnv",
    "VigIAPipeline",
]
