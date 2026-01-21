# VigIA Ecuador 🇪🇨
## Sistema de Videovigilancia Inteligente con IA

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

**Sistema de visión artificial para videovigilancia predictiva que combina Deep Learning y Reinforcement Learning**

</div>

---

## 📋 Descripción

**VigIA Ecuador** es un sistema de videovigilancia inteligente que integra:

- 🎯 **Detección de Objetos (YOLO)**: Detección en tiempo real de personas, armas y objetos sospechosos
- 🧠 **Clasificación de Eventos (CNN+LSTM)**: Clasificación temporal de eventos: violencia, robo, persona caída
- 🤖 **Toma de Decisiones (RL)**: Agente DQN que aprende a emitir alertas óptimas minimizando falsas alarmas

## 🏗️ Arquitectura

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         VigIA Ecuador - Arquitectura                     │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  📹 INPUT              🧠 PROCESAMIENTO              ⚡ DECISIÓN         │
│  ────────             ─────────────────             ──────────          │
│                                                                          │
│  ┌─────────┐         ┌──────────────────┐         ┌───────────────┐    │
│  │  Video  │────────▶│   YOLO v8        │────────▶│               │    │
│  │  Frame  │         │   Detector       │         │   RL Agent    │    │
│  └─────────┘         └────────┬─────────┘         │   (DQN)       │    │
│                               │                   │               │    │
│                               ▼                   │  Decisiones:  │    │
│                      ┌──────────────────┐         │  • Ignorar    │    │
│                      │   ResNet + LSTM  │────────▶│  • Monitorear │    │
│                      │   Clasificador   │         │  • Alerta     │    │
│                      └──────────────────┘         └───────────────┘    │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

## 🚀 Instalación

### Requisitos
- Python 3.8+
- GPU con CUDA (recomendado) o CPU

### Pasos

```bash
# 1. Clonar o navegar al proyecto
cd vigia_ecuador

# 2. Crear entorno virtual
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# 3. Instalar dependencias
pip install -r requirements.txt
```

## 📁 Estructura del Proyecto

```
vigia_ecuador/
├── 📁 data/
│   ├── 📁 raw/                  # Datasets originales
│   ├── 📁 processed/            # Datos procesados
│   └── 📁 videos/               # Videos de prueba
│
├── 📁 models/
│   ├── 📁 detection/            # Modelos YOLO
│   ├── 📁 classification/       # Modelos CNN
│   └── 📁 rl_agent/             # Agente DQN entrenado
│
├── 📁 src/
│   ├── 📄 detector.py           # Módulo de detección YOLO
│   ├── 📄 classifier.py         # Clasificador de eventos
│   ├── 📄 rl_agent.py           # Agente de RL
│   ├── 📄 environment.py        # Ambiente de simulación
│   └── 📄 pipeline.py           # Pipeline completo
│
├── 📁 notebooks/
│   └── 📓 demo_completo.ipynb   # Demo interactivo
│
├── 📄 config.py                 # Configuración central
├── 📄 requirements.txt          # Dependencias
└── 📄 README.md                 # Este archivo
```

## 💻 Uso

### Demo Rápido

```python
from src.pipeline import VigIAPipeline

# Inicializar pipeline
pipeline = VigIAPipeline()

# Procesar video
for analysis in pipeline.process_video("data/videos/test.mp4"):
    if analysis.alert:
        print(f"⚠️ {analysis.alert}")

# O usar webcam en vivo
# pipeline.run_live(camera_id=0)
```

### Entrenar Agente RL

```python
from src.environment import SurveillanceEnv
from src.rl_agent import SecurityAgent

# Crear ambiente y agente
env = SurveillanceEnv()
agent = SecurityAgent()

# Entrenar
agent.train(env, num_episodes=1000)

# Guardar
agent.save("models/rl_agent/agent.pth")
```

## 📊 Datasets Utilizados

| Dataset | Uso | Link |
|---------|-----|------|
| COCO 2017 | Detección de personas | [COCO](https://cocodataset.org/) |
| UCF Crime | Clasificación de eventos | [UCF](https://www.crcv.ucf.edu/projects/real-world/) |
| Weapons Dataset | Detección de armas | [Kaggle](https://kaggle.com) |

## 🎯 Clases Detectadas

### Detección de Objetos
- ✅ Personas
- ✅ Cuchillos
- 🔄 Armas de fuego (requiere fine-tuning)

### Clasificación de Eventos
- 🟢 Normal
- 🔴 Violencia
- 🟠 Robo
- 🔵 Persona caída
- 🟡 Objeto abandonado

## 🤖 Agente de Decisiones

El agente RL aprende a seleccionar el nivel de alerta óptimo:

| Acción | Descripción |
|--------|-------------|
| IGNORAR | No tomar acción |
| MONITOREAR | Aumentar vigilancia |
| ALERTA_BAJA | Notificación al operador |
| ALERTA_MEDIA | Notificación + grabación |
| ALERTA_ALTA | Notificación a ECU-911 |

## 📈 Métricas de Evaluación

- **Detección**: mAP@0.5
- **Clasificación**: Accuracy, F1-Score
- **Agente RL**: Reward promedio, tasa de falsas alarmas

## 👥 Autores

- **Estudiante**: [Tu Nombre]
- **Universidad**: [Tu Universidad]
- **Curso**: Machine Learning / Visión Artificial

## 📄 Licencia

Este proyecto es para fines académicos.

---

<div align="center">

**🇪🇨 Desarrollado para Ecuador 🇪🇨**

</div>
