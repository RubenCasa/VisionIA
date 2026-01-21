"""
VigIA Ecuador - Ambiente de Reinforcement Learning
===================================================

Simula un ambiente de videovigilancia donde el agente
debe decidir qué nivel de alerta emitir basándose en
las detecciones de la red neuronal.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, Tuple, Optional, Any
from dataclasses import dataclass
from pathlib import Path
import random

import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import RL_CONFIG, CLASSIFIER_CONFIG


@dataclass
class SecurityEvent:
    """Representa un evento de seguridad simulado."""
    event_type: str  # normal, violencia, robo, etc.
    severity: float  # 0.0 a 1.0
    num_persons: int
    weapon_detected: bool
    duration: int  # frames que lleva el evento
    zone: str
    hour: int
    
    @classmethod
    def random_event(cls, event_type: str = None) -> "SecurityEvent":
        """Genera un evento aleatorio para simulación."""
        if event_type is None:
            event_type = random.choice(CLASSIFIER_CONFIG["class_names"])
        
        # Configurar severidad según tipo
        severity_ranges = {
            "normal": (0.0, 0.2),
            "violencia": (0.7, 1.0),
            "robo": (0.6, 0.9),
            "persona_caida": (0.5, 0.8),
            "objeto_abandonado": (0.3, 0.6)
        }
        
        sev_range = severity_ranges.get(event_type, (0.0, 0.5))
        severity = random.uniform(*sev_range)
        
        # Más personas en eventos violentos
        if event_type in ["violencia", "robo"]:
            num_persons = random.randint(2, 8)
        else:
            num_persons = random.randint(0, 5)
        
        # Armas más probables en robo/violencia
        weapon_prob = 0.7 if event_type in ["violencia", "robo"] else 0.05
        weapon_detected = random.random() < weapon_prob
        
        return cls(
            event_type=event_type,
            severity=severity,
            num_persons=num_persons,
            weapon_detected=weapon_detected,
            duration=random.randint(1, 100),
            zone=random.choice(["entrada", "pasillo", "estacionamiento", "plaza"]),
            hour=random.randint(0, 23)
        )


class SurveillanceEnv(gym.Env):
    """
    Ambiente de Reinforcement Learning para videovigilancia.
    
    El agente observa el estado de seguridad (detecciones de la CNN)
    y debe decidir qué nivel de alerta emitir.
    
    Estado (observación):
        - num_personas: Número de personas detectadas (0-20)
        - arma_detectada: 0 o 1
        - prob_violencia: Probabilidad de violencia [0-1]
        - prob_robo: Probabilidad de robo [0-1]
        - tiempo_evento: Duración del evento sospechoso (0-100)
        - zona: Índice de zona (0-3)
        - hora: Hora del día (0-23)
        - alertas_recientes: Número de alertas en últimos N pasos
    
    Acciones:
        0: IGNORAR - No tomar acción
        1: MONITOREAR - Aumentar vigilancia
        2: ALERTA_BAJA - Notificación al operador
        3: ALERTA_MEDIA - Notificación + grabación
        4: ALERTA_ALTA - Notificación a ECU-911
    
    Recompensas:
        - Alerta correcta ante evento real: +10
        - Ignorar correctamente falsa alarma: +5
        - Falsa alarma: -3
        - Evento perdido: -15
    """
    
    metadata = {"render_modes": ["human", "rgb_array"]}
    
    # Mapeo de zonas
    ZONES = ["entrada", "pasillo", "estacionamiento", "plaza"]
    
    def __init__(
        self,
        render_mode: Optional[str] = None,
        max_steps: int = None,
        event_probability: float = 0.3
    ):
        super().__init__()
        
        self.render_mode = render_mode
        self.max_steps = max_steps or RL_CONFIG["max_steps_per_episode"]
        self.event_probability = event_probability  # Prob. de evento peligroso
        
        # Espacio de observación
        # [num_personas, arma, prob_violencia, prob_robo, tiempo, zona, hora, alertas]
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
            high=np.array([20, 1, 1, 1, 100, 3, 23, 10], dtype=np.float32),
            dtype=np.float32
        )
        
        # Espacio de acciones (5 niveles de alerta)
        self.action_space = spaces.Discrete(5)
        
        # Estado interno
        self.current_event: Optional[SecurityEvent] = None
        self.current_step = 0
        self.total_reward = 0
        self.recent_alerts = []
        self.alert_window = 10  # Ventana para contar alertas recientes
        
        # Historial para análisis
        self.episode_history = []
        
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        """
        Reinicia el ambiente para un nuevo episodio.
        """
        super().reset(seed=seed)
        
        self.current_step = 0
        self.total_reward = 0
        self.recent_alerts = []
        self.episode_history = []
        
        # Generar evento inicial
        self._generate_new_event()
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Ejecuta una acción y retorna el nuevo estado.
        
        Args:
            action: Índice de la acción (0-4)
            
        Returns:
            observation, reward, terminated, truncated, info
        """
        self.current_step += 1
        
        # Calcular recompensa según acción y evento actual
        reward = self._calculate_reward(action)
        self.total_reward += reward
        
        # Registrar alerta si corresponde
        if action >= 2:  # ALERTA_BAJA o superior
            self.recent_alerts.append(self.current_step)
        
        # Limpiar alertas antiguas
        self.recent_alerts = [
            a for a in self.recent_alerts 
            if self.current_step - a < self.alert_window
        ]
        
        # Guardar en historial
        self.episode_history.append({
            "step": self.current_step,
            "event": self.current_event.event_type if self.current_event else "none",
            "action": RL_CONFIG["actions"][action],
            "reward": reward
        })
        
        # Generar nuevo evento (con cierta probabilidad)
        if random.random() < 0.3:  # 30% de cambio de evento
            self._generate_new_event()
        else:
            # Actualizar duración del evento actual
            if self.current_event:
                self.current_event.duration += 1
        
        # Verificar terminación
        terminated = False
        truncated = self.current_step >= self.max_steps
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, reward, terminated, truncated, info
    
    def _generate_new_event(self):
        """Genera un nuevo evento de seguridad."""
        # Decidir si es evento peligroso o normal
        if random.random() < self.event_probability:
            # Evento peligroso
            dangerous_events = ["violencia", "robo", "persona_caida", "objeto_abandonado"]
            event_type = random.choice(dangerous_events)
        else:
            event_type = "normal"
        
        self.current_event = SecurityEvent.random_event(event_type)
    
    def _get_observation(self) -> np.ndarray:
        """Construye el vector de observación."""
        if self.current_event is None:
            return np.zeros(8, dtype=np.float32)
        
        event = self.current_event
        
        # Simular probabilidades de la CNN
        prob_violencia = 0.8 if event.event_type == "violencia" else random.uniform(0, 0.3)
        prob_robo = 0.8 if event.event_type == "robo" else random.uniform(0, 0.3)
        
        # Agregar ruido para simular incertidumbre del modelo
        prob_violencia = np.clip(prob_violencia + random.gauss(0, 0.1), 0, 1)
        prob_robo = np.clip(prob_robo + random.gauss(0, 0.1), 0, 1)
        
        zone_idx = self.ZONES.index(event.zone) if event.zone in self.ZONES else 0
        
        observation = np.array([
            min(event.num_persons, 20),
            float(event.weapon_detected),
            prob_violencia,
            prob_robo,
            min(event.duration, 100),
            zone_idx,
            event.hour,
            len(self.recent_alerts)
        ], dtype=np.float32)
        
        return observation
    
    def _calculate_reward(self, action: int) -> float:
        """
        Calcula la recompensa basada en la acción y el evento actual.
        
        Lógica:
        - Si hay evento peligroso y el agente alerta → recompensa positiva
        - Si no hay evento y el agente ignora → recompensa positiva
        - Si hay evento peligroso y el agente ignora → penalización fuerte
        - Si no hay evento y el agente alerta → penalización leve (falsa alarma)
        """
        if self.current_event is None:
            return 0.0
        
        event = self.current_event
        is_dangerous = event.event_type != "normal"
        action_name = RL_CONFIG["actions"][action]
        
        # Mapear nivel de peligro a nivel de alerta requerido
        required_action = 0
        if event.event_type == "violencia" or event.weapon_detected:
            required_action = 4  # ALERTA_ALTA
        elif event.event_type == "robo":
            required_action = 3  # ALERTA_MEDIA
        elif event.event_type in ["persona_caida", "objeto_abandonado"]:
            required_action = 2  # ALERTA_BAJA
        elif event.severity > 0.5:
            required_action = 1  # MONITOREAR
        
        # Calcular recompensa
        if is_dangerous:
            if action >= required_action:
                # Alerta correcta
                reward = RL_CONFIG["rewards"]["correct_alert"]
                # Bonus por nivel de alerta apropiado
                if action == required_action:
                    reward += 2  # Bonus por precisión
            elif action == 0:
                # Evento perdido
                reward = RL_CONFIG["rewards"]["missed_event"]
            else:
                # Alerta insuficiente
                reward = RL_CONFIG["rewards"]["missed_event"] / 2
        else:
            if action == 0:
                # Correctamente ignorado
                reward = RL_CONFIG["rewards"]["correct_ignore"]
            elif action == 1:
                # Monitorear es aceptable
                reward = RL_CONFIG["rewards"]["correct_ignore"] / 2
            else:
                # Falsa alarma
                reward = RL_CONFIG["rewards"]["false_alarm"]
                # Penalización mayor para alertas más altas
                reward -= (action - 2) * 0.5
        
        return reward
    
    def _get_info(self) -> Dict:
        """Retorna información adicional del ambiente."""
        return {
            "current_step": self.current_step,
            "total_reward": self.total_reward,
            "current_event": self.current_event.event_type if self.current_event else "none",
            "recent_alerts": len(self.recent_alerts)
        }
    
    def render(self):
        """Renderiza el estado actual (para debug)."""
        if self.render_mode == "human":
            event = self.current_event
            if event:
                print(f"\n--- Step {self.current_step} ---")
                print(f"Evento: {event.event_type} (severidad: {event.severity:.2f})")
                print(f"Personas: {event.num_persons}, Arma: {event.weapon_detected}")
                print(f"Zona: {event.zone}, Hora: {event.hour}:00")
                print(f"Alertas recientes: {len(self.recent_alerts)}")
                print(f"Reward total: {self.total_reward:.2f}")
    
    def get_episode_summary(self) -> Dict:
        """Retorna resumen del episodio para análisis."""
        if not self.episode_history:
            return {}
        
        actions_taken = [h["action"] for h in self.episode_history]
        events = [h["event"] for h in self.episode_history]
        
        return {
            "total_steps": len(self.episode_history),
            "total_reward": self.total_reward,
            "avg_reward": self.total_reward / len(self.episode_history),
            "alerts_count": sum(1 for a in actions_taken if "ALERTA" in a),
            "dangerous_events": sum(1 for e in events if e != "normal"),
            "action_distribution": {
                action: actions_taken.count(action) 
                for action in set(actions_taken)
            }
        }


# =============================================================================
# FUNCIÓN DE PRUEBA
# =============================================================================
def test_environment():
    """Prueba básica del ambiente de RL."""
    print("=" * 60)
    print("VigIA Ecuador - Test del Ambiente de RL")
    print("=" * 60)
    
    # Crear ambiente
    env = SurveillanceEnv(render_mode="human")
    
    # Reset
    obs, info = env.reset(seed=42)
    print(f"\nObservación inicial: {obs}")
    print(f"Info: {info}")
    
    # Ejecutar algunos pasos con acciones aleatorias
    print("\n--- Ejecutando 10 pasos aleatorios ---")
    total_reward = 0
    
    for step in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        print(f"\nStep {step + 1}:")
        print(f"  Acción: {RL_CONFIG['actions'][action]}")
        print(f"  Reward: {reward:.2f}")
        print(f"  Evento: {info['current_event']}")
        
        if terminated or truncated:
            break
    
    print(f"\n--- Resumen del episodio ---")
    summary = env.get_episode_summary()
    print(f"Total reward: {summary['total_reward']:.2f}")
    print(f"Alertas emitidas: {summary['alerts_count']}")
    print(f"Eventos peligrosos: {summary['dangerous_events']}")
    
    print("\n✅ Test completado exitosamente!")
    return True


if __name__ == "__main__":
    test_environment()
