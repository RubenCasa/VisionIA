"""
VigIA Ecuador - Agente de Reinforcement Learning
=================================================

Agente DQN (Deep Q-Network) para toma de decisiones
de alertas en el sistema de videovigilancia.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import deque, namedtuple
import random
import matplotlib.pyplot as plt

import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import RL_CONFIG


# Estructura para almacenar experiencias
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])


class ReplayBuffer:
    """Buffer de experiencias para entrenamiento DQN."""
    
    def __init__(self, capacity: int = None):
        self.capacity = capacity or RL_CONFIG["buffer_size"]
        self.buffer = deque(maxlen=self.capacity)
    
    def push(self, state, action, reward, next_state, done):
        """Agrega una experiencia al buffer."""
        self.buffer.append(Experience(state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> List[Experience]:
        """Muestrea un batch aleatorio de experiencias."""
        return random.sample(self.buffer, min(len(self.buffer), batch_size))
    
    def __len__(self) -> int:
        return len(self.buffer)


class DQNetwork(nn.Module):
    """
    Red neuronal para aproximar la función Q.
    
    Arquitectura: MLP con capas ocultas
    Input: Estado (8 dimensiones)
    Output: Q-values para cada acción (5 acciones)
    """
    
    def __init__(self, state_dim: int = 8, action_dim: int = 5, hidden_dims: List[int] = None):
        super().__init__()
        
        hidden_dims = hidden_dims or [128, 128, 64]
        
        layers = []
        prev_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, action_dim))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass - retorna Q-values para cada acción."""
        return self.network(x)


class SecurityAgent:
    """
    Agente DQN para toma de decisiones de seguridad.
    
    El agente aprende a seleccionar el nivel de alerta óptimo
    basándose en las observaciones del sistema de vigilancia.
    
    Ejemplo de uso:
    --------------
    agent = SecurityAgent()
    
    # Entrenamiento
    agent.train(env, num_episodes=1000)
    
    # Inferencia
    state = env.reset()
    action = agent.select_action(state, training=False)
    """
    
    def __init__(
        self,
        state_dim: int = 8,
        action_dim: int = 5,
        learning_rate: float = None,
        gamma: float = None,
        epsilon_start: float = None,
        epsilon_end: float = None,
        epsilon_decay: float = None,
        device: str = None
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Hiperparámetros
        self.lr = learning_rate or RL_CONFIG["learning_rate"]
        self.gamma = gamma or RL_CONFIG["gamma"]
        self.epsilon = epsilon_start or RL_CONFIG["epsilon_start"]
        self.epsilon_end = epsilon_end or RL_CONFIG["epsilon_end"]
        self.epsilon_decay = epsilon_decay or RL_CONFIG["epsilon_decay"]
        self.batch_size = RL_CONFIG["batch_size"]
        self.target_update = RL_CONFIG["target_update"]
        
        # Redes neuronales
        self.policy_net = DQNetwork(state_dim, action_dim).to(self.device)
        self.target_net = DQNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # Optimizador
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        
        # Buffer de experiencias
        self.memory = ReplayBuffer()
        
        # Contadores
        self.steps_done = 0
        self.episodes_done = 0
        
        # Historial de entrenamiento
        self.training_history = {
            "episode_rewards": [],
            "episode_lengths": [],
            "losses": [],
            "epsilons": []
        }
        
        # Nombres de acciones para logging
        self.action_names = RL_CONFIG["actions"]
        
        print(f"[VigIA] Agente DQN inicializado en dispositivo: {self.device}")
    
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Selecciona una acción usando política ε-greedy.
        
        Args:
            state: Vector de estado
            training: Si True, usa exploración ε-greedy
            
        Returns:
            Índice de la acción seleccionada
        """
        # Exploración vs Explotación
        if training and random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        
        # Selección greedy
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor)
            return q_values.argmax().item()
    
    def get_action_name(self, action: int) -> str:
        """Retorna el nombre de la acción."""
        return self.action_names.get(action, f"ACCION_{action}")
    
    def store_experience(self, state, action, reward, next_state, done):
        """Almacena una experiencia en el buffer."""
        self.memory.push(state, action, reward, next_state, done)
    
    def update(self) -> Optional[float]:
        """
        Actualiza la red usando una batch de experiencias.
        
        Returns:
            Loss del update, o None si no hay suficientes experiencias
        """
        if len(self.memory) < self.batch_size:
            return None
        
        # Muestrear batch
        experiences = self.memory.sample(self.batch_size)
        batch = Experience(*zip(*experiences))
        
        # Convertir a tensores
        states = torch.FloatTensor(np.array(batch.state)).to(self.device)
        actions = torch.LongTensor(batch.action).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(batch.reward).to(self.device)
        next_states = torch.FloatTensor(np.array(batch.next_state)).to(self.device)
        dones = torch.FloatTensor(batch.done).to(self.device)
        
        # Q-values actuales
        current_q = self.policy_net(states).gather(1, actions).squeeze()
        
        # Q-values objetivo (usando target network)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            target_q = rewards + (1 - dones) * self.gamma * next_q
        
        # Calcular loss
        loss = F.smooth_l1_loss(current_q, target_q)
        
        # Optimizar
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        
        return loss.item()
    
    def update_target_network(self):
        """Copia los pesos de policy_net a target_net."""
        self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def decay_epsilon(self):
        """Reduce epsilon para menos exploración."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
    
    def train(
        self,
        env,
        num_episodes: int = None,
        max_steps: int = None,
        verbose: bool = True,
        plot_progress: bool = True
    ) -> Dict:
        """
        Entrena el agente en el ambiente dado.
        
        Args:
            env: Ambiente gymnasium
            num_episodes: Número de episodios de entrenamiento
            max_steps: Máximo de pasos por episodio
            verbose: Imprimir progreso
            plot_progress: Mostrar gráficas de entrenamiento
            
        Returns:
            Diccionario con métricas de entrenamiento
        """
        num_episodes = num_episodes or RL_CONFIG["total_episodes"]
        max_steps = max_steps or RL_CONFIG["max_steps_per_episode"]
        
        print(f"\n[VigIA] Iniciando entrenamiento: {num_episodes} episodios")
        print(f"        Epsilon inicial: {self.epsilon:.2f}")
        print(f"        Learning rate: {self.lr}")
        
        for episode in range(num_episodes):
            state, _ = env.reset()
            episode_reward = 0
            episode_loss = []
            
            for step in range(max_steps):
                # Seleccionar y ejecutar acción
                action = self.select_action(state, training=True)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                
                # Almacenar experiencia
                self.store_experience(state, action, reward, next_state, done)
                
                # Actualizar red
                loss = self.update()
                if loss is not None:
                    episode_loss.append(loss)
                
                episode_reward += reward
                state = next_state
                self.steps_done += 1
                
                if done:
                    break
            
            # Actualizar target network periódicamente
            if episode % self.target_update == 0:
                self.update_target_network()
            
            # Decay epsilon
            self.decay_epsilon()
            
            # Guardar métricas
            self.training_history["episode_rewards"].append(episode_reward)
            self.training_history["episode_lengths"].append(step + 1)
            self.training_history["epsilons"].append(self.epsilon)
            if episode_loss:
                self.training_history["losses"].append(np.mean(episode_loss))
            
            self.episodes_done += 1
            
            # Logging
            if verbose and (episode + 1) % 50 == 0:
                avg_reward = np.mean(self.training_history["episode_rewards"][-50:])
                print(f"  Episodio {episode + 1}/{num_episodes} | "
                      f"Reward: {episode_reward:.1f} | "
                      f"Avg(50): {avg_reward:.1f} | "
                      f"ε: {self.epsilon:.3f}")
        
        print(f"\n[VigIA] Entrenamiento completado!")
        print(f"        Reward promedio final: {np.mean(self.training_history['episode_rewards'][-100:]):.2f}")
        
        if plot_progress:
            self.plot_training_progress()
        
        return self.training_history
    
    def plot_training_progress(self):
        """Visualiza el progreso del entrenamiento."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Rewards
        ax1 = axes[0, 0]
        rewards = self.training_history["episode_rewards"]
        ax1.plot(rewards, alpha=0.6, label="Reward por episodio")
        # Media móvil
        window = 50
        if len(rewards) >= window:
            moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
            ax1.plot(range(window-1, len(rewards)), moving_avg, 'r-', linewidth=2, label=f"Media móvil (n={window})")
        ax1.set_xlabel("Episodio")
        ax1.set_ylabel("Reward Total")
        ax1.set_title("Evolución del Reward")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Epsilon
        ax2 = axes[0, 1]
        ax2.plot(self.training_history["epsilons"], 'g-')
        ax2.set_xlabel("Episodio")
        ax2.set_ylabel("Epsilon")
        ax2.set_title("Decaimiento de Epsilon (Exploración)")
        ax2.grid(True, alpha=0.3)
        
        # Loss
        ax3 = axes[1, 0]
        if self.training_history["losses"]:
            ax3.plot(self.training_history["losses"], alpha=0.6)
            ax3.set_xlabel("Episodio")
            ax3.set_ylabel("Loss")
            ax3.set_title("Loss de Entrenamiento")
            ax3.grid(True, alpha=0.3)
        
        # Longitud de episodios
        ax4 = axes[1, 1]
        ax4.plot(self.training_history["episode_lengths"], alpha=0.6)
        ax4.set_xlabel("Episodio")
        ax4.set_ylabel("Pasos")
        ax4.set_title("Longitud de Episodios")
        ax4.grid(True, alpha=0.3)
        
        plt.suptitle("VigIA Ecuador - Entrenamiento del Agente RL", fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(str(Path(__file__).parent.parent / "models" / "rl_agent" / "training_progress.png"), dpi=150)
        plt.show()
    
    def save(self, path: str):
        """Guarda el agente."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps_done': self.steps_done,
            'episodes_done': self.episodes_done,
            'training_history': self.training_history
        }, path)
        print(f"[VigIA] Agente guardado en: {path}")
    
    def load(self, path: str):
        """Carga el agente."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.steps_done = checkpoint['steps_done']
        self.episodes_done = checkpoint['episodes_done']
        self.training_history = checkpoint.get('training_history', self.training_history)
        
        print(f"[VigIA] Agente cargado desde: {path}")
        print(f"        Episodios previos: {self.episodes_done}")
        print(f"        Epsilon actual: {self.epsilon:.4f}")
    
    def evaluate(self, env, num_episodes: int = 10) -> Dict:
        """
        Evalúa el agente sin exploración.
        
        Returns:
            Métricas de evaluación
        """
        print(f"\n[VigIA] Evaluando agente ({num_episodes} episodios)...")
        
        rewards = []
        action_counts = {i: 0 for i in range(self.action_dim)}
        
        for episode in range(num_episodes):
            state, _ = env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                action = self.select_action(state, training=False)
                action_counts[action] += 1
                state, reward, terminated, truncated, _ = env.step(action)
                episode_reward += reward
                done = terminated or truncated
            
            rewards.append(episode_reward)
        
        results = {
            "mean_reward": np.mean(rewards),
            "std_reward": np.std(rewards),
            "min_reward": np.min(rewards),
            "max_reward": np.max(rewards),
            "action_distribution": {
                self.action_names[k]: v for k, v in action_counts.items()
            }
        }
        
        print(f"  Reward promedio: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
        print(f"  Distribución de acciones: {results['action_distribution']}")
        
        return results


# =============================================================================
# FUNCIÓN DE PRUEBA
# =============================================================================
def test_agent():
    """Prueba básica del agente."""
    print("=" * 60)
    print("VigIA Ecuador - Test del Agente de RL")
    print("=" * 60)
    
    from environment import SurveillanceEnv
    
    # Crear ambiente y agente
    env = SurveillanceEnv()
    agent = SecurityAgent()
    
    # Test de selección de acción
    print("\n[Test 1] Selección de acciones...")
    state, _ = env.reset()
    
    for i in range(5):
        action = agent.select_action(state, training=True)
        print(f"  Estado -> Acción: {agent.get_action_name(action)}")
        state, _, _, _, _ = env.step(action)
    
    # Test de entrenamiento corto
    print("\n[Test 2] Entrenamiento rápido (20 episodios)...")
    agent.train(env, num_episodes=20, verbose=True, plot_progress=False)
    
    # Test de evaluación
    print("\n[Test 3] Evaluación...")
    results = agent.evaluate(env, num_episodes=5)
    
    print("\n✅ Test completado exitosamente!")
    return True


if __name__ == "__main__":
    test_agent()
