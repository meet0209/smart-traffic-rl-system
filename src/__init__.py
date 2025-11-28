"""
Smart Traffic Signal Control Package
Reinforcement Learning for Traffic Signal Optimization using DQN
"""

__version__ = "1.0.0"
__author__ = "Smart Traffic Control Team"
__email__ = "traffic@example.com"

# Import main classes and functions
from .environment import TrafficEnv
from .agent import DQNAgent
from .model import DQN, DuelingDQN
from .replay_buffer import ReplayBuffer, PrioritizedReplayBuffer
from .utils import plot_learning_curve, plot_training_metrics, plot_traffic_metrics
from . import config

__all__ = [
    "TrafficEnv",
    "DQNAgent", 
    "DQN",
    "DuelingDQN",
    "ReplayBuffer",
    "PrioritizedReplayBuffer",
    "plot_learning_curve",
    "plot_training_metrics", 
    "plot_traffic_metrics",
    "config"
]