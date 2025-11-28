"""
Configuration file for Smart Traffic Signal Control
Contains all hyperparameters and settings for the DQN agent and environment
"""

import os

# Environment Settings
SUMO_CONFIG = os.path.join(os.path.dirname(__file__), "..", "simulation", "intersection.sumocfg")
SIMULATION_DURATION = 3600  # seconds
USE_GUI = False  # Set to True to visualize SUMO simulation

# DQN Agent Settings
GAMMA = 0.99  # Discount factor
EPSILON_START = 1.0  # Initial exploration rate
EPSILON_END = 0.01  # Final exploration rate
EPSILON_DECAY = 0.995  # Epsilon decay rate
LEARNING_RATE = 0.0005  # Learning rate for neural network
BATCH_SIZE = 32  # Size of training batches
TARGET_UPDATE_FREQ = 100  # Frequency to update target network (episodes)

# Replay Buffer Settings
BUFFER_SIZE = 10000  # Maximum size of replay buffer

# Neural Network Settings
STATE_DIM = 12  # Input dimensions for the state (queue length for each incoming lane)
ACTION_DIM = 4  # Output dimensions for actions (0: North, 1: East, 2: South, 3: West)
HIDDEN_DIM_1 = 128  # First hidden layer size
HIDDEN_DIM_2 = 128  # Second hidden layer size

# Training Settings
NUM_EPISODES = 50  # Number of training episodes (reduced for testing)
MAX_STEPS_PER_EPISODE = 100  # Maximum steps per episode (reduced for testing)
YELLOW_DURATION = 5  # Duration of yellow phase in seconds
MIN_GREEN_DURATION = 10  # Minimum green phase duration
MAX_GREEN_DURATION = 60  # Maximum green phase duration

# Reward Settings
QUEUE_LENGTH_WEIGHT = -1.0  # Weight for queue length in reward calculation
WAITING_TIME_WEIGHT = -0.1  # Weight for waiting time in reward calculation
THROUGHPUT_WEIGHT = 1.0  # Weight for throughput in reward calculation

# File Paths
MODEL_SAVE_PATH = os.path.join(os.path.dirname(__file__), "..", "models")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "results")
LOGS_PATH = os.path.join(os.path.dirname(__file__), "..", "logs")

# Ensure directories exist
os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
os.makedirs(RESULTS_PATH, exist_ok=True)
os.makedirs(LOGS_PATH, exist_ok=True)

# SUMO Settings
SUMO_STEP_LENGTH = 1  # Simulation step length in seconds
SUMO_SEED = 42  # Random seed for reproducibility