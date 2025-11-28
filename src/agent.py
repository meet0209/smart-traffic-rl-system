"""
DQN Agent Implementation
Implements the Deep Q-Network agent for traffic signal control
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import os
from collections import defaultdict
from .model import DQN, DuelingDQN
from .replay_buffer import ReplayBuffer, PrioritizedReplayBuffer
from . import config


class DQNAgent:
    """
    Deep Q-Network Agent for traffic signal control
    
    Implements epsilon-greedy exploration, experience replay,
    and target network updates for stable learning.
    """
    
    def __init__(self, state_dim=None, action_dim=None, use_dueling=False, use_prioritized_replay=False):
        """
        Initialize the DQN agent
        
        Args:
            state_dim (int): Dimension of the state space
            action_dim (int): Dimension of the action space
            use_dueling (bool): Whether to use Dueling DQN architecture
            use_prioritized_replay (bool): Whether to use prioritized experience replay
        """
        self.state_dim = state_dim or config.STATE_DIM
        self.action_dim = action_dim or config.ACTION_DIM
        self.use_dueling = use_dueling
        self.use_prioritized_replay = use_prioritized_replay
        
        # Device selection
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Initialize networks
        if use_dueling:
            self.q_network = DuelingDQN(self.state_dim, self.action_dim).to(self.device)
            self.target_network = DuelingDQN(self.state_dim, self.action_dim).to(self.device)
        else:
            self.q_network = DQN(self.state_dim, self.action_dim).to(self.device)
            self.target_network = DQN(self.state_dim, self.action_dim).to(self.device)
        
        # Initialize target network with same weights as main network
        self.update_target_network()
        
        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=config.LEARNING_RATE)
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Replay buffer
        if use_prioritized_replay:
            self.replay_buffer = PrioritizedReplayBuffer(
                buffer_size=config.BUFFER_SIZE,
                batch_size=config.BATCH_SIZE,
                device=self.device
            )
        else:
            self.replay_buffer = ReplayBuffer(
                buffer_size=config.BUFFER_SIZE,
                batch_size=config.BATCH_SIZE,
                device=self.device
            )
        
        # Exploration parameters
        self.epsilon = config.EPSILON_START
        self.epsilon_end = config.EPSILON_END
        self.epsilon_decay = config.EPSILON_DECAY
        
        # Training parameters
        self.gamma = config.GAMMA
        self.batch_size = config.BATCH_SIZE
        self.target_update_freq = config.TARGET_UPDATE_FREQ
        
        # Training statistics
        self.training_step = 0
        self.episode_count = 0
        self.losses = []
        self.q_values = []
        
        # Performance metrics
        self.metrics = defaultdict(list)
    
    def select_action(self, state, training=True):
        """
        Select action using epsilon-greedy policy
        
        Args:
            state: Current state
            training (bool): Whether in training mode (affects epsilon)
            
        Returns:
            int: Selected action
        """
        # Use epsilon-greedy only during training
        epsilon = self.epsilon if training else 0.0
        
        if random.random() < epsilon:
            # Random action (exploration)
            action = random.randint(0, self.action_dim - 1)
        else:
            # Greedy action (exploitation)
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.q_network(state_tensor)
                action = q_values.argmax().item()
                
                # Store Q-values for analysis
                if training:
                    self.q_values.append(q_values.cpu().numpy())
        
        return action
    
    def store_experience(self, state, action, reward, next_state, done):
        """
        Store experience in replay buffer
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode ended
        """
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def learn(self):
        """
        Learn from a batch of experiences
        
        Returns:
            float: Loss value, or None if not enough experiences
        """
        # Check if we have enough experiences
        if not self.replay_buffer.is_ready():
            return None
        
        # Sample batch from replay buffer
        if self.use_prioritized_replay:
            batch = self.replay_buffer.sample()
            if batch is None:
                return None
            states, actions, rewards, next_states, dones, indices, weights = batch
        else:
            batch = self.replay_buffer.sample()
            if batch is None:
                return None
            states, actions, rewards, next_states, dones = batch
            weights = torch.ones(states.size(0)).to(self.device)
        
        # Current Q-values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Next Q-values from target network
        with torch.no_grad():
            # Double DQN: use main network to select actions, target network to evaluate
            next_actions = self.q_network(next_states).argmax(1, keepdim=True)
            next_q_values = self.target_network(next_states).gather(1, next_actions)
            target_q_values = rewards.unsqueeze(1) + (self.gamma * next_q_values * (~dones).unsqueeze(1))
        
        # Compute loss with importance sampling weights
        td_errors = target_q_values - current_q_values
        loss = (weights.unsqueeze(1) * td_errors.pow(2)).mean()
        
        # Optimize the model
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=10.0)
        
        self.optimizer.step()
        
        # Update priorities if using prioritized replay
        if self.use_prioritized_replay:
            priorities = td_errors.abs().detach().cpu().numpy().flatten()
            self.replay_buffer.update_priorities(indices, priorities)
        
        # Update training statistics
        self.training_step += 1
        loss_value = loss.item()
        self.losses.append(loss_value)
        
        return loss_value
    
    def update_target_network(self):
        """Copy weights from main network to target network"""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def update_epsilon(self):
        """Decay epsilon for exploration"""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
    
    def save_model(self, filepath):
        """
        Save the trained model
        
        Args:
            filepath (str): Path to save the model
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        save_dict = {
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_step': self.training_step,
            'episode_count': self.episode_count,
            'losses': self.losses,
            'metrics': dict(self.metrics),
            'config': {
                'state_dim': self.state_dim,
                'action_dim': self.action_dim,
                'use_dueling': self.use_dueling,
                'use_prioritized_replay': self.use_prioritized_replay
            }
        }
        
        torch.save(save_dict, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """
        Load a trained model
        
        Args:
            filepath (str): Path to load the model from
        """
        if not os.path.exists(filepath):
            print(f"Model file {filepath} not found!")
            return False
        
        try:
            checkpoint = torch.load(filepath, map_location=self.device)
            
            self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
            self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            self.epsilon = checkpoint.get('epsilon', self.epsilon)
            self.training_step = checkpoint.get('training_step', 0)
            self.episode_count = checkpoint.get('episode_count', 0)
            self.losses = checkpoint.get('losses', [])
            self.metrics = defaultdict(list, checkpoint.get('metrics', {}))
            
            print(f"Model loaded from {filepath}")
            return True
            
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def get_training_stats(self):
        """Get training statistics"""
        return {
            'training_steps': self.training_step,
            'episodes': self.episode_count,
            'epsilon': self.epsilon,
            'buffer_size': len(self.replay_buffer),
            'average_loss': np.mean(self.losses[-100:]) if self.losses else 0,
            'average_q_value': np.mean([np.mean(qvals) for qvals in self.q_values[-100:]]) if self.q_values else 0
        }
    
    def reset_episode(self):
        """Reset for new episode"""
        self.episode_count += 1
        
        # Update target network periodically
        if self.episode_count % self.target_update_freq == 0:
            self.update_target_network()
            print(f"Target network updated at episode {self.episode_count}")
        
        # Update epsilon
        self.update_epsilon()
    
    def add_metric(self, name, value):
        """Add a metric for tracking"""
        self.metrics[name].append(value)
    
    def get_metrics(self):
        """Get all tracked metrics"""
        return dict(self.metrics)


class DoubleDQNAgent(DQNAgent):
    """
    Double DQN Agent - extends DQN with Double Q-learning
    Already implemented in the base DQNAgent class
    """
    pass


if __name__ == "__main__":
    # Test the agent
    print("Testing DQN Agent...")
    
    # Create agent
    agent = DQNAgent(use_dueling=False, use_prioritized_replay=False)
    
    print(f"Agent created with:")
    print(f"  State dimension: {agent.state_dim}")
    print(f"  Action dimension: {agent.action_dim}")
    print(f"  Device: {agent.device}")
    
    # Test action selection
    dummy_state = np.random.rand(agent.state_dim)
    action = agent.select_action(dummy_state)
    print(f"Selected action: {action}")
    
    # Test experience storage and learning
    for i in range(100):
        state = np.random.rand(agent.state_dim)
        action = np.random.randint(0, agent.action_dim)
        reward = np.random.rand()
        next_state = np.random.rand(agent.state_dim)
        done = np.random.choice([True, False])
        
        agent.store_experience(state, action, reward, next_state, done)
    
    print(f"Buffer size: {len(agent.replay_buffer)}")
    
    # Test learning
    if agent.replay_buffer.is_ready():
        loss = agent.learn()
        print(f"Training loss: {loss}")
    
    # Test training stats
    stats = agent.get_training_stats()
    print(f"Training stats: {stats}")
    
    print("\nTesting Dueling DQN Agent...")
    dueling_agent = DQNAgent(use_dueling=True, use_prioritized_replay=True)
    print(f"Dueling agent created with prioritized replay")