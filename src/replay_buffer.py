"""
Replay Buffer Implementation for DQN
Stores and samples experiences for training the neural network
"""

import random
import numpy as np
from collections import deque, namedtuple
import torch
from . import config


# Define experience tuple
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])


class ReplayBuffer:
    """
    Replay Buffer for storing and sampling experiences
    
    Uses a circular buffer (deque) to store experiences and provides
    methods to add new experiences and sample random batches for training.
    """
    
    def __init__(self, buffer_size=None, batch_size=None, device=None):
        """
        Initialize the replay buffer
        
        Args:
            buffer_size (int): Maximum number of experiences to store
            batch_size (int): Size of batches to sample
            device (torch.device): Device to store tensors on
        """
        self.buffer_size = buffer_size or config.BUFFER_SIZE
        self.batch_size = batch_size or config.BATCH_SIZE
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize buffer as a deque with maximum length
        self.buffer = deque(maxlen=self.buffer_size)
        self.position = 0
        
    def push(self, state, action, reward, next_state, done):
        """
        Add a new experience to the buffer
        
        Args:
            state: Current state
            action (int): Action taken
            reward (float): Reward received
            next_state: Next state
            done (bool): Whether the episode ended
        """
        # Convert inputs to appropriate types
        if not isinstance(state, np.ndarray):
            state = np.array(state, dtype=np.float32)
        if not isinstance(next_state, np.ndarray):
            next_state = np.array(next_state, dtype=np.float32)
        
        # Create experience tuple
        experience = Experience(state, action, reward, next_state, done)
        
        # Add to buffer
        self.buffer.append(experience)
    
    def sample(self, batch_size=None):
        """
        Sample a random batch of experiences
        
        Args:
            batch_size (int): Size of batch to sample
            
        Returns:
            tuple: Batch of (states, actions, rewards, next_states, dones) as tensors
        """
        if batch_size is None:
            batch_size = self.batch_size
        
        # Check if we have enough experiences
        if len(self.buffer) < batch_size:
            return None
        
        # Sample random batch
        experiences = random.sample(self.buffer, batch_size)
        
        # Separate the batch into individual components
        states = torch.FloatTensor([e.state for e in experiences]).to(self.device)
        actions = torch.LongTensor([e.action for e in experiences]).to(self.device)
        rewards = torch.FloatTensor([e.reward for e in experiences]).to(self.device)
        next_states = torch.FloatTensor([e.next_state for e in experiences]).to(self.device)
        dones = torch.BoolTensor([e.done for e in experiences]).to(self.device)
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self):
        """Return the current size of the buffer"""
        return len(self.buffer)
    
    def clear(self):
        """Clear the buffer"""
        self.buffer.clear()
        self.position = 0
    
    def is_ready(self):
        """Check if buffer has enough experiences for sampling"""
        return len(self.buffer) >= self.batch_size
    
    def get_buffer_info(self):
        """Get information about the buffer"""
        return {
            'size': len(self.buffer),
            'capacity': self.buffer_size,
            'batch_size': self.batch_size,
            'fill_ratio': len(self.buffer) / self.buffer_size,
            'ready_for_sampling': self.is_ready()
        }


class PrioritizedReplayBuffer(ReplayBuffer):
    """
    Prioritized Experience Replay Buffer
    
    Samples experiences based on their TD error priority
    More important experiences are sampled more frequently
    """
    
    def __init__(self, buffer_size=None, batch_size=None, alpha=0.6, beta=0.4, beta_increment=0.001, device=None):
        """
        Initialize prioritized replay buffer
        
        Args:
            buffer_size (int): Maximum buffer size
            batch_size (int): Batch size for sampling
            alpha (float): Priority exponent (0 = uniform, 1 = fully prioritized)
            beta (float): Importance sampling exponent
            beta_increment (float): Beta increment per sampling step
            device: Device to store tensors on
        """
        super().__init__(buffer_size, batch_size, device)
        
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        
        # Priority storage
        self.priorities = deque(maxlen=self.buffer_size)
        self.max_priority = 1.0
    
    def push(self, state, action, reward, next_state, done, priority=None):
        """
        Add experience with priority
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Episode done flag
            priority: Experience priority (defaults to max priority)
        """
        # Add experience to buffer
        super().push(state, action, reward, next_state, done)
        
        # Add priority
        if priority is None:
            priority = self.max_priority
        
        self.priorities.append(priority)
    
    def sample(self, batch_size=None):
        """
        Sample batch based on priorities
        
        Returns:
            tuple: (states, actions, rewards, next_states, dones, indices, weights)
        """
        if batch_size is None:
            batch_size = self.batch_size
        
        if len(self.buffer) < batch_size:
            return None
        
        # Calculate sampling probabilities
        priorities = np.array(self.priorities)
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        # Sample indices based on probabilities
        indices = np.random.choice(len(self.buffer), batch_size, p=probabilities)
        
        # Get experiences
        experiences = [self.buffer[idx] for idx in indices]
        
        # Calculate importance sampling weights
        weights = (len(self.buffer) * probabilities[indices]) ** (-self.beta)
        weights /= weights.max()  # Normalize weights
        
        # Convert to tensors
        states = torch.FloatTensor([e.state for e in experiences]).to(self.device)
        actions = torch.LongTensor([e.action for e in experiences]).to(self.device)
        rewards = torch.FloatTensor([e.reward for e in experiences]).to(self.device)
        next_states = torch.FloatTensor([e.next_state for e in experiences]).to(self.device)
        dones = torch.BoolTensor([e.done for e in experiences]).to(self.device)
        weights = torch.FloatTensor(weights).to(self.device)
        
        # Update beta
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        return states, actions, rewards, next_states, dones, indices, weights
    
    def update_priorities(self, indices, priorities):
        """
        Update priorities for sampled experiences
        
        Args:
            indices: Indices of sampled experiences
            priorities: New priorities for the experiences
        """
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority
            self.max_priority = max(self.max_priority, priority)


if __name__ == "__main__":
    # Test the replay buffer
    print("Testing ReplayBuffer...")
    
    buffer = ReplayBuffer(buffer_size=1000, batch_size=32)
    
    # Add some dummy experiences
    for i in range(50):
        state = np.random.rand(12)
        action = np.random.randint(0, 2)
        reward = np.random.rand()
        next_state = np.random.rand(12)
        done = np.random.choice([True, False])
        
        buffer.push(state, action, reward, next_state, done)
    
    print(f"Buffer info: {buffer.get_buffer_info()}")
    
    # Test sampling
    if buffer.is_ready():
        batch = buffer.sample()
        if batch:
            states, actions, rewards, next_states, dones = batch
            print(f"Sampled batch shapes:")
            print(f"  States: {states.shape}")
            print(f"  Actions: {actions.shape}")
            print(f"  Rewards: {rewards.shape}")
            print(f"  Next states: {next_states.shape}")
            print(f"  Dones: {dones.shape}")
    
    print("\nTesting PrioritizedReplayBuffer...")
    prioritized_buffer = PrioritizedReplayBuffer(buffer_size=1000, batch_size=32)
    
    # Add experiences with random priorities
    for i in range(50):
        state = np.random.rand(12)
        action = np.random.randint(0, 2)
        reward = np.random.rand()
        next_state = np.random.rand(12)
        done = np.random.choice([True, False])
        priority = np.random.rand()
        
        prioritized_buffer.push(state, action, reward, next_state, done, priority)
    
    print(f"Prioritized buffer info: {prioritized_buffer.get_buffer_info()}")
    
    # Test prioritized sampling
    if prioritized_buffer.is_ready():
        batch = prioritized_buffer.sample()
        if batch:
            states, actions, rewards, next_states, dones, indices, weights = batch
            print(f"Prioritized sampled batch shapes:")
            print(f"  States: {states.shape}")
            print(f"  Actions: {actions.shape}")
            print(f"  Rewards: {rewards.shape}")
            print(f"  Next states: {next_states.shape}")
            print(f"  Dones: {dones.shape}")
            print(f"  Indices: {len(indices)}")
            print(f"  Weights: {weights.shape}")