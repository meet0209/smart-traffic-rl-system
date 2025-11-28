"""
Neural Network Model for Deep Q-Network (DQN)
Implements the Q-network architecture using PyTorch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from . import config


class DQN(nn.Module):
    """
    Deep Q-Network for traffic signal control
    
    Architecture:
    - Input layer: state_dim (traffic state features)
    - Hidden layer 1: hidden_dim_1 with ReLU activation
    - Hidden layer 2: hidden_dim_2 with ReLU activation
    - Output layer: action_dim (Q-values for each action)
    """
    
    def __init__(self, state_dim=None, action_dim=None, hidden_dim_1=None, hidden_dim_2=None):
        """
        Initialize the DQN model
        
        Args:
            state_dim (int): Dimension of the state space
            action_dim (int): Dimension of the action space
            hidden_dim_1 (int): Size of first hidden layer
            hidden_dim_2 (int): Size of second hidden layer
        """
        super(DQN, self).__init__()
        
        # Use config values if not provided
        self.state_dim = state_dim or config.STATE_DIM
        self.action_dim = action_dim or config.ACTION_DIM
        self.hidden_dim_1 = hidden_dim_1 or config.HIDDEN_DIM_1
        self.hidden_dim_2 = hidden_dim_2 or config.HIDDEN_DIM_2
        
        # Define network layers
        self.fc1 = nn.Linear(self.state_dim, self.hidden_dim_1)
        self.fc2 = nn.Linear(self.hidden_dim_1, self.hidden_dim_2)
        self.fc3 = nn.Linear(self.hidden_dim_2, self.action_dim)
        
        # Initialize weights using Xavier initialization
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights using Xavier initialization"""
        for layer in [self.fc1, self.fc2, self.fc3]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.constant_(layer.bias, 0.0)
    
    def forward(self, x):
        """
        Forward pass through the network
        
        Args:
            x (torch.Tensor): Input state tensor
            
        Returns:
            torch.Tensor: Q-values for each action
        """
        # Ensure input is a tensor
        if not isinstance(x, torch.Tensor):
            x = torch.FloatTensor(x)
        
        # Forward pass with ReLU activations
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)  # No activation on output layer
        
        return x
    
    def get_action(self, state, epsilon=0.0):
        """
        Get action using epsilon-greedy policy
        
        Args:
            state: Current state
            epsilon (float): Exploration rate
            
        Returns:
            int: Selected action
        """
        if torch.rand(1).item() < epsilon:
            # Random action (exploration)
            return torch.randint(0, self.action_dim, (1,)).item()
        else:
            # Greedy action (exploitation)
            with torch.no_grad():
                q_values = self.forward(state)
                return q_values.argmax().item()


class DuelingDQN(nn.Module):
    """
    Dueling DQN implementation for improved performance
    Separates value and advantage functions
    """
    
    def __init__(self, state_dim=None, action_dim=None, hidden_dim_1=None, hidden_dim_2=None):
        """Initialize the Dueling DQN model"""
        super(DuelingDQN, self).__init__()
        
        # Use config values if not provided
        self.state_dim = state_dim or config.STATE_DIM
        self.action_dim = action_dim or config.ACTION_DIM
        self.hidden_dim_1 = hidden_dim_1 or config.HIDDEN_DIM_1
        self.hidden_dim_2 = hidden_dim_2 or config.HIDDEN_DIM_2
        
        # Shared feature layers
        self.feature_layer = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim_1),
            nn.ReLU(),
            nn.Linear(self.hidden_dim_1, self.hidden_dim_2),
            nn.ReLU()
        )
        
        # Value stream
        self.value_stream = nn.Sequential(
            nn.Linear(self.hidden_dim_2, self.hidden_dim_2 // 2),
            nn.ReLU(),
            nn.Linear(self.hidden_dim_2 // 2, 1)
        )
        
        # Advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(self.hidden_dim_2, self.hidden_dim_2 // 2),
            nn.ReLU(),
            nn.Linear(self.hidden_dim_2 // 2, self.action_dim)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0.0)
    
    def forward(self, x):
        """
        Forward pass through the dueling network
        
        Args:
            x: Input state
            
        Returns:
            torch.Tensor: Q-values for each action
        """
        if not isinstance(x, torch.Tensor):
            x = torch.FloatTensor(x)
        
        # Extract features
        features = self.feature_layer(x)
        
        # Compute value and advantage
        values = self.value_stream(features)
        advantages = self.advantage_stream(features)
        
        # Combine value and advantage to get Q-values
        # Q(s,a) = V(s) + (A(s,a) - mean(A(s,a')))
        q_values = values + (advantages - advantages.mean(dim=1, keepdim=True))
        
        return q_values
    
    def get_action(self, state, epsilon=0.0):
        """Get action using epsilon-greedy policy"""
        if torch.rand(1).item() < epsilon:
            return torch.randint(0, self.action_dim, (1,)).item()
        else:
            with torch.no_grad():
                q_values = self.forward(state)
                return q_values.argmax().item()


def create_model(model_type="dqn"):
    """
    Factory function to create neural network models
    
    Args:
        model_type (str): Type of model to create ("dqn" or "dueling")
        
    Returns:
        nn.Module: Created model
    """
    if model_type.lower() == "dueling":
        return DuelingDQN()
    else:
        return DQN()


if __name__ == "__main__":
    # Test the models
    print("Testing DQN model...")
    model = DQN()
    print(f"Model architecture: {model}")
    
    # Test forward pass
    dummy_input = torch.randn(1, config.STATE_DIM)
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output: {output}")
    
    print("\nTesting Dueling DQN model...")
    dueling_model = DuelingDQN()
    output_dueling = dueling_model(dummy_input)
    print(f"Dueling output shape: {output_dueling.shape}")
    print(f"Dueling output: {output_dueling}")