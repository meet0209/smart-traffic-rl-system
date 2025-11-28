"""
Mock SUMO Environment for initial testing without SUMO installation
Traffic Environment Implementation
Custom Gymnasium environment for traffic signal control using SUMO
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
# import traci
# import sumolib
import os
import sys
import random
from . import config


class TrafficEnv(gym.Env):
    """
    Mock Traffic Environment for initial testing without SUMO installation
    
    Simulates a basic traffic environment for DQN training
    """
    
    def __init__(self, sumo_config=None, use_gui=False, max_steps=3600):
        """
        Initialize the mock traffic environment
        
        Args:
            sumo_config (str): Path to SUMO configuration file (not used in mock)
            use_gui (bool): Whether to use SUMO GUI (not used in mock)
            max_steps (int): Maximum steps per episode
        """
        super(TrafficEnv, self).__init__()
        
        # Configuration
        self.sumo_config = sumo_config or config.SUMO_CONFIG
        self.use_gui = use_gui or config.USE_GUI
        self.max_steps = max_steps or config.MAX_STEPS_PER_EPISODE
        
        # Traffic light parameters
        self.traffic_light_id = "center"
        self.yellow_duration = config.YELLOW_DURATION
        self.min_green_duration = config.MIN_GREEN_DURATION
        self.max_green_duration = config.MAX_GREEN_DURATION
        
        # Current phase and timing (Indian 4-way system)
        self.current_phase = 0  # 0: North, 1: East, 2: South, 3: West
        self.phase_duration = 0
        self.last_action_time = 0
        
        # State and action spaces
        self.observation_space = spaces.Box(
            low=0.0,
            high=50.0,  # Maximum queue length
            shape=(config.STATE_DIM,),
            dtype=np.float32
        )
        
        self.action_space = spaces.Discrete(config.ACTION_DIM)
        
        # Traffic metrics
        self.step_count = 0
        self.total_waiting_time = 0
        self.total_queue_length = 0
        self.total_throughput = 0
        self.episode_metrics = {
            'waiting_times': [],
            'queue_lengths': [],
            'throughput': [],
            'rewards': []
        }
        
        # Lane information
        self.incoming_lanes = [
            "north_to_center_0", "north_to_center_1", "north_to_center_2",
            "east_to_center_0", "east_to_center_1", "east_to_center_2", 
            "south_to_center_0", "south_to_center_1", "south_to_center_2",
            "west_to_center_0", "west_to_center_1", "west_to_center_2"
        ]
        
        # Mock traffic state
        self.queue_lengths = np.zeros(config.STATE_DIM)
        self.traffic_flow_rates = np.random.uniform(0.1, 0.5, config.STATE_DIM)
        
        print("Mock Traffic Environment initialized (SUMO not required)")
    
    def _init_mock_simulation(self):
        """Initialize mock traffic simulation"""
        # Reset traffic state
        self.queue_lengths = np.zeros(config.STATE_DIM)
        self.traffic_flow_rates = np.random.uniform(0.1, 0.5, config.STATE_DIM)
        print("Mock simulation initialized")
    
    def reset(self, seed=None):
        """
        Reset the environment for a new episode
        
        Returns:
            tuple: (observation, info)
        """
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        
        # Reset mock simulation
        self._init_mock_simulation()
        
        # Reset episode variables
        self.step_count = 0
        self.current_phase = 0
        self.phase_duration = 0
        self.last_action_time = 0
        self.total_waiting_time = 0
        self.total_queue_length = 0
        self.total_throughput = 0
        
        # Reset episode metrics
        for key in self.episode_metrics:
            self.episode_metrics[key].clear()
        
        # Initialize traffic state
        self.queue_lengths = np.random.uniform(0, 10, config.STATE_DIM)
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action):
        """
        Execute one environment step
        
        Args:
            action (int): Action to take (0: North, 1: East, 2: South, 3: West)
            
        Returns:
            tuple: (observation, reward, terminated, truncated, info)
        """
        # Check if action is different from current phase
        action_changed = (action != self.current_phase)
        
        # Update traffic light if action changed and minimum duration passed
        if action_changed and self.phase_duration >= self.min_green_duration:
            self._change_traffic_light_phase(action)
        
        # Execute mock simulation step
        self._simulate_traffic_step(action)
        self.step_count += 1
        self.phase_duration += 1
        
        # Get new observation and reward
        observation = self._get_observation()
        reward = self._calculate_reward()
        
        # Check if episode is done
        terminated = self.step_count >= self.max_steps
        truncated = False  # Mock environment doesn't truncate early
        
        # Update metrics
        self._update_metrics(reward)
        
        info = self._get_info()
        
        return observation, reward, terminated, truncated, info
    
    def _simulate_traffic_step(self, action):
        """Simulate one step of traffic dynamics (Indian 4-way system)"""
        # Mock traffic simulation
        for i in range(config.STATE_DIM):
            # Traffic flows into intersection
            flow_rate = self.traffic_flow_rates[i] * np.random.uniform(0.5, 1.5)
            self.queue_lengths[i] += flow_rate
            
            # Traffic flows out based on current traffic light phase (4-way Indian system)
            outflow = 0
            if self.current_phase == 0:  # North green
                if i < 3:  # North lanes (0, 1, 2)
                    outflow = min(self.queue_lengths[i], 2.0 * np.random.uniform(0.8, 1.2))
            elif self.current_phase == 1:  # East green
                if 3 <= i < 6:  # East lanes (3, 4, 5)
                    outflow = min(self.queue_lengths[i], 2.0 * np.random.uniform(0.8, 1.2))
            elif self.current_phase == 2:  # South green
                if 6 <= i < 9:  # South lanes (6, 7, 8)
                    outflow = min(self.queue_lengths[i], 2.0 * np.random.uniform(0.8, 1.2))
            elif self.current_phase == 3:  # West green
                if i >= 9:  # West lanes (9, 10, 11)
                    outflow = min(self.queue_lengths[i], 2.0 * np.random.uniform(0.8, 1.2))
            
            self.queue_lengths[i] = max(0, self.queue_lengths[i] - outflow)
            
            # Add some noise
            self.queue_lengths[i] += np.random.normal(0, 0.1)
            self.queue_lengths[i] = max(0, self.queue_lengths[i])
    
    def _set_traffic_light_phase(self, phase):
        """Set traffic light phase (Indian 4-way system)"""
        self.current_phase = phase
        self.phase_duration = 0
        direction_names = ['North', 'East', 'South', 'West']
        print(f"Traffic light set to phase {phase} ({direction_names[phase]} green)")
    
    def _change_traffic_light_phase(self, new_phase):
        """Change traffic light phase with yellow transition"""
        if new_phase != self.current_phase:
            print(f"Changing traffic light from phase {self.current_phase} to {new_phase}")
            # Simulate yellow duration by adding delay penalty
            self.step_count += self.yellow_duration
            # Set new green phase
            self._set_traffic_light_phase(new_phase)
    
    def _get_observation(self):
        """
        Get current state observation
        
        Returns:
            np.ndarray: State representation
        """
        # Return normalized queue lengths
        state = self.queue_lengths.copy().astype(np.float32)
        
        # Normalize by maximum expected queue length
        state = np.clip(state / 50.0, 0.0, 1.0)
        
        return state
    
    def _calculate_reward(self):
        """
        Calculate reward based on traffic conditions
        
        Returns:
            float: Reward value
        """
        # Calculate mock traffic metrics
        total_queue_length = np.sum(self.queue_lengths)
        
        # Mock waiting time proportional to queue length
        total_waiting_time = total_queue_length * 2.0
        
        # Mock throughput - higher when queues are being processed effectively
        if self.current_phase == 0:  # North-South green
            active_lanes = self.queue_lengths[:3].sum() + self.queue_lengths[6:9].sum()
        else:  # East-West green
            active_lanes = self.queue_lengths[3:6].sum() + self.queue_lengths[9:].sum()
        
        throughput = max(0, 10 - active_lanes)  # Higher reward for lower active queue
        
        # Calculate reward components
        queue_penalty = config.QUEUE_LENGTH_WEIGHT * total_queue_length
        waiting_penalty = config.WAITING_TIME_WEIGHT * total_waiting_time
        throughput_reward = config.THROUGHPUT_WEIGHT * throughput
        
        # Total reward
        reward = queue_penalty + waiting_penalty + throughput_reward
        
        # Update totals for episode metrics
        self.total_waiting_time += total_waiting_time
        self.total_queue_length += total_queue_length
        self.total_throughput += throughput
        
        return reward
    
    
    def _update_metrics(self, reward):
        """Update episode metrics"""
        self.episode_metrics['rewards'].append(reward)
        self.episode_metrics['waiting_times'].append(self.total_waiting_time)
        self.episode_metrics['queue_lengths'].append(self.total_queue_length)
        self.episode_metrics['throughput'].append(self.total_throughput)
    
    def _get_info(self):
        """Get additional information about the environment state"""
        return {
            'step': self.step_count,
            'current_phase': self.current_phase,
            'phase_duration': self.phase_duration,
            'total_waiting_time': self.total_waiting_time,
            'total_queue_length': self.total_queue_length,
            'total_throughput': self.total_throughput,
            'episode_metrics': self.episode_metrics.copy()
        }
    
    def close(self):
        """Close the environment"""
        # Nothing to close in mock environment
        print("Mock environment closed")
    
    def render(self):
        """Render the environment (SUMO GUI handles this)"""
        pass
    
    def get_episode_metrics(self):
        """Get episode performance metrics"""
        if not self.episode_metrics['rewards']:
            return {}
        
        return {
            'total_reward': sum(self.episode_metrics['rewards']),
            'average_reward': np.mean(self.episode_metrics['rewards']),
            'total_waiting_time': self.total_waiting_time,
            'average_queue_length': np.mean(self.episode_metrics['queue_lengths']) if self.episode_metrics['queue_lengths'] else 0,
            'total_throughput': self.total_throughput,
            'episode_length': len(self.episode_metrics['rewards'])
        }


if __name__ == "__main__":
    # Test the environment
    print("Testing Traffic Environment...")
    
    try:
        env = TrafficEnv(use_gui=False)
        print(f"Environment created successfully")
        print(f"Observation space: {env.observation_space}")
        print(f"Action space: {env.action_space}")
        
        # Test reset
        obs, info = env.reset()
        print(f"Initial observation shape: {obs.shape}")
        print(f"Initial observation: {obs}")
        
        # Test a few steps
        for step in range(10):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            print(f"Step {step}: action={action}, reward={reward:.3f}, terminated={terminated}")
            
            if terminated or truncated:
                break
        
        # Get episode metrics
        metrics = env.get_episode_metrics()
        print(f"Episode metrics: {metrics}")
        
        env.close()
        print("Environment test completed successfully")
        
    except Exception as e:
        print(f"Error testing environment: {e}")
        import traceback
        traceback.print_exc()
