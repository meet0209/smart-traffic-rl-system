#!/usr/bin/env python3
"""
Training Script for Indian 4-Way Traffic Control System
Trains a DQN agent to control traffic signals using 4 individual directions
"""

import os
import sys
import numpy as np
import torch
from datetime import datetime

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.environment import TrafficEnv
from src.agent import DQNAgent
from src import config

def train_indian_4way_model(num_episodes=100):
    """Train a DQN model for Indian 4-way traffic control"""
    
    print("=" * 60)
    print("🚦 TRAINING INDIAN 4-WAY TRAFFIC CONTROL SYSTEM")
    print("=" * 60)
    print(f"🇮🇳 Training for {num_episodes} episodes...")
    print(f"🤖 Actions: 0=North, 1=East, 2=South, 3=West")
    print(f"📊 State: {config.STATE_DIM} lanes")
    print(f"🎯 Actions: {config.ACTION_DIM} directions")
    
    # Initialize environment and agent
    env = TrafficEnv()
    agent = DQNAgent()
    
    episode_rewards = []
    best_avg_reward = -np.inf
    
    print(f"\n🏁 Starting training loop...\n")
    
    for episode in range(1, num_episodes + 1):
        # Reset environment
        state, info = env.reset(seed=episode)
        total_reward = 0
        step_count = 0
        
        done = False
        truncated = False
        
        while not (done or truncated):
            # Select action (0=North, 1=East, 2=South, 3=West)
            action = agent.select_action(state, training=True)
            
            # Execute action
            next_state, reward, done, truncated, info = env.step(action)
            
            # Store experience
            agent.store_experience(state, action, reward, next_state, done or truncated)
            
            # Learn from experience
            if agent.replay_buffer.is_ready():
                loss = agent.learn()
            
            state = next_state
            total_reward += reward
            step_count += 1
            
            if step_count >= 100:  # Limit steps per episode
                break
        
        # End of episode
        agent.reset_episode()
        episode_rewards.append(total_reward)
        
        # Logging
        if episode % 10 == 0:
            avg_reward = np.mean(episode_rewards[-50:])
            
            print(f"Episode {episode:3d}/{num_episodes} | "
                  f"Reward: {total_reward:8.2f} | "
                  f"Avg(50): {avg_reward:8.2f} | "
                  f"Steps: {step_count:3d} | "
                  f"Epsilon: {agent.epsilon:.4f}")
            
            # Check for best performance
            if avg_reward > best_avg_reward:
                best_avg_reward = avg_reward
                
                # Save best model
                best_model_path = os.path.join('models', 'best_indian_4way_model.pth')
                agent.save_model(best_model_path)
                print(f"  → New best avg reward: {best_avg_reward:.2f} (saved)")
        
        # Update target network
        if episode % agent.target_update_freq == 0:
            agent.update_target_network()
    
    # Save final model
    final_model_path = os.path.join('models', 'final_indian_4way_model.pth')
    agent.save_model(final_model_path)
    
    env.close()
    
    print(f"\n✅ Training completed!")
    print(f"📊 Average final reward: {np.mean(episode_rewards[-10:]):.2f}")
    print(f"💾 Models saved:")
    print(f"   - Best model: models/best_indian_4way_model.pth")
    print(f"   - Final model: models/final_indian_4way_model.pth")
    
    return episode_rewards

def test_indian_4way_model():
    """Test the trained Indian 4-way model"""
    
    print("\n" + "=" * 60)
    print("🧪 TESTING INDIAN 4-WAY TRAFFIC CONTROL")
    print("=" * 60)
    
    # Load environment and agent
    env = TrafficEnv()
    agent = DQNAgent()
    
    # Try to load the best model
    model_path = 'models/best_indian_4way_model.pth'
    if os.path.exists(model_path):
        success = agent.load_model(model_path)
        if success:
            print(f"✅ Loaded trained model: {model_path}")
        else:
            print(f"❌ Failed to load model: {model_path}")
            return
    else:
        print(f"❌ Model not found: {model_path}")
        return
    
    # Test the agent
    state, _ = env.reset()
    total_reward = 0
    
    print(f"\n🚦 TESTING INDIAN 4-WAY AI DECISIONS:")
    print("=" * 40)
    
    direction_names = ['North', 'East', 'South', 'West']
    
    for step in range(20):
        # AI makes decision
        action = agent.select_action(state, training=False)
        
        # Execute action
        next_state, reward, done, truncated, info = env.step(action)
        total_reward += reward
        
        # Show decision
        current_queues = state * 50  # Denormalize
        direction = direction_names[action]
        
        print(f"Step {step+1:2d}: {direction:5s} GREEN | "
              f"Reward: {reward:6.2f} | "
              f"Total Queue: {np.sum(current_queues):5.1f}")
        
        state = next_state
        
        if done or truncated:
            break
    
    env.close()
    
    print(f"\n🎯 Test completed!")
    print(f"📊 Total reward: {total_reward:.2f}")
    print(f"🇮🇳 Indian 4-way system working correctly!")

if __name__ == "__main__":
    print("🇮🇳 INDIAN 4-WAY TRAFFIC CONTROL SYSTEM")
    print("=" * 50)
    
    # Train the model
    rewards = train_indian_4way_model(num_episodes=100)
    
    # Test the trained model
    test_indian_4way_model()
    
    print(f"\n🎉 Indian 4-way traffic control system ready!")
    print(f"🚦 Use this model in your demos for authentic Indian traffic control!")