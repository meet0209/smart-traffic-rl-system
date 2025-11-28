"""
Main Training Script for Smart Traffic Signal Control
Trains a DQN agent to control traffic signals using SUMO simulation
"""

import os
import sys
import time
import numpy as np
import torch
from datetime import datetime
from collections import defaultdict

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.environment import TrafficEnv
from src.agent import DQNAgent
from src.utils import (
    plot_learning_curve, 
    plot_training_metrics, 
    plot_traffic_metrics,
    save_training_data,
    analyze_performance,
    create_performance_report
)
from src import config


def train_agent(num_episodes=None, save_interval=100, log_interval=10):
    """
    Train the DQN agent for traffic signal control
    
    Args:
        num_episodes (int): Number of training episodes
        save_interval (int): Interval for saving model checkpoints
        log_interval (int): Interval for logging progress
    """
    num_episodes = num_episodes or config.NUM_EPISODES
    
    print("=" * 60)
    print("SMART TRAFFIC SIGNAL CONTROL - TRAINING")
    print("=" * 60)
    print(f"Starting training for {num_episodes} episodes...")
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    
    # Initialize environment and agent
    print("\nInitializing environment and agent...")
    env = TrafficEnv(use_gui=config.USE_GUI)
    agent = DQNAgent(
        state_dim=config.STATE_DIM,
        action_dim=config.ACTION_DIM,
        use_dueling=False,  # Set to True to use Dueling DQN
        use_prioritized_replay=False  # Set to True to use prioritized replay
    )
    
    # Training tracking
    episode_rewards = []
    episode_lengths = []
    episode_metrics = defaultdict(list)
    
    # Best performance tracking
    best_avg_reward = -np.inf
    best_episode = 0
    
    # Training start time
    start_time = time.time()
    
    print(f"Environment: {env.observation_space}, {env.action_space}")
    print(f"Agent configuration: {agent.get_training_stats()}")
    print("\nStarting training loop...\n")
    
    try:
        for episode in range(1, num_episodes + 1):
            # Reset environment
            state, info = env.reset(seed=episode)
            total_reward = 0
            step_count = 0
            episode_start_time = time.time()
            
            # Episode loop
            done = False
            truncated = False
            
            while not (done or truncated):
                # Select action
                action = agent.select_action(state, training=True)
                
                # Execute action
                next_state, reward, done, truncated, info = env.step(action)
                
                # Store experience
                agent.store_experience(state, action, reward, next_state, done or truncated)
                
                # Learn from experience
                if agent.replay_buffer.is_ready():
                    loss = agent.learn()
                    if loss is not None:
                        episode_metrics['losses'].append(loss)
                
                # Update state and metrics
                state = next_state
                total_reward += reward
                step_count += 1
                
                # Break if episode is too long
                if step_count >= config.MAX_STEPS_PER_EPISODE:
                    break
            
            # End of episode
            agent.reset_episode()
            episode_rewards.append(total_reward)
            episode_lengths.append(step_count)
            
            # Track training metrics
            agent.add_metric('episode_rewards', total_reward)
            agent.add_metric('episode_lengths', step_count)
            agent.add_metric('epsilon_values', agent.epsilon)
            
            # Get environment metrics
            env_episode_metrics = env.get_episode_metrics()
            for key, value in env_episode_metrics.items():
                episode_metrics[key].append(value)
            
            # Logging
            if episode % log_interval == 0:
                avg_reward = np.mean(episode_rewards[-100:])
                avg_length = np.mean(episode_lengths[-100:])
                episode_time = time.time() - episode_start_time
                
                print(f"Episode {episode:4d}/{num_episodes} | "
                      f"Reward: {total_reward:8.2f} | "
                      f"Avg(100): {avg_reward:8.2f} | "
                      f"Length: {step_count:4d} | "
                      f"Epsilon: {agent.epsilon:.4f} | "
                      f"Buffer: {len(agent.replay_buffer):5d} | "
                      f"Time: {episode_time:.2f}s")
                
                # Check for best performance
                if avg_reward > best_avg_reward:
                    best_avg_reward = avg_reward
                    best_episode = episode
                    
                    # Save best model
                    best_model_path = os.path.join(config.MODEL_SAVE_PATH, 'best_model.pth')
                    agent.save_model(best_model_path)
                    print(f"  → New best average reward: {best_avg_reward:.2f} (saved)")
            
            # Save checkpoint
            if episode % save_interval == 0:
                checkpoint_path = os.path.join(config.MODEL_SAVE_PATH, f'checkpoint_episode_{episode}.pth')
                agent.save_model(checkpoint_path)
                print(f"  → Checkpoint saved at episode {episode}")
    
    except KeyboardInterrupt:
        print("\nTraining interrupted by user!")
    
    except Exception as e:
        print(f"\nTraining error: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Clean up
        env.close()
        
        # Calculate training time
        total_time = time.time() - start_time
        print(f"\nTraining completed in {total_time/3600:.2f} hours")
        
        # Save final model
        final_model_path = os.path.join(config.MODEL_SAVE_PATH, 'final_model.pth')
        agent.save_model(final_model_path)
        
        # Generate results
        generate_results(episode_rewards, agent.get_metrics(), episode_metrics, total_time)
        
        return episode_rewards, agent.get_metrics(), episode_metrics


def generate_results(episode_rewards, agent_metrics, env_metrics, training_time):
    """
    Generate and save training results
    
    Args:
        episode_rewards (list): List of episode rewards
        agent_metrics (dict): Agent training metrics
        env_metrics (dict): Environment metrics
        training_time (float): Total training time in seconds
    """
    print("\n" + "=" * 60)
    print("GENERATING RESULTS")
    print("=" * 60)
    
    # Create timestamp for this run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join(config.RESULTS_PATH, f"training_{timestamp}")
    os.makedirs(results_dir, exist_ok=True)
    
    print(f"Results directory: {results_dir}")
    
    # 1. Save training data
    save_training_data(episode_rewards, agent_metrics, env_metrics, results_dir)
    
    # 2. Generate plots
    print("Generating plots...")
    
    # Learning curve
    learning_curve_path = os.path.join(results_dir, 'learning_curve.png')
    plot_learning_curve(episode_rewards, save_path=learning_curve_path)
    
    # Training metrics
    all_metrics = {**agent_metrics, 'episode_rewards': episode_rewards}
    training_metrics_path = os.path.join(results_dir, 'training_metrics.png')
    plot_training_metrics(all_metrics, save_path=training_metrics_path)
    
    # Traffic metrics
    traffic_metrics_path = os.path.join(results_dir, 'traffic_metrics.png')
    plot_traffic_metrics(env_metrics, save_path=traffic_metrics_path)
    
    # 3. Performance analysis
    print("Analyzing performance...")
    stats = analyze_performance(episode_rewards)
    
    # Add training time to stats
    stats['training_time_hours'] = training_time / 3600
    stats['training_time_minutes'] = training_time / 60
    
    # 4. Generate performance report
    report_path = os.path.join(results_dir, 'performance_report.txt')
    create_performance_report(stats, agent_metrics, env_metrics, save_path=report_path)
    
    # 5. Save configuration used
    config_path = os.path.join(results_dir, 'config_used.txt')
    save_config(config_path)
    
    print(f"\nAll results saved to: {results_dir}")
    
    return results_dir


def save_config(config_path):
    """Save the configuration used for this training run"""
    config_vars = {
        name: getattr(config, name) 
        for name in dir(config) 
        if not name.startswith('_') and not callable(getattr(config, name))
    }
    
    with open(config_path, 'w') as f:
        f.write("Configuration used for this training run:\n")
        f.write("=" * 50 + "\n\n")
        
        for key, value in config_vars.items():
            f.write(f"{key}: {value}\n")


def test_environment():
    """Test the environment setup before training"""
    print("Testing environment setup...")
    
    try:
        # Test environment
        env = TrafficEnv(use_gui=False)
        obs, info = env.reset()
        print(f"✓ Environment initialized successfully")
        print(f"  Observation space: {env.observation_space}")
        print(f"  Action space: {env.action_space}")
        
        # Test a few steps
        for i in range(5):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            if done or truncated:
                break
        
        env.close()
        print(f"✓ Environment test completed")
        
        # Test agent
        agent = DQNAgent()
        dummy_state = np.random.rand(config.STATE_DIM)
        action = agent.select_action(dummy_state)
        print(f"✓ Agent initialized successfully")
        print(f"  Selected action: {action}")
        
        return True
        
    except Exception as e:
        print(f"✗ Environment test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main function"""
    print("Smart Traffic Signal Control - DQN Training")
    print("=" * 50)
    
    # Test environment first
    if not test_environment():
        print("Environment test failed. Please check your setup.")
        return
    
    print("\nEnvironment test passed. Starting training...")
    
    # Train the agent
    episode_rewards, agent_metrics, env_metrics = train_agent(
        num_episodes=config.NUM_EPISODES,
        save_interval=100,
        log_interval=10
    )
    
    print("\nTraining completed successfully!")
    print("Check the results directory for plots and analysis.")


if __name__ == "__main__":
    main()