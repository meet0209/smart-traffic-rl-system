"""
Utility Functions for Smart Traffic Signal Control
Includes plotting, analysis, and helper functions
"""

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
from collections import defaultdict
from . import config


def plot_learning_curve(episode_rewards, save_path=None, window_size=100):
    """
    Plot the learning curve showing episode rewards over time
    
    Args:
        episode_rewards (list): List of total rewards for each episode
        save_path (str): Path to save the plot
        window_size (int): Window size for moving average
    """
    if not episode_rewards:
        print("No episode rewards to plot")
        return
    
    # Create figure
    plt.figure(figsize=(12, 8))
    
    # Plot raw rewards
    episodes = range(1, len(episode_rewards) + 1)
    plt.subplot(2, 2, 1)
    plt.plot(episodes, episode_rewards, alpha=0.6, color='lightblue', label='Episode Reward')
    
    # Plot moving average
    if len(episode_rewards) >= window_size:
        moving_avg = []
        for i in range(len(episode_rewards)):
            start_idx = max(0, i - window_size + 1)
            moving_avg.append(np.mean(episode_rewards[start_idx:i+1]))
        plt.plot(episodes, moving_avg, color='red', linewidth=2, label=f'Moving Average ({window_size})')
    
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('Learning Curve - Episode Rewards')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot reward distribution
    plt.subplot(2, 2, 2)
    plt.hist(episode_rewards, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    plt.xlabel('Total Reward')
    plt.ylabel('Frequency')
    plt.title('Reward Distribution')
    plt.grid(True, alpha=0.3)
    
    # Plot cumulative average
    plt.subplot(2, 2, 3)
    cumulative_avg = np.cumsum(episode_rewards) / np.arange(1, len(episode_rewards) + 1)
    plt.plot(episodes, cumulative_avg, color='green', linewidth=2)
    plt.xlabel('Episode')
    plt.ylabel('Cumulative Average Reward')
    plt.title('Cumulative Average Reward')
    plt.grid(True, alpha=0.3)
    
    # Plot recent performance (last 20% of episodes)
    plt.subplot(2, 2, 4)
    recent_episodes = max(1, len(episode_rewards) // 5)
    recent_rewards = episode_rewards[-recent_episodes:]
    recent_episode_nums = episodes[-recent_episodes:]
    plt.plot(recent_episode_nums, recent_rewards, 'o-', color='purple', alpha=0.7)
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title(f'Recent Performance (Last {recent_episodes} Episodes)')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Learning curve saved to {save_path}")
        plt.close()  # Close plot to avoid display issues
    else:
        plt.show()


def plot_training_metrics(metrics, save_path=None):
    """
    Plot various training metrics
    
    Args:
        metrics (dict): Dictionary containing training metrics
        save_path (str): Path to save the plot
    """
    if not metrics:
        print("No metrics to plot")
        return
    
    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    metric_info = [
        ('episode_rewards', 'Episode Rewards', 'Reward'),
        ('waiting_times', 'Total Waiting Time per Episode', 'Waiting Time (s)'),
        ('queue_lengths', 'Average Queue Length per Episode', 'Queue Length'),
        ('throughput', 'Throughput per Episode', 'Vehicles'),
        ('losses', 'Training Loss', 'Loss'),
        ('epsilon_values', 'Epsilon Values', 'Epsilon')
    ]
    
    for i, (metric_key, title, ylabel) in enumerate(metric_info):
        if metric_key in metrics and metrics[metric_key]:
            data = metrics[metric_key]
            episodes = range(1, len(data) + 1)
            
            axes[i].plot(episodes, data, alpha=0.7, linewidth=1.5)
            axes[i].set_xlabel('Episode/Step')
            axes[i].set_ylabel(ylabel)
            axes[i].set_title(title)
            axes[i].grid(True, alpha=0.3)
            
            # Add moving average for noisy metrics
            if metric_key in ['episode_rewards', 'losses'] and len(data) > 50:
                window = min(50, len(data) // 10)
                moving_avg = pd.Series(data).rolling(window=window, center=True).mean()
                axes[i].plot(episodes, moving_avg, color='red', linewidth=2, 
                           label=f'Moving Avg ({window})', alpha=0.8)
                axes[i].legend()
        else:
            axes[i].text(0.5, 0.5, f'No data for {metric_key}', 
                        horizontalalignment='center', verticalalignment='center', 
                        transform=axes[i].transAxes)
            axes[i].set_title(f'{title} (No Data)')
    
    plt.tight_layout()
    
    # Save plot
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training metrics saved to {save_path}")
        plt.close()  # Close plot to avoid display issues
    else:
        plt.show()


def plot_traffic_metrics(env_metrics, save_path=None):
    """
    Plot traffic-specific metrics
    
    Args:
        env_metrics (dict): Dictionary containing environment metrics
        save_path (str): Path to save the plot
    """
    if not env_metrics:
        print("No environment metrics to plot")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Waiting time analysis
    if 'waiting_times' in env_metrics:
        axes[0, 0].plot(env_metrics['waiting_times'], color='orange', linewidth=2)
        axes[0, 0].set_title('Total Waiting Time per Episode')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Waiting Time (seconds)')
        axes[0, 0].grid(True, alpha=0.3)
    
    # Queue length analysis
    if 'queue_lengths' in env_metrics:
        axes[0, 1].plot(env_metrics['queue_lengths'], color='red', linewidth=2)
        axes[0, 1].set_title('Average Queue Length per Episode')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Queue Length (vehicles)')
        axes[0, 1].grid(True, alpha=0.3)
    
    # Throughput analysis
    if 'throughput' in env_metrics:
        axes[1, 0].plot(env_metrics['throughput'], color='green', linewidth=2)
        axes[1, 0].set_title('Throughput per Episode')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Vehicles')
        axes[1, 0].grid(True, alpha=0.3)
    
    # Efficiency metric (throughput / waiting time)
    if 'waiting_times' in env_metrics and 'throughput' in env_metrics:
        waiting_times = np.array(env_metrics['waiting_times'])
        throughput = np.array(env_metrics['throughput'])
        efficiency = np.divide(throughput, waiting_times + 1)  # +1 to avoid division by zero
        
        axes[1, 1].plot(efficiency, color='purple', linewidth=2)
        axes[1, 1].set_title('Traffic Efficiency (Throughput/Waiting Time)')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Efficiency')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Traffic metrics saved to {save_path}")
        plt.close()  # Close plot to avoid display issues
    else:
        plt.show()


def save_training_data(episode_rewards, agent_metrics, env_metrics, save_path):
    """
    Save training data to files
    
    Args:
        episode_rewards (list): List of episode rewards
        agent_metrics (dict): Agent training metrics
        env_metrics (dict): Environment metrics
        save_path (str): Base path for saving files
    """
    os.makedirs(save_path, exist_ok=True)
    
    # Save episode rewards
    rewards_file = os.path.join(save_path, 'episode_rewards.txt')
    with open(rewards_file, 'w') as f:
        for reward in episode_rewards:
            f.write(f"{reward}\n")
    
    # Save agent metrics
    agent_file = os.path.join(save_path, 'agent_metrics.txt')
    with open(agent_file, 'w') as f:
        for key, values in agent_metrics.items():
            f.write(f"{key}: {values}\n")
    
    # Save environment metrics
    env_file = os.path.join(save_path, 'env_metrics.txt')
    with open(env_file, 'w') as f:
        for key, values in env_metrics.items():
            f.write(f"{key}: {values}\n")
    
    print(f"Training data saved to {save_path}")


def analyze_performance(episode_rewards, window_size=100):
    """
    Analyze training performance and return statistics
    
    Args:
        episode_rewards (list): List of episode rewards
        window_size (int): Window size for moving average
        
    Returns:
        dict: Performance statistics
    """
    if not episode_rewards:
        return {}
    
    rewards = np.array(episode_rewards)
    
    # Basic statistics
    stats = {
        'total_episodes': len(rewards),
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'min_reward': np.min(rewards),
        'max_reward': np.max(rewards),
        'median_reward': np.median(rewards)
    }
    
    # Performance improvement
    if len(rewards) >= 2 * window_size:
        early_performance = np.mean(rewards[:window_size])
        late_performance = np.mean(rewards[-window_size:])
        improvement = late_performance - early_performance
        improvement_percent = (improvement / abs(early_performance)) * 100 if early_performance != 0 else 0
        
        stats.update({
            'early_performance': early_performance,
            'late_performance': late_performance,
            'improvement': improvement,
            'improvement_percent': improvement_percent
        })
    
    # Convergence analysis
    if len(rewards) >= window_size:
        moving_avg = []
        for i in range(len(rewards)):
            start_idx = max(0, i - window_size + 1)
            moving_avg.append(np.mean(rewards[start_idx:i+1]))
        
        # Check if performance has stabilized (low variance in recent episodes)
        recent_variance = np.var(moving_avg[-window_size//2:]) if len(moving_avg) >= window_size//2 else np.inf
        stats['recent_variance'] = recent_variance
        stats['converged'] = recent_variance < stats['std_reward'] * 0.1
    
    return stats


def create_performance_report(stats, agent_metrics, env_metrics, save_path=None):
    """
    Create a comprehensive performance report
    
    Args:
        stats (dict): Performance statistics
        agent_metrics (dict): Agent metrics
        env_metrics (dict): Environment metrics
        save_path (str): Path to save the report
    """
    report = []
    report.append("=" * 60)
    report.append("SMART TRAFFIC SIGNAL CONTROL - PERFORMANCE REPORT")
    report.append("=" * 60)
    report.append("")
    
    # Training Statistics
    report.append("TRAINING STATISTICS:")
    report.append("-" * 30)
    if stats:
        report.append(f"Total Episodes: {stats.get('total_episodes', 'N/A')}")
        report.append(f"Mean Reward: {stats.get('mean_reward', 'N/A'):.3f}")
        report.append(f"Std Reward: {stats.get('std_reward', 'N/A'):.3f}")
        report.append(f"Min Reward: {stats.get('min_reward', 'N/A'):.3f}")
        report.append(f"Max Reward: {stats.get('max_reward', 'N/A'):.3f}")
        report.append(f"Median Reward: {stats.get('median_reward', 'N/A'):.3f}")
        
        if 'improvement_percent' in stats:
            report.append(f"Performance Improvement: {stats['improvement_percent']:.2f}%")
        
        if 'converged' in stats:
            convergence_status = "Yes" if stats['converged'] else "No"
            report.append(f"Training Converged: {convergence_status}")
    
    report.append("")
    
    # Agent Metrics
    report.append("AGENT PERFORMANCE:")
    report.append("-" * 30)
    if agent_metrics:
        if 'losses' in agent_metrics and agent_metrics['losses']:
            avg_loss = np.mean(agent_metrics['losses'][-100:])
            report.append(f"Average Loss (last 100 steps): {avg_loss:.6f}")
        
        if 'epsilon_values' in agent_metrics and agent_metrics['epsilon_values']:
            final_epsilon = agent_metrics['epsilon_values'][-1]
            report.append(f"Final Exploration Rate: {final_epsilon:.4f}")
    
    report.append("")
    
    # Environment Metrics
    report.append("TRAFFIC PERFORMANCE:")
    report.append("-" * 30)
    if env_metrics:
        if 'waiting_times' in env_metrics and env_metrics['waiting_times']:
            avg_waiting = np.mean(env_metrics['waiting_times'])
            report.append(f"Average Waiting Time: {avg_waiting:.2f} seconds")
        
        if 'queue_lengths' in env_metrics and env_metrics['queue_lengths']:
            avg_queue = np.mean(env_metrics['queue_lengths'])
            report.append(f"Average Queue Length: {avg_queue:.2f} vehicles")
        
        if 'throughput' in env_metrics and env_metrics['throughput']:
            avg_throughput = np.mean(env_metrics['throughput'])
            report.append(f"Average Throughput: {avg_throughput:.2f} vehicles")
    
    report.append("")
    report.append("=" * 60)
    
    # Print report
    report_text = "\n".join(report)
    print(report_text)
    
    # Save report
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w') as f:
            f.write(report_text)
        print(f"Performance report saved to {save_path}")
    
    return report_text


def load_training_data(data_path):
    """
    Load training data from files
    
    Args:
        data_path (str): Path to directory containing training data
        
    Returns:
        tuple: (episode_rewards, agent_metrics, env_metrics)
    """
    episode_rewards = []
    agent_metrics = {}
    env_metrics = {}
    
    # Load episode rewards
    rewards_file = os.path.join(data_path, 'episode_rewards.txt')
    if os.path.exists(rewards_file):
        with open(rewards_file, 'r') as f:
            episode_rewards = [float(line.strip()) for line in f if line.strip()]
    
    # Load agent metrics
    agent_file = os.path.join(data_path, 'agent_metrics.txt')
    if os.path.exists(agent_file):
        with open(agent_file, 'r') as f:
            for line in f:
                if ':' in line:
                    key, value = line.split(':', 1)
                    try:
                        agent_metrics[key.strip()] = eval(value.strip())
                    except:
                        agent_metrics[key.strip()] = value.strip()
    
    # Load environment metrics
    env_file = os.path.join(data_path, 'env_metrics.txt')
    if os.path.exists(env_file):
        with open(env_file, 'r') as f:
            for line in f:
                if ':' in line:
                    key, value = line.split(':', 1)
                    try:
                        env_metrics[key.strip()] = eval(value.strip())
                    except:
                        env_metrics[key.strip()] = value.strip()
    
    return episode_rewards, agent_metrics, env_metrics


if __name__ == "__main__":
    # Test utility functions with dummy data
    print("Testing utility functions...")
    
    # Generate dummy data
    episode_rewards = [np.random.normal(-100 + i*0.1, 50) for i in range(1000)]
    
    agent_metrics = {
        'losses': [np.random.exponential(0.1) for _ in range(5000)],
        'epsilon_values': [max(0.01, 1.0 - i*0.001) for i in range(1000)]
    }
    
    env_metrics = {
        'waiting_times': [np.random.normal(500, 100) for _ in range(1000)],
        'queue_lengths': [np.random.normal(20, 5) for _ in range(1000)],
        'throughput': [np.random.normal(100, 20) for _ in range(1000)]
    }
    
    # Test plotting functions
    plot_learning_curve(episode_rewards)
    plot_training_metrics({**agent_metrics, 'episode_rewards': episode_rewards})
    plot_traffic_metrics(env_metrics)
    
    # Test analysis
    stats = analyze_performance(episode_rewards)
    print(f"Performance stats: {stats}")
    
    # Test report generation
    create_performance_report(stats, agent_metrics, env_metrics)
    
    print("Utility functions test completed!")