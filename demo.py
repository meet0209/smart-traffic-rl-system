#!/usr/bin/env python3
"""
Live AI Traffic Control Demonstration
Shows how the trained AI makes intelligent traffic decisions
"""

from src.environment import TrafficEnv
from src.agent import DQNAgent
import numpy as np

def main():
    print('🔴 LIVE AI TRAFFIC CONTROL DEMONSTRATION')
    print('=' * 55)
    print()

    # Load the trained AI
    print('Loading trained AI traffic controller...')
    env = TrafficEnv()
    agent = DQNAgent()
    success = agent.load_model('models/best_model.pth')
    
    if not success:
        print('❌ Could not load trained model!')
        return

    print('✅ AI Traffic Controller Loaded (Trained Model)')
    print()

    # Reset environment  
    state, info = env.reset()

    print('📊 CURRENT INTERSECTION STATUS:')
    print('=' * 35)
    print('Queue Lengths by Lane:')
    lane_names = ['N1', 'N2', 'N3', 'E1', 'E2', 'E3', 'S1', 'S2', 'S3', 'W1', 'W2', 'W3']
    for i, lane in enumerate(lane_names):
        queue = state[i] * 50  # Denormalize for display
        bar = '█' * int(queue / 3)  # Visual bar
        print(f'  {lane}: {queue:5.1f} vehicles {bar}')

    print()
    print('🤖 AI MAKING INTELLIGENT DECISIONS:')
    print('=' * 38)

    # Show AI making decisions for 5 steps
    total_reward = 0
    for step in range(5):
        # AI decides what to do
        action = agent.select_action(state, training=False)  # Pure exploitation
        action_name = 'North-South GREEN' if action == 0 else 'East-West GREEN'
        
        # Execute the action
        next_state, reward, done, truncated, info = env.step(action)
        total_reward += reward
        
        # Show what happened
        print(f'Step {step+1}:')
        print(f'  🚦 AI Decision: {action_name}')
        print(f'  💰 Reward: {reward:6.2f} (higher = better traffic flow)')
        print(f'  🚗 Total Queue: {np.sum(next_state) * 50:5.1f} vehicles')
        print(f'  📈 Cumulative Score: {total_reward:6.2f}')
        print()
        
        state = next_state
        
        if done or truncated:
            break

    print('✨ KEY INSIGHTS:')
    print('=' * 16)
    print('• The AI observes all 12 lanes simultaneously')
    print('• It chooses the traffic light phase that maximizes flow')
    print('• Negative rewards mean it\'s minimizing waiting times')
    print('• Higher (less negative) rewards = better traffic management')
    print()
    print('🎯 This AI has learned to optimize traffic flow through experience!')
    
    env.close()

if __name__ == "__main__":
    main()