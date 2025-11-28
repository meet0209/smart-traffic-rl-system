# Smart Traffic Signal Control using Deep Q-Network (DQN)

A reinforcement learning project that uses Deep Q-Network (DQN) to optimize traffic signal control at intersections. The system is trained in a realistic traffic simulation environment using SUMO (Simulation of Urban MObility) to learn optimal traffic light control policies that minimize waiting times and reduce congestion.

## 🚦 Project Overview

This project implements an intelligent traffic signal control system that:
- Uses **Deep Q-Network (DQN)** with experience replay for stable learning
- Simulates realistic traffic scenarios using **SUMO traffic simulator**
- Provides a **Gymnasium-compatible environment** for easy integration
- Supports advanced DQN variants (Dueling DQN, Prioritized Experience Replay)
- Includes comprehensive analysis and visualization tools

### Key Features
- 🧠 **Deep Reinforcement Learning**: DQN agent with configurable architecture
- 🚗 **Realistic Traffic Simulation**: Four-way intersection with multiple vehicle types
- 📊 **Comprehensive Monitoring**: Real-time metrics and performance analysis  
- 🔧 **Modular Design**: Easy to extend and customize
- 📈 **Visualization Tools**: Learning curves, traffic metrics, and performance reports

## 🏗️ Project Structure

```
smart_traffic_control/
├── simulation/                    # SUMO simulation files
│   ├── intersection.net.xml       # Network definition (4-way intersection)
│   ├── intersection.rou.xml       # Traffic routes and vehicle flows
│   └── intersection.sumocfg       # SUMO configuration file
├── src/                           # Source code
│   ├── __init__.py               # Package initialization
│   ├── environment.py            # Gymnasium environment interface
│   ├── agent.py                  # DQN agent implementation
│   ├── model.py                  # Neural network architectures
│   ├── replay_buffer.py          # Experience replay buffer
│   ├── utils.py                  # Utility functions and plotting
│   └── config.py                 # Configuration parameters
├── main.py                       # Main training script
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
```

## 🚀 Getting Started

### Prerequisites

1. **Python 3.8+** with pip
2. **SUMO Traffic Simulator**
   - Download from: https://www.eclipse.org/sumo/
   - Follow installation instructions for your OS
   - Ensure `sumo` and `sumo-gui` are in your PATH

### Installation

1. **Clone/Download the project**:
   ```bash
   cd smart_traffic_control
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv traffic_env
   # Windows:
   traffic_env\Scripts\activate
   # Linux/Mac:
   source traffic_env/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify SUMO installation**:
   ```bash
   sumo --version
   ```

### Quick Start

1. **Run the training**:
   ```bash
   python main.py
   ```

2. **Monitor progress**: Training logs will show episode rewards, average performance, and other metrics.

3. **View results**: After training, check the `results/` directory for:
   - Learning curves and performance plots
   - Training data and metrics
   - Performance analysis report

## 🎯 Usage

### Basic Training
```python
from src.environment import TrafficEnv
from src.agent import DQNAgent

# Create environment and agent
env = TrafficEnv()
agent = DQNAgent()

# Training loop
for episode in range(1000):
    state, _ = env.reset()
    total_reward = 0
    
    while True:
        action = agent.select_action(state)
        next_state, reward, done, truncated, _ = env.step(action)
        
        agent.store_experience(state, action, reward, next_state, done)
        
        if agent.replay_buffer.is_ready():
            agent.learn()
        
        state = next_state
        total_reward += reward
        
        if done or truncated:
            break
    
    agent.reset_episode()
```

### Configuration Options

Modify `src/config.py` to customize training:

```python
# Training parameters
NUM_EPISODES = 1000
LEARNING_RATE = 0.0005
BATCH_SIZE = 32

# Network architecture
STATE_DIM = 12      # 12 incoming lanes
ACTION_DIM = 2      # North-South or East-West green
HIDDEN_DIM_1 = 128
HIDDEN_DIM_2 = 128

# Environment settings
USE_GUI = False     # Set to True for visual simulation
SIMULATION_DURATION = 3600  # seconds
```

### Advanced Features

1. **Dueling DQN**:
   ```python
   agent = DQNAgent(use_dueling=True)
   ```

2. **Prioritized Experience Replay**:
   ```python
   agent = DQNAgent(use_prioritized_replay=True)
   ```

3. **Custom reward function** (modify in `environment.py`):
   ```python
   reward = (queue_penalty * QUEUE_WEIGHT + 
             waiting_penalty * WAITING_WEIGHT + 
             throughput_reward * THROUGHPUT_WEIGHT)
   ```

## 📊 Understanding the Results

### Key Metrics

- **Episode Reward**: Total reward per episode (higher is better)
- **Average Queue Length**: Number of waiting vehicles (lower is better)
- **Total Waiting Time**: Cumulative waiting time (lower is better) 
- **Throughput**: Vehicles passing through intersection (higher is better)
- **Training Loss**: Neural network learning progress

### Performance Indicators

- **Learning Curve**: Shows agent improvement over time
- **Traffic Efficiency**: Ratio of throughput to waiting time
- **Convergence**: Stability of recent performance
- **Epsilon Decay**: Exploration vs exploitation balance

## 🔧 Customization

### Adding New Features

1. **New Traffic Scenarios**:
   - Modify `simulation/intersection.rou.xml` for different traffic patterns
   - Adjust vehicle types, flows, and timing

2. **Different Intersection Layouts**:
   - Edit `simulation/intersection.net.xml` 
   - Change number of lanes, intersection geometry

3. **Custom State Representation**:
   - Modify `_get_observation()` in `environment.py`
   - Include additional traffic information

4. **New Reward Functions**:
   - Edit `_calculate_reward()` in `environment.py`
   - Experiment with different optimization objectives

### Hyperparameter Tuning

Key parameters to experiment with:
- **Learning Rate**: Controls how fast the agent learns
- **Network Architecture**: Size and depth of neural network
- **Exploration Strategy**: Epsilon decay schedule
- **Buffer Size**: Amount of experience to store
- **Update Frequency**: How often to update target network

## 🐛 Troubleshooting

### Common Issues

1. **SUMO not found**:
   ```
   Error: Could not find binary 'sumo'
   ```
   **Solution**: Install SUMO and add to PATH

2. **Port already in use**:
   ```
   Error: tcpip::Socket::bind() - Address already in use
   ```
   **Solution**: Wait a moment and retry, or restart your system

3. **Out of memory**:
   ```
   RuntimeError: CUDA out of memory
   ```
   **Solution**: Reduce batch size or disable GPU usage

4. **Import errors**:
   ```
   ModuleNotFoundError: No module named 'traci'
   ```
   **Solution**: Install requirements: `pip install -r requirements.txt`

### Performance Tips

- Start with shorter training episodes for faster iteration
- Use GPU acceleration if available (CUDA)
- Monitor training metrics to detect overfitting
- Experiment with different reward weights
- Save checkpoints regularly during long training runs

## 📈 Expected Results

After successful training, you should see:

- **Decreasing average waiting times** (improved traffic flow)
- **Increasing episode rewards** (better policy performance)  
- **Stable learning curves** (convergent training)
- **Efficient traffic light switching** (adaptive signal control)

Typical performance improvements:
- 20-40% reduction in average waiting time
- 15-30% increase in intersection throughput
- More responsive signal timing to traffic conditions

## 🤝 Contributing

We welcome contributions! Areas for improvement:

- Additional DQN variants (Rainbow DQN, Distributional DQN)
- Multi-intersection scenarios
- Real-world traffic data integration
- Advanced visualization tools
- Performance optimizations

## 📚 References

1. **Deep Q-Networks**: Mnih, V., et al. "Human-level control through deep reinforcement learning." Nature 2015.
2. **SUMO Simulator**: Lopez, P.A., et al. "Microscopic Traffic Simulation using SUMO." ITSC 2018.
3. **Traffic Control RL**: Chu, T., et al. "Multi-Agent Deep Reinforcement Learning for Large-Scale Traffic Signal Control." IEEE TITS 2019.

## 📄 License

This project is for educational and research purposes. Please check individual package licenses for commercial use.

---

## 🎯 Next Steps

After completing basic training:

1. **Analyze Results**: Review performance reports and visualizations
2. **Experiment with Parameters**: Try different network architectures and learning rates
3. **Add Complexity**: Include pedestrian crossings, emergency vehicles
4. **Scale Up**: Multiple intersections, real traffic data
5. **Deploy**: Test in more realistic simulation environments

**Happy Learning!** 🚦🤖

---

*For questions or issues, please check the troubleshooting section or create an issue in the project repository.*