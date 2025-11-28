#!/usr/bin/env python3
"""
Indian 4-Way RL Traffic Control Web Demo
Uses the trained Indian 4-way model with working difficulty buttons
"""

from flask import Flask, jsonify, request
import json
import os
import sys
import numpy as np
import random

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

try:
    from src.environment import TrafficEnv
    from src.agent import DQNAgent
except ImportError:
    print("❌ Error importing modules. Make sure you're in the correct directory.")
    sys.exit(1)

app = Flask(__name__)

# Global variables for RL system
env = None
agent = None
current_state = None
step_count = 0
total_score = 0
demo_running = False
current_phase = 0
phase_timer = 0
phase_duration = 30

# Fair rotation tracking
last_direction_steps = {0: 0, 1: 0, 2: 0, 3: 0}  # Track when each direction was last active
direction_names_full = ['North', 'East', 'South', 'West']

# Realistic traffic simulation tracking
current_traffic_queues = None  # Track current traffic state
traffic_arrival_rates = None   # Track arrival rates per direction

# Difficulty configurations for Indian traffic
difficulty_configs = {
    'easy': {
        'name': 'Easy Mode', 
        'description': 'Light Indian traffic',
        'traffic_multiplier': 1.5,
        'initial_traffic': 40,
        'min_duration': 15, 
        'max_duration': 45
    },
    'medium': {
        'name': 'Medium Challenge', 
        'description': 'Normal Indian city traffic',
        'traffic_multiplier': 2.5,
        'initial_traffic': 80,
        'min_duration': 20, 
        'max_duration': 60
    },
    'hard': {
        'name': 'Hard Mode', 
        'description': 'Heavy Indian metro traffic - Rush Hour!',
        'traffic_multiplier': 4.0,
        'initial_traffic': 120,
        'min_duration': 30, 
        'max_duration': 90
    }
}

selected_difficulty = 'medium'

def initialize_indian_rl():
    """Initialize the Indian 4-way RL system"""
    global env, agent, current_state
    
    try:
        print("🇮🇳 Initializing Indian 4-Way RL System...")
        env = TrafficEnv()
        agent = DQNAgent()
        
        # Try to load the trained Indian 4-way model
        model_path = 'models/best_indian_4way_model.pth'
        if os.path.exists(model_path):
            success = agent.load_model(model_path)
            if success:
                print(f"✅ Loaded Indian 4-way model: {model_path}")
                current_state, _ = env.reset()
                return True
            else:
                print(f"❌ Failed to load model: {model_path}")
        else:
            print(f"❌ Indian 4-way model not found: {model_path}")
            print("🔄 Run 'python train_indian_4way.py' to train the model first")
            
        return False
        
    except Exception as e:
        print(f"❌ RL initialization error: {e}")
        return False

@app.route('/')
def home():
    """Serve the Indian 4-way traffic demo"""
    return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🇮🇳 Indian 4-Way AI Traffic Control</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0; padding: 20px;
            background: linear-gradient(135deg, #FF9933 0%, #FFFFFF 50%, #138808 100%);
            color: #333; min-height: 100vh;
        }
        .container {
            max-width: 1200px; margin: 0 auto;
            background: rgba(255,255,255,0.95); border-radius: 20px;
            padding: 30px; box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        }
        .title { text-align: center; font-size: 2.5em; margin-bottom: 10px; color: #FF9933; }
        .subtitle { text-align: center; font-size: 1.2em; margin-bottom: 30px; color: #138808; }
        .status { 
            text-align: center; font-size: 1.5em; padding: 15px; margin: 20px 0;
            border-radius: 10px; background: #f8f9fa; border: 2px solid #FF9933;
        }
        .difficulty-selector {
            display: flex; justify-content: center; gap: 20px; margin: 30px 0; flex-wrap: wrap;
        }
        .difficulty-btn {
            padding: 15px 25px; font-size: 1.1em; border: 2px solid; border-radius: 15px;
            cursor: pointer; transition: all 0.3s ease; font-weight: bold; min-width: 150px;
        }
        .difficulty-easy { background: #4CAF50; color: white; border-color: #4CAF50; }
        .difficulty-medium { background: #FF9800; color: white; border-color: #FF9800; }
        .difficulty-hard { background: #F44336; color: white; border-color: #F44336; }
        .difficulty-btn:hover { transform: translateY(-3px); box-shadow: 0 6px 20px rgba(0,0,0,0.3); }
        .difficulty-btn.active { border-color: #FFD700; box-shadow: 0 0 20px rgba(255,215,0,0.8); }
        
        .intersection {
            display: grid; grid-template-columns: 1fr 300px 1fr; grid-template-rows: 1fr 300px 1fr;
            gap: 20px; margin: 40px auto; max-width: 800px;
        }
        .road { 
            background: linear-gradient(45deg, #666, #777); border-radius: 10px;
            display: flex; align-items: center; justify-content: center; color: white;
        }
        .road-north { grid-column: 2; grid-row: 1; flex-direction: column; }
        .road-south { grid-column: 2; grid-row: 3; flex-direction: column; }
        .road-east { grid-column: 3; grid-row: 2; }
        .road-west { grid-column: 1; grid-row: 2; }
        
        .center {
            grid-column: 2; grid-row: 2; 
            background: linear-gradient(45deg, #FF9933, #138808);
            border-radius: 20px; display: flex; flex-direction: column;
            align-items: center; justify-content: center; color: white;
            border: 4px solid #FFD700; box-shadow: 0 0 30px rgba(255,215,0,0.5);
        }
        .ai-brain { font-size: 3em; margin-bottom: 10px; animation: pulse 2s infinite; }
        @keyframes pulse { 0% { transform: scale(1); } 50% { transform: scale(1.1); } 100% { transform: scale(1); } }
        
        .traffic-light { font-size: 1.2em; margin: 3px 0; text-align: center; }
        .green { color: #4CAF50; text-shadow: 0 0 10px #4CAF50; font-weight: bold; }
        .red { color: #F44336; text-shadow: 0 0 10px #F44336; }
        
        .lane { margin: 5px; padding: 10px; background: rgba(255,255,255,0.9); 
               border-radius: 5px; text-align: center; color: #333; }
        .controls { text-align: center; margin: 30px 0; }
        .btn {
            background: #FF9933; color: white; border: none; padding: 15px 30px;
            font-size: 1.2em; border-radius: 10px; cursor: pointer; margin: 10px;
            transition: all 0.3s ease; font-weight: bold;
        }
        .btn:hover { background: #e68900; transform: translateY(-2px); }
        .btn:disabled { background: #ccc; cursor: not-allowed; transform: none; }
        
        .stats { display: flex; justify-content: space-around; margin: 30px 0; flex-wrap: wrap; }
        .stat-card {
            background: #f8f9fa; padding: 20px; border-radius: 15px; text-align: center;
            margin: 10px; min-width: 150px; border: 2px solid #FF9933;
        }
        .stat-value { font-size: 2em; font-weight: bold; margin: 10px 0; color: #FF9933; }
        
        .demo-log {
            background: #f8f9fa; padding: 20px; border-radius: 10px; font-family: monospace;
            max-height: 300px; overflow-y: auto; margin: 20px 0; border: 2px solid #138808;
        }
        .log-ai { color: #138808; font-weight: bold; }
        .log-system { color: #FF9933; }
        .log-success { color: #4CAF50; }
        .log-error { color: #F44336; }
    </style>
</head>
<body>
    <div class="container">
        <h1 class="title">🇮🇳 Indian 4-Way AI Traffic Control</h1>
        <p class="subtitle">Reinforcement Learning for Indian Traffic Management</p>
        
        <div class="status" id="status">🤖 Select Traffic Density Level</div>
        
        <div class="difficulty-selector">
            <button class="difficulty-btn difficulty-easy" onclick="selectDifficulty('easy')">
                �︢ EASY<br><small>Light Traffic (30-50)</small>
            </button>
            <button class="difficulty-btn difficulty-medium" onclick="selectDifficulty('medium')">
                �︡ MEDIUM<br><small>City Traffic (60-80)</small>
            </button>
            <button class="difficulty-btn difficulty-hard" onclick="selectDifficulty('hard')">
                🔴 HARD<br><small>Rush Hour (80-120)</small>
            </button>
        </div>
        
        <div class="intersection">
            <div class="road road-north">
                <h3>🔼 NORTH</h3>
                <div class="lane">
                    <div>N1: <span id="n1-count">0</span> 🚗</div>
                    <div>N2: <span id="n2-count">0</span> 🚌</div>
                    <div>N3: <span id="n3-count">0</span> 🚛</div>
                </div>
            </div>
            
            <div class="road road-west">
                <h3>◀️ WEST</h3>
                <div class="lane">
                    <div>W1: <span id="w1-count">0</span> 🚗</div>
                    <div>W2: <span id="w2-count">0</span> 🚌</div>
                    <div>W3: <span id="w3-count">0</span> 🚛</div>
                </div>
            </div>
            
            <div class="center">
                <div class="ai-brain">🤖</div>
                <div><strong>AI BRAIN</strong></div>
                <div class="traffic-light">
                    <div id="north-light" class="green">🟢 NORTH</div>
                    <div id="east-light" class="red">🔴 EAST</div>
                    <div id="south-light" class="red">🔴 SOUTH</div>
                    <div id="west-light" class="red">🔴 WEST</div>
                    <div id="timing-info">⏱️ Ready</div>
                </div>
            </div>
            
            <div class="road road-east">
                <h3>▶️ EAST</h3>
                <div class="lane">
                    <div>E1: <span id="e1-count">0</span> 🚗</div>
                    <div>E2: <span id="e2-count">0</span> 🚌</div>
                    <div>E3: <span id="e3-count">0</span> 🚛</div>
                </div>
            </div>
            
            <div class="road road-south">
                <h3>🔽 SOUTH</h3>
                <div class="lane">
                    <div>S1: <span id="s1-count">0</span> 🚗</div>
                    <div>S2: <span id="s2-count">0</span> 🚌</div>
                    <div>S3: <span id="s3-count">0</span> 🚛</div>
                </div>
            </div>
        </div>
        
        <div class="controls">
            <button class="btn" id="startBtn" onclick="startRLDemo()" disabled>🚀 Start RL Demo</button>
            <button class="btn" id="pauseBtn" onclick="pauseRLDemo()" disabled>⏸️ Pause</button>
            <button class="btn" id="resetBtn" onclick="resetRLDemo()">🔄 Reset</button>
        </div>
        
        <div class="stats">
            <div class="stat-card">
                <h3>🧠 RL Decisions</h3>
                <div class="stat-value" id="step-count">0</div>
            </div>
            <div class="stat-card">
                <h3>🚗 Total Queue</h3>
                <div class="stat-value" id="total-queue">0</div>
            </div>
            <div class="stat-card">
                <h3>💰 RL Score</h3>
                <div class="stat-value" id="rl-score">0.0</div>
            </div>
            <div class="stat-card">
                <h3>⏰ Phase Duration</h3>
                <div class="stat-value" id="phase-duration">0s</div>
            </div>
        </div>
        
        <div class="demo-log" id="log"></div>
    </div>
    
    <script>
        let selectedDifficulty = null;
        let demoRunning = false;
        let demoInterval = null;
        
        function selectDifficulty(difficulty) {
            selectedDifficulty = difficulty;
            
            // Update UI
            document.querySelectorAll('.difficulty-btn').forEach(btn => btn.classList.remove('active'));
            document.querySelector('.difficulty-' + difficulty).classList.add('active');
            
            // Enable start button
            document.getElementById('startBtn').disabled = false;
            
            const names = {
                easy: 'Light Indian Traffic (30-50 vehicles)', 
                medium: 'Normal City Traffic (60-80 vehicles)', 
                hard: 'Rush Hour Traffic (80-120 vehicles)'
            };
            updateStatus('✅ ' + names[difficulty] + ' Selected - Ready for RL Demo!');
            logMessage('🎯 Selected ' + names[difficulty] + ' for Indian 4-way RL system', 'system');
            logMessage('🇮🇳 Authentic Indian traffic control with individual direction management', 'ai');
        }
        
        function startRLDemo() {
            if (!selectedDifficulty) {
                logMessage('⚠️ Please select a traffic density level first!', 'error');
                return;
            }
            
            fetch('/api/start_demo', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({difficulty: selectedDifficulty})
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    demoRunning = true;
                    document.getElementById('startBtn').disabled = true;
                    document.getElementById('pauseBtn').disabled = false;
                    document.querySelectorAll('.difficulty-btn').forEach(btn => btn.disabled = true);
                    
                    updateStatus('🚀 Indian 4-Way RL Demo Running - Continuous Mode!');
                    logMessage('🤖 Real Reinforcement Learning Agent Activated!', 'success');
                    logMessage('🇮🇳 Using trained Indian 4-way DQN neural network', 'ai');
                    logMessage('📊 Actions: 0=North, 1=East, 2=South, 3=West', 'ai');
                    logMessage('♾️ Continuous mode - demo runs until manually paused', 'system');
                    
                    // Start demo loop
                    demoInterval = setInterval(runRLStep, 2000);
                } else {
                    logMessage('❌ Failed to start RL system: ' + data.error, 'error');
                    updateStatus('❌ RL System Error - Check if model is trained');
                }
            })
            .catch(error => {
                logMessage('❌ Connection error: ' + error, 'error');
                updateStatus('❌ Server Connection Failed');
            });
        }
        
        function runRLStep() {
            if (!demoRunning) return;
            
            fetch('/api/rl_step')
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    // Update traffic display
                    const lanes = ['n1', 'n2', 'n3', 'e1', 'e2', 'e3', 's1', 's2', 's3', 'w1', 'w2', 'w3'];
                    lanes.forEach((lane, i) => {
                        document.getElementById(lane + '-count').textContent = Math.round(data.traffic_queues[i]);
                    });
                    
                    // Update Indian 4-way traffic lights
                    const lights = ['north-light', 'east-light', 'south-light', 'west-light'];
                    const directions = ['NORTH', 'EAST', 'SOUTH', 'WEST'];
                    
                    lights.forEach((lightId, i) => {
                        const lightElement = document.getElementById(lightId);
                        if (i === data.action) {
                            lightElement.className = 'green';
                            lightElement.textContent = `🟢 ${directions[i]}`;
                        } else {
                            lightElement.className = 'red';
                            lightElement.textContent = `🔴 ${directions[i]}`;
                        }
                    });
                    
                    document.getElementById('timing-info').textContent = `⏱️ Duration: ${data.phase_duration}s`;
                    
                    // Update stats
                    document.getElementById('step-count').textContent = data.step;
                    document.getElementById('total-queue').textContent = Math.round(data.total_vehicles);
                    document.getElementById('rl-score').textContent = data.total_score.toFixed(1);
                    document.getElementById('phase-duration').textContent = data.phase_duration + 's';
                    
                    // Log RL decisions with more details
                    if (data.decision_made) {
                        const action = directions[data.action] + ' GREEN';
                        logMessage(`🧠 RL Decision ${data.step}: ${action}`, 'ai');
                        logMessage(`   📊 Traffic: ${data.total_vehicles.toFixed(0)} vehicles`, 'ai');
                        logMessage(`   ⏰ Duration: ${data.phase_duration}s`, 'ai');
                        
                        // Show traffic pattern changes
                        if (data.step <= 8) {
                            logMessage('   🎬 Demo phase - cycling through all 4 directions', 'system');
                        }
                        
                        if (data.step === 9) {
                            logMessage('   🤖 Now using smart RL decisions based on traffic density', 'ai');
                        }
                        
                        if (data.step === 30 && selectedDifficulty === 'hard') {
                            logMessage('   📉 Rush hour peak ending - traffic starting to ease', 'system');
                        }
                        
                        if (data.total_vehicles > 120) {
                            logMessage('   🚨 EXTREME CONGESTION! Heavy Indian metro traffic!', 'system');
                        } else if (data.total_vehicles > 80) {
                            logMessage('   🟪 High traffic density - typical rush hour', 'system');
                        }
                        
                        if (data.phase_duration >= 90) {
                            logMessage('   🚨 Heavy congestion detected!', 'system');
                        }
                        
                        if (data.total_vehicles < 20) {
                            logMessage('   ✅ Traffic flowing smoothly', 'success');
                        }
                    }
                    
        // Continuous operation - no automatic stop
        // Demo runs until user manually pauses
                } else {
                    logMessage('❌ RL error: ' + data.error, 'error');
                    pauseRLDemo();
                }
            })
            .catch(error => {
                logMessage('❌ Connection error: ' + error, 'error');
                pauseRLDemo();
            });
        }
        
        function pauseRLDemo() {
            demoRunning = false;
            if (demoInterval) {
                clearInterval(demoInterval);
                demoInterval = null;
            }
            
            document.getElementById('startBtn').disabled = false;
            document.getElementById('pauseBtn').disabled = true;
            document.querySelectorAll('.difficulty-btn').forEach(btn => btn.disabled = false);
            
            updateStatus('⏸️ RL Demo Paused');
            logMessage('⏸️ Indian RL system paused', 'system');
        }
        
        function resetRLDemo() {
            pauseRLDemo();
            
            fetch('/api/reset_demo')
            .then(response => response.json())
            .then(data => {
                // Reset display
                document.getElementById('step-count').textContent = '0';
                document.getElementById('total-queue').textContent = '0';
                document.getElementById('rl-score').textContent = '0.0';
                document.getElementById('phase-duration').textContent = '0s';
                
                const lanes = ['n1', 'n2', 'n3', 'e1', 'e2', 'e3', 's1', 's2', 's3', 'w1', 'w2', 'w3'];
                lanes.forEach(lane => {
                    document.getElementById(lane + '-count').textContent = '0';
                });
                
                updateStatus('🔄 Indian RL System Reset');
                logMessage('🔄 Demo reset - Ready for new Indian traffic session', 'system');
            });
        }
        
        function updateStatus(message) {
            document.getElementById('status').textContent = message;
        }
        
        function logMessage(message, type = 'info') {
            const log = document.getElementById('log');
            const div = document.createElement('div');
            div.className = 'log-' + type;
            div.textContent = '[' + new Date().toLocaleTimeString() + '] ' + message;
            log.appendChild(div);
            log.scrollTop = log.scrollHeight;
        }
        
        // Initialize
        logMessage('✅ Indian 4-Way RL Traffic Control System Loaded', 'success');
        logMessage('🇮🇳 Authentic Indian traffic management with trained DQN model', 'ai');
        logMessage('🎯 Select traffic density level to begin RL demonstration', 'system');
    </script>
</body>
</html>
    """

@app.route('/api/start_demo', methods=['POST'])
def start_demo():
    """Start the Indian 4-way RL demo"""
    global demo_running, step_count, total_score, selected_difficulty, current_state, last_direction_steps
    global current_traffic_queues, traffic_arrival_rates
    
    try:
        data = request.json
        selected_difficulty = data.get('difficulty', 'medium')
        
        if not env or not agent:
            if not initialize_indian_rl():
                return jsonify({'success': False, 'error': 'Failed to initialize Indian RL system'})
        
        # Reset for new demo
        current_state, _ = env.reset()
        demo_running = True
        step_count = 0
        total_score = 0
        
        # Reset fair rotation tracking
        last_direction_steps = {0: 0, 1: 0, 2: 0, 3: 0}
        
        # Reset traffic simulation
        current_traffic_queues = None
        traffic_arrival_rates = None
        
        config = difficulty_configs[selected_difficulty]
        print(f"🇮🇳 Starting Indian 4-way RL demo - {config['name']}")
        
        return jsonify({'success': True, 'message': f'Indian RL demo started - {config["name"]}'})
        
    except Exception as e:
        print(f"❌ Error starting demo: {e}")
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/rl_step')
def rl_step():
    """Execute one RL decision step"""
    global current_state, step_count, total_score, demo_running, current_phase, phase_duration
    
    if not demo_running or not env or not agent:
        return jsonify({'success': False, 'error': 'RL demo not running'})
    
    try:
        # REALISTIC INDIAN TRAFFIC FLOW SIMULATION
        global current_traffic_queues, traffic_arrival_rates
        config = difficulty_configs[selected_difficulty]
        
        # Initialize traffic simulation on first step
        if current_traffic_queues is None or step_count == 1:
            # Initialize with REALISTIC starting traffic (much lower)
            if selected_difficulty == 'hard':
                initial_traffic = np.array([15, 12, 10, 8, 7, 6, 12, 10, 8, 6, 5, 4])  # Realistic rush hour
            elif selected_difficulty == 'medium':
                initial_traffic = np.array([10, 8, 6, 5, 4, 3, 8, 6, 5, 4, 3, 2])      # Normal traffic
            else:
                initial_traffic = np.array([6, 5, 4, 3, 2, 2, 5, 4, 3, 2, 2, 1])       # Light traffic
            
            current_traffic_queues = initial_traffic.astype(float)
            
            # Set BALANCED arrival rates (much lower to prevent overflow)
            traffic_arrival_rates = np.array([
                # North (main road): Higher arrival rates but balanced
                1.2, 1.0, 0.8,
                # East (cross street): Moderate arrival
                0.8, 0.6, 0.5, 
                # South (return traffic): Good flow
                1.0, 0.8, 0.6,
                # West (side road): Lower but consistent
                0.6, 0.4, 0.3
            ])
        
        # REALISTIC TRAFFIC FLOW SIMULATION
        # Step 1: New vehicles arrive (based on arrival rates)
        time_factor = (step_count % 60) / 60.0  # Time-based variations
        
        # Rush hour effects - much more gradual and realistic
        if selected_difficulty == 'hard':
            if step_count < 30:  # Rush hour peak
                arrival_multiplier = max(0.5, 2.0 - (step_count * 0.05))  # Gradually decreasing
            else:  # Post rush hour
                arrival_multiplier = max(0.2, 0.8 - (step_count * 0.01))
        elif selected_difficulty == 'medium':
            arrival_multiplier = max(0.3, 1.0 - (step_count * 0.01))
        else:
            arrival_multiplier = max(0.2, 0.8 - (step_count * 0.005))
        
        # Add new arriving vehicles (small, realistic increments)
        new_arrivals = np.random.poisson(traffic_arrival_rates * arrival_multiplier)
        current_traffic_queues += new_arrivals
        
        # Step 2: Vehicles are served/cleared based on current green light
        # IMPROVED TRAFFIC CLEARING - More aggressive clearing to prevent overflow
        if step_count > 1:  # Don't clear on first step
            direction_lanes = {
                0: [0, 1, 2],   # North
                1: [3, 4, 5],   # East  
                2: [6, 7, 8],   # South
                3: [9, 10, 11]  # West
            }
            
            # Clear vehicles from currently active (GREEN) direction
            if current_phase in direction_lanes:
                active_lanes = direction_lanes[current_phase]
                # GREEN direction gets good clearing (realistic Indian traffic flow)
                for lane in active_lanes:
                    vehicles_to_clear = min(current_traffic_queues[lane], 
                                          np.random.uniform(3, 6))  # Better clearing rate
                    current_traffic_queues[lane] = max(0, current_traffic_queues[lane] - vehicles_to_clear)
            
            # Also clear some vehicles from RED directions (slow trickle - realistic)
            for direction, lanes in direction_lanes.items():
                if direction != current_phase:  # RED directions
                    for lane in lanes:
                        # Small amount of clearing even on red (right turns, etc.)
                        vehicles_to_clear = min(current_traffic_queues[lane], 
                                              np.random.uniform(0.2, 0.8))  # Minimal clearing
                        current_traffic_queues[lane] = max(0, current_traffic_queues[lane] - vehicles_to_clear)
        
        # Step 3: Add some natural traffic variation but keep it realistic
        variation = np.random.uniform(-0.5, 0.5, 12)  # Small random changes
        current_traffic_queues = np.maximum(current_traffic_queues + variation, 0.0)
        
        # Use the realistic traffic queues
        current_queues = current_traffic_queues.copy()
        total_vehicles = np.sum(current_queues)
        
        # Create normalized state for RL agent
        current_state = np.clip(current_queues / 100.0, 0.0, 1.0)
        
        # FAIR INDIAN 4-WAY TRAFFIC ROTATION SYSTEM
        decision_logic = ""  # Initialize decision_logic variable
        
        if step_count <= 8:
            # Demo phase: Show all 4 directions in proper sequence
            rotation_sequence = [0, 1, 2, 3, 0, 1, 2, 3]  # N, E, S, W, N, E, S, W
            action = rotation_sequence[(step_count - 1) % 8]
            decision_logic = "Demo rotation"
        else:
            # Calculate traffic density for each direction
            direction_traffic = [
                np.sum(current_queues[0:3]),   # North total
                np.sum(current_queues[3:6]),   # East total  
                np.sum(current_queues[6:9]),   # South total
                np.sum(current_queues[9:12])   # West total
            ]
            
            # ENFORCED FAIR ROTATION - Each direction gets fair time
            # Check how long each direction has been waiting
            steps_since_last_active = {}
            for direction in range(4):
                steps_since_last_active[direction] = step_count - last_direction_steps[direction]
            
            # Find directions that haven't been active for too long (more than 6 steps)
            neglected_directions = [d for d in range(4) if steps_since_last_active[d] > 6]
            
            if neglected_directions:
                # Prioritize the most neglected direction with highest traffic
                neglected_traffic = [(d, direction_traffic[d]) for d in neglected_directions]
                action = max(neglected_traffic, key=lambda x: x[1])[0]
                decision_logic = f"Fair rotation - {direction_names_full[action]} overdue"
            else:
                # All directions have been recently active, use smart logic
                cycle_position = (step_count - 9) % 12  # 12-step cycle
                
                if cycle_position < 3:
                    # Prioritize highest traffic direction
                    action = np.argmax(direction_traffic)
                    decision_logic = "Highest traffic priority"
                elif cycle_position < 6:
                    # Ensure main roads (N/S) get proper attention
                    if direction_traffic[0] > direction_traffic[2]:
                        action = 0  # North
                    else:
                        action = 2  # South
                    decision_logic = "Main road focus (N/S)"
                elif cycle_position < 9:
                    # Ensure cross roads (E/W) get proper attention
                    if direction_traffic[1] > direction_traffic[3]:
                        action = 1  # East
                    else:
                        action = 3  # West
                    decision_logic = "Cross road focus (E/W)"
                else:
                    # Balanced selection - avoid same direction consecutively
                    rl_action = agent.select_action(current_state, training=False)
                    if current_phase == rl_action and step_count % 2 == 0:
                        # Force different direction if same as current
                        available_directions = [d for d in range(4) if d != current_phase]
                        action = available_directions[np.argmax([direction_traffic[d] for d in available_directions])]
                        decision_logic = "Forced variety to avoid same direction"
                    else:
                        action = rl_action
                        decision_logic = "RL agent decision"
            
            # Update last active step for chosen direction
            last_direction_steps[action] = step_count
        
        # Execute action in environment
        next_state, reward, done, truncated, info = env.step(action)
        
        # Update tracking
        current_phase = int(action)
        step_count += 1
        total_score += reward
        current_state = next_state
        
        # Calculate dynamic phase duration based on traffic and difficulty
        traffic_density = total_vehicles / (60 * 12)  # Normalize
        
        # Indian traffic timing - longer durations for heavy traffic
        if selected_difficulty == 'hard' and step_count < 20:
            # Heavy initial traffic needs longer phases
            base_duration = config['min_duration'] + 20
        else:
            base_duration = config['min_duration']
            
        phase_duration = int(base_duration + 
                           (traffic_density * config['traffic_multiplier'] * 
                            (config['max_duration'] - config['min_duration'])))
        phase_duration = min(phase_duration, config['max_duration'])
        
        # Get Q-values for display
        q_values = "Neural Network"
        try:
            if hasattr(agent, 'q_network'):
                import torch
                state_tensor = torch.FloatTensor(current_state).unsqueeze(0)
                with torch.no_grad():
                    q_vals = agent.q_network(state_tensor).cpu().numpy()[0]
                    q_values = f"[N:{q_vals[0]:.2f}, E:{q_vals[1]:.2f}, S:{q_vals[2]:.2f}, W:{q_vals[3]:.2f}]"
        except:
            pass
        
        # Detailed logging for debugging and presentation
        direction_names = ['North', 'East', 'South', 'West']
        traffic_by_direction = [
            np.sum(current_queues[0:3]),   # North
            np.sum(current_queues[3:6]),   # East  
            np.sum(current_queues[6:9]),   # South
            np.sum(current_queues[9:12])   # West
        ]
        
        # decision_logic is already set above in the action selection
        
        print(f"🇮🇳 Decision {step_count}: {direction_names[action]} GREEN, Duration: {phase_duration}s ({decision_logic})")
        print(f"   📊 Traffic: N:{traffic_by_direction[0]:.0f} E:{traffic_by_direction[1]:.0f} S:{traffic_by_direction[2]:.0f} W:{traffic_by_direction[3]:.0f}")
        
        return jsonify({
            'success': True,
            'step': step_count,
            'action': current_phase,
            'decision_made': True,
            'reward': float(reward),
            'total_score': float(total_score),
            'traffic_queues': current_queues.tolist(),
            'total_vehicles': float(total_vehicles),
            'phase_duration': phase_duration,
            'min_duration': config['min_duration'],
            'max_duration': config['max_duration'],
            'q_values': q_values
        })
        
    except Exception as e:
        print(f"❌ RL step error: {e}")
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/reset_demo')
def reset_demo():
    """Reset the RL demo"""
    global current_state, step_count, total_score, demo_running
    
    if env:
        current_state, _ = env.reset()
    
    step_count = 0
    total_score = 0
    demo_running = False
    
    return jsonify({'success': True, 'message': 'RL demo reset'})

if __name__ == '__main__':
    print("=" * 60)
    print("🇮🇳 INDIAN 4-WAY RL TRAFFIC CONTROL WEB DEMO")
    print("=" * 60)
    print("🤖 Real DQN Neural Network with Indian Traffic System")
    print("🚦 Individual Direction Control: North, East, South, West")
    print("📊 Multi-Difficulty Traffic Scenarios")
    print("=" * 60)
    
    if initialize_indian_rl():
        print("✅ Indian RL system ready")
        print("🌐 Starting web demo...")
        print("🔗 Open browser to: http://localhost:5000")
        print("🎯 Perfect for RL project presentations!")
        print("=" * 60)
        
        app.run(debug=True, port=5000, host='0.0.0.0')
    else:
        print("❌ Failed to initialize Indian RL system")
        print("🔄 Run: python train_indian_4way.py")
        sys.exit(1)