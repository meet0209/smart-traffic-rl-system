#!/usr/bin/env python3
"""
Traffic Analytics Dashboard
Professional dashboard for monitoring and analyzing traffic patterns and system performance
"""

from flask import Flask, jsonify, render_template_string
import json
import os
import sys
import numpy as np
import time
from datetime import datetime, timedelta
from collections import deque

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

try:
    from src.environment import TrafficEnv
    from src.agent import DQNAgent
except ImportError:
    print("❌ Error importing modules. Make sure you're in the correct directory.")
    sys.exit(1)

app = Flask(__name__)

# Global variables for dashboard data
traffic_history = deque(maxlen=100)  # Store last 100 data points
performance_metrics = {
    'total_decisions': 0,
    'avg_wait_time': 0,
    'vehicles_processed': 0,
    'efficiency_score': 0,
    'session_start': datetime.now()
}

# Real-time simulation data
current_metrics = {
    'north_queue': 0, 'east_queue': 0, 'south_queue': 0, 'west_queue': 0,
    'active_direction': 'North', 'phase_duration': 0, 'total_vehicles': 0,
    'decisions_made': 0, 'avg_efficiency': 0
}

@app.route('/')
def dashboard():
    """Serve the traffic analytics dashboard"""
    return render_template_string(DASHBOARD_HTML)

@app.route('/api/traffic_data')
def get_traffic_data():
    """Get current traffic data for real-time updates"""
    # Simulate realistic traffic data (replace with actual data from your RL system)
    timestamp = datetime.now()
    
    # Generate realistic traffic patterns
    time_factor = (time.time() % 300) / 300  # 5-minute cycle
    base_traffic = {
        'north': 20 + 15 * np.sin(time_factor * 2 * np.pi),
        'east': 15 + 10 * np.cos(time_factor * 2 * np.pi),
        'south': 18 + 12 * np.sin(time_factor * np.pi),
        'west': 12 + 8 * np.cos(time_factor * 3 * np.pi)
    }
    
    # Add some randomness
    for direction in base_traffic:
        base_traffic[direction] += np.random.uniform(-3, 3)
        base_traffic[direction] = max(0, base_traffic[direction])
    
    total_vehicles = sum(base_traffic.values())
    
    # Calculate performance metrics
    efficiency = min(100, max(0, 100 - (total_vehicles - 40) * 2))
    avg_wait = total_vehicles * 0.5  # Simplified calculation
    
    # Store historical data
    data_point = {
        'timestamp': timestamp.isoformat(),
        'traffic': base_traffic,
        'total': total_vehicles,
        'efficiency': efficiency,
        'wait_time': avg_wait
    }
    traffic_history.append(data_point)
    
    # Update current metrics
    current_metrics.update({
        'north_queue': int(base_traffic['north']),
        'east_queue': int(base_traffic['east']),
        'south_queue': int(base_traffic['south']),
        'west_queue': int(base_traffic['west']),
        'total_vehicles': int(total_vehicles),
        'efficiency': round(efficiency, 1),
        'avg_wait_time': round(avg_wait, 1)
    })
    
    return jsonify(current_metrics)

@app.route('/api/historical_data')
def get_historical_data():
    """Get historical traffic data for charts"""
    return jsonify(list(traffic_history))

@app.route('/api/performance_summary')
def get_performance_summary():
    """Get system performance summary"""
    if traffic_history:
        recent_data = list(traffic_history)[-20:]  # Last 20 data points
        
        avg_efficiency = np.mean([d['efficiency'] for d in recent_data])
        avg_vehicles = np.mean([d['total'] for d in recent_data])
        avg_wait = np.mean([d['wait_time'] for d in recent_data])
        
        # Calculate trends
        if len(recent_data) >= 10:
            recent_eff = np.mean([d['efficiency'] for d in recent_data[-5:]])
            earlier_eff = np.mean([d['efficiency'] for d in recent_data[-10:-5]])
            efficiency_trend = 'up' if recent_eff > earlier_eff else 'down'
        else:
            efficiency_trend = 'stable'
        
        session_duration = (datetime.now() - performance_metrics['session_start']).total_seconds() / 60
        
        return jsonify({
            'avg_efficiency': round(avg_efficiency, 1),
            'avg_vehicles': round(avg_vehicles, 1),
            'avg_wait_time': round(avg_wait, 1),
            'efficiency_trend': efficiency_trend,
            'session_duration': round(session_duration, 1),
            'total_decisions': performance_metrics['total_decisions'],
            'status': 'optimal' if avg_efficiency > 80 else 'normal' if avg_efficiency > 60 else 'congested'
        })
    
    return jsonify({'status': 'no_data'})

# HTML Template for the dashboard
DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🚦 Traffic Analytics Dashboard</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', system-ui, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: #333; min-height: 100vh; padding: 20px;
            overflow-x: hidden; /* Prevent horizontal scroll */
            max-width: 100vw; /* Constrain width */
        }
        
        .dashboard-header {
            text-align: center; margin-bottom: 30px; color: white;
        }
        .dashboard-title { font-size: 2.5em; margin-bottom: 10px; }
        .dashboard-subtitle { font-size: 1.2em; opacity: 0.9; }
        
        .metrics-grid {
            display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px; margin-bottom: 30px;
            max-width: 100%; /* Prevent overflow */
        }
        
        .metric-card {
            background: white; border-radius: 15px; padding: 25px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.1); text-align: center;
            transition: transform 0.3s ease;
            min-height: 180px; max-height: 220px; /* Fixed height */
            display: flex; flex-direction: column; justify-content: space-between;
        }
        .metric-card:hover { transform: translateY(-5px); }
        
        .metric-value {
            font-size: 2.5em; font-weight: bold; margin: 10px 0;
            color: #667eea;
            min-height: 60px; /* Prevent growing */
            display: flex; align-items: center; justify-content: center;
        }
        
        .metric-label { font-size: 1.1em; color: #666; margin-bottom: 5px; }
        .metric-trend { font-size: 0.9em; margin-top: 5px; }
        .trend-up { color: #4CAF50; }
        .trend-down { color: #f44336; }
        .trend-stable { color: #FF9800; }
        
        .charts-section {
            display: grid; grid-template-columns: 2fr 1fr; gap: 30px; margin-bottom: 30px;
            height: 400px; /* Fixed height to prevent growing */
        }
        
        .chart-container {
            background: white; border-radius: 15px; padding: 25px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.1);
            height: 100%; overflow: hidden; /* Prevent overflow */
        }
        
        .chart-title {
            font-size: 1.4em; font-weight: bold; margin-bottom: 20px;
            text-align: center; color: #333;
        }
        
        .traffic-lights {
            display: grid; grid-template-columns: repeat(2, 1fr); gap: 15px;
            margin-bottom: 30px;
            height: 300px; /* Fixed height */
        }
        
        .traffic-light {
            background: white; border-radius: 15px; padding: 20px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.1); text-align: center;
            height: 100%; display: flex; flex-direction: column; justify-content: space-between;
        }
        
        .light-direction { font-size: 1.2em; font-weight: bold; margin-bottom: 10px; }
        .light-status {
            width: 60px; height: 60px; border-radius: 50%; margin: 10px auto;
            display: flex; align-items: center; justify-content: center;
            font-weight: bold; font-size: 1.1em;
        }
        
        .status-green { background: #4CAF50; color: white; }
        .status-red { background: #f44336; color: white; }
        
        .queue-count {
            font-size: 1.5em; font-weight: bold; margin-top: 10px;
            color: #667eea;
        }
        
        .control-panel {
            background: white; border-radius: 15px; padding: 25px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.1); text-align: center;
        }
        
        .status-indicator {
            display: inline-block; padding: 10px 20px; border-radius: 25px;
            font-weight: bold; margin: 10px 5px;
        }
        .status-optimal { background: #4CAF50; color: white; }
        .status-normal { background: #FF9800; color: white; }
        .status-congested { background: #f44336; color: white; }
        
        .footer {
            text-align: center; color: white; margin-top: 30px;
            opacity: 0.8; font-size: 0.9em;
        }
        
        @keyframes pulse {
            0% { transform: scale(1); }
            50% { transform: scale(1.05); }
            100% { transform: scale(1); }
        }
        
        .active-light { animation: pulse 2s infinite; }
    </style>
</head>
<body>
    <div class="dashboard-header">
        <h1 class="dashboard-title">🚦 Traffic Analytics Dashboard</h1>
        <p class="dashboard-subtitle">Real-time Indian Traffic Management System</p>
    </div>
    
    <div class="metrics-grid">
        <div class="metric-card">
            <div class="metric-label">Total Vehicles</div>
            <div class="metric-value" id="total-vehicles">0</div>
            <div class="metric-trend" id="vehicles-trend">Loading...</div>
        </div>
        
        <div class="metric-card">
            <div class="metric-label">System Efficiency</div>
            <div class="metric-value" id="efficiency">0%</div>
            <div class="metric-trend" id="efficiency-trend">Loading...</div>
        </div>
        
        <div class="metric-card">
            <div class="metric-label">Average Wait Time</div>
            <div class="metric-value" id="wait-time">0s</div>
            <div class="metric-trend" id="wait-trend">Loading...</div>
        </div>
        
        <div class="metric-card">
            <div class="metric-label">Session Duration</div>
            <div class="metric-value" id="session-duration">0m</div>
            <div class="metric-trend">Active monitoring</div>
        </div>
    </div>
    
    <div class="charts-section">
        <div class="chart-container">
            <h3 class="chart-title">Traffic Flow Over Time</h3>
            <canvas id="trafficChart" width="400" height="200"></canvas>
        </div>
        
        <div class="chart-container">
            <h3 class="chart-title">Direction Distribution</h3>
            <canvas id="directionChart" width="300" height="300"></canvas>
        </div>
    </div>
    
    <div class="traffic-lights">
        <div class="traffic-light">
            <div class="light-direction">🔼 NORTH</div>
            <div class="light-status status-green" id="north-light">GREEN</div>
            <div class="queue-count"><span id="north-queue">0</span> vehicles</div>
        </div>
        
        <div class="traffic-light">
            <div class="light-direction">▶️ EAST</div>
            <div class="light-status status-red" id="east-light">RED</div>
            <div class="queue-count"><span id="east-queue">0</span> vehicles</div>
        </div>
        
        <div class="traffic-light">
            <div class="light-direction">🔽 SOUTH</div>
            <div class="light-status status-red" id="south-light">RED</div>
            <div class="queue-count"><span id="south-queue">0</span> vehicles</div>
        </div>
        
        <div class="traffic-light">
            <div class="light-direction">◀️ WEST</div>
            <div class="light-status status-red" id="west-light">RED</div>
            <div class="queue-count"><span id="west-queue">0</span> vehicles</div>
        </div>
    </div>
    
    <div class="control-panel">
        <h3>System Status</h3>
        <div class="status-indicator status-optimal" id="system-status">OPTIMAL</div>
        <p style="margin-top: 15px; color: #666;">
            AI Traffic Control System is actively managing intersection traffic
        </p>
    </div>
    
    <div class="footer">
        <p>🇮🇳 Indian AI Traffic Management System | Real-time Dashboard</p>
        <p>Last updated: <span id="last-update">Never</span></p>
    </div>
    
    <script>
        // Chart initialization
        const trafficCtx = document.getElementById('trafficChart').getContext('2d');
        const directionCtx = document.getElementById('directionChart').getContext('2d');
        
        const trafficChart = new Chart(trafficCtx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [{
                    label: 'Total Vehicles',
                    data: [],
                    borderColor: '#667eea',
                    backgroundColor: 'rgba(102, 126, 234, 0.1)',
                    tension: 0.4
                }, {
                    label: 'Efficiency %',
                    data: [],
                    borderColor: '#4CAF50',
                    backgroundColor: 'rgba(76, 175, 80, 0.1)',
                    tension: 0.4
                }]
            },
            options: {
                responsive: true,
                scales: {
                    y: { beginAtZero: true }
                }
            }
        });
        
        const directionChart = new Chart(directionCtx, {
            type: 'doughnut',
            data: {
                labels: ['North', 'East', 'South', 'West'],
                datasets: [{
                    data: [25, 25, 25, 25],
                    backgroundColor: ['#FF6384', '#36A2EB', '#FFCE56', '#4BC0C0']
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false
            }
        });
        
        // Data update functions
        function updateMetrics(data) {
            document.getElementById('total-vehicles').textContent = data.total_vehicles;
            document.getElementById('efficiency').textContent = data.efficiency + '%';
            document.getElementById('wait-time').textContent = data.avg_wait_time + 's';
            
            // Update traffic lights
            const directions = ['north', 'east', 'south', 'west'];
            const queues = [data.north_queue, data.east_queue, data.south_queue, data.west_queue];
            
            directions.forEach((dir, i) => {
                const light = document.getElementById(dir + '-light');
                const queue = document.getElementById(dir + '-queue');
                
                light.className = 'light-status status-red';
                light.textContent = 'RED';
                queue.textContent = queues[i];
            });
            
            // Simulate active direction (rotate every 5 seconds)
            const activeIndex = Math.floor(Date.now() / 5000) % 4;
            const activeDir = directions[activeIndex];
            const activeLight = document.getElementById(activeDir + '-light');
            activeLight.className = 'light-status status-green active-light';
            activeLight.textContent = 'GREEN';
            
            document.getElementById('last-update').textContent = new Date().toLocaleTimeString();
        }
        
        function updateCharts(historicalData) {
            if (historicalData.length > 0) {
                const labels = historicalData.map(d => new Date(d.timestamp).toLocaleTimeString());
                const vehicles = historicalData.map(d => d.total);
                const efficiency = historicalData.map(d => d.efficiency);
                
                trafficChart.data.labels = labels.slice(-20);
                trafficChart.data.datasets[0].data = vehicles.slice(-20);
                trafficChart.data.datasets[1].data = efficiency.slice(-20);
                trafficChart.update();
                
                // Update direction distribution
                const latest = historicalData[historicalData.length - 1];
                if (latest.traffic) {
                    directionChart.data.datasets[0].data = [
                        latest.traffic.north,
                        latest.traffic.east,
                        latest.traffic.south,
                        latest.traffic.west
                    ];
                    directionChart.update();
                }
            }
        }
        
        function updatePerformanceSummary(summary) {
            if (summary.status !== 'no_data') {
                document.getElementById('session-duration').textContent = summary.session_duration + 'm';
                
                const statusElement = document.getElementById('system-status');
                statusElement.textContent = summary.status.toUpperCase();
                statusElement.className = 'status-indicator status-' + summary.status;
                
                // Update trends
                const effTrend = document.getElementById('efficiency-trend');
                effTrend.textContent = summary.efficiency_trend === 'up' ? '↗ Improving' : 
                                     summary.efficiency_trend === 'down' ? '↘ Declining' : '→ Stable';
                effTrend.className = 'metric-trend trend-' + summary.efficiency_trend;
            }
        }
        
        // Auto-refresh data every 2 seconds
        function refreshData() {
            fetch('/api/traffic_data')
                .then(response => response.json())
                .then(data => updateMetrics(data));
            
            fetch('/api/historical_data')
                .then(response => response.json())
                .then(data => updateCharts(data));
            
            fetch('/api/performance_summary')
                .then(response => response.json())
                .then(data => updatePerformanceSummary(data));
        }
        
        // Start auto-refresh
        refreshData();
        setInterval(refreshData, 2000);
    </script>
</body>
</html>
"""

if __name__ == '__main__':
    print("=" * 60)
    print("🚦 TRAFFIC ANALYTICS DASHBOARD")
    print("=" * 60)
    print("📊 Real-time Traffic Monitoring & Analysis")
    print("📈 Performance Metrics & Visualizations") 
    print("🔍 Historical Data & Trends")
    print("=" * 60)
    print("🌐 Starting dashboard server...")
    print("🔗 Open browser to: http://localhost:5001")
    print("📱 Mobile-responsive design")
    print("=" * 60)
    
    app.run(debug=True, port=5001, host='0.0.0.0')