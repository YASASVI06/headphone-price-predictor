"""
Model Performance Monitoring
File: src/model_monitoring.py
"""

import pandas as pd
import numpy as np
import joblib
from datetime import datetime
import json
import os

class ModelMonitor:
    def __init__(self, model_path='models/best_model_advanced.pkl'):
        """Initialize monitor with best model"""
        
        # Try advanced model first, fallback to basic
        if os.path.exists(model_path):
            self.model = joblib.load(model_path)
            print(f"✅ Loaded advanced model from {model_path}")
        else:
            self.model = joblib.load('models/best_model.pkl')
            print(f"✅ Loaded basic model from models/best_model.pkl")
        
        self.artifacts = joblib.load('models/preprocessing.pkl')
        self.predictions_log = []
        self.metrics_log = []
        
        # Create log file if not exists
        if not os.path.exists('models/predictions_log.json'):
            with open('models/predictions_log.json', 'w') as f:
                json.dump([], f)
        
        if not os.path.exists('models/metrics_log.json'):
            with open('models/metrics_log.json', 'w') as f:
                json.dump([], f)
    
    def log_prediction(self, input_features, predicted_price, actual_price=None):
        """Log each prediction for monitoring"""
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'input': input_features,
            'predicted_price': predicted_price,
            'actual_price': actual_price,
            'error': abs(predicted_price - actual_price) if actual_price else None,
            'error_percentage': (abs(predicted_price - actual_price) / actual_price * 100) if actual_price else None
        }
        
        # Load existing logs
        try:
            with open('models/predictions_log.json', 'r') as f:
                logs = json.load(f)
        except:
            logs = []
        
        logs.append(log_entry)
        
        # Keep last 1000 predictions
        logs = logs[-1000:]
        
        with open('models/predictions_log.json', 'w') as f:
            json.dump(logs, f, indent=2)
        
        print(f"✅ Prediction logged: ₹{predicted_price:.0f}")
    
    def calculate_metrics(self):
        """Calculate current performance metrics"""
        
        try:
            with open('models/predictions_log.json', 'r') as f:
                logs = json.load(f)
        except:
            print("❌ No prediction logs found")
            return None
        
        # Filter predictions with actual prices
        df = pd.DataFrame(logs)
        df = df[df['actual_price'].notna()]
        
        if len(df) == 0:
            print("⚠️ No feedback data available")
            return None
        
        # Calculate metrics
        metrics = {
            'timestamp': datetime.now().isoformat(),
            'total_predictions': len(logs),
            'with_feedback': len(df),
            'mean_absolute_error': df['error'].mean(),
            'mean_absolute_percentage_error': df['error_percentage'].mean(),
            'min_error': df['error'].min(),
            'max_error': df['error'].max()
        }
        
        # Load existing metrics
        try:
            with open('models/metrics_log.json', 'r') as f:
                metrics_log = json.load(f)
        except:
            metrics_log = []
        
        metrics_log.append(metrics)
        metrics_log = metrics_log[-100:]
        
        with open('models/metrics_log.json', 'w') as f:
            json.dump(metrics_log, f, indent=2)
        
        print(f"\n📊 Current Performance Metrics:")
        print(f"   MAE: ₹{metrics['mean_absolute_error']:.0f}")
        print(f"   MAPE: {metrics['mean_absolute_percentage_error']:.1f}%")
        print(f"   Samples with feedback: {len(df)}")
        
        return metrics
    
    def plot_performance_trend(self):
        """Plot performance trend over time"""
        import matplotlib.pyplot as plt
        
        try:
            with open('models/metrics_log.json', 'r') as f:
                metrics = json.load(f)
        except:
            print("❌ No metrics data available")
            return
        
        if len(metrics) < 2:
            print("⚠️ Need at least 2 data points for trend analysis")
            return
        
        df = pd.DataFrame(metrics)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # MAE over time
        axes[0].plot(df['timestamp'], df['mean_absolute_error'], marker='o', linewidth=2)
        axes[0].set_xlabel('Date')
        axes[0].set_ylabel('MAE (₹)')
        axes[0].set_title('Model Performance Trend - MAE')
        axes[0].grid(True, alpha=0.3)
        
        # MAPE over time
        axes[1].plot(df['timestamp'], df['mean_absolute_percentage_error'], marker='o', 
                    linewidth=2, color='green')
        axes[1].set_xlabel('Date')
        axes[1].set_ylabel('MAPE (%)')
        axes[1].set_title('Model Performance Trend - MAPE')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('models/performance_trend.png', dpi=150)
        plt.show()
        print("✅ Performance trend chart saved to 'models/performance_trend.png'")
    
    def check_model_health(self):
        """Check if model needs retraining"""
        
        metrics = self.calculate_metrics()
        
        if metrics:
            # Alert if MAPE > 30%
            if metrics['mean_absolute_percentage_error'] > 30:
                print("\n⚠️ WARNING: Model performance degraded!")
                print(f"   Current MAPE: {metrics['mean_absolute_percentage_error']:.1f}%")
                print("   Recommended: Retrain model with new data")
                return False
            else:
                print("\n✅ Model health: GOOD")
                print(f"   MAPE: {metrics['mean_absolute_percentage_error']:.1f}%")
                return True
        return True

def main():
    """Test the monitoring system"""
    
    print("="*60)
    print(" MODEL MONITORING SYSTEM")
    print("="*60)
    
    monitor = ModelMonitor()
    
    # Test prediction
    print("\n📊 Testing prediction logging...")
    monitor.log_prediction(
        input_features={'brand': 'boAt', 'rating': 4.2},
        predicted_price=1999,
        actual_price=1899
    )
    
    # Calculate metrics
    monitor.calculate_metrics()
    
    # Check health
    monitor.check_model_health()
    
    # Plot trend (if enough data)
    monitor.plot_performance_trend()
    
    print("\n✅ Monitoring system ready!")
    print("📁 Logs saved in 'models/' folder")

if __name__ == "__main__":
    main()