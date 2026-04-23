"""
Complete Pipeline Runner
Run this file to execute the entire project
"""

import subprocess
import sys
import os

def run_command(cmd, description):
    print(f"\n{'='*60}")
    print(f"▶ {description}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, shell=True)
    return result.returncode == 0

def main():
    print("=" * 60)
    print(" HEADPHONE PRICE PREDICTION PIPELINE")
    print("=" * 60)
    
    # Check if data exists
    if not os.path.exists('data/Headphone_EDA_Analysis_Output.csv'):
        print("\n❌ Please place your EDA output CSV file in the 'data/' folder")
        print("   File should be named: Headphone_EDA_Analysis_Output.csv")
        return
    
    # Step 1: Feature Engineering
    if not run_command("python src/feature_engineering.py", "STEP 1: FEATURE ENGINEERING"):
        print("❌ Feature engineering failed")
        return
    
    # Step 2: Model Training
    if not run_command("python src/train_model.py", "STEP 2: MODEL TRAINING"):
        print("❌ Model training failed")
        return
    
    # Step 3: Test Prediction
    print("\n" + "=" * 60)
    print(" STEP 3: TESTING PREDICTION")
    print("=" * 60)
    run_command("python src/predict.py", "Testing prediction")
    
    # Step 4: Start API
    print("\n" + "=" * 60)
    print(" STEP 4: STARTING API SERVER")
    print("=" * 60)
    print("Press Ctrl+C to stop the server")
    print("\nAPI Documentation: http://localhost:8000/docs")
    print("=" * 60)
    
    run_command("python src/api.py", "Starting API")
    
    print("\n✅ Pipeline complete!")

if __name__ == "__main__":
    main()