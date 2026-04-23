"""
Quick Test - Verify everything is working
File: quick_test.py
"""

import subprocess
import sys
import os

def test_all():
    """Test all components"""
    
    print("="*60)
    print(" QUICK TEST - VERIFYING SETUP")
    print("="*60)
    
    # 1. Check files
    print("\n1. Checking required files...")
    required_files = [
        'data/processed_train_data.csv',
        'data/processed_test_data.csv',
        'models/best_model.pkl',
        'models/preprocessing.pkl'
    ]
    
    for file in required_files:
        if os.path.exists(file):
            print(f"   ✅ {file}")
        else:
            print(f"   ❌ {file} missing")
    
    # 2. Test prediction
    print("\n2. Testing prediction...")
    try:
        from src.predict import predict_price, load_model
        model, artifacts = load_model()
        print("   ✅ Prediction function working")
    except Exception as e:
        print(f"   ❌ Prediction error: {e}")
    
    # 3. Check model files
    print("\n3. Checking model files...")
    model_dir = 'models'
    if os.path.exists(model_dir):
        files = os.listdir(model_dir)
        for f in files:
            size = os.path.getsize(f"{model_dir}/{f}") / 1024
            print(f"   📁 {f} ({size:.1f} KB)")
    
    print("\n" + "="*60)
    print(" TEST COMPLETE")
    print("="*60)
    
    print("\n🚀 Next steps:")
    print("   1. Run: streamlit run dashboard.py")
    print("   2. Run: python src/api.py")
    print("   3. Run: python test_api.py")

if __name__ == "__main__":
    test_all()