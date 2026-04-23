"""
Price Prediction for New Headphones
File: src/predict.py
"""

import pandas as pd
import numpy as np
import joblib

def load_model():
    """Load trained model and preprocessing artifacts"""
    model = joblib.load('models/best_model.pkl')
    artifacts = joblib.load('models/preprocessing.pkl')
    
    print("✅ Model and artifacts loaded")
    return model, artifacts

def predict_price(features_dict, model, artifacts):
    """Predict price for new headphone"""
    
    scaler = artifacts['scaler']
    encoders = artifacts['encoders']
    feature_columns = artifacts['feature_columns']
    
    # Create feature vector
    feature_vector = []
    
    for col in feature_columns:
        if col in features_dict:
            feature_vector.append(features_dict[col])
        elif col.endswith('_Encoded'):
            # Handle encoded columns
            original_col = col.replace('_Encoded', '')
            if original_col in features_dict and original_col in encoders:
                try:
                    encoded_value = encoders[original_col].transform([features_dict[original_col]])[0]
                    feature_vector.append(encoded_value)
                except:
                    feature_vector.append(0)
            else:
                feature_vector.append(0)
        else:
            feature_vector.append(0)
    
    # Scale features
    features_scaled = scaler.transform([feature_vector])
    
    # Predict
    predicted_price = model.predict(features_scaled)[0]
    
    return predicted_price

def predict_batch(headphones_list, model, artifacts):
    """Predict prices for multiple headphones"""
    predictions = []
    for headphone in headphones_list:
        price = predict_price(headphone, model, artifacts)
        predictions.append({
            'product': headphone.get('Product Name', 'Unknown'),
            'predicted_price': round(price, 2)
        })
    return predictions

def main():
    """Example usage"""
    
    # Load model
    model, artifacts = load_model()
    
    # Example: Predict price for a new headphone
    new_headphone = {
        'Brand': 'boAt',
        'Rating': 4.2,
        'Discount': 20,
        'Value_Score': 7.5,
        'Form Factor': 'Over Ear',
        'Noise Control': 'ANC',
        'Battery_Hours': 50
    }
    
    predicted = predict_price(new_headphone, model, artifacts)
    print(f"\n📊 Predicted Price: ₹{predicted:.0f}")
    
    return predicted

if __name__ == "__main__":
    main()