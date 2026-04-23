"""
FastAPI for Price Prediction
File: src/api.py
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import joblib
import numpy as np
import pandas as pd

app = FastAPI(title="Headphone Price Predictor", version="1.0.0")

# Load models at startup
try:
    model = joblib.load('models/best_model.pkl')
    artifacts = joblib.load('models/preprocessing.pkl')
    scaler = artifacts['scaler']
    encoders = artifacts['encoders']
    feature_columns = artifacts['feature_columns']
    print("✅ Models loaded successfully")
except Exception as e:
    print(f"❌ Error loading models: {e}")
    model = None

class HeadphoneFeatures(BaseModel):
    brand: str
    rating: float = 4.0
    discount: float = 0
    value_score: float = 6.0
    form_factor: str = "Over Ear"
    noise_control: str = "None"
    battery_hours: Optional[float] = 30
    product_name: Optional[str] = "Unknown"

class PriceResponse(BaseModel):
    predicted_price: float
    price_range_low: float
    price_range_high: float
    price_segment: str
    confidence: str

@app.get("/")
def root():
    return {"message": "Headphone Price Predictor API", "status": "running"}

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict", response_model=PriceResponse)
def predict(features: HeadphoneFeatures):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Prepare input features
        input_dict = {
            'Brand': features.brand,
            'Rating': features.rating,
            'Discount': features.discount,
            'Value_Score': features.value_score,
            'Form Factor': features.form_factor,
            'Noise Control': features.noise_control,
            'Battery_Hours': features.battery_hours or 30
        }
        
        # Create feature vector
        feature_vector = []
        for col in feature_columns:
            if col == 'Rating':
                feature_vector.append(features.rating)
            elif col == 'Discount':
                feature_vector.append(features.discount)
            elif col == 'Value_Score':
                feature_vector.append(features.value_score)
            elif col == 'Brand_Premium_Score':
                feature_vector.append(0)  # Will be calculated
            elif col == 'Price_Rating_Ratio':
                feature_vector.append(0)
            elif col == 'Battery_Value':
                feature_vector.append(features.battery_hours or 30)
            elif col.endswith('_Encoded'):
                original = col.replace('_Encoded', '')
                if original == 'Brand':
                    val = features.brand
                elif original == 'Form Factor':
                    val = features.form_factor
                elif original == 'Noise Control':
                    val = features.noise_control
                else:
                    val = 'Unknown'
                
                if original in encoders:
                    try:
                        encoded = encoders[original].transform([val])[0]
                        feature_vector.append(encoded)
                    except:
                        feature_vector.append(0)
                else:
                    feature_vector.append(0)
            else:
                feature_vector.append(0)
        
        # Scale and predict
        features_scaled = scaler.transform([feature_vector])
        price = float(model.predict(features_scaled)[0])
        
        # Ensure reasonable price
        price = max(299, min(price, 50000))
        
        # Determine segment
        if price < 1000:
            segment = "Budget"
            confidence = "High"
        elif price < 2500:
            segment = "Economy"
            confidence = "High"
        elif price < 5000:
            segment = "Mid-Range"
            confidence = "Medium"
        elif price < 10000:
            segment = "Premium"
            confidence = "Medium"
        else:
            segment = "Luxury"
            confidence = "Low"
        
        return PriceResponse(
            predicted_price=round(price, 2),
            price_range_low=round(price * 0.85, 2),
            price_range_high=round(price * 1.15, 2),
            price_segment=segment,
            confidence=confidence
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)