"""
Deploy price prediction API
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
import uvicorn
from src.config import MODEL_PATH, SCALER_PATH

# Load models
print("Loading models...")
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
print("✅ Models loaded!")

app = FastAPI(
    title="Headphone Price Predictor",
    description="Predict price for Bluetooth headphones based on specifications",
    version="1.0.0"
)

class HeadphoneInput(BaseModel):
    battery_hours: float = Field(..., ge=0, le=200, description="Battery life in hours")
    has_anc: bool = Field(False, description="Has Active Noise Cancellation")
    driver_size: float = Field(..., ge=20, le=60, description="Driver size in mm")
    bluetooth: float = Field(..., ge=4.0, le=6.0, description="Bluetooth version")
    brand_tier: int = Field(..., ge=0, le=2, description="0=Mass, 1=Value, 2=Premium")
    feature_score: int = Field(..., ge=0, le=10, description="Number of premium features")
    reviews: int = Field(0, ge=0, description="Number of reviews")
    rating: float = Field(3.5, ge=0, le=5, description="Average rating")

class PriceOutput(BaseModel):
    predicted_price: float
    price_range_low: float
    price_range_high: float
    segment: str
    confidence: str

@app.get("/")
def root():
    return {
        "message": "Headphone Price Predictor API",
        "status": "running",
        "endpoints": ["/predict", "/health", "/docs"]
    }

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict", response_model=PriceOutput)
def predict(features: HeadphoneInput):
    """Predict price for headphone specifications"""
    
    try:
        # Prepare input
        input_data = np.array([[
            features.battery_hours,
            1 if features.has_anc else 0,
            features.driver_size,
            features.bluetooth,
            features.brand_tier,
            features.feature_score,
            features.reviews,
            features.rating
        ]])
        
        # Scale and predict
        input_scaled = scaler.transform(input_data)
        price = float(model.predict(input_scaled)[0])
        
        # Ensure reasonable price
        price = max(299, min(price, 50000))
        
        # Determine segment
        if price < 1500:
            segment = "Budget"
            confidence = "High"
        elif price < 3000:
            segment = "Entry Level"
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
        
        return PriceOutput(
            predicted_price=round(price, 2),
            price_range_low=round(price * 0.85, 2),
            price_range_high=round(price * 1.15, 2),
            segment=segment,
            confidence=confidence
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("STARTING API SERVER")
    print("=" * 60)
    print(f"\n📍 API Documentation: http://localhost:8000/docs")
    print(f"🏥 Health Check: http://localhost:8000/health")
    print(f"\n💡 Test with curl:")
    print(f'curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" -d \'{{"battery_hours":40,"has_anc":true,"driver_size":40,"bluetooth":5.2,"brand_tier":2,"feature_score":3,"reviews":1000,"rating":4.3}}\'')
    print("\n" + "=" * 60)
    
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)