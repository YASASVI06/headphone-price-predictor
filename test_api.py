"""
Test the Price Prediction API
"""

import requests
import json

def test_api():
    """Test the API with sample data"""
    
    API_URL = "http://localhost:8000/predict"
    
    test_cases = [
        {
            "name": "Premium Headphones (Sony)",
            "features": {
                "brand": "Sony",
                "rating": 4.5,
                "discount": 10,
                "value_score": 7.5,
                "form_factor": "Over Ear",
                "noise_control": "ANC",
                "battery_hours": 40
            }
        },
        {
            "name": "Budget Headphones (boAt)",
            "features": {
                "brand": "boAt",
                "rating": 4.0,
                "discount": 20,
                "value_score": 8.5,
                "form_factor": "In Ear",
                "noise_control": "None",
                "battery_hours": 30
            }
        },
        {
            "name": "Mid-Range Headphones (JBL)",
            "features": {
                "brand": "JBL",
                "rating": 4.2,
                "discount": 15,
                "value_score": 7.0,
                "form_factor": "On Ear",
                "noise_control": "ENC",
                "battery_hours": 35
            }
        }
    ]
    
    print("=" * 60)
    print(" TESTING PRICE PREDICTION API")
    print("=" * 60)
    
    for test in test_cases:
        print(f"\n📱 Testing: {test['name']}")
        print("-" * 40)
        
        try:
            response = requests.post(API_URL, json=test['features'])
            
            if response.status_code == 200:
                result = response.json()
                print(f"   Predicted Price: ₹{result['predicted_price']}")
                print(f"   Price Range: ₹{result['price_range_low']} - ₹{result['price_range_high']}")
                print(f"   Segment: {result['price_segment']}")
                print(f"   Confidence: {result['confidence']}")
            else:
                print(f"   Error: {response.status_code}")
                
        except requests.exceptions.ConnectionError:
            print("   ❌ API not running. Start with: python src/api.py")
            return
        except Exception as e:
            print(f"   ❌ Error: {e}")
    
    print("\n" + "=" * 60)

if __name__ == "__main__":
    test_api()