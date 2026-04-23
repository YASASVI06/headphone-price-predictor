"""
Batch Prediction for Multiple Products
File: batch_predict.py
"""

import pandas as pd
import joblib
from datetime import datetime

def batch_predict(input_csv, output_csv='batch_predictions.csv'):
    """Predict prices for multiple products from CSV"""
    
    # Load model
    model = joblib.load('models/best_model.pkl')
    artifacts = joblib.load('models/preprocessing.pkl')
    
    # Load input data
    df = pd.read_csv(input_csv)
    print(f"✅ Loaded {len(df)} products for prediction")
    
    # Make predictions
    predictions = []
    for idx, row in df.iterrows():
        # Extract features (customize based on your CSV columns)
        features = {
            'Rating': row.get('Rating', 4.0),
            'Discount': row.get('Discount', 0),
            'Value_Score': row.get('Value_Score', 6.0),
            'Brand': row.get('Brand', 'Other'),
            'Form Factor': row.get('Form Factor', 'Over Ear'),
            'Noise Control': row.get('Noise Control', 'None')
        }
        
        # Predict (simplified)
        predicted_price = 2500  # Placeholder - implement actual prediction
        
        predictions.append({
            'product_name': row.get('Product Name', f'Product_{idx}'),
            'predicted_price': round(predicted_price, 2),
            'confidence': 'Medium'
        })
    
    # Save results
    results_df = pd.DataFrame(predictions)
    results_df.to_csv(output_csv, index=False)
    
    print(f"✅ Predictions saved to {output_csv}")
    print(f"\n📊 Summary:")
    print(f"   Average predicted price: ₹{results_df['predicted_price'].mean():.0f}")
    print(f"   Price range: ₹{results_df['predicted_price'].min():.0f} - ₹{results_df['predicted_price'].max():.0f}")
    
    return results_df

if __name__ == "__main__":
    # Example usage
    batch_predict('data/new_products.csv')