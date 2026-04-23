"""
Feature Engineering for Headphone Price Prediction
File: src/feature_engineering.py
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

# Create models directory
os.makedirs('models', exist_ok=True)

def load_data(filepath='data/Headphone_EDA_Analysis_Output.csv'):
    """Load the EDA output CSV"""
    try:
        df = pd.read_csv(filepath)
        print(f"✅ Loaded {len(df)} samples from {filepath}")
        return df
    except FileNotFoundError:
        # Try alternative filename
        import glob
        csv_files = glob.glob('data/*.csv')
        if csv_files:
            df = pd.read_csv(csv_files[0])
            print(f"✅ Loaded {len(df)} samples from {csv_files[0]}")
            return df
        else:
            raise FileNotFoundError("No CSV file found in data folder")

def clean_outliers(df, price_col='Price'):
    """Remove price outliers using IQR method"""
    original_len = len(df)
    Q1 = df[price_col].quantile(0.25)
    Q3 = df[price_col].quantile(0.75)
    IQR = Q3 - Q1
    df_clean = df[(df[price_col] >= Q1 - 1.5*IQR) & 
                  (df[price_col] <= Q3 + 1.5*IQR)]
    print(f"✅ Removed {original_len - len(df_clean)} outliers")
    return df_clean

def encode_categorical(df):
    """Encode categorical variables"""
    categorical_cols = ['Brand', 'Form Factor', 'Noise Control']
    
    # Only keep columns that exist
    existing_cols = [col for col in categorical_cols if col in df.columns]
    
    encoders = {}
    for col in existing_cols:
        le = LabelEncoder()
        df[f'{col}_Encoded'] = le.fit_transform(df[col].fillna('Unknown'))
        encoders[col] = le
        print(f"✅ Encoded: {col}")
    
    return df, encoders

def create_advanced_features(df):
    """Create advanced features for price prediction"""
    
    # 1. Brand premium score (average price per brand)
    brand_avg = df.groupby('Brand')['Price'].mean().to_dict()
    df['Brand_Premium_Score'] = df['Brand'].map(brand_avg)
    df['Brand_Premium_Score'] = df['Brand_Premium_Score'].fillna(df['Price'].mean())
    
    # 2. Price to rating ratio
    df['Price_Rating_Ratio'] = df['Price'] / (df['Rating'] + 0.1)
    
    # 3. Battery value (if battery hours exists)
    battery_col = None
    for col in ['Battery_Hours', 'Battery Life', 'Battery_Life']:
        if col in df.columns:
            battery_col = col
            break
    
    if battery_col:
        df['Battery_Hours'] = pd.to_numeric(df[battery_col], errors='coerce')
        df['Battery_Value'] = df['Price'] / (df['Battery_Hours'] + 1)
        print(f"✅ Created Battery_Value feature")
    
    # 4. Discount impact
    if 'Discount' in df.columns:
        df['Discount'] = pd.to_numeric(df['Discount'], errors='coerce').fillna(0)
        df['Discount_Amount'] = df['Price'] * (df['Discount'] / 100)
    
    # 5. Value Score (if exists)
    if 'Value_Score' in df.columns:
        df['Value_Score'] = pd.to_numeric(df['Value_Score'], errors='coerce').fillna(0)
    
    # 6. Rating category (numeric)
    if 'Rating' in df.columns:
        df['Rating'] = pd.to_numeric(df['Rating'], errors='coerce').fillna(3.5)
    
    print(f"✅ Created advanced features")
    return df

def prepare_features(df):
    """Select and prepare features for modeling"""
    
    feature_columns = []
    
    # Base features
    base_features = ['Rating', 'Discount', 'Value_Score', 'Brand_Premium_Score', 
                     'Price_Rating_Ratio']
    for col in base_features:
        if col in df.columns:
            feature_columns.append(col)
    
    # Encoded features
    encoded_cols = [col for col in df.columns if col.endswith('_Encoded')]
    feature_columns.extend(encoded_cols)
    
    # Optional features
    optional = ['Battery_Value', 'Discount_Amount']
    for col in optional:
        if col in df.columns:
            feature_columns.append(col)
    
    # Fill any missing values
    X = df[feature_columns].copy()
    X = X.fillna(X.median())
    
    # Target variable
    y = df['Price'].copy()
    
    print(f"\n📊 Selected {len(feature_columns)} features:")
    for col in feature_columns:
        print(f"   - {col}")
    
    return X, y, feature_columns

def scale_features(X):
    """Scale numerical features"""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print(f"✅ Features scaled")
    return X_scaled, scaler

def split_data(X, y, test_size=0.2, random_state=42):
    """Split data into train and test sets"""
    from sklearn.model_selection import train_test_split
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"✅ Train set: {len(X_train)} samples")
    print(f"✅ Test set: {len(X_test)} samples")
    
    return X_train, X_test, y_train, y_test

def save_artifacts(scaler, encoders, feature_columns):
    """Save preprocessing artifacts"""
    artifacts = {
        'scaler': scaler,
        'encoders': encoders,
        'feature_columns': feature_columns
    }
    
    joblib.dump(artifacts, 'models/preprocessing.pkl')
    print(f"✅ Artifacts saved to models/preprocessing.pkl")

def main():
    """Run complete feature engineering pipeline"""
    
    print("=" * 60)
    print(" FEATURE ENGINEERING PIPELINE")
    print("=" * 60)
    
    # 1. Load data
    df = load_data()
    
    # 2. Remove outliers
    df = clean_outliers(df)
    
    # 3. Encode categorical
    df, encoders = encode_categorical(df)
    
    # 4. Create advanced features
    df = create_advanced_features(df)
    
    # 5. Prepare features
    X, y, feature_cols = prepare_features(df)
    
    # 6. Scale features
    X_scaled, scaler = scale_features(X)
    
    # 7. Split data
    X_train, X_test, y_train, y_test = split_data(X_scaled, y)
    
    # 8. Save artifacts
    save_artifacts(scaler, encoders, feature_cols)
    
    # Save processed data
    train_df = pd.DataFrame(X_train, columns=feature_cols)
    train_df['Price'] = y_train.values
    train_df.to_csv('data/processed_train_data.csv', index=False)
    
    test_df = pd.DataFrame(X_test, columns=feature_cols)
    test_df['Price'] = y_test.values
    test_df.to_csv('data/processed_test_data.csv', index=False)
    
    print("\n" + "=" * 60)
    print(" FEATURE ENGINEERING COMPLETE!")
    print("=" * 60)
    print(f"📁 Processed data saved to data/ folder")
    print(f"📁 Artifacts saved to models/ folder")
    
    return X_train, X_test, y_train, y_test, feature_cols

if __name__ == "__main__":
    main()