"""
Model Training for Headphone Price Prediction
File: src/train_model.py
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs('models', exist_ok=True)

def load_processed_data():
    """Load preprocessed training and test data"""
    train_df = pd.read_csv('data/processed_train_data.csv')
    test_df = pd.read_csv('data/processed_test_data.csv')
    
    # Separate features and target
    feature_cols = [col for col in train_df.columns if col != 'Price']
    
    X_train = train_df[feature_cols]
    y_train = train_df['Price']
    X_test = test_df[feature_cols]
    y_test = test_df['Price']
    
    print(f"✅ Loaded training data: {X_train.shape}")
    print(f"✅ Loaded test data: {X_test.shape}")
    
    return X_train, X_test, y_train, y_test, feature_cols

def train_models(X_train, y_train):
    """Train multiple models"""
    
    models = {
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'XGBoost': xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42),
        'LightGBM': lgb.LGBMRegressor(n_estimators=100, learning_rate=0.1, random_state=42, verbose=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'Ridge': Ridge(alpha=1.0),
        'Lasso': Lasso(alpha=0.01)
    }
    
    results = []
    trained_models = {}
    
    print("\n" + "=" * 60)
    print(" TRAINING MODELS")
    print("=" * 60)
    
    for name, model in models.items():
        print(f"\n📊 Training {name}...")
        
        # Train model
        model.fit(X_train, y_train)
        
        # Predict on training set
        y_pred_train = model.predict(X_train)
        
        # Calculate metrics
        train_mae = mean_absolute_error(y_train, y_pred_train)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        train_r2 = r2_score(y_train, y_pred_train)
        
        results.append({
            'Model': name,
            'Train MAE': f"₹{train_mae:.0f}",
            'Train RMSE': f"₹{train_rmse:.0f}",
            'Train R²': f"{train_r2:.4f}"
        })
        
        trained_models[name] = model
        
        print(f"   Train MAE: ₹{train_mae:.0f}")
        print(f"   Train R²: {train_r2:.4f}")
    
    return results, trained_models

def evaluate_models(trained_models, X_test, y_test):
    """Evaluate models on test set"""
    
    print("\n" + "=" * 60)
    print(" MODEL EVALUATION ON TEST SET")
    print("=" * 60)
    
    results = []
    
    for name, model in trained_models.items():
        y_pred = model.predict(X_test)
        
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1))) * 100
        
        results.append({
            'Model': name,
            'Test MAE': f"₹{mae:.0f}",
            'Test RMSE': f"₹{rmse:.0f}",
            'Test R²': f"{r2:.4f}",
            'Test MAPE': f"{mape:.1f}%"
        })
        
        print(f"\n{name}:")
        print(f"   MAE: ₹{mae:.0f}")
        print(f"   R²: {r2:.4f}")
        print(f"   MAPE: {mape:.1f}%")
    
    results_df = pd.DataFrame(results)
    print("\n" + "-" * 60)
    print("SUMMARY")
    print("-" * 60)
    print(results_df.to_string(index=False))
    
    return results_df

def hyperparameter_tuning(X_train, y_train):
    """Hyperparameter tuning for best model"""
    from sklearn.model_selection import GridSearchCV
    
    print("\n" + "=" * 60)
    print(" HYPERPARAMETER TUNING")
    print("=" * 60)
    
    # Random Forest parameters
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [10, 15, 20],
        'min_samples_split': [2, 5, 10]
    }
    
    rf = RandomForestRegressor(random_state=42)
    
    grid_search = GridSearchCV(
        rf, param_grid, cv=5,
        scoring='neg_mean_absolute_error',
        n_jobs=-1
    )
    
    print("Searching for best parameters...")
    grid_search.fit(X_train, y_train)
    
    print(f"\n✅ Best parameters: {grid_search.best_params_}")
    print(f"✅ Best CV MAE: ₹{-grid_search.best_score_:.0f}")
    
    return grid_search.best_estimator_

def plot_feature_importance(model, feature_names):
    """Plot feature importance"""
    
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:10]
        
        plt.figure(figsize=(10, 6))
        plt.bar(range(len(indices)), importances[indices])
        plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45, ha='right')
        plt.xlabel('Features')
        plt.ylabel('Importance')
        plt.title('Feature Importance for Price Prediction')
        plt.tight_layout()
        plt.savefig('models/feature_importance.png', dpi=150)
        plt.show()
        
        print("\n📊 Feature Importance:")
        for i in indices:
            print(f"   {feature_names[i]}: {importances[i]:.4f}")
        
        return True
    return False

def save_best_model(model):
    """Save the best model"""
    joblib.dump(model, 'models/best_model.pkl')
    print(f"\n✅ Best model saved to models/best_model.pkl")

def main():
    """Main training pipeline"""
    
    print("=" * 60)
    print(" MODEL TRAINING PIPELINE")
    print("=" * 60)
    
    # Load data
    X_train, X_test, y_train, y_test, feature_cols = load_processed_data()
    
    # Train models
    results, trained_models = train_models(X_train, y_train)
    
    # Evaluate models
    eval_results = evaluate_models(trained_models, X_test, y_test)
    
    # Find best model (lowest MAE)
    best_model_name = eval_results.loc[eval_results['Test MAE'].str.replace('₹', '').astype(float).idxmin(), 'Model']
    best_model = trained_models[best_model_name]
    
    print(f"\n🏆 Best Model: {best_model_name}")
    
    # Hyperparameter tuning on best model
    tuned_model = hyperparameter_tuning(X_train, y_train)
    
    # Evaluate tuned model
    y_pred_tuned = tuned_model.predict(X_test)
    tuned_mae = mean_absolute_error(y_test, y_pred_tuned)
    print(f"\n✅ Tuned Model MAE: ₹{tuned_mae:.0f}")
    
    # Save best model (choose the better one)
    if tuned_mae < float(eval_results.loc[eval_results['Model'] == best_model_name, 'Test MAE'].iloc[0].replace('₹', '')):
        final_model = tuned_model
        print("✅ Using tuned model as final")
    else:
        final_model = best_model
        print("✅ Using original best model as final")
    
    save_best_model(final_model)
    
    # Plot feature importance
    plot_feature_importance(final_model, feature_cols)
    
    # Save evaluation results
    eval_results.to_csv('models/model_evaluation.csv', index=False)
    
    print("\n" + "=" * 60)
    print(" MODEL TRAINING COMPLETE!")
    print("=" * 60)
    print(f"📁 Best model saved to: models/best_model.pkl")
    print(f"📁 Evaluation results saved to: models/model_evaluation.csv")
    
    return final_model

if __name__ == "__main__":
    main()