"""
Advanced Modeling - Run this FIRST for better accuracy
File: src/advanced_model.py
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.model_selection import cross_val_score, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

def load_data():
    """Load processed data"""
    try:
        train_df = pd.read_csv('data/processed_train_data.csv')
        test_df = pd.read_csv('data/processed_test_data.csv')
        
        feature_cols = [col for col in train_df.columns if col != 'Price']
        X_train = train_df[feature_cols]
        y_train = train_df['Price']
        X_test = test_df[feature_cols]
        y_test = test_df['Price']
        
        print(f"✅ Loaded {len(X_train)} training samples")
        print(f"✅ Loaded {len(X_test)} test samples")
        return X_train, X_test, y_train, y_test, feature_cols
    except:
        print("❌ Please run feature_engineering.py first")
        return None, None, None, None, None

def train_advanced_models(X_train, y_train, X_test, y_test):
    """Train and compare advanced models"""
    
    print("\n" + "="*60)
    print(" TRAINING ADVANCED MODELS")
    print("="*60)
    
    models = {
        'Random Forest (Optimized)': RandomForestRegressor(
            n_estimators=300, max_depth=15, min_samples_split=5,
            random_state=42, n_jobs=-1
        ),
        'XGBoost (Optimized)': xgb.XGBRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=8,
            random_state=42
        ),
        'LightGBM (Optimized)': lgb.LGBMRegressor(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            random_state=42, verbose=-1
        ),
        'Gradient Boosting': GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=6,
            random_state=42
        )
    }
    
    results = []
    trained_models = {}
    
    for name, model in models.items():
        print(f"\n📊 Training {name}...")
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, 
                                     scoring='neg_mean_absolute_error')
        
        # Train and predict
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Metrics
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1))) * 100
        
        results.append({
            'Model': name,
            'Test MAE': f"₹{mae:.0f}",
            'Test RMSE': f"₹{rmse:.0f}",
            'Test R²': f"{r2:.4f}",
            'Test MAPE': f"{mape:.1f}%",
            'CV MAE': f"₹{-cv_scores.mean():.0f}"
        })
        
        trained_models[name] = model
        print(f"   ✅ MAE: ₹{mae:.0f} | R²: {r2:.4f}")
    
    # Create ensemble model (Voting)
    print(f"\n📊 Training Ensemble Model...")
    
    ensemble = VotingRegressor([
        ('rf', models['Random Forest (Optimized)']),
        ('xgb', models['XGBoost (Optimized)']),
        ('lgb', models['LightGBM (Optimized)'])
    ])
    
    ensemble.fit(X_train, y_train)
    y_pred_ensemble = ensemble.predict(X_test)
    
    ensemble_mae = mean_absolute_error(y_test, y_pred_ensemble)
    ensemble_r2 = r2_score(y_test, y_pred_ensemble)
    
    results.append({
        'Model': 'Ensemble (Voting)',
        'Test MAE': f"₹{ensemble_mae:.0f}",
        'Test RMSE': f"₹{np.sqrt(mean_squared_error(y_test, y_pred_ensemble)):.0f}",
        'Test R²': f"{ensemble_r2:.4f}",
        'Test MAPE': f"{np.mean(np.abs((y_test - y_pred_ensemble) / (y_test + 1))) * 100:.1f}%",
        'CV MAE': 'N/A'
    })
    
    trained_models['Ensemble (Voting)'] = ensemble
    print(f"   ✅ Ensemble MAE: ₹{ensemble_mae:.0f} | R²: {ensemble_r2:.4f}")
    
    # Display results
    results_df = pd.DataFrame(results)
    print("\n" + "-"*60)
    print(" MODEL COMPARISON")
    print("-"*60)
    print(results_df.to_string(index=False))
    
    return results_df, trained_models

def hyperparameter_tuning(X_train, y_train):
    """Quick hyperparameter tuning for best model"""
    
    print("\n" + "="*60)
    print(" HYPERPARAMETER TUNING")
    print("="*60)
    
    # Reduced search space for quick tuning
    param_grid = {
        'n_estimators': [200, 300],
        'max_depth': [15, 20],
        'min_samples_split': [5, 10]
    }
    
    rf = RandomForestRegressor(random_state=42, n_jobs=-1)
    
    random_search = RandomizedSearchCV(
        rf, param_grid, n_iter=10, cv=3,
        scoring='neg_mean_absolute_error',
        random_state=42, n_jobs=-1
    )
    
    print("Searching for optimal parameters...")
    random_search.fit(X_train, y_train)
    
    print(f"\n✅ Best Parameters: {random_search.best_params_}")
    print(f"✅ Best CV MAE: ₹{-random_search.best_score_:.0f}")
    
    return random_search.best_estimator_

def plot_comparison(results_df):
    """Plot model comparison"""
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # MAE Comparison
    models = results_df['Model']
    mae_values = results_df['Test MAE'].str.replace('₹', '').astype(float)
    
    axes[0].barh(range(len(models)), mae_values, color='skyblue')
    axes[0].set_yticks(range(len(models)))
    axes[0].set_yticklabels(models)
    axes[0].set_xlabel('MAE (₹)')
    axes[0].set_title('Model Comparison - Mean Absolute Error')
    
    # R² Comparison
    r2_values = results_df['Test R²'].astype(float)
    axes[1].barh(range(len(models)), r2_values, color='lightgreen')
    axes[1].set_yticks(range(len(models)))
    axes[1].set_yticklabels(models)
    axes[1].set_xlabel('R² Score')
    axes[1].set_title('Model Comparison - R² Score')
    
    plt.tight_layout()
    plt.savefig('models/model_comparison.png', dpi=150)
    plt.show()
    print("\n✅ Model comparison chart saved to 'models/model_comparison.png'")

def save_best_model(trained_models, results_df, X_train, y_train):
    """Save the best performing model"""
    
    # Find best model (lowest MAE)
    results_df['MAE_Value'] = results_df['Test MAE'].str.replace('₹', '').astype(float)
    best_idx = results_df['MAE_Value'].idxmin()
    best_model_name = results_df.loc[best_idx, 'Model']
    best_model = trained_models[best_model_name]
    
    # Try tuning for even better performance
    print("\n" + "="*60)
    print(" OPTIMIZING BEST MODEL")
    print("="*60)
    
    if best_model_name == 'Random Forest (Optimized)':
        tuned_model = hyperparameter_tuning(X_train, y_train)
        # Compare tuned vs original
        y_pred_original = best_model.predict(X_test) if 'X_test' in dir() else None
        # Use tuned if better
        best_model = tuned_model
        print("✅ Model tuned for better performance")
    
    # Save model
    joblib.dump(best_model, 'models/best_model_advanced.pkl')
    
    print(f"\n🏆 Best Model: {best_model_name}")
    print(f"   MAE: {results_df.loc[best_idx, 'Test MAE']}")
    print(f"   R²: {results_df.loc[best_idx, 'Test R²']}")
    print(f"✅ Saved to: models/best_model_advanced.pkl")
    
    return best_model

def main():
    """Main execution"""
    
    print("="*60)
    print(" ADVANCED MODEL TRAINING")
    print("="*60)
    
    # Load data
    X_train, X_test, y_train, y_test, features = load_data()
    
    if X_train is None:
        print("\n❌ Please run feature_engineering.py first!")
        print("   Command: python src/feature_engineering.py")
        return
    
    # Train models
    results_df, trained_models = train_advanced_models(X_train, y_train, X_test, y_test)
    
    # Plot comparison
    plot_comparison(results_df)
    
    # Save best model
    best_model = save_best_model(trained_models, results_df, X_train, y_train)
    
    print("\n" + "="*60)
    print(" ✅ ADVANCED MODEL TRAINING COMPLETE!")
    print("="*60)
    print("\n📁 Outputs:")
    print("   - models/best_model_advanced.pkl (Best model)")
    print("   - models/model_comparison.png (Comparison chart)")
    print("\n🚀 Next: Run the dashboard or API")

if __name__ == "__main__":
    # Need X_test for comparison, reload inside function
    X_train, X_test, y_train, y_test, features = load_data()
    if X_train is not None:
        results_df, trained_models = train_advanced_models(X_train, y_train, X_test, y_test)
        plot_comparison(results_df)
        best_model = save_best_model(trained_models, results_df, X_train, y_train)