import numpy as np
import pandas as pd
import xgboost as xgb
import shap
import matplotlib.pyplot as plt

def generate_synthetic_data(n_samples=1000, split_ratio=0.8, signal_features=5, noise_features=5):
    """
    Generates synthetic time series data.
    - 5 Signal features (drivers)
    - 5 Random features (noise)
    - Introduces a structural shift in the signal features for the out-of-sample period
      to ensure there is a 'change' to explain.
    """
    np.random.seed(42)
    dates = pd.date_range(start='2023-01-01', periods=n_samples, freq='D')
    
    # Generate random data for all 10 features
    n_features = signal_features + noise_features
    X = np.random.randn(n_samples, n_features)
    feature_names = [f'feature_{i}' for i in range(n_features)]
    
    # DataFrame
    df = pd.DataFrame(X, columns=feature_names, index=dates)
    
    # Define coefficients for signal features (linear relationship for simplicity in generation, 
    # but model will be XGBoost)
    coefficients = np.zeros(n_features)
    # Give weight to first 5 features
    coefficients[:signal_features] = np.random.uniform(2, 5, signal_features) * [1 if i%2==0 else -1 for i in range(signal_features)]
    
    # Calculate initial target
    noise = np.random.randn(n_samples) * 0.5
    y = np.dot(X, coefficients) + noise
    
    # --- Introduces Shift in Out of Sample ---
    # Determine split point
    split_idx = int(n_samples * split_ratio)
    
    # Shift the values of the first 2 signal features in the OOS period
    # This simulates a "driver" changing its behavior, causing the target to change.
    # Feature 0: Increase mean by 2
    df.iloc[split_idx:, 0] += 2.0
    # Feature 1: Decrease mean by 1.5
    df.iloc[split_idx:, 1] -= 1.5
    
    # Recalculate y for the shifted data to ensure ground truth consistency
    # (Assuming the relationship stays the same, but input data changes)
    X_shifted = df.values
    y = np.dot(X_shifted, coefficients) + noise
    
    df['target'] = y
    
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    
    print(f"Data Generated: {n_samples} samples.")
    print(f"Training Range: {train_df.index.min().date()} to {train_df.index.max().date()}")
    print(f"Test Range:     {test_df.index.min().date()} to {test_df.index.max().date()}")
    print("OOS Shift applied to Feature_0 (+2.0) and Feature_1 (-1.5)")
    
    return train_df, test_df, feature_names

def train_model(train_df, feature_names):
    """Trains an XGBoost regressor."""
    X_train = train_df[feature_names]
    y_train = train_df['target']
    
    model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, max_depth=4, random_state=42)
    model.fit(X_train, y_train)
    
    score = model.score(X_train, y_train)
    print(f"Model Training R2 Score: {score:.4f}")
    
    return model

def explain_drivers(model, train_df, test_df, feature_names):
    """
    1. Calculates SHAP values.
    2. Identifies key features (global importance).
    3. Produces a waterfall explanations for the CHANGE in target variable
       (Test Average - Train Average).
    """
    
    # 1. SHAP Explainer
    explainer = shap.Explainer(model)
    
    # Calculate SHAP values for both Train and Test sets
    # (Using a sample of background data if dataset is huge, but here it's small)
    shap_values_train = explainer(train_df[feature_names])
    shap_values_test = explainer(test_df[feature_names])
    
    # 2. Key Features (Global Importance on Training Data)
    # Mean absolute SHAP value per feature
    # shap_values_train.values is (n_samples, n_features)
    mean_abs_shap = np.mean(np.abs(shap_values_train.values), axis=0)
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Mean_SHAP': mean_abs_shap
    }).sort_values('Mean_SHAP', ascending=False)
    
    print("\nTop 5 Drivers (Training Window Importance):")
    print(importance_df.head(5))
    
    # 3. Drivers of Change Waterfall (Train vs Test)
    # Concept: Average Prediction Test - Average Prediction Train
    #        = Sum(Average SHAP Test - Average SHAP Train)
    
    avg_pred_train = shap_values_train.values.sum(axis=1).mean() + explainer.expected_value
    avg_pred_test = shap_values_test.values.sum(axis=1).mean() + explainer.expected_value
    
    print(f"\nAverage Target (Train): {avg_pred_train:.4f}")
    print(f"Average Target (Test):  {avg_pred_test:.4f}")
    print(f"Delta to Explain:       {avg_pred_test - avg_pred_train:.4f}")
    
    # Calculate the contribution of each feature to the delta
    # Delta_Feature_i = Mean(SHAP_i_Test) - Mean(SHAP_i_Train)
    
    mean_shap_train = np.mean(shap_values_train.values, axis=0)
    mean_shap_test = np.mean(shap_values_test.values, axis=0)
    
    drivers_of_change = mean_shap_test - mean_shap_train
    
    # Prepare data for Waterfall Plot
    # SHAP's waterfall plot expects a single instance explanation object.
    # We can perform a "hack" to construct a synthetic Explanation object 
    # that represents the transition from Mean_Train to Mean_Test.
    
    # Base value: Train Average Prediction
    # SHAP values: The computed differences
    
    # We construct a custom Explanation object
    # The 'values' will be the drivers_of_change
    # The 'base_values' will be avg_pred_train
    # The 'data' is irrelevant for the plot but we need shape
    
    explanation = shap.Explanation(
        values=drivers_of_change,
        base_values=avg_pred_train,
        data=np.zeros(len(feature_names)), # Dummy data
        feature_names=feature_names
    )
    
    # Ensure matplotlib figure is active
    plt.figure(figsize=(10, 6))
    plt.title("Drivers of Change: Training vs Out-of-Sample")
    shap.plots.waterfall(explanation, show=False, max_display=10)
    plt.tight_layout()
    plt.savefig('drivers_waterfall.png')
    print("Waterfall chart saved to 'drivers_waterfall.png'")
    
    return importance_df, drivers_of_change

def run_pipeline():
    print("--- Starting Pipeline ---")
    train_df, test_df, fe_cols = generate_synthetic_data()
    model = train_model(train_df, fe_cols)
    explain_drivers(model, train_df, test_df, fe_cols)
    print("--- Pipeline Complete ---")

if __name__ == "__main__":
    run_pipeline()
