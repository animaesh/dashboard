import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_synthetic_data(n_rows=10000, start_date='2024-01-01', periods=12):
    """
    Generates synthetic data for credit card lending model monitoring.
    
    Args:
        n_rows (int): Number of rows per month.
        start_date (str): Start date for data generation.
        periods (int): Number of months to generate.
        
    Returns:
        pd.DataFrame: DataFrame containing the synthetic dataset.
    """
    
    np.random.seed(42)
    
    dates = pd.date_range(start=start_date, periods=periods, freq='MS')
    
    all_data = []
    
    for date in dates:
        # Simulate some drift over time
        drift_factor = (date.month - 1) * 0.01  # Slight drift measure
        
        # Features
        # Credit Score: Normal dist, slightly shifting down over time (simulating degradation)
        bureau_score = np.random.normal(700 - (drift_factor * 10), 50, n_rows)
        bureau_score = np.clip(bureau_score, 300, 850)
        
        # Income: Lognormal
        income = np.random.lognormal(mean=10.5, sigma=0.6, size=n_rows)
        
        # DTI: Beta dist scaled
        dti = np.random.beta(2, 5, n_rows) * 0.6 + (drift_factor * 0.05)
        
        # Utilization: Beta dist
        utilization = np.random.beta(2, 2, n_rows)
        
        # Inquiries: Poisson
        inquiries = np.random.poisson(lam=1 + drift_factor, size=n_rows)
        
        # Calculate True Probability of Default (PD) - Ground Truth
        # Log-odds relationship
        logit = (
            -0.02 * (bureau_score - 600) + 
            -0.00001 * (income - 50000) +
            5 * dti +
            3 * utilization + 
            0.5 * inquiries - 
            2 # Intercept
        )
        true_prob = 1 / (1 + np.exp(-logit))
        
        # Model Score (Predicted PD) - Add some noise/error to true prob
        # Simulate model being slightly mis-calibrated over time as well
        model_score_logit = logit + np.random.normal(0, 0.5, n_rows) + (drift_factor * 0.5) 
        model_score = 1 / (1 + np.exp(-model_score_logit))
        
        # Actual Default Outcome (Bernoulli)
        default_flag = np.random.binomial(1, true_prob)
        
        month_data = pd.DataFrame({
            'report_date': date,
            'bureau_score': bureau_score,
            'annual_income': income,
            'dti': dti,
            'utilization': utilization,
            'recent_inquiries': inquiries,
            'model_score': model_score,
            'default_flag': default_flag
        })
        
        all_data.append(month_data)
        
    df = pd.concat(all_data, ignore_index=True)
    
    # Add segments
    df['income_segment'] = pd.qcut(df['annual_income'], q=4, labels=['Low', 'Medium', 'High', 'Very High'])
    df['score_band'] = pd.cut(df['bureau_score'], bins=[300, 600, 660, 720, 780, 850], labels=['Deep Subprime', 'Subprime', 'Near Prime', 'Prime', 'Super Prime'])
    
    return df

if __name__ == "__main__":
    print("Generating synthetic data...")
    df = generate_synthetic_data()
    output_path = "credit_card_data.csv"
    df.to_csv(output_path, index=False)
    print(f"Data saved to {output_path}")
    print(df.head())
