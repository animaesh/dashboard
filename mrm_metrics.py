import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

def calculate_psi(expected, actual, buckets=10, bucket_type='bins'):
    """
    Calculate the Population Stability Index (PSI) for a single variable.
    
    Args:
        expected (array-like): Reference distribution (e.g., training data or previous month).
        actual (array-like): Current distribution (e.g., current month).
        buckets (int): Number of buckets.
        bucket_type (str): 'bins' for equal width, 'quantiles' for equal frequency.
        
    Returns:
        float: The PSI value.
        pd.DataFrame: The breakdown of PSI by bucket.
    """
    
    def scale_range(input, min_val, max_val):
        input += -(np.min(input))
        input /= np.max(input) / (max_val - min_val)
        input += min_val
        return input

    breakpoints = np.arange(0, buckets + 1) / (buckets) * 100

    if bucket_type == 'quantiles':
        breakpoints = np.stack([np.percentile(expected, b) for b in breakpoints])
    elif bucket_type == 'bins':
        breakpoints = np.linspace(min(expected), max(expected), buckets + 1)
        
    # Handle edge case where breakpoints are not unique (e.g., many zeros)
    breakpoints = np.unique(breakpoints)
    
    expected_percents = np.histogram(expected, breakpoints)[0] / len(expected)
    actual_percents = np.histogram(actual, breakpoints)[0] / len(actual)

    # Avoid division by zero
    expected_percents = np.where(expected_percents == 0, 0.0001, expected_percents)
    actual_percents = np.where(actual_percents == 0, 0.0001, actual_percents)

    psi_values = (expected_percents - actual_percents) * np.log(expected_percents / actual_percents)
    psi = np.sum(psi_values)
    
    return psi

def calculate_auc(y_true, y_score):
    """
    Calculate Area Under the ROC Curve.
    """
    try:
        return roc_auc_score(y_true, y_score)
    except ValueError:
        return np.nan

def calculate_calibration(y_true, y_score, n_bins=10):
    """
    Calculate calibration metrics: Observed vs Expected by bin.
    
    Returns:
        pd.DataFrame: Calibration table with Avg Prob, Obs Rate, and Bin Count.
    """
    data = pd.DataFrame({'true': y_true, 'score': y_score})
    data['bin'] = pd.qcut(data['score'], q=n_bins, duplicates='drop')
    
    # Check if 'bin' was successfully created (might be NaN if not enough unique values)
    if 'bin' not in data.columns or data['bin'].isnull().all():
        # Fallback to cut if qcut fails
        data['bin'] = pd.cut(data['score'], bins=n_bins)

    grouped = data.groupby('bin', observed=True).agg(
        avg_score=('score', 'mean'),
        obs_rate=('true', 'mean'),
        count=('true', 'count')
    ).reset_index()
    
    grouped['bin'] = grouped['bin'].astype(str)
    return grouped
