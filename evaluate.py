import pandas as pd
import numpy as np
import os
import joblib

FEATURES = [
    'hour_sin', 'hour_cos', 'day_of_week', 'month_sin', 'month_cos', 
    'is_weekend', 'is_holiday', 'load_lag_2d', 'load_lag_3d', 
    'load_lag_1w', 'load_roll_mean_1d', 'load_roll_max_1d', 
    'temp', 'heat_index', 'humidity', 'is_peak'
]

def calculate_metrics(df, actual_col, forecast_col, is_stage2=False):
    actual = df[actual_col]
    forecast = df[forecast_col]
    
    # Deviations
    df['diff'] = actual - forecast
    
    # Penalty Calculation
    def get_penalty(row):
        is_peak = row['is_peak']
        diff = row['diff']
        
        # Penalties:
        # Actual > Forecast (Under-forecast): Penalty_Under
        # Forecast > Actual (Over-forecast): Penalty_Over
        
        if is_stage2 and is_peak:
            # Stage 2 Peak: Under 6, Over 2
            penalty_under = 6
            penalty_over = 2
        else:
            # Off-peak or Stage 1: Under 4, Over 2
            penalty_under = 4
            penalty_over = 2
            
        if diff > 0: # Under-forecast
            return diff * penalty_under
        else: # Over-forecast
            return abs(diff) * penalty_over

    df['penalty'] = df.apply(get_penalty, axis=1)
    
    # Mandatory Metrics
    total_penalty = df['penalty'].sum()
    peak_penalty = df[df['is_peak'] == 1]['penalty'].sum()
    off_peak_penalty = df[df['is_peak'] == 0]['penalty'].sum()
    
    # Overall bias = 100 * sum(forecast - actual) / sum(actual)
    bias = 100 * (forecast - actual).sum() / actual.sum()
    
    # 95th percentile absolute deviation (kW)
    abs_dev_95 = np.percentile(np.abs(df['diff']), 95)
    
    # Stage 3 Reliability Constraint Checker
    # Underestimation > 5% of actual must be <= 3 intervals
    rel_count = (df['is_peak'] == 1) & (df['diff'] > (0.05 * actual))
    num_violations = rel_count.sum()
    
    return {
        "Total Penalty (INR)": total_penalty,
        "Peak Penalty (INR)": peak_penalty,
        "Off-peak Penalty (INR)": off_peak_penalty,
        "Bias (%)": bias,
        "95th Pctl Abs Dev (kW)": abs_dev_95,
        "Peak Reliability Violations (>5% under)": num_violations
    }

def run_evaluation(data_path, run_name):
    print(f"--- Running Evaluation: {run_name} ---")
    df = pd.read_csv(data_path)
    X = df[FEATURES]
    y = df['target_load']
    
    # Load Models
    m_baseline = joblib.load('models/model_baseline_q667.joblib')
    m_offpeak = joblib.load('models/model_offpeak_q54.joblib')
    m_peak = joblib.load('models/model_peak_q85.joblib')
    m_50 = joblib.load('models/model_median_q50.joblib')
    
    # Generate Forecasts
    df['pred_baseline'] = m_baseline.predict(X)
    df['pred_offpeak'] = m_offpeak.predict(X)
    df['pred_peak'] = m_peak.predict(X)
    df['pred_median'] = m_50.predict(X)
    
    # Stage 1: Naive (all q667)
    df['forecast_s1'] = df['pred_baseline']
    
    # Stage 2/3 Strategy: 
    # Use q85 for Peak to satisfy reliability constraint
    # Use q54 for Off-peak to satisfy bias constraint
    df['forecast_s3'] = np.where(df['is_peak'] == 1, df['pred_peak'], df['pred_offpeak'])
    
    # Stage 1 Results (Under ₹4, Over ₹2)
    s1_res = calculate_metrics(df.copy(), 'target_load', 'forecast_s1', is_stage2=False)
    
    # Stage 2 Results (Under ₹6 peak / ₹4 off-peak, Over ₹2)
    s2_res = calculate_metrics(df.copy(), 'target_load', 'forecast_s1', is_stage2=True)
    
    # Stage 3 Results (Optimized Strategy, Escalated Penalties)
    s3_res = calculate_metrics(df.copy(), 'target_load', 'forecast_s3', is_stage2=True)
    
    print("\n--- STAGE 1 (Baseline: q667 and S1 penalties) ---")
    for k, v in s1_res.items(): print(f"{k}: {v:.2f}")
    
    print("\n--- STAGE 2 (Baseline: q667 and S2 penalties) ---")
    for k, v in s2_res.items(): print(f"{k}: {v:.2f}")
    
    print("\n--- STAGE 3 (Optimized: Peak q85 / Off-peak q55 and S2 penalties) ---")
    for k, v in s3_res.items(): print(f"{k}: {v:.2f}")
    
    # Uplift check
    df['uplift'] = (df['forecast_s3'] - df['pred_median']) / df['pred_median']
    avg_uplift = df['uplift'].mean() * 100
    print(f"\nAverage Forecast Uplift: {avg_uplift:.2f}% (Limit: 3%)")
    
    # Verification of constraints
    passed = (s3_res['Bias (%)'] >= -2.0) and (s3_res['Bias (%)'] <= 3.0) and \
             (s3_res['Peak Reliability Violations (>5% under)'] <= 3) and \
             (avg_uplift <= 3.0)
             
    if passed:
        print("\nALL STAGE 3 CONSTRAINTS SATISFIED!")
    else:
        print("\nSTAGE 3 CONSTRAINTS VIOLATED. CHECK METRICS.")

if __name__ == "__main__":
    test_path = r"c:\Users\Public\Decodex\test_datasets\Preprocessed_Test.csv"
    run_evaluation(test_path, "Test Set Performance")
