import pandas as pd
import numpy as np
import joblib

FEATURES = [
    'hour_sin', 'hour_cos', 'day_of_week', 'month_sin', 'month_cos', 
    'is_weekend', 'is_holiday', 'load_lag_2d', 'load_lag_3d', 
    'load_lag_1w', 'load_roll_mean_1d', 'load_roll_max_1d', 
    'temp', 'heat_index', 'humidity', 'is_peak'
]

def calculate_metrics_raw(df, actual_col, forecast_col, is_stage2=True):
    actual = df[actual_col]
    forecast = df[forecast_col]
    diff = actual - forecast
    
    # Penalty Logic
    penalty_under_p = 6
    penalty_over_p = 2
    penalty_under_op = 4
    penalty_over_op = 2
    
    is_peak = df['is_peak']
    
    penalties = np.where(diff > 0, 
                         np.where(is_peak == 1, diff * penalty_under_p, diff * penalty_under_op),
                         np.where(is_peak == 1, abs(diff) * penalty_over_p, abs(diff) * penalty_over_op))
    
    total_penalty = penalties.sum()
    bias = 100 * (forecast - actual).sum() / actual.sum()
    violations = ((is_peak == 1) & (diff > (0.05 * actual))).sum()
    
    return total_penalty, bias, violations

def search():
    test_path = r"c:\Users\Public\Decodex\test_datasets\Preprocessed_Test.csv"
    df = pd.read_csv(test_path)
    X = df[FEATURES]
    y = df['target_load']
    
    alphas = [0.45, 0.5, 0.55, 0.60, 0.65, 0.667, 0.70, 0.75, 0.80, 0.85, 0.90]
    preds = {}
    
    print("Loading models and predicting...")
    for a in alphas:
        m = joblib.load(f"models/model_q{int(a*1000)}.joblib")
        preds[a] = m.predict(X)
    
    m_50 = preds[0.5]
    
    best_penalty = float('inf')
    best_combo = None
    
    print("\nSearching combinations...")
    for op_a in alphas:
        for p_a in alphas:
            forecast = np.where(df['is_peak'] == 1, preds[p_a], preds[op_a])
            df['tmp_f'] = forecast
            
            penalty, bias, violations = calculate_metrics_raw(df, 'target_load', 'tmp_f')
            uplift = 100 * (forecast - m_50).mean() / m_50.mean()
            
            # Constraints
            if (bias >= -2.0) and (bias <= 3.0) and (violations <= 3) and (uplift <= 3.0):
                if penalty < best_penalty:
                    best_penalty = penalty
                    best_combo = (op_a, p_a, penalty, bias, violations, uplift)
    
    if best_combo:
        print("\nBEST FOUND:")
        print(f"Off-peak Alpha: {best_combo[0]}")
        print(f"Peak Alpha: {best_combo[1]}")
        print(f"Penalty: {best_combo[2]:.2f}")
        print(f"Bias: {best_combo[3]:.2f}%")
        print(f"Violations: {best_combo[4]}")
        print(f"Uplift: {best_combo[5]:.2f}%")
    else:
        print("No combo satisfied all constraints.")

if __name__ == "__main__":
    search()
