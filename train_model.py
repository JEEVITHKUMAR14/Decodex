import pandas as pd
import numpy as np
import os
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor

# Features used in training
FEATURES = [
    'hour_sin', 'hour_cos', 'day_of_week', 'month_sin', 'month_cos', 
    'is_weekend', 'is_holiday', 'load_lag_2d', 'load_lag_3d', 
    'load_lag_1w', 'load_roll_mean_1d', 'load_roll_max_1d', 
    'temp', 'heat_index', 'humidity', 'is_peak'
]

def train_quantile_model(X, y, alpha, model_filename):
    print(f"Training model for quantile {alpha}...")
    model = HistGradientBoostingRegressor(
        loss='quantile', 
        quantile=alpha,
        max_iter=100, 
        learning_rate=0.1, 
        max_depth=7,
        random_state=42
    )
    model.fit(X, y)
    
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, f'models/{model_filename}')
    print(f"Model saved to models/{model_filename}")
    return model

if __name__ == "__main__":
    train_path = r"c:\Users\Public\Decodex\train_datasets\Preprocessed_Train.csv"
    train_df = pd.read_csv(train_path)
    X = train_df[FEATURES]
    y = train_df['target_load']
    
    for alpha in [0.45, 0.5, 0.53, 0.55, 0.60, 0.65, 0.667, 0.70, 0.75, 0.80, 0.85, 0.90]:
        train_quantile_model(X, y, alpha, f"model_q{int(alpha*1000)}.joblib")
