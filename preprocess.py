import pandas as pd
import numpy as np
import os
from datetime import datetime

def get_holidays_india(years):
    # Basic Indian holidays (Gazetted)
    # This list is not exhaustive but captures main ones.
    holidays = []
    for year in years:
        holidays.extend([
            f"{year}-01-26", # Republic Day
            f"{year}-08-15", # Independence Day
            f"{year}-10-02", # Gandhi Jayanti
            f"{year}-12-25", # Christmas
            # Variable ones should ideally be calculated, but fixed ones are a start.
        ])
    return pd.to_datetime(holidays)

def preprocess_data(load_path, weather_path, output_path):
    print(f"Loading data from {load_path} and {weather_path}...")
    load_df = pd.read_csv(load_path)
    weather_df = pd.read_csv(weather_path)

    # Convert DATETIME to datetime objects
    date_format = "%d%b%Y:%H:%M:%S"
    load_df['DATETIME'] = pd.to_datetime(load_df['DATETIME'], format=date_format)
    weather_df['DATETIME'] = pd.to_datetime(weather_df['DATETIME'], format=date_format)

    # Merge on DATETIME
    df = pd.merge(load_df, weather_df, on='DATETIME', how='inner')
    df = df.sort_values('DATETIME')

    # 1. TIME FEATURES
    df['hour'] = df['DATETIME'].dt.hour
    df['day_of_week'] = df['DATETIME'].dt.dayofweek
    df['month'] = df['DATETIME'].dt.month
    df['year'] = df['DATETIME'].dt.year
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    # Trig time encoding
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['month_sin'] = np.sin(2 * np.pi * (df['month'] - 1) / 12)
    df['month_cos'] = np.cos(2 * np.pi * (df['month'] - 1) / 12)

    # 2. HOLIDAY FLAG
    holiday_dates = get_holidays_india(df['year'].unique())
    df['is_holiday'] = df['DATETIME'].dt.normalize().isin(holiday_dates).astype(int)

    # 3. LAGGED FEATURES (No leakage!)
    # Target = LOAD at T
    # Horizon = 2 days = 192 intervals (15-min each)
    # Available info at T-192 is used to predict T.
    # So Load_Lag_1 = Load(T-192), Load_Lag_2 = Load(T-193)...
    horizon = 192

    df['load_lag_2d'] = df['LOAD'].shift(horizon)
    df['load_lag_3d'] = df['LOAD'].shift(horizon + 96)
    df['load_lag_1w'] = df['LOAD'].shift(672) # 7 days * 96 intervals/day

    # Rolling window stats on historical load available at prediction time (T-192)
    # We shift by horizon, then roll.
    df['load_roll_mean_1d'] = df['LOAD'].shift(horizon).rolling(window=96).mean()
    df['load_roll_max_1d'] = df['LOAD'].shift(horizon).rolling(window=96).max()

    # 4. WEATHER FEATURES (Available at prediction time, assuming 2-day forecast is available)
    # Usually we would use weather forecasts. For baseline, we use actuals.
    # Note: Using actual weather at T is assuming a perfect weather forecast for T.
    # This is standard for Stage 1.
    df['temp'] = df['ACT_TEMP']
    df['heat_index'] = df['ACT_HEAT_INDEX']
    df['humidity'] = df['ACT_HUMIDITY']
    
    # 5. PEAK HOUR FLAG (For risk strategy)
    # Peak Hours: 6:00 PM – 10:00 PM (18:00 - 22:00)
    df['is_peak'] = ((df['hour'] >= 18) & (df['hour'] < 22)).astype(int)

    # 6. TARGET
    df['target_load'] = df['LOAD']

    # Drop rows with NaN (due to shifting/rolling)
    # Biggest shift is 672 intervals (7 days)
    df = df.dropna().reset_index(drop=True)

    print(f"Preprocessed data shape: {df.shape}")
    df.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")

if __name__ == "__main__":
    train_load_path = r"c:\Users\Public\Decodex\train_datasets\Electric_Load_Data_Train.csv"
    train_weather_path = r"c:\Users\Public\Decodex\train_datasets\External_Factor_Data_Train.csv"
    test_load_path = r"c:\Users\Public\Decodex\test_datasets\Electric_Load_Data_Test.csv"
    test_weather_path = r"c:\Users\Public\Decodex\test_datasets\External_Factor_Data_Test.csv"
    
    # Concatenate for full lag availability
    all_load = pd.concat([pd.read_csv(train_load_path), pd.read_csv(test_load_path)]).drop_duplicates('DATETIME')
    all_weather = pd.concat([pd.read_csv(train_weather_path), pd.read_csv(test_weather_path)]).drop_duplicates('DATETIME')
    
    tmp_load = "c:\\Users\\Public\\Decodex\\tmp_load.csv"
    tmp_weather = "c:\\Users\\Public\\Decodex\\tmp_weather.csv"
    
    all_load.to_csv(tmp_load, index=False)
    all_weather.to_csv(tmp_weather, index=False)
    
    full_output = "c:\\Users\\Public\\Decodex\\Preprocessed_Full.csv"
    preprocess_data(tmp_load, tmp_weather, full_output)
    
    # Split back into train and test
    full_df = pd.read_csv(full_output)
    # Train dates: 1-Apr-2013 to 30-Apr-2021
    # Test dates start 1-May-2021
    full_df['DATETIME'] = pd.to_datetime(full_df['DATETIME'])
    train_part = full_df[full_df['DATETIME'] <= '2021-04-30 23:45:00']
    test_part = full_df[full_df['DATETIME'] >= '2021-05-01 00:00:00']
    
    train_part.to_csv("c:\\Users\\Public\\Decodex\\train_datasets\\Preprocessed_Train.csv", index=False)
    test_part.to_csv("c:\\Users\\Public\\Decodex\\test_datasets\\Preprocessed_Test.csv", index=False)
    
    print(f"Final Train size: {train_part.shape}")
    print(f"Final Test size: {test_part.shape}")
    
    # Cleanup
    os.remove(tmp_load)
    os.remove(tmp_weather)
    os.remove(full_output)
