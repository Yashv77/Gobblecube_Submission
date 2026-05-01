import optuna
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
import time
import holidays

DATA_DIR = Path("../data")
us_holidays = holidays.US(state='NY')

FEATURES = [
    "pickup_zone", "dropoff_zone", "hour", "dow", "month", "passenger_count",
    "distance", "sin_hour", "cos_hour", "sin_dow", "cos_dow",
    "pu_lat", "pu_lon", "do_lat", "do_lon", "is_holiday"
]

def engineer_features(df: pd.DataFrame, dist_matrix, zone_coords) -> pd.DataFrame:
    ts = pd.to_datetime(df["requested_at"])
    dates = ts.dt.date
    is_holiday = dates.apply(lambda x: x in us_holidays).astype("int8")
    
    feat_df = pd.DataFrame({
        "pickup_zone":     df["pickup_zone"].astype("int32"),
        "dropoff_zone":    df["dropoff_zone"].astype("int32"),
        "hour":            ts.dt.hour.astype("int8"),
        "dow":             ts.dt.dayofweek.astype("int8"),
        "month":           ts.dt.month.astype("int8"),
        "passenger_count": df["passenger_count"].astype("int8"),
        "is_holiday":      is_holiday,
    })
    
    feat_df["sin_hour"] = np.sin(2 * np.pi * feat_df["hour"] / 24).astype("float32")
    feat_df["cos_hour"] = np.cos(2 * np.pi * feat_df["hour"] / 24).astype("float32")
    feat_df["sin_dow"] = np.sin(2 * np.pi * feat_df["dow"] / 7).astype("float32")
    feat_df["cos_dow"] = np.cos(2 * np.pi * feat_df["dow"] / 7).astype("float32")
    
    pu_zones = feat_df["pickup_zone"].values
    do_zones = feat_df["dropoff_zone"].values
    
    pu_zones_safe = np.where(pu_zones <= 265, pu_zones, 0)
    do_zones_safe = np.where(do_zones <= 265, do_zones, 0)
    
    feat_df["distance"] = dist_matrix[pu_zones_safe, do_zones_safe]
    feat_df["pu_lat"] = zone_coords[pu_zones_safe, 0]
    feat_df["pu_lon"] = zone_coords[pu_zones_safe, 1]
    feat_df["do_lat"] = zone_coords[do_zones_safe, 0]
    feat_df["do_lon"] = zone_coords[do_zones_safe, 1]
    
    return feat_df[FEATURES]

import pickle
with open(DATA_DIR / "dist_matrix.pkl", "rb") as f:
    dist_matrix = pickle.load(f)
zones_df = pd.read_csv(DATA_DIR / "zone_centroids.csv")
zone_coords = np.zeros((266, 2), dtype=np.float32)
for _, row in zones_df.iterrows():
    id_ = row['LocationID']
    if id_ <= 265:
        zone_coords[id_, 0] = row['lat']
        zone_coords[id_, 1] = row['lon']

print("Loading data...")
train = pd.read_parquet(DATA_DIR / "sample_1M.parquet")
dev = pd.read_parquet(DATA_DIR / "dev.parquet")

X_train = engineer_features(train, dist_matrix, zone_coords)
y_train = train["duration_seconds"].to_numpy()
X_dev = engineer_features(dev, dist_matrix, zone_coords)
y_dev = dev["duration_seconds"].to_numpy()

def objective(trial):
    params = {
        'n_estimators': 500,
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 31, 255),
        'max_depth': trial.suggest_int('max_depth', 8, 15),
        'min_child_samples': trial.suggest_int('min_child_samples', 20, 100),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'objective': 'regression_l1',
        'n_jobs': -1,
        'random_state': 42
    }
    
    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_train, y_train,
        categorical_feature=["pickup_zone", "dropoff_zone", "hour", "dow", "month"]
    )
    
    preds = model.predict(X_dev)
    mae = np.mean(np.abs(preds - y_dev))
    return mae

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=10)

print("Best Trial:")
print(study.best_trial.value)
print("Best Params:")
print(study.best_trial.params)
