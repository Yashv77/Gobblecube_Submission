import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import KFold
import pickle
import time
from pathlib import Path

DATA_DIR = Path("../data")

import holidays

us_holidays = holidays.US(state='NY')

def load_static():
    with open(DATA_DIR / "dist_matrix.pkl", "rb") as f:
        dist_matrix = pickle.load(f)
    zones_df = pd.read_csv(DATA_DIR / "zone_centroids.csv")
    zone_coords = np.zeros((266, 2), dtype=np.float32)
    
    # Map borough to integer
    borough_names = zones_df['borough'].unique()
    borough_map = {name: i for i, name in enumerate(borough_names)}
    zone_boroughs = np.zeros(266, dtype=np.int8)
    
    for _, row in zones_df.iterrows():
        id_ = row['LocationID']
        if id_ <= 265:
            zone_coords[id_, 0] = row['lat']
            zone_coords[id_, 1] = row['lon']
            zone_boroughs[id_] = borough_map.get(row['borough'], 0)
            
    return dist_matrix, zone_coords, zone_boroughs

def get_base_features(df: pd.DataFrame, dist_matrix, zone_coords, zone_boroughs) -> pd.DataFrame:
    ts = pd.to_datetime(df["requested_at"])
    
    # Precompute holidays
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
    
    feat_df["pu_borough"] = zone_boroughs[pu_zones_safe]
    feat_df["do_borough"] = zone_boroughs[do_zones_safe]
    
    return feat_df

def run_experiment(X_train, y_train, X_dev, y_dev, categorical_features):
    model = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.1,
        num_leaves=63,
        objective="regression_l1",
        n_jobs=-1,
        random_state=42
    )
    
    model.fit(
        X_train, y_train,
        categorical_feature=categorical_features,
    )
    
    preds = model.predict(X_dev)
    mae = float(np.mean(np.abs(preds - y_dev)))
    return mae

def add_target_encoding(X_train, y_train, X_dev, col_name="target_enc"):
    # Group by PU, DO, Hour
    X_train["target"] = y_train
    
    # 1. Calculate global means on train
    group_means = X_train.groupby(["pickup_zone", "dropoff_zone", "hour"])["target"].mean().reset_index()
    group_means.rename(columns={"target": col_name}, inplace=True)
    
    # 2. OOF encoding for train
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    X_train[col_name] = np.nan
    for tr_idx, val_idx in kf.split(X_train):
        X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
        fold_means = X_tr.groupby(["pickup_zone", "dropoff_zone", "hour"])["target"].mean().reset_index()
        fold_means.rename(columns={"target": "fold_mean"}, inplace=True)
        
        val_merged = X_val.merge(fold_means, on=["pickup_zone", "dropoff_zone", "hour"], how="left")
        X_train.iloc[val_idx, X_train.columns.get_loc(col_name)] = val_merged["fold_mean"].values
        
    global_mean = y_train.mean()
    X_train[col_name].fillna(global_mean, inplace=True)
    X_train.drop(columns=["target"], inplace=True)
    
    # 3. Apply global mean to dev
    X_dev = X_dev.merge(group_means, on=["pickup_zone", "dropoff_zone", "hour"], how="left")
    X_dev[col_name].fillna(global_mean, inplace=True)
    
    return X_train, X_dev

def main():
    print("Loading data...")
    dist_matrix, zone_coords, zone_boroughs = load_static()
    train = pd.read_parquet(DATA_DIR / "sample_1M.parquet")
    dev = pd.read_parquet(DATA_DIR / "dev.parquet")
    
    y_train = train["duration_seconds"].values
    y_dev = dev["duration_seconds"].values
    
    print("Engineering features with holidays and boroughs...")
    X_train = get_base_features(train, dist_matrix, zone_coords, zone_boroughs)
    X_dev = get_base_features(dev, dist_matrix, zone_coords, zone_boroughs)
    cat_feats = ["pickup_zone", "dropoff_zone", "hour", "dow", "month", "is_holiday", "pu_borough", "do_borough"]
    
    mae = run_experiment(X_train.copy(), y_train, X_dev.copy(), y_dev, cat_feats)
    print(f"Holidays + Boroughs feature MAE: {mae:.2f}")

if __name__ == "__main__":
    main()
