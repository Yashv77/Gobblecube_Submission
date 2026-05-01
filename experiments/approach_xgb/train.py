import numpy as np
import pandas as pd
import xgboost as xgb
import pickle
import time
from pathlib import Path

DATA_DIR = Path("../data")
MODEL_PATH = Path("model_xgb_tuned.pkl")

FEATURES = [
    "pickup_zone", "dropoff_zone", "hour", "dow", "month", "passenger_count",
    "distance", "sin_hour", "cos_hour", "sin_dow", "cos_dow",
    "pu_lat", "pu_lon", "do_lat", "do_lon"
]

def engineer_features(df: pd.DataFrame, dist_matrix, zone_coords) -> pd.DataFrame:
    ts = pd.to_datetime(df["requested_at"])
    
    feat_df = pd.DataFrame({
        "pickup_zone":     df["pickup_zone"].astype("int32"),
        "dropoff_zone":    df["dropoff_zone"].astype("int32"),
        "hour":            ts.dt.hour.astype("int8"),
        "dow":             ts.dt.dayofweek.astype("int8"),
        "month":           ts.dt.month.astype("int8"),
        "passenger_count": df["passenger_count"].astype("int8"),
    })
    
    feat_df["sin_hour"] = np.sin(2 * np.pi * feat_df["hour"] / 24).astype("float32")
    feat_df["cos_hour"] = np.cos(2 * np.pi * feat_df["hour"] / 24).astype("float32")
    feat_df["sin_dow"] = np.sin(2 * np.pi * feat_df["dow"] / 7).astype("float32")
    feat_df["cos_dow"] = np.cos(2 * np.pi * feat_df["dow"] / 7).astype("float32")
    
    pu_zones = feat_df["pickup_zone"].values
    do_zones = feat_df["dropoff_zone"].values
    
    pu_zones_safe = np.where(pu_zones <= 265, pu_zones, 0)
    do_zones_safe = np.where(do_zones <= 265, do_zones, 0)
    
    distances = dist_matrix[pu_zones_safe, do_zones_safe]
    pu_lats = zone_coords[pu_zones_safe, 0]
    pu_lons = zone_coords[pu_zones_safe, 1]
    do_lats = zone_coords[do_zones_safe, 0]
    do_lons = zone_coords[do_zones_safe, 1]
            
    feat_df["distance"] = distances
    feat_df["pu_lat"] = pu_lats
    feat_df["pu_lon"] = pu_lons
    feat_df["do_lat"] = do_lats
    feat_df["do_lon"] = do_lons
    
    return feat_df[FEATURES]

def load_static_data():
    with open(DATA_DIR / "dist_matrix.pkl", "rb") as f:
        dist_matrix = pickle.load(f)
    zones_df = pd.read_csv(DATA_DIR / "zone_centroids.csv")
    zone_coords = np.zeros((266, 2), dtype=np.float32)
    for _, row in zones_df.iterrows():
        id_ = row['LocationID']
        if id_ <= 265:
            zone_coords[id_, 0] = row['lat']
            zone_coords[id_, 1] = row['lon']
    return dist_matrix, zone_coords

def main():
    print("Loading static data...")
    dist_matrix, zone_coords = load_static_data()
    
    print("Loading train/dev data...")
    train = pd.read_parquet(DATA_DIR / "train.parquet")
    dev = pd.read_parquet(DATA_DIR / "dev.parquet")
    
    print("Engineering features...")
    X_train = engineer_features(train, dist_matrix, zone_coords)
    y_train = train["duration_seconds"].to_numpy()
    X_dev = engineer_features(dev, dist_matrix, zone_coords)
    y_dev = dev["duration_seconds"].to_numpy()
    
    print("Training XGBoost Tuned...")
    model = xgb.XGBRegressor(
        n_estimators=500,
        max_depth=10,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        objective="reg:absoluteerror",
        eval_metric="mae",
        n_jobs=-1,
        random_state=42,
        early_stopping_rounds=20
    )
    
    t0 = time.time()
    model.fit(
        X_train, y_train, 
        eval_set=[(X_dev, y_dev)],
        verbose=50
    )
    print(f"  trained in {time.time() - t0:.0f}s")
    
    preds = model.predict(X_dev)
    mae = float(np.mean(np.abs(preds - y_dev)))
    print(f"\nDev MAE: {mae:.1f} seconds")
    
    with open(Path("model_xgb_bundle.pkl"), "wb") as f:
        pickle.dump({'model': model, 'dist_matrix': dist_matrix, 'zone_coords': zone_coords}, f)
    print(f"Saved model bundle to model_xgb_bundle.pkl")

if __name__ == "__main__":
    main()
