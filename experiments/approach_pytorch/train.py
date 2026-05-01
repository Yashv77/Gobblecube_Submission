import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pickle
import time
from pathlib import Path

DATA_DIR = Path("../data")
BUNDLE_PATH = Path("model_pytorch_bundle.pkl")
MODEL_WEIGHTS_PATH = Path("model_pytorch.pth")

class ETAMLP(nn.Module):
    def __init__(self):
        super().__init__()
        # Embeddings: zone max 266, hour max 24, dow max 7, month max 13
        self.pu_emb = nn.Embedding(266, 16)
        self.do_emb = nn.Embedding(266, 16)
        self.hour_emb = nn.Embedding(24, 8)
        self.dow_emb = nn.Embedding(7, 4)
        
        self.mlp = nn.Sequential(
            nn.Linear(54, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
        
    def forward(self, cat_x, cont_x):
        pu = self.pu_emb(cat_x[:, 0])
        do = self.do_emb(cat_x[:, 1])
        hour = self.hour_emb(cat_x[:, 2])
        dow = self.dow_emb(cat_x[:, 3])
        
        x = torch.cat([pu, do, hour, dow, cont_x], dim=1)
        return self.mlp(x).squeeze()

def engineer_features_torch(df: pd.DataFrame, dist_matrix, zone_coords):
    ts = pd.to_datetime(df["requested_at"])
    
    n_rows = len(df)
    cat_features = np.zeros((n_rows, 4), dtype=np.int64)
    cat_features[:, 0] = np.clip(df["pickup_zone"].values, 0, 265)
    cat_features[:, 1] = np.clip(df["dropoff_zone"].values, 0, 265)
    cat_features[:, 2] = ts.dt.hour.values
    cat_features[:, 3] = ts.dt.dayofweek.values
    
    cont_features = np.zeros((n_rows, 10), dtype=np.float32)
    cont_features[:, 0] = dist_matrix[cat_features[:, 0], cat_features[:, 1]]
    cont_features[:, 1] = df["passenger_count"].fillna(1).astype("float32").values
    cont_features[:, 2] = np.sin(2 * np.pi * cat_features[:, 2] / 24)
    cont_features[:, 3] = np.cos(2 * np.pi * cat_features[:, 2] / 24)
    cont_features[:, 4] = np.sin(2 * np.pi * cat_features[:, 3] / 7)
    cont_features[:, 5] = np.cos(2 * np.pi * cat_features[:, 3] / 7)
    cont_features[:, 6] = zone_coords[cat_features[:, 0], 0]
    cont_features[:, 7] = zone_coords[cat_features[:, 0], 1]
    cont_features[:, 8] = zone_coords[cat_features[:, 1], 0]
    cont_features[:, 9] = zone_coords[cat_features[:, 1], 1]
    
    cont_features[:, 0] /= 20.0
    cont_features[:, 1] /= 5.0
    cont_features[:, 6:] = (cont_features[:, 6:] - 40.0) / 10.0
    
    return cat_features, cont_features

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
    
    print("Loading data...")
    train = pd.read_parquet(DATA_DIR / "train.parquet")
    dev = pd.read_parquet(DATA_DIR / "dev.parquet")
    
    print("Engineering features...")
    train_cat, train_cont = engineer_features_torch(train, dist_matrix, zone_coords)
    y_train = train["duration_seconds"].astype(np.float32).values
    
    dev_cat, dev_cont = engineer_features_torch(dev, dist_matrix, zone_coords)
    y_dev = dev["duration_seconds"].astype(np.float32).values
    
    train_dataset = TensorDataset(torch.tensor(train_cat), torch.tensor(train_cont), torch.tensor(y_train))
    dev_dataset = TensorDataset(torch.tensor(dev_cat), torch.tensor(dev_cont), torch.tensor(y_dev))
    
    train_loader = DataLoader(train_dataset, batch_size=32768, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=32768, shuffle=False)
    
    model = ETAMLP()
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    
    print("Training PyTorch MLP...")
    epochs = 5
    best_mae = float('inf')
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        t0 = time.time()
        for cat_x, cont_x, y in train_loader:
            optimizer.zero_grad()
            preds = model(cat_x, cont_x)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y)
            
        train_loss /= len(train_dataset)
        
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for cat_x, cont_x, y in dev_loader:
                preds = model(cat_x, cont_x)
                loss = criterion(preds, y)
                val_loss += loss.item() * len(y)
        val_loss /= len(dev_dataset)
        
        print(f"Epoch {epoch+1:02d} | Train MAE: {train_loss:.1f} | Dev MAE: {val_loss:.1f} | Time: {time.time()-t0:.1f}s")
        
        if val_loss < best_mae:
            best_mae = val_loss
            torch.save(model.state_dict(), MODEL_WEIGHTS_PATH)
            
    print(f"Best Dev MAE: {best_mae:.1f} seconds")
    
    with open(BUNDLE_PATH, "wb") as f:
        pickle.dump({'dist_matrix': dist_matrix, 'zone_coords': zone_coords}, f)
    print(f"Saved PyTorch bundle to {BUNDLE_PATH}")

if __name__ == "__main__":
    main()
