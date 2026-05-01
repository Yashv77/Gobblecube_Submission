"""Submission interface using PyTorch MLP."""

from __future__ import annotations

import pickle
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

_BUNDLE_PATH = Path(__file__).parent / "model_pytorch_bundle.pkl"
_WEIGHTS_PATH = Path(__file__).parent / "model_pytorch.pth"

with open(_BUNDLE_PATH, "rb") as _f:
    _BUNDLE = pickle.load(_f)

_DIST_MATRIX = _BUNDLE['dist_matrix']
_ZONE_COORDS = _BUNDLE['zone_coords']

class ETAMLP(nn.Module):
    def __init__(self):
        super().__init__()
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

_MODEL = ETAMLP()
_MODEL.load_state_dict(torch.load(_WEIGHTS_PATH, map_location=torch.device('cpu'), weights_only=True))
_MODEL.eval()

def predict(request: dict) -> float:
    ts = datetime.fromisoformat(request["requested_at"])
    
    pu = int(request["pickup_zone"])
    do = int(request["dropoff_zone"])
    hour = ts.hour
    dow = ts.weekday()
    passenger_count = int(request["passenger_count"])
    
    pu_safe = min(pu, 265)
    do_safe = min(do, 265)
    
    cat_x = torch.tensor([[pu_safe, do_safe, hour, dow]], dtype=torch.long)
    
    cont_x = np.zeros((1, 10), dtype=np.float32)
    cont_x[0, 0] = _DIST_MATRIX[pu_safe, do_safe] / 20.0
    cont_x[0, 1] = passenger_count / 5.0
    cont_x[0, 2] = np.sin(2 * np.pi * hour / 24)
    cont_x[0, 3] = np.cos(2 * np.pi * hour / 24)
    cont_x[0, 4] = np.sin(2 * np.pi * dow / 7)
    cont_x[0, 5] = np.cos(2 * np.pi * dow / 7)
    cont_x[0, 6] = (_ZONE_COORDS[pu_safe, 0] - 40.0) / 10.0
    cont_x[0, 7] = (_ZONE_COORDS[pu_safe, 1] - 40.0) / 10.0
    cont_x[0, 8] = (_ZONE_COORDS[do_safe, 0] - 40.0) / 10.0
    cont_x[0, 9] = (_ZONE_COORDS[do_safe, 1] - 40.0) / 10.0
    
    cont_tensor = torch.tensor(cont_x, dtype=torch.float32)
    
    with torch.no_grad():
        pred = _MODEL(cat_x, cont_tensor).item()
        
    return float(pred)
