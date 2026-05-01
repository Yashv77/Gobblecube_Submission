"""Submission interface using LightGBM and advanced features."""

from __future__ import annotations

import pickle
from datetime import datetime
from pathlib import Path
import numpy as np

_BUNDLE_PATH = Path(__file__).parent / "model_lgbm_bundle.pkl"

with open(_BUNDLE_PATH, "rb") as _f:
    _BUNDLE = pickle.load(_f)

_MODEL = _BUNDLE['model']
_DIST_MATRIX = _BUNDLE['dist_matrix']
_ZONE_COORDS = _BUNDLE['zone_coords']

import holidays
us_holidays = holidays.US(state='NY')

def predict(request: dict) -> float:
    ts = datetime.fromisoformat(request["requested_at"])
    
    pu = int(request["pickup_zone"])
    do = int(request["dropoff_zone"])
    hour = ts.hour
    dow = ts.weekday()
    month = ts.month
    passenger_count = int(request["passenger_count"])
    is_holiday = int(ts.date() in us_holidays)
    
    # Safe lookup
    pu_safe = pu if pu <= 265 else 0
    do_safe = do if do <= 265 else 0
    
    distance = float(_DIST_MATRIX[pu_safe, do_safe])
    sin_hour = float(np.sin(2 * np.pi * hour / 24))
    cos_hour = float(np.cos(2 * np.pi * hour / 24))
    sin_dow = float(np.sin(2 * np.pi * dow / 7))
    cos_dow = float(np.cos(2 * np.pi * dow / 7))
    
    pu_lat = float(_ZONE_COORDS[pu_safe, 0])
    pu_lon = float(_ZONE_COORDS[pu_safe, 1])
    do_lat = float(_ZONE_COORDS[do_safe, 0])
    do_lon = float(_ZONE_COORDS[do_safe, 1])
    
    x = np.array(
        [[
            pu, do, hour, dow, month, passenger_count,
            distance, sin_hour, cos_hour, sin_dow, cos_dow,
            pu_lat, pu_lon, do_lat, do_lon, is_holiday
        ]],
        dtype=np.float32,
    )
    
    return float(_MODEL.predict(x)[0])
