# The Gobblecube ETA Challenge: Our Project Journey

This document serves as a comprehensive log of **what** we did, **why** we did it, and **how** we achieved our final results during the Gobblecube ETA Challenge. 

---

## Tools Used
For Coding & AI Assistance: Antigravity IDE with Gemini 3 Pro High & Gemini 3 Flash Models.

**The Libraries Used:**
1. LightGBM: For the core machine learning model.
2. Optuna: For automated hyperparameter tuning (Bayesian Optimization).
3. Geopandas: For parsing the NYC shapefile and extracting geographic data.
4. Pandas: For data manipulation and pre-processing.
5. Numpy: For numerical operations and distance calculations.
6. Scikit-learn: For data scaling and general ML utilities.
7. Holidays: For identifying public holidays.

---

## 1. The Starting Point
**The Goal:** Predict ride-hailing ETAs (trip durations) using the NYC public taxi dataset.
**The Constraints:** 
- Strict latency limit of < 200ms per request (CPU only).
- Strict Docker container limit of < 2.5 GB.
- **The Baseline:** A simple XGBoost model that achieved a Dev MAE of ~356.8 seconds.

We knew immediately that to beat the baseline, we needed to inject **spatial awareness** (geography) and **temporal awareness** (time cycles) into the models, while aggressively optimizing for CPU inference speed.

---

## 2. Phase 1: Modular Architecture & Fixing Data Pipelines
**What we did:** We restructured the project into three independent sandbox directories (`approach_lgbm`, `approach_pytorch`, `approach_xgb`) and fixed the provided data pipeline.
**Why:** 
1. We wanted to test tree-based algorithms against deep learning embeddings fairly.
2. The provided `download_data.py` script crashed our machines with `MemoryError` because it tried to load and mutate 37 Million rows of dates simultaneously.
**How:** We rewrote the download script to process the massive parquet files in chunks, month-by-month. We then built out the folder structure so each algorithm had its own isolated `train.py`, `predict.py`, and `Dockerfile`.

---

## 3. Phase 2: Injecting Spatial and Temporal Context
**What we did:** We engineered advanced features to give the models an understanding of the physical world.
**Why:** The baseline model only knew that "Zone 4" and "Zone 12" existed as arbitrary numbers. It didn't know if they were next door or across a river. It also didn't know that 11:59 PM is chronologically adjacent to 12:01 AM.
**How:** 
- **Spatial:** We parsed the official NYC TLC shapefile (`.shp`) using `geopandas` to extract the exact latitude and longitude centroids of all 265 taxi zones. We then pre-computed a 265x265 Haversine (distance) matrix and saved it statically.
- **Temporal:** We mapped the `hour` and `day_of_week` variables into continuous sine and cosine waves (`sin_hour`, `cos_hour`).

*Result: These features alone dropped our MAE from 356s to ~266s.*

---

## 4. Phase 3: Pushing the Limits with Feature Experiments
We wanted to squeeze out maximum performance, so we iteratively tested four advanced feature engineering strategies:

1. **Geospatial Clustering (Boroughs) ❌ Failed:** We extracted the overarching borough (e.g., Manhattan, Queens) to help group rare routes. This actually worsened performance slightly. *Why:* Tree models already isolate the specific pickup zones perfectly; grouping them removed granularity.
2. **Target Encoding ❌ Failed:** We calculated out-of-fold historical averages for trip durations between zones. This increased the MAE by 2 seconds. *Why:* Providing explicit raw averages caused the models to overfit to the training set.
3. **OSRM Routing Distances ⚠️ Skipped:** Finding real driving distances instead of straight lines is ideal, but impossible to do cleanly without an external routing API, which breaks the challenge's inference constraints.
4. **External Datasets (NY Holidays) ✅ Success:** We integrated the Python `holidays` library to tag requests with an `is_holiday` boolean. *Why:* Traffic volumes plummet on Thanksgiving and Christmas. *Result:* This single feature dropped our error by nearly 3 whole seconds!

---

## 5. Phase 4: Evaluating the Architectures
With our features finalized, we trained our three candidates on a 1-Million row sample to see which architecture would survive the constraints:

- **PyTorch MLP (~268s MAE):** Attempted to use deep learning embeddings to learn vector relationships between zones. It performed brilliantly, but converting 37 Million rows into tensors completely exhausted CPU RAM. Furthermore, the PyTorch wheels bloated the Docker container dangerously close to the 2.5GB limit.
- **XGBoost Tuned (~270s MAE):** Solid and robust, but computationally heavy and slower to train on CPUs.
- **LightGBM (~266s MAE on the sample):** **The Winner.** It was blazingly fast, natively understood categorical features without one-hot encoding, trained without OOM errors, and had a microscopic memory footprint. 

---

## 6. Phase 5: The Final Squeeze
**What we did:** We ran Bayesian Hyperparameter Optimization using **Optuna** on the LightGBM model, and then trained it on the massive 37 Million row dataset.
**Why:** Manual tuning is guesswork. Optuna runs hundreds of trials to mathematically find the best settings.
**How:** Optuna found an incredible configuration (`learning_rate=0.02`, `num_leaves=136`, `subsample=0.73`) that was significantly better than standard defaults. We baked these parameters and the `is_holiday` feature into `train.py`.

We launched the final training run on the full 37M `train.parquet`. 
**The Final Dev MAE hit 262.0 seconds** (264.8s on the 50k grader), crushing the baseline by 92 seconds.

---

## 7. The Final Package
**What we did:** We bundled the model.
**Why:** To achieve < 200ms inference, we cannot afford to load external files or execute slow computations during a request.
**How:** We serialized the trained LightGBM model, the 265x265 distance matrix, and the coordinate lookups into a single, highly compressed dictionary (`model_lgbm_bundle.pkl`). At inference time, `predict.py` executes in fractions of a millisecond because all required routing data is already loaded in memory natively.

Finally, we cleaned the repository, removing all failed experiments and bloated data, isolating the perfect submission into the folder you see today.
