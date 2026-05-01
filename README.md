# The ETA Challenge Submission

## Final Score
**Dev MAE (50k Random Grader):** `264.8 seconds`
*(Full Dev Set Evaluation: `262.0 seconds`)*

## Approach
I built a highly-optimized **LightGBM Regressor** using advanced spatial and temporal features. The baseline used only raw categorical IDs (zone numbers) and basic hour/day/month extractions. 

To systematically beat the baseline, engineered the following:
1. **Spatial Features:** Extracted geographic centroid coordinates (latitude and longitude) for all 265 taxi zones from the provided NYC TLC shapefile. Pre-computed a static 265x265 Haversine distance matrix and bundled it with the model for zero-overhead lookup during inference.
2. **Cyclical Temporal Features:** Injected sine/cosine encodings for hour-of-day and day-of-week to map the cyclical nature of traffic directly into continuous space.
3. **External Event Context:** Integrated the `holidays` Python package to label NY state public holidays via an `is_holiday` boolean. This single feature dropped the MAE by nearly 3 seconds because of vastly different traffic volumes on holidays.
4. **Automated Tuning:** Ran a Bayesian Optimization search over the hyperparameter space using **Optuna**. It found a highly performant combination (`learning_rate=0.02`, `num_leaves=136`, `subsample=0.73`) that shaved an extra 1.6 seconds off manual tuning attempts.

I choosed LightGBM as the primary submission because it natively handles categorical features extremely efficiently, operates at blazing speeds on CPUs, and easily fits within the 2.5GB Docker container size limit.

## What failed
I ran systematic experiments on feature engineering that didn't make the final cut:
1. **Target Encoding (OOF):** I calculated K-Fold out-of-fold target encodings for historical averages of specific `(pickup_zone, dropoff_zone, hour)` combinations. This actually worsened the Dev MAE by ~2.5 seconds. LightGBM natively builds highly efficient histograms for categorical variables; feeding it pre-calculated raw averages confused the tree structure and caused overfitting.
2. **Geospatial Clustering (Boroughs):** I extracted the borough mappings (e.g., Manhattan, Queens) from the shapefile and fed them as categorical features to help generalize rare routes. This degraded performance by ~0.3 seconds, likely because the tree algorithm already isolates `pickup_zone` optimally, and grouping them removed necessary granularity.
3. **Pandas Memory Limits:** Attempts to train a PyTorch MLP on the full 37M rows failed locally due to pandas/tensor OOM issues. LightGBM's `Dataset` format bypassed this limitation gracefully.

## How to reproduce

```bash
# 1. Install required packages
pip install -r requirements.txt

# 2. Build the Docker Image
docker build -t my-eta .

# 3. Test Inference
# The container will wrap predict.py and model_lgbm_bundle.pkl seamlessly.
```

## Repository Structure
- `predict.py` / `Dockerfile` / `model_lgbm_bundle.pkl`: The core submission files required for the inference API.
- `PROJECT_JOURNEY.md`: A comprehensive report detailing our engineering process, what we tried, and what succeeded.
- `/experiments/`: A directory containing all the training and exploratory code not strictly necessary for the final grading container. It includes:
  - `/experiments/approach_lgbm/`: The scripts (`train.py`, `tune_optuna.py`) used to build and train the final LightGBM model.
  - `/experiments/approach_pytorch/` & `/experiments/approach_xgb/`: Alternative architectures explored during development.
  - `/experiments/data/`: Data preprocessing scripts used to fetch and process NYC TLC zone shapefiles.

**Also read the `PROJECT_JOURNEY.md` file for a more comprehensive report of our engineering process.**
