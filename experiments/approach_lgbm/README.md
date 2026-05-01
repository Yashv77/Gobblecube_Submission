# The ETA Challenge - LightGBM Approach

## Approach
I built a **LightGBM Regressor** using advanced spatial and temporal features. The baseline used only the raw categorical IDs (zone numbers) and basic hour/day/month extraction. To improve this, I extracted the geographic centroid coordinates (latitude and longitude) for all 265 taxi zones from the provided NYC TLC shapefile. Using these coordinates, I pre-computed a static 265x265 Haversine distance matrix for fast lookups. The model incorporates these distances, exact coordinates (`pu_lat`, `pu_lon`, `do_lat`, `do_lon`), and cyclical time encodings (sine/cosine of hour and day-of-week) to better capture the cyclic nature of traffic. LightGBM was chosen because it natively handles categorical features extremely efficiently, operates quickly on the CPU, and easily fits within the container size and latency limits.

## How to reproduce

Ensure that the dataset and spatial data are generated in the parent `data/` directory first (by running `python ../data/download_data.py` and `python ../data/fetch_zones.py` from the parent dir, or setting up `data/` properly).

```bash
# 1. Train LightGBM model (generates model_lgbm_bundle.pkl)
python train.py

# 2. Score on Dev
python grade.py

# 3. Build Docker Image for submission
docker build -t my-eta .
```
