# The ETA Challenge - PyTorch MLP Approach

## Approach
I built a **PyTorch Multi-Layer Perceptron (MLP)** using embeddings for categorical features (Pickup Zone, Dropoff Zone, Hour, Day of week) and dense layers for continuous features (distances, sin/cos time, passenger count). This approach can learn complex non-linear interactions automatically.

Note: By default, the `train.py` script trains on the 1 million row sample dataset for rapid prototyping. Change it to `train.parquet` in `train.py` to train on the full dataset.

## How to reproduce

Ensure that the dataset and spatial data are generated in the parent `data/` directory first (by running `python ../data/download_data.py` and `python ../data/fetch_zones.py` from the parent dir, or setting up `data/` properly).

```bash
# 1. Train PyTorch model (generates model_pytorch.pth & model_pytorch_bundle.pkl)
python train.py

# 2. Score on Dev
python grade.py

# 3. Build Docker Image for submission
docker build -t my-eta .
```
