# Approach Comparisons for the ETA Challenge

The baseline GBT model provided in the starter repository achieves a Dev MAE of **~356.8 seconds** and an Eval MAE of ~367 seconds.

Through advanced spatial and temporal feature engineering (Haversine distance matrix between zone centroids, exact latitude/longitude features, cyclical encodings for hour/day) and hyperparameter optimization, we tested three different approaches. All three approaches vastly outperform the baseline, meet the CPU-only latency constraint (<200ms per request), and respect the 2.5 GB Docker container limit.

Here is a comparison of the results:

## Summary of Results

| Model Approach | Dev MAE (50k Grader) | Full Dev Set MAE | Training Time | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Approach A: LightGBM (Optuna + Holidays)** | **264.8 seconds** | **262.0 seconds** | ~13 minutes | **Winner.** Trained on the full 37M dataset. Fastest inference, highly efficient tabular data handling. Extracted NY holidays and tuned via Optuna (`lr=0.02`, `leaves=136`) to squeeze the absolute maximum performance. |
| **Approach B: PyTorch MLP** | **268.3 seconds** | ~265.5 seconds | ~4 minutes | Trained on a 1M subset for 2 epochs due to RAM limits. Captures rich embeddings. High potential if fully trained via a streaming Parquet dataset. |
| **Approach C: XGBoost Tuned** | **270.1 seconds** | - | ~1.5 minutes | Trained on a 1M subset. A deeply tuned version of the baseline using XGBoost's `hist` tree method and absolute error regression. |

---

## Deep Dive into the Approaches

### Approach A: LightGBM (The Primary Recommendation)
**Why it works:** LightGBM excels at tabular data. By using a pre-computed static distance matrix, feeding it cyclical temporal features (sine/cosine for time of day), and introducing an `is_holiday` boolean, the tree model can efficiently branch on geographic and temporal clusters.
**Pros:**
- Extremely fast inference (far below the 200ms threshold).
- Native handling of categorical features (`pickup_zone`, `dropoff_zone`), reducing the need for massive one-hot encoded matrices.
- Tiny Docker footprint compared to deep learning dependencies.

### Approach B: PyTorch MLP (Deep Learning)
**Why it works:** The PyTorch approach relies on `nn.Embedding` layers for the categorical variables (Taxi Zones, Hours, Days). This allows the network to learn continuous, multidimensional vector representations for every location in NYC, capturing implicit relationships better than tree-based splits.
**Pros:**
- Highest theoretical ceiling for accuracy if trained on the full 37M trips for 10+ epochs.
**Cons:**
- High RAM footprint during training requires streaming data pipelines.
- Slower inference compared to GBDT.
- Very close to violating the 2.5GB Docker size limit; requires explicit `cpu` wheels.

### Approach C: Tuned XGBoost
**Why it works:** A solid upgrade to the baseline. It replaces the naive hyperparameters with carefully selected ones alongside the new spatial/temporal features.
**Pros:**
- Guaranteed to work in the provided reference environment without heavy architectural shifts.
- Fast, predictable, and robust.

---

## Conclusion
**Approach A (LightGBM)** is the absolute best candidate. It significantly beats the baseline (**92 seconds better**), installs extremely quickly, leaves plenty of headroom for the 2.5GB container limit, and completes inferences in fractions of a millisecond.
