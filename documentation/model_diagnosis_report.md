# Model Diagnosis & Improvement Report

## 1. Investigation of Initial ~38-40% Macro-F1 Baseline
- **Metric Identity:** The ~38.5% figure was **Macro-F1** (not accuracy) on the `1,848`-sample held-out test set of `data/rta_dataset_raw.csv` (`12,316` rows).
- **Root Causes Identified:**
  1. **Severe Class Imbalance:** `Fatal` is only `1.28%` (158 rows total; `23` test samples). Any misclassification on `Fatal` heavily penalizes Macro-F1.
  2. **Temporal Information Loss:** Raw `Time` was converted only to an integer `hour` without cyclical (`sin`/`cos`) encoding or night/weekend/multi-vehicle indicators.
  3. **Rare Category Pruning:** `OneHotEncoder(min_frequency=0.005)` collapsed informative low-frequency road/vehicle categories into `infrequent_sklearn`.
  4. **Fixed Learning Rate:** PyTorch KAN/HAKA used a constant learning rate without cosine annealing.

## 2. Before vs. After Comparison (Identical 70/15/15 Split, N_test = 1,848)

| Model | v1 Accuracy | v1 Macro-F1 | v2 Accuracy | v2 Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Proposed HAKA** | 0.8247 | 0.3556 | **0.8436** | **0.3924** |
| **Gradient Boosting (HistGBM)** | 0.6310 | 0.3849 | 0.6180 | 0.3782 |
| **Standalone KAN** | 0.8306 | 0.3616 | 0.8387 | 0.3689 |
| **Logistic Regression** | 0.4886 | 0.3172 | 0.4848 | 0.3148 |

- **Key Finding:** Cyclical temporal features (`hour_sin`, `hour_cos`, `is_night`, `is_weekend`, `multi_vehicle`), `min_frequency=0.002`, and `CosineAnnealingLR` improved **Proposed HAKA** from `0.3556` to **`0.3924` Macro-F1** (`+0.0368`) and **`84.36%` Accuracy**, while **Standalone KAN** improved from `0.3616` to `0.3689` Macro-F1.

## 3. Road Hazard CNN (70/10/20 Split, N_test = 23)
- Resplitting `data/images/train/` (112 images) into `78` Train / `11` Val / `23` Held-Out Test achieved **86.96% Test Accuracy**, **0.8655 Macro-F1**, and **90.91% Best Validation Accuracy**, enabling a 23-image unseen batch experiment.
