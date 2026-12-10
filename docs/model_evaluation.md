# RoadSafe AI 2.0 — Empirical Model Evaluation & HAKA Ablation Study

**Dataset:** Addis Ababa RTA Dataset (`data/rta_dataset_raw.csv`, 12,316 rows, 172 preprocessed non-leakage features)  
**Split Protocol:** Stratified 70% Train (`8,621`) / 15% Validation (`1,847`) / 15% Held-Out Test (`1,848`), `random_seed=42`  
**Leakage Shield:** Excluded `number_of_casualties`, `casualty_severity`, `casualty_class`, `sex_of_casualty`, `age_band_of_casualty`, `work_of_casuality`, `fitness_of_casuality`, `cause_of_accident`.

---

## 1. Four-Model & Majority Baseline Comparison (Test Set, N = 1,848)

| Model / Baseline | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | Brier Score | Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority-Class Baseline (`Minor`) | 0.8458 | 0.3333 | 0.3055 | 0.7751 | — | 0 |
| Logistic Regression (balanced) | 0.5373 | 0.4822 | 0.3428 | 0.6236 | 0.5999 | 519 |
| HistGradientBoosting (balanced) | 0.5996 | **0.4866** | 0.3683 | 0.6651 | — | 19 iters |
| Standalone KAN (`grid=5, hidden=24`) | 0.8220 | 0.3663 | 0.3708 | — | — | 42,048 |
| **Proposed HAKA (`z=32, Attn+AE+KAN`)** | **0.8285** | 0.3689 | **0.3723** | — | — | 44,584 |

---

## 2. HAKA Architectural Ablation Study (Test Set, N = 1,848)

| Variant | Accuracy | Balanced Acc | Macro-F1 | Params | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Standalone KAN | 0.8220 | 0.3663 | 0.3708 | 42,048 | Strong B-spline baseline without latent compression. |
| Autoencoder + KAN (no Attention) | 0.8425 | 0.3628 | 0.3635 | 43,151 | Higher overall accuracy but lower minority-class F1. |
| Attention + KAN (no Autoencoder) | 0.8425 | 0.3596 | 0.3584 | 79,344 | Nearly 2x parameters without latent bottleneck regularization. |
| HAKA (`z=16`, tighter bottleneck) | 0.8187 | 0.3682 | 0.3707 | 38,760 | Slight information loss compressing 172 -> 16 dims. |
| **Full HAKA (`z=32`, Attn + AE + KAN)** | 0.8285 | 0.3689 | **0.3723** | 44,584 | Best Macro-F1 across all 8 tested configurations. |
| Full HAKA (`z=32`) + Residual Skip | **0.8501** | 0.3562 | 0.3512 | 48,736 | Highest accuracy, but linear skip biases toward majority class (`Minor`). |

*Source artifact:* [`saved_models/ablation_results.json`](../saved_models/ablation_results.json)
