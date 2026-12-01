# RoadSafe AI -- Model Evaluation Report

## 1. Evaluation Protocol
- **Dataset:** Addis Ababa Road Traffic Accident (`RTA Dataset`, 12,316 records, 32 columns).
- **Split Strategy:** Stratified 70% Train (8,620) / 15% Validation (1,848) / 15% Held-Out Test (1,848) with `random_seed=42`.
- **Leakage Control:** Preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) fit on Train only. All post-outcome casualty columns excluded.
- **Primary Metric:** Macro-F1 (due to severe class imbalance: Minor 84.56%, Serious 14.15%, Fatal 1.28%).

## 2. Verified Tabular Benchmark Results (Test Set: N = 1,848)

| Model | Accuracy | Macro-F1 | Weighted-F1 | Macro-Precision | Macro-Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting (HistGBM)** | 0.6310 | **0.3849** | 0.6878 | 0.3900 | 0.5080 |
| **Standalone KAN (B-Splines)** | **0.8306** | 0.3616 | **0.7920** | **0.4058** | 0.3602 |
| **Proposed HAKA (AE + Attn + KAN)** | 0.8247 | 0.3556 | 0.7823 | 0.3959 | 0.3594 |
| **Logistic Regression (Balanced)** | 0.4886 | 0.3172 | 0.5822 | 0.3695 | 0.4587 |

### Honest Empirical Findings
- **Gradient Boosting (HistGBM)** achieved the highest **Macro-F1 (0.3849)** because tree-based splits with `class_weight="balanced"` preserved stronger recall on `Serious` (0.4198) and `Fatal` (0.4348).
- **Standalone KAN** achieved the highest **Accuracy (83.06%)** and **Weighted-F1 (0.7920)**, while **Proposed HAKA** achieved **82.47% Accuracy** and **0.3556 Macro-F1** (outperforming Logistic Regression on Macro-F1, Accuracy, and Weighted-F1, though trailing HistGBM on Macro-F1 due to extreme minority class `Fatal` having only 23 test samples).

## 3. Road Hazard Image CNN Results (Test Set: N = 17)
- **Dataset:** 112 road surface images (`Plain`: 60, `Pothole`: 52), split 70/15/15 (78 Train / 17 Val / 17 Test).
- **Test Accuracy:** **0.8824 (88.24%)**
- **Macro-F1:** **0.8786** | **Weighted-F1:** **0.8798**
- **Confusion Matrix:** `[[9, 0], [2, 6]]` (Plain F1: 0.9000, Pothole F1: 0.8571).
