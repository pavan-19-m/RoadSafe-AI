# Faculty Review 1 -- Problem Formulation & Feasibility Rubric

- **Problem Statement:** Multiclass road accident severity classification (`Minor`, `Serious`, `Fatal`) using pre-crash environmental, temporal, road, and vehicle attributes, paired with a separate road-hazard vision CNN (`Plain` vs `Pothole`).
- **Dataset Authenticity:** Addis Ababa RTA Dataset (`data/rta_dataset_raw.csv`, 12,316 records, SHA-256 verified) + 112 road-surface images (`data/images/train/`).
- **Feasibility & Leakage Shield:** Post-outcome columns (`Number_of_casualties`, `Casualty_severity`, etc.) strictly excluded; stratified splitting performed before fitting preprocessing (`backend/app/ml/preprocessing.py`).
- **Baseline & Proposed Models:** Logistic Regression, HistGradientBoostingClassifier, Standalone KAN (`backend/app/ml/kan.py`), and HAKA (`backend/app/ml/haka.py`).
