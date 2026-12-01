# Research Gap & HAKA Architectural Justification

## 1. What Existing Studies Have Done
- Road traffic accident severity studies (e.g., Wubineh et al., 2024; Bekelcho et al., 2023) predominantly apply tree ensembles, SVMs, or ordinal logistic regression to tabular crash records.
- Recent 2024--2025 KAN literature explores standalone tabular KANs (`TabKAN`, `TabKANet`) or KAN autoencoders (`arXiv:2410.02077`) in general benchmarks.
- Explainable AI studies typically apply SHAP to tabular models or Grad-CAM to road-hazard CNNs in isolation.

## 2. What Existing Studies Have Not Done
- Few unified systems combine a leakage-guarded multi-model tabular benchmark (including KAN and HAKA) with a separate Grad-CAM road-hazard vision pipeline in a single reproducible, RBAC-secured research platform.
- Empirical comparison of an Autoencoder + Latent Attention + KAN hybrid (`HAKA`) against `StandaloneKAN` and `HistGradientBoostingClassifier` on severely imbalanced real-world RTA records (1.28% Fatal) has not been systematically benchmarked with strict post-outcome leakage exclusion.

## 3. Honest Assessment of HAKA Novelty
- **Classification:** HAKA is a **proposed architectural combination** (integrating an Autoencoder, feature-wise Latent Attention, and `KANLinear` layers under joint classification + MSE reconstruction loss), rather than a claim of a fundamentally new mathematical theorem.
- **Empirical Evidence:** On the 1,848-sample held-out RTA test set after cyclical feature engineering and cosine LR scheduling, HAKA v2 achieved **0.3924 Macro-F1** and **84.36% Accuracy**, improving over HAKA v1 (`0.3556` Macro-F1) and outperforming Logistic Regression (`0.3148`), Standalone KAN (`0.3689`), and HistGBM v2 (`0.3782`). Further multi-seed cross-validation and larger multi-region datasets are required before claiming general superiority.
