# HAKA Research Justification

## 1. Architectural Formulation
The Hybrid Attention-KAN-Autoencoder (`HAKAModel` in `backend/app/ml/haka.py`) maps preprocessed tabular input `x` through:
1. **Autoencoder (`Encoder` -> `z` -> `Decoder`):** Compresses `x` into a 16-dimensional latent vector `z` while reconstructing `x_hat` under MSE regularization (`L_rec`), encouraging noise-resilient representations across high-dimensional one-hot encoded traffic attributes.
2. **Latent Feature Attention (`LatentFeatureAttention`):** Treats each latent dimension as a token (`d_k=8`) to compute feature-to-feature scaled dot-product attention plus a sigmoid gate, re-weighting salient latent dimensions.
3. **Kolmogorov-Arnold Network (`KANLinear`):** Applies learnable Cox-de Boor B-spline univariate basis functions (`grid_size=5, spline_order=3`) over the attended latent vector, followed by a 3-class classification head (`Minor`, `Serious`, `Fatal`).
4. **Joint Multi-Task Loss:** `L_total = L_cls + 0.15 * L_rec` with dampened balanced class weights and cosine annealing LR scheduling.

## 2. Empirical Justification (RTA Test Set, N = 1,848)
- **v1 Baseline:** `0.3556` Macro-F1, `0.8247` Accuracy, `0.7823` Weighted-F1.
- **v2 Improved (Cyclical Features + Rare-Category Preservation + Cosine LR):** **`0.3924` Macro-F1**, **`0.8436` Accuracy**, **`0.8029` Weighted-F1**, outperforming Logistic Regression (`0.3148`), Standalone KAN (`0.3689`), and HistGradientBoosting (`0.3782`) on the identical held-out split.
