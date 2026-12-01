# Technical Viva Quick Reference

- **KAN Equation:** `phi(x) = w_base * silu(x) + sum_k c_k * B_k(x)` using Cox-de Boor B-spline recursion (`backend/app/ml/kan.py`).
- **HAKA Loss:** `L_total = CrossEntropy(logits, y, class_weights) + 0.15 * MSE(x_rec, x)` (`backend/app/ml/haka.py`).
- **Grad-CAM Layer:** `RoadHazardCNN.conv4` (`256` channels, `AdaptiveAvgPool2d`, `backend/app/ml/image_cnn.py`).
- **SHAP Explainers:** `LinearExplainer` (LR), `TreeExplainer` (HistGBM), `KernelExplainer` (KAN/HAKA).
- **Security:** Argon2id password hashing, HS256 JWT + rotating SHA-256 refresh tokens, CSRF double-submit cookies, RBAC (`ADMIN`, `ANALYST`, `VIEWER`), Redis rate limiting.
