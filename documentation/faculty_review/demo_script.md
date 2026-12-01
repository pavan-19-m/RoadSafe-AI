# Live Demonstration Script

1. **Public Landing Page (`/`):** Show Hero, Capabilities, 4-Model Overview, Technology Stack, and Disclaimer.
2. **Research Portal (`/research`):** Show verified papers with DOI links and HAKA research gap.
3. **Sign In (`/login`):** Sign in as `admin@roadsafe.ai` / `Admin@12345`.
4. **Dashboard (`/dashboard`):** Show real dataset count (`12,316` RTA rows), trained models, and severity distribution.
5. **Models & Evaluation (`/models`):** Show v1 vs v2 benchmark metrics (HAKA v2: `0.3924` Macro-F1, `84.36%` Accuracy).
6. **Prediction & SHAP (`/prediction`, `/explainability/shap`):** Run live prediction and inspect local/global SHAP contributions.
7. **Image Analysis & 23-Image Batch (`/images`):** Show single image structured 9-section report + Grad-CAM overlay, then switch to **Batch Experiment (20+ Images)** tab to show the 23-image held-out test gallery (`86.96%` accuracy, `0.8655` Macro-F1).
