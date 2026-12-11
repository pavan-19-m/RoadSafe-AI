# RoadSafe AI — Product Vision & Strategy

## 1. Product Vision
To provide an **academically rigorous, transparent, and evidence-grounded road safety analytics platform** that combines tabular accident severity modeling, natural-language SHAP explainability, and multi-task computer vision with genuine Grad-CAM localization—empowering researchers and safety analysts to inspect model behavior without black-box opacity or fabricated claims.

## 2. Mission
Deliver a verifiable, end-to-end software system for road accident severity prediction and visual scene analysis where every metric, explanation, and visual observation is backed by reproducible data, leakage-free evaluation, and explicit uncertainty boundaries.

## 3. Unique Value Proposition
1. **Scientific Honesty First:** Strict leakage shields, majority-class baseline comparisons, and explicit `OBSERVED` / `MODEL DETECTED` / `POSSIBLE` / `UNKNOWN` evidence tags prevent misleading causal or clinical claims.
2. **Novel HAKA Architecture:** Combines an Autoencoder bottleneck, position-aware Latent Feature Attention, and Cox-de Boor B-spline Kolmogorov-Arnold Networks (KAN) with an empirical 8-configuration ablation study.
3. **Human-Readable Explainability:** Translates raw SHAP values into 8-section structured reasoning reports grouped by Driver, Road, Environmental, Vehicle, and Safety factors.
4. **Separated Computer Vision Pipelines:** Clearly decouples `AccidentSceneCNN` (ResNet18), `RoadHazardCNN` (Plain vs Pothole), and `FasterRCNN-ResNet50-FPN-v2` (vehicle/person detection) with genuine hook-based Grad-CAM.

## 4. Target Users
- **Primary Users:** Road safety researchers, AI/ML students and faculty reviewers, transportation data analysts.
- **Secondary Users:** Municipal traffic planners, academic evaluators, and system administrators managing datasets and model versions.
