# RoadSafe AI -- Faculty Review & Viva Preparation

## 1. Problem & Scope
**Q: Why road accident severity prediction, and what is the research scope?**  
- *Short Answer:* Road accidents are influenced by environmental, temporal, road, and vehicle conditions. RoadSafe AI benchmarks four tabular classifiers (including KAN and HAKA) alongside a separate road-hazard CNN + Grad-CAM pipeline as a research and decision-support prototype.
- *Evidence:* `backend/app/ml/`, `documentation/system_design.md`.

## 2. Data & Leakage Prevention
**Q: Where did the dataset come from and how did you prevent target leakage?**  
- *Short Answer:* We replaced the unverified synthetic CSV with the authentic 12,316-row Addis Ababa RTA dataset (`data/rta_dataset_raw.csv`, SHA-256 verified), excluded all post-outcome casualty columns (`Number_of_casualties`, `Casualty_severity`, etc.), and split 70/15/15 stratified *before* fitting `ColumnTransformer`.
- *Evidence:* `backend/app/ml/preprocessing.py`, `documentation/dataset_documentation.md`.

## 3. Models (LR, HistGBM, KAN, HAKA)
**Q: What is KAN and how does HAKA extend it?**  
- *Short Answer:* KAN (`backend/app/ml/kan.py`) places learnable Cox-de Boor B-spline univariate functions on network edges rather than fixed node activations. HAKA (`backend/app/ml/haka.py`) combines an Autoencoder (`encoder` -> latent `z` -> `decoder` with MSE reconstruction loss), `LatentFeatureAttention`, and `KANLinear` layers trained with `cls_loss + 0.15 * rec_loss`.
- *Empirical Result:* On the 1,848-sample held-out test set, HistGBM achieved the highest Macro-F1 (`0.3849`), followed by Standalone KAN (`0.3616`), HAKA (`0.3556`), and Logistic Regression (`0.3172`).

## 4. Explainability & Computer Vision
**Q: How do SHAP and Grad-CAM differ, and can Grad-CAM explain HAKA?**  
- *Short Answer:* SHAP (`backend/app/ml/shap_explainer.py`) computes feature attributions for tabular predictions (`LinearExplainer`, `TreeExplainer`, `KernelExplainer`). Grad-CAM (`backend/app/ml/gradcam.py`) backpropagates class scores into `RoadHazardCNN.conv4` feature maps to highlight spatial image regions. Grad-CAM applies only to the image CNN, never to tabular HAKA, and neither proves causation.
