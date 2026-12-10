# RoadSafe AI -- Literature Review

## 1. Overview
This literature review synthesizes **9 verified peer-reviewed and arXiv research works** spanning Kolmogorov-Arnold Networks (KAN), tabular attention and autoencoders, road traffic accident severity prediction (including Addis Ababa RTA studies), road-surface pothole CNNs, Grad-CAM, and SHAP.

## 2. Verified Literature Summary

1. **Liu et al. (2024)** -- *KAN: Kolmogorov-Arnold Networks* (`arXiv:2404.19756`, DOI `10.48550/arXiv.2404.19756`). Replaces fixed node activations with learnable univariate B-spline edge functions, forming the mathematical basis for `KANLinear` and `StandaloneKAN` in RoadSafe AI.
2. **Eslamian, Aghaei & Cheng (2025)** -- *TabKAN: Advancing Tabular Data Analysis using Kolmogorov-Arnold Network* (`arXiv:2504.06559`, DOI `10.48550/arXiv.2504.06559`). Demonstrates KAN competitiveness against gradient-boosted decision trees on structured tabular classification.
3. **Moradi, Panahi, Bollt & Lai (2024)** -- *Kolmogorov-Arnold Network Autoencoders* (`arXiv:2410.02077`, DOI `10.48550/arXiv.2410.02077`). Investigates representation learning and reconstruction using KAN-based autoencoder architectures.
4. **Arik & Pfister (2021)** -- *TabNet: Attentive Interpretable Tabular Learning* (AAAI, DOI `10.1609/aaai.v35i8.16826`). Establishes sequential feature-wise attention for tabular data, motivating RoadSafe AI's `LatentFeatureAttention`.
5. **Wubineh, Asamenew & Kassa (2024)** -- *Prediction of Road Traffic Accident Severity Using Machine Learning Techniques in the Case of Addis Ababa* (EAI/Springer, DOI `10.1007/978-3-031-64495-5_10`). Evaluates ML classifiers on Addis Ababa RTA severity records under class imbalance.
6. **Bekelcho et al. (2023)** -- *Identification of determinant factors for crash severity levels occurred in Addis Ababa City, Ethiopia, from 2017 to 2020* (BMC Public Health, DOI `10.1186/s12889-023-16785-3`). Validates statistical determinants across Slight, Serious, and Fatal crash severity levels.
7. **Selvaraju et al. (2017)** -- *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization* (IEEE ICCV, DOI `10.1109/ICCV.2017.74`). Provides the exact gradient-weighted convolutional localization implemented on `RoadHazardCNN.conv4`.
8. **Lundberg & Lee (2017)** -- *A Unified Approach to Interpreting Model Predictions* (NeurIPS, DOI `10.48550/arXiv.1705.07874`). Introduces SHAP (Shapley Additive exPlanations), implemented for RoadSafe tabular models.
9. **Safyari, Mahdianpari & Shiri (2024)** -- *A Review of Vision-Based Pothole Detection Methods Using Computer Vision and Machine Learning* (Sensors, DOI `10.3390/s24175652`). Reviews CNN-based road surface distress classification and dataset limitations.
