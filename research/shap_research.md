# SHAP Research & Methodology

- **Reference:** Lundberg & Lee (2017), *A Unified Approach to Interpreting Model Predictions*, NeurIPS, DOI `10.48550/arXiv.1705.07874`.
- **Implementation (`backend/app/ml/shap_explainer.py`):** Uses `LinearExplainer` for Logistic Regression, `TreeExplainer` (with `KernelExplainer` fallback) for HistGradientBoosting, and `KernelExplainer` with k-means background summarization for Standalone KAN and HAKA.
- **Limitations:** SHAP values quantify statistical feature contributions relative to the background training distribution and do not establish causal mechanisms.

## Human-Readable Accident Reasoning Report (`backend/app/services/shap_reasoning_service.py`)
- Converts raw SHAP values into an 8-section (`A`--`H`) natural-language report (`Predicted Severity`, `Main Factors`, `Driver`, `Road`, `Environmental`, `Vehicle & Safety`, `What the Model Cannot Determine`, and collapsible `Technical Explanation`).
- Unrecorded attributes (such as helmet/seatbelt compliance in the Addis Ababa RTA schema) are explicitly marked `"Not available in the input data."`
