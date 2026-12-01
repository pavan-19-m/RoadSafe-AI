# Expected Faculty Questions & Evidence-Backed Answers

1. **Why is Macro-F1 ~0.39 even when accuracy is 84.36%?**
   - *Short Answer:* Because `Fatal` is only 1.28% (23 test samples out of 1,848). Accuracy is dominated by `Minor` (84.56%), whereas Macro-F1 weights all 3 classes equally.
   - *Evidence:* `documentation/model_diagnosis_report.md`, `backend/app/ml/evaluator.py`.

2. **Why did you replace `indian_roads_dataset.csv`?**
   - *Short Answer:* Our audit (`documentation/REBUILD_AUDIT.md`) proved it had no verifiable publisher and near-zero mutual information (`max MI = 0.0106`). We replaced it with the authentic 12,316-row Addis Ababa RTA dataset and documented its geographic scope honestly.

3. **Can Grad-CAM explain HAKA predictions?**
   - *Short Answer:* No. Grad-CAM (`backend/app/ml/gradcam.py`) requires 2D spatial convolutional feature maps (`RoadHazardCNN.conv4`). Tabular HAKA predictions are explained using SHAP (`backend/app/ml/shap_explainer.py`).

4. **Is HAKA claiming to be a new mathematical theorem?**
   - *Short Answer:* No. HAKA is a proposed architectural combination of Autoencoder, feature-wise Latent Attention, and KANLinear layers (`research/research_gap.md`).
