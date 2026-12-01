# Faculty Review 2 -- Full-Stack, Model Improvement & Vision Preparation

## Key Upgrades Demonstrated
1. **Public Landing Page + Protected App:** `/` (`LandingPage.tsx`) and `/research` (`ResearchPage.tsx`) are public; `/dashboard`, `/datasets`, `/models`, `/prediction`, `/images`, `/admin/*` require Argon2 + JWT + RBAC authentication.
2. **Model Diagnosis & Improvement (`documentation/model_diagnosis_report.md`):** HAKA Macro-F1 improved from `0.3556` (v1) to **`0.3924` (v2)** (`84.36%` accuracy) via cyclical temporal features (`hour_sin`, `hour_cos`, `is_night`, `is_weekend`, `multi_vehicle`), `min_frequency=0.002`, and `CosineAnnealingLR`.
3. **23-Image Held-Out Batch Experiment:** `RoadHazardCNN` evaluated on 23 unseen test images achieved **86.96% Accuracy** and **0.8655 Macro-F1**, generating genuine `conv4` Grad-CAM overlays and 9-section structured reports for every image.
4. **Verified Literature:** 9 peer-reviewed/arXiv papers with verified DOIs in `research/literature_review.md`.
