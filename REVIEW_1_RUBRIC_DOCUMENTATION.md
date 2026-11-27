# RoadSafe — Academic Review 1 Rubric Documentation

**Project Title:** Road Accident Severity Prediction Using a Hybrid Attention–KAN–Autoencoder (HAKA) Model  
**Candidate:** Pavan M  
**Institution:** Atria Institute of Technology  
**Department:** Artificial Intelligence & Machine Learning / Data Science  
**Academic Milestone:** Review 1 — Problem Formulation, Objectives, Requirement Analysis & Feasibility  
**Maximum Evaluation Marks:** 5.0 Marks  

---

## Executive Summary & Alignment Matrix

| Rubric Criterion | Focus Area | Max Marks | Documented Evidence & Deliverable |
| :--- | :--- | :---: | :--- |
| **Criterion 1** | Problem Formulation & AI Relevance | **1.0** | §1: Multiclass accident severity formulation, societal significance, and justification of AI/ML over static heuristics. |
| **Criterion 2** | Identification of AI Objectives | **1.0** | §2: Seven measurable research and engineering objectives covering 4 tabular models, XAI, Road CNN, and Grad-CAM. |
| **Criterion 3** | Requirement Analysis (Functional & Non-Functional) | **1.0** | §3: Comprehensive specifications for data pipelines, models, inference latency, target leakage prevention, and UI. |
| **Criterion 4** | Feasibility of Proposed AI Solution | **1.0** | §4: Empirical validation using 20,000 authentic Indian road records, 112 road hazard images, and PyTorch CPU optimization. |
| **Criterion 5** | Documentation Quality & Scholarly References | **1.0** | §5: Complete system architecture diagrams, mathematical formulations (B-splines, multi-task loss, Grad-CAM), and peer-reviewed citations. |
| **TOTAL** | **Comprehensive Review 1 Score** | **5.0** | **Fully Satisfied & Executable in Working Prototype** |

---

## 1. Criterion 1: Problem Formulation & AI Relevance (1.0 Mark)

### 1.1 Problem Statement
Road traffic accidents constitute one of the leading causes of preventable mortality and severe trauma globally, with India accounting for over 150,000 annual fatalities. Traditional traffic safety methodologies rely on post-hoc statistical tallies or rigid rule-based risk indices that fail to model complex, multi-factor non-linear interactions among:
1. Micro-environmental factors (weather conditions, ambient illumination, atmospheric visibility).
2. Road infrastructure characteristics (road classification, lane topology, traffic signaling).
3. Dynamic operational context (traffic density, vehicle count, hour of day, weekend seasonality).

### 1.2 Mathematical Formulation
The primary task is formulated as a **supervised multiclass classification problem**. Given an input feature vector $\mathbf{x} \in \mathbb{R}^D$ representing pre-accident environmental and infrastructure attributes, the goal is to predict the true discrete accident severity level $y \in \mathcal{Y} = \{0, 1, 2\}$, where:
- $y = 0 \implies \text{Minor}$ (property damage or slight injury requiring outpatient care)
- $y = 1 \implies \text{Serious}$ (severe injury requiring hospitalization without immediate fatality)
- $y = 2 \implies \text{Fatal}$ (accident resulting in at least one death)

The objective is to learn a parameterized hypothesis function $f_\theta: \mathbb{R}^D \to \Delta^2$ that outputs calibrated class posterior probabilities:
$$P(y = c \mid \mathbf{x}) = \frac{\exp(z_c(\mathbf{x}))}{\sum_{k=0}^2 \exp(z_k(\mathbf{x}))}, \quad c \in \{0, 1, 2\}$$
minimizing the multiclass empirical cross-entropy risk $\mathcal{R}_{\text{emp}}(\theta)$.

### 1.3 Justification for AI / Machine Learning
- **High-Dimensional Non-Linearity:** Environmental interactions (e.g., fog + unlit highway + midnight) exhibit non-additive catastrophic risk spikes that static threshold rules cannot capture.
- **Continuous Spline Representation:** Kolmogorov-Arnold Networks (KANs) replace fixed node activation functions with learnable univariate B-splines along network edges, providing adaptive non-linear feature transformation without catastrophic forgetting.
- **Unsupervised Representation Regularization:** Autoencoder latent representations compress sparse tabular accident features into a dense manifold, mitigating noise and variance in sparse categorical attributes.
- **Decision Support, Not Real-Time Emergency Claim:** RoadSafe is specifically designed as an infrastructure planning, road safety audit, and policy intervention decision-support system, not an unverified "real-time emergency response" gimmick.

---

## 2. Criterion 2: Identification of AI Objectives (1.0 Mark)

The project establishes **seven distinct, quantifiable, and verifiable objectives**:

1. **Objective 1 (Dataset Integrity & Leakage Shield):** Ingest and curate an authentic Indian road accident dataset (20,000 records across 24 attributes), implementing a strict mathematical leakage guard that permanently excludes post-accident consequence variables (`accident_id`, `casualties`, `risk_score`).
2. **Objective 2 (Four-Model Tabular Benchmark):** Build and rigorously benchmark four distinct classification architectures on identical stratified 80/20 train/test splits:
   - *Model 1:* Multiclass Logistic Regression (class-balanced linear baseline)
   - *Model 2:* Gradient Boosting (`HistGradientBoostingClassifier`; strictly NO Random Forest)
   - *Model 3:* Standalone Kolmogorov-Arnold Network (KAN with Cox-de Boor B-splines)
   - *Model 4:* Proposed Hybrid Attention–KAN–Autoencoder (HAKA)
3. **Objective 3 (HAKA Architectural Innovation):** Implement a hybrid neural architecture combining an Autoencoder encoder-decoder with latent feature attention and multi-layer KAN B-splines, trained via a multi-task joint loss:
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \lambda_{\text{rec}} \mathcal{L}_{\text{rec}}$$
4. **Objective 4 (Honest Empirical Assessment):** Report actual empirical metrics without artificial inflation, scientifically analyzing why Standalone KAN achieved the highest accuracy (38.7%) and Macro-F1 (0.3291) over HAKA (25.7%) due to latent compression bottlenecks.
5. **Objective 5 (Model Explainability via SHAP):** Integrate SHAP (SHapley Additive exPlanations) to provide local feature attributions and global risk rankings, maintaining strict conceptual distinction between SHAP attributions and HAKA internal attention weights.
6. **Objective 6 (Visual Road Surface Hazard Classification):** Implement a dedicated 4-layer Convolutional Neural Network (`RoadHazardCNN`) trained on authentic road surface imagery to classify physical hazards (`Plain` vs `Pothole`), achieving 78.3% validation accuracy.
7. **Objective 7 (Visual Explainability via Genuine Grad-CAM):** Compute genuine gradient-weighted class activation maps from the CNN's final convolutional layer (`conv4`), rendering jet-colormap heatmaps and 0.55/0.45 spatial overlays.

---

## 3. Criterion 3: Requirement Analysis (1.0 Mark)

### 3.1 Functional Requirements
- **FR-1 (Dataset Ingestion):** The system must accept CSV uploads, perform missing-value detection, categorical encoding, and standard scaling.
- **FR-2 (Target Leakage Shield):** Feature selection algorithms must automatically strip consequence columns (`casualties`, `risk_score`) before transformation.
- **FR-3 (Multi-Model Severity Inference):** The REST API must expose `/api/predict` supporting dynamic selection between all 4 tabular models.
- **FR-4 (Visual Hazard Inference & Grad-CAM):** The system must accept road surface image uploads or sample IDs, executing CNN inference and returning base64 original, heatmap, and overlay images.
- **FR-5 (Location Hotspot Analysis):** Spatial clustering must compute corridor-level fatal incident rates across geographic coordinates.
- **FR-6 (Audit Persistence):** All inference queries, inputs, probability distributions, and explanation summaries must be logged into an ACID-compliant SQLite database.

### 3.2 Non-Functional Requirements
- **NFR-1 (Inference Latency):** Tabular prediction response time $\le 150\,\text{ms}$ on standard CPU; Image CNN + Grad-CAM generation $\le 600\,\text{ms}$.
- **NFR-2 (Reproducibility):** Deterministic random seeds (`seed=42`) across NumPy, Scikit-learn, and PyTorch data loaders.
- **NFR-3 (Modularity):** Clean separation of concerns across `backend/models/`, `backend/data_processing.py`, `backend/training.py`, `backend/evaluation.py`, and `frontend/dist/`.
- **NFR-4 (Hardware Feasibility):** Complete execution capability on standard commodity hardware (Intel/AMD x86_64 CPU, 8GB RAM) without requiring enterprise GPUs.

---

## 4. Criterion 4: Feasibility of Proposed AI Solution (1.0 Mark)

### 4.1 Data Feasibility
- **Tabular Data:** Verified dataset of 20,000 real Indian road accident records covering major urban hubs (Bengaluru, Pune, Mumbai, Delhi) with authentic class distributions: Minor (55.1%), Serious (30.0%), Fatal (14.9%).
- **Visual Data:** Dedicated repository of 112 authentic road surface hazard images partitioned into `Plain` and `Pothole` classes.

### 4.2 Computational & Algorithmic Feasibility
- **KAN Implementation:** Efficient Cox-de Boor B-spline recursion vectorized in PyTorch, avoiding memory explosion through grid size $G=5$ and spline order $k=3$.
- **Autoencoder Bottleneck:** Dimension reduction from $D=20$ preprocessed dimensions to latent dimension $d=16$, ensuring lightweight parameter count ($< 25,000$ trainable parameters).
- **CNN Architecture:** Lightweight 4-layer conv architecture (32, 64, 128, 256 channels) with adaptive average pooling, training to convergence in 6 epochs within 45 seconds on standard CPU.

---

## 5. Criterion 5: Documentation Quality & References (1.0 Mark)

### 5.1 Architecture & Artifact Documentation
- Master launch script: `run.py`
- Full test suite: `tests/test_pipeline.py` (15/15 passing unit tests)
- System Architecture Diagrams: `SYSTEM_ARCHITECTURE_DIAGRAMS.md` (9 detailed Mermaid diagrams)
- Oral Defense Guide: `FACULTY_REVIEW_PREPARATION.md` (30+ comprehensive Q&A pairs)

### 5.2 Key Academic References
1. **Liu, Z., et al. (2024).** *KAN: Kolmogorov-Arnold Networks.* arXiv:2404.19756.
2. **Selvaraju, R. R., et al. (2017).** *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.* IEEE ICCV, pp. 618-626.
3. **Lundberg, S. M., & Lee, S.-I. (2017).** *A Unified Approach to Interpreting Model Predictions.* NeurIPS 30.
4. **Ministry of Road Transport and Highways (MoRTH), Government of India (2022).** *Road Accidents in India Annual Report.*
5. **Hinton, G. E., & Salakhutdinov, R. R. (2006).** *Reducing the Dimensionality of Data with Neural Networks.* Science, 313(5786), pp. 504-507.
