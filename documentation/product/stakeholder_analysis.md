# RoadSafe AI — Stakeholder Analysis

| Stakeholder | Role / Category | Needs & Expectations | System Permissions | Key Interaction Touchpoints |
| :--- | :--- | :--- | :--- | :--- |
| **Traffic Safety Analyst** | Primary User | Run severity predictions, inspect What-If scenarios, read natural-language SHAP reports, analyze accident images, export PDF/MD reports. | `ANALYST` | Prediction, Simulator, Batch Prediction, SHAP, Images, Gallery, Reports |
| **ML / AI Researcher** | Primary User | Upload datasets, inspect data quality/EDA, launch training jobs, compare 4 models + HAKA ablation, run 20+ image experiments. | `ANALYST` / `ADMIN` | Datasets, Models & Training, Experiments, Research Docs |
| **Academic / Faculty Reviewer** | Secondary User | Verify scientific rigor, inspect benchmark tables, review literature & viva docs, browse Grad-CAM gallery without modifying state. | `VIEWER` | Landing Page, Research Docs, Dashboard, Models, Gallery, Reports |
| **System Administrator** | Operational User | Manage user accounts and RBAC roles, monitor system health/metrics, inspect audit logs. | `ADMIN` | Admin Users, Audit Logs, System Health/Metrics |
