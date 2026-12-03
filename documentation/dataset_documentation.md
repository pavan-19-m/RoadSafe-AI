# RoadSafe AI -- Dataset Documentation

## 1. Tabular Accident Severity Dataset (`data/rta_dataset_raw.csv`)

### Provenance and Metadata
- **Dataset Name:** Road Traffic Accident (RTA) Dataset -- Addis Ababa Sub-City Police Departments
- **Original Source:** Addis Ababa Sub-City Police Departments (publicly curated for severity classification research)
- **Source URL:** `https://raw.githubusercontent.com/avikumart/Road-Traffic-Severity-Classification-Project/main/RTA%20Dataset.csv`
- **Geographic Coverage:** Addis Ababa, Ethiopia (International dataset; **not** an Indian dataset -- no India-specific validation is claimed)
- **Time Period:** 2017--2020
- **Date Downloaded:** 2026-11-28
- **SHA-256 Hash:** `975716a9e7014e5f49eaca3cf7ba282f3fa7a36db3a30fca79d7cb42e06df053`
- **Record Count:** 12,316 rows, 32 columns, 0 exact duplicate rows

### Target Definition and Class Distribution
Original column `Accident_severity` is mapped strictly to the three primary classes:
- `Slight Injury` -> `Minor` (0): **10,415 records (84.56%)**
- `Serious Injury` -> `Serious` (1): **1,743 records (14.15%)**
- `Fatal injury` -> `Fatal` (2): **158 records (1.28%)**

### Leakage Prevention
The following post-outcome or casualty-specific columns are **strictly excluded** from predictive features:
- `Number_of_casualties` (direct post-outcome count)
- `Casualty_severity`, `Casualty_class`, `Sex_of_casualty`, `Age_band_of_casualty`, `Work_of_casuality`, `Fitness_of_casuality` (post-outcome casualty records)
- `Cause_of_accident` (post-investigation label)

### Known Limitations
- Severe class imbalance (`Fatal` is 1.28% of records), making Macro-F1 essential alongside accuracy.
- Missingness in vehicle/driver metadata (`Defect_of_vehicle`: 4,427 missing; `Service_year_of_vehicle`: 3,928 missing; `Types_of_Junction`: 887 missing).
- Geographic coverage is Addis Ababa, not India; models trained on this dataset do not generalize to Indian road conditions without local retraining.
- No latitude/longitude coordinates are present in `rta_dataset_raw.csv`; therefore, geographic hotspot maps are not fabricated for this dataset.

---

## 2. Road Hazard Image Dataset (`data/images/train/`)

- **Classes:** `Plain` (60 JPEG images) and `Pothole` (52 JPEG images), total 112 images.
- **Integrity Check:** 0 corrupt images; 99 distinct resolutions (resized to 224x224 during preprocessing).
- **Task Separation:** Used strictly for binary road-surface hazard classification (`Plain` vs `Pothole`) and Grad-CAM visual attribution. Not mapped to tabular `Minor`/`Serious`/`Fatal` labels.
- **Limitation:** Small dataset size (112 images); split 70/15/15 into Train (~78), Validation (~17), and Held-Out Test (~17) with data augmentation on Train only.

---

## 3. Legacy Synthetic Dataset Removal

The previously present `data/indian_roads_dataset.csv` had no verifiable publisher/license and exhibited near-zero feature-target mutual information (`max MI = 0.0106`). It has been excluded from research training and evaluation.

---

## 4. Traffic Accident Scene Dataset (`data/accident_scene_images/`)
- **Source:** HuggingFace `hiennguyen9874/traffic-accident-detection` (120 balanced samples downloaded: `60` `Accident` with `is_accident=True`, `60` `Non_Accident` with `is_accident=False`).
- **Split:** Stratified 70% Train (`84`) / 10% Validation (`12`) / 20% Held-Out Test (`24`).
- **Model:** `AccidentSceneCNN` (ResNet18 transfer learning, Grad-CAM on `layer4[-1]`).
- **Object Detection:** `FasterRCNN-MobileNetV3-Large-320-FPN` pretrained on COCO 2017 (detects `car`, `motorcycle`, `bus`, `truck`, `bicycle`, `person`, `traffic light`, `stop sign`).
- **Explicit Unsupported Tasks:** Helmet detection, seatbelt detection, and part-level vehicle damage segmentation are not trained/supported and are explicitly reported as unsupported.
