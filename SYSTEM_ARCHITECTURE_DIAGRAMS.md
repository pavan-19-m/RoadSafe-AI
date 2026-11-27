# RoadSafe AI — System Architecture Diagrams & Technical Blueprints

**Project Title:** Road Accident Severity Prediction Using a Hybrid Attention–KAN–Autoencoder (HAKA) Model  
**Author:** Pavan M | Atria Institute of Technology  
**Milestone:** Capstone Review 1  

This document contains 9 formal Mermaid diagrams detailing every subsystem of the RoadSafe platform.

---

## Diagram 1: High-Level End-to-End System Flow

```mermaid
flowchart TD
    subgraph DataIngestion["1. Data Ingestion & Sanitization"]
        CSV["Authentic Indian Road Dataset\n(20,000 Records, 24 Attributes)"]
        IMG["Authentic Road Surface Images\n(112 Images: Plain vs Pothole)"]
        LeakageGuard["Target Leakage Shield\n(Drops casualties, risk_score, ID)"]
        CSV --> LeakageGuard
    end

    subgraph DualPipelines["2. Dual Processing Pipelines"]
        TabularPipeline["Tabular Pipeline\n(StandardScaler + OneHotEncoder)"]
        ImagePipeline["Visual Pipeline\n(224x224 Resize + Normalize)"]
        LeakageGuard --> TabularPipeline
        IMG --> ImagePipeline
    end

    subgraph ModelSuites["3. Modeling Benchmark Suite"]
        M1["Model 1: Logistic Regression\n(Balanced Baseline)"]
        M2["Model 2: Gradient Boosting\n(HistGBM - NO RF)"]
        M3["Model 3: Standalone KAN\n(Cox-de Boor B-Splines)"]
        M4["Model 4: Proposed HAKA\n(Attention-KAN-Autoencoder)"]
        CNN["Visual Hazard CNN\n(4-Block Conv2d)"]
        
        TabularPipeline --> M1
        TabularPipeline --> M2
        TabularPipeline --> M3
        TabularPipeline --> M4
        ImagePipeline --> CNN
    end

    subgraph Explainability["4. Explainable AI (XAI) Engine"]
        SHAP["SHAP Explainer\n(Tabular Feature Attribution)"]
        GradCAM["Grad-CAM Engine\n(Conv4 Spatial Gradients)"]
        M1 & M2 & M3 & M4 -.-> SHAP
        CNN -.-> GradCAM
    end

    subgraph Serving["5. Full-Stack Delivery"]
        FastAPI["FastAPI REST Server (Port 8000)"]
        SQLite[("SQLite Database\n(roadsafe.db)")]
        Frontend["Mounted Single-Page React Web UI\n(frontend/dist/index.html)"]
        
        M1 & M2 & M3 & M4 --> FastAPI
        CNN --> FastAPI
        SHAP --> FastAPI
        GradCAM --> FastAPI
        FastAPI <--> SQLite
        FastAPI --> Frontend
    end
```

---

## Diagram 2: Tabular Preprocessing & Target Leakage Shield

```mermaid
flowchart LR
    RawInput["Raw CSV Record\n(24 Columns)"] --> Splitter{"Feature Filter"}
    
    Splitter -- "STRICTLY BLOCKED\n(Consequence Leakage)" --> Blocked["casualties\nrisk_score\naccident_id"]
    Blocked --> Trash(["Discarded Prior to Fitting"])

    Splitter -- "ALLOWED PREDICTORS" --> Allowed["Categorical & Numerical\nPredictor Variables"]
    
    subgraph PreprocessingEngine["AccidentDataPreprocessor"]
        Allowed --> NumCatSplit{"Feature Type"}
        NumCatSplit -- "Numerical" --> Scaler["StandardScaler\n(lanes, hour, vehicles, temp)"]
        NumCatSplit -- "Categorical" --> OHE["OneHotEncoder\n(weather, road_type, lighting, etc.)"]
        Scaler --> Concat["Concatenation Layer\n(D = 20 Transformed Dimensions)"]
        OHE --> Concat
    end

    Concat --> TrainTest{"Stratified Split (80/20)"}
    TrainTest --> XTrain["Train Matrix (16,000 x 20)"]
    TrainTest --> XTest["Test Matrix (4,000 x 20)"]
```

---

## Diagram 3: Four-Model Benchmark Architecture

```mermaid
flowchart TD
    FeatureMatrix["Input Feature Matrix X in R^20"]

    subgraph LinearFamily["Linear Baseline"]
        M1["Model 1: Multiclass Logistic Regression\nSolver: L-BFGS, Class-Weight: Balanced\nEmpirical Acc: 31.1% | F1: 0.2903"]
    end

    subgraph TreeFamily["Tree Ensemble"]
        M2["Model 2: HistGradientBoostingClassifier\nMax Depth: 8, Min Samples Leaf: 20\nEmpirical Acc: 30.6% | F1: 0.2885"]
    end

    subgraph SplineFamily["Univariate Spline Networks"]
        M3["Model 3: Standalone KAN\nLearnable B-splines directly on R^20\nEmpirical Acc: 38.7% | F1: 0.3291 (RANK 1)"]
    end

    subgraph HybridFamily["Proposed Deep Hybrid"]
        M4["Model 4: Proposed HAKA\nAutoencoder + Latent Attention + KAN Splines\nEmpirical Acc: 25.7% | F1: 0.2578"]
    end

    FeatureMatrix --> M1
    FeatureMatrix --> M2
    FeatureMatrix --> M3
    FeatureMatrix --> M4

    M1 & M2 & M3 & M4 --> Evaluator["Unified Multi-Model Evaluator\n(Accuracy, Precision, Recall, Macro-F1, Confusion Matrix)"]
```

---

## Diagram 4: Kolmogorov-Arnold Network (KAN) Node vs Edge B-Splines

```mermaid
flowchart LR
    subgraph TraditionalMLP["Traditional MLP (Universal Approx Theorem)"]
        N1["Input x1"] -- "Linear Weight w1" --> SumNode["Summation Node\nsum(w_i * x_i)"]
        N2["Input x2"] -- "Linear Weight w2" --> SumNode
        SumNode --> ActNode["Fixed Non-Linear Activation\n(ReLU, GELU, or SiLU)"]
        ActNode --> OutMLP["Output y"]
    end

    subgraph KANStructure["Kolmogorov-Arnold Network (KAN Theorem)"]
        K1["Input x1"] -- "phi_1(x) = w_b*SiLU(x) + sum(c_k * B_k(x))" --> KSum["Summation Node (sigma)"]
        K2["Input x2"] -- "phi_2(x) = w_b*SiLU(x) + sum(c_k * B_k(x))" --> KSum
        KSum --> OutKAN["Output y\n(No Node Activation Needed)"]
    end
```

---

## Diagram 5: Proposed HAKA Internal Architecture & Multi-Task Loss

```mermaid
flowchart TD
    XInput["Input Vector x in R^20"] --> Enc["Autoencoder Encoder\nLinear(20, 16) -> LayerNorm -> LeakyReLU"]
    Enc --> LatentZ["Latent Representation z in R^16"]
    
    subgraph ReconstructionBranch["Unsupervised Reconstruction Regularization"]
        LatentZ --> Dec["Autoencoder Decoder\nLinear(16, 20) -> LeakyReLU"]
        Dec --> XRec["Reconstructed Vector x_hat in R^20"]
    end

    subgraph AttentionBranch["Latent Feature Attention"]
        LatentZ --> AttnGate["Soft Feature Gating\na = Sigmoid(W_a * z + b)"]
        LatentZ & AttnGate --> AttnProd["Elementwise Attended Latent\nz_attn = z (.) a"]
    end

    subgraph KANSplineBranch["KAN Spline Classification Engine"]
        AttnProd --> KAN1["KANLinear Layer 1 (16 -> 16)\nOrder-3 B-Splines"]
        KAN1 --> Norm1["LayerNorm"]
        Norm1 --> KAN2["KANLinear Layer 2 (16 -> 16)\nOrder-3 B-Splines"]
        KAN2 --> Norm2["LayerNorm"]
        Norm2 --> ClassHead["Classification Head\nLinear(16, 16) -> ReLU -> Linear(16, 3)"]
        ClassHead --> Softmax["Softmax Layer"]
        Softmax --> Logits["Probabilities: Minor, Serious, Fatal"]
    end

    subgraph LossModule["Multi-Task Joint Objective"]
        XRec & XInput --> RecLoss["MSE Loss: L_rec = ||x - x_hat||^2"]
        Logits --> CELoss["Cross-Entropy Loss: L_CE(y_hat, y)"]
        RecLoss & CELoss --> JointLoss["Total Loss: L_total = L_CE + 0.15 * L_rec"]
    end
```

---

## Diagram 6: Road Hazard CNN Architecture

```mermaid
flowchart LR
    ImgInput["Input Image (3 x 224 x 224)"] --> Block1["Block 1: Conv2d(3, 32)\nBN + ReLU + MaxPool\n(32 x 112 x 112)"]
    Block1 --> Block2["Block 2: Conv2d(32, 64)\nBN + ReLU + MaxPool\n(64 x 56 x 56)"]
    Block2 --> Block3["Block 3: Conv2d(64, 128)\nBN + ReLU + MaxPool\n(128 x 28 x 28)"]
    Block3 --> Block4["Block 4: Conv2d(128, 256) (Target Layer conv4)\nBN + ReLU + MaxPool\n(256 x 14 x 14)"]
    Block4 --> AAP["AdaptiveAvgPool2d(4, 4)\n(256 x 4 x 4 = 4096)"]
    AAP --> Drop["Dropout(0.4)"]
    Drop --> FC1["Linear(4096, 128) -> ReLU"]
    FC1 --> FC2["Linear(128, 2)"]
    FC2 --> OutHazard["Binary Logits:\nPlain vs Pothole (78.3% Val Acc)"]
```

---

## Diagram 7: Grad-CAM Gradient Backpropagation & Heatmap Overlay

```mermaid
flowchart TD
    Img["Pothole / Road Image (224x224)"] --> ForwardPass["CNN Forward Pass"]
    ForwardPass --> Conv4Acts["Layer conv4 Feature Activations: A^k"]
    ForwardPass --> PredScore["Class Score Y^c (e.g. Pothole)"]
    
    PredScore --> Backprop["Backpropagation: d(Y^c) / d(A^k)"]
    Backprop --> GAP["Global Average Pooling across spatial dims\nalpha_k^c = (1/Z) * sum_i sum_j (dY^c / dA_ij^k)"]
    
    GAP & Conv4Acts --> WeightedSum["Linear Combination: sum_k (alpha_k^c * A^k)"]
    WeightedSum --> ReLUOp["ReLU Non-Linearity\n(Retain Positive Attributions)"]
    ReLUOp --> RawCAM["2D Raw CAM Heatmap (14x14)"]
    
    RawCAM --> BilinearResize["Bilinear Interpolation to (224x224)"]
    BilinearResize --> JetColormap["Apply Jet Colormap (RGB)"]
    
    JetColormap & Img --> Blend["Overlay Blending\n0.55 * Original + 0.45 * Heatmap"]
    Blend --> OutputVisual["Final Visual Overlay in Web UI"]
```

---

## Diagram 8: SHAP Tabular Feature Attribution Flow

```mermaid
flowchart LR
    UserQuery["User Input Vector x"] --> ModelWrapper["Trained Tabular Model\n(e.g. Standalone KAN)"]
    BackgroundData["Stratified Background Dataset (N=100)"] --> SHAPKernel["SHAP Explainer Engine\n(TreeExplainer / PermutationExplainer)"]
    
    UserQuery --> SHAPKernel
    ModelWrapper --> SHAPKernel

    SHAPKernel --> ShapleyValues["Compute Shapley Values phi_i\nphi_i = sum (weight * [f(S U {i}) - f(S)])"]
    
    ShapleyValues --> Sorter{"Attribution Direction"}
    Sorter -- "phi_i > 0" --> RiskFactors["Top Risk-Increasing Features\n(e.g., Dense Fog, Darkness)"]
    Sorter -- "phi_i < 0" --> ProtectiveFactors["Top Protective Features\n(e.g., Daylight, Low Traffic)"]
    
    RiskFactors & ProtectiveFactors --> XAICard["Tabular Explainability Card in UI"]
```

---

## Diagram 9: Full-Stack Web Deployment & REST API Topology

```mermaid
flowchart TD
    subgraph ClientLayer["User Interface (Browser)"]
        Browser["Chrome / Edge Browser\nhttp://127.0.0.1:8000"]
        UI["Mounted Single-Page Application\nHTML5 + CSS3 + Modern React\n(frontend/dist/index.html)"]
        Browser --> UI
    end

    subgraph APILayer["FastAPI Application Server"]
        Uvicorn["Uvicorn ASGI Server"]
        Router["FastAPI Application Router"]
        
        Uvicorn --> Router
        Router --> Ep1["GET /api/dashboard/stats"]
        Router --> Ep2["GET /api/data/preview"]
        Router --> Ep3["GET /api/evaluate/four-models"]
        Router --> Ep4["POST /api/predict"]
        Router --> Ep5["POST /api/image/classify-gradcam"]
        Router --> Ep6["GET /api/location/hotspots"]
        Router --> Ep7["GET /api/docs/review1"]
    end

    subgraph PersistenceLayer["Local Persistence"]
        DB[("SQLite Database\ndata/roadsafe.db")]
        ModelsDir["Saved Model Checkpoints\nsaved_models/*.joblib & *.pt"]
    end

    UI -- "REST JSON Requests" --> Uvicorn
    Router <--> DB
    Router <--> ModelsDir
```
