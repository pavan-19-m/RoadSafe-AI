"""
Comprehensive Automated Test Suite for RoadSafe AI System.
Tests data preprocessing, target leakage guards, all 4 tabular models,
image CNN, Grad-CAM, SHAP explainability, and backend API handlers.
"""

import os
import unittest
import numpy as np
import pandas as pd
import torch
import asyncio
from PIL import Image

# Import backend modules
from backend.data_processing import (
    validate_and_clean_data,
    AccidentDataPreprocessor,
    LEAKAGE_COLUMNS,
    REVERSE_LABEL_MAPPING
)
from backend.models.tabular_models import (
    LogisticRegressionBaseline,
    GradientBoostingBenchmark,
    StandaloneKANWrapper
)
from backend.models.haka import HAKAModel
from backend.models.image_cnn import RoadHazardCNN
from backend.gradcam import GradCAM, generate_gradcam_visualizations
from backend.location_analysis import analyze_accident_hotspots
from backend.main import (
    get_dashboard_stats,
    get_four_models_evaluation,
    predict_severity,
    get_sample_images,
    classify_image_and_gradcam,
    get_review1_rubric,
    TabularPredictionInput
)


class TestDataProcessingAndLeakage(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "accident_id": ["ACC_001", "ACC_002", "ACC_003", "ACC_004", "ACC_005"],
            "casualties": [1, 3, 0, 4, 2],
            "risk_score": [0.35, 0.88, 0.12, 0.95, 0.60],
            "road_type": ["highway", "urban", "rural", "highway", "urban"],
            "weather": ["clear", "rain", "fog", "clear", "fog"],
            "visibility": ["high", "medium", "low", "high", "low"],
            "lighting": ["daylight", "darkness", "dusk_dawn", "daylight", "darkness"],
            "traffic_density": ["low", "high", "medium", "high", "medium"],
            "vehicles_involved": [2, 3, 1, 4, 2],
            "hour": [14, 22, 6, 18, 2],
            "day_of_week": ["Monday", "Friday", "Sunday", "Saturday", "Tuesday"],
            "accident_severity": ["Minor", "Serious", "Fatal", "Fatal", "Minor"],
            "latitude": [12.9716, 13.0827, 12.9352, 13.0358, 12.9856],
            "longitude": [77.5946, 77.5877, 77.6245, 77.5970, 77.6050]
        })

    def test_target_leakage_shield(self):
        """Ensures post-accident consequence columns (casualties, risk_score, ID) are strictly omitted."""
        preprocessor = AccidentDataPreprocessor()
        X, y = preprocessor.prepare_features_and_target(self.df)

        for col in LEAKAGE_COLUMNS:
            self.assertNotIn(col, X.columns, f"Target leakage variable '{col}' found in feature matrix!")

    def test_label_mapping(self):
        """Verifies target labels are mapped to integer classes 0, 1, 2."""
        preprocessor = AccidentDataPreprocessor()
        _, y = preprocessor.prepare_features_and_target(self.df)
        unique_labels = set(y.unique())
        self.assertTrue(unique_labels.issubset({0, 1, 2}), f"Unexpected labels: {unique_labels}")

    def test_preprocessor_fit_transform(self):
        """Tests that fit_transform scales numericals and one-hot encodes categoricals."""
        preprocessor = AccidentDataPreprocessor()
        X, y = preprocessor.prepare_features_and_target(self.df)
        X_trans = preprocessor.fit_transform(X)

        self.assertIsInstance(X_trans, np.ndarray)
        self.assertEqual(X_trans.shape[0], len(self.df))
        self.assertGreater(X_trans.shape[1], 10)
        self.assertFalse(np.isnan(X_trans).any())


class TestTabularModels(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        torch.manual_seed(42)
        # 100 samples, 20 features, 3 classes
        self.X_train = np.random.randn(100, 20).astype(np.float32)
        self.y_train = np.random.choice([0, 1, 2], size=100)
        self.X_test = np.random.randn(20, 20).astype(np.float32)

    def test_logistic_regression(self):
        """Tests Model 1: Multiclass Logistic Regression."""
        model = LogisticRegressionBaseline()
        model.fit(self.X_train, self.y_train)
        preds = model.predict(self.X_test)
        probs = model.predict_proba(self.X_test)

        self.assertEqual(len(preds), len(self.X_test))
        self.assertEqual(probs.shape, (len(self.X_test), 3))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(len(self.X_test)), atol=1e-5)

    def test_gradient_boosting(self):
        """Tests Model 2: Gradient Boosting (HistGradientBoostingClassifier, NOT Random Forest)."""
        model = GradientBoostingBenchmark()
        model.fit(self.X_train, self.y_train)
        preds = model.predict(self.X_test)
        probs = model.predict_proba(self.X_test)

        self.assertEqual(len(preds), len(self.X_test))
        self.assertEqual(probs.shape, (len(self.X_test), 3))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(len(self.X_test)), atol=1e-5)

    def test_standalone_kan(self):
        """Tests Model 3: Standalone Kolmogorov-Arnold Network with B-splines."""
        model = StandaloneKANWrapper(
            input_dim=20,
            num_classes=3,
            hidden_dims=[32, 16]
        )
        model.fit(self.X_train, self.y_train, epochs=3, batch_size=32)
        preds = model.predict(self.X_test)
        probs = model.predict_proba(self.X_test)

        self.assertEqual(len(preds), len(self.X_test))
        self.assertEqual(probs.shape, (len(self.X_test), 3))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(len(self.X_test)), atol=1e-4)

    def test_haka_model_forward_and_loss(self):
        """Tests Model 4: Proposed Hybrid Attention-KAN-Autoencoder architecture."""
        model = HAKAModel(
            input_dim=20,
            latent_dim=16,
            kan_hidden_dim=16,
            num_classes=3,
            grid_size=5,
            spline_order=3,
            reconstruction_weight=0.15
        )
        x_tensor = torch.tensor(self.X_train[:10], dtype=torch.float32)
        y_tensor = torch.tensor(self.y_train[:10], dtype=torch.long)

        outputs = model(x_tensor)
        self.assertEqual(outputs["logits"].shape, (10, 3))
        self.assertEqual(outputs["x_reconstructed"].shape, (10, 20))
        self.assertEqual(outputs["attention_weights"].shape, (10, 16))

        loss_dict = model.compute_loss(x_tensor, y_tensor)
        self.assertGreater(loss_dict["total_loss"].item(), 0)
        self.assertAlmostEqual(
            loss_dict["total_loss"].item(),
            loss_dict["classification_loss"].item() + 0.15 * loss_dict["reconstruction_loss"].item(),
            places=4
        )


class TestImageCNNAndGradCAM(unittest.TestCase):
    def setUp(self):
        self.model = RoadHazardCNN(num_classes=2)
        self.model.eval()

    def test_cnn_forward_pass(self):
        """Tests RoadHazardCNN forward pass with standard (1, 3, 224, 224) input tensor."""
        dummy_input = torch.randn(2, 3, 224, 224)
        logits = self.model(dummy_input)
        self.assertEqual(logits.shape, (2, 2))

    def test_gradcam_generation(self):
        """Tests genuine Grad-CAM generation with valid base64 image strings."""
        pil_img = Image.new("RGB", (224, 224), color=(128, 128, 128))
        input_tensor = torch.randn(1, 3, 224, 224)
        target_layer = self.model.get_target_layer()

        res = generate_gradcam_visualizations(
            model=self.model,
            target_layer=target_layer,
            pil_img=pil_img,
            input_tensor=input_tensor,
            class_names=["Plain", "Pothole"]
        )

        self.assertIn(res["predicted_class"], ["Plain", "Pothole"])
        self.assertGreaterEqual(res["confidence"], 0.0)
        self.assertLessEqual(res["confidence"], 100.0)
        self.assertTrue(res["original_image_base64"].startswith("data:image/png;base64,"))
        self.assertTrue(res["heatmap_base64"].startswith("data:image/png;base64,"))
        self.assertTrue(res["overlay_base64"].startswith("data:image/png;base64,"))
        self.assertIn("Grad-CAM", res["explanation_note"])


class TestLocationAnalysis(unittest.TestCase):
    def test_accident_hotspots_computation(self):
        """Tests spatial clustering and risk corridor identification from coordinates."""
        df = pd.DataFrame({
            "accident_id": [f"ACC_{i:03d}" for i in range(30)],
            "city": np.random.choice(["Bengaluru", "Pune", "Mumbai"], 30),
            "latitude": np.random.uniform(12.90, 13.10, 30),
            "longitude": np.random.uniform(77.50, 77.70, 30),
            "road_type": np.random.choice(["highway", "urban", "rural"], 30),
            "accident_severity": np.random.choice(["Minor", "Serious", "Fatal"], 30),
            "weather": np.random.choice(["clear", "rain"], 30),
            "hour": np.random.randint(0, 24, 30)
        })
        res = analyze_accident_hotspots(df)
        self.assertIn("total_records_mapped", res)
        self.assertEqual(res["total_records_mapped"], 30)
        self.assertIn("city_hotspots", res)
        self.assertIn("high_risk_corridors", res)


class TestBackendAPIHandlers(unittest.TestCase):
    def test_dashboard_stats(self):
        data = get_dashboard_stats()
        self.assertIn("total_records", data)
        self.assertIn("severity_distribution", data)

    def test_models_comparison_endpoint(self):
        data = get_four_models_evaluation()
        self.assertIn("four_models_evaluation", data)
        models = data["four_models_evaluation"]
        self.assertIn("Logistic Regression", models)
        self.assertIn("Gradient Boosting", models)
        self.assertIn("Standalone KAN", models)
        self.assertIn("Proposed HAKA", models)

    def test_tabular_prediction_all_four_models(self):
        """Tests that prediction handler works for all 4 models."""
        for model_name in ["Logistic Regression", "Gradient Boosting", "Standalone KAN", "Proposed HAKA"]:
            inp = TabularPredictionInput(
                model_name=model_name,
                road_type="highway",
                weather="fog",
                visibility="low",
                lighting="darkness",
                traffic_density="high",
                vehicles_involved=3,
                hour=23,
                day_of_week="Friday",
                is_weekend=1,
                traffic_signal=0,
                lanes=4,
                temperature=18.0
            )
            data = predict_severity(inp)
            self.assertIn("predicted_severity", data)
            self.assertIn(data["predicted_severity"], ["Minor", "Serious", "Fatal"])
            self.assertIn("class_scores", data)

    def test_image_samples_and_gradcam(self):
        samples_data = get_sample_images()
        self.assertIn("samples", samples_data)
        samples = samples_data["samples"]
        self.assertGreater(len(samples), 0)

        # Async handler test with sample_id=0
        loop = asyncio.new_event_loop()
        try:
            res_data = loop.run_until_complete(classify_image_and_gradcam(file=None, sample_id=0))
        finally:
            loop.close()

        self.assertIn("predicted_class", res_data)
        self.assertIn("overlay_base64", res_data)

    def test_review1_rubric_endpoint(self):
        data = get_review1_rubric()
        self.assertEqual(len(data["criteria"]), 5)


if __name__ == "__main__":
    unittest.main()
