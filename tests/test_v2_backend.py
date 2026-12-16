"""Comprehensive unit and integration tests for RoadSafe AI v2."""

import io
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# Isolate CI and local test runtime from application data.
import tempfile
from pathlib import Path

_TEST_RUNTIME = Path(tempfile.mkdtemp(prefix="roadsafe-ci-"))

os.environ["DATABASE_URL"] = (
    f"sqlite:///{(_TEST_RUNTIME / 'test_roadsafe_v2.db').as_posix()}"
)
os.environ["STORAGE_BACKEND"] = "local"
os.environ["LOCAL_STORAGE_DIR"] = (
    _TEST_RUNTIME / "storage_objects"
).as_posix()
os.environ["USE_CELERY_BROKER"] = "false"
os.environ["APP_ENV"] = "test"

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from fastapi.testclient import TestClient

from backend.app.main import app, bootstrap_default_users
from backend.app.db.base import Base
from backend.app.db.session import engine
from backend.app.ml.preprocessing import clean_and_validate_dataframe, prepare_stratified_splits
from backend.app.ml.kan import StandaloneKAN
from backend.app.ml.haka import HAKAModel
from backend.app.ml.tabular_models import build_logistic_regression, build_gradient_boosting
from backend.app.ml.evaluator import evaluate_predictions
from backend.app.ml.image_cnn import RoadHazardCNN
from backend.app.ml.gradcam import run_gradcam_inference
from backend.app.ml.shap_explainer import compute_global_shap, compute_local_shap
from backend.app.security.upload_security import validate_csv_upload, validate_image_upload
from backend.app.core.exceptions import AppError


@pytest.fixture(scope="module")
def client():
    Base.metadata.create_all(bind=engine)
    bootstrap_default_users()
    with TestClient(app) as c:
        yield c


def _login(client: TestClient, email: str, password: str) -> dict:
    r = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    data = r.json()
    return {"Authorization": f"Bearer {data['access_token']}"}


def _make_sample_csv_bytes(n: int = 90) -> bytes:
    rng = np.random.default_rng(42)
    severities = ["Slight Injury"] * (n // 3) + ["Serious Injury"] * (n // 3) + ["Fatal injury"] * (n - 2 * (n // 3))
    df = pd.DataFrame({
        "Time": [f"{i % 24:02d}:15:00" for i in range(n)],
        "Day_of_week": rng.choice(["Monday", "Friday", "Sunday"], size=n),
        "Weather_conditions": rng.choice(["Normal", "Raining", "Fog or mist"], size=n),
        "Light_conditions": rng.choice(["Daylight", "Darkness - lights lit"], size=n),
        "Number_of_vehicles_involved": rng.integers(1, 5, size=n),
        "Number_of_casualties": rng.integers(1, 4, size=n),  # leakage column!
        "Accident_severity": severities,
    })
    return df.to_csv(index=False).encode("utf-8")


def test_health_and_ready(client: TestClient):
    h = client.get("/api/v1/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    r = client.get("/api/v1/ready")
    assert r.status_code == 200
    assert r.json()["checks"]["database"] == "ok"

    m = client.get("/api/v1/metrics")
    assert m.status_code == 200
    assert "roadsafe_http_requests_total" in m.text


def test_auth_and_rbac(client: TestClient):
    # Unauthenticated rejected
    assert client.get("/api/v1/datasets").status_code == 401

    viewer_hdr = _login(client, "viewer@roadsafe.ai", "Viewer@12345")
    analyst_hdr = _login(client, "analyst@roadsafe.ai", "Analyst@12345")
    admin_hdr = _login(client, "admin@roadsafe.ai", "Admin@12345")

    # Viewer cannot upload dataset or access admin users
    csv_bytes = _make_sample_csv_bytes()
    r_v = client.post(
        "/api/v1/datasets",
        headers=viewer_hdr,
        files={"file": ("test.csv", csv_bytes, "text/csv")},
        data={"name": "Viewer Attempt"},
    )
    assert r_v.status_code == 403
    assert client.get("/api/v1/users", headers=viewer_hdr).status_code == 403

    # Analyst cannot access admin audit logs
    assert client.get("/api/v1/admin/audit-logs", headers=analyst_hdr).status_code == 403

    # Admin can access audit logs & users
    assert client.get("/api/v1/admin/audit-logs", headers=admin_hdr).status_code == 200
    assert client.get("/api/v1/users", headers=admin_hdr).status_code == 200


def test_upload_security_rejects_malicious():
    with pytest.raises(AppError):
        validate_csv_upload("malware.exe", b"MZ\x90\x00\x03\x00")
    with pytest.raises(AppError):
        validate_csv_upload("payload.csv", b"<script>alert(1)</script>")
    with pytest.raises(AppError):
        validate_image_upload("bad.jpg", b"not-an-image")


def test_preprocessing_leakage_and_models():
    df = pd.read_csv(io.BytesIO(_make_sample_csv_bytes(90)))
    df_clean, report = clean_and_validate_dataframe(df)
    assert "number_of_casualties" in report["leakage_columns_excluded"]
    assert "number_of_casualties" not in report["selected_features"]

    splits = prepare_stratified_splits(
        df_clean,
        numeric_cols=report["numeric_features"],
        categorical_cols=report["categorical_features"],
        random_seed=42,
    )
    assert len(splits.y_train) + len(splits.y_val) + len(splits.y_test) == 90

    # Train & evaluate all 4 model types
    lr = build_logistic_regression().fit(splits.X_train, splits.y_train)
    gb = build_gradient_boosting(max_iter=10).fit(splits.X_train, splits.y_train)
    kan = StandaloneKAN(input_dim=splits.X_train.shape[1], num_classes=3, hidden_dim=8)
    haka = HAKAModel(input_dim=splits.X_train.shape[1], num_classes=3, latent_dim=8, kan_hidden_dim=8)

    for m in (lr, gb, kan, haka):
        probs = m.predict_proba(splits.X_test)
        assert probs.shape == (len(splits.y_test), 3)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)

    metrics = evaluate_predictions(splits.y_test, lr.predict(splits.X_test))
    assert "macro_f1" in metrics and "confusion_matrix" in metrics

    # SHAP LinearExplainer + KernelExplainer
    g_shap = compute_global_shap(lr, "logistic_regression", splits.X_train, splits.feature_names)
    assert g_shap["explainer"] == "LinearExplainer"
    l_shap = compute_local_shap(haka, "haka", splits.X_test[0], splits.X_train, splits.feature_names)
    assert len(l_shap["contributions"]) > 0


def test_gradcam_real_heatmap():
    cnn = RoadHazardCNN(num_classes=2)
    img = Image.new("RGB", (128, 128), color=(110, 110, 110))
    res = run_gradcam_inference(cnn, img, target_class=1)
    assert res["predicted_class"] in ("Plain", "Pothole")
    assert res["target_layer"] == "conv4"
    assert len(res["heatmap_png"]) > 100
    assert len(res["overlay_png"]) > 100


def test_end_to_end_api_dataset_eda_and_report(client: TestClient):
    analyst_hdr = _login(client, "analyst@roadsafe.ai", "Analyst@12345")
    up = client.post(
        "/api/v1/datasets",
        headers=analyst_hdr,
        files={"file": ("synthetic_unit.csv", _make_sample_csv_bytes(90), "text/csv")},
        data={"name": "Unit Test Synthetic Dataset", "is_synthetic": "true"},
    )
    assert up.status_code == 201, up.text
    ds_id = up.json()["id"]
    assert up.json()["is_synthetic"] is True

    prev = client.get(f"/api/v1/datasets/{ds_id}/preview", headers=analyst_hdr)
    assert prev.status_code == 200
    assert len(prev.json()["records"]) > 0

    eda = client.get(f"/api/v1/datasets/{ds_id}/analysis", headers=analyst_hdr)
    assert eda.status_code == 200
    assert eda.json()["total_records"] == 90

    rep = client.post("/api/v1/reports", headers=analyst_hdr, json={"title": "Test Report", "dataset_id": ds_id})
    assert rep.status_code == 201
    rep_id = rep.json()["id"]
    dl = client.get(f"/api/v1/reports/{rep_id}/download", headers=analyst_hdr)
    assert dl.status_code == 200
    assert "# Test Report" in dl.text


def test_image_structured_report_and_20plus_batch_experiment(client: TestClient):
    # Verify public landing page & research route serve compiled SPA
    spa_home = client.get("/")
    assert spa_home.status_code == 200 and "RoadSafe AI" in spa_home.text
    spa_res = client.get("/research")
    assert spa_res.status_code == 200

    analyst_hdr = _login(client, "analyst@roadsafe.ai", "Analyst@12345")

    # Vision models-info endpoint
    minfo = client.get("/api/v1/images/models-info", headers=analyst_hdr)
    assert minfo.status_code == 200
    assert any(t["task_type"] == "accident_scene" for t in minfo.json()["tasks"])

    # Ensure accident_scene_cnn is registered in isolated test DB
    models_resp = client.get("/api/v1/models", headers=analyst_hdr)
    if models_resp.status_code == 200 and not any(m["model_type"] == "accident_scene_cnn" for m in models_resp.json()):
        tr_cnn = client.post("/api/v1/images/train-cnn?task_type=accident_scene&epochs=2", headers=analyst_hdr)
        assert tr_cnn.status_code == 200, tr_cnn.text

    # Single accident_scene image analysis + 6-section structured report + COCO + Grad-CAM PNG
    single = client.post("/api/v1/images/analyze?task_type=accident_scene&sample_id=0", headers=analyst_hdr)
    assert single.status_code == 200, single.text
    s_data = single.json()
    assert s_data["target_layer"] == "layer4[-1]"
    report = s_data["structured_report"]
    for key in (
        "A_incident_image_overview",
        "B_what_is_visibly_happening",
        "C_vehicle_damage",
        "D_safety_indicators",
        "E_possible_contributing_factors",
        "F_unknown_or_unverifiable_information",
    ):
        assert key in report
    assert "Not supported" in report["D_safety_indicators"]["helmet_visibility_and_detection"]

    gcam_img = client.get(f"/api/v1/images/analyses/{s_data['id']}/gradcam?kind=overlay", headers=analyst_hdr)
    assert gcam_img.status_code == 200 and gcam_img.headers["content-type"].startswith("image/png")
    ann_img = client.get(f"/api/v1/images/analyses/{s_data['id']}/gradcam?kind=annotated", headers=analyst_hdr)
    assert ann_img.status_code == 200 and ann_img.headers["content-type"].startswith("image/png")

    # 20+ image held-out accident_scene batch experiment (24 images)
    batch = client.post(
        "/api/v1/images/batch-analyze?task_type=accident_scene&use_heldout_test=true&name=Pytest%2024-Image%20Exp",
        headers=analyst_hdr,
    )
    assert batch.status_code == 200, batch.text
    b_data = batch.json()
    assert b_data["total_processed"] >= 20
    assert "accuracy" in b_data["metrics"]
    assert "confusion_matrix" in b_data["metrics"]

    exps = client.get("/api/v1/images/experiments", headers=analyst_hdr)
    assert exps.status_code == 200
    assert len(exps.json()) >= 1



@pytest.fixture(scope="module")
def active_logistic_model(client):
    import time

    analyst_hdr = _login(
        client, "analyst@roadsafe.ai", "Analyst@12345"
    )
    admin_hdr = _login(
        client, "admin@roadsafe.ai", "Admin@12345"
    )

    up = client.post(
        "/api/v1/datasets",
        headers=analyst_hdr,
        files={
            "file": (
                "ci_training.csv",
                _make_sample_csv_bytes(90),
                "text/csv",
            )
        },
        data={
            "name": "CI Logistic Regression Dataset",
            "is_synthetic": "true",
        },
    )
    assert up.status_code == 201, up.text

    tr = client.post(
        "/api/v1/training",
        headers=analyst_hdr,
        json={
            "dataset_id": up.json()["id"],
            "model_types": ["logistic_regression"],
        },
    )
    assert tr.status_code in (200, 201, 202), tr.text
    job_id = tr.json()["id"]

    deadline = time.monotonic() + 120

    while time.monotonic() < deadline:
        st = client.get(
            f"/api/v1/training/{job_id}",
            headers=analyst_hdr,
        )
        assert st.status_code == 200, st.text

        status = st.json()["status"]

        if status == "COMPLETED":
            break

        assert status not in ("FAILED", "CANCELLED"), st.text
        time.sleep(0.5)
    else:
        pytest.fail("Test model training timed out")

    models = client.get(
        "/api/v1/models?model_type=logistic_regression",
        headers=admin_hdr,
    )
    assert models.status_code == 200, models.text

    candidates = [
        m for m in models.json()
        if m.get("training_job_id") == job_id
    ]
    assert len(candidates) == 1, models.text

    model = candidates[0]
    assert model["status"] == "INACTIVE", model

    endpoint = f"/api/v1/models/{model['id']}/status"

    denied = client.patch(
        endpoint,
        params={"status_value": "ACTIVE"},
        headers=analyst_hdr,
    )
    assert denied.status_code == 403, denied.text

    activated = client.patch(
        endpoint,
        params={"status_value": "ACTIVE"},
        headers=admin_hdr,
    )
    assert activated.status_code == 200, activated.text
    assert activated.json()["status"] == "ACTIVE"

    return activated.json()


def test_shap_human_readable_reasoning_report(
    client: TestClient, active_logistic_model
):
    analyst_hdr = _login(
        client, "analyst@roadsafe.ai", "Analyst@12345"
    )

    res = client.post(
        "/api/v1/explanations/shap",
        headers=analyst_hdr,
        json={"model_type": "logistic_regression"},
    )
    assert res.status_code == 200, res.text
    rr = res.json()["reasoning_report"]
    for sec in (
        "A_predicted_severity",
        "B_main_factors_influencing_prediction",
        "C_driver_related_factors",
        "D_road_related_factors",
        "E_environmental_factors",
        "F_vehicle_and_safety_factors",
        "G_what_the_model_cannot_determine",
        "H_technical_explanation",
    ):
        assert sec in rr
    assert "Not available in the input data" in rr["F_vehicle_and_safety_factors"]["safety_equipment_factors"][0]
    assert "model_version" in rr["A_predicted_severity"]
    assert "increasing_factors" in rr["B_main_factors_influencing_prediction"]


def test_haka_ablation_modes_and_evaluator_metrics():
    from backend.app.ml.evaluator import evaluate_majority_baseline
    rng = np.random.default_rng(7)
    X = rng.normal(size=(30, 12)).astype(np.float32)
    y = rng.integers(0, 3, size=30)

    for kwargs in [
        {"use_autoencoder": True, "use_attention": False, "use_residual": False},
        {"use_autoencoder": False, "use_attention": True, "use_residual": False},
        {"use_autoencoder": True, "use_attention": True, "use_residual": True},
    ]:
        m = HAKAModel(input_dim=12, num_classes=3, latent_dim=6, kan_hidden_dim=6, **kwargs)
        out = m.compute_loss(torch.tensor(X), torch.tensor(y))
        assert torch.isfinite(out["total_loss"])
        probs = m.predict_proba(X)
        met = evaluate_predictions(y, np.argmax(probs, axis=-1), y_proba=probs)
        assert "balanced_accuracy" in met
        assert "calibration" in met and "brier_score" in met["calibration"]

    maj = evaluate_majority_baseline(y, y)
    assert "majority_class" in maj


def test_gradcam_rgba_and_grayscale_handling():
    cnn = RoadHazardCNN(num_classes=2)
    for mode in ("RGBA", "L"):
        img = Image.new(mode, (96, 96), color=128 if mode == "L" else (120, 80, 60, 255))
        res = run_gradcam_inference(cnn, img, target_class=0)
        assert "is_constant_heatmap" in res
        assert len(res["overlay_png"]) > 100


def test_pdf_report_hotspots_ablation_and_batch_predict(
    client: TestClient, active_logistic_model
):
    analyst_hdr = _login(client, "analyst@roadsafe.ai", "Analyst@12345")

    # Upload dataset with city & road_type for hotspots
    rng = np.random.default_rng(11)
    n = 60
    df_geo = pd.DataFrame({
        "Time": ["10:00:00"] * n,
        "Day_of_week": ["Monday"] * n,
        "city": rng.choice(["Bengaluru", "Mumbai"], size=n),
        "road_type": rng.choice(["highway", "urban"], size=n),
        "Number_of_vehicles_involved": rng.integers(1, 4, size=n),
        "Accident_severity": rng.choice(["Slight Injury", "Serious Injury", "Fatal injury"], size=n),
    })
    up = client.post(
        "/api/v1/datasets",
        headers=analyst_hdr,
        files={"file": ("geo.csv", df_geo.to_csv(index=False).encode("utf-8"), "text/csv")},
        data={"name": "Geo Hotspot Test", "is_synthetic": "true"},
    )
    assert up.status_code == 201, up.text
    ds_id = up.json()["id"]

    hs = client.get(f"/api/v1/datasets/{ds_id}/hotspots", headers=analyst_hdr)
    assert hs.status_code == 200, hs.text
    assert len(hs.json()["location_hotspots"]) >= 1

    rep = client.post("/api/v1/reports", headers=analyst_hdr, json={"title": "PDF Test Report", "dataset_id": ds_id})
    assert rep.status_code == 201
    pdf_dl = client.get(f"/api/v1/reports/{rep.json()['id']}/download?format=pdf", headers=analyst_hdr)
    assert pdf_dl.status_code == 200
    assert pdf_dl.content.startswith(b"%PDF-")

    abl = client.get("/api/v1/models/ablation", headers=analyst_hdr)
    assert abl.status_code == 200

    # Reject inputs with insufficient model feature coverage.
    incompatible_df = pd.DataFrame({
        "Day_of_week": ["Monday"] * 15,
    })

    incompatible = client.post(
        "/api/v1/predictions/batch?model_type=logistic_regression&include_shap=false",
        headers=analyst_hdr,
        files={
            "file": (
                "incompatible.csv",
                incompatible_df.to_csv(index=False).encode("utf-8"),
                "text/csv",
            )
        },
    )
    assert incompatible.status_code == 422, incompatible.text
    assert "fewer than half" in incompatible.json()["detail"]

    # Match the controlled training dataset's feature schema.
    batch_df = pd.read_csv(
        io.BytesIO(_make_sample_csv_bytes(15))
    )
    batch_df = batch_df.drop(
        columns=["Accident_severity", "Number_of_casualties"]
    )
    batch_df["Time"] = [
        f"{i % 24:02d}:45:00" for i in range(15)
    ]

    batch = client.post(
        "/api/v1/predictions/batch?model_type=logistic_regression&include_shap=false",
        headers=analyst_hdr,
        files={"file": (
            "batch.csv",
            batch_df.to_csv(index=False).encode("utf-8"),
            "text/csv",
        )},
    )
    assert batch.status_code == 200, batch.text
    output = batch.json()
    assert output["count"] == 15
    assert len(output["predictions"]) == 15
    assert all(
        row["status"] == "predicted"
        for row in output["predictions"]
    )
    assert all(
        row["explanation_status"] == "unavailable"
        for row in output["predictions"]
    )
    assert all(
        abs(sum(row["probabilities"].values()) - 1.0) < 1e-5
        for row in output["predictions"]
    )
    assert len({
        row["prediction_id"]
        for row in output["predictions"]
    }) == 15


def _build_csv_bytes(n_rows: int, n_cols: int) -> bytes:
    """Build a valid multi-class CSV with exact n_rows and n_cols (including accident_severity)."""
    assert n_cols >= 2
    severities = ["Minor", "Serious", "Fatal"]
    feature_names = [f"feat_{idx}" for idx in range(n_cols - 1)]
    header = ",".join([*feature_names, "accident_severity"])
    lines = [header]
    for row_idx in range(n_rows):
        vals = [str((row_idx + col_idx) % 10) for col_idx in range(n_cols - 1)]
        vals.append(severities[row_idx % 3])
        lines.append(",".join(vals))
    return "\n".join(lines).encode("utf-8")


def test_large_and_wide_csv_uploads_and_limits(client: TestClient, monkeypatch):
    analyst_hdr = _login(client, "analyst@roadsafe.ai", "Analyst@12345")

    limits_resp = client.get("/api/v1/datasets/limits", headers=analyst_hdr)
    assert limits_resp.status_code == 200, limits_resp.text
    limits = limits_resp.json()
    assert limits["max_upload_size_mb"] >= 1
    assert limits["max_dataset_rows"] > 500
    assert limits["max_dataset_columns"] > 500

    cases = [
        ("small_60x5", 60, 5),
        ("tall_650x6", 650, 6),
        ("wide_60x550", 60, 550),
        ("tall_and_wide_600x520", 600, 520),
        ("larger_10000x20", 10000, 20),
    ]
    for label, rows, cols in cases:
        payload = _build_csv_bytes(rows, cols)
        inspect_resp = client.post(
            "/api/v1/datasets/inspect-upload",
            headers=analyst_hdr,
            files={"file": (f"{label}.csv", payload, "text/csv")},
        )
        assert inspect_resp.status_code == 200, f"{label} inspect failed: {inspect_resp.text}"
        inspected = inspect_resp.json()
        assert inspected["rows"] == rows
        assert inspected["column_count"] == cols
        assert len(inspected["columns"]) == cols

        up_resp = client.post(
            "/api/v1/datasets",
            headers=analyst_hdr,
            files={"file": (f"{label}.csv", payload, "text/csv")},
            data={"name": f"Dataset {label}", "source_kind": "synthetic"},
        )
        assert up_resp.status_code == 201, f"{label} upload failed: {up_resp.text}"
        ds = up_resp.json()
        assert ds["row_count"] == rows
        assert ds["column_count"] == cols

        prev_resp = client.get(f"/api/v1/datasets/{ds['id']}/preview?limit=10", headers=analyst_hdr)
        assert prev_resp.status_code == 200, prev_resp.text
        prev = prev_resp.json()
        assert prev["total_rows"] == rows
        assert len(prev["columns"]) == cols
        assert len(prev["records"]) == 10

    # Verify configurable limits reject with 413 rather than silently truncating
    from backend.app.core.config import get_settings
    settings = get_settings()
    monkeypatch.setattr(settings, "MAX_DATASET_COLUMNS", 10)
    too_wide = client.post(
        "/api/v1/datasets",
        headers=analyst_hdr,
        files={"file": ("too_wide.csv", _build_csv_bytes(10, 12), "text/csv")},
        data={"name": "Too Wide", "source_kind": "synthetic"},
    )
    assert too_wide.status_code == 413, too_wide.text
    assert "column limit" in too_wide.text.lower()

    monkeypatch.setattr(settings, "MAX_DATASET_COLUMNS", 5000)
    monkeypatch.setattr(settings, "MAX_DATASET_ROWS", 15)
    too_tall = client.post(
        "/api/v1/datasets",
        headers=analyst_hdr,
        files={"file": ("too_tall.csv", _build_csv_bytes(20, 4), "text/csv")},
        data={"name": "Too Tall", "source_kind": "synthetic"},
    )
    assert too_tall.status_code == 413, too_tall.text
    assert "row limit" in too_tall.text.lower()


def test_random_forest_rejected_from_required_comparison(client: TestClient):
    analyst_hdr = _login(client, "analyst@roadsafe.ai", "Analyst@12345")
    resp = client.post(
        "/api/v1/training",
        headers=analyst_hdr,
        json={"dataset_id": "dummy", "model_types": ["random_forest"]},
    )
    assert resp.status_code == 422, resp.text


def test_malformed_csv_vs_missing_target_errors(client: TestClient):
    analyst_hdr = _login(client, "analyst@roadsafe.ai", "Analyst@12345")

    # 1. Binary / null bytes in CSV
    null_resp = client.post(
        "/api/v1/datasets",
        headers=analyst_hdr,
        files={"file": ("nulls.csv", b"a,b\n\x00\x01,2\n", "text/csv")},
        data={"name": "Null Bytes"},
    )
    assert null_resp.status_code == 400
    assert "null bytes" in null_resp.json()["detail"].lower()

    # 2. Unclosed quote in CSV
    quote_resp = client.post(
        "/api/v1/datasets",
        headers=analyst_hdr,
        files={"file": ("bad_quote.csv", b'a,b,accident_severity\n"unclosed,1,Minor\n', "text/csv")},
        data={"name": "Bad Quote"},
    )
    assert quote_resp.status_code == 400
    assert "malformed csv syntax" in quote_resp.json()["detail"].lower()

    # 3. Inconsistent field counts across records
    fields_resp = client.post(
        "/api/v1/datasets",
        headers=analyst_hdr,
        files={"file": ("bad_fields.csv", b"a,b,accident_severity\n1,2,Minor\n1,2,3,4,5\n", "text/csv")},
        data={"name": "Bad Fields"},
    )
    assert fields_resp.status_code == 400
    assert "malformed csv syntax" in fields_resp.json()["detail"].lower()

    # 4. Valid CSV missing target column -> distinct schema error
    missing_target = client.post(
        "/api/v1/datasets",
        headers=analyst_hdr,
        files={"file": ("no_target.csv", b"col_a,col_b,col_c\n1,2,3\n", "text/csv")},
        data={"name": "No Target"},
    )
    assert missing_target.status_code == 400
    assert "target column" in missing_target.json()["detail"].lower()


@pytest.mark.parametrize("size,excel", [(2000, False), (5001, False), (5501, False), (8000, False), (10000, False), (15000, False), (10000, True)])
def test_large_prediction_job_and_export(client, active_logistic_model, size, excel):
    import csv
    import hashlib
    import time

    headers = _login(client, "analyst@roadsafe.ai", "Analyst@12345")
    frame = pd.read_csv(io.BytesIO(_make_sample_csv_bytes(size))).drop(columns="Accident_severity")
    if size == 5001:
        frame.loc[0, "Accident_severity"] = "invalid label"
        frame.loc[1:, "Accident_severity"] = "Minor"
    raw = frame.to_csv(index=False).encode()
    upload = io.BytesIO()
    if excel:
        frame.to_excel(upload, index=False, engine="openpyxl")
    response = client.post(
        "/api/v1/predictions/batch-jobs",
        params={"model_id": active_logistic_model["id"], "include_shap": "false"},
        headers=headers, files={"file": ("unseen.xlsx", upload.getvalue()) if excel else ("unseen.csv", raw)},
        data={"mapping": '{"target":"Accident_severity","confirmed_injury_semantics":true}'}
        if size == 5001 else {},
    )
    assert response.status_code == 202, response.text
    path = f"/api/v1/predictions/batch-jobs/{response.json()['job_id']}"
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        status_response = client.get(path, headers=headers)
        assert status_response.status_code == 200, status_response.text
        status = status_response.json()
        assert status["status"] not in {"FAILED", "CANCELLED"}, status
        if status["status"] == "COMPLETED":
            break
        time.sleep(0.4)
    else:
        pytest.fail("Large inference job timed out")
    assert status["processed_rows"] == status["total_rows"] == size
    assert status["result"] is None
    page = client.get(f"{path}/results?offset=500&limit=25", headers=headers).json()
    assert [row["source_row"] for row in page["predictions"]] == list(range(501, 526))
    if size == 5001:
        assert status["metrics"]["test_samples"] == size - 1
    else:
        assert status["metrics"] is None
    exported = client.get(f"{path}/export", headers=headers)
    assert exported.status_code == 200, exported.text
    rows = list(csv.DictReader(io.StringIO(exported.text)))
    digest = rows[0]["row_id"].split(":")[0] if excel else hashlib.sha256(raw).hexdigest()
    assert [row["row_id"] for row in rows] == [f"{digest}:{index}" for index in range(1, size + 1)]
    if size == 5001:
        assert rows[0]["status"] == "rejected" and rows[0]["reason"]
    assert sum(row["status"] == "predicted" for row in rows) == size - (size == 5001)
    assert all(abs(sum(float(row[f"prob_{label}"]) for label in ("minor", "serious", "fatal")) - 1) < 1e-5
               for row in rows if row["status"] == "predicted")
