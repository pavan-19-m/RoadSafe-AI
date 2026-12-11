"""Exercise mapped training, frozen inference, and the independent damage workflow.

Run against a disposable copy of the bundled database and object directory.
"""

import hashlib
import io
import json
import os
import time
from zipfile import ZipFile

import pytest
from PIL import Image
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.ml.damage_archive import inspect_archive
from backend.app.ml.schema_mapping import CsvMapping

pytestmark = pytest.mark.skipif(
    os.getenv("ROADSAFE_UPGRADE_TEST") != "1",
    reason="Opt in with an isolated copy of the bundled database and objects",
)


def login(client, name, password):
    response = client.post("/api/v1/auth/login", json={"email": f"{name}@roadsafe.ai", "password": password})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def wait_for(client, path, headers, limit=90):
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        response = client.get(path, headers=headers)
        assert response.status_code == 200, response.text
        job = response.json()
        if job["status"] not in {"RUNNING", "QUEUED"}:
            assert job["status"] == "COMPLETED", job
            return job
        time.sleep(0.25)
    pytest.fail(f"Job timed out: {path}")


def fixture_csv(offset, heading):
    rows = [f"{heading},surface,label"]
    for index in range(60):
        rows.append(f"{offset + index},{['Dry', 'Wet'][index % 2]},{index % 3 + 1}")
    return "\n".join(rows).encode()


def digests(root):
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in root.rglob("*") if path.is_file()}


def test_combined_haka_and_unseen_shap():
    from pathlib import Path

    with TestClient(app) as client:
        admin = login(client, "admin", "Admin@12345")
        active_haka = client.get("/api/v1/models?model_type=haka&status=ACTIVE", headers=admin).json()
        previous = max(active_haka, key=lambda model: model["version"])
        ids = []
        for index, heading in enumerate([f"speed_source_{index}" for index in range(11)]):
            mapping = CsvMapping(aliases={heading: "speed_kmh"}, target="label", confirmed_injury_semantics=True,
                                 labels={"1": "Minor", "2": "Serious", "3": "Fatal"})
            response = client.post("/api/v1/datasets", headers=admin, files={
                "file": ("fixture.csv", fixture_csv(index * 100, heading)),
            }, data={"mapping": mapping.model_dump_json(), "source_kind": "synthetic", "name": f"Fixture {index}"})
            assert response.status_code == 201, response.text
            ids.append(response.json()["id"])

        response = client.post("/api/v1/training", headers=admin, json={
            "dataset_id": ids[0], "additional_dataset_ids": ids[1:10], "external_dataset_id": ids[10], "features": ["speed_kmh", "surface"],
            "model_types": ["haka", "majority", "random_forest", "standalone_kan", "gradient_boosting", "logistic_regression"], "epochs": 2,
        })
        assert response.status_code == 202, response.text
        job_path = f"/api/v1/training/{response.json()['id']}"
        job = wait_for(client, job_path, admin)
        assert len(job["configuration"]["datasets"]) == 10
        models = client.get("/api/v1/models", headers=admin).json()
        new_models = [model for model in models if model["training_job_id"] == job["id"]]
        assert len(new_models) == 6
        assert {model["status"] for model in new_models} == {"INACTIVE"}
        assert len({model["metrics"]["comparison_id"] for model in new_models}) == 1
        assert all(model["metrics"]["external"]["test_samples"] == 60 for model in new_models)
        model = next(row for row in new_models if row["model_type"] == "haka")
        model_id = model["id"]
        assert client.patch(f"/api/v1/models/{model_id}/status?status_value=ACTIVE", headers=admin).status_code == 200
        schema = client.get(f"/api/v1/predictions/schema/{model_id}", headers=admin).json()
        assert {field["name"] for field in schema["features"]} == {"speed_kmh", "surface"}
        artifact_directory = Path(os.environ["LOCAL_STORAGE_DIR"]) / "artifacts"
        before = digests(artifact_directory)
        for labelled in [False, True]:
            body = "speed_kmh,surface" + (",severity" if labelled else "") + "\n"
            body += "\n".join(f"{1200 + index // 2},Dry" + (",Minor" if labelled else "") for index in range(100 if not labelled else 3))
            response = client.post(f"/api/v1/predictions/batch-jobs?model_id={model_id}", headers=admin,
                                   files={"file": ("unseen.csv", body.encode())},
                                   data={"mapping": json.dumps({"target": "severity", "confirmed_injury_semantics": True})} if labelled else {})
            assert response.status_code == 202, response.text
            job_id = response.json()["job_id"]
            output = wait_for(client, f"/api/v1/predictions/batch-jobs/{job_id}", admin)["result"]
            rows = output["predictions"]
            assert len(rows) == (3 if labelled else 100)
            print(f"Batch fixture: {len(rows)} records in {output['duration_sec']:.3f} seconds")
            assert len({row["row_id"] for row in rows}) == len(rows)
            assert all(row["explanation_status"] == "complete" for row in rows)
            assert all(abs(sum(row["probabilities"].values()) - 1) < 1e-6 for row in rows)
            assert all(abs(value["additivity_residual"]) < 1e-4 for row in rows for value in row["explanation"]["classes"].values())
            assert bool(output["metrics"]) == labelled
        from backend.app.db.models import TrainingJob
        from backend.app.db.session import SessionLocal
        from backend.app.storage.factory import get_storage
        storage = get_storage()
        with SessionLocal() as db:
            previous_job = db.get(TrainingJob, job_id)
            config = {key: value for key, value in previous_job.configuration.items() if key != "result_key"}
            interrupted = TrainingJob(model_type="batch_shap", status="RUNNING", created_by=previous_job.created_by,
                                      configuration=config, logs=[], epoch_history=[])
            db.add(interrupted)
            db.commit()
            resume_id = interrupted.id
        chunk = storage.get_bytes(f"reports/batch/{job_id}/rows_0.json")
        storage.put_bytes(f"reports/batch/{resume_id}/rows_0.json", chunk)
        with TestClient(app):
            resumed = client.post(f"/api/v1/predictions/batch-jobs/{resume_id}/resume", headers=admin)
            assert resumed.status_code == 202, resumed.text
            result = wait_for(client, f"/api/v1/predictions/batch-jobs/{resume_id}", admin)["result"]
            assert [row["prediction_id"] for row in result["predictions"]] == [row["prediction_id"] for row in rows]
        assert before == digests(artifact_directory)
        assert client.patch(f"/api/v1/models/{previous['id']}/status?status_value=ACTIVE", headers=admin).status_code == 200


def test_one_class_rejected_before_queue():
    with TestClient(app) as client:
        headers = login(client, "admin", "Admin@12345")
        payload = b"speed_kmh,severity\n10,Fatal\n11,Fatal\n12,Fatal\n13,Fatal"
        uploaded = client.post("/api/v1/datasets", headers=headers, files={"file": ("fatal-only.csv", payload)})
        assert uploaded.status_code == 201, uploaded.text
        before = client.get("/api/v1/training", headers=headers).json()
        rejected = client.post("/api/v1/training", headers=headers, json={
            "dataset_id": uploaded.json()["id"], "model_types": ["logistic_regression"],
        })
        assert rejected.status_code == 422, rejected.text
        assert "Fatal" in rejected.json()["detail"] and "Minor" in rejected.json()["detail"]
        assert client.get("/api/v1/training", headers=headers).json() == before


def image_zip(explicit=False, unsafe=False, color_offset=0):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for label_index, label in enumerate(["Minor", "Moderate", "Severe"]):
            for number in range(5):
                image = Image.new("RGB", (36, 36), (label_index * 70, number * 30, 70 + color_offset))
                blob = io.BytesIO()
                image.save(blob, "PNG")
                split = ("Training/" if number < 4 else "Validation/") if explicit else ""
                archive.writestr(f"fixture/{split}{label}/{number}.png", blob.getvalue())
        if unsafe:
            archive.writestr("../exception.png", b"invalid")
    return buffer.getvalue()


def test_damage_fixture_zip_training_and_gradcam(monkeypatch):
    from backend.app.db.models import ModelRecord
    from backend.app.db.session import SessionLocal
    from backend.app.ml.accident_cnn import accident_eval_transforms, build_accident_resnet18
    from backend.app.ml.gradcam import run_gradcam_inference
    from backend.app.storage.factory import get_storage
    import torch

    for explicit in [False, True]:
        _, _, counts = inspect_archive(image_zip(explicit))
        assert sum(counts["train"].values()) == 12
        assert sum(counts["validation"].values()) == 3
    with pytest.raises(ValueError, match="Unsafe ZIP path"):
        inspect_archive(image_zip(unsafe=True))
    with TestClient(app) as client:
        admin = login(client, "admin", "Admin@12345")
        viewer = login(client, "viewer", "Viewer@12345")
        files = {"file": ("synthetic-test-only.zip", image_zip(), "application/zip")}
        assert client.post("/api/v1/images/severity/upload", headers=viewer, files=files).status_code == 403
        uploaded = client.post("/api/v1/images/severity/upload", headers=admin, files=[
            ("files", ("fixture-a.zip", image_zip(), "application/zip")),
            ("files", ("fixture-b.zip", image_zip(color_offset=20), "application/zip")),
        ])
        assert uploaded.status_code == 200, uploaded.text
        assert sum(uploaded.json()["counts"]["train"].values()) == 24
        job_id = uploaded.json()["job_id"]
        assert client.get(f"/api/v1/training/{job_id}", headers=admin).json()["status"] == "DRAFT"
        queued = client.post(f"/api/v1/images/severity/train/{job_id}?epochs=1", headers=admin)
        assert queued.status_code == 202, queued.text
        wait_for(client, f"/api/v1/training/{job_id}", admin)
        versions = client.get("/api/v1/images/severity/models", headers=admin).json()
        assert versions[0]["status"] == "INACTIVE"
        assert client.patch(f"/api/v1/models/{versions[0]['id']}/status?status_value=ACTIVE", headers=admin).status_code == 200
        from types import SimpleNamespace
        from backend.app.api.v1 import damage
        monkeypatch.setattr(damage, "analyze_road_image_bytes", lambda *args, **kwargs:
                            SimpleNamespace(predicted_class="Non_Accident", object_detections={"detections": []}))
        image_bytes = io.BytesIO()
        Image.new("RGB", (64, 64), "purple").save(image_bytes, "PNG")
        for count in (1, 10):
            payload = [("files", (f"fixture-{index}.png", image_bytes.getvalue(), "image/png")) for index in range(count)]
            inference = client.post("/api/v1/images/severity/predict", headers=admin, files=payload)
            assert inference.status_code == 200, inference.text
            batch = inference.json()
            assert batch["total"] == batch["estimated"] == count
            assert all(item["overlay_png_base64"].startswith("iVBOR") and
                       item["heatmap_png_base64"].startswith("iVBOR") and item["scene"] == "Non_Accident"
                       for item in batch["items"])
        invalid = client.post("/api/v1/images/severity/predict", headers=admin,
                              files=[("files", ("invalid.png", b"bad image", "image/png"))])
        assert invalid.json()["items"][0]["status"] == "rejected"
        assert client.patch(f"/api/v1/models/{versions[0]['id']}/status?status_value=INACTIVE", headers=admin).status_code == 200
        with SessionLocal() as db:
            record = db.get(ModelRecord, versions[0]["id"])
            checkpoint = torch.load(io.BytesIO(get_storage().get_bytes(record.artifact_path)), weights_only=True)
        model = build_accident_resnet18(3, pretrained=False)
        model.load_state_dict(checkpoint["state_dict"])
        result = run_gradcam_inference(model, Image.new("RGB", (64, 64), "purple"),
                                      class_names=checkpoint["class_names"], target_layer=model.layer4[-1],
                                      transform=accident_eval_transforms)
        assert result["overlay_png"].startswith(b"\x89PNG")
        assert abs(sum(result["probabilities"].values()) - 1) < 0.001

def test_settings_version_and_access():
    with TestClient(app) as client:
        admin = login(client, "admin", "Admin@12345")
        analyst = login(client, "analyst", "Analyst@12345")
        path = "/api/v1/settings/experiments"
        assert client.get(path, headers=analyst).status_code == 403
        assert client.put(path, headers=admin, json={"shap_samples": 999}).status_code == 422
        response = client.put(path, headers=admin, json={"shap_samples": 48, "epochs": 20})
        assert response.status_code == 200, response.text
        assert client.get(path, headers=admin).json() == response.json()
