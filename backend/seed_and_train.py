"""Bootstrap database, ingest authentic RTA dataset, train all 4 tabular models + RoadHazardCNN, and print real metrics."""

import os
import json
import sqlite3
from backend.app.db.base import Base
from backend.app.db.models import Dataset, ModelRecord, TrainingJob, User
from backend.app.db.session import SessionLocal, engine
from backend.app.main import bootstrap_default_users
from backend.app.services.dataset_service import ingest_dataset_bytes
from backend.app.services.image_service import (
    run_batch_image_experiment,
    train_and_register_accident_cnn,
    train_and_register_cnn,
)
from backend.app.services.report_service import generate_evaluation_report
from backend.app.services.training_service import execute_training_job


def _migrate_sqlite_columns() -> None:
    db_file = os.path.abspath("data/roadsafe_v2.db")
    if not os.path.exists(db_file):
        return
    conn = sqlite3.connect(db_file)
    cols = [r[1] for r in conn.execute("PRAGMA table_info(image_analyses)").fetchall()]
    for col, ddl in [
        ("ground_truth_label", "TEXT"),
        ("is_correct", "INTEGER"),
        ("experiment_id", "TEXT"),
        ("task_type", "TEXT NOT NULL DEFAULT 'road_surface'"),
        ("object_detections", "TEXT NOT NULL DEFAULT '{}'"),
        ("annotated_image_path", "TEXT"),
    ]:
        if cols and col not in cols:
            conn.execute(f"ALTER TABLE image_analyses ADD COLUMN {col} {ddl}")
    conn.commit()
    conn.close()


def main() -> None:
    _migrate_sqlite_columns()
    Base.metadata.create_all(bind=engine)
    bootstrap_default_users()

    db = SessionLocal()
    try:
        admin = db.query(User).filter(User.role == "ADMIN").first()
        rta_path = os.path.abspath("data/rta_dataset_raw.csv")
        if not os.path.exists(rta_path):
            raise FileNotFoundError(f"Missing authentic dataset at {rta_path}")

        ds = db.query(Dataset).filter(Dataset.name == "Addis Ababa RTA Dataset (2017-2020)").first()
        if not ds:
            with open(rta_path, "rb") as f:
                content = f.read()
            ds = ingest_dataset_bytes(
                db=db,
                owner_id=admin.id,
                filename="rta_dataset_raw.csv",
                content=content,
                name="Addis Ababa RTA Dataset (2017-2020)",
                description="Authentic road traffic accident records from Addis Ababa Sub-City Police Departments (12,316 rows, 32 columns).",
                source="Addis Ababa Sub-City Police Departments (RTA Dataset)",
                source_url="https://raw.githubusercontent.com/avikumart/Road-Traffic-Severity-Classification-Project/main/RTA%20Dataset.csv",
                license_name="Public Research Dataset",
                target_column="accident_severity",
                is_synthetic=False,
            )
            print(f"[+] Ingested dataset: {ds.name} ({ds.row_count} rows, id={ds.id})")
        else:
            print(f"[=] Dataset already registered: {ds.id}")

        # Reuse artifacts only for the same stored source and available files.
        from backend.app.db.models import DatasetVersion
        from backend.app.storage.factory import get_storage
        candidates = db.query(ModelRecord).join(DatasetVersion).filter(
            DatasetVersion.dataset_id == ds.id, DatasetVersion.file_hash == ds.file_hash
        ).all()
        existing_types = {
            item.model_type for item in candidates
            if item.preprocessing_path and get_storage().exists(item.preprocessing_path)
            and get_storage().exists(item.artifact_path)
        }
        model_types = [kind for kind in ("logistic_regression", "gradient_boosting", "standalone_kan", "haka")
                       if kind not in existing_types]
        if model_types:
            cfg = {
                "model_types": model_types,
                "epochs": 15,
                "batch_size": 128,
                "learning_rate": 0.001,
                "latent_dim": 16,
                "kan_hidden_dim": 16,
                "grid_size": 5,
                "reconstruction_weight": 0.15,
                "early_stopping_patience": 4,
                "random_seed": 42,
            }
            job = TrainingJob(
                dataset_id=ds.id,
                model_type=",".join(model_types),
                configuration=cfg,
                status="QUEUED",
                progress=0.0,
                logs=["Bootstrap training queued."],
                epoch_history=[],
                created_by=admin.id,
            )
            db.add(job)
            db.commit()
            db.refresh(job)
            print(f"[*] Running 4-model tabular training job {job.id}...")
            execute_training_job(job.id)
        else:
            print("[=] Tabular models already registered.")

        # Train Road Hazard CNN if not registered
        existing_cnn = db.query(ModelRecord).filter(ModelRecord.model_type == "road_hazard_cnn").count()
        if existing_cnn == 0:
            print("[*] Training Road Hazard CNN (70/10/20 split, 10 epochs)...")
            cnn_rec = train_and_register_cnn(db, user_id=admin.id, epochs=10)
            print(f"[+] Registered CNN: v{cnn_rec.version}, metrics={json.dumps(cnn_rec.metrics)}")
        else:
            print("[=] Road Hazard CNN already registered.")

        # Train Accident Scene CNN (ResNet18) if not registered
        existing_acc_cnn = db.query(ModelRecord).filter(ModelRecord.model_type == "accident_scene_cnn").count()
        if existing_acc_cnn == 0:
            print("[*] Training Accident Scene CNN (ResNet18, 70/10/20 split, 6 epochs)...")
            acc_rec = train_and_register_accident_cnn(db, user_id=admin.id, epochs=6)
            print(f"[+] Registered Accident Scene CNN: v{acc_rec.version}, metrics={json.dumps(acc_rec.metrics)}")
            exp = run_batch_image_experiment(
                db, admin.id, name="Held-Out 24-Image Accident Scene Experiment", task_type="accident_scene", use_heldout_test=True
            )
            print(f"[+] Completed 24-image Accident Scene batch: {exp.total_processed}/{exp.total_selected}, metrics={json.dumps(exp.metrics)}")
        else:
            print("[=] Accident Scene CNN already registered.")

        # Generate initial evaluation report
        rep = generate_evaluation_report(
            db, user_id=admin.id, title="RoadSafe AI Verified Benchmark Report", dataset_id=ds.id
        )
        print(f"[+] Generated report: {rep.id}")

        # Print summary metrics
        print("\n=== REGISTERED MODELS SUMMARY ===")
        for m in db.query(ModelRecord).order_by(ModelRecord.created_at.asc()).all():
            print(f"  - {m.name} ({m.model_type} v{m.version}): {json.dumps(m.metrics)}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
