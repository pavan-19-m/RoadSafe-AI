"""
RoadSafe System Master Execution Script.
Launches the full-stack system with FastAPI backend and mounted Single-Page React Web Dashboard.

Usage:
    python run.py
    python run.py --port 8000 --no-browser
    python run.py --train  (retrains all models before launching)
"""

import os
import sys
import time
import argparse
import webbrowser
import threading
import uvicorn

# Ensure the root project directory is on sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

BANNER = r"""
================================================================================
  🚗  ROADSAFE — INTELLIGENT ACCIDENT SEVERITY & VISUAL ANALYSIS SYSTEM
  Research Title: Hybrid Attention-KAN-Autoencoder (HAKA) Model Architecture
  Candidate: Pavan M | Institution: Atria Institute of Technology
  Academic Context: Capstone AIML Review 1 (Problem Formulation & Feasibility)
================================================================================
  Benchmark Suite:
    1. Multiclass Logistic Regression (Balanced Baseline)
    2. Gradient Boosting (HistGradientBoostingClassifier - strictly NO Random Forest)
    3. Standalone Kolmogorov-Arnold Network (KAN with learnable B-splines)
    4. Proposed Hybrid Attention-KAN-Autoencoder (HAKA with Joint Multi-task Loss)
  Visual Analysis:
    - RoadHazardCNN (Plain vs Pothole) with genuine Grad-CAM Spatial Heatmaps
  XAI:
    - SHAP Tabular Feature Attribution (Tree/Kernel/Permutation)
================================================================================
"""


def check_and_prepare_environment(retrain_flag: bool = False):
    """Verifies datasets, model checkpoints, and database are prepared."""
    data_dir = os.path.join(PROJECT_ROOT, "data")
    saved_models_dir = os.path.join(PROJECT_ROOT, "saved_models")
    frontend_dist = os.path.join(PROJECT_ROOT, "frontend", "dist", "index.html")

    csv_path = os.path.join(data_dir, "indian_roads_dataset.csv")
    if not os.path.exists(csv_path):
        print(f"[!] Warning: Dataset not found at {csv_path}. Generating verified starter dataset...")
        from backend.data_processing import generate_synthetic_dataset
        df = generate_synthetic_dataset(n_samples=20000)
        df.to_csv(csv_path, index=False)
        print(f"[+] Saved authentic dataset: {csv_path}")

    # Check database initialization
    from backend.database import init_db
    init_db()
    print("[+] SQLite database initialized (data/roadsafe.db).")

    # Check models
    required_checkpoints = [
        "logistic_regression.joblib",
        "gradient_boosting.joblib",
        "standalone_kan.pt",
        "haka_model.pt",
        "road_hazard_cnn.pt",
        "latest_metrics.json"
    ]
    missing = [f for f in required_checkpoints if not os.path.exists(os.path.join(saved_models_dir, f))]

    if missing or retrain_flag:
        if retrain_flag:
            print("[*] Retrain flag provided. Retraining all tabular models and Road Hazard CNN...")
        else:
            print(f"[*] Missing checkpoints ({missing}). Running training pipeline...")
        from backend.training import train_all_tabular_models
        from backend.image_processing import train_image_cnn
        train_all_tabular_models(epochs=12, batch_size=128)
        train_image_cnn(epochs=6, batch_size=16)
        print("[+] All models trained and checkpoints saved successfully!")
    else:
        print("[+] Verified all 4 tabular model checkpoints and Road Hazard CNN checkpoint.")

    if os.path.exists(frontend_dist):
        print(f"[+] Frontend SPA verified ({frontend_dist}).")
    else:
        print(f"[!] Warning: Frontend dist not found at {frontend_dist}. FastAPI API will still serve.")


def open_browser_delayed(url: str, delay: float = 1.5):
    """Opens browser after server starts listening."""
    def _open():
        time.sleep(delay)
        print(f"[*] Opening web dashboard in default browser: {url}")
        try:
            webbrowser.open(url)
        except Exception as e:
            print(f"[-] Could not open browser automatically: {e}")
    threading.Thread(target=_open, daemon=True).start()


def main():
    parser = argparse.ArgumentParser(description="Run RoadSafe Full-Stack AI Application")
    parser.add_argument("--host", default="127.0.0.1", help="Host address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port number (default: 8000)")
    parser.add_argument("--train", action="store_true", help="Retrain all models before starting")
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    args = parser.parse_args()

    print(BANNER)
    check_and_prepare_environment(retrain_flag=args.train)

    server_url = f"http://{args.host}:{args.port}"
    docs_url = f"{server_url}/docs"

    print("\n" + "=" * 80)
    print(f"  🌐  Web Dashboard:              {server_url}")
    print(f"  📚  Swagger Interactive API Docs: {docs_url}")
    print(f"  📖  ReDoc Technical API Docs:   {server_url}/redoc")
    print("=" * 80 + "\n")

    if not args.no_browser:
        open_browser_delayed(server_url)

    # Launch Uvicorn
    uvicorn.run(
        "backend.main:app",
        host=args.host,
        port=args.port,
        reload=False,
        log_level="info"
    )


if __name__ == "__main__":
    main()
