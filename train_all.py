"""
Batch training script for all 4 Tabular Models + Road Hazard Image CNN.
"""

import sys
import os
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.training import train_all_tabular_models
from backend.image_processing import train_image_cnn

if __name__ == "__main__":
    print("=" * 70)
    print("RoadSafe AI: Training All 4 Tabular Models on 20,000 Records")
    print("=" * 70)

    dataset_path = os.path.join(os.path.dirname(__file__), "data", "indian_roads_dataset.csv")
    df = pd.read_csv(dataset_path)

    # Train all 4 models: Logistic Regression, Gradient Boosting, Standalone KAN, and Proposed HAKA
    tab_report = train_all_tabular_models(df, epochs=8, batch_size=128, lr=0.001)

    print("\n--- 4-MODEL TABULAR COMPARISON RESULTS ---")
    for row in tab_report["comparison"]["comparison_table"]:
        print(f"  * {row['model']}: Accuracy={row['accuracy']*100:.1f}%, Macro-F1={row['macro_f1']:.4f}")

    print(f"\nEmpirical Best Model: {tab_report['comparison']['best_model_name']}")
    print(tab_report["comparison"]["summary"])

    print("\n" + "=" * 70)
    print("RoadSafe AI: Training Road Hazard Image CNN (ResNet-style Architecture)")
    print("=" * 70)

    img_report = train_image_cnn(epochs=6, batch_size=16, lr=0.001)
    print(f"Road Hazard CNN Training Completed! Val Accuracy: {img_report['final_accuracy']*100:.1f}%")
    print(f"Total Images Trained/Validated: {img_report['total_images']}")
    print("=" * 70)
