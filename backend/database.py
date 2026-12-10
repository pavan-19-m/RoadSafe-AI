"""
SQLite Database and Storage Layer for RoadSafe System.
"""

import sqlite3
import os
import json

DB_PATH = os.environ.get("ROADSAFE_LEGACY_DB_PATH") or os.path.join(os.path.dirname(__file__), "..", "data", "roadsafe.db")
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)


def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS accidents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        accident_id TEXT,
        city TEXT,
        state TEXT,
        latitude REAL,
        longitude REAL,
        road_type TEXT,
        weather TEXT,
        visibility TEXT,
        lighting TEXT,
        traffic_density TEXT,
        hour INTEGER,
        day_of_week TEXT,
        vehicles_involved INTEGER,
        lanes INTEGER,
        traffic_signal INTEGER,
        temperature REAL,
        accident_severity TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        model_used TEXT,
        inputs_json TEXT,
        predicted_severity TEXT,
        probabilities_json TEXT,
        explanation_json TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS image_predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT,
        predicted_class TEXT,
        confidence REAL,
        probabilities_json TEXT,
        has_gradcam INTEGER DEFAULT 1,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    conn.commit()
    conn.close()


def save_tabular_prediction(model_used: str, inputs: dict, prediction: str, probabilities: dict, explanation: dict = None):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO predictions (model_used, inputs_json, predicted_severity, probabilities_json, explanation_json)
    VALUES (?, ?, ?, ?, ?)
    """, (
        model_used,
        json.dumps(inputs),
        prediction,
        json.dumps(probabilities),
        json.dumps(explanation or {})
    ))
    conn.commit()
    conn.close()


def save_image_prediction(filename: str, predicted_class: str, confidence: float, probabilities: dict):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO image_predictions (filename, predicted_class, confidence, probabilities_json)
    VALUES (?, ?, ?, ?)
    """, (
        filename,
        predicted_class,
        confidence,
        json.dumps(probabilities)
    ))
    conn.commit()
    conn.close()


def get_recent_predictions(limit: int = 8):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
    SELECT id, model_used, inputs_json, predicted_severity, probabilities_json, explanation_json, created_at
    FROM predictions ORDER BY id DESC LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()

    result = []
    for r in rows:
        result.append({
            "id": r["id"],
            "model_used": r["model_used"] or "Proposed HAKA",
            "inputs": json.loads(r["inputs_json"]),
            "predicted_severity": r["predicted_severity"],
            "probabilities": json.loads(r["probabilities_json"]),
            "explanation": json.loads(r["explanation_json"]),
            "created_at": r["created_at"]
        })
    return result


# Ensure tables are initialized on import
init_db()
