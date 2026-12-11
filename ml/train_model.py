
"""
Train a RandomForest model for Plant Health Status and save it to MongoDB.

Dataset columns (from plant_health_data.csv):
- Timestamp
- Plant_ID
- Soil_Moisture
- Ambient_Temperature
- Soil_Temperature
- Humidity
- Light_Intensity
- Soil_pH
- Nitrogen_Level
- Phosphorus_Level
- Potassium_Level
- Chlorophyll_Content
- Electrochemical_Signal
- Plant_Health_Status  (target)
"""

import os
import pickle
import datetime as dt

import pandas as pd
from pymongo import MongoClient
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("MONGO_DB_NAME", "plant_health_db_full")

# Path to your CSV dataset
CSV_PATH = os.getenv("PLANT_DATA_CSV", "../plant_health_data.csv")

FEATURE_COLS = [
    "Soil_Moisture",
    "Ambient_Temperature",
    "Soil_Temperature",
    "Humidity",
    "Light_Intensity",
    "Soil_pH",
    "Nitrogen_Level",
    "Phosphorus_Level",
    "Potassium_Level",
    "Chlorophyll_Content",
    "Electrochemical_Signal",
]
TARGET_COL = "Plant_Health_Status"

client = MongoClient(MONGO_URI)
db = client[DB_NAME]

def main():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"CSV dataset not found at {CSV_PATH}. Update CSV_PATH or env variable PLANT_DATA_CSV.")

    df = pd.read_csv(CSV_PATH)

    missing_cols = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns in CSV: {missing_cols}")

    # Basic cleaning: keep only needed columns and drop NA
    df = df[FEATURE_COLS + [TARGET_COL]].dropna()

    # Insert dataset into MongoDB (replace old)
    db.dataset.delete_many({})
    db.dataset.insert_many(df.to_dict("records"))
    print(f"Inserted {len(df)} documents into dataset collection.")

    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]
    )

    pipeline.fit(X_train, y_train)
    accuracy = pipeline.score(X_test, y_test)
    print(f"Test accuracy: {accuracy:.3f}")

    model_bytes = pickle.dumps(pipeline)

    model_doc = {
        "name": "plant_health_rf_full",
        "created_at": dt.datetime.utcnow(),
        "accuracy": float(accuracy),
        "feature_cols": FEATURE_COLS,
        "target_col": TARGET_COL,
        "model_blob": model_bytes,
    }

    db.models.delete_many({})  # keep latest only
    result = db.models.insert_one(model_doc)
    print(f"Saved model with _id={result.inserted_id}")


if __name__ == "__main__":
    main()
