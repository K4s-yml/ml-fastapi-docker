import sqlite3
from datetime import datetime, timezone
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

DB_PATH = "batch_predictions.db"
MODEL_URI = "models:/pulsar-rf-model/1"

FEATURE_COLS = [
    "mean_integrated_profile",
    "std_integrated_profile",
    "kurtosis_integrated_profile",
    "skewness_integrated_profile",
    "mean_dm_snr_curve",
    "std_dm_snr_curve",
    "kurtosis_dm_snr_curve",
    "skewness_dm_snr_curve",
]


def load_model():
    try:
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        return mlflow.sklearn.load_model(MODEL_URI)
    except Exception:
        return joblib.load("model.joblib")


def run_batch_prediction():
    conn = sqlite3.connect(DB_PATH)

    query = """
        SELECT i.*
        FROM input_data i
        LEFT JOIN predictions p ON i.id = p.id
        WHERE p.id IS NULL
    """
    df_new = pd.read_sql_query(query, conn)

    if df_new.empty:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] No new records to process.")
        conn.close()
        return

    model = load_model()
    preds = model.predict(df_new[FEATURE_COLS])

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    results = pd.DataFrame({
        "id": df_new["id"],
        "prediction": preds.astype(int),
        "prediction_timestamp": now_iso,
    })

    results.to_sql("predictions", conn, if_exists="append", index=False)
    conn.close()
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Processed {len(results)} records.")


if __name__ == "__main__":
    run_batch_prediction()
