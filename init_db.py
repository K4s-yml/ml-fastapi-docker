import sqlite3
import pandas as pd

DB_PATH = "batch_predictions.db"
CSV_PATH = "data/HTRU_2.csv"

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


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS input_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            mean_integrated_profile REAL,
            std_integrated_profile REAL,
            kurtosis_integrated_profile REAL,
            skewness_integrated_profile REAL,
            mean_dm_snr_curve REAL,
            std_dm_snr_curve REAL,
            kurtosis_dm_snr_curve REAL,
            skewness_dm_snr_curve REAL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY,
            prediction INTEGER,
            prediction_timestamp TEXT,
            FOREIGN KEY (id) REFERENCES input_data (id)
        )
    """)

    conn.commit()
    conn.close()
    print("Database and tables initialized.")


def seed_sample_data(n_rows: int = 20):
    df = pd.read_csv(CSV_PATH, header=None)
    df.columns = FEATURE_COLS + ["target_class"]
    sample = df[FEATURE_COLS].sample(n=n_rows, random_state=42)

    conn = sqlite3.connect(DB_PATH)
    sample.to_sql("input_data", conn, if_exists="append", index=False)
    conn.close()
    print(f"Inserted {n_rows} rows into input_data.")


if __name__ == "__main__":
    init_db()
    seed_sample_data(20)
