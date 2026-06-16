"""
Étape 1 — Ingestion & stockage.

Charge les fichiers bruts DengAI (dengue_features_train.csv,
dengue_labels_train.csv) depuis data/raw/ et les insère dans PostgreSQL
selon le schéma défini dans sql/schema.sql.

Usage :
    python src/ingestion/load_to_db.py
"""
import os
import pandas as pd
from sqlalchemy import create_engine

DB_URL = os.environ.get(
    "DATABASE_URL", "postgresql://dengai:dengai@localhost:5432/dengai_surveillance"
)
RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")


def load_raw_files() -> pd.DataFrame:
    """Charge et fusionne les features et les labels bruts."""
    features = pd.read_csv(os.path.join(RAW_DIR, "dengue_features_train.csv"))
    labels = pd.read_csv(os.path.join(RAW_DIR, "dengue_labels_train.csv"))
    df = features.merge(labels, on=["city", "year", "weekofyear"], how="left")
    return df


def to_climate_table(df: pd.DataFrame) -> pd.DataFrame:
    cols_map = {
        "city": "site_code",
        "year": "year",
        "weekofyear": "week_of_year",
        "week_start_date": "week_start_date",
        "ndvi_ne": "ndvi_ne",
        "ndvi_nw": "ndvi_nw",
        "ndvi_se": "ndvi_se",
        "ndvi_sw": "ndvi_sw",
        "precipitation_amt_mm": "precipitation_mm",
        "reanalysis_avg_temp_k": "avg_temp_k",
        "reanalysis_max_air_temp_k": "max_temp_k",
        "reanalysis_min_air_temp_k": "min_temp_k",
        "reanalysis_relative_humidity_percent": "relative_humidity",
    }
    available = {k: v for k, v in cols_map.items() if k in df.columns}
    return df[list(available.keys())].rename(columns=available)


def to_cases_table(df: pd.DataFrame) -> pd.DataFrame:
    cases = df[["city", "year", "weekofyear", "week_start_date", "total_cases"]].copy()
    cases = cases.rename(
        columns={"city": "site_code", "weekofyear": "week_of_year"}
    )
    return cases.dropna(subset=["total_cases"])


def main():
    engine = create_engine(DB_URL)
    df = load_raw_files()

    climate_df = to_climate_table(df)
    cases_df = to_cases_table(df)

    climate_df.to_sql(
        "climate_observations", engine, if_exists="append", index=False
    )
    cases_df.to_sql("case_observations", engine, if_exists="append", index=False)

    print(f"Chargé : {len(climate_df)} lignes climat, {len(cases_df)} lignes cas.")


if __name__ == "__main__":
    main()
