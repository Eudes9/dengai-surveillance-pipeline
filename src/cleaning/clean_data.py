"""
Étape 2 — Nettoyage & qualité des données.

Règles appliquées (à documenter/justifier dans le rapport final) :
1. Imputation des valeurs climatiques manquantes par interpolation linéaire
   par site (les séries sont continues dans le temps).
2. Suppression des semaines dupliquées (site_code, year, week_of_year).
3. Détection des valeurs aberrantes de température/précipitation par
   z-score (> 4 écarts-types) — marquées plutôt que supprimées, pour
   garder une traçabilité complète.

Usage :
    python src/cleaning/clean_data.py
"""
import os
import pandas as pd
from sqlalchemy import create_engine

DB_URL = os.environ.get(
    "DATABASE_URL", "postgresql://dengai:dengai@localhost:5432/dengai_surveillance"
)

CLIMATE_COLS = [
    "ndvi_ne", "ndvi_nw", "ndvi_se", "ndvi_sw",
    "precipitation_mm", "avg_temp_k", "max_temp_k",
    "min_temp_k", "relative_humidity",
]


def load_climate(engine) -> pd.DataFrame:
    return pd.read_sql(
        "SELECT * FROM climate_observations ORDER BY site_code, year, week_of_year",
        engine,
    )


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Interpolation linéaire par site, sur l'ordre chronologique."""
    df = df.sort_values(["site_code", "year", "week_of_year"])
    df[CLIMATE_COLS] = (
        df.groupby("site_code")[CLIMATE_COLS]
        .apply(lambda g: g.interpolate(limit_direction="both"))
        .reset_index(drop=True)
    )
    return df


def flag_outliers(df: pd.DataFrame, z_thresh: float = 4.0) -> pd.DataFrame:
    """Ajoute une colonne booléenne 'is_outlier' par z-score, sans supprimer
    les lignes (traçabilité : on garde le brut, on note l'anomalie)."""
    for col in CLIMATE_COLS:
        mean = df.groupby("site_code")[col].transform("mean")
        std = df.groupby("site_code")[col].transform("std")
        z = (df[col] - mean) / std
        df[f"{col}_is_outlier"] = z.abs() > z_thresh
    return df


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates(subset=["site_code", "year", "week_of_year"])
    print(f"{before - len(df)} doublons supprimés.")
    return df


def main():
    engine = create_engine(DB_URL)
    df = load_climate(engine)
    df = drop_duplicates(df)
    df = impute_missing(df)
    df = flag_outliers(df)

    df.to_sql("climate_observations_clean", engine, if_exists="replace", index=False)
    print(f"Table 'climate_observations_clean' écrite : {len(df)} lignes.")


if __name__ == "__main__":
    main()
