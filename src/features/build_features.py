"""
Étape 3a — Feature engineering.

Le lien climat -> dengue n'est pas instantané : on construit des variables
décalées (lags) de 1 à 8 semaines sur les indicateurs climatiques, pour
capturer le délai entre conditions favorables au moustique et explosion
des cas.

Usage :
    python src/features/build_features.py
"""
import os
import pandas as pd
from sqlalchemy import create_engine

DB_URL = os.environ.get(
    "DATABASE_URL", "postgresql://dengai:dengai@localhost:5432/dengai_surveillance"
)

LAG_COLS = ["precipitation_mm", "avg_temp_k", "relative_humidity"]
LAG_WEEKS = [1, 2, 4, 8]


def add_lags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["site_code", "year", "week_of_year"])
    for col in LAG_COLS:
        for lag in LAG_WEEKS:
            df[f"{col}_lag{lag}"] = df.groupby("site_code")[col].shift(lag)
    return df


def main():
    engine = create_engine(DB_URL)

    climate = pd.read_sql("SELECT * FROM climate_observations_clean", engine)
    cases = pd.read_sql("SELECT * FROM case_observations", engine)

    climate = add_lags(climate)

    full = cases.merge(
        climate, on=["site_code", "year", "week_of_year"], how="left",
        suffixes=("", "_climate"),
    )

    full.to_sql("model_features", engine, if_exists="replace", index=False)
    print(f"Table 'model_features' écrite : {len(full)} lignes, {full.shape[1]} colonnes.")


if __name__ == "__main__":
    main()
