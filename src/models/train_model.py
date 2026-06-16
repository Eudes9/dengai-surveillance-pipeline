"""
Étape 3b — Modélisation.

Deux modèles entraînés et comparés, par site :
1. GLM binomiale négative (classique en épidémiologie pour des comptages
   surdispersés comme les cas de dengue) — statsmodels.
2. Random Forest Regressor, comme référence ML plus flexible.

Le but n'est pas de gagner en performance brute mais de pouvoir discuter,
en entretien, du choix de modèle adapté à des données de comptage
épidémiologique (plutôt qu'une régression linéaire naïve).

Usage :
    python src/models/train_model.py
"""
import os
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sqlalchemy import create_engine

DB_URL = os.environ.get(
    "DATABASE_URL", "postgresql://dengai:dengai@localhost:5432/dengai_surveillance"
)

FEATURE_COLS = [
    "precipitation_mm_lag2", "precipitation_mm_lag4",
    "avg_temp_k_lag1", "avg_temp_k_lag2",
    "relative_humidity_lag2", "relative_humidity_lag4",
]


def train_glm(df: pd.DataFrame):
    formula = "total_cases ~ " + " + ".join(FEATURE_COLS)
    model = smf.glm(
        formula=formula, data=df, family=sm.families.NegativeBinomial()
    ).fit()
    return model


def train_random_forest(df: pd.DataFrame):
    X = df[FEATURE_COLS]
    y = df["total_cases"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False  # pas de shuffle : séries temporelles
    )
    rf = RandomForestRegressor(n_estimators=300, random_state=42)
    rf.fit(X_train, y_train)
    mae = mean_absolute_error(y_test, rf.predict(X_test))
    return rf, mae


def main():
    engine = create_engine(DB_URL)
    df = pd.read_sql("SELECT * FROM model_features", engine).dropna(
        subset=FEATURE_COLS + ["total_cases"]
    )

    for site in df["site_code"].unique():
        site_df = df[df["site_code"] == site]
        print(f"\n--- Site : {site} ({len(site_df)} obs.) ---")

        glm_model = train_glm(site_df)
        print(glm_model.summary().tables[1])

        rf_model, mae = train_random_forest(site_df)
        print(f"Random Forest MAE (test) : {mae:.2f}")


if __name__ == "__main__":
    main()
