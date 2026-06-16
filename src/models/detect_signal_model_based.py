"""
Étape 4b — Détection de signal basée sur le modèle.

Contrairement à detect_signal.py (seuil = moyenne historique par semaine
calendaire), cette version calcule un seuil attendu à partir du modèle
binomiale négative validé en CV (étape 3c). L'approche s'inspire de
l'algorithme de Farrington, utilisé dans de vrais systèmes de surveillance
syndromique : on calcule une valeur attendue via régression, puis un seuil
basé sur la variance du modèle.

Point important pour éviter toute fuite de données : chaque semaine n'est
prédite qu'à partir d'un modèle entraîné UNIQUEMENT sur les semaines
précédentes (hors-échantillon) — exactement comme un système en temps réel
n'aurait accès qu'au passé au moment de l'alerte.

Ce script NE REMPLACE PAS detect_signal.py : il écrit ses résultats dans
une table séparée (detected_signals_model) et affiche une comparaison
avec la méthode historique, pour que les deux approches soient confrontées
plutôt que l'une écrasant l'autre.

Usage :
    python src/models/detect_signal_model_based.py
    (lancer detect_signal.py avant, pour que la comparaison soit possible)
"""
import argparse
import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.model_selection import TimeSeriesSplit
from sqlalchemy import create_engine

DB_URL = os.environ.get(
    "DATABASE_URL", "postgresql://dengai:dengai@localhost:5432/dengai_surveillance"
)

FEATURE_COLS = [
    "precipitation_mm_lag2", "precipitation_mm_lag4",
    "avg_temp_k_lag1", "avg_temp_k_lag2",
    "relative_humidity_lag2", "relative_humidity_lag4",
]

DEFAULT_N_SPLITS = 5
Z_THRESHOLD = 2.0  # nombre d'écarts-types pour le seuil d'alerte


def parse_args():
    parser = argparse.ArgumentParser(
        description="Détection de signal basée sur le modèle, avec nombre de replis configurable."
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=DEFAULT_N_SPLITS,
        help="Nombre de replis temporels pour la validation croisée (par défaut : 5). "
             "Réduire ce nombre augmente la taille d'entraînement de chaque repli, "
             "utile pour les sites avec peu d'historique (ex: Iquitos).",
    )
    return parser.parse_args()


def out_of_sample_predictions(site_df: pd.DataFrame, n_splits: int) -> pd.DataFrame:
    """Pour chaque semaine couverte par un repli de test, calcule la valeur
    attendue et le seuil à partir d'un modèle entraîné uniquement sur les
    semaines précédentes."""
    formula = "total_cases ~ " + " + ".join(FEATURE_COLS)
    tscv = TimeSeriesSplit(n_splits=n_splits)
    records = []

    for train_idx, test_idx in tscv.split(site_df):
        train_df = site_df.iloc[train_idx]
        test_df = site_df.iloc[test_idx]

        try:
            model = smf.negativebinomial(formula=formula, data=train_df).fit(disp=0)
        except Exception as e:
            print(f"    [!] Echec d'ajustement sur ce repli : {e}")
            continue

        alpha = model.params.get("alpha", 0.0)
        expected = model.predict(test_df)
        variance = expected + alpha * (expected ** 2)
        threshold = expected + Z_THRESHOLD * np.sqrt(variance)

        fold_result = test_df[["site_code", "year", "week_of_year", "total_cases"]].copy()
        fold_result["expected_cases"] = expected.values
        fold_result["threshold"] = threshold.values
        fold_result["is_alert"] = fold_result["total_cases"] > fold_result["threshold"]
        records.append(fold_result)

    return pd.concat(records, ignore_index=True) if records else pd.DataFrame()


def compare_with_historical(model_signals: pd.DataFrame, engine) -> None:
    try:
        historical = pd.read_sql("SELECT * FROM detected_signals", engine)
    except Exception as e:
        print(f"\nComparaison impossible : lance d'abord detect_signal.py ({e})")
        return

    merged = model_signals.merge(
        historical[["site_code", "year", "week_of_year", "is_alert"]],
        on=["site_code", "year", "week_of_year"],
        suffixes=("_model", "_historique"),
    )

    print("\n--- Comparaison des deux méthodes de détection ---")
    for site in merged["site_code"].unique():
        sub = merged[merged["site_code"] == site]
        both = (sub["is_alert_model"] & sub["is_alert_historique"]).sum()
        only_model = (sub["is_alert_model"] & ~sub["is_alert_historique"]).sum()
        only_hist = (~sub["is_alert_model"] & sub["is_alert_historique"]).sum()
        print(
            f"{site} : {both} alertes communes aux deux méthodes | "
            f"{only_model} détectées seulement par le modèle | "
            f"{only_hist} détectées seulement par la méthode historique"
        )


def main():
    args = parse_args()
    n_splits = args.n_splits
    print(f"Nombre de replis temporels utilisé : {n_splits}\n")

    engine = create_engine(DB_URL)
    df = pd.read_sql("SELECT * FROM model_features", engine)

    all_results = []
    for site in df["site_code"].unique():
        site_df = (
            df[df["site_code"] == site]
            .sort_values(["year", "week_of_year"])
            .reset_index(drop=True)
            .dropna(subset=FEATURE_COLS + ["total_cases"])
        )
        result = out_of_sample_predictions(site_df, n_splits=n_splits)
        all_results.append(result)
        print(
            f"{site} : {result['is_alert'].sum()} alertes sur {len(result)} "
            f"semaines analysées (méthode basée sur le modèle)."
        )

    model_signals = pd.concat(all_results, ignore_index=True)
    model_signals = model_signals.rename(columns={"total_cases": "observed_cases"})
    model_signals["detection_method"] = "negative_binomial_residual"

    model_signals.to_sql("detected_signals_model", engine, if_exists="replace", index=False)
    print("\nTable 'detected_signals_model' écrite.")

    compare_with_historical(model_signals, engine)


if __name__ == "__main__":
    main()
