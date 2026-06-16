"""
Étape 4 — Détection de signal.

C'est le point qui différencie ce projet d'un simple exercice de prévision :
on ne se contente pas de prédire le nombre de cas, on détecte automatiquement
les semaines "anormales".

Méthode retenue ici (simple et explicable, donc défendable en entretien) :
seuil épidémique basé sur la moyenne + 2 écarts-types des cas historiques de
la même semaine calendaire (méthode proche de celle utilisée en
surveillance syndromique réelle, ex. méthode de Serfling simplifiée).

Usage :
    python src/models/detect_signal.py
"""
import os
import pandas as pd
from sqlalchemy import create_engine

DB_URL = os.environ.get(
    "DATABASE_URL", "postgresql://dengai:dengai@localhost:5432/dengai_surveillance"
)


def compute_thresholds(df: pd.DataFrame) -> pd.DataFrame:
    """Seuil = moyenne + 2*std des cas observés pour la même semaine
    calendaire, calculé par site, sur les années précédentes."""
    stats = (
        df.groupby(["site_code", "week_of_year"])["total_cases"]
        .agg(expected_cases="mean", std_cases="std")
        .reset_index()
    )
    stats["threshold"] = stats["expected_cases"] + 2 * stats["std_cases"].fillna(0)
    return stats


def main():
    engine = create_engine(DB_URL)
    cases = pd.read_sql("SELECT * FROM case_observations", engine)

    thresholds = compute_thresholds(cases)
    merged = cases.merge(thresholds, on=["site_code", "week_of_year"], how="left")
    merged["is_alert"] = merged["total_cases"] > merged["threshold"]
    merged["detection_method"] = "mean_plus_2std_by_calendar_week"

    output = merged[[
        "site_code", "year", "week_of_year", "total_cases",
        "expected_cases", "threshold", "is_alert", "detection_method",
    ]].rename(columns={"total_cases": "observed_cases"})

    output.to_sql("detected_signals", engine, if_exists="replace", index=False)

    n_alerts = output["is_alert"].sum()
    print(f"{n_alerts} alertes détectées sur {len(output)} semaines analysées.")


if __name__ == "__main__":
    main()
