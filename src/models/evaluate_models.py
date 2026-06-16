"""
Étape 3c — Sélection robuste du modèle.

Pourquoi ce script, en plus de train_model.py ?
------------------------------------------------
Le script train_model.py compare GLM et Random Forest sur UN SEUL
découpage train/test. C'est suffisant pour un premier essai, mais
critiquable : le résultat dépend de la période choisie pour le test.

Ici, on utilise une validation croisée adaptée aux séries temporelles
(TimeSeriesSplit) : plusieurs replis successifs, TOUJOURS dans l'ordre
chronologique (jamais de mélange), pour obtenir une estimation robuste
et reproductible de la performance de chaque modèle.

On corrige aussi un point technique : le modèle binomiale négative est
ici ajusté avec ESTIMATION AUTOMATIQUE du paramètre de dispersion (alpha)
par maximum de vraisemblance, au lieu d'utiliser la valeur par défaut
(alpha=1.0) comme dans train_model.py.

Usage :
    python src/models/evaluate_models.py
"""
import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sqlalchemy import create_engine
from xgboost import XGBRegressor

DB_URL = os.environ.get(
    "DATABASE_URL", "postgresql://dengai:dengai@localhost:5432/dengai_surveillance"
)

FEATURE_COLS = [
    "precipitation_mm_lag2", "precipitation_mm_lag4",
    "avg_temp_k_lag1", "avg_temp_k_lag2",
    "relative_humidity_lag2", "relative_humidity_lag4",
]

N_SPLITS = 5  # nombre de replis temporels


def evaluate_negative_binomial(train_df, test_df):
    """Ajuste un modèle binomiale négative avec alpha estimé par MLE
    (et non imposé), puis évalue sur le jeu de test."""
    formula = "total_cases ~ " + " + ".join(FEATURE_COLS)
    try:
        model = smf.negativebinomial(formula=formula, data=train_df).fit(disp=0)
        preds = model.predict(test_df)
        mae = mean_absolute_error(test_df["total_cases"], preds)
        rmse = np.sqrt(mean_squared_error(test_df["total_cases"], preds))
        alpha = model.params.get("alpha", np.nan)
    except Exception as e:
        print(f"    [!] Echec d'ajustement NB sur ce repli : {e}")
        mae, rmse, alpha = np.nan, np.nan, np.nan
    return mae, rmse, alpha


def evaluate_random_forest(train_df, test_df):
    rf = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42)
    rf.fit(train_df[FEATURE_COLS], train_df["total_cases"])
    preds = rf.predict(test_df[FEATURE_COLS])
    mae = mean_absolute_error(test_df["total_cases"], preds)
    rmse = np.sqrt(mean_squared_error(test_df["total_cases"], preds))
    return mae, rmse


def evaluate_xgboost(train_df, test_df):
    """Hyperparamètres volontairement conservateurs (faible profondeur,
    sous-échantillonnage) pour limiter le risque de surapprentissage sur
    un jeu de données de quelques centaines d'observations seulement."""
    xgb_model = XGBRegressor(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        objective="count:poisson",  # adapté à une variable de comptage
    )
    xgb_model.fit(train_df[FEATURE_COLS], train_df["total_cases"])
    preds = xgb_model.predict(test_df[FEATURE_COLS])
    mae = mean_absolute_error(test_df["total_cases"], preds)
    rmse = np.sqrt(mean_squared_error(test_df["total_cases"], preds))
    return mae, rmse


def run_cv_for_site(df: pd.DataFrame, site: str) -> dict:
    site_df = (
        df[df["site_code"] == site]
        .sort_values(["year", "week_of_year"])
        .reset_index(drop=True)
        .dropna(subset=FEATURE_COLS + ["total_cases"])
    )

    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    results = {
        "nb_mae": [], "nb_rmse": [], "nb_alpha": [],
        "rf_mae": [], "rf_rmse": [],
        "xgb_mae": [], "xgb_rmse": [],
    }

    for fold, (train_idx, test_idx) in enumerate(tscv.split(site_df), start=1):
        train_df = site_df.iloc[train_idx]
        test_df = site_df.iloc[test_idx]

        nb_mae, nb_rmse, nb_alpha = evaluate_negative_binomial(train_df, test_df)
        rf_mae, rf_rmse = evaluate_random_forest(train_df, test_df)
        xgb_mae, xgb_rmse = evaluate_xgboost(train_df, test_df)

        results["nb_mae"].append(nb_mae)
        results["nb_rmse"].append(nb_rmse)
        results["nb_alpha"].append(nb_alpha)
        results["rf_mae"].append(rf_mae)
        results["rf_rmse"].append(rf_rmse)
        results["xgb_mae"].append(xgb_mae)
        results["xgb_rmse"].append(xgb_rmse)

        print(
            f"  Repli {fold} ({len(train_df)} train / {len(test_df)} test) -> "
            f"NB MAE={nb_mae:.2f} | RF MAE={rf_mae:.2f} | XGB MAE={xgb_mae:.2f}"
        )

    return results


def summarize(results: dict, site: str) -> dict:
    summary = {
        "site": site,
        "nb_mae_mean": np.nanmean(results["nb_mae"]),
        "nb_mae_std": np.nanstd(results["nb_mae"]),
        "nb_alpha_mean": np.nanmean(results["nb_alpha"]),
        "rf_mae_mean": np.mean(results["rf_mae"]),
        "rf_mae_std": np.std(results["rf_mae"]),
        "xgb_mae_mean": np.mean(results["xgb_mae"]),
        "xgb_mae_std": np.std(results["xgb_mae"]),
    }
    candidates = {
        "negative_binomial": summary["nb_mae_mean"],
        "random_forest": summary["rf_mae_mean"],
        "xgboost": summary["xgb_mae_mean"],
    }
    summary["selected_model"] = min(candidates, key=candidates.get)
    return summary


def main():
    engine = create_engine(DB_URL)
    df = pd.read_sql("SELECT * FROM model_features", engine)

    all_summaries = []
    for site in df["site_code"].unique():
        print(f"\n=== Validation croisée temporelle — site {site} ===")
        results = run_cv_for_site(df, site)
        summary = summarize(results, site)
        all_summaries.append(summary)

        print(f"  -> Alpha (NB) estimé en moyenne : {summary['nb_alpha_mean']:.3f}")
        print(f"  -> MAE moyen NB  : {summary['nb_mae_mean']:.2f} (+/- {summary['nb_mae_std']:.2f})")
        print(f"  -> MAE moyen RF  : {summary['rf_mae_mean']:.2f} (+/- {summary['rf_mae_std']:.2f})")
        print(f"  -> MAE moyen XGB : {summary['xgb_mae_mean']:.2f} (+/- {summary['xgb_mae_std']:.2f})")
        print(f"  -> Modèle retenu pour {site} : {summary['selected_model']}")

    out_df = pd.DataFrame(all_summaries)
    out_path = os.path.join("data", "processed", "model_evaluation_results.csv")
    out_df.to_csv(out_path, index=False)
    print(f"\nRésultats enregistrés dans {out_path}")


if __name__ == "__main__":
    main()
