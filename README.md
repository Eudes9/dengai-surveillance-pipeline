# Surveillance épidémiologique de la dengue — pipeline de bout en bout

Pipeline de surveillance épidémiologique complet (ingestion → nettoyage →
modélisation → détection de signal → restitution), construit comme projet
portfolio pour une candidature en apprentissage Data Engineer/Scientist,
en s'inspirant directement de la logique des systèmes de surveillance
syndromique réels (type SurSaUD à Santé publique France).

## Contexte

Les données proviennent du jeu DengAI (initialement une compétition
DrivenData) : évolution hebdomadaire des cas de dengue dans deux villes
aux dynamiques épidémiques différentes — San Juan (Porto Rico, 18 ans de
données) et Iquitos (Pérou, 10 ans de données) — avec des variables
climatiques associées (température, précipitations, humidité,
végétation). La dengue étant transmise par des moustiques dont la
reproduction dépend du climat, ces variables permettent d'anticiper les
pics de cas, avec un décalage temporel à modéliser.

## Ce que démontre ce projet

- Conception d'une base de données relationnelle structurée (PostgreSQL)
  pour des données de surveillance épidémiologique, avec séparation claire
  entre données de référence, observations brutes et résultats calculés.
- Pipeline de nettoyage, imputation et feature engineering reproductible.
- Sélection de modèle rigoureuse par validation croisée temporelle (et non
  un simple split aléatoire), comparant trois familles de modèles
  (binomiale négative, Random Forest, XGBoost).
- Diagnostic critique des résultats : détection et correction d'un biais
  de convergence affectant le site avec le moins d'historique.
- Deux méthodes de détection de signal comparées, dont une inspirée d'une
  méthode utilisée en vrai dans des systèmes de surveillance syndromique
  (l'algorithme de Farrington).
- Restitution automatisée via un rapport Quarto reproductible.
- Orchestration prévue via Airflow (DAG fourni dans `dags/`).

## Résultats clés

**Sélection de modèle** (MAE moyen sur 5 replis de validation croisée
temporelle) :

| Site | Binomiale négative | Random Forest | XGBoost | Alpha estimé |
|------|--------------------|----------------|---------|--------------|
| San Juan (sj) | **33,75** (±7,99) | 39,23 (±7,11) | 34,50 (±6,99) | 0,76 |
| Iquitos (iq) | **6,59** (±1,18) | 6,91 (±0,99) | 6,63 (±1,16) | 2,63 |

Le modèle binomiale négative est retenu sur les deux sites — un choix
cohérent et défendable, pas un hasard de découpage. L'écart important
d'alpha entre les deux villes confirme qu'un ajustement par site était
nécessaire plutôt qu'un modèle unique appliqué uniformément.

**Détection de signal** : la comparaison entre seuil historique (moyenne
+ 2 écarts-types par semaine calendaire) et seuil basé sur le modèle a
révélé une sensibilité de la seconde méthode à la taille de l'échantillon
d'entraînement disponible par repli — un point identifié, testé (en
réduisant le nombre de replis) et documenté plutôt qu'ignoré.

Le détail complet (graphiques, tableaux) est disponible dans le rapport
généré : `dashboard/report.qmd` (à exécuter avec `quarto render`).

## Architecture du pipeline

```
dengai-surveillance-pipeline/
├── README.md
├── docker-compose.yml          ← PostgreSQL en local
├── requirements.txt
├── sql/schema.sql               ← tables : sites, climat, cas, signaux
├── src/
│   ├── ingestion/load_to_db.py        (étape 1 — ingestion)
│   ├── cleaning/clean_data.py         (étape 2 — nettoyage)
│   ├── features/build_features.py     (étape 3a — variables décalées)
│   └── models/
│       ├── train_model.py              (étape 3b — premier baseline)
│       ├── evaluate_models.py          (étape 3c — sélection robuste)
│       ├── detect_signal.py            (étape 4a — seuil historique)
│       └── detect_signal_model_based.py (étape 4b — seuil basé modèle)
├── dags/dengai_pipeline_dag.py        (étape 5 — orchestration Airflow)
├── dashboard/
│   ├── report.qmd                      (rapport Quarto final)
│   └── app.R                           (dashboard Shiny, alternatif)
└── Makefile
```

## Stack technique

Python (pandas, statsmodels, scikit-learn, XGBoost, SQLAlchemy),
PostgreSQL, Docker, Apache Airflow, Quarto, R/Shiny (optionnel), Git.

## Installation et exécution

```bash
python -m venv venv
venv\Scripts\activate.bat        # Windows (cmd)
pip install -r requirements.txt

docker compose up -d              # démarre PostgreSQL + crée les tables

python src\ingestion\load_to_db.py
python src\cleaning\clean_data.py
python src\features\build_features.py
python src\models\evaluate_models.py
python src\models\detect_signal.py
python src\models\detect_signal_model_based.py --n-splits 3

quarto render dashboard\report.qmd
```

Place au préalable les fichiers `dengue_features_train.csv`,
`dengue_labels_train.csv` et `dengue_features_test.csv` (dataset DengAI,
disponible sur Kaggle) dans `data/raw/`.

## Limites et pistes d'amélioration

- L'estimation du paramètre de dispersion (alpha) du modèle binomiale
  négative pourrait être affinée davantage sur le site avec le moins
  d'historique (Iquitos).
- Le DAG Airflow est fourni mais n'a pas encore été testé en exécution
  réelle dans un environnement Airflow complet.
- Une amélioration naturelle serait de relier les deux méthodes de
  détection de signal dans un score combiné plutôt que de les comparer
  séparément.

## Auteur

[Ton prénom / nom] — projet réalisé dans le cadre d'une candidature en
apprentissage Data Engineer/Scientist.
