"""
Étape 5a — Orchestration.

DAG Airflow qui enchaîne les étapes du pipeline : ingestion -> nettoyage ->
feature engineering -> modélisation -> détection de signal.

Place ce fichier dans le dossier `dags/` de ton installation Airflow locale
(ou monte ce dossier dans le conteneur Airflow si tu dockerises Airflow).
"""
from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator

default_args = {
    "owner": "data-engineer-apprenti",
    "retries": 1,
}

with DAG(
    dag_id="dengai_surveillance_pipeline",
    description="Pipeline de surveillance dengue : ingestion -> alertes",
    default_args=default_args,
    schedule_interval=None,  # déclenchement manuel pour ce projet portfolio
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["surveillance", "portfolio"],
) as dag:

    ingest = BashOperator(
        task_id="ingestion",
        bash_command="python /opt/project/src/ingestion/load_to_db.py",
    )

    clean = BashOperator(
        task_id="nettoyage",
        bash_command="python /opt/project/src/cleaning/clean_data.py",
    )

    features = BashOperator(
        task_id="feature_engineering",
        bash_command="python /opt/project/src/features/build_features.py",
    )

    model = BashOperator(
        task_id="modelisation",
        bash_command="python /opt/project/src/models/train_model.py",
    )

    signal = BashOperator(
        task_id="detection_signal",
        bash_command="python /opt/project/src/models/detect_signal.py",
    )

    ingest >> clean >> features >> model >> signal
