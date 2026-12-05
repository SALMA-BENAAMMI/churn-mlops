
from datetime import datetime
from pathlib import Path
import sys

import pandas as pd
import mlflow
from mlflow.tracking import MlflowClient
from airflow.decorators import dag, task

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

from train import entrainer
from promote import promouvoir_meilleur, exporter_champion

DATA = str(BASE_DIR / "data/processed/clients_clean.csv")


@dag(
    dag_id="mlops_entrainement",
    schedule=None,
    start_date=datetime(2026, 11, 1),
    catchup=False,
    tags=["mlops", "churn"]
)
def pipeline_mlops():

    @task
    def verifier_donnees():
        df = pd.read_csv(DATA)

        assert len(df) > 0
        assert "churn" in df.columns

        print(f"Données vérifiées : {len(df)} lignes")
        return DATA

    @task
    def entrainer_modele(config, data):
        entrainer(
            data=data,
            model=config["model"],
            C=config.get("C", 1.0),
            n_estimators=config.get("n_estimators", 200),
            max_depth=config.get("max_depth")
        )

    # BONUS : Porte qualité
    @task
    def verifier_qualite():
        mlflow.set_tracking_uri(
            f"sqlite:///{BASE_DIR / 'mlflow.db'}"
        )

        client = MlflowClient()
        versions = client.search_model_versions(
            "name='churn-model'"
        )

        aucs = []

        for version in versions:
            run = client.get_run(version.run_id)
            auc = run.data.metrics.get("auc")

            if auc is not None:
                aucs.append(auc)

        if not aucs:
            raise ValueError("Aucune AUC trouvée")

        meilleure_auc = max(aucs)

        if meilleure_auc < 0.75:
            raise ValueError(
                f"Qualité insuffisante : AUC = {meilleure_auc:.4f}"
            )

        print(
            f"Porte qualité validée : AUC = {meilleure_auc:.4f}"
        )

    @task
    def promouvoir():
        promouvoir_meilleur()

    @task
    def exporter():
        exporter_champion()

    configurations = [
        {"model": "logistic", "C": 0.1},
        {"model": "logistic", "C": 1.0},
        {
            "model": "random_forest",
            "n_estimators": 200,
            "max_depth": 6
        },
        {
            "model": "random_forest",
            "n_estimators": 300,
            "max_depth": None
        }
    ]

    donnees = verifier_donnees()

    entrainements = entrainer_modele.partial(
        data=donnees
    ).expand(config=configurations)

    qualite = verifier_qualite()
    promotion = promouvoir()
    exportation = exporter()

    entrainements >> qualite >> promotion >> exportation


pipeline_mlops()
