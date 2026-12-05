
from datetime import datetime, timedelta
from pathlib import Path
import sys
import shutil

import pandas as pd
from airflow.sdk import dag, task

# Répertoire principal du projet
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.pipeline import nettoyer
from src.schema import schema_clients


@dag(
    dag_id="dataops_preparation",
    schedule="@daily",
    start_date=datetime(2026, 11, 1),
    catchup=False,
    default_args={
        "retries": 2,
        "retry_delay": timedelta(minutes=1)
    },
    tags=["dataops", "qualite"]
)
def dataops_preparation():

    @task
    def extraire():
        chemin = BASE_DIR / "data/raw/clients.csv"

        if not chemin.exists():
            raise FileNotFoundError(chemin)

        print("Extraction :", chemin)
        return str(chemin)

    @task
    def nettoyer_donnees(chemin_brut):
        df = pd.read_csv(chemin_brut)
        df_propre = nettoyer(df)

        sortie = BASE_DIR / "data/processed/clients_clean.csv"
        sortie.parent.mkdir(parents=True, exist_ok=True)

        df_propre.to_csv(sortie, index=False)

        print("Nettoyage terminé :", len(df_propre), "lignes")
        return str(sortie)

    @task
    def valider_donnees(chemin_propre):
        df = pd.read_csv(chemin_propre)

        schema_clients.validate(df, lazy=True)

        print("Validation réussie.")
        return chemin_propre

    @task
    def publier(chemin_valide):
        destination = BASE_DIR / "data/published/clients.csv"
        destination.parent.mkdir(parents=True, exist_ok=True)

        shutil.copy2(chemin_valide, destination)

        print("Publication réussie :", destination)
        return str(destination)

    brut = extraire()
    propre = nettoyer_donnees(brut)
    valide = valider_donnees(propre)
    publier(valide)


dataops_preparation()
