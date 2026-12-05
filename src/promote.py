
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

BASE_DIR = Path(__file__).resolve().parent.parent
mlflow.set_tracking_uri(f"sqlite:///{BASE_DIR / 'mlflow.db'}")

MODEL_NAME = "churn-model"
client = MlflowClient()


def promouvoir_meilleur():
    versions = client.search_model_versions(
        f"name='{MODEL_NAME}'"
    )

    meilleur = None
    meilleure_auc = -1

    for version in versions:
        run = client.get_run(version.run_id)
        auc = run.data.metrics.get("auc")

        if auc is not None and auc > meilleure_auc:
            meilleure_auc = auc
            meilleur = version

    if meilleur is None:
        raise ValueError("Aucun modèle avec AUC trouvé")

    client.set_registered_model_alias(
        MODEL_NAME, "champion", meilleur.version
    )

    print(f"Champion : version {meilleur.version}")
    print(f"Meilleure AUC : {meilleure_auc:.4f}")



def exporter_champion():
    uri = f"models:/{MODEL_NAME}@champion"
    modele = mlflow.sklearn.load_model(uri)

    dossier = BASE_DIR / "model"
    dossier.mkdir(exist_ok=True)

    joblib.dump(modele, dossier / "model.joblib")

    champion = client.get_model_version_by_alias(
        MODEL_NAME, "champion"
    )

    (dossier / "version.txt").write_text(
        str(champion.version)
    )

    print("Modèle exporté : model/model.joblib")
    print(f"Version exportée : {champion.version}")


if __name__ == "__main__":
    promouvoir_meilleur()
    exporter_champion()
