
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict


# Chemins du modèle et de sa version
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "model.joblib"
VERSION_PATH = BASE_DIR / "model" / "version.txt"


# Validation des données d'entrée
class Client(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    anciennete_mois: int = Field(ge=0)

    contrat: Literal[
        "Mensuel", "Annuel", "Biennal"
    ]

    forfait: Literal[
        "Prepaye", "Postpaye", "Pro"
    ]

    region: Literal[
        "Nord", "Centre", "Sud", "Oriental"
    ]

    charges_mensuelles: float = Field(ge=0)
    data_go_mois: float = Field(ge=0)
    nb_appels_service_client: int = Field(ge=0)


# Chargement du modèle au démarrage
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH)
    app.state.version = VERSION_PATH.read_text().strip()

    yield


# Création de l'application
app = FastAPI(
    title="Churn Prediction API",
    description="API de prédiction du désabonnement",
    version="1.0",
    lifespan=lifespan
)


# Vérification de l'état du service
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_version": app.state.version
    }


# Prédiction du churn
@app.post("/predict")
def predict(client: Client):

    data = pd.DataFrame([client.model_dump()])

    model = app.state.model

    probability = float(model.predict_proba(data)[0][1])
    prediction = int(model.predict(data)[0])

    return {
        "probabilite": round(probability, 4),
        "classe": prediction,
        "version": app.state.version
    }

# Prediction de plusieurs clients
@app.post("/predict_batch")
def predict_batch(clients: list[Client]):

    if not clients:
        return {
            "nombre_clients": 0,
            "version": app.state.version,
            "predictions": []
        }

    data = pd.DataFrame([
        client.model_dump()
        for client in clients
    ])

    model = app.state.model

    probabilites = model.predict_proba(data)[:, 1]
    classes = model.predict(data)

    resultats = []

    for probabilite, classe in zip(
        probabilites, classes
    ):
        resultats.append({
            "probabilite": round(float(probabilite), 4),
            "classe": int(classe)
        })

    return {
        "nombre_clients": len(clients),
        "version": app.state.version,
        "predictions": resultats
    }
