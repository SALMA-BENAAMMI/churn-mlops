
from pathlib import Path
import pandas as pd
import mlflow
import mlflow.sklearn

BASE_DIR = Path(__file__).resolve().parent.parent

mlflow.set_tracking_uri(
    f"sqlite:///{BASE_DIR / 'mlflow.db'}"
)

# Charger le champion
modele = mlflow.sklearn.load_model(
    "models:/churn-model@champion"
)

# Charger les données nettoyées
df = pd.read_csv(
    BASE_DIR / "data/processed/clients_clean.csv"
)

# Sélectionner trois clients
clients = df.head(3).copy()

X = clients.drop(columns=["client_id", "churn"])

# Prédire les probabilités de churn
probabilites = modele.predict_proba(X)[:, 1]

# Afficher les résultats
for client_id, proba in zip(clients["client_id"], probabilites):
    print(
        f"Client {client_id} : "
        f"probabilité de churn = {proba:.2%}"
    )
