
import argparse
from pathlib import Path

import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from mlflow.models import infer_signature

BASE_DIR = Path(__file__).resolve().parent.parent

mlflow.set_tracking_uri(
    f"sqlite:///{BASE_DIR / 'mlflow.db'}"
)
mlflow.set_experiment("churn-telecom")


def entrainer(data, model="logistic", C=1.0,
             n_estimators=200, max_depth=6):

    df = pd.read_csv(data)

    X = df.drop(columns=["churn", "client_id"])
    y = df["churn"]

    colonnes_num = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    colonnes_cat = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), colonnes_num),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         colonnes_cat)
    ])

    if model == "logistic":
        algorithme = LogisticRegression(
            C=C, max_iter=1000, random_state=42
        )
    elif model == "random_forest":
        algorithme = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1
        )
    else:
        raise ValueError("Modèle inconnu")

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", algorithme)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2,
        stratify=y, random_state=42
    )

    with mlflow.start_run():
        mlflow.log_params({
            "model": model,
            "C": C if model == "logistic" else None,
            "n_estimators": n_estimators if model == "random_forest" else None,
            "max_depth": max_depth if model == "random_forest" else None,
        })

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilites = pipeline.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_test, probabilites)
        f1 = f1_score(y_test, predictions)
        accuracy = accuracy_score(y_test, predictions)

        mlflow.log_metrics({
            "auc": auc,
            "f1": f1,
            "accuracy": accuracy
        })

        signature = infer_signature(
            X_test, pipeline.predict(X_test)
        )

        mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model",
            signature=signature,
            input_example=X_test.head(3),
            registered_model_name="churn-model",
            skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        print(f"Modèle : {model}")
        print(f"AUC : {auc:.4f}")
        print(f"F1 : {f1:.4f}")
        print(f"Accuracy : {accuracy:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=str(BASE_DIR / "data/processed/clients_clean.csv")
    )
    parser.add_argument("--model", default="logistic")
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--n_estimators", type=int, default=200)
    parser.add_argument("--max_depth", type=int, default=None)
    args = parser.parse_args()

    entrainer(
        args.data,
        args.model,
        args.C,
        args.n_estimators,
        args.max_depth
    )
