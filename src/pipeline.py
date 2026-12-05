
import pandas as pd

def nettoyer(df):
    df = df.copy()

    # Supprimer les clients dupliqués
    df = df.drop_duplicates(subset=["client_id"])

    # Remplacer les valeurs négatives par NaN
    colonnes_numeriques = [
        "anciennete_mois",
        "charges_mensuelles",
        "data_go_mois",
        "nb_appels_service_client"
    ]

    for col in colonnes_numeriques:
        df.loc[df[col] < 0, col] = float("nan")

    # Imputer les valeurs manquantes par la médiane
    for col in colonnes_numeriques:
        df[col] = df[col].fillna(df[col].median())

    return df
