
import pandas as pd
from pathlib import Path

from pipeline import nettoyer
from schema import schema_clients

# Chemins des fichiers
ENTREE = Path("data/raw/clients.csv")
SORTIE = Path("data/processed/clients_clean.csv")

def main():
    df = pd.read_csv(ENTREE)

    # Nettoyage
    df_propre = nettoyer(df)

    # Validation du contrat
    schema_clients.validate(df_propre, lazy=True)

    # Publication du résultat
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    df_propre.to_csv(SORTIE, index=False)

    print("Préparation terminée")
    print("Lignes :", len(df_propre))
    print("Fichier :", SORTIE)

if __name__ == "__main__":
    main()
