
import pandas as pd
import pandera.pandas as pa
from schema import schema_clients

df = pd.read_csv("data/raw/clients.csv")

print("=== VALIDATION DES DONNÉES BRUTES ===")

try:
    schema_clients.validate(df, lazy=True)
    print("Toutes les règles sont respectées.")

except pa.errors.SchemaErrors as e:
    print("Échec : le contrat de données est violé.")

    erreurs = e.failure_cases

    print("\nNombre de violations :", len(erreurs))

    print("\nRègles violées :")
    print(erreurs["check"].drop_duplicates().to_string(index=False))

    print("\nDétail des erreurs :")
    print(erreurs.to_string(index=False))
