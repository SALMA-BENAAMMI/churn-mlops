
import pandas as pd
import pandera.pandas as pa
from pandera import Column, Check

schema_clients = pa.DataFrameSchema(
    {
        "client_id": Column(
            str, unique=True, nullable=False
        ),
        "anciennete_mois": Column(
            int, Check.ge(0), nullable=False
        ),
        "contrat": Column(
            str,
            Check.isin(["Mensuel", "Annuel", "Biennal"]),
            nullable=False
        ),
        "forfait": Column(
            str,
            Check.isin(["Prepaye", "Postpaye", "Pro"]),
            nullable=False
        ),
        "region": Column(
            str,
            Check.isin(["Nord", "Centre", "Sud", "Oriental"]),
            nullable=False
        ),
        "charges_mensuelles": Column(
            float, Check.ge(0), nullable=False
        ),
        "data_go_mois": Column(
            float, Check.ge(0), nullable=False
        ),
        "nb_appels_service_client": Column(
            int, Check.ge(0), nullable=False
        ),
        "churn": Column(
            int, Check.isin([0, 1]), nullable=False
        )
    },
    strict=True,
    coerce=True
)
