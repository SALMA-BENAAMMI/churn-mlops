
import pytest
from fastapi.testclient import TestClient
from src.app import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


CLIENT_RISQUE = {
    "anciennete_mois": 2,
    "contrat": "Mensuel",
    "forfait": "Postpaye",
    "region": "Nord",
    "charges_mensuelles": 400,
    "data_go_mois": 20,
    "nb_appels_service_client": 5
}


# Test 1 : disponibilité de l'API
def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


# Test 2 : validité de la probabilité
def test_predict_probabilite(client):
    response = client.post(
        "/predict", json=CLIENT_RISQUE
    )

    assert response.status_code == 200

    resultat = response.json()

    assert 0 <= resultat["probabilite"] <= 1
    assert resultat["classe"] in [0, 1]
    assert "version" in resultat


# Test 3 : détection d'un client à risque
def test_client_risque(client):
    response = client.post(
        "/predict", json=CLIENT_RISQUE
    )

    assert response.status_code == 200
    assert response.json()["classe"] == 1


# Test 4 : rejet d'un contrat inconnu
def test_contrat_invalide(client):
    donnees = CLIENT_RISQUE.copy()
    donnees["contrat"] = "Hebdo"

    response = client.post(
        "/predict", json=donnees
    )

    assert response.status_code == 422

def test_predict_batch(client):

    response = client.post(
        "/predict_batch",
        json=[CLIENT_RISQUE, CLIENT_RISQUE]
    )

    assert response.status_code == 200

    resultat = response.json()

    assert resultat["nombre_clients"] == 2
    assert len(resultat["predictions"]) == 2

    for prediction in resultat["predictions"]:
        assert 0 <= prediction["probabilite"] <= 1
        assert prediction["classe"] in [0, 1]
