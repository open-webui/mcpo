import base64

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mcpo.utils.auth import APIKeyMiddleware

API_KEY = "secret-key"


def _basic(password, username="user"):
    return base64.b64encode(f"{username}:{password}".encode()).decode()


@pytest.fixture
def client():
    app = FastAPI()
    app.add_middleware(APIKeyMiddleware, api_key=API_KEY)

    @app.get("/ping")
    def ping():
        return {"ok": True}

    return TestClient(app)


@pytest.mark.parametrize("scheme", ["Bearer", "bearer", "BEARER", "bEaReR"])
def test_bearer_scheme_is_case_insensitive(client, scheme):
    response = client.get("/ping", headers={"Authorization": f"{scheme} {API_KEY}"})
    assert response.status_code == 200


@pytest.mark.parametrize("scheme", ["Basic", "basic", "BASIC"])
def test_basic_scheme_is_case_insensitive(client, scheme):
    response = client.get(
        "/ping", headers={"Authorization": f"{scheme} {_basic(API_KEY)}"}
    )
    assert response.status_code == 200


@pytest.mark.parametrize("scheme", ["Bearer", "bearer", "BEARER"])
def test_wrong_bearer_key_is_still_rejected(client, scheme):
    response = client.get("/ping", headers={"Authorization": f"{scheme} wrong"})
    assert response.status_code == 403
    assert response.json() == {"detail": "Invalid API key"}


@pytest.mark.parametrize("scheme", ["Basic", "basic"])
def test_wrong_basic_password_is_still_rejected(client, scheme):
    response = client.get(
        "/ping", headers={"Authorization": f"{scheme} {_basic('wrong')}"}
    )
    assert response.status_code == 403
    assert response.json() == {"detail": "Invalid credentials"}


@pytest.mark.parametrize("value", [f"Digest {API_KEY}", f"Token {API_KEY}", API_KEY])
def test_unknown_scheme_is_still_unsupported(client, value):
    response = client.get("/ping", headers={"Authorization": value})
    assert response.status_code == 401
    assert response.json() == {"detail": "Unsupported authorization method"}
