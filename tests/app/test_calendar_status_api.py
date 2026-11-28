"""GET /calendar: says whether Google Calendar is set up, never more.

Uses a temporary Google folder; no Google call is made.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import src.api.main as api_module
from config.config import AppConfig
from src.agents.health import FixedHealthChecker
from src.api.main import create_app
from src.db.repository import StudentRepository
from src.retrieval.base import MissingRetriever
from src.retrieval.query_expansion import QueryAnalysis


class InScopeAnalyzer:
    def analyze(self, query):
        return QueryAnalysis("in_scope", query, "")


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(api_module, "OllamaQueryExpander", lambda *_a: InScopeAnalyzer())
    monkeypatch.setattr(api_module, "read_access_token", lambda token, secret: token)
    database = str(tmp_path / "calendar.sqlite3")
    repository = StudentRepository(database)
    repository.initialize()
    google = tmp_path / "google"
    app = create_app(
        AppConfig(database_path=database, auth_secret="test-secret", google_directory=str(google)),
        repository=repository,
        retriever=MissingRetriever("Not needed"),
        health_checker=FixedHealthChecker(("pain",)),
        ollama_models=lambda: [],
    )
    users = [repository.create_user(name, "test-hash") for name in ("Alex Example", "Sam Other")]
    return TestClient(app), google, users


def status(client, user_id, caller=None):
    return client.get(
        f"/api/v1/students/{user_id}/calendar",
        headers={"Authorization": f"Bearer {caller or user_id}"},
    )


def test_nothing_set_up(api):
    client, _, (user, _) = api

    assert status(client, user).json() == {"client_configured": False, "connected": False}


def test_client_installed_but_account_not_connected(api):
    client, google, (user, _) = api
    google.mkdir()
    (google / "client_secret.json").write_text("{}", encoding="utf-8")

    assert status(client, user).json() == {"client_configured": True, "connected": False}


def test_connected_account_reveals_no_token_details(api):
    client, google, (user, other) = api
    (google / "tokens").mkdir(parents=True)
    (google / "client_secret.json").write_text("{}", encoding="utf-8")
    (google / "tokens" / f"{user}.json").write_text(json.dumps({"token": "secret-token-value"}), encoding="utf-8")

    response = status(client, user)

    assert response.json() == {"client_configured": True, "connected": True}
    # The default calendar loader is used here: an unreadable token file must
    # not break the status route, which only checks that the file exists.
    assert "secret-token-value" not in response.text
    assert str(google) not in response.text
    # Connection is per account.
    assert status(client, other).json()["connected"] is False


def test_another_account_is_forbidden(api):
    client, _, (user, other) = api

    assert status(client, other, caller=user).status_code == 403
