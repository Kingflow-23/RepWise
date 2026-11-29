"""GET /route: checked, relayed to OSRM (faked), nothing stored, no network."""

from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

import src.api.main as api_module
from config.config import AppConfig
from src.agents.health import FixedHealthChecker
from src.api.main import create_app
from src.db.repository import StudentRepository
from src.integrations.routing import NoRouteError, OsrmRouter, RoutingUnavailableError
from src.retrieval.base import MissingRetriever
from src.retrieval.query_expansion import QueryAnalysis

LYON = (45.7597, 4.8422)
PART_DIEU = (45.7606, 4.8592)
PARIS = (48.8566, 2.3522)
BRUSSELS = (50.8503, 4.3517)


class InScopeAnalyzer:
    def analyze(self, query):
        return QueryAnalysis("in_scope", query, "")


def osrm_ok(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "code": "Ok",
            "routes": [
                {
                    "distance": 1520.4,
                    "duration": 1140.0,
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [
                            [4.8422, 45.7597],
                            [4.85, 45.76],
                            [4.8592, 45.7606],
                        ],
                    },
                }
            ],
        },
    )


def make_router(handler, calls=None):
    def recorded(request):
        if calls is not None:
            calls.append(request)
        return handler(request)

    return OsrmRouter(
        "https://routing.test", "tests", transport=httpx.MockTransport(recorded)
    )


# --- The client ------------------------------------------------------------------


def test_the_client_asks_the_mode_server_and_returns_lat_lon_pairs():
    calls = []
    route = make_router(osrm_ok, calls).route("bike", LYON, PART_DIEU)

    assert (
        calls[0].url.path
        == "/routed-bike/route/v1/driving/4.842200,45.759700;4.859200,45.760600"
    )
    assert calls[0].headers["user-agent"] == "tests"
    assert route.coordinates[0] == (45.7597, 4.8422)
    assert (route.distance_m, route.duration_s) == (1520.4, 1140.0)


def test_the_client_reports_no_route_and_outages():
    with pytest.raises(NoRouteError):
        make_router(lambda r: httpx.Response(400, json={"code": "NoSegment"})).route(
            "foot", LYON, PART_DIEU
        )
    with pytest.raises(NoRouteError):
        make_router(
            lambda r: httpx.Response(200, json={"code": "NoRoute", "routes": []})
        ).route("foot", LYON, PART_DIEU)
    with pytest.raises(RoutingUnavailableError):
        make_router(lambda r: httpx.Response(502)).route("foot", LYON, PART_DIEU)
    with pytest.raises(RoutingUnavailableError):
        make_router(lambda r: httpx.Response(200, text="not json")).route(
            "foot", LYON, PART_DIEU
        )


# --- The route -------------------------------------------------------------------


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(
        api_module, "OllamaQueryExpander", lambda *_a: InScopeAnalyzer()
    )
    monkeypatch.setattr(api_module, "read_access_token", lambda token, secret: token)
    database = str(tmp_path / "routing.sqlite3")
    repository = StudentRepository(database)
    repository.initialize()
    calls = []
    handler = {"fn": osrm_ok}
    app = create_app(
        AppConfig(database_path=database, auth_secret="test-secret"),
        repository=repository,
        retriever=MissingRetriever("Not needed"),
        health_checker=FixedHealthChecker(("pain",)),
        ollama_models=lambda: [],
        router_client=make_router(lambda r: handler["fn"](r), calls),
    )
    users = [
        repository.create_user(name, "test-hash")
        for name in ("Alex Example", "Sam Other")
    ]
    return TestClient(app), users, calls, handler


def get_route(client, user, start, end, mode="foot", caller=None):
    return client.get(
        f"/api/v1/students/{user}/route",
        params={
            "from_lat": start[0],
            "from_lon": start[1],
            "to_lat": end[0],
            "to_lon": end[1],
            "mode": mode,
        },
        headers={"Authorization": f"Bearer {caller or user}"},
    )


def test_a_route_is_returned(api):
    client, (user, _), calls, _ = api

    response = get_route(client, user, LYON, PART_DIEU, mode="car")

    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "car"
    assert body["coordinates"][-1] == [45.7606, 4.8592]
    assert "/routed-car/" in str(calls[0].url)


def test_points_outside_the_area_or_too_far_are_refused_without_a_call(api):
    client, (user, _), calls, _ = api

    assert get_route(client, user, LYON, BRUSSELS).status_code == 422
    assert get_route(client, user, LYON, PARIS, mode="foot").status_code == 422
    assert get_route(client, user, LYON, PART_DIEU, mode="plane").status_code == 422
    assert calls == []


def test_other_accounts_and_service_failures(api):
    client, (user, other), _, handler = api

    assert get_route(client, other, LYON, PART_DIEU, caller=user).status_code == 403
    handler["fn"] = lambda r: httpx.Response(400, json={"code": "NoSegment"})
    assert get_route(client, user, LYON, PART_DIEU).status_code == 404
    handler["fn"] = lambda r: httpx.Response(503)
    assert get_route(client, user, LYON, PART_DIEU).status_code == 503
