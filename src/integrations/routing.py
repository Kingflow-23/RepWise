"""Client for OSRM route planning (the routing servers behind openstreetmap.org).

The default service, ``https://routing.openstreetmap.de`` (run by FOSSGIS),
has one OSRM instance per mode: ``/routed-foot``, ``/routed-bike`` and
``/routed-car``. It needs no API key but asks for a User-Agent and moderate
use; it is not meant for heavy traffic.

Privacy: every call sends the start and end coordinates to the service
configured by ``REPWISE_ROUTING_URL``. Nothing is stored by RepWise.
"""

from __future__ import annotations

import logging
from typing import Literal

import httpx

from src.schemas.models import Model

logger = logging.getLogger(__name__)

RouteMode = Literal["foot", "bike", "car"]


class RoutingUnavailableError(Exception):
    """The routing service could not answer."""


class NoRouteError(Exception):
    """The service answered, but found no route between the two points."""


class Route(Model):
    """One computed route.

    Attributes:
        mode: How the student travels.
        distance_m: Length in metres.
        duration_s: Estimated travel time in seconds.
        coordinates: The path as ``[latitude, longitude]`` pairs, start first.
    """

    mode: RouteMode
    distance_m: float
    duration_s: float
    coordinates: list[tuple[float, float]]


class OsrmRouter:
    """A small, synchronous OSRM client with explicit errors."""

    def __init__(
        self,
        base_url: str,
        user_agent: str,
        timeout_seconds: float = 10,
        transport: httpx.BaseTransport | None = None,
    ):
        """Configure the service.

        Args:
            base_url: Routing base URL, without a trailing slash.
            user_agent: User-Agent header; public services ask for one.
            timeout_seconds: Timeout for each HTTP request.
            transport: Optional ``httpx`` transport, used by tests.
        """
        self.base_url = base_url.rstrip("/")
        self.client = httpx.Client(
            timeout=timeout_seconds,
            headers={"User-Agent": user_agent},
            transport=transport,
        )

    def route(
        self,
        mode: RouteMode,
        start: tuple[float, float],
        end: tuple[float, float],
    ) -> Route:
        """Compute a route between two ``(latitude, longitude)`` points.

        Args:
            mode: ``foot``, ``bike`` or ``car``.
            start: Start point.
            end: End point.

        Returns:
            The fastest route the service found.

        Raises:
            RoutingUnavailableError: On a network error, an HTTP error status
                or an unexpected answer.
            NoRouteError: When the service finds no route.
        """
        coordinates = f"{start[1]:.6f},{start[0]:.6f};{end[1]:.6f},{end[0]:.6f}"
        url = f"{self.base_url}/routed-{mode}/route/v1/driving/{coordinates}"
        try:
            response = self.client.get(
                url, params={"overview": "full", "geometries": "geojson"}
            )
            if response.status_code == 400:
                # OSRM answers 400 with code NoRoute/NoSegment for unreachable points.
                raise NoRouteError("No route was found between these places.")
            response.raise_for_status()
            payload = response.json()
        except NoRouteError:
            raise
        except (httpx.HTTPError, ValueError) as error:
            logger.warning("Routing request failed mode=%s error=%s", mode, error)
            raise RoutingUnavailableError(
                "The routing service did not answer."
            ) from error
        if payload.get("code") != "Ok" or not payload.get("routes"):
            raise NoRouteError("No route was found between these places.")
        best = payload["routes"][0]
        try:
            path = [
                (float(lat), float(lon))
                for lon, lat in best["geometry"]["coordinates"]
            ]
            return Route(
                mode=mode,
                distance_m=float(best["distance"]),
                duration_s=float(best["duration"]),
                coordinates=path,
            )
        except (KeyError, TypeError, ValueError) as error:
            raise RoutingUnavailableError(
                "The routing service sent an unexpected answer."
            ) from error
