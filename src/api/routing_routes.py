"""Route between two points, for drawing a trip on the web app's map.

The API relays the request to the routing service so the browser never calls
it directly, and it checks the request first: signed-in account, both points
in the service area, and a bounded straight-line distance. Nothing is stored.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from fastapi import APIRouter, Depends, HTTPException, Query
from starlette.concurrency import run_in_threadpool

from src.integrations.routing import (
    NoRouteError,
    OsrmRouter,
    Route,
    RouteMode,
    RoutingUnavailableError,
)
from src.tools.places import distance_km, in_service_area

logger = logging.getLogger(__name__)

#: Longest straight-line trip accepted, per mode, in kilometres.
MAX_DISTANCE_KM = {"foot": 25, "bike": 60, "car": 150}


def build_routing_router(
    *,
    require_account: Callable[..., str],
    check_owner: Callable[[str, str], None],
    router_client: OsrmRouter,
) -> APIRouter:
    """Create the route-planning endpoint.

    Args:
        require_account: FastAPI dependency returning the authenticated ID.
        check_owner: Raises 403 when the path account is not the caller.
        router_client: The routing service client.

    Returns:
        A router to include in the FastAPI app.
    """
    router = APIRouter(prefix="/api/v1/students/{student_id}")

    @router.get("/route", response_model=Route)
    async def plan_route(
        student_id: str,
        from_lat: float = Query(ge=-90, le=90),
        from_lon: float = Query(ge=-180, le=180),
        to_lat: float = Query(ge=-90, le=90),
        to_lon: float = Query(ge=-180, le=180),
        mode: RouteMode = Query("foot"),
        user_id: str = Depends(require_account),
    ) -> Route:
        """Return a route from one point to another.

        Raises:
            HTTPException: 403 for another account, 422 for a point outside the
                service area or a trip too long for the mode, 404 when no route
                exists, 503 when the routing service is unavailable.
        """
        check_owner(student_id, user_id)
        if not (
            in_service_area(from_lat, from_lon) and in_service_area(to_lat, to_lon)
        ):
            raise HTTPException(422, "Both points must be in the service area.")
        straight = distance_km(from_lat, from_lon, to_lat, to_lon)
        if straight > MAX_DISTANCE_KM[mode]:
            raise HTTPException(422, f"This trip is too long to plan {mode}.")
        try:
            route = await run_in_threadpool(
                router_client.route, mode, (from_lat, from_lon), (to_lat, to_lon)
            )
        except NoRouteError as error:
            raise HTTPException(
                404, "No route was found between these places."
            ) from error
        except RoutingUnavailableError as error:
            raise HTTPException(503, "The routing service is unavailable.") from error
        logger.info(
            "Route planned mode=%s distance_m=%.0f points=%s",
            mode,
            route.distance_m,
            len(route.coordinates),
        )
        return route

    return router
