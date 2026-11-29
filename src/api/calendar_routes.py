"""Calendar status and connection for the web app.

``GET /calendar`` says whether Google Calendar is set up and connected; it only
checks that files exist and never returns a token or a path.

``POST /calendar/connect`` starts Google's consent flow, like the command
``python -m scripts.connect_google_calendar connect "Name"``. The consent page
opens **in a browser on the machine that runs the API**, so this only makes
sense for a local installation: the route refuses requests that do not come
from the same machine (loopback), refuses a second flow while one is running,
and gives up after a bounded time.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

from fastapi import APIRouter, Depends, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from config.config import AppConfig
from src.integrations.google_calendar import connect as connect_google_calendar
from src.integrations.google_calendar import google_directory, token_path
from src.schemas.models import Model

logger = logging.getLogger(__name__)

#: How long the consent page may stay open before the flow gives up.
CONNECT_TIMEOUT_SECONDS = 180
LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}


class CalendarStatus(Model):
    """Whether the calendar integration is usable for this account.

    Attributes:
        client_configured: The Google OAuth client file is installed on the server.
        connected: This account has a saved Google sign-in.
    """

    client_configured: bool
    connected: bool


def build_calendar_router(
    *,
    require_account: Callable[..., str],
    check_owner: Callable[[str, str], None],
    config: AppConfig,
    connect_calendar: Callable[..., object] | None = None,
) -> APIRouter:
    """Create the calendar status and connection routes.

    Args:
        require_account: FastAPI dependency returning the authenticated ID.
        check_owner: Raises 403 when the path account is not the caller.
        config: Application settings (where the Google files are). The token
            file is only checked for existence, never opened.
        connect_calendar: Runs the consent flow
            (``connect(config, student_id, timeout_seconds=...)``); defaults to
            the Google implementation. Tests pass a stand-in.

    Returns:
        A router to include in the FastAPI app.
    """
    router = APIRouter(prefix="/api/v1/students/{student_id}")
    connect = connect_calendar or connect_google_calendar
    flow_lock = threading.Lock()

    def status_for(student_id: str) -> CalendarStatus:
        return CalendarStatus(
            client_configured=(
                google_directory(config) / "client_secret.json"
            ).is_file(),
            connected=token_path(config, student_id).is_file(),
        )

    @router.get("/calendar", response_model=CalendarStatus)
    def calendar_status(
        student_id: str, user_id: str = Depends(require_account)
    ) -> CalendarStatus:
        """Say whether Google Calendar is set up and connected for this account.

        Raises:
            HTTPException: 403 when the path account is not the caller.
        """
        check_owner(student_id, user_id)
        status = status_for(student_id)
        logger.info(
            "Calendar status checked client_configured=%s connected=%s",
            status.client_configured,
            status.connected,
        )
        return status

    @router.post("/calendar/connect", response_model=CalendarStatus)
    async def connect_calendar_route(
        student_id: str, request: Request, user_id: str = Depends(require_account)
    ) -> CalendarStatus:
        """Open Google's consent page on this machine and save the sign-in.

        Raises:
            HTTPException: 403 for another account or a request from another
                machine, 409 when the OAuth client is missing or a flow is
                already running, 504 when consent is not completed in time,
                502 when Google's flow fails.
        """
        check_owner(student_id, user_id)
        client = request.client.host if request.client else ""
        if client not in LOOPBACK_HOSTS:
            raise HTTPException(
                403,
                "Connect the calendar from the computer that runs RepWise, or run "
                "the connect command there.",
            )
        if not status_for(student_id).client_configured:
            raise HTTPException(
                409, "Google Calendar is not set up on this RepWise installation."
            )
        if not flow_lock.acquire(blocking=False):
            raise HTTPException(
                409, "A calendar connection is already waiting for consent."
            )
        try:
            await run_in_threadpool(
                connect, config, student_id, timeout_seconds=CONNECT_TIMEOUT_SECONDS
            )
        except FileNotFoundError as error:
            raise HTTPException(
                409, "Google Calendar is not set up on this RepWise installation."
            ) from error
        except Exception as error:
            # The OAuth library raises WSGITimeoutError when nobody consents in time.
            if type(error).__name__ == "WSGITimeoutError":
                raise HTTPException(
                    504, "The Google consent page was not completed in time."
                ) from error
            logger.exception("Calendar connection failed")
            raise HTTPException(
                502, "Google could not complete the connection. Please try again."
            ) from error
        finally:
            flow_lock.release()
        logger.info("Calendar connected from the web app")
        return status_for(student_id)

    return router
