"""Read-only calendar status for the web app.

Connecting a Google Calendar stays a local, one-time command
(``python -m scripts.connect_google_calendar connect "Name"``): the OAuth flow
opens Google's consent page on the machine that runs RepWise. This route only
says whether that was done, so the web app can explain the next step. It never
returns a token, a file path or anything read from the token file.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from fastapi import APIRouter, Depends

from config.config import AppConfig
from src.integrations.google_calendar import google_directory, token_path
from src.schemas.models import Model

logger = logging.getLogger(__name__)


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
) -> APIRouter:
    """Create the calendar status route.

    Args:
        require_account: FastAPI dependency returning the authenticated ID.
        check_owner: Raises 403 when the path account is not the caller.
        config: Application settings (where the Google files are). The token
            file is only checked for existence, never opened.

    Returns:
        A router to include in the FastAPI app.
    """
    router = APIRouter(prefix="/api/v1/students/{student_id}")

    @router.get("/calendar", response_model=CalendarStatus)
    def calendar_status(
        student_id: str, user_id: str = Depends(require_account)
    ) -> CalendarStatus:
        """Say whether Google Calendar is set up and connected for this account.

        Raises:
            HTTPException: 403 when the path account is not the caller.
        """
        check_owner(student_id, user_id)
        status = CalendarStatus(
            client_configured=(google_directory(config) / "client_secret.json").is_file(),
            connected=token_path(config, student_id).is_file(),
        )
        logger.info(
            "Calendar status checked client_configured=%s connected=%s",
            status.client_configured,
            status.connected,
        )
        return status

    return router
