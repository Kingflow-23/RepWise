"""Retries with backoff and a fallback model (course S10, "things will fail").

Two layers, both in code:

1. **Retry** a *transient* provider error (connection lost, HTTP 408/429/5xx)
   a few times with exponential backoff and jitter. A timeout is not retried:
   the call already used its whole time budget.
2. **Fall back** to a second model when the primary still fails for a
   provider reason (unreachable, timeout, model not installed, server error).
   A readable-but-wrong answer is *not* a provider failure and never triggers
   the fallback: correction prompts and replanning handle it.

Which model answered is not tracked here: the model calls record the model name
Ollama reports, so the metrics count fallback calls (see ``src.agents.metrics``).
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from typing import Any, TypeVar

from .errors import InvalidModelOutput, classify_provider_error

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: HTTP statuses worth another attempt after a short wait.
TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}


def is_transient(error: BaseException) -> bool:
    """Whether a provider error may go away if the same call is retried.

    Connection errors and HTTP 408/429/5xx are transient. Timeouts are not
    (the call already used its budget), and neither is a missing model.
    """
    try:
        import httpx

        if isinstance(error, httpx.TimeoutException):
            return False
        if isinstance(
            error, httpx.TransportError
        ):  # connection refused, reset, protocol error
            return True
    except ImportError:  # pragma: no cover - httpx ships with the ollama client
        pass
    if isinstance(error, TimeoutError):
        return False
    if isinstance(error, ConnectionError):
        return True
    status = getattr(error, "status_code", None)
    return isinstance(status, int) and status in TRANSIENT_STATUS


def should_fall_back(error: BaseException) -> bool:
    """Whether a second model may succeed where the first failed.

    Every provider failure qualifies (unreachable, timeout, model not
    installed, server error); an unusable answer from a working model does not.
    """
    if is_transient(error):
        return True
    failure = classify_provider_error(error, model="primary", timeout_seconds=0)
    return not isinstance(failure, InvalidModelOutput)


def call_with_retry(
    call: Callable[[], T],
    *,
    attempts: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 4.0,
    sleep: Callable[[float], None] = time.sleep,
    jitter: Callable[[], float] = random.random,
    label: str = "model call",
) -> T:
    """Run ``call``; retry transient errors with exponential backoff and jitter.

    The n-th wait is ``min(max_delay, base_delay * 2**n) * (0.5 + jitter())``,
    so concurrent clients don't retry in lockstep.

    Args:
        call: The call to make.
        attempts: Total attempts (at least 1).
        base_delay: First wait in seconds.
        max_delay: Longest wait in seconds.
        sleep: Waiting function (replaced in tests).
        jitter: Random number in [0, 1) (replaced in tests).
        label: Name for the logs.

    Returns:
        What ``call`` returned.

    Raises:
        Exception: The last error, or the first non-transient one.
    """
    attempts = max(1, attempts)
    for attempt in range(attempts):
        try:
            return call()
        except Exception as error:
            if attempt == attempts - 1 or not is_transient(error):
                raise
            delay = min(max_delay, base_delay * 2**attempt) * (0.5 + jitter())
            logger.warning(
                "%s failed with a transient error, retrying attempt=%s/%s wait_s=%.2f error_type=%s",
                label,
                attempt + 2,
                attempts,
                delay,
                type(error).__name__,
            )
            sleep(delay)
    raise RuntimeError("unreachable")  # pragma: no cover


def with_fallback(
    primary: Callable[[], T],
    fallback: Callable[[], T] | None,
    *,
    attempts: int = 3,
    label: str = "model call",
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[T, bool]:
    """Call ``primary`` (with retries), then ``fallback`` if it still fails.

    Returns:
        ``(result, used_fallback)``.

    Raises:
        Exception: The primary's error when there is no fallback or the error
            is not a provider failure; otherwise the fallback's error.
    """
    try:
        return (
            call_with_retry(primary, attempts=attempts, label=label, sleep=sleep),
            False,
        )
    except Exception as error:
        if fallback is None or not should_fall_back(error):
            raise
        logger.warning(
            "%s failed on the primary model, using the fallback error_type=%s",
            label,
            type(error).__name__,
        )
    return (
        call_with_retry(
            fallback, attempts=attempts, label=f"{label} (fallback)", sleep=sleep
        ),
        True,
    )


class ResilientRunnable:
    """A LangChain runnable with retries and an optional fallback runnable."""

    def __init__(
        self,
        primary: Any,
        fallback: Any | None,
        attempts: int,
        label: str,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.primary = primary
        self.fallback = fallback
        self.attempts = attempts
        self.label = label
        self._sleep = sleep

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        """Invoke the primary runnable, with retries, then the fallback."""
        result, _ = with_fallback(
            lambda: self.primary.invoke(input, config, **kwargs),
            (
                (lambda: self.fallback.invoke(input, config, **kwargs))
                if self.fallback is not None
                else None
            ),
            attempts=self.attempts,
            label=self.label,
            sleep=self._sleep,
        )
        return result


class ResilientChatModel:
    """A chat model wrapper the agents use like ``ChatOllama``.

    It offers the three methods the orchestrator and specialists call:
    ``bind_tools``, ``with_structured_output`` and ``invoke``. Each one runs
    on the primary model with retries and switches to the fallback model when
    the primary fails for a provider reason.

    Attributes:
        primary: The configured agent model.
        fallback: The second model, or ``None``.
        model: The primary model's name.
        fallback_model: The fallback model's name, or ``None``.
    """

    def __init__(
        self,
        primary: Any,
        fallback: Any | None = None,
        attempts: int = 3,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.primary = primary
        self.fallback = fallback
        self.attempts = attempts
        self._sleep = sleep
        self.model = getattr(primary, "model", None)
        self.fallback_model = (
            getattr(fallback, "model", None) if fallback is not None else None
        )

    def _wrap(
        self, method: str, label: str, *args: Any, **kwargs: Any
    ) -> ResilientRunnable:
        primary = getattr(self.primary, method)(*args, **kwargs)
        fallback = (
            getattr(self.fallback, method)(*args, **kwargs)
            if self.fallback is not None
            else None
        )
        return ResilientRunnable(primary, fallback, self.attempts, label, self._sleep)

    def bind_tools(self, tools: Any, **kwargs: Any) -> ResilientRunnable:
        """Bind tools on both models."""
        return self._wrap("bind_tools", "agent tool call", tools, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> ResilientRunnable:
        """Ask both models for the same structured output."""
        return self._wrap(
            "with_structured_output", "agent structured call", schema, **kwargs
        )

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        """Plain chat call (the final answer)."""
        return ResilientRunnable(
            self.primary, self.fallback, self.attempts, "agent answer", self._sleep
        ).invoke(input, config, **kwargs)
