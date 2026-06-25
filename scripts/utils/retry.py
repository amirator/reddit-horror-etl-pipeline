"""
Shared retry utilities for all pipeline API calls.
Used by both the content processor and asset-generation wrappers.
"""

from __future__ import annotations

import logging
import random
import time
from functools import wraps
from typing import Any, Callable, Iterable, Optional, Type, TypeVar

import requests

logger = logging.getLogger(__name__)

T = TypeVar("T")

# HTTP status codes that are safe to retry (transient server/rate-limit errors).
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})

# Exception types commonly raised by HTTP clients and cloud SDKs.
RETRYABLE_EXCEPTIONS: tuple[Type[BaseException], ...] = (
    requests.exceptions.Timeout,
    requests.exceptions.ConnectionError,
    ConnectionError,
    TimeoutError,
)


def is_retryable_http_error(exc: BaseException) -> bool:
    """Return True if the exception looks like a transient HTTP failure."""
    if isinstance(exc, requests.exceptions.HTTPError) and exc.response is not None:
        return exc.response.status_code in RETRYABLE_STATUS_CODES
    return isinstance(exc, RETRYABLE_EXCEPTIONS)


def retry_with_backoff(
    *,
    max_attempts: int = 5,
    base_delay: float = 2.0,
    max_delay: float = 120.0,
    jitter: float = 0.25,
    retryable: Optional[Iterable[Type[BaseException]]] = None,
    on_retry: Optional[Callable[[int, BaseException, float], None]] = None,
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """
    Decorator: exponential backoff with jitter.

    delay = min(max_delay, base_delay * 2^(attempt-1)) * (1 ± jitter)
    """

    retryable_types = tuple(retryable) if retryable else RETRYABLE_EXCEPTIONS

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            last_exc: Optional[BaseException] = None

            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except BaseException as exc:
                    last_exc = exc
                    retryable_exc = isinstance(exc, retryable_types) or is_retryable_http_error(exc)

                    if not retryable_exc or attempt >= max_attempts:
                        logger.error(
                            "%s failed after %d attempt(s): %s",
                            func.__name__,
                            attempt,
                            exc,
                        )
                        raise

                    delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
                    delay *= 1.0 + random.uniform(-jitter, jitter)

                    if on_retry:
                        on_retry(attempt, exc, delay)
                    else:
                        logger.warning(
                            "%s attempt %d/%d failed (%s). Retrying in %.1fs…",
                            func.__name__,
                            attempt,
                            max_attempts,
                            exc,
                            delay,
                        )

                    time.sleep(delay)

            # Unreachable, but satisfies type checker.
            raise last_exc  # type: ignore[misc]

        return wrapper

    return decorator