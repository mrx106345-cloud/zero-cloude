"""Retry policies, exponential backoff, and circuit breaker for resilient operations.

All three products can import this from tools.resilience.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from functools import wraps
from typing import Any, Callable, Optional, TypeVar

from tools.logging_config import get_logger

logger = get_logger(__name__)

T = TypeVar("T")


class CircuitState(Enum):
    CLOSED = "closed"      # Normal operation, calls go through
    OPEN = "open"          # Failing, calls fail fast
    HALF_OPEN = "half_open"  # Testing if service recovered


@dataclass
class CircuitBreaker:
    """Circuit breaker that trips after repeated failures.

    Thread-safe. When OPEN, calls fail immediately with CircuitOpenError.
    After timeout, enters HALF_OPEN to test recovery.
    """
    failure_threshold: int = 5
    recovery_timeout: float = 30.0  # seconds
    expected_exception: tuple[type[Exception], ...] = (Exception,)

    _state: CircuitState = field(default=CircuitState.CLOSED, init=False)
    _failure_count: int = field(default=0, init=False)
    _last_failure_time: float = field(default=0.0, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    @property
    def state(self) -> CircuitState:
        with self._lock:
            if self._state == CircuitState.OPEN:
                if time.time() - self._last_failure_time >= self.recovery_timeout:
                    self._state = CircuitState.HALF_OPEN
                    logger.warning("circuit_breaker_half_open", extra={"breaker": id(self)})
            return self._state

    def record_success(self) -> None:
        with self._lock:
            if self._state == CircuitState.HALF_OPEN:
                self._state = CircuitState.CLOSED
                self._failure_count = 0
                logger.info("circuit_breaker_closed", extra={"breaker": id(self)})
            elif self._state == CircuitState.CLOSED:
                self._failure_count = 0

    def record_failure(self) -> None:
        with self._lock:
            self._failure_count += 1
            self._last_failure_time = time.time()
            if self._failure_count >= self.failure_threshold:
                self._state = CircuitState.OPEN
                logger.error("circuit_breaker_opened", extra={
                    "breaker": id(self), "failures": self._failure_count
                })

    def call(self, func: Callable[..., T], *args, **kwargs) -> T:
        """Execute func with circuit breaker protection."""
        if self.state == CircuitState.OPEN:
            raise CircuitOpenError("circuit breaker is OPEN")
        try:
            result = func(*args, **kwargs)
            self.record_success()
            return result
        except self.expected_exception as e:
            self.record_failure()
            raise


class CircuitOpenError(Exception):
    """Raised when circuit breaker is OPEN and call is rejected."""
    pass


@dataclass
class RetryPolicy:
    """Configurable retry with exponential backoff and jitter.

    Args:
        max_attempts: Total attempts (1 = no retry).
        base_delay: Initial delay in seconds.
        max_delay: Cap on delay.
        exponential_base: Multiplier per attempt.
        jitter: Random fraction of delay to add/subtract (0.0-1.0).
        retry_exceptions: Exception types to retry.
        should_retry: Optional callable(exc) -> bool for custom logic.
    """
    max_attempts: int = 3
    base_delay: float = 1.0
    max_delay: float = 30.0
    exponential_base: float = 2.0
    jitter: float = 0.2
    retry_exceptions: tuple[type[Exception], ...] = (Exception,)
    should_retry: Optional[Callable[[Exception], bool]] = None

    def execute(self, func: Callable[..., T], *args, **kwargs) -> T:
        attempt = 0
        while True:
            attempt += 1
            try:
                return func(*args, **kwargs)
            except self.retry_exceptions as exc:
                if attempt >= self.max_attempts:
                    logger.error("retry_exhausted", extra={
                        "attempts": attempt, "error": str(exc)
                    })
                    raise
                if self.should_retry and not self.should_retry(exc):
                    raise
                delay = min(
                    self.base_delay * (self.exponential_base ** (attempt - 1)),
                    self.max_delay
                )
                # Add jitter
                jitter_range = delay * self.jitter
                delay += random.uniform(-jitter_range, jitter_range)
                delay = max(0, delay)
                logger.warning("retry_attempt", extra={
                    "attempt": attempt, "max_attempts": self.max_attempts,
                    "delay_ms": round(delay * 1000), "error": str(exc)
                })
                time.sleep(delay)


# Pre-configured policies for common scenarios
MODEL_LOAD_RETRY = RetryPolicy(
    max_attempts=3,
    base_delay=2.0,
    max_delay=10.0,
    exponential_base=2.0,
    jitter=0.1,
    retry_exceptions=(RuntimeError, OSError, ImportError),
)

GPU_OOM_RETRY = RetryPolicy(
    max_attempts=2,
    base_delay=5.0,
    max_delay=15.0,
    exponential_base=2.0,
    jitter=0.0,
    retry_exceptions=(RuntimeError,),  # llama.cpp OOM raises RuntimeError
    should_retry=lambda e: "out of memory" in str(e).lower() or "oom" in str(e).lower(),
)

DOWNLOAD_RETRY = RetryPolicy(
    max_attempts=3,
    base_delay=3.0,
    max_delay=30.0,
    exponential_base=2.0,
    jitter=0.3,
    retry_exceptions=(ConnectionError, TimeoutError, OSError),
)


# Decorator form
def with_retry(policy: RetryPolicy):
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            return policy.execute(func, *args, **kwargs)
        return wrapper
    return decorator


def with_circuit_breaker(breaker: CircuitBreaker):
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            return breaker.call(func, *args, **kwargs)
        return wrapper
    return decorator