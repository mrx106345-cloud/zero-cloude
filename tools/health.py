"""Health checks and metrics collection for the Zero-Cloud suite.

Provides:
- HealthCheck: composable checks (model loaded, disk space, GPU, etc.)
- MetricsCollector: counters, histograms, gauges
- HealthReport: JSON-serializable status snapshot
"""

from __future__ import annotations

import os
import platform
import psutil
import shutil
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from tools.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class HealthCheckResult:
    name: str
    healthy: bool
    message: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")


class HealthCheck(ABC):
    """Base class for a health check."""

    @abstractmethod
    def run(self) -> HealthCheckResult:
        pass


class CompositeHealthCheck(HealthCheck):
    """Runs multiple checks and aggregates results."""

    def __init__(self, checks: List[HealthCheck]):
        self.checks = checks

    def run(self) -> HealthCheckResult:
        results = [c.run() for c in self.checks]
        healthy = all(r.healthy for r in results)
        return HealthCheckResult(
            name="composite",
            healthy=healthy,
            message="all checks passed" if healthy else "some checks failed",
            details={"checks": [r.__dict__ for r in results]},
        )


class ModelLoadedCheck(HealthCheck):
    """Check if the LLM model is loaded and responsive."""

    def __init__(self, model_status_fn: Callable[[], Dict[str, Any]]):
        self.model_status_fn = model_status_fn

    def run(self) -> HealthCheckResult:
        try:
            status = self.model_status_fn()
            ready = status.get("ready", False)
            return HealthCheckResult(
                name="model_loaded",
                healthy=ready,
                message="model ready" if ready else "model not ready",
                details=status,
            )
        except Exception as e:
            return HealthCheckResult(
                name="model_loaded",
                healthy=False,
                message=f"model status check failed: {e}",
                details={"error": str(e)},
            )


class DiskSpaceCheck(HealthCheck):
    """Check available disk space."""

    def __init__(self, path: Path, min_free_gb: float = 1.0):
        self.path = path
        self.min_free_gb = min_free_gb

    def run(self) -> HealthCheckResult:
        try:
            usage = shutil.disk_usage(self.path)
            free_gb = usage.free / (1024 ** 3)
            healthy = free_gb >= self.min_free_gb
            return HealthCheckResult(
                name="disk_space",
                healthy=healthy,
                message=f"{free_gb:.1f} GB free" if healthy else f"only {free_gb:.1f} GB free",
                details={"free_gb": round(free_gb, 2), "min_required_gb": self.min_free_gb},
            )
        except Exception as e:
            return HealthCheckResult(
                name="disk_space",
                healthy=False,
                message=f"disk check failed: {e}",
                details={"error": str(e)},
            )


class MemoryCheck(HealthCheck):
    """Check system memory availability."""

    def __init__(self, min_free_gb: float = 2.0):
        self.min_free_gb = min_free_gb

    def run(self) -> HealthCheckResult:
        try:
            mem = psutil.virtual_memory()
            free_gb = mem.available / (1024 ** 3)
            healthy = free_gb >= self.min_free_gb
            return HealthCheckResult(
                name="memory",
                healthy=healthy,
                message=f"{free_gb:.1f} GB available" if healthy else f"low memory: {free_gb:.1f} GB",
                details={"available_gb": round(free_gb, 2), "min_required_gb": self.min_free_gb,
                         "percent_used": mem.percent},
            )
        except Exception as e:
            return HealthCheckResult(
                name="memory",
                healthy=False,
                message=f"memory check failed: {e}",
                details={"error": str(e)},
            )


class GPUCheck(HealthCheck):
    """Check GPU availability (Vulkan/CUDA)."""

    def __init__(self, gpu_status_fn: Optional[Callable[[], Dict[str, Any]]] = None):
        self.gpu_status_fn = gpu_status_fn

    def run(self) -> HealthCheckResult:
        if self.gpu_status_fn:
            try:
                status = self.gpu_status_fn()
                return HealthCheckResult(
                    name="gpu",
                    healthy=True,
                    message="gpu available",
                    details=status,
                )
            except Exception as e:
                return HealthCheckResult(
                    name="gpu",
                    healthy=False,
                    message=f"gpu check failed: {e}",
                    details={"error": str(e)},
                )
        # Fallback: just report no GPU check configured
        return HealthCheckResult(
            name="gpu",
            healthy=True,
            message="no GPU check configured",
            details={},
        )


# ---------- Metrics ----------

@dataclass
class Counter:
    name: str
    value: int = 0
    labels: Dict[str, str] = field(default_factory=dict)

    def inc(self, amount: int = 1):
        self.value += amount


@dataclass
class Histogram:
    name: str
    buckets: List[float] = field(default_factory=lambda: [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0])
    counts: List[int] = field(default_factory=lambda: [0] * 8)
    sum: float = 0.0
    count: int = 0
    labels: Dict[str, str] = field(default_factory=dict)

    def observe(self, value: float):
        self.sum += value
        self.count += 1
        for i, bucket in enumerate(self.buckets):
            if value <= bucket:
                self.counts[i] += 1
                break
        else:
            self.counts[-1] += 1  # +Inf bucket


@dataclass
class Gauge:
    name: str
    value: float = 0.0
    labels: Dict[str, str] = field(default_factory=dict)

    def set(self, value: float):
        self.value = value


class MetricsCollector:
    """Thread-safe metrics registry."""

    def __init__(self):
        self._counters: Dict[str, Counter] = {}
        self._histograms: Dict[str, Histogram] = {}
        self._gauges: Dict[str, Gauge] = {}
        self._lock = threading.Lock()

    def counter(self, name: str, labels: Optional[Dict[str, str]] = None) -> Counter:
        key = name + "".join(f"{k}={v}" for k, v in sorted((labels or {}).items()))
        with self._lock:
            if key not in self._counters:
                self._counters[key] = Counter(name, labels=labels or {})
            return self._counters[key]

    def histogram(self, name: str, buckets: Optional[List[float]] = None,
                  labels: Optional[Dict[str, str]] = None) -> Histogram:
        key = name + "".join(f"{k}={v}" for k, v in sorted((labels or {}).items()))
        with self._lock:
            if key not in self._histograms:
                self._histograms[key] = Histogram(name, buckets=buckets or [], labels=labels or {})
            return self._histograms[key]

    def gauge(self, name: str, labels: Optional[Dict[str, str]] = None) -> Gauge:
        key = name + "".join(f"{k}={v}" for k, v in sorted((labels or {}).items()))
        with self._lock:
            if key not in self._gauges:
                self._gauges[key] = Gauge(name, labels=labels or {})
            return self._gauges[key]

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "counters": {k: {"name": c.name, "value": c.value, "labels": c.labels}
                             for k, c in self._counters.items()},
                "histograms": {k: {"name": h.name, "buckets": h.buckets, "counts": h.counts,
                                   "sum": h.sum, "count": h.count, "labels": h.labels}
                               for k, h in self._histograms.items()},
                "gauges": {k: {"name": g.name, "value": g.value, "labels": g.labels}
                           for k, g in self._gauges.items()},
            }


# Global metrics instance
metrics = MetricsCollector()


# Pre-defined metrics
extraction_duration = metrics.histogram("extraction_duration_seconds", 
                                         buckets=[0.5, 1, 2, 5, 10, 30, 60, 120, 300])
extraction_total = metrics.counter("extractions_total")
extraction_errors = metrics.counter("extraction_errors_total")
model_load_duration = metrics.histogram("model_load_duration_seconds",
                                         buckets=[1, 5, 10, 30, 60, 120])
model_load_errors = metrics.counter("model_load_errors_total")
active_extractions = metrics.gauge("active_extractions")
gpu_memory_used = metrics.gauge("gpu_memory_used_mb")
cpu_percent = metrics.gauge("cpu_percent")


class HealthReporter:
    """Runs health checks and emits a structured report."""

    def __init__(self, checks: List[HealthCheck]):
        self.checks = CompositeHealthCheck(checks)

    def report(self) -> Dict[str, Any]:
        result = self.checks.run()
        return {
            "status": "healthy" if result.healthy else "unhealthy",
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "checks": result.details.get("checks", [result.__dict__]),
            "metrics": metrics.snapshot(),
            "system": {
                "platform": platform.platform(),
                "python": sys.version.split()[0],
                "pid": os.getpid(),
            },
        }


def build_standard_health_reporter(
    model_status_fn: Callable[[], Dict[str, Any]],
    data_dir: Path,
    min_disk_gb: float = 1.0,
    min_mem_gb: float = 2.0,
    gpu_status_fn: Optional[Callable[[], Dict[str, Any]]] = None,
) -> HealthReporter:
    """Build a HealthReporter with standard checks for a Zero-Cloud product."""
    checks = [
        ModelLoadedCheck(model_status_fn),
        DiskSpaceCheck(data_dir, min_free_gb=min_disk_gb),
        MemoryCheck(min_free_gb=min_mem_gb),
        GPUCheck(gpu_status_fn),
    ]
    return HealthReporter(checks)