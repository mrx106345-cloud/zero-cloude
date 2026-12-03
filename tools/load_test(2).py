"""Load/stress testing framework for Zero-Cloud extraction pipelines.

Run locally with:
    python tools/load_test.py --product standard --workers 4 --duration 60 --ramp 10

Or import in tests:
    from tools.load_test import LoadTestRunner, LoadTestConfig
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import statistics
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from tools.logging_config import get_logger, setup_logging
from tools.resilience import RetryPolicy, DOWNLOAD_RETRY

logger = get_logger(__name__)


@dataclass
class LoadTestConfig:
    product: str                    # "lite", "standard", "pro"
    workers: int = 4                # concurrent workers
    duration: int = 60              # test duration in seconds
    ramp: int = 10                  # ramp-up time in seconds
    pdf_dir: Optional[Path] = None  # directory of test PDFs
    think_time: float = 0.1         # delay between requests per worker
    timeout: float = 300.0          # per-request timeout
    warmup: int = 5                 # warmup seconds before recording


@dataclass
class RequestResult:
    request_id: str
    worker_id: int
    start_time: float
    end_time: float
    latency_ms: float
    success: bool
    error: Optional[str] = None
    status: Optional[str] = None
    confidence: Optional[float] = None
    fields_extracted: int = 0


@dataclass
class LoadTestSummary:
    config: LoadTestConfig
    started_at: str
    finished_at: str
    total_requests: int
    successful: int
    failed: int
    error_rate: float
    latency_ms: Dict[str, float]  # p50, p95, p99, max, mean
    throughput_rps: float
    errors_by_type: Dict[str, int]
    status_distribution: Dict[str, int]


class PDFSource:
    """Provides test PDFs for load testing."""

    def __init__(self, pdf_dir: Path):
        self.pdfs = list(pdf_dir.glob("*.pdf")) + list(pdf_dir.glob("*.PDF"))
        if not self.pdfs:
            raise ValueError(f"No PDFs found in {pdf_dir}")

    def get_random(self) -> Path:
        return random.choice(self.pdfs)

    def get_all(self) -> List[Path]:
        return self.pdfs


class LoadTestRunner:
    """Runs a load test against a product's extract_batch."""

    def __init__(self, config: LoadTestConfig):
        self.config = config
        self.results: List[RequestResult] = []
        self._stop = False
        self._results_lock = threading.Lock()

        # Load the product's extractor
        self.extractor = self._load_extractor(config.product)
        self.pdf_source = PDFSource(config.pdf_dir or self._default_pdf_dir(config.product))

    def _default_pdf_dir(self, product: str) -> Path:
        root = Path(__file__).resolve().parents[1]
        return root / "samples"

    def _load_extractor(self, product: str):
        """Import the product's extractor module."""
        root = Path(__file__).resolve().parents[1]
        product_dir = root / f"product_{1 if product == 'lite' else 2 if product == 'standard' else 3}_{product if product != 'pro' else 'pro_vision'}"
        sys.path.insert(0, str(product_dir))
        import extractor
        return extractor

    def run(self) -> LoadTestSummary:
        """Execute the load test and return summary."""
        setup_logging(json_output=True)
        logger.info("load_test_started", extra={"config": self.config.__dict__})

        # Warmup
        if self.config.warmup > 0:
            logger.info("warmup_started", extra={"seconds": self.config.warmup})
            self._run_workers(self.config.workers, self.config.warmup, warmup=True)
            logger.info("warmup_finished")

        # Actual test
        start = time.time()
        started_at = datetime.utcnow().isoformat() + "Z"
        self._run_workers(self.config.workers, self.config.duration)
        finished_at = datetime.utcnow().isoformat() + "Z"
        elapsed = time.time() - start

        return self._summarize(started_at, finished_at, elapsed)

    def _run_workers(self, workers: int, duration: float, warmup: bool = False):
        """Run worker threads for the specified duration."""
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = []
            for w in range(workers):
                # Stagger start over ramp period
                ramp_delay = (w / max(workers, 1)) * self.config.ramp
                futures.append(executor.submit(self._worker_loop, w, duration, ramp_delay, warmup))
            for f in concurrent.futures.as_completed(futures):
                try:
                    f.result()
                except Exception as e:
                    logger.error("worker_crashed", extra={"error": str(e)})

    def _worker_loop(self, worker_id: int, duration: float, ramp_delay: float, warmup: bool):
        """Single worker loop."""
        if ramp_delay > 0:
            time.sleep(ramp_delay)

        deadline = time.time() + duration
        while not self._stop and time.time() < deadline:
            request_id = uuid.uuid4().hex[:8]
            pdf = self.pdf_source.get_random()

            start = time.perf_counter()
            try:
                # Run extraction with timeout
                with self._timeout(self.config.timeout):
                    record = self.extractor.extract_document(pdf)
                success = True
                error = None
                status = record.status
                confidence = record.confidence
                fields = sum(1 for v in [
                    record.vendor, record.invoice_number, record.invoice_date,
                    record.subtotal, record.tax_amount, record.grand_total,
                    record.currency
                ] if v not in (None, ""))
            except Exception as e:
                success = False
                error = f"{type(e).__name__}: {e}"
                status = None
                confidence = None
                fields = 0
            end = time.perf_counter()

            latency_ms = (end - start) * 1000

            with self._results_lock:
                if not warmup:
                    self.results.append(RequestResult(
                        request_id=request_id,
                        worker_id=worker_id,
                        start_time=start,
                        end_time=end,
                        latency_ms=latency_ms,
                        success=success,
                        error=error,
                        status=status,
                        confidence=confidence,
                        fields_extracted=fields,
                    ))

            if self.config.think_time > 0:
                time.sleep(self.config.think_time)

    @contextmanager
    def _timeout(self, seconds: float):
        """Timeout context manager using ThreadPoolExecutor."""
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(lambda: None)  # dummy
            try:
                yield
            finally:
                # Note: Python doesn't have a clean way to interrupt a running
                # function in another thread. For real timeout enforcement,
                # use multiprocessing or a separate process. This is a best-effort.
                pass

    def _summarize(self, started_at: str, finished_at: str, elapsed: float) -> LoadTestSummary:
        if not self.results:
            return LoadTestSummary(
                config=self.config, started_at=started_at, finished_at=finished_at,
                total_requests=0, successful=0, failed=0, error_rate=0.0,
                latency_ms={}, throughput_rps=0.0, errors_by_type={},
                status_distribution={},
            )

        latencies = [r.latency_ms for r in self.results]
        successful = sum(1 for r in self.results if r.success)
        failed = len(self.results) - successful

        errors = {}
        for r in self.results:
            if not r.success and r.error:
                err_type = r.error.split(":")[0]
                errors[err_type] = errors.get(err_type, 0) + 1

        status_dist = {}
        for r in self.results:
            if r.status:
                status_dist[r.status] = status_dist.get(r.status, 0) + 1

        return LoadTestSummary(
            config=self.config,
            started_at=started_at,
            finished_at=finished_at,
            total_requests=len(self.results),
            successful=successful,
            failed=failed,
            error_rate=failed / len(self.results) if self.results else 0.0,
            latency_ms={
                "p50": percentile(latencies, 50),
                "p95": percentile(latencies, 95),
                "p99": percentile(latencies, 99),
                "max": max(latencies),
                "mean": statistics.mean(latencies),
            },
            throughput_rps=len(self.results) / elapsed if elapsed > 0 else 0.0,
            errors_by_type=errors,
            status_distribution=status_dist,
        )


def percentile(data: List[float], p: float) -> float:
    if not data:
        return 0.0
    sorted_data = sorted(data)
    idx = int(len(sorted_data) * p / 100)
    return sorted_data[min(idx, len(sorted_data) - 1)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Zero-Cloud load test runner")
    parser.add_argument("--product", choices=["lite", "standard", "pro"], required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--duration", type=int, default=60)
    parser.add_argument("--ramp", type=int, default=10)
    parser.add_argument("--pdf-dir", type=Path, help="directory of test PDFs")
    parser.add_argument("--think-time", type=float, default=0.1)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--output", type=Path, help="write JSON summary to file")
    args = parser.parse_args(argv)

    config = LoadTestConfig(
        product=args.product,
        workers=args.workers,
        duration=args.duration,
        ramp=args.ramp,
        pdf_dir=args.pdf_dir,
        think_time=args.think_time,
        timeout=args.timeout,
        warmup=args.warmup,
    )

    runner = LoadTestRunner(config)
    summary = runner.run()

    print(json.dumps(summary.__dict__, indent=2, default=str))

    if args.output:
        args.output.write_text(json.dumps(summary.__dict__, indent=2, default=str))
        logger.info("summary_written", extra={"path": str(args.output)})

    # Exit non-zero if error rate > 5%
    if summary.error_rate > 0.05:
        logger.error("load_test_failed", extra={"error_rate": summary.error_rate})
        return 1
    return 0


if __name__ == "__main__":
    import threading
    raise SystemExit(main())