"""Speed check: inference throughput and single-input latency against a budget."""

from __future__ import annotations

import platform
import time
from typing import Any

import numpy as np

from .._utils import no_test_rows, predict_failed, skip, to_numpy
from ..core import CheckResult, Status


def inference(**context: Any) -> CheckResult:
    """Measure inference throughput and single-input latency against a user-set budget.

    Runs ``predict`` on all of ``X_test`` a few times after a warmup and
    reports the median batch time, the throughput (samples per second), and
    the batch time per sample. It then times ``predict`` on a single input
    row, which is what a host code pays when it calls the surrogate one cell
    or one step at a time. Each timed call includes converting the output to
    numpy, so work a framework queues asynchronously (on a GPU, say) is
    finished inside the timing. The budget lives under ``metadata['speed']``:

    - ``min_throughput``: required samples per second on the full batch
      (FAIL if slower);
    - ``max_latency_s``: allowed seconds for one call on a single input
      (FAIL if slower);
    - ``warmup`` (default 1) and ``repeats`` (default 3) control the timing.

    With no budget set the check SKIPs and still reports the measured numbers
    in ``metrics``. Needs ``predict`` and a non-empty ``X_test``. Timing
    depends on the machine; the details name it.
    """
    name = "speed.inference"
    if no_test_rows(context):
        return skip(name, "no test rows")
    metadata = context.get("metadata") or {}
    cfg = metadata.get("speed") or {}
    predict = context.get("predict")
    x_test = context.get("X_test")
    if predict is None or x_test is None:
        return skip(name, "need predict and X_test")
    budget_set = cfg.get("min_throughput") is not None or cfg.get("max_latency_s") is not None

    def failed(summary: str) -> CheckResult:
        # Without a budget there is no verdict to give; the other checks report the failure.
        if not budget_set:
            return skip(name, f"no budget set, and the timing could not run: {summary}")
        return predict_failed(name, summary)

    # The shared call already failed: a timing of that call would mean nothing.
    if context.get("predict_error"):
        return failed(context["predict_error"])

    x = np.asarray(x_test)
    n = int(x.shape[0]) if x.ndim >= 1 else 0
    if n == 0:
        return skip(name, "X_test is empty")

    warmup = max(0, int(cfg.get("warmup", 1)))
    repeats = max(1, int(cfg.get("repeats", 3)))
    try:
        batch_t = _median_time(predict, x, warmup, repeats)
    except Exception as exc:
        return failed(f"predict failed while timed: {exc!r}")
    try:
        single_t = _median_time(predict, x[:1], warmup, repeats)
    except Exception as exc:
        return failed(f"predict failed on a single input: {exc!r}")

    throughput = n / batch_t if batch_t > 0 else float("inf")
    metrics = {
        "median_batch_seconds": batch_t,
        "throughput_samples_per_s": throughput,
        "batch_seconds_per_sample": batch_t / n,
        "latency_single_s": single_t,
        "n_samples": float(n),
    }
    details = (
        f"Timed on {platform.machine() or 'an unknown machine'}, "
        f"{platform.system() or 'unknown OS'}, Python {platform.python_version()}: "
        f"median of {repeats} call(s) after {warmup} warmup call(s), each on all "
        f"{n} rows and on one row."
    )

    min_throughput = cfg.get("min_throughput")
    max_latency = cfg.get("max_latency_s")
    if min_throughput is not None:
        metrics["min_throughput"] = float(min_throughput)
    if max_latency is not None:
        metrics["max_latency_s"] = float(max_latency)
    measured = f"{throughput:.3g} samples/s in batches of {n}, {single_t:.3g} s for one input"
    if min_throughput is None and max_latency is None:
        return CheckResult(
            name=name,
            status=Status.SKIP,
            summary=f"measured {measured}; no budget set (metadata['speed']) to evaluate against",
            metrics=metrics,
            details=details,
        )

    failures = []
    if min_throughput is not None and throughput < float(min_throughput):
        failures.append(
            f"throughput {throughput:.3g} < required {float(min_throughput):.3g} samples/s"
        )
    if max_latency is not None and single_t > float(max_latency):
        failures.append(
            f"single-input latency {single_t:.3g} s > budget {float(max_latency):.3g} s"
        )

    if failures:
        return CheckResult(
            name=name, status=Status.FAIL, summary="; ".join(failures), metrics=metrics,
            details=details,
            action=(
                "Batch more inputs per call, export to a compiled runtime, or revise "
                "the budget to what the host code needs."
            ),
        )
    return CheckResult(
        name=name,
        status=Status.PASS,
        summary=f"within budget: {measured}",
        metrics=metrics,
        details=details,
    )


inference.check_name = "speed.inference"
inference.assumes = (
    "Timings hold for this machine, this load, and these batch sizes only."
)


def _median_time(predict: Any, x: np.ndarray, warmup: int, repeats: int) -> float:
    """Median wall time of a converted ``predict(x)`` over ``repeats`` calls after ``warmup``."""
    for _ in range(warmup):
        _converted(predict(x), x.shape[0])
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        _converted(predict(x), x.shape[0])
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def _converted(out: Any, n_rows: int) -> None:
    """Convert an output to numpy, mean and std alike, and raise unless it is one row per input.

    The conversion is part of the timing, so work a framework queues is finished
    inside it; a call that returns nothing usable must not pass as a fast one.
    """
    if out is None:
        raise ValueError("predict returned None")
    parts = out if isinstance(out, tuple) and len(out) == 2 else (out,)
    mean = [to_numpy(part, copy=False) for part in parts][0]
    if mean.ndim == 0 and n_rows == 1:
        return  # a squeezed output for one input row is that row
    if mean.ndim == 0 or mean.shape[0] != n_rows:
        raise ValueError(f"predict returned shape {mean.shape} for {n_rows} input rows")
