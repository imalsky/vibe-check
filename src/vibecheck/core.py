"""Core types (``Status``, ``CheckResult``, ``Report``) and the ``check`` entry point."""

from __future__ import annotations

import base64
import datetime
import html
import io
import json
import math
import platform
import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class Status(Enum):
    """Outcome of one check.

    ``SKIP`` (inputs missing) and ``ERROR`` (the check raised) are distinct from ``PASS``.
    """

    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"
    SKIP = "skip"
    ERROR = "error"

    @property
    def rank(self) -> int:
        """Severity order used to aggregate statuses (higher is worse). SKIP ranks below PASS."""
        return _RANK[self.value]


_RANK = {"skip": 0, "pass": 1, "warn": 2, "fail": 3, "error": 4}


@dataclass
class CheckResult:
    """The result of one diagnostic. See ``docs/VALIDATION_CONTRACT.md``."""

    name: str
    status: Status
    summary: str
    metrics: dict[str, float] = field(default_factory=dict)
    details: str = ""
    figures: list[Any] = field(default_factory=list)
    action: str = ""  # one sentence on what to do about a WARN or FAIL
    assumes: str = ""  # one sentence on what the check takes for granted

    def __str__(self) -> str:
        line = f"{self.name}: {self.status.value.upper()} - {self.summary}"
        return f"{line}\n    next: {self.action}" if self.action else line


@dataclass
class Report:
    """Aggregates :class:`CheckResult` objects and renders them.

    ``run`` holds provenance recorded by :func:`check` (package, numpy, and
    Python versions, the platform, timestamp, split sizes, shapes); it is
    empty for a report built by hand.
    """

    results: list[CheckResult] = field(default_factory=list)
    run: dict[str, Any] = field(default_factory=dict)

    def add(self, result: CheckResult) -> None:
        self.results.append(result)

    def _run_line(self) -> str:
        """One line of provenance from ``run``, or empty."""
        run = self.run
        if not run:
            return ""
        parts = [f"vibecheck {run.get('vibecheck', '?')}", f"numpy {run.get('numpy', '?')}"]
        if run.get("python"):
            parts.append(f"Python {run['python']}")
        if run.get("platform"):
            parts.append(str(run["platform"]))
        if run.get("timestamp"):
            parts.append(str(run["timestamp"])[:10])
        if run.get("splits"):
            parts.append("rows: " + ", ".join(f"{k} {v}" for k, v in run["splits"].items()))
        shapes = [
            f"{label} {tuple(run[key])}"
            for label, key in (("input", "input_shape"), ("output", "output_shape"))
            if run.get(key) is not None
        ]
        if shapes:
            parts.append(", ".join(shapes))
        if run.get("y_pred_supplied"):
            parts.append("from saved predictions")
        return "; ".join(parts)

    def to_json(self, path: str | None = None) -> str:
        """Render the report as JSON and return it, writing ``path`` if given.

        Figures are dropped and non-finite metrics become null.
        """
        data = {
            "overall": self.summary().value,
            "counts": self.counts(),
            "run": self.run,
            "checks": [
                {
                    "name": r.name,
                    "status": r.status.value,
                    "summary": r.summary,
                    "action": r.action,
                    "assumes": r.assumes,
                    "metrics": {k: _json_number(v) for k, v in r.metrics.items()},
                    "details": r.details,
                }
                for r in self.results
            ],
        }
        text = json.dumps(data, indent=2)
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        return text

    def summary(self) -> Status:
        """Worst status across all checks. An empty report returns ``SKIP``."""
        if not self.results:
            return Status.SKIP
        return max((r.status for r in self.results), key=lambda s: s.rank)

    def counts(self) -> dict[str, int]:
        """Number of checks with each status, in severity order, e.g. ``{"pass": 5, ...}``."""
        return {
            status.value: sum(r.status is status for r in self.results)
            for status in sorted(Status, key=lambda s: s.rank)
        }

    def _overall_note(self) -> str:
        """How many checks ran, for the overall line: SKIP results do not count as passes."""
        if not self.results:
            return ""
        skipped = self.counts()["skip"]
        ran = len(self.results) - skipped
        return f"{ran} of {len(self.results)} checks ran" + (
            f", {skipped} skipped" if skipped else ""
        )

    @property
    def failed(self) -> bool:
        """True when any check is FAIL or ERROR. SKIP is not a pass; test for it separately."""
        return self.summary().rank >= Status.FAIL.rank

    def __str__(self) -> str:
        note = f" ({self._overall_note()})" if self.results else ""
        lines = [f"vibe-check: {self.summary().value.upper()}{note}"]
        lines.extend(f"  {r}" for r in self.results)
        return "\n".join(lines)

    def _worst_first(self) -> list[CheckResult]:
        return sorted(self.results, key=lambda r: r.status.rank, reverse=True)

    def to_markdown(self, path: str | None = None, *, title: str = "vibe-check report") -> str:
        """Render the report as markdown and return it, writing ``path`` if given.

        Figures are only rendered by :meth:`to_html`; here a check with figures
        gets a pointer line. Sections come worst first, like the overview table.
        """
        overall = f"Overall: **{self.summary().value.upper()}**"
        if self.results:
            overall += f" ({self._overall_note()})"
        lines = [f"# {_oneline(title)}", "", overall, ""]
        if self._run_line():
            lines += [self._run_line(), ""]
        if not self.results:
            lines.append("No checks were run.")
            lines.append("")
        else:
            lines.append("| check | status | summary |")
            lines.append("| --- | --- | --- |")
            for r in self._worst_first():
                lines.append(
                    f"| {_oneline(r.name)} | {r.status.value.upper()} | {_oneline(r.summary)} |"
                )
            lines.append("")
        for r in self._worst_first():
            lines.append(f"## {_oneline(r.name)} - {r.status.value.upper()}")
            lines.append(_oneline(r.summary))
            if r.action:
                lines.append("")
                lines.append(f"Next: {_oneline(r.action)}")
            if r.assumes:
                lines.append("")
                lines.append(f"Assumes: {_oneline(r.assumes)}")
            if r.metrics:
                lines.append("")
                for k, v in r.metrics.items():
                    lines.append(f"- `{k}`: {_format_metric(v)}")
            if r.details:
                lines.append("")
                lines.append(r.details)
            if r.figures:
                lines.append("")
                n = len(r.figures)
                lines.append(f"({n} figure{'s' if n != 1 else ''} attached; see the HTML report)")
            lines.append("")
        text = "\n".join(lines)
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        return text

    def to_html(self, path: str | None = None, *, title: str = "vibe-check report") -> str:
        """Render the report as one self-contained HTML document, writing ``path`` if given.

        Figures are embedded as base64 PNG. Any object with a ``savefig(buffer, format=...)``
        method works, so matplotlib is not imported here.
        """
        overall = self.summary().value
        safe_title = html.escape(_oneline(title))
        parts = [
            "<!doctype html>",
            '<html lang="en">',
            "<head>",
            '<meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            f"<title>{safe_title}</title>",
            "<style>",
            ":root{color-scheme:light;}",
            "body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;"
            "max-width:900px;margin:2rem auto;padding:0 1rem;line-height:1.5;"
            "background:#ffffff;color:#1f2328;}",
            "h1{font-size:1.6rem;}",
            ".status{display:inline-block;font-weight:600;text-transform:uppercase;"
            "font-size:0.78em;padding:0.1em 0.6em;border-radius:2em;vertical-align:middle;}",
            _status_css(),
            "table.overview{border-collapse:collapse;width:100%;margin:1rem 0;}",
            "table.overview th,table.overview td{border:1px solid #d0d7de;"
            "padding:0.35rem 0.6rem;text-align:left;font-size:0.95em;}",
            "table.overview th{background:#f6f8fa;}",
            "table.overview a{color:inherit;text-decoration:none;}",
            "table.overview a:hover{text-decoration:underline;}",
            ".check{border:1px solid #d0d7de;border-radius:6px;"
            "padding:0.5rem 1rem;margin:1rem 0;}",
            ".check h2{font-size:1.15rem;margin:0.4rem 0 0.6rem;}",
            ".metrics{font-family:ui-monospace,monospace;font-size:0.9em;"
            "overflow-wrap:anywhere;}",
            ".details{white-space:pre-line;}",
            ".run{color:#57606a;font-size:0.9em;}",
            ".action{font-weight:600;}",
            ".assumes{color:#57606a;}",
            "img{max-width:100%;height:auto;}",
            "</style>",
            "</head>",
            "<body>",
            f"<h1>{safe_title}</h1>",
            f'<p>Overall: <span class="status st-{html.escape(overall)}">'
            f"{html.escape(overall.upper())}</span>"
            + (f" ({html.escape(self._overall_note())})" if self.results else "")
            + "</p>",
        ]
        if self._run_line():
            parts.append(f'<p class="run">{html.escape(self._run_line())}</p>')

        if not self.results:
            parts.append("<p>No checks were run.</p>")
        else:
            parts.append('<table class="overview">')
            parts.append("<tr><th>check</th><th>status</th><th>summary</th></tr>")
            for r in self._worst_first():
                status = html.escape(r.status.value)
                parts.append(
                    f'<tr><td><a href="#{_anchor(r.name)}">{html.escape(r.name)}</a></td>'
                    f'<td><span class="status st-{status}">{status.upper()}</span></td>'
                    f"<td>{html.escape(_oneline(r.summary))}</td></tr>"
                )
            parts.append("</table>")

        for r in self._worst_first():
            status = html.escape(r.status.value)
            parts.append(f'<section class="check" id="{_anchor(r.name)}">')
            parts.append(
                f"<h2>{html.escape(r.name)} "
                f'<span class="status st-{status}">{status.upper()}</span></h2>'
            )
            parts.append(f"<p>{html.escape(r.summary)}</p>")
            if r.action:
                parts.append(f'<p class="action">Next: {html.escape(r.action)}</p>')
            if r.assumes:
                parts.append(f'<p class="assumes">Assumes: {html.escape(r.assumes)}</p>')
            if r.metrics:
                parts.append('<ul class="metrics">')
                for k, v in r.metrics.items():
                    parts.append(f"<li>{html.escape(str(k))}: {_format_metric(v)}</li>")
                parts.append("</ul>")
            if r.details:
                parts.append(f'<p class="details">{html.escape(r.details)}</p>')
            for fig in r.figures:
                encoded = _encode_figure(fig)
                if encoded is None:
                    parts.append("<p><em>(figure could not be rendered)</em></p>")
                else:
                    parts.append(
                        f'<img alt="figure for {html.escape(r.name)}" '
                        f'src="data:image/png;base64,{encoded}">'
                    )
            parts.append("</section>")

        parts.append("</body>")
        parts.append("</html>")
        text = "\n".join(parts)
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        return text


# Status value -> (text color, badge background) for the HTML renderer.
_STATUS_COLORS = {
    "pass": ("#1a7f37", "#dafbe1"),
    "warn": ("#9a6700", "#fff8c5"),
    "fail": ("#cf222e", "#ffebe9"),
    "skip": ("#57606a", "#f6f8fa"),
    "error": ("#8250df", "#fbefff"),
}


def _status_css() -> str:
    return "".join(
        f".st-{name}{{color:{fg};background:{bg};}}"
        for name, (fg, bg) in _STATUS_COLORS.items()
    )


def _anchor(name: str) -> str:
    return "check-" + "".join(c if c.isalnum() else "-" for c in name.lower())


def _oneline(text: str) -> str:
    """Collapse whitespace runs and newlines into single spaces."""
    return " ".join(str(text).split())


def _json_number(value: Any) -> Any:
    """A metric as a JSON value: finite numbers as they are, non-finite as None, else text."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return _oneline(value)
    return value if math.isfinite(v) else None


def _format_metric(value: Any) -> str:
    """Format a metric for display: integers without '.0', floats to 4 significant digits."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return _oneline(value)
    if math.isfinite(v) and v == int(v) and abs(v) < 1e15:
        return str(int(v))
    return f"{v:.4g}"


def _encode_figure(fig: Any) -> str | None:
    """Encode a figure as a base64 PNG string, or return None if it has no ``savefig`` or fails."""
    savefig = getattr(fig, "savefig", None)
    if savefig is None:
        return None
    try:
        buffer = io.BytesIO()
        savefig(buffer, format="png", bbox_inches="tight")
        return base64.b64encode(buffer.getvalue()).decode("ascii")
    except Exception:
        return None


# Checks the orchestrator runs, populated at import time by _register_default_checks().
# Each is a function with two attributes: ``check_name``, its stable identifier, and
# ``assumes``, one sentence the report shows under every result that ran.
_REGISTERED_CHECKS: list[Callable[..., CheckResult]] = []


# Metadata keys the checks read, and the keys inside each dict-valued one (None for an
# array, list, callable, or flag). Keep in sync with docs/VALIDATION_CONTRACT.md.
_METADATA_KEYS: dict[str, set[str] | None] = {
    "normalization": {"mean", "std", "rtol"},
    "target_normalization": {"mean", "std", "rtol"},
    "split_overlap": {"atol", "max_rows"},
    "coverage": {"warn_frac", "fail_frac", "margin", "max_rows"},
    "drift": {"warn_ks", "fail_ks"},
    "error": {"max_rmse", "warn_skill"},
    "error_field": {
        "warn_pct", "fail_pct", "warn_high_band", "min_band_share", "max_rmse", "is_field"
    },
    "error_by_input": {"n_bins", "warn_ratio", "fail_ratio"},
    "predicted_std": None,
    "calibration": {"warn_tol", "fail_tol"},
    "constraints": None,
    "constraints_config": {"fail_frac"},
    "exported_predict": None,
    "export": {"atol", "rtol", "warn_frac"},
    "determinism": {"atol", "rtol", "warn_frac"},
    "speed": {"min_throughput", "max_latency_s", "warmup", "repeats"},
    "make_figures": None,
    "feature_names": None,
    "output_names": None,
}


# Scaler statistics are data, not settings: the normalization check reports bad ones.
_NOT_SETTINGS = {"mean", "std"}
_CONSTRAINT_NUMBERS = ("tol", "low", "high", "value")


def _refuse_nan_settings(metadata: dict[str, Any]) -> None:
    """Raise ValueError for a NaN threshold: NaN compares False, so it would pass anything."""
    settings = [
        (f"metadata[{key!r}][{sub!r}]", value)
        for key, known in _METADATA_KEYS.items()
        if known is not None and isinstance(metadata.get(key), dict)
        for sub, value in metadata[key].items()
        if sub in known - _NOT_SETTINGS
    ]
    for i, spec in enumerate(metadata.get("constraints") or []):
        if isinstance(spec, dict):
            settings += [
                (f"metadata['constraints'][{i}][{k!r}]", spec[k])
                for k in _CONSTRAINT_NUMBERS
                if k in spec
            ]
    for label, value in settings:
        number = np.asarray(value)
        if number.ndim == 0 and np.issubdtype(number.dtype, np.floating) and np.isnan(number):
            raise ValueError(f"{label} is NaN; set a number or leave the key out for the default")


def _warn_unknown_metadata_keys(metadata: dict[str, Any]) -> None:
    unknown = sorted(set(metadata) - set(_METADATA_KEYS))
    if unknown:
        warnings.warn(
            "unrecognized metadata key(s) ignored by all checks: "
            + ", ".join(repr(k) for k in unknown)
            + "; see the metadata table in docs/VALIDATION_CONTRACT.md",
            stacklevel=3,
        )
    for key, known in _METADATA_KEYS.items():
        value = metadata.get(key)
        if known is None or not isinstance(value, dict):
            continue
        extra = sorted(set(value) - known)
        if extra:
            warnings.warn(
                f"unrecognized key(s) in metadata[{key!r}] ignored: "
                + ", ".join(repr(k) for k in extra)
                + "; the keys are "
                + ", ".join(sorted(known)),
                stacklevel=3,
            )


def check(
    predict: Callable[[Any], Any] | None = None,
    *,
    X_train: Any = None,
    y_train: Any = None,
    X_val: Any = None,
    y_val: Any = None,
    X_test: Any = None,
    y_test: Any = None,
    y_pred: Any = None,
    metadata: dict[str, Any] | None = None,
    skip: Iterable[str] = (),
) -> Report:
    """Run every registered check over a surrogate and return a Report.

    ``predict`` maps a batch of inputs to a batch of outputs: numpy in, and
    numpy, torch, or jax out. It may return ``(mean, std)`` to supply a
    predictive uncertainty. It is called once on ``X_test`` and the result is
    shared by the checks; ``model.determinism`` calls it twice more and
    ``speed.inference`` times it separately. ``y_pred`` gives saved
    predictions for ``X_test`` instead, so the error, calibration,
    constraint, and export checks run without the model in memory.

    The data splits and ``metadata`` are optional. A check whose inputs were
    not given returns ``Status.SKIP``; a check that raises is recorded as
    ``Status.ERROR`` and the run continues. ``skip`` names checks not to run,
    e.g. ``["speed.inference"]``; a single name may be given as a string.

    Arguments that cannot be meant are refused before any check runs:
    ``ValueError`` for an ``X`` and ``y`` of one split with different numbers
    of rows, an unknown name in ``skip``, or a NaN threshold in ``metadata``;
    ``TypeError`` for a ``metadata`` that is not a dict, or for an array with
    complex values. Unrecognized top-level ``metadata`` keys trigger a
    ``UserWarning``. The keys, and the check that reads each:

    - ``normalization``: ``{"mean", "std", "rtol"}``, the input scaler
      statistics you applied, per feature or per channel, and
      ``target_normalization``: the same for the target scaler
      (leakage.normalization)
    - ``split_overlap``: ``{"atol", "max_rows"}`` (leakage.split_overlap)
    - ``coverage``: ``{"warn_frac", "fail_frac", "margin", "max_rows"}``
      (distribution.coverage)
    - ``drift``: ``{"warn_ks", "fail_ks"}`` (distribution.drift)
    - ``error``: ``{"max_rmse", "warn_skill"}`` (error.pointwise)
    - ``error_field``: ``{"warn_pct", "fail_pct", "warn_high_band",
      "min_band_share", "max_rmse", "is_field"}`` (error.field)
    - ``error_by_input``: ``{"n_bins", "warn_ratio", "fail_ratio"}``
      (error.by_input)
    - ``predicted_std``: array aligned with ``y_test``, or a scalar
      (calibration.coverage)
    - ``calibration``: ``{"warn_tol", "fail_tol"}`` (calibration.coverage)
    - ``constraints``: list of constraint specs, and ``constraints_config``:
      ``{"fail_frac"}`` (constraints.physical)
    - ``exported_predict``: a callable for the exported model, and
      ``export``: ``{"atol", "rtol", "warn_frac"}`` (export.roundtrip)
    - ``determinism``: ``{"atol", "rtol", "warn_frac"}`` (model.determinism)
    - ``speed``: ``{"min_throughput", "max_latency_s", "warmup", "repeats"}``
      (speed.inference)
    - ``make_figures``: ``True`` to attach matplotlib figures (every check
      that draws one)
    - ``feature_names``: one name per input feature, and ``output_names``:
      one per output channel; the reports use them instead of ``feature 3``
      and ``channel 0`` (distribution.coverage, distribution.drift,
      error.by_input, error.pointwise)
    """
    from . import __version__
    from ._utils import _detached, holds_complex, run_predict, to_numpy  # _utils imports this

    skip = {skip} if isinstance(skip, str) else set(skip)
    known = {f.check_name for f in _REGISTERED_CHECKS}
    unknown = sorted(skip - known)
    if unknown:
        raise ValueError(
            f"unknown check name(s) in skip: {', '.join(unknown)}; "
            f"the checks are {', '.join(sorted(known))}"
        )
    if metadata is not None and not isinstance(metadata, Mapping):
        raise TypeError(
            f"metadata must be a dict of settings, got {type(metadata).__name__}; "
            "for example metadata={'make_figures': True}"
        )
    pairs = {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)}
    for split, (x, y) in pairs.items():
        if x is None or y is None:
            continue
        x_rows, y_rows = np.shape(x)[:1], np.shape(y)[:1]
        if x_rows and y_rows and x_rows != y_rows:
            raise ValueError(
                f"X_{split} has {x_rows[0]} rows but y_{split} has {y_rows[0]}; row i of "
                f"y_{split} must be the target for row i of X_{split}"
            )

    report = Report()
    metadata = metadata or {}
    _warn_unknown_metadata_keys(metadata)
    scalers = {
        f"metadata[{key!r}][{stat!r}]": (metadata.get(key) or {}).get(stat)
        for key in ("normalization", "target_normalization")
        for stat in ("mean", "std")
        if isinstance(metadata.get(key), dict)
    }
    arrays = {
        "X_train": X_train, "y_train": y_train, "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test, "y_pred": y_pred,
        "metadata['predicted_std']": metadata.get("predicted_std"), **scalers,
    }
    for label, value in arrays.items():
        if value is not None and label[0] in "Xy" and np.ndim(_detached(value)) == 0:
            raise ValueError(f"{label} is a single number; pass one row per sample")
        if value is not None and holds_complex(value):
            raise TypeError(
                f"{label} holds complex values; vibe-check compares real numbers, so pass "
                "the real and imaginary parts as separate features or outputs"
            )
    _refuse_nan_settings(metadata)
    y_pred_std = predict_error = None
    y_pred_supplied = y_pred is not None
    if y_pred_supplied:
        y_pred = to_numpy(y_pred)
    elif predict is not None and X_test is not None and np.shape(X_test)[:1] != (0,):
        y_pred, y_pred_std, predict_error = run_predict(predict, X_test)
    context = dict(
        predict=predict,
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
        y_pred=y_pred, y_pred_std=y_pred_std, predict_error=predict_error,
        y_pred_supplied=y_pred_supplied, metadata=metadata,
    )

    def first_shape(*keys):
        for key in keys:
            if context[key] is not None:
                return list(np.shape(context[key])[1:])
        return None

    report.run = {
        "vibecheck": __version__,
        "numpy": np.__version__,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "splits": {
            name: int(np.shape(context[f"X_{name}"])[0])
            for name in ("train", "val", "test")
            if context[f"X_{name}"] is not None
        },
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}".strip(),
        "input_shape": first_shape("X_test", "X_train", "X_val"),
        "output_shape": first_shape("y_test", "y_train", "y_val"),
        "y_pred_supplied": y_pred_supplied,
    }
    for check_fn in _REGISTERED_CHECKS:
        if check_fn.check_name in skip:
            continue
        try:
            result = check_fn(**context)
        except Exception as exc:
            result = CheckResult(
                name=check_fn.check_name, status=Status.ERROR, summary=f"check raised: {exc!r}"
            )
        if result.status not in (Status.SKIP, Status.ERROR) and not result.assumes:
            result.assumes = check_fn.assumes
        report.add(result)
    return report


def _register_default_checks() -> None:
    """Populate the registry. Imported here because the check modules import from this one."""
    from .checks import (
        calibration,
        constraints,
        distribution,
        error,
        export,
        leakage,
        model,
        speed,
    )

    _REGISTERED_CHECKS.extend(
        [
            leakage.normalization,
            leakage.split_overlap,
            distribution.coverage,
            distribution.drift,
            error.pointwise,
            error.field,
            error.by_input,
            calibration.coverage,
            constraints.physical,
            model.determinism,
            export.roundtrip,
            speed.inference,
        ]
    )


_register_default_checks()
