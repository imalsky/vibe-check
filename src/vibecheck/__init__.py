"""vibe-check: reliability checks for ML surrogates in scientific software.

The entry point is :func:`check`, which runs the checks over a surrogate and its
data splits and returns a :class:`Report`.
"""

from __future__ import annotations

from .core import CheckResult, Report, Status, check

__all__ = ["check", "CheckResult", "Report", "Status"]
__version__ = "0.1.0"
