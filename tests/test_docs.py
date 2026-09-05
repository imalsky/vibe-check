"""The tables in the docs match the code: the checks and the metadata keys."""

from __future__ import annotations

import pathlib
import re

from vibecheck import core

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _table_keys(path, heading):
    """First backticked cell of each table row in the section under ``heading``."""
    section = (ROOT / path).read_text(encoding="utf-8").split(heading, 1)[1]
    section = section.split("\n## ", 1)[0]
    return re.findall(r"^\| *`([^`]+)`", section, flags=re.M)


def test_contract_metadata_table_matches_the_code():
    keys = _table_keys("docs/VALIDATION_CONTRACT.md", "## Metadata conventions")
    assert set(keys) == set(core._METADATA_KEYS)


def test_check_tables_match_the_registry():
    names = [f.check_name for f in core._REGISTERED_CHECKS]
    assert _table_keys("README.md", "## What it checks") == names
    assert _table_keys("docs/VALIDATION_CONTRACT.md", "## The core checks") == names
