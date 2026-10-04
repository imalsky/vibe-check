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


def _python_blocks(path):
    return re.findall(r"```python\n(.*?)```", (ROOT / path).read_text(encoding="utf-8"), re.S)


def test_quickstart_call_in_the_docs_matches_the_script():
    script = (ROOT / "examples" / "quickstart.py").read_text(encoding="utf-8")
    for path in ("README.md", "docs/TUTORIAL.md"):
        block = _python_blocks(path)[0]
        assert block in script, f"the first python block of {path} drifted from quickstart.py"


def test_nested_metadata_keys_in_the_check_docstring_match_the_code():
    for key, known in core._METADATA_KEYS.items():
        if known is None:
            continue
        doc = core.check.__doc__
        listed = re.search(rf"``{key}``: ``\{{(.*?)\}}``", doc, re.S)
        if listed is None:  # target_normalization is described as "the same" as normalization
            continue
        assert set(re.findall(r'"(\w+)"', listed.group(1))) == known, key
