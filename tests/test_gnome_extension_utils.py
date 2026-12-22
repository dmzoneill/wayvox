"""Tests for GNOME extension utility helpers."""

import re
from pathlib import Path

UTILS_JS = Path(__file__).resolve().parent.parent / "gnome-extension" / "utils.js"


def test_utils_js_uses_explicit_sort_comparator() -> None:
    """Array.prototype.sort calls in utils.js pass an explicit compare function (SonarCloud S2871)."""
    source = UTILS_JS.read_text(encoding="utf-8")
    assert re.search(r"\.sort\(\s*\)", source) is None
    assert source.count(".sort((a, b) => a.localeCompare(b))") == 2
