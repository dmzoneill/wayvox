"""Tests for GNOME extension utility helpers."""

import re
import shutil
import subprocess
from pathlib import Path

UTILS_JS = Path(__file__).resolve().parent.parent / "gnome-extension" / "utils.js"


def test_utils_js_uses_explicit_sort_comparator() -> None:
    """Array.prototype.sort calls in utils.js pass an explicit compare function (SonarCloud S2871)."""
    source = UTILS_JS.read_text(encoding="utf-8")
    assert re.search(r"\.sort\(\s*\)", source) is None
    assert source.count(".sort((a, b) => a.localeCompare(b))") == 2


def test_utils_js_valid_esm_syntax() -> None:
    """gnome-extension/utils.js parses as valid ES module JavaScript."""
    node = shutil.which("node")
    if node is None:
        return
    result = subprocess.run(
        [node, "--input-type=module", "--check"],
        input=UTILS_JS.read_text(encoding="utf-8"),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
