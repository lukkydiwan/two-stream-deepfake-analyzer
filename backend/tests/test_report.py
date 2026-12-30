"""Numbers in the documents must match the saved results files."""
import re
import subprocess
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]


def test_documents_match_results_files():
    r = subprocess.run([sys.executable, "report.py", "--check"], cwd=BACKEND, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_old_claims_are_gone():
    svg = (BACKEND.parent / "deepfake_banner.svg").read_text(encoding="utf-8")
    assert not re.search(r"99\.2|EfficientNet-B4|30 High|TensorFlow|Softmax", svg)
    readme = (BACKEND.parent / "Readme.md").read_text(encoding="utf-8")
    before, _, rest = readme.partition("## What went wrong the first time")
    after = rest.partition("\n## ")[2]
    assert not re.search(r"99\.2|B4|TensorFlow|30 SRM", before + after)
