"""Repository-local entry point for the deterministic analysis pipeline."""

from __future__ import annotations

import sys
from pathlib import Path
from runpy import run_module

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    if str(REPOSITORY_ROOT) not in sys.path:
        sys.path.insert(0, str(REPOSITORY_ROOT))
    run_module("validation.analysis_pipeline", run_name="__main__")
