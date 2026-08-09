set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

python := if os() == "windows" { ".venv/Scripts/python.exe" } else { ".venv/bin/python" }

setup:
    uv sync --frozen --extra dev

test:
    uv run pytest -q

lint:
    uv run ruff check src tests scripts validation

smoke:
    uv run spikebias smoke

pilot:
    uv run spikebias run --config configs/pilot.yaml

full:
    uv run spikebias reproduce --config configs/confirmatory.yaml

figures:
    uv run python scripts/build_biological_cybernetics_figures.py --check

manuscript:
    powershell -NoProfile -ExecutionPolicy Bypass -File manuscript/springer/build.ps1 -VerifySemantics

reproduce:
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts/reproduce_release.ps1
