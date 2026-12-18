#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if ! command -v uv >/dev/null; then
    echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
fi

if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.12
fi

if [[ "$(uname -s)" == Linux ]]; then
    uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
else
    uv pip install --python .venv/bin/python torch
fi
uv pip install --python .venv/bin/python numpy ipykernel -e .

mkdir -p notebooks
for template in templates/*.ipynb; do
    notebook="notebooks/${template##*/}"
    if [[ ! -e "$notebook" ]]; then
        cp "$template" "$notebook"
    fi
done
