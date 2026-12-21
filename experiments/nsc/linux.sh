#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
venv="${NSC_VENV:-$HOME/.venvs/nmc-lab-nsc-py312}"
args=()
setup=1
for arg in "$@"; do
    if [[ "$arg" == --skip-setup ]]; then setup=0; else args+=("$arg"); fi
done
if [[ "$(uname -m)" != x86_64 ]]; then echo "Use Linux x86_64 / WSL2." >&2; exit 1; fi
if ! command -v g++ >/dev/null; then echo "Install g++ as described in README.md." >&2; exit 1; fi
if [[ $setup == 1 ]]; then
    if command -v uv >/dev/null; then
        if [[ ! -x "$venv/bin/python" ]]; then uv venv --python 3.12 "$venv"; fi
        uv pip install --python "$venv/bin/python" -r "$src/requirements.txt"
        uv pip install --python "$venv/bin/python" --index https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
    else
        if [[ ! -x "$venv/bin/python" ]]; then python3.12 -m venv "$venv"; fi
        "$venv/bin/python" -m pip install -r "$src/requirements.txt"
        "$venv/bin/python" -m pip install --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
    fi
fi
exec "$venv/bin/python" "$src/run.py" "${args[@]}"
