#!/usr/bin/env bash
# Run with: bash setup.sh. Installs only into this project's .venv.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if ! command -v uv >/dev/null 2>&1; then
  echo 'uv is required. See README.md.' >&2
  exit 1
fi
if ! command -v git >/dev/null 2>&1; then
  echo 'Git is required. On Ubuntu: sudo apt install git' >&2
  exit 1
fi
case "$(uname -s)" in
  Linux|Darwin) ;;
  *) echo 'Use Linux, WSL/Ubuntu, or macOS; native Windows/Git Bash is unsupported.' >&2; exit 1 ;;
esac
if [ -d .venv ]; then
  if [ ! -x .venv/bin/python ] || [ "$(.venv/bin/python -c 'import platform; print(platform.python_version())')" != '3.12.14' ]; then
    echo 'Existing .venv is not Python 3.12.14. Rename it or use a fresh extracted folder.' >&2
    exit 1
  fi
else
  uv python install 3.12.14
  uv venv --python 3.12.14 .venv
fi
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python reproduce.py check
echo 'Setup complete. Next: .venv/bin/python reproduce.py smoke'
