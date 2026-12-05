#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHONUTF8=1 "$HERE/../models/.venv/Scripts/python.exe" "$HERE/obfuscate_assembly.py" "$@"
