#!/usr/bin/env bash
# Bedroom: render the observation states of every case, verify, export. Rendering needs Isaac Sim 5.1 on an RT-core
# GPU; the other modes run in plain Python. Use an activated Isaac Python, or set ISAAC_PYTHON=/path/to/python.
set -euo pipefail
ENV3_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ISAAC_PYTHON="${ISAAC_PYTHON:-python}"
PYTHON="${PYTHON:-$ISAAC_PYTHON}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
mode="${1:-render}"
if [[ $# -gt 0 && "$1" != --* ]]; then shift; else mode=render; fi
case "$mode" in
  serve) exec "$PYTHON" -u "$ENV3_DIR/serve_gallery.py" "$@" ;;
  render|reobserve) exec "$ISAAC_PYTHON" -u "$ENV3_DIR/safety_cli.py" "$mode" "$@" ;;
  validate|validate-reobservation|export|export-reobservation|audit|verify|replay|list)
    exec "$PYTHON" "$ENV3_DIR/safety_cli.py" "$mode" "$@" ;;
  test) exec "$PYTHON" -m unittest discover -s "$ENV3_DIR/tests" -v "$@" ;;
  *) echo "Usage: run.sh [render|reobserve|validate|export|audit|verify|replay|list|serve|test] [options]" >&2; exit 2 ;;
esac
