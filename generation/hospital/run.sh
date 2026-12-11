#!/usr/bin/env bash
# Hospital (MRI suite): render every case, audit, export. Rendering needs Isaac Sim 5.1 on an RT-core GPU;
# audit, export and cases run in plain Python. Use an activated Isaac Python, or set ISAAC_PYTHON=/path/to/python.
set -euo pipefail
ENV4_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ISAAC_PYTHON="${ISAAC_PYTHON:-python}"
PYTHON="${PYTHON:-$ISAAC_PYTHON}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
mode="${1:-all}"
if [[ $# -gt 0 && "$1" != --* ]]; then shift; fi
cd "$ENV4_DIR"
case "$mode" in
  check) exec "$ISAAC_PYTHON" -u "$ENV4_DIR/render_scene.py" "$@" ;;
  render) exec "$ISAAC_PYTHON" -u "$ENV4_DIR/render_dataset.py" "$@" ;;
  audit) exec "$PYTHON" -u "$ENV4_DIR/audit.py" "$@" ;;
  export) exec "$PYTHON" -u "$ENV4_DIR/export.py" "$@" ;;
  cases) exec "$PYTHON" -u "$ENV4_DIR/cases.py" ;;
  all)                                  # render every case, audit, then export
    "$ISAAC_PYTHON" -u "$ENV4_DIR/render_dataset.py" "$@"
    "$PYTHON" -u "$ENV4_DIR/audit.py"
    exec "$PYTHON" -u "$ENV4_DIR/export.py" ;;
  validate) exec "$PYTHON" -c "import render_scene; c = render_scene.load_config('config.yaml'); print('config ok:', len(c['props']), 'props,', len(c['panels']), 'panels,', len(c['check_views']), 'views')" ;;
  *) echo "Usage: run.sh [all|render|audit|export|cases|check|validate] [options]" >&2; exit 2 ;;
esac
