#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
mode=${1:-}
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
  benchmark)
    exec "${ROSWORLD_HOST_PYTHON:-$root/.venv/bin/python}" "$root/PeripheralSim/run_benchmark.py" "$@" ;;
  anydive)
    exec "$root/integrations/anydive/rosworld/run.sh" --demo "$@" ;;
  *)
    echo 'Usage: scripts/run_mode.sh {benchmark|anydive} [mode-specific options]' >&2
    exit 2 ;;
esac
