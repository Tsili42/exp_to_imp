#!/usr/bin/env bash
# Backward-compatible entry point, exclusively bottom-up, local positions.
set -euo pipefail
exec bash "$(dirname "$0")/run_recursive_grid.sh" recursive-left local "$@"
