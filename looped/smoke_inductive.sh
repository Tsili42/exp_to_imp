#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/smoke_staged.sh" "${1:-$(mktemp -d)}" inductive
