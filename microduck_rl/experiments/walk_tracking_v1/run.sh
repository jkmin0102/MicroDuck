#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SHARED_ROOT="$(cd -- "$TASK_ROOT/../.." && pwd)"
export PYTHONPATH="$TASK_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$TASK_ROOT"
exec "$SHARED_ROOT/.venv/bin/python" -u "$@"
