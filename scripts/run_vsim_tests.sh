#!/bin/bash
# Run the vsim backend test suite (local-only: node-locked license, CUDA).
# Usage: bash scripts/run_vsim_tests.sh [extra pytest args]
set -euo pipefail
cd "$(dirname "$0")/.."

VSIM_UV=(uv run --frozen --extra vsim)

export Q2_VSIM_TESTS=1

# Validate the license once so an unavailable backend produces one setup
# failure instead of an error for every parametrized backend test.
if ! "${VSIM_UV[@]}" python -c '
from gym.envs.base.vsim_backend import configure_engine_environment
configure_engine_environment()
import vlearn as v
v.create_gym(with_render=False, with_window=False)
v.delete_gym()
'; then
  echo "VSim license preflight failed; tests were not started." >&2
  exit 1
fi

"${VSIM_UV[@]}" python -m pytest tests/unit_tests/ -q -m vsim "$@"
