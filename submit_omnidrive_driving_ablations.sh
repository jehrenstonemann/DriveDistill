#!/usr/bin/env bash
# Submit six train->eval cases with separate feature/planning cache gates.
set -euo pipefail
REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$REPO_ROOT/env_project.sh"
cd "$REPO_ROOT"
exec "$STUDENT_PYTHON" -m simlingo_base_training.submit_driving_ablations "$@"
