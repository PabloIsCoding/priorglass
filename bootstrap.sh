#!/usr/bin/env bash
set -euo pipefail

CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./env.sh

uv sync --locked
# Prepare the wheel's dependencies without installing the editable source checkout.
UV_PROJECT_ENVIRONMENT=.cache/wheel-venv uv sync --locked --no-install-project
uv run --locked playwright install --only-shell chromium
