#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -n "${ROSWORLD_ENV_ROOT:-}" ]; then
    : "${ROSWORLD_PYTHON:=$ROSWORLD_ENV_ROOT/envs/RoboDojo/bin/python}"
    : "${ROSWORLD_IMAGE:=$ROSWORLD_ENV_ROOT/ROSWorld_final/vm/base/Ubuntu.qcow2}"
    export ROSWORLD_ROOT="${ROSWORLD_ROOT:-$ROSWORLD_ENV_ROOT}"
fi
: "${ROSWORLD_PYTHON:=.runtime/venv/bin/python}"
: "${ROSWORLD_IMAGE:=.runtime/Ubuntu.qcow2}"
if [ ! -x "$ROSWORLD_PYTHON" ]; then
    echo "Missing $ROSWORLD_PYTHON; see the project README or set ROSWORLD_PYTHON" >&2
    exit 1
fi
export ROSWORLD_MODEL_BASE_URL="${ROSWORLD_MODEL_BASE_URL:-http://127.0.0.1:8000/v1}"
export ROSWORLD_MODEL_ID="${ROSWORLD_MODEL_ID:-local}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
if [ -z "${SSL_CERT_FILE:-}" ] && [ -r /etc/ssl/certs/ca-certificates.crt ]; then
    export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
fi
exec "$ROSWORLD_PYTHON" -B -u eye_sync.py --guest-image "$ROSWORLD_IMAGE" "$@"
