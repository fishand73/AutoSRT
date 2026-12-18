#!/usr/bin/env bash
set -euo pipefail

# Local development launcher (Linux / macOS / fnOS SSH)
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SERVER_DIR="${ROOT_DIR}/app/server"
VENV_DIR="${ROOT_DIR}/.venv"

if [ ! -x "${VENV_DIR}/bin/python" ]; then
    python3 -m venv "${VENV_DIR}"
    "${VENV_DIR}/bin/pip" install --upgrade pip
    "${VENV_DIR}/bin/pip" install -r "${SERVER_DIR}/requirements.txt"
    "${VENV_DIR}/bin/pip" install -r "${SERVER_DIR}/requirements-sensevoice.txt"
fi

cd "${SERVER_DIR}"
exec "${VENV_DIR}/bin/python" -m autosrt --host 0.0.0.0 --port "${AUTOSRT_PORT:-18680}" --log-level info
