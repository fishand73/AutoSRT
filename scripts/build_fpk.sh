#!/usr/bin/env bash
set -euo pipefail

# Build standard fnOS native .fpk package on Linux / macOS / fnOS host using official fnpack 1.3.4
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DIST_DIR="${ROOT_DIR}/dist"
STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "${STAGE_DIR}"' EXIT

APP_NAME="$(grep -E '^appname\s*=' "${ROOT_DIR}/manifest" | head -n1 | cut -d= -f2 | xargs)"
VERSION="$(grep -E '^version\s*=' "${ROOT_DIR}/manifest" | head -n1 | cut -d= -f2 | xargs)"
PLATFORM="$(grep -E '^platform\s*=' "${ROOT_DIR}/manifest" | head -n1 | cut -d= -f2 | xargs)"
FNPACK_VER="${FNPACK_VERSION:-1.3.4}"

mkdir -p "${DIST_DIR}" "${STAGE_DIR}/src"

cp -a "${ROOT_DIR}/manifest" "${ROOT_DIR}/ICON.PNG" "${ROOT_DIR}/ICON_256.PNG" \
      "${ROOT_DIR}/app" "${ROOT_DIR}/cmd" "${ROOT_DIR}/config" "${ROOT_DIR}/wizard" "${STAGE_DIR}/src/"
find "${STAGE_DIR}/src/app" -type d \( -name '__pycache__' -o -name '.pytest_cache' -o -name 'data' -o -name 'tests' \) -exec rm -rf {} +
find "${STAGE_DIR}/src/app" -type f \( -name '*.pyc' -o -name '.DS_Store' \) -delete
chmod +x "${STAGE_DIR}/src/cmd/"*

FNPACK_BIN="${FNPACK_BIN:-}"
if [ -z "${FNPACK_BIN}" ] && command -v fnpack >/dev/null 2>&1; then
    FNPACK_BIN="$(command -v fnpack)"
fi

if [ -z "${FNPACK_BIN}" ]; then
    OS_NAME="$(uname -s | tr '[:upper:]' '[:lower:]')"
    ARCH_RAW="$(uname -m)"
    case "${ARCH_RAW}" in
        x86_64|amd64) ARCH_NAME="amd64" ;;
        aarch64|arm64) ARCH_NAME="arm64" ;;
        *) ARCH_NAME="amd64" ;;
    esac
    CACHE_BIN="${HOME}/.cache/fnpack/fnpack-${FNPACK_VER}-${OS_NAME}-${ARCH_NAME}"
    if [ ! -x "${CACHE_BIN}" ]; then
        mkdir -p "$(dirname "${CACHE_BIN}")"
        URL="https://static2.fnnas.com/fnpack/fnpack-${FNPACK_VER}-${OS_NAME}-${ARCH_NAME}"
        echo "[build_fpk] Downloading official fnpack ${FNPACK_VER} from ${URL}..."
        curl -fL "${URL}" -o "${CACHE_BIN}"
        chmod +x "${CACHE_BIN}"
    fi
    FNPACK_BIN="${CACHE_BIN}"
fi

echo "[build_fpk] Using official fnpack: ${FNPACK_BIN}"
BUILD_FLAGS=(build -d "${STAGE_DIR}/src")
if [ -n "${FNPACK_CERT:-}" ] && [ -n "${FNPACK_KEY:-}" ]; then
    BUILD_FLAGS+=(--cert "${FNPACK_CERT}" --key "${FNPACK_KEY}")
else
    BUILD_FLAGS+=(--nosign)
fi

(cd "${STAGE_DIR}" && "${FNPACK_BIN}" "${BUILD_FLAGS[@]}")
OUT_FILE="${DIST_DIR}/${APP_NAME}-${VERSION}-${PLATFORM}.fpk"
mv -f "${STAGE_DIR}/${APP_NAME}.fpk" "${OUT_FILE}"
echo "[build_fpk] SUCCESS: ${OUT_FILE}"
