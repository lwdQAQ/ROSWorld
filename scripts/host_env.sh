# Source before using the ROSWorld host environment.
_ROSWORLD_HOST_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]:-${(%):-%x}}")/.." && pwd)"
export UV_CACHE_DIR="${_ROSWORLD_HOST_ROOT}/.cache/uv"
export PIP_CACHE_DIR="${_ROSWORLD_HOST_ROOT}/.cache/pip"
export PLAYWRIGHT_BROWSERS_PATH="${_ROSWORLD_HOST_ROOT}/.cache/ms-playwright"
unset _ROSWORLD_HOST_ROOT
