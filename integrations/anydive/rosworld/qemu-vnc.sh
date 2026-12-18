#!/bin/sh
set -eu
exec "${ROSWORLD_NATIVE_QEMU:-qemu-system-x86_64}" "$@" -vnc "unix:${ROSWORLD_EYE_VNC_SOCKET:?}"
