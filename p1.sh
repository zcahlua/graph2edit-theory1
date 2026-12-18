#!/usr/bin/env bash
# One foreground action in an existing allocation. No SSH, scheduler or installs.
set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec "${P1_PYTHON:-python3}" -I -B p1_entry.py "$@"
