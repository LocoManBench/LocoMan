#!/usr/bin/env bash
set -euo pipefail

directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export LOCOMAN_GS_ROOT="${LOCOMAN_GS_ROOT:-$directory/../../data/isaacsim_gs}"
exec bash "$directory/run.sh" "$@"
