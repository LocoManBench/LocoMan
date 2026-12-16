#!/usr/bin/env bash
# Install training and evaluation, including the Isaac Sim renderer by default.
set -Eeuo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
usage='Usage: bash setup_env.sh [--mujoco]'
case "$#:${1:-}" in
    0:) setup=setup_isaacsim.sh ;;
    1:--mujoco) setup=setup_env.sh ;;
    1:-h|1:--help) echo "$usage"; exit 0 ;;
    *) echo "$usage" >&2; exit 2 ;;
esac
bash "$root/train/setup_env.sh"
bash "$root/eval/$setup"
