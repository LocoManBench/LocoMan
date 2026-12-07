#!/usr/bin/env bash
# Install both training and evaluation environments on this server.
set -Eeuo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if (($#)); then
    echo 'Usage: bash setup_env.sh'
    [[ $# == 1 && ( $1 == --help || $1 == -h ) ]]; exit
fi
bash "$root/train/setup_env.sh"
bash "$root/eval/setup_env.sh"
