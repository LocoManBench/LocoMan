# Shared by train/setup_env.sh and eval/setup_env.sh on Linux x86_64.
ensure_packages() {
    local missing=() package
    for package in "$@"; do
        if ! dpkg-query -W -f='${Status}' "$package" 2>/dev/null | grep -Fxq 'install ok installed'; then
            missing+=("$package")
        fi
    done
    if ((${#missing[@]})); then
        as_root apt-get update
        as_root apt-get install -y --no-install-recommends "${missing[@]}"
    fi
}

as_root() {
    if ((EUID == 0)); then "$@"
    elif command -v sudo >/dev/null; then sudo "$@"
    else echo "System dependency installation requires root or sudo: $*" >&2; return 1
    fi
}

setup_host() {
    if [[ "$(uname -sm)" != 'Linux x86_64' ]] || ! command -v apt-get >/dev/null; then
        echo 'These environment recipes target x86_64 Ubuntu/Debian with apt.' >&2
        return 1
    fi
    ensure_packages ca-certificates curl ffmpeg git-lfs "$@"
    if [[ -z "${UV_BIN:-}" ]]; then
        if [[ -x "$root/.tools/uv" ]]; then
            UV_BIN="$root/.tools/uv"
        elif command -v uv >/dev/null; then
            UV_BIN="$(command -v uv)"
        else
            local installer
            installer="$(mktemp)"
            if ! curl -fsSL --retry 3 https://astral.sh/uv/0.11.28/install.sh -o "$installer" ||
                ! UV_UNMANAGED_INSTALL="$root/.tools" sh "$installer"; then
                rm -f -- "$installer"
                return 1
            fi
            rm -f -- "$installer"
            UV_BIN="$root/.tools/uv"
        fi
    fi
    export UV_BIN
    export UV_CACHE_DIR="${UV_CACHE_DIR:-$root/.tools/uv-cache}" UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-180}"
    "$UV_BIN" --version
}

setup_cuda_toolkit() {
    local candidate distro keyring
    for candidate in "${LOCOMAN_CUDA_HOME:-}" "${CUDA_HOME:-}" /usr/local/cuda-12.8 /usr/local/cuda "$(dirname -- "$(command -v nvcc || echo /missing/nvcc)")/.."; do
        if [[ -x "$candidate/bin/nvcc" ]] && "$candidate/bin/nvcc" --version | grep -q 'release 12\.8,'; then
            export CUDA_HOME="$candidate"
            return
        fi
    done
    . /etc/os-release
    case "$ID/$VERSION_ID" in
        ubuntu/22.04|ubuntu/24.04) distro="ubuntu${VERSION_ID//./}" ;;
        *) echo 'Install the CUDA 12.8 toolkit and set LOCOMAN_CUDA_HOME to its directory.' >&2; return 1 ;;
    esac
    if ! apt-cache show cuda-toolkit-12-8 >/dev/null 2>&1; then
        keyring="$(mktemp --suffix=.deb)"
        if ! curl -fsSL --retry 3 "https://developer.download.nvidia.com/compute/cuda/repos/$distro/x86_64/cuda-keyring_1.1-1_all.deb" -o "$keyring" ||
            ! as_root dpkg -i "$keyring"; then
            rm -f -- "$keyring"
            return 1
        fi
        rm -f -- "$keyring"
    fi
    ensure_packages cuda-toolkit-12-8
    export CUDA_HOME=/usr/local/cuda-12.8
}
