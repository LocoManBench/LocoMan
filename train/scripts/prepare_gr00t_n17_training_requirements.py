"""Derive the native PyTorch training runtime from the official frozen lockfile.

FlashAttention and TensorRT are acceleration/deployment extras for this profile.
The official backbone already falls back to PyTorch SDPA without FlashAttention.
PyTorch's standard PyPI CUDA 12.8 wheels use the same declared release versions;
their SHA256 values below are from the official PyPI release JSON endpoints.
"""

import argparse
from pathlib import Path
import platform
import sys
import tomllib


# https://pypi.org/pypi/torch/2.9.0/json
# https://pypi.org/pypi/torchvision/0.24.0/json
# CPython 3.12, Linux x86_64, manylinux_2_28 wheels.
PYPI_WHEELS = {
    "torch": ("2.9.0", "01cff95ecd9a212ea2f141db28acccdceb6a4c54f64e6c51091146f5e2a772c6"),
    "torchvision": ("0.24.0", "26b9dd9c083f8e5f7ac827de6d5b88c615d9c582dc87666770fbdf16887e4c25"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exported", type=Path, required=True)
    parser.add_argument("--lockfile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        platform.system() != "Linux"
        or platform.machine() != "x86_64"
        or sys.version_info[:2] != (3, 12)
    ):
        raise RuntimeError("The training profile supports Python 3.12 on Linux x86_64")
    lock = tomllib.loads(args.lockfile.read_text())
    for name, (version, _) in PYPI_WHEELS.items():
        assert any(p["name"] == name and p["version"] == version for p in lock["package"]), (
            f"Upstream {name} version changed; refresh the verified PyPI wheel hashes"
        )
    lines = args.exported.read_text().splitlines()
    output = [
        "# Generated from the official uv.lock; see prepare_gr00t_n17_training_requirements.py."
    ]
    index = 0
    while index < len(lines):
        name = lines[index].split("==")[0].split(" @ ")[0]
        if name in {*PYPI_WHEELS, "flash-attn"} or name.startswith("tensorrt-"):
            index += 1
            while index < len(lines) and lines[index].lstrip().startswith(("--hash=", "#")):
                index += 1
        else:
            output.append(lines[index])
            index += 1
    for name, (version, digest) in PYPI_WHEELS.items():
        output.append(f"{name}=={version} --hash=sha256:{digest}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(output) + "\n")


if __name__ == "__main__":
    main()
