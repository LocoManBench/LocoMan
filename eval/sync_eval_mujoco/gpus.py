"""Physical NVIDIA device indices shared by model servers and MuJoCo EGL."""
import os
import subprocess


def visible_gpus():
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None and mask.strip() in {"", "-1"}:
        return []
    try:
        query = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    devices = {}
    for line in query.stdout.splitlines():
        index, uuid = line.split(",", 1)
        devices[int(index)] = uuid.strip()
    if mask is None:
        return list(devices)

    visible = []
    for item in mask.split(","):
        token = item.strip()
        if token == "-1":
            break
        if token.isdecimal() and int(token) in devices:
            visible.append(int(token))
        else:
            matches = [index for index, uuid in devices.items() if token.startswith("GPU-") and uuid.startswith(token)]
            if len(matches) != 1:
                raise ValueError(f"Unknown or ambiguous GPU in CUDA_VISIBLE_DEVICES: {token!r}")
            visible.extend(matches)
    return visible


def select_gpus(requested, *, allow_empty=False):
    visible = visible_gpus()
    selected = visible if requested is None else requested
    if len(set(selected)) != len(selected) or not set(selected).issubset(visible):
        raise ValueError(f"--gpus must select distinct visible GPU indices from {visible}")
    if not selected and not allow_empty:
        raise ValueError("No visible NVIDIA GPUs. Check nvidia-smi and CUDA_VISIBLE_DEVICES.")
    return selected
