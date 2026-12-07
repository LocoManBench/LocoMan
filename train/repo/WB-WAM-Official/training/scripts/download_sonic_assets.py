"""Stage pinned official assets for full-checkpoint SONIC fine-tuning."""

import argparse
import hashlib
import json
import os
from pathlib import Path

ASSETS = [
    (
        "WB-WAM/WB-WAM-Pretrain-Midtrain",
        "01b66d7c83d9d14d9db09522f288305a89f12b15",
        "",
        ["pretrain/step_037617.pt", "pretrain/config.yaml", "pretrain/dataset_stats.json"],
    ),
    (
        "Wan-AI/Wan2.2-TI2V-5B",
        "921dbaf3f1674a56f47e83fb80a34bac8a8f203e",
        "base/Wan-AI/Wan2.2-TI2V-5B",
        ["models_t5_umt5-xxl-enc-bf16.pth", "Wan2.2_VAE.pth"],
    ),
    (
        "Wan-AI/Wan2.1-T2V-1.3B",
        "37ec512624d61f7aa208f7ea8140a131f93afc9a",
        "base/Wan-AI/Wan2.1-T2V-1.3B",
        [
            "google/umt5-xxl/special_tokens_map.json",
            "google/umt5-xxl/spiece.model",
            "google/umt5-xxl/tokenizer.json",
            "google/umt5-xxl/tokenizer_config.json",
        ],
    ),
]
EXPECTED_SHA256 = {
    "pretrain/step_037617.pt": "13fbfa37c32adcd0d356caf05230569094745ca51d051f798ac664678bd51719",
    "base/Wan-AI/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth": "7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d",  # noqa: E501
    "base/Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth": "20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36",  # noqa: E501
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    os.environ["HF_ENDPOINT"] = args.endpoint
    for key in ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"]:
        os.environ.pop(key, None)
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    from huggingface_hub import snapshot_download

    for repo, revision, directory, names in ASSETS:
        if not args.verify_only:
            snapshot_download(
                repo,
                revision=revision,
                allow_patterns=names,
                local_dir=str(args.output / directory),
                max_workers=2,
            )
        for name in names:
            path = args.output / directory / name
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(path)
    verified = {}
    for relative, expected in EXPECTED_SHA256.items():
        path = args.output / relative
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Checksum mismatch; file was not replaced: {path}")
        verified[relative] = {"sha256": expected, "bytes": path.stat().st_size}
        print("Verified", relative, flush=True)
    manifest = {
        "upstream_commit": "6a9bf12d6c36d42ec66ee2aa7235ea2058175c40",
        "endpoint": args.endpoint,
        "repos": ASSETS,
        "verified": verified,
    }
    (args.output / "verified_assets.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
