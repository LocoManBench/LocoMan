"""Download and verify the two official NVIDIA checkpoints used by GR00T N1.7."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


ROOT = Path(__file__).resolve().parents[2]
REPOSITORIES = {
    "nvidia/GR00T-N1.7-3B": "2fc962b973bccdd5d8ce4f67cc63b264d6886495",
    "nvidia/Cosmos-Reason2-2B": "9ce19a195e423419c349abfc86fd07178b230561",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models/gr00t")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    token = os.environ.get("HF_TOKEN")
    if not token and os.environ.get("HF_TOKEN_FILE"):
        token = Path(os.environ["HF_TOKEN_FILE"]).read_text().strip()
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    api = HfApi(endpoint=endpoint, token=token)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for repository, revision in REPOSITORIES.items():
        info = api.model_info(repository, revision=revision, files_metadata=True)
        destination = args.output_dir / repository.split("/")[-1]
        print(f"Downloading {repository}@{info.sha} to {destination}", flush=True)
        snapshot_download(
            repository,
            revision=info.sha,
            endpoint=endpoint,
            token=token,
            local_dir=destination,
            max_workers=args.workers,
        )
        verified = []
        for remote in info.siblings:
            path = destination / remote.rfilename
            if path.stat().st_size != remote.size:
                raise RuntimeError(f"Size mismatch: {path}")
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            sha256 = digest.hexdigest()
            if remote.lfs and sha256 != remote.lfs.sha256:
                raise RuntimeError(f"SHA256 mismatch: {path}")
            verified.append({"path": remote.rfilename, "bytes": remote.size, "sha256": sha256})
        receipt = {"repository": repository, "revision": info.sha, "files": verified}
        (args.output_dir / f"{destination.name}.download.json").write_text(
            json.dumps(receipt, indent=2) + "\n"
        )
        print(f"Verified {len(verified)} files from {repository}", flush=True)


if __name__ == "__main__":
    main()
