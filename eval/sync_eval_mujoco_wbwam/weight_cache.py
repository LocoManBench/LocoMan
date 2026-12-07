"""Read immutable training weights once, in parallel, into a verified local cache."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from .checkpoint import tensor_header

BLOCK = 64 * 1024 * 1024


def identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    _, header_hash = tensor_header(path)
    return dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns, header_sha256=header_hash)


def ensure_cached(weights):
    weights = Path(weights).resolve()
    source = identity(weights)
    key = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()[:20]
    default_root = Path(tempfile.gettempdir()) / f"locoman-wbwam-weights-{os.getuid()}"
    root = Path(os.environ.get("WBWAM_WEIGHT_CACHE", default_root))
    root.mkdir(parents=True, exist_ok=True)
    destination = root / key
    with (root / f"{key}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = destination / "complete.json"
        if marker.exists():
            manifest = json.loads(marker.read_text())
            target = destination / weights.name
            if manifest["source"] != source or target.stat().st_size != source["size"]:
                raise ValueError("Local weight cache identity/size mismatch")
            if tensor_header(target)[1] != source["header_sha256"]:
                raise ValueError("Local weight cache header mismatch")
            return target, marker
        if shutil.disk_usage(root).free < source["size"] + 1024**3:
            raise RuntimeError(f"Need {source['size'] / 1024**3 + 1:.1f} GiB free under {root} for weights")
        temporary = root / f"{key}.partial-{os.getpid()}"
        temporary.mkdir(exist_ok=False)
        target = temporary / weights.name
        print(f"Cache exact WBWAM weights locally ({source['size'] / 1024**3:.1f} GiB): {destination}", flush=True)
        try:
            with weights.open("rb", buffering=0) as reader, target.open("w+b", buffering=0) as writer:
                os.ftruncate(writer.fileno(), source["size"])
                def copy_block(offset):
                    remaining = min(BLOCK, source["size"] - offset)
                    chunks = []
                    position = offset
                    while remaining:
                        block = os.pread(reader.fileno(), remaining, position)
                        if not block:
                            raise ValueError("Source checkpoint was truncated while caching")
                        chunks.append(block)
                        position += len(block)
                        remaining -= len(block)
                    data = b"".join(chunks)
                    digest = hashlib.sha256(data).hexdigest()
                    written = 0
                    while written < len(data):
                        count = os.pwrite(writer.fileno(), memoryview(data)[written:], offset + written)
                        if count <= 0:
                            raise OSError("Incomplete local checkpoint write")
                        written += count
                    # Verify each copied range before publishing the cache.
                    if hashlib.sha256(os.pread(writer.fileno(), len(data), offset)).hexdigest() != digest:
                        raise ValueError(f"Local checkpoint copy failed verification at offset {offset}")
                    return offset, digest
                offsets = list(range(0, source["size"], BLOCK))
                blocks = {}
                with ThreadPoolExecutor(max_workers=16) as pool:
                    futures = [pool.submit(copy_block, offset) for offset in offsets]
                    for count, future in enumerate(as_completed(futures), 1):
                        offset, digest = future.result()
                        blocks[str(offset)] = digest
                        if count % 64 == 0 or count == len(offsets):
                            print(f"Verified checkpoint blocks: {count}/{len(offsets)}", flush=True)
                os.fsync(writer.fileno())
            if identity(weights) != source:
                raise ValueError("Training checkpoint changed during cache preparation")
            digest = hashlib.sha256()
            with target.open("rb") as stream:
                for block in iter(lambda: stream.read(BLOCK), b""):
                    digest.update(block)
            manifest = dict(source=source, sha256=digest.hexdigest(), block_size=BLOCK, blocks=blocks)
            (temporary / "complete.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            target.chmod(0o444)
            temporary.rename(destination)
        except BaseException:
            shutil.rmtree(temporary)
            raise
        print(f"Local WBWAM weights ready: SHA256={manifest['sha256']}", flush=True)
        return destination / weights.name, destination / "complete.json"


if __name__ == "__main__":
    import argparse
    from .checkpoint import resolve
    from .paths import CHECKPOINT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    print(ensure_cached(resolve(args.checkpoint)[1])[0])
