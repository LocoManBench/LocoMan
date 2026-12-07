"""Import existing LeRobot statistics into the native schema cache before torchrun.

This validates and reuses dataset-provided statistics; it does not recompute or
verify them against parquet contents. Existing, mismatched fingerprints are an
error. Missing/invalid statistics must be computed separately, outside a training
process group, instead of leaving other GPU ranks waiting on a full data scan.
"""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from gr00t.data.stats import (
    MODALITY_CONFIGS,
    STATS_FINGERPRINTS_KEY,
    _compute_relative_action_fingerprint,
    _compute_stats_fingerprint,
    _dump_stats_cache_atomic,
    _stale_features,
)
from gr00t.data.types import ActionRepresentation, EmbodimentTag


STAT_FIELDS = ("min", "max", "mean", "std", "q01", "q99")


def _validate_feature(name: str, metadata: dict, values: dict, *, extrema: bool = True) -> None:
    shape = metadata.get("shape")
    if not isinstance(shape, list) or not shape or any(type(d) is not int or d < 1 for d in shape):
        raise ValueError(f"{name}: invalid feature shape {shape!r}")
    if not isinstance(values, dict):
        raise ValueError(f"{name}: missing statistics")
    arrays = {}
    fields = STAT_FIELDS if extrema else ("mean", "std", "q01", "q99")
    for field in fields:
        array = np.asarray(values.get(field))
        if array.shape != tuple(shape) or array.dtype.kind not in "fiu":
            raise ValueError(f"{name}.{field}: expected numeric statistics of shape {shape}")
        if not np.isfinite(array).all():
            raise ValueError(f"{name}.{field}: statistics must be finite")
        arrays[field] = array
    if (arrays["std"] < 0).any():
        raise ValueError(f"{name}: std must be nonnegative")
    if (arrays["q01"] > arrays["q99"]).any() or (extrema and (arrays["min"] > arrays["max"]).any()):
        raise ValueError(f"{name}: reversed statistics bounds")


def validate_cached_stats(dataset_path: Path | str, embodiment_tag: EmbodimentTag) -> dict:
    """Read-only validation of absolute and relative caches; never scan parquet.

    DLC calls this before torchrun and again in DatasetFactory. When prepared
    statistics are required, training skips both native generation functions, so
    a missing, corrupt or incompatible cache cannot trigger a full-data scan.
    """
    meta = Path(dataset_path) / "meta"
    try:
        info = json.loads((meta / "info.json").read_text())
        stats = json.loads((meta / "stats.json").read_text())
        if not isinstance(stats, dict):
            raise ValueError("expected an absolute statistics object")
        features = info["features"]
        lowdim = [name for name, value in features.items() if "float" in value["dtype"]]
        stale = _stale_features(stats, features, lowdim)
        if stale:
            raise ValueError(f"missing or stale absolute statistics: {stale}")
        for name in lowdim:
            _validate_feature(name, features[name], stats[name])

        action = MODALITY_CONFIGS[embodiment_tag.value]["action"]
        relative_keys = [
            key
            for key, config in zip(action.modality_keys, action.action_configs or [])
            if config.rep == ActionRepresentation.RELATIVE
        ]
        if relative_keys:
            relative = json.loads((meta / "relative_stats.json").read_text())
            modality = json.loads((meta / "modality.json").read_text())
            if not isinstance(relative, dict):
                raise ValueError("expected a relative statistics object")
            fingerprints = relative.get(STATS_FINGERPRINTS_KEY, {})
            if not isinstance(fingerprints, dict):
                raise ValueError("invalid relative statistics fingerprints")
            for key in relative_keys:
                expected = _compute_relative_action_fingerprint(embodiment_tag, key)
                if fingerprints.get(key) != expected:
                    raise ValueError(f"missing or stale relative statistics fingerprint: {key}")
                binding = modality["action"][key]
                shape = [len(action.delta_indices), binding["end"] - binding["start"]]
                # Imported H40 percentiles do not claim unavailable extrema.
                _validate_feature(key, {"shape": shape}, relative.get(key), extrema=False)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(
            f"Prepared statistics required for {dataset_path}: {exc}. "
            "Run the DLC launcher with --prepare-data or repair statistics outside torchrun. "
            "Automatic statistics recomputation is disabled for this training run."
        ) from exc
    return {"absolute_features": len(lowdim), "relative_actions": len(relative_keys)}


def _backup_original(path: Path, contents: bytes) -> None:
    """Keep an exact, atomically published copy before modifying source metadata."""
    if path.exists():
        if path.read_bytes() != contents:
            raise ValueError(f"Unexpected contents in statistics backup: {path}")
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb", dir=path.parent, prefix=".stats-backup-", delete=False
        ) as f:
            temporary = Path(f.name)
            f.write(contents)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def prepare_stats(dataset_path: Path | str) -> dict:
    """Validate all floating features and import missing native fingerprints once.

    All nodes may call this concurrently on a shared mount. The lock covers both
    validation and atomic publication. Statistics values and dataset paths stay
    unchanged, including when resuming an existing native training checkpoint.
    """
    dataset_path = Path(dataset_path).resolve()
    meta = dataset_path / "meta"
    with (meta / ".gr00t_stats_prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        info_bytes = (meta / "info.json").read_bytes()
        stats_path = meta / "stats.json"
        stats_bytes = stats_path.read_bytes()
        info = json.loads(info_bytes)
        stats = json.loads(stats_bytes)
        if not isinstance(info, dict) or not isinstance(info.get("features"), dict):
            raise ValueError(f"{meta / 'info.json'}: expected feature metadata")
        if not isinstance(stats, dict):
            raise ValueError(f"{stats_path}: expected a statistics object")
        features = {
            name: metadata
            for name, metadata in info["features"].items()
            if "float" in metadata.get("dtype", "")
        }
        if not features:
            raise ValueError(f"{dataset_path}: no floating features")
        fingerprints = stats.get(STATS_FINGERPRINTS_KEY, {})
        if not isinstance(fingerprints, dict):
            raise ValueError(f"{stats_path}: invalid {STATS_FINGERPRINTS_KEY}")
        missing = {}
        for name, metadata in features.items():
            _validate_feature(name, metadata, stats.get(name))
            expected = _compute_stats_fingerprint(name, metadata)
            if name in fingerprints:
                if fingerprints[name] != expected:
                    raise ValueError(
                        f"{name}: fingerprint mismatch; recompute statistics separately"
                    )
            else:
                missing[name] = expected

        report = {
            "dataset_path": str(dataset_path),
            "float_features": len(features),
            "imported_features": sorted(missing),
            "status": "imported" if missing else "ready",
        }
        if not missing:
            return report

        checksum = hashlib.sha256(stats_bytes).hexdigest()
        backup = meta / f"stats.before_gr00t_{checksum}.json"
        _backup_original(backup, stats_bytes)
        provenance = {
            **report,
            "method": "validated_existing_dataset_statistics_without_parquet_recomputation",
            "imported_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_stats_sha256": checksum,
            "info_sha256": hashlib.sha256(info_bytes).hexdigest(),
            "backup": backup.name,
        }
        _dump_stats_cache_atomic(meta / "gr00t_stats_import.json", provenance)
        stats[STATS_FINGERPRINTS_KEY] = {**fingerprints, **missing}
        _dump_stats_cache_atomic(stats_path, stats)
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--embodiment-tag")
    parser.add_argument("--modality-config-path", type=Path)
    args = parser.parse_args()
    try:
        if args.modality_config_path:
            sys.path.insert(0, str(args.modality_config_path.resolve().parent))
            importlib.import_module(args.modality_config_path.stem)
        report = prepare_stats(args.dataset_path)
        if args.embodiment_tag:
            cached = validate_cached_stats(
                args.dataset_path, EmbodimentTag.resolve(args.embodiment_tag)
            )
            print(
                f"Statistics cache verified: {cached['absolute_features']} absolute features, "
                f"{cached['relative_actions']} relative actions; no parquet scan"
            )
    except (OSError, ValueError) as exc:
        raise SystemExit(
            f"Statistics preflight failed: {exc}\n"
            "Repair or compute dataset statistics outside torchrun before training."
        ) from exc
    print(
        f"Statistics {report['status']}: {report['float_features']} float features; "
        f"imported {len(report['imported_features'])} fingerprints; "
        f"no parquet scan ({report['dataset_path']})"
    )


if __name__ == "__main__":
    main()
