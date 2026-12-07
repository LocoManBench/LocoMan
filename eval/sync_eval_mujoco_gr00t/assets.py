"""Check the meshes and textures referenced by the selected benchmark scenes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

from eval.sync_eval_mujoco.paths import ROOT, DEFAULT_EVAL_ROOT, dataset_file


def extractors():
    active = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            if proc.joinpath('comm').read_text().strip() not in {'unzip', '7z', '7za', 'tar', 'bsdtar'}:
                continue
            cwd = proc.joinpath('cwd').resolve()
            paths = [os.readlink(fd) for fd in proc.joinpath('fd').iterdir()]
            if cwd == ROOT or any(p.startswith(str(ROOT / 'mujoco')) for p in paths):
                active.append(int(proc.name))
        except (OSError, PermissionError):
            continue
    return active


def wait_for_extraction(wait=True):
    while active := extractors():
        if not wait:
            raise RuntimeError(f"Scene extraction still running, PIDs {active}; use --wait-assets")
        print(f"Waiting for scene asset extraction, PIDs {active}", flush=True)
        time.sleep(20)


def inspect_xml(path):
    root = ET.parse(path).getroot()
    files = set()
    for element in root.iter():
        if element.get('file'):
            files.add(os.path.abspath(path.parent / element.get('file')))
    return files


def verify_assets(scenes, *, eval_root=DEFAULT_EVAL_ROOT, verify_hashes=True):
    manifest = json.loads(dataset_file(eval_root, "asset_manifest.json").read_text())
    with ThreadPoolExecutor(max_workers=8) as pool:
        files = set().union(*pool.map(inspect_xml, scenes))
    def check(name):
        path = Path(name)
        try:
            entry = manifest[str(path.relative_to(ROOT))]
            if path.stat().st_size != entry["bytes"]:
                return dict(path=name, error="size mismatch")
            if verify_hashes:
                with path.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                        return dict(path=name, error="sha256 mismatch")
        except (OSError, KeyError, ValueError) as error:
            return dict(path=name, error=str(error))
    with ThreadPoolExecutor(max_workers=8) as pool:
        errors = [error for error in pool.map(check, files) if error]
    return dict(scenes=len(scenes), assets=len(files), ready=not errors, errors=errors)
