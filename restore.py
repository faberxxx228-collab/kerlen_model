"""Restore a private Kerlen release using Python 3.12 and authenticated gh."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
REPO = "faberxxx228-collab/kerlen_model"
TAG = "kerlen-4b-001"


def valid(path, spec):
    if not path.is_file() or path.stat().st_size != spec["size"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == spec["sha256"]


def fetch(cache, name, spec):
    if Path(name).name != name:
        raise ValueError(name)
    path = cache / name
    if not path.exists():
        print("Downloading", name, flush=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            subprocess.run(["gh", "release", "download", TAG, "--repo", REPO,
                            "--pattern", name, "--dir", tmp], check=True)
            candidate = Path(tmp) / name
            if not valid(candidate, spec):
                raise ValueError("Invalid download: " + name)
            candidate.rename(path)
    elif not valid(path, spec):
        raise ValueError("Corrupt cache file: " + str(path))
    return path


def restore(group, spec, cache, dest, verify):
    archive = None
    for name, info in spec["files"].items():
        target = dest / name
        if not target.resolve().is_relative_to(dest.resolve()) or target.is_symlink():
            raise ValueError(name)
        if valid(target, info):
            continue
        if verify or target.exists():
            raise ValueError("Missing or different file (will not overwrite): " + str(target))
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / "data"
            with staged.open("xb") as out:
                if "parts" in info:
                    for part, details in sorted(info["parts"].items()):
                        with fetch(cache, part, details).open("rb") as src:
                            shutil.copyfileobj(src, out, 4*1024**2)
                else:
                    if archive is None:
                        archive = fetch(cache, group + ".zip", spec["archive"])
                    with zipfile.ZipFile(archive) as z, z.open(name) as src:
                        shutil.copyfileobj(src, out, 4*1024**2)
            if not valid(staged, info):
                raise ValueError("SHA-256 mismatch: " + name)
            os.link(staged, target)
    print(group, len(spec["files"]), "files verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Include datasets and checkpoints")
    parser.add_argument("--verify", action="store_true", help="Check restored files without downloading")
    parser.add_argument("--cache", type=Path, default=ROOT/".release-cache")
    parser.add_argument("--dest", type=Path, default=ROOT)
    args = parser.parse_args()
    manifest = json.loads((ROOT/"artifacts.json").read_bytes())
    if not args.verify:
        args.cache.mkdir(parents=True, exist_ok=True)
        (args.dest/"logs").mkdir(parents=True, exist_ok=True)
    for group in ("adapters", "qwen", "datasets", "checkpoints"):
        if args.all or group in ("adapters", "qwen"):
            restore(group, manifest[group], args.cache, args.dest, args.verify)


if __name__ == "__main__":
    main()
