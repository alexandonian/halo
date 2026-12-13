"""Fetch llama.cpp's LoRA converter at the pinned commit (`converter.json`): the source tarball by URL or from a local
file, its sha256 checked, and only the converter's files taken out of it, each checked, into the ignored `.converter/`."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
FOLDER = ".converter"  # Under ROOT. `adapter.convert` runs FOLDER/convert_lora_to_gguf.py, after `fetch(verify_only=True)`.


def fetch(source=None, *, verify_only=False):
    """The pinned files in `ROOT/FOLDER`, taken from the tarball `source` (a URL or a path; the pin's URL if None) when the
    folder is not there. Either way the folder must then hold the pinned files, each with its sha256, and no other file or link
    (the converter's own folder is first on its import path, so a stray module there would run). With `verify_only`
    nothing is fetched or written. A folder that does not verify is left untouched."""
    pin = json.loads((ROOT / "converter.json").read_text())
    folder = ROOT / FOLDER
    if not verify_only and not folder.exists():
        if "://" in (source := source or pin["url"]):
            with urlopen(source, timeout=60) as response:
                data = response.read()
        else:
            data = Path(source).read_bytes()
        if hashlib.sha256(data).hexdigest() != pin["sha256"]:
            raise ValueError(f"Checksum mismatch: {source} is not llama.cpp's tarball at {pin['commit']}; nothing written")
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:  # Read member by member, never extracted as the tarball says.
            files = {member.name.partition("/")[2]: tar.extractfile(member).read() for member in tar
                     if member.isfile() and member.name.partition("/")[2] in pin["files"]}
        for name, checksum in pin["files"].items():
            if hashlib.sha256(files.get(name, b"")).hexdigest() != checksum:
                raise ValueError(f"Checksum mismatch: {name} in {source}; nothing written")
        for name, data in files.items():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(data)
    walk = [*folder.rglob("*")] if folder.is_dir() else []
    found = {str(p.relative_to(folder)) for p in walk if not p.is_dir()}
    links = sorted(str(p.relative_to(folder)) for p in walk if p.is_symlink())  # a link's target is not the pinned file's
    if found != set(pin["files"]) or links:
        raise ValueError(f"{folder} does not hold the pinned converter alone (missing: {sorted(pin['files'].keys() - found)[:3]}, "
                         f"extra: {sorted(found - pin['files'].keys())[:3]}, links: {links[:3]}); fetch it before the GPU run")
    for name, checksum in pin["files"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch: {FOLDER}/{name} is not the pinned converter's; left untouched")
    print(f"Verified {len(pin['files'])} converter files at llama.cpp {pin['commit']} ({pin['release']})", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", help="The tarball's URL or local path (default: the pinned URL)")
    parser.add_argument("--verify-only", action="store_true", help="Check the existing files without fetching or writing")
    args = parser.parse_args()
    try:
        fetch(args.source, verify_only=args.verify_only)
    except (OSError, ValueError, tarfile.TarError) as error:
        raise SystemExit(str(error))
