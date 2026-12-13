"""Fetch the pinned ContextBench source subset; verify before writing each file."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
VOCABULARY = "o200k_base.tiktoken"  # Where the vocabulary goes under `.contextbench/`.


def fetch(*, verify_only=False, vocabulary=False):
    """The pinned sources, and with `vocabulary` the public o200k_base file ContextBench counts tokens with (`eval.py`'s
    image has no tiktoken to hold it: `token_count.o200k` builds the encoder from it)."""
    pin = json.loads((ROOT / "contextbench.json").read_text())
    sources = {name: (f"https://raw.githubusercontent.com/RulinShao/ContextBench/{pin['commit']}/{name}", checksum)
               for name, checksum in pin["files"].items()}
    if vocabulary:
        sources[VOCABULARY] = (pin["vocabulary"]["url"], pin["vocabulary"]["sha256"])
    for name, (url, checksum) in sources.items():
        target = ROOT / ".contextbench" / name
        if target.exists():
            data = target.read_bytes()
        else:
            if verify_only:
                raise FileNotFoundError(f"Missing source: {name}; fetch before the GPU run")
            with urlopen(url, timeout=30) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch: {name}; left untouched")
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    print(f"Verified {len(pin['files'])} source files at {pin['commit']}" + (" and the o200k vocabulary" if vocabulary else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true",
                        help="Check existing sources without downloading or writing")
    fetch(verify_only=parser.parse_args().verify_only)
