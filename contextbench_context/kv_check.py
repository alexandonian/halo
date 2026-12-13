"""A model-free bookkeeping reference, scored by the pinned ContextBench grader."""

import json
from pathlib import Path
import re
import tempfile

from score import ROOT, run_episode
from contextbench.stream import ADVANCE_MARKER

SET, GET = r"^SET (\S+) = (.+)$", r"^GET (\S+)$"  # Shared with policies.KV.


class KVStore:
    """Keep only observed SET values in an external table; never read reference data."""

    def __init__(self):
        self.values = {}

    def __call__(self, messages):
        text = messages[-1]["content"]
        self.values.update(re.findall(SET, text, re.MULTILINE))
        answers = [f"<<<ANSWER key={key}>>>\n{self.values[key]}\n<<<ANSWER END>>>"
                   for key in re.findall(GET, text, re.MULTILINE)]
        return "\n".join(answers + [ADVANCE_MARKER])


def run_kv(seed, out_dir):
    """Generate a fresh training instance; give its references only to the grader."""
    split = json.loads((ROOT / "split.json").read_text())
    if seed not in split["train"]["seeds"]:
        raise ValueError("The offline check uses training seeds only")
    return run_episode("kv_store", seed, KVStore(), out_dir,
                       parameters=dict(records=240, records_per_chunk=10, value_words=24, queries=24))


if __name__ == "__main__":
    runs = ROOT / ".runs"
    runs.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=runs)) / "kv"
    seed = json.loads((ROOT / "split.json").read_text())["train"]["seeds"][0]
    print(json.dumps({"out_dir": str(out), **run_kv(seed, out)}, indent=2))
