"""Score one model on fresh ContextBench tasks and print its score under two prompts: one command, run from this folder in Halo's public image.

    python3 eval.py --model REPO[@REVISION] --seed 1 --out /tmp/eval-1

`--seed S` is any integer, the judges' choice: it makes `--per-family` tasks (default 1) of each of the four families, at
`score.PARAMETERS`' sizes, in context mode, at the window and the greedy decoding the launcher uses, thinking off (`--thinking` turns it on, under both
prompts). Each task's own seed is made
from (S, family, index) and is one no list of split.json holds, so no S makes a release seed. The model is loaded from the Hub by
id and revision into this process (`transformers_model.py`) once, and scores the same tasks under each prompt in `PROMPTS`: the plain
guide, as a run with no wording file reads it (the headline), then the general recipe (`wording/general-recipe.json`).
Nothing is installed, uploaded or asked of an account, and the only downloads are the model and ContextBench's pinned public files,
o200k vocabulary included. Everything written goes under `--out`, outside this folder.
Standard output is one line for each prompt, the headline's first: the prompt, the reward (0 to 1, the mean over the episodes),
each family's, the model, the seed and the window; progress goes to standard error, and `--out/eval.json` has the same fields
and each episode's row."""

import sys

sys.dont_write_bytecode = True  # This folder takes no output.

import argparse
import contextlib
import json
import os
from pathlib import Path

import code_runner
import fetch_contextbench

ROOT = Path(__file__).resolve().parent
# The prompts every model is scored under, the headline first: its name, and the wording file it reads (None: the plain guide, as it is sent).
PROMPTS = (("plain-guide", None), ("general-recipe", ROOT / "wording" / "general-recipe.json"))
for name in ("HF_HUB_DISABLE_IMPLICIT_TOKEN", "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK"):  # No token and no report leave with a download.
    os.environ.setdefault(name, "1")


def use_o200k():
    """ContextBench's counter and graders count with tiktoken's o200k_base if it is installed. The image has none: hand them
    the encoder `token_count.o200k` builds from the pinned vocabulary, which counts the same (`encoder_name()` then reads
    `tiktoken:o200k_base` and a grader reports `tokens_verified` 1) in place of their `len // 3` estimate."""
    import token_count
    from contextbench import tokens
    tokens._ENCODER = token_count.o200k(ROOT / ".contextbench" / fetch_contextbench.VOCABULARY)
    tokens._ENCODER_NAME = "o200k_base"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", metavar="REPO[@REVISION]", help="The Hub id of the model, and the revision to load, or a folder of its files")
    parser.add_argument("--seed", type=int, required=True, help="Any integer: the seed each task's own is made from")
    parser.add_argument("--per-family", type=int, default=1, metavar="N", help="Tasks of each family (default 1)")
    parser.add_argument("--out", type=Path, required=True, help="A new folder outside this one, for the episodes and eval.json")
    parser.add_argument("--cells", choices=["auto", *code_runner.MODES], default="auto",
                        help="How a cell is confined: bwrap (namespaces), local (Landlock, where the host allows no "
                        "namespace), or auto, the first of the two this host allows (default)")
    parser.add_argument("--stub", action="store_true", help="Offline plumbing only: no model, a scripted reply")
    parser.add_argument("--thinking", action="store_true", help="The chat template's thinking on, as score.py --thinking")
    args = parser.parse_args(argv)
    if args.stub == bool(args.model):
        parser.error("give --model, or --stub for the offline run, and not both")
    if args.per_family < 1:
        parser.error("--per-family is at least 1")
    out = args.out.resolve()
    if out.exists() or ROOT in out.parents:
        parser.error("--out must be a new folder outside the repository")
    with contextlib.redirect_stdout(sys.stderr):
        # Missing files are fetched and every file is checked against its pin, before `score` reads them. A model's run
        # takes the o200k vocabulary too: the image has no tiktoken, and `use_o200k` builds the count from the file.
        fetch_contextbench.fetch(vocabulary=bool(args.model))
    import score
    import token_count
    from context_env import TOOL, WORDING, use_wording
    from halo import WINDOW, reserve_for
    tasks = score.fresh_tasks(args.seed, args.per_family)
    try:
        for _, wording in PROMPTS:  # A bad wording file is refused here, before any episode.
            use_wording(wording)
        use_wording(None)
        code_runner.ISOLATION = code_runner.settle(args.cells, out / "cells")
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(f"{error}")
    name, _, revision = (args.model or "offline-stub").partition("@")
    revision = revision or None
    if args.stub:
        condition = score.STUB
        factory, counter = score.ContextStub, lambda messages: score.count_tokens(messages)[0]
    else:
        import transformers
        import transformers_model
        use_o200k()
        lm, tokenizer = transformers_model.load(name, revision)
        revision = getattr(lm.config, "_commit_hash", None) or revision  # What a Hub id with no revision resolved to.
        version = transformers.__version__
        factory = lambda: transformers_model.TransformersModel(lm, tokenizer, name, version=version, window=WINDOW, tools=[TOOL],
                                                               thinking=args.thinking)
        counter = token_count.qwen_counter(tokenizer, f"{name}@{revision} tokenizer and chat template of transformers "
                                           f"{version}, thinking {'on' if args.thinking else 'off'}", args.thinking)
        condition = {**score.STUB, "engine": "transformers", "engine_version": version, "quantisation": "bfloat16",
                     "thinking": score.thinking({token_count.SWITCH: args.thinking}), "tool_parser": "qwen3_coder"}
    thought = {"thinking": "on"} if args.thinking else {}  # Said only when on: a thinking-off run's output is as it was.
    result = {"metric": "ContextBench reward, 0 to 1, the mean over the episodes", "model": name, "revision": revision, "seed": args.seed,
              "window": WINDOW, **thought, "per_family": args.per_family, "cells": code_runner.ISOLATION,
              "budget_counter": score.encoder_name(), "results": {}}
    try:
        for prompt, wording in PROMPTS:
            use_wording(wording)
            episodes = out / "episodes" / prompt
            with contextlib.redirect_stdout(sys.stderr):
                rows = score.score_slice(episodes, factory, model_name=name, revision=revision, mode="context", counter=counter,
                                         reserve=reserve_for(args.thinking), condition=condition, split="fresh", tasks=tasks)
            summaries = {row["family"]: row["reward"] for row in map(json.loads, (episodes / "results.jsonl").read_text().splitlines())
                         if row["kind"] == "summary"}
            reward = summaries.pop("overall")
            result["results"][prompt] = {"reward": reward, "families": summaries, "episodes": len(rows),
                                         "wording_sha256": WORDING["wording_sha256"], "rows": rows}
            (out / "eval.json").write_text(json.dumps(result, indent=1) + "\n")  # After each prompt: a failure in the next keeps this one.
            print(f"prompt={prompt} reward={reward:.4f} " + " ".join(f"{family}={value:.4f}" for family, value in summaries.items())
                  + f" episodes={len(rows)} model={name} revision={revision} seed={args.seed} window={WINDOW}" + " thinking=on" * args.thinking,
                  flush=True)
    finally:
        use_wording(None)


if __name__ == "__main__":
    main()
