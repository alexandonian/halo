"""Write SFT rows from the ideal policies' training episodes, and from recorded episodes that scored full marks: one file.

A `live_start` row's context is a live, unedited one: a run in which nothing is ever edited (every turn
answers the marker, no call) shows the policy every chunk so far, verbatim and with no call, and the row's
target is the policy's own answer to that context: a first call. A `live_after` row is the state right after
that call: a run that answers the marker until turn k and the policy's answers from k on, read one step after
its call, with the policy's answer to the call's result as the target. A `policy` row is a turn of the policy's
own run (its calls are in the context to copy): one in every `thin`, every query's own call (the kv lookup, the log
message lookup, the log count cell) and every answer to a query. A `recorded` row is one request of an episode a model
played (`score.py --split train`, a provider's teacher at `--api-model` say) that scored 1.0: the context as it was sent, and
the model's reply, unless the harness refused it or it was cut at its cap. Rows come from training seeds only, and with
`--thinking` a reply's reasoning is in its think block.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import statistics
import subprocess
import sys

from context_env import FIXED, TOOL, WORDING, refusal, tool_call, use_wording
from halo import reserve_for
from policies import POLICIES
from score import ROOT, SCRIPTED, admitted, run_episode, sent_sha256, stub_model, thinking as switch
from contextbench.stream import ADVANCE_MARKER
from contextbench.tokens import count_tokens  # After score, which puts it on the path.
from token_count import SWITCH, loss_span, qwen_counter, qwen_tokenizer, template_form

# The SFT run's max_length (its sft.yaml). The trainer cuts a row past it, target first.
MAX_LENGTH = 24576
# A policy row is kept when its place in its episode is a multiple of THIN, when its target answers a query, or when
# its target is the call that answers one (`query_call`). Odd, so that calls (even turns) and replies (odd turns) both
# stay. The share of the call targets that are first calls is in the README, as measured, not claimed here.
THIN = 23


def target_kind(messages):
    """What a row's last message is: a `first_call` (no call earlier in its messages), a `copied_call` (one is
    there to copy), the `marker` alone, or any other text, an `answer`."""
    reply = messages[-1]
    if reply.get("tool_calls"):
        return "copied_call" if any(m.get("tool_calls") for m in messages[:-1]) else "first_call"
    return "marker" if reply["content"] == ADVANCE_MARKER else "answer"


def query_call(family, messages):
    """Whether a row's target is the call a policy makes in answer to a query: a call, made to an op that holds one.
    The stream flags no op as a query; it gives each op's text (`GET key` or `QUERY n: ...` in the body), which the
    policies already read: `work(op)` is the lookup or count that query needs, and nothing for a batch."""
    return bool(messages[-1].get("tool_calls") and POLICIES[family]().work(messages[-2]["content"]))


def reply_of(transition):
    """The reply a transition's model gave, as the context stores it: a call is the message before its result; text is the
    last message, or, when its fenced code ran as the turn's call, the one before that call and its result. A text the cell
    changed is not there to read, and is refused."""
    action, context = transition["action"], transition["context"]
    if isinstance(action, dict) and "name" in action:
        return context[-2]
    reply = context[-1 if transition["output"] is None else -3]
    said = action if isinstance(action, str) else action.get("text") or ""
    if reply["role"] != "assistant" or reply["content"] != said or reply.get("tool_calls"):
        raise ValueError("the reply's fenced python ran and its cell changed the reply, so the context no longer holds it")
    return reply


def recorded(run, thinking):
    """The task rows of a run folder (`score.py --out`), each with its episode's first transition if it scored 1.0, once
    every one is shown to be a context-mode episode at a training seed, with `thinking` as the rows have it, sent the head's
    tool: a ValueError otherwise, before anything is made."""
    tasks = [row for row in map(json.loads, (Path(run) / "results.jsonl").read_text().splitlines()) if row["kind"] == "task"]
    for task in tasks:
        name = f"{run}: {task['family']} seed {task['seed']}"
        try:
            split = admitted(task["family"], task["seed"])
        except ValueError as error:
            split = str(error)
        if split != "train":  # A release, held-out, development or fresh seed: refused, whatever the episode scored.
            raise ValueError(f"{name} is not a training seed ({split}): rows come from training seeds only")
        if task["mode"] != "context" or task["thinking"] != switch({SWITCH: thinking}):
            raise ValueError(f"{name} ran {task['mode']} mode with thinking {task['thinking']}, and these rows are context "
                             f"mode with thinking {switch({SWITCH: thinking})}")
        if task["reward"] == 1:
            with (Path(run) / f"{task['family']}-{task['seed']}" / "transitions.jsonl").open() as lines:
                first = json.loads(lines.readline())
            if sent_sha256("context", first["observation"]) != task["sent_sha256"]:
                raise ValueError(f"{name} was not sent the head's tool: its text hash is not this head's for its first request")
    return tasks


def acts_from(policy, k):
    """A model that answers the marker, as a live model that does nothing does, except for its calls number k and k + 1
    (from 0): the policy's call at turn k and its answer to the call's result. A row reads the observation at that
    second call, so nothing the model does after it matters to a row, and doing nothing keeps the episode short."""
    calls = itertools.count()
    return lambda messages: policy(messages) if k <= next(calls) <= k + 1 else stub_model(messages)


def write_rows(out_dir, families=None, seeds=None, *, scripted=False, thin=THIN, thinking=False, runs=(), wording=None):
    """Run `run_episode(mode="context")` per family and seed and turn transitions into rows; then read the episodes of the
    run folders `runs` and turn each request of each one that scored 1.0 into a `recorded` row, but a refused or cut reply's.
    The policies' rows come by default only when no run folder is named. A wording applies through `use_wording`
    before any episode; it cannot be applied to recorded episodes, whose requests were already sent.

    A row holds the messages the policy saw, then its turn as the assistant message (a `run_code` tool call or
    its text), in the shape the model's chat template takes: a tool call's arguments are a mapping, where `LocalModel`
    sends the server the OpenAI form, a JSON string, which the server parses before it renders. Only that last message
    is marked for the loss. Three kinds, each
    from its own episodes:
    - `live_start`: `stub_model` (the marker every turn) answers; the row's turn is the policy's answer to each
      observation, a first call.
    - `policy`: the policy's own run; the row's turn is the policy's own. One row in every `thin`, every
      call that answers a query and every answer to one.
    - `live_after`: for each `live_start` row, at turn k, one episode in which the model answers the marker until
      turn k and gives the policy's answers from k on; the row is the observation one step after the call (turn
      k + 1), and its turn the policy's answer to the call's result.
    A row over `MAX_LENGTH` is dropped, and counted. With the real tokenizer, each row's span is checked too: the
    prompt must be a token prefix of the whole row, so the loss starts where the prompt ends. With `thinking` the count,
    the span and the policies' episodes (their reserve) are the template's with thinking on.
    """
    if wording is not None and runs:
        raise ValueError("--wording cannot be used with --episodes: recorded requests must stay as sent")
    use_wording(wording)
    condition = dict(WORDING) if wording is not None else {}
    split = json.loads((ROOT / "split.json").read_text())
    families = (split["train"]["families"] if not runs else []) if families is None else families
    seeds = split["train"]["seeds"] if seeds is None else seeds
    if not set(families) <= set(split["train"]["families"]) or not set(seeds) <= set(split["train"]["seeds"]):
        raise ValueError("Rows come from training families and training seeds only")
    runs = [(Path(run), task) for run in runs for task in recorded(run, thinking)]
    tokenizer = None if scripted else qwen_tokenizer()
    count = (lambda messages: count_tokens(messages)[0]) if scripted else qwen_counter(tokenizer, thinking=thinking)
    out, tokens, episodes, largest, unsplit = Path(out_dir), [], [], {"tokens": 0}, []
    counter = getattr(count, "label", SCRIPTED)  # What every episode's `context_counter` says, as it counts with `count`.
    targets = Counter()
    out.mkdir(parents=True)
    with (out / "rows.jsonl").open("x") as rows, (out / "meta.jsonl").open("x") as meta:

        def write(messages, where, source=None):
            """One row, unless it is over `MAX_LENGTH`: written, with its meta line (and `source`, a recorded row's model),
            counted, and its loss span checked. Whether it was written."""
            nonlocal largest
            length = count(messages)
            if length > MAX_LENGTH:
                return False
            rows.write(json.dumps({**where, **condition, "messages": messages,
                                   "loss_mask": [0] * (len(messages) - 1) + [1],
                                   "tools": [{"type": "function", "function": TOOL}]}) + "\n")
            meta.write(json.dumps({"row": len(tokens), **where, **condition, **(source or {})}) + "\n")
            tokens.append(length)
            targets[where["family"], where["kind"], target_kind(messages)] += 1
            largest = max(largest, {"tokens": length, **where}, key=lambda r: r["tokens"])
            if tokenizer is not None and loss_span(tokenizer, messages, thinking) is None:
                unsplit.append(where)
            return True

        def play(family, seed, kind, model, after=None):
            """Run one episode and write its rows; return the turns of the rows written."""
            folder = out / "episodes" / "-".join(str(part) for part in (family, seed, kind, after) if part is not None)
            result = run_episode(family, seed, model, folder, mode="context", counter=count, reserve=reserve_for(thinking))
            before, dropped, written = len(tokens), 0, []
            lines = (folder / "transitions.jsonl").read_text().splitlines()
            for turn, line in enumerate(lines):
                transition = json.loads(line)
                observation = transition["observation"]
                if kind == "live_start":  # The policy's answer, stored as the context stores a turn: a call is numbered by
                    action = POLICIES[family]()(observation)  # the rows the Environment holds, and the notice (row FIXED, once
                    held = observation[FIXED]["content"]  # the context has crossed a mark) is not one of them.
                    held = len(observation) - (isinstance(held, str) and held.startswith("<system-reminder>"))
                    reply = {"role": "assistant", "content": "",
                             "tool_calls": [tool_call(f"call-{held}", action["arguments"])]}
                else:
                    try:
                        reply = reply_of(transition)
                    except ValueError as error:
                        raise ValueError(f"{family} seed {seed} turn {turn}: {error}") from error
                messages = template_form(observation + [reply])  # The tool calls' arguments are mappings, as the template takes them.
                if kind == "policy" and (turn + 1) % thin and target_kind(messages) != "answer" and not query_call(family, messages):
                    continue
                if kind == "live_after" and turn != after + 1:
                    continue
                if write(messages, {"family": family, "seed": seed, "turn": turn, "kind": kind}):
                    written.append(turn)
                else:
                    dropped += 1
            episodes.append({"family": family, "seed": seed, "kind": kind, **({} if after is None else {"after": after}),
                             "reward": result["reward"], "turns": len(lines), "overflow": result["overflow"],
                             "rows": len(tokens) - before, "dropped": dropped})
            return written

        for family in families:
            for seed in seeds:
                live = play(family, seed, "live_start", stub_model)
                play(family, seed, "policy", POLICIES[family]())
                for k in live:
                    play(family, seed, "live_after", acts_from(POLICIES[family](), k), after=k)
        for run, task in runs:  # Each request of an episode that scored full marks is a row; any other episode gives none.
            folder, source = run / f"{task['family']}-{task['seed']}", {"model": task["model"]}
            lines = (folder / "transitions.jsonl").read_text().splitlines() if task["reward"] == 1 else []
            before, dropped = len(tokens), 0
            for turn, transition in enumerate(map(json.loads, lines)):
                action = transition["action"]  # A reply cut at its cap, or a call the harness refused, is no row's target.
                if isinstance(action, dict) and ("reply_cap" in action or "name" in action and
                                                 refusal(action["name"], action.get("arguments"), action.get("error"))):
                    continue
                try:
                    messages = template_form(transition["observation"] + [reply_of(transition)])
                except ValueError as error:
                    raise ValueError(f"{folder} turn {turn}: {error}") from error
                dropped += not write(messages, {"family": task["family"], "seed": task["seed"], "turn": turn,
                                                "kind": "recorded"}, source)
            episodes.append({"family": task["family"], "seed": task["seed"], "kind": "recorded", **source,
                             "reward": task["reward"], "turns": len(lines), "overflow": task["overflow"],
                             "rows": len(tokens) - before, "dropped": dropped})
    by_target = {}
    for (family, kind, what), n in sorted(targets.items()):
        by_target.setdefault(family, {}).setdefault(kind, {})[what] = n
    return {"path": str(out / "rows.jsonl"), "meta": str(out / "meta.jsonl"), "rows": len(tokens),
            "bytes": (out / "rows.jsonl").stat().st_size, "targets": by_target,
            "tokens_per_row": {"min": min(tokens), "median": statistics.median(tokens), "max": max(tokens)} if tokens else None,
            "largest_row": largest, "counter": counter, "episodes": episodes, **condition,
            "loss_span": None if scripted else {"checked": len(tokens),
                                                "passed": len(tokens) - len(unsplit), "failures": unsplit}}


def trainer_row(row, family, seeds, condition):
    """Check the source row before stripping metadata for Halo's trainer."""
    if row["family"] != family or row["seed"] not in seeds:
        raise ValueError(f"Row is outside {family} and the requested training seeds")
    if row["loss_mask"] != [0] * (len(row["messages"]) - 1) + [1]:
        raise ValueError("Row has a loss mask other than its last message")
    for message in row["messages"]:
        for call in message.get("tool_calls") or []:
            if not isinstance(call["function"]["arguments"], dict):
                raise ValueError("Row has tool-call arguments that are not a mapping")
    if {k: row.get(k) for k in ("wording", "wording_sha256")} != condition:
        raise ValueError("Row does not record the requested wording")
    return {"messages": row["messages"], "tools": row["tools"]}


def trainer_rows(args):
    """Reuse the row command once per family and wording, bounding each process's memory."""
    if args.episodes:
        raise ValueError("--trainer uses scripted policies, not --episodes")
    split = json.loads((ROOT / "split.json").read_text())["train"]
    families = split["families"] if args.families is None else args.families
    seeds = split["seeds"] if args.seeds is None else args.seeds
    if not set(families) <= set(split["families"]) or not set(seeds) <= set(split["seeds"]):
        raise ValueError("Rows come from training families and training seeds only")
    args.out.mkdir(parents=True)
    path, count, digest = args.out / "rows.jsonl", 0, hashlib.sha256()
    with path.open("xb") as output:
        for index, wording in enumerate([args.wording, *args.also_wording]):
            use_wording(wording)
            condition = dict(WORDING)
            for family in families:
                folder = args.out / f"{index}-{family}"
                command = [sys.executable, *(["-S"] if sys.flags.no_site else []), "-B", str(ROOT / "sft_rows.py"),
                           "--out", str(folder), "--families", family, "--seeds", *map(str, seeds),
                           "--thin", str(args.thin)]
                if args.scripted_counter:
                    command.append("--scripted-counter")
                if args.thinking:
                    command.append("--thinking")
                if wording is not None:
                    command.extend(["--wording", str(wording)])
                with (args.out / f"{index}-{family}.json").open("x") as log:
                    subprocess.run(command, stdout=log, check=True)
                summary = json.loads((args.out / f"{index}-{family}.json").read_text())
                policy = [e for e in summary["episodes"] if e["kind"] == "policy"]
                if sorted(e["seed"] for e in policy) != sorted(seeds) or any(
                        e["reward"] != 1 or e["overflow"] is not None for e in policy):
                    raise ValueError(f"{family}: policy episodes did not all score 1.0 without overflow")
                if summary["loss_span"] is not None and (summary["loss_span"]["failures"] or
                                                          summary["loss_span"]["checked"] != summary["rows"]):
                    raise ValueError(f"{family}: row loss-span check failed")
                with (folder / "rows.jsonl").open() as rows:
                    for line in rows:
                        data = (json.dumps(trainer_row(json.loads(line), family, seeds, condition)) + "\n").encode()
                        output.write(data)
                        digest.update(data)
                        count += 1
    return {"path": str(path), "rows": count, "sha256": digest.hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / ".runs" / datetime.now(timezone.utc).strftime("rows-%Y%m%dT%H%M%SZ"))
    parser.add_argument("--families", nargs="+", help="Default: every training family")
    parser.add_argument("--seeds", nargs="+", type=int, help="Default: every training seed")
    parser.add_argument("--thin", type=int, default=THIN, help="Keep every THIN-th policy row of an episode, every call that answers a query and every answer to one; 1 keeps all")
    parser.add_argument("--scripted-counter", action="store_true",
                        help="Count with ContextBench's character estimate; makes no Qwen token claim")
    parser.add_argument("--thinking", action="store_true", help="Rows with the chat template's thinking on: a reply's "
                        "reasoning in its think block, under the loss; recorded episodes must have run so")
    parser.add_argument("--wording", type=Path, metavar="FILE", help="Render the policies' episodes under this wording; "
                        "record its name and sha256 in rows, meta and summary; refuses with --episodes")
    parser.add_argument("--trainer", action="store_true", help="Export only messages and tools, checking each row; "
                        "run one family per process, in order")
    parser.add_argument("--also-wording", type=Path, nargs="+", default=[], metavar="FILE",
                        help="With --trainer, append the same families under each additional wording")
    parser.add_argument("--episodes", nargs="+", type=Path, default=(), metavar="RUN",
                        help="Run folders of recorded episodes (score.py --out): each request of each one that scored 1.0 "
                        "is a row, but one whose reply was refused or cut at its cap. With them, the policies' rows come "
                        "only for --families named")
    args = parser.parse_args()
    if args.thin < 1:
        parser.error("--thin must be a whole number of at least 1")
    if args.also_wording and not args.trainer:
        parser.error("--also-wording requires --trainer")
    try:
        summary = trainer_rows(args) if args.trainer else write_rows(
            args.out, args.families, args.seeds, scripted=args.scripted_counter, thin=args.thin,
            thinking=args.thinking, runs=args.episodes, wording=args.wording)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2))
