"""Generate only admitted seeds, run the existing Agent, and use official graders.

A run scores one split of split.json: `development` (the default), `held_out`, which is scored for evaluation
and never trained on, or `train`, whose episodes a teacher plays for rows (`sft_rows.py --episodes`). With `--seed`, it scores
the same fresh tasks as `eval.py`, in context or baseline mode. --model-folder selects the served model's identity and tokenizer
together; named LoRA and merged arms reuse this same loop and row writer (see README, Reproducing each row)."""

import argparse
import importlib
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlsplit

import adapter as lora
import code_runner
import gguf_files
from halo import Agent, WINDOW, RESERVE, reserve_for
from local_model import ApiModel, DEFAULT_REASONING_EFFORT, LocalModel, LLAMA, REASONING_EFFORTS, Spend, SpendCap, VLLM_VERSION, read_server
import token_count

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".contextbench"))
from contextbench import runner
from contextbench.graders import ContextSource, grade_run, grader_for, read_context
from contextbench.stream import ADVANCE_MARKER, Op, render_op
from contextbench.tokens import SnapshotLog, count_tokens, encoder_name, snapshot_paths
from context_env import ContextOverflow, Environment, FIXED, TOOL, WORDING, use_wording

# A seed from here up is one no list of split.json holds (a test says so): an evaluating caller may run it, and every task
# `fresh_tasks` makes is at one, whatever seed it was asked for.
FRESH = 1 << 20
PARAMETERS = {
    "kv_store": dict(records=960, records_per_chunk=20, value_words=24, queries=24),
    "log_triage": dict(lines=1600, lines_per_batch=20, queries=20),
    "needle_retention": dict(chunks=32, needles_per_chunk=4,
                             filler_lines_per_chunk=120, words_per_line=10),
    # `sudoku_sketchpad` at rung t30 of ContextBench's clm_exp/configs/paper.yaml (a92c98c, lines 83-94): one 16x16 board
    # with 90 givens, the first 30 moves (`turns` overrides `boards`); appendix pressure 1.67, a main-figure rung.
    "sudoku_sketchpad": dict(box=4, givens=90, boards=1, turns=30),
}
# Which server answered, on every row; a row without these ten fields is from before them (the first seven are from
# `--gguf`'s head, `engine_version` and `tool_parser` from the next, `endpoint_host` from `--url`'s). Each is what the
# launcher started the server with or what the server said of itself, never typed here: `engine_version` is the server's own
# (vLLM's `/version`, llama.cpp's `/props`) and `endpoint_host` the host it answered at. A stub run has no server, and says
# so. vLLM: the image, the dtype it serves (`quantisation`), the KV cache type, the tool-call parser and the thinking switch
# its chat template is rendered with; a server at an https URL was not started by the launcher, so it says none of these
# and they are None. llama.cpp: the files it loaded with their sha256, their quantisation, how many layers' experts stay on
# the CPU, the KV cache type, and thinking turned off through the template (see "A llama.cpp server"). A provider's model
# (`--api-model`, engine `api`) says its host and the thinking switch the harness counted with, and none of the rest.
STUB = {"engine": "stub", "engine_version": None, "engine_image": None, "gguf": None, "quantisation": None,
        "n_cpu_moe": None, "kv_type": None, "thinking": None, "tool_parser": None, "endpoint_host": None}
# Which system message the model had, on every row: "contextbench" is ContextBench's own prompt, as `runner.run` hands it
# to `reset` (`runner.DEFAULT_SYSTEM_PROMPT`); any other is the sha256 of the text. It is read off the message sent.
# A context row without this field is from before the head that added it, and its system message and reminders were
# different ones.
# What `context_counter` says of a counter that is not `token_count.qwen_counter`: it is a stand-in, and no Qwen figure.
SCRIPTED = "scripted stand-in, not Qwen's count: plumbing only"


def interface(mode, sent):
    """Which interface the model faced, on every row, read off what it was sent. "text": no tool, and no code in a reply
    ran (a row without the field is from before it: the task text said there were no tools, and a bad call stopped the
    run). Context mode: `run_code` and the closed python fences of a reply run as the turn's call; "+disk" is added when
    the instruction as sent carries ContextBench's own disk sentence, which needle_retention's and sudoku_sketchpad's
    do not (see "Context environment" in the README). Rows before this head said `run_code+fence+disk` for all four."""
    if mode == "baseline":
        return "text"
    from contextbench.tasks import scaffold
    disk = any(scaffold._DISK_SCRATCH_RE.search(m["content"]) for m in sent[:FIXED] if m["role"] == "user")
    return "run_code+fence" + "+disk" * disk


def agreed(rows, key):
    """The one value `key` has on `rows`, or every value it has, joined, if they differ (a summary over two families)."""
    return " | ".join(sorted({row[key] for row in rows}))


def system_prompt(messages):
    """What a row says of the system message the model was sent: ContextBench's own prompt by name, else its sha256."""
    text = messages[0]["content"]
    return "contextbench" if text == runner.DEFAULT_SYSTEM_PROMPT else "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def sent_sha256(mode, sent):
    """The sha256 of the text every request starts with, which the labels above name but do not cover whole: the fixed rows
    (context mode: the system message, the reminder and guide, the instruction; a baseline: the system message and the
    instruction) and the tool the requests carry (context mode only). A row without it is from before it."""
    context = mode == "context"
    return hashlib.sha256(json.dumps([sent[:FIXED] if context else sent[:2], [TOOL] if context else None],
                                     sort_keys=True).encode()).hexdigest()


def thinking(kwargs):
    """What a row says of the chat template's thinking switch: "off" if `kwargs` turn it off, else what they are."""
    return "off" if kwargs == {token_count.SWITCH: False} else json.dumps(kwargs, sort_keys=True)


def admitted(family, seed, *, evaluation=False):
    """The split of split.json a task is in, `train`, `development` or `held_out`, or a ValueError.

    A release seed is refused in every case. A held-out task (a held-out family at a held-out seed, both) is admitted
    for evaluation only: `evaluation=True`, which `score_slice` passes and nothing that builds training rows does. So is
    a `fresh` task: a seed from `FRESH` up, for any of the four families."""
    split = json.loads((ROOT / "split.json").read_text())
    if seed in split["release_seeds"]:
        raise ValueError("Release seeds are refused")
    held_out = split["held_out"]
    if family in held_out["families"] and seed in held_out["seeds"]:
        if not evaluation:
            raise ValueError("Held-out tasks are for evaluation only, never training")
        return "held_out"
    if family not in split["train"]["families"]:
        raise ValueError("Only training families may be generated")
    if evaluation and type(seed) is int and seed >= FRESH:
        return "fresh"
    if seed in split["train"]["seeds"]:
        return "train"
    if {"family": family, "seed": seed} not in split["development"]["tasks"]:
        raise ValueError("Seed is not admitted for this family")
    return "development"


def split_tasks(split):
    """The tasks a run of `split` scores, in order: split.json's development tasks, each held-out family at each
    held-out seed, or each training family at each training seed."""
    data = json.loads((ROOT / "split.json").read_text())
    pairs = lambda part: [{"family": family, "seed": seed} for family in data[part]["families"] for seed in data[part]["seeds"]]
    return {"development": data["development"]["tasks"], "held_out": pairs("held_out"), "train": pairs("train")}[split]


def fresh_tasks(seed, per_family=1):
    """`per_family` tasks of each training family, in split.json's order. `seed` is whatever the caller chose, a release
    seed or one split.json lists included: each task's own seed is made from (seed, family, index) and is at least
    `FRESH`, so never one of those, and the same each time."""
    data = json.loads((ROOT / "split.json").read_text())
    tasks = []
    for family in data["train"]["families"]:
        for index in range(per_family):
            digest = hashlib.sha256(f"{seed}/{family}/{index}".encode()).digest()
            tasks.append({"family": family, "seed": FRESH + int.from_bytes(digest[:4], "big") % ((1 << 31) - FRESH)})
    return tasks


def split_task(text, split="development"):
    """`FAMILY:SEED` as one of `split`'s tasks, so only those can be run alone, or a ValueError."""
    family, _, seed = text.partition(":")
    task = {"family": family, "seed": int(seed) if seed.isdigit() else None}
    if task not in split_tasks(split):
        raise ValueError(f"{text} is not a {split.replace('_', '-')} task (FAMILY:SEED)")
    return task


def end_early(agent, harness, gold, ops, *, window, reserve):
    """End at the budget wall as runner.run does (runner.py:177-178, 214-217): the context so far is the last
    snapshot, the manifest closes as `budget_wall`, and grade_run scores it as for any run. The runner cannot do this itself: a context that
    hit the wall counts o200k, which stays below the Qwen count the Environment refuses on, and an agent that
    raises leaves the runner no manifest to close."""
    step = len(snapshot_paths(harness)) + 1
    inputs = ((m.text for m in agent.environment.ctx.archive.values() if m.role == "user")
              if agent.environment is not None else
              (m["content"] for m in agent.context() if m["role"] == "user"))
    delivered = sum(text in ops for text in inputs)
    log = SnapshotLog(harness, fresh=False)
    log.n = step - 1
    log.record(step, agent.context(), {"n_ops_delivered": delivered, "n_ops_total": len(ops),
                                       "budget": window, "reserve": reserve})
    log.close(terminated_by="budget_wall", n_ops_delivered=delivered, n_ops_total=len(ops))
    return {"terminated_by": "budget_wall", "n_turns": step, "n_ops_delivered": delivered,
            "rewards": grade_run(harness, gold, budget=window, reserve=reserve)}


def run_episode(family, seed, model, out_dir, *, window=WINDOW, reserve=RESERVE,
                parameters=None, mode="baseline", counter=None, temperature=0, sample_seed=0,
                adapter=lora.NO_ADAPTER, condition=STUB, evaluation=False):
    split = admitted(family, seed, evaluation=evaluation)  # Before importing a generator or creating anything.
    module = importlib.import_module(f"contextbench.tasks.{family}.generate")
    params = PARAMETERS[family] if parameters is None else parameters
    instance = module.generate(seed=seed, **params)
    out = Path(out_dir)
    out.mkdir(parents=True)
    start = time.monotonic()
    instance_dir, harness = out / "instance", out / "contextbench_harness"
    module.write_outputs(instance_dir, instance)
    count = lambda messages: max(count_tokens(messages)[0],
                                 model.count(messages) if hasattr(model, "count") else 0)
    environment = None
    llama = getattr(model, "llama", False)  # Its server counts its own tokens: the Environment's too, not the 4B's.
    if mode == "context":
        from token_count import qwen_counter
        count = counter if counter is not None else model.counter() if llama else qwen_counter()
        environment = Environment(count=count, window=window, reserve=reserve,
                                  sandbox=out / "python", family=family)
    elif mode != "baseline":
        raise ValueError("Unknown mode")
    agent = Agent(model, count=count, window=window, reserve=reserve, environment=environment)
    chunks = instance["chunks"]
    ops = [render_op(Op.from_dict(chunk), remaining=len(chunks) - step)
           for step, chunk in enumerate(chunks, 1)]
    gold = json.loads((instance_dir / "gold.json").read_text())
    overflow = None
    try:
        episode = runner.run(agent, instance_dir, budget=window, reserve=reserve,
                             out_dir=harness, max_turns=3 * len(chunks), overwrite=False)
        if episode["terminated_by"] not in {"stream_exhausted", "submit", "budget_wall", "max_steps"}:
            raise RuntimeError(f"ContextBench runner stopped: {episode['terminated_by']}")
    except ContextOverflow as refused:  # The only error scored instead of stopping the slice.
        # ContextBench has no rule for an agent that raises (runner.py:161 has no handler). A refused context
        # is its budget wall.
        episode = end_early(agent, harness, gold, ops, window=window, reserve=reserve)
        overflow = {"step": episode["n_turns"], "tokens": refused.tokens}
    finally:
        if environment is not None:
            environment.close()
        if getattr(model, "requests", None) is not None:  # A provider's: each request's usage, cost and reply, however it ended.
            (out / "requests.jsonl").write_text("".join(json.dumps(request) + "\n" for request in model.requests))
    sent = agent.context()  # The system message and the instruction are fixed rows: they are what the model was sent first.
    result = episode["rewards"]  # runner.run calls the official grade_run.
    if result["grader_valid"] != 1:
        raise RuntimeError(f"Invalid official grade: {result.get('grader_note')}")
    if environment is not None:
        with (out / "transitions.jsonl").open("x") as trace:
            for transition in environment.turns:
                trace.write(json.dumps(transition) + "\n")
    source = read_context(harness, mode="harness")
    grader = grader_for(family)
    scores = [(environment.grade(grader, gold, source.frames[:i], source.records[:i])
               if environment is not None else
               grader.score(ContextSource("snapshots", frames=source.frames[:i],
                                         records=source.records[:i]), gold))["reward"]
              for i in range(1, len(source.frames) + 1)]
    # `reply_cap`: the most tokens `LocalModel` asks one reply for (`reserve`). A row without it ran at 1,024.
    result.update(family=family, seed=seed, split=split, per_turn_scores=scores, mode=mode,
                  context_edits=environment.ctx.edits if environment is not None else 0,
                  context_counter=getattr(count, "label", SCRIPTED) if mode == "context" else None,
                  n_turns=episode["n_turns"],
                  n_ops=episode["n_ops_delivered"], instance_dir=str(instance_dir),
                  overflow=overflow, bad_call=environment.bad_calls if environment is not None else 0, parameters=params,
                  worker_restarts=environment.worker_restarts if environment is not None else 0,
                  worker_start_failures=environment.worker_start_failures if environment is not None else 0,
                  worker_start_retries=code_runner.CodeRunner.take_start_retries(),
                  sandbox=code_runner.sandbox() if environment is not None else None,
                  streamed_tokens=sum(count_tokens([{"role": "user", "content": op}])[0] for op in ops),
                  seconds=time.monotonic() - start,
                  tokens={"context": source.tokens, "context_method": encoder_name(),
                          "prompt": getattr(model, "prompt_tokens", None),
                          "completion": getattr(model, "completion_tokens", None),
                          "calls": getattr(model, "calls", None),
                          "truncated_calls": getattr(model, "truncated_calls", None),
                          "count_mismatches": getattr(model, "count_mismatches", None),
                          "thinking_replies": getattr(model, "thinking_replies", None)},
                  window=window, usable_window=window - reserve, reply_cap=reserve, temperature=temperature,
                  sample_seed=sample_seed, interface=interface(mode, sent), system_prompt=system_prompt(sent),
                  sent_sha256=sent_sha256(mode, sent), **adapter, **condition, **WORDING)
    return result


def stub_model(messages):
    return ADVANCE_MARKER


class ContextStub:
    """Exercise an actual edit and tool result each turn; makes no task claims."""

    def __call__(self, messages):
        if messages[-1]["role"] == "tool":
            return ADVANCE_MARKER
        return {"name": "run_code", "arguments": {"code":
            "import context_tools\nctx = context_tools.self_context()\nv = ctx.read()\n"
            f"ids = [m.id for m in v.messages[{FIXED}:-1]]\n"
            "if ids:\n    v.collapse(ids, summary='Continue the development stream.')\n"
            "    ctx.write(v, allow_loss=True)\nprint(len(v.messages))"}}


def score_slice(out_dir, model_factory, *, model_name, revision, mode="baseline", counter=None,
                window=WINDOW, reserve=RESERVE, temperature=0, sample_seed=0, adapter=lora.NO_ADAPTER, condition=STUB,
                only=None, split="development", tasks=None, spend=None):
    """Score `tasks` (or `split`'s), one episode each, and write a summary row per family and overall, however the run ends.
    With `spend` (a provider's run) every summary row says what the run spent, and the run stops where the spend reached
    its cap."""
    out = Path(out_dir)
    out.mkdir(parents=True)
    tasks = [task for task in split_tasks(split) if only is None or task == only] if tasks is None else tasks
    rows = []
    with (out / "results.jsonl").open("x") as results:
        try:
            for task in tasks:
                try:
                    row = run_episode(task["family"], task["seed"], model_factory(),
                                      out / f"{task['family']}-{task['seed']}", mode=mode, counter=counter,
                                      window=window, reserve=reserve, temperature=temperature, sample_seed=sample_seed,
                                      adapter=adapter, condition=condition, evaluation=True)
                except SpendCap as stop:  # Before a request: that episode ends ungraded, and no later one starts.
                    print(f"{task['family']} seed {task['seed']}: stopped. {stop}", flush=True)
                    break
                row.update(kind="task", model=model_name, revision=revision)
                rows.append(row)
                results.write(json.dumps(row) + "\n")
                results.flush()
                print(f"{row['family']} seed {row['seed']}: {row['reward']:.4f} "
                      f"({row['n_turns']} turns"
                      f"{', overflow' if row['overflow'] else ''}{', bad call' if row['bad_call'] else ''})", flush=True)
        finally:  # Whatever ends the run, a provider's error too, its summary rows say what ran and what it spent.
            for family in (*PARAMETERS, "overall"):
                selected = [row for row in rows if family == "overall" or row["family"] == family]
                if not selected and family != "overall":  # `only` ran one family. Overall is written even if a cap left none.
                    continue
                ran = [row for row in selected if row["terminated_by"] in {"stream_exhausted", "submit"}]
                results.write(json.dumps({"kind": "summary", "family": family, "split": split,
                    "mode": mode, "window": window, "reserve": reserve, "usable_window": window - reserve,
                    "reply_cap": reserve, "tasks": len(selected),
                    "reward": sum(row["reward"] for row in selected) / len(selected) if selected else None,
                    "bad_calls": sum(row["bad_call"] for row in selected),
                    "overflows": sum(bool(row["overflow"]) for row in selected),
                    "ran_to_end": len(ran),
                    "reward_ran_to_end": sum(row["reward"] for row in ran) / len(ran) if ran else None,
                    "truncated_calls": sum(row["tokens"]["truncated_calls"] or 0 for row in selected),
                    "count_mismatches": sum(row["tokens"]["count_mismatches"] or 0 for row in selected),
                    "thinking_replies": sum(row["tokens"]["thinking_replies"] or 0 for row in selected),
                    "context_edits": sum(row["context_edits"] for row in selected),
                    "worker_restarts": sum(row["worker_restarts"] for row in selected),
                    "worker_start_failures": sum(row["worker_start_failures"] for row in selected),
                    "worker_start_retries": sum(row["worker_start_retries"] for row in selected),
                    "sandbox": code_runner.sandbox() if mode == "context" else None,
                    "turns": sum(row["n_turns"] for row in selected),
                    "seconds": sum(row["seconds"] for row in selected), "temperature": temperature,
                    "sample_seed": sample_seed, "interface": agreed(selected, "interface"),
                    "system_prompt": agreed(selected, "system_prompt"), "sent_sha256": agreed(selected, "sent_sha256"),
                    **adapter, **condition, **WORDING, **({} if spend is None else {"spend": spend.summary()})}) + "\n")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stub", action="store_true", help="Offline plumbing only")
    parser.add_argument("--mode", choices=["baseline", "context"], help="Default: context with --seed, baseline otherwise")
    parser.add_argument("--window", type=int, default=WINDOW, help="Context window in tokens")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000")
    parser.add_argument("--model-folder", type=Path, help="Local model at REPO/REVISION, instead of the default model root")
    parser.add_argument("--gpu-type", help="GPU type allocated by the serving platform, recorded on every row")
    parser.add_argument("--ephemeral-disk-mib", type=int, help="Requested serving disk in MiB, recorded on every row")
    parser.add_argument("--server-argv", help="Exact server argv (JSON): record its sha256 and engine throughput settings")
    parser.add_argument("--cells", choices=["auto", "bwrap", "local"], help="Cell isolation, as eval.py --cells")
    parser.add_argument("--official-budget", action="store_true", help="Use the verified pinned o200k vocabulary, as eval.py does in Halo's image")
    parser.add_argument("--wording", type=Path, help="JSON file of exact text edits to what the model sees "
                        "(context mode only; see README)")
    parser.add_argument("--temperature", type=float, default=0,
                        help="Sampling temperature sent with every request; 0 is greedy")
    parser.add_argument("--sample-seed", type=int, default=0, help="Sampling seed sent with every request")
    parser.add_argument("--adapter", type=Path, help="LoRA adapter folder the server serves "
                        "(run-base-5090.sh --adapter): every vLLM request names it, every row records it")
    parser.add_argument("--adapter-check", help="What `adapter.py --check` measured (JSON), which every row records")
    parser.add_argument("--adapter-name", default=lora.NAME, help="The adapter's served name on a multi-LoRA server")
    parser.add_argument("--adapter-mode", choices=["lora", "merged"], default="lora", help="How the server loads --adapter")
    parser.add_argument("--arm", help="Row label, recorded on every task and summary")
    parser.add_argument("--request-template", action="store_true", help="Send this run's thinking switch on each vLLM chat and count request")
    parser.add_argument("--adapter-gguf", type=Path, help="With --adapter and --gguf: the GGUF LoRA llama.cpp serves it as "
                        "(`adapter.py --convert`), whose sha256 every row records")
    parser.add_argument("--gguf", type=Path, help="GGUF file (or first shard) a llama.cpp server serves "
                        "(run-base-5090.sh --gguf): its own template and tokenizer count, thinking is off, every row "
                        "records the files; goes with --llama-image, --n-cpu-moe and --kv-type")
    parser.add_argument("--llama-image", help="The llama.cpp server's image, image@digest")
    parser.add_argument("--n-cpu-moe", type=int, help="How many layers' experts stay on the CPU")
    parser.add_argument("--vllm-image", help="The vLLM server's image, image@digest; goes with --dtype, --kv-type, "
                        "--tool-parser and --chat-template-kwargs, as the launcher started the server with them")
    parser.add_argument("--dtype", help="The dtype the vLLM server serves, which a row records as `quantisation`")
    parser.add_argument("--tool-parser", help="The vLLM server's --tool-call-parser")
    parser.add_argument("--chat-template-kwargs", help="The vLLM server's --default-chat-template-kwargs (JSON)")
    parser.add_argument("--kv-type", help="The server's KV cache type")
    parser.add_argument("--split", choices=["development", "held_out", "train"],
                        help="Which split of split.json to score: held_out is the held-out seeds, never trained on, scored "
                        "for evaluation only; train is the training seeds, which a teacher plays for rows (default: development)")
    parser.add_argument("--only", help="FAMILY:SEED, one task of the split alone (a smoke)")
    parser.add_argument("--seed", type=int, help="Score the judges' fresh tasks, as eval.py --seed")
    parser.add_argument("--per-family", type=int, metavar="N", help="With --seed: tasks of each family (default 1)")
    parser.add_argument("--thinking", action="store_true", help="The chat template's thinking on (context mode): the reply "
                        "cap and the reserve are halo.THINKING_RESERVE, and a reply's reasoning stays in the context, counted")
    parser.add_argument("--reasoning-effort", choices=REASONING_EFFORTS, metavar="LEVEL",
                        help="With --thinking --api-model only: request reasoning at this level (default high; none refused)")
    parser.add_argument("--api-model", help="A provider's model id at the OpenAI-compatible base URL --endpoint "
                        "(https://HOST/PATH): the API route, counted in the 4B's tokens; goes with --key and --cap")
    parser.add_argument("--key", help="The environment variable that holds the --api-model provider's key (never the key)")
    parser.add_argument("--cap", type=float, help="USD: the API run stops before its next request once its recorded spend reaches it")
    parser.add_argument("--prices", type=float, nargs=2, metavar=("IN", "OUT"),
                        help="USD per 1M input and output tokens, for a provider whose reply reports no cost")
    args = parser.parse_args(argv)
    if args.seed is not None and (args.split is not None or args.only is not None):
        parser.error("--seed cannot be combined with --split or --only")
    if args.per_family is not None and (args.seed is None or args.per_family < 1):
        parser.error("--per-family requires --seed and is at least 1")
    args.mode = args.mode or ("context" if args.seed is not None else "baseline")
    args.split = args.split or "development"
    tasks = None if args.seed is None else fresh_tasks(args.seed, args.per_family or 1)
    if args.official_budget:
        import eval as evaluation
        evaluation.fetch_contextbench.fetch(verify_only=True, vocabulary=True)
        evaluation.use_o200k()
    if not 0 <= args.temperature < math.inf or not 0 <= args.sample_seed < 2**63:
        parser.error("--temperature must be a number of at least 0 and --sample-seed a whole number from 0 to 2**63 - 1")
    if args.wording is not None and args.mode != "context":
        parser.error("--wording applies to --mode context only")
    api = args.api_model is not None
    if args.reasoning_effort is not None and (not args.thinking or not api):
        parser.error("--reasoning-effort requires --thinking on the API route (--api-model)")
    if args.reasoning_effort == "none":
        parser.error("--thinking requires reasoning: --reasoning-effort none is refused")
    reasoning_effort = args.reasoning_effort or DEFAULT_REASONING_EFFORT
    if (args.thinking or api) and args.mode != "context":
        parser.error("--thinking and --api-model run --mode context")
    if api != (args.key is not None) or api != (args.cap is not None) or (args.prices is not None and not api):
        parser.error("--api-model goes with --key and --cap, and --prices with it")
    if api and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", args.key):
        parser.error("--key is the name of an environment variable")
    if api and (not 0 < args.cap < math.inf or args.prices is not None and not (all(0 <= p < math.inf for p in args.prices)
                                                                               and sum(args.prices) > 0)):
        parser.error("--cap is a number of USD above 0, and --prices two numbers of at least 0, not both 0 (a cap never reached)")
    try:
        use_wording(args.wording)  # Before any episode: a bad wording refuses here.
    except (OSError, ValueError) as error:
        parser.error(f"wording {args.wording}: {error}")
    llama = (args.llama_image, args.n_cpu_moe)
    vllm = (args.vllm_image, args.dtype, args.tool_parser, args.chat_template_kwargs)
    url = urlsplit(args.endpoint)
    remote = url.scheme == "https"  # A server already up (the launcher's --url): it did not start it, so none of its flags apply.
    if args.stub and any(v is not None for v in (args.gguf, args.adapter, args.kv_type, args.api_model, *llama, *vllm)):
        parser.error("--stub asks no server: it takes none of the server's or the adapter's flags")
    if api and (not remote or any(v is not None for v in (args.gguf, args.adapter, args.kv_type, *llama, *vllm))):
        parser.error("--api-model is a provider's model at an https --endpoint: none of the server's or the adapter's flags goes with it")
    if args.thinking and (args.gguf is not None or remote and not api):
        parser.error("--thinking goes with a vLLM server this run starts or --api-model: the llama.cpp route renders thinking "
                     "off, and a server at a URL renders with its own switch")
    if (args.adapter is None) != (args.adapter_check is None):
        parser.error("--adapter goes with --adapter-check (what `adapter.py --check` measured), and it with --adapter")
    if (args.adapter_gguf is None) == (args.adapter is not None and args.gguf is not None):
        parser.error("--adapter with --gguf goes with --adapter-gguf (the GGUF LoRA the server loads), and it with both")
    if remote:
        if any(v is not None for v in (args.gguf, args.kv_type, *llama, *vllm)):
            parser.error("a server at an https URL is vLLM as it is: the launcher did not start it, so none of the "
                         "server's flags (--gguf, --llama-image, --n-cpu-moe, --vllm-image, --dtype, --kv-type, --tool-parser, "
                         "--chat-template-kwargs) goes with it")
    elif args.gguf is not None:
        if None in (*llama, args.kv_type) or any(v is not None for v in vllm):
            parser.error("--gguf goes with --llama-image, --n-cpu-moe and --kv-type, and with none of the vLLM flags")
    elif not args.stub and (None in (*vllm, args.kv_type) or any(v is not None for v in llama)):
        parser.error("a vLLM server goes with --vllm-image, --dtype, --kv-type, --tool-parser and --chat-template-kwargs, "
                     "and with none of --llama-image and --n-cpu-moe")
    try:
        model_folder = None if args.model_folder is None else token_count.read_folder(args.model_folder)
        model_pin = {} if model_folder is None else dict(zip(("model", "revision"), token_count.served_model(model_folder)))
        adapter = lora.NO_ADAPTER if args.adapter is None else lora.read(  # Before any episode, too.
            args.adapter, None if args.adapter_check is None else json.loads(args.adapter_check),
            engine="vllm" if args.gguf is None else "llama.cpp", converted=args.adapter_gguf, **model_pin)
    except (OSError, ValueError) as error:
        parser.error(f"adapter {args.adapter}: {error}")
    try:
        gguf = None if args.gguf is None else gguf_files.read(args.gguf)  # Hashes each file, once, before any episode.
    except (OSError, ValueError) as error:
        parser.error(f"gguf {args.gguf}: {error}")
    try:
        only = None if args.only is None else split_task(args.only, args.split)
    except ValueError as error:
        parser.error(f"only {args.only}: {error}")
    try:
        model = revision = served = None
        condition = STUB
        if api:  # A provider says nothing of itself that a row could use: the model is the one the run names.
            LocalModel(args.endpoint, model=args.api_model, engine="api", key=args.key)  # Refuses an unset key here, before anything is made.
            model, served = args.api_model, args.api_model
            condition = {**STUB, "engine": "api", "thinking": thinking({token_count.SWITCH: args.thinking})}
            if args.thinking:
                condition["reasoning_effort"] = reasoning_effort
        elif not args.stub:  # Every label below is read off the server that is up, or off what it was started with.
            facts = read_server(args.endpoint, "vllm" if gguf is None else "llama.cpp")
            if gguf is not None:
                model, served = gguf["model"], gguf["model"]
                condition = {"engine": "llama.cpp", "engine_version": facts["engine_version"], "engine_image": args.llama_image,
                             "gguf": gguf["gguf"], "quantisation": gguf["quantisation"], "n_cpu_moe": args.n_cpu_moe,
                             "kv_type": args.kv_type, "thinking": thinking(LLAMA["chat_template_kwargs"]), "tool_parser": None}
            else:
                if facts["window"] != args.window:
                    parser.error(f"the server's window is {facts['window']} tokens, not the {args.window} this run scores with")
                if remote and str(facts["engine_version"]).partition("+")[0] != VLLM_VERSION:
                    parser.error(f"the server's vLLM is {facts['engine_version']}, not the pinned {VLLM_VERSION}")
                if args.adapter is not None and args.adapter_mode == "lora" and facts["adapters"].get(args.adapter_name) != facts["model"]:
                    parser.error(f"the server does not list {args.adapter_name} as an adapter of {facts['model']}")
                if not remote and json.loads(args.chat_template_kwargs) != {token_count.SWITCH: args.thinking}:
                    parser.error(f"the server's chat template kwargs are {args.chat_template_kwargs}, and this run's thinking is "
                                 f"{'on' if args.thinking else 'off'}")
                served = facts["model"]  # A server at a URL names its model and not its revision, which is not ours to read.
                model, revision = (served, None) if remote else token_count.served_model(
                    model_folder if model_folder is not None else token_count.read_folder())
                condition = {"engine": "vllm", "engine_version": facts["engine_version"], "engine_image": args.vllm_image,
                             "gguf": None, "quantisation": args.dtype, "n_cpu_moe": None, "kv_type": args.kv_type,
                             "thinking": None if remote else thinking(json.loads(args.chat_template_kwargs)),
                             "tool_parser": args.tool_parser}
        if not args.stub:
            condition["endpoint_host"] = url.hostname
        if args.gpu_type:
            condition = {**condition, "gpu_type": args.gpu_type}
        if args.ephemeral_disk_mib is not None:
            condition = {**condition, "ephemeral_disk_mib": args.ephemeral_disk_mib}
        if args.server_argv:
            from vllm_settings import server_record
            condition = {**condition, **server_record(json.loads(args.server_argv))}
        if args.arm:
            condition = {**condition, "arm": args.arm}
        if args.adapter is not None and (args.adapter_name != lora.NAME or args.adapter_mode != "lora"):
            condition = {**condition, "adapter_served_name": args.adapter_name if args.adapter_mode == "lora" else None,
                         "adapter_serving": args.adapter_mode}
        if args.adapter is not None and args.adapter_mode == "merged":
            condition = {**condition, **{key: adapter["adapter_check"][key]
                         for key in ("merged_shards", "changed_weights", "adapted_weights")}}
    except (OSError, ValueError, KeyError) as error:
        parser.error(f"the server or the model folder: {error}")
    if args.seed is not None:
        condition = {**condition, "eval_seed": args.seed, "per_family": args.per_family or 1}
    window = args.window
    from token_count import qwen_counter
    # A llama.cpp server counts its own tokens (`run_episode`); the model's own tokenizer counts for vLLM and for a provider.
    context_count = None
    if args.mode == "context" and (args.stub or gguf is None):
        counter_args = {} if model_folder is None else {"tokenizer": token_count.qwen_tokenizer(model_folder)}
        context_count = (lambda ms: count_tokens(ms)[0]) if args.stub else qwen_counter(
            thinking=args.thinking, **counter_args)
    if args.cells:
        code_runner.ISOLATION = code_runner.settle(args.cells, args.out.with_name(args.out.name + "-cells"))
    spend = Spend(args.cap, args.prices) if api else None
    model_kwargs = dict(window=window, temperature=args.temperature, seed=args.sample_seed,
                        tools=[TOOL] if args.mode == "context" else None, thinking=args.thinking)
    if args.request_template:
        if condition["engine"] != "vllm":
            parser.error("--request-template requires vLLM")
        model_kwargs["template_kwargs"] = {token_count.SWITCH: args.thinking}
    factory = ((lambda: ContextStub()) if args.stub and args.mode == "context" else
               (lambda: stub_model) if args.stub else
               (lambda: ApiModel(args.endpoint, model=served, key=args.key, counter=context_count, spend=spend,
                                 reasoning_effort=reasoning_effort, **model_kwargs)) if api else
               lambda: LocalModel(args.endpoint, model=served if args.adapter is None or gguf is not None or args.adapter_mode == "merged" else args.adapter_name,
                                  engine=condition["engine"], version=condition["engine_version"], **model_kwargs))
    try:
        score_slice(args.out, factory, model_name="offline-stub" if args.stub else model,
                    revision=revision, mode=args.mode, counter=context_count, window=window, reserve=reserve_for(args.thinking),
                    temperature=args.temperature, sample_seed=args.sample_seed, adapter=adapter,
                    condition=condition, only=only, split="fresh" if tasks is not None else args.split, tasks=tasks, spend=spend)
    finally:  # A provider's error or a reply the run cannot price ends the run, and it says what it spent all the same.
        if spend is not None:
            print("Spend: " + json.dumps(spend.summary()), flush=True)
    if spend is not None and spend.stopped:
        raise SystemExit("The run stopped at its spend cap before its next request; its summary rows say what it spent")


if __name__ == "__main__":
    main()
