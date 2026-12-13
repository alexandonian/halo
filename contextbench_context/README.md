# Halo prototype

A local, unpublished ContextBench development scorer for
`Qwen/Qwen3.5-4B` (revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`), served by vLLM v0.35.0 in a pinned container
("The model and the server"). One callable-based agent loop serves the base
model, a provider's model at an API, the offline stub and an ideal KV bookkeeping reference; four scripted
ideal policies, one for each family, edit the context in `context` mode and give the SFT rows: their own
turns, first calls from a live, unedited context, and the state right after such a call. A teacher's recorded episodes that
scored full marks give more ("A provider's model, rows from its episodes and the thinking switch"). The
folder has no remote. The submitted model's recipe is documented under "Training the submitted model". Two larger GGUF baselines, Qwen3.8-27B and
Qwen4-35B-A3B, run through llama.cpp's server by the same launcher and client ("A llama.cpp server"). `eval.py` scores one model
inside Halo's public training image, with no server and no Docker, under two prompts, and prints one line for each ("One command for the
entry: `eval.py`"). `modal_score.py` serves pinned Hub weights and named LoRA arms together in Halo's companion vLLM image,
with concurrent scorers for the requested seeds, prompts and thinking modes ("Reproducing each row"). The launcher and `score.py --seed S` score those same fresh tasks through a served model ("Scoring the judges' seeds through a served model").

The `context` mode runs Python cells under bubblewrap (where a container allows no namespace, `eval.py` confines the same worker
with Landlock instead: "Cells where the host allows no namespace"), including the model's
own cells, and a closed ```` ```python ```` fence in its reply runs as a cell too (see
"The interface in context mode"). Both modes use the same window settings and ContextBench runner. Context mode
sends ContextBench's own system prompt, then a short reminder section and a context guide of ours, and gives the model one
tool (see "The text the model sees"). One wording file ships, the general recipe (`wording/general-recipe.json`), which is the
second prompt `eval.py` scores; `--wording` takes it, or the one you write ("Wording files").
In the paper, `plain-guide` is "Tool", `general-recipe` is "Tool + strategy", and `--no-tool` adds "No tool"; thinking is off.
The pinned Qwen tokenizer's counts of the episodes and rows are under
"Ideal policies and SFT rows", next to the character estimate's; the figures there that name the earlier model
(`Qwen3-4B-Instruct-2507`) were measured with its tokenizer and are not Qwen3.5-4B's.

The harness uses Python 3.11+ and the standard library, under Apache-2.0 (LICENSE), except that `eval.py` scoring a real model
also uses the torch and transformers that Halo's image has (`transformers_model.py` imports them only when a model is loaded).
`genbench.py` preparation uses an existing `huggingface_hub`; its LCB sandbox uses the pinned upstream evaluator's dependencies.
The Modal launcher uses an existing Modal SDK on the caller; its container uses the image's model libraries.
Offline work needs no installation, account, token, model or GPU.

## The context primitive

The model reads and rewrites its own context as an object from a sandboxed Python cell. Inside the cell,
`import context_tools; ctx = context_tools.self_context()` gets that context. `v = ctx.read()` returns a detached
`View` of ordered `Message` objects with stable ids. Read a fresh View each cell, edit it, then `ctx.write(v)`:

- `v.by_id(id).offload(preview="...")` leaves an id and a short preview in the window. It keeps the original in
  the context's archive, read back by id, and writes nothing to disk unless the model's own cell saves it, as below.
- Assign `.text` to edit a message, or `.pinned = True` to protect it from edits until unpinned.
- `v.collapse(ids, summary="...")` replaces a contiguous run with a summary. A tool call goes with its result.
- `v.original(id).text` reads an original back, including after offload or collapse.
- `ctx.write(v, dry_run=True)` returns a `DryRun` with token totals, warnings, lost ids and proposed changes,
  without writing. Removing or collapsing messages needs `allow_loss=True` on the real write.

One write per cell takes effect when the cell ends. It returns a `Receipt` listing each changed id, its before/after
state and token counts. The first three messages (system, reminder section plus guide, and instruction) are fixed.
Reminders are checked when an input is delivered, at 25%, 50% and 75% of the window, re-armed above the new size after an edit.
A request that would not fit with the reply reserve is refused; the caller ends the episode on `ContextOverflow`.

| Where | What lives there |
| --- | --- |
| [context_env.py](context_env.py) | `Context`, `View`, `Message`, `Receipt`, `DryRun`; `Environment` delivers inputs and applies replies. `TEXT` holds the policy, guide, notices and tool definition (`TOOL = TEXT["tool"]` is `TOOL_SCHEMA` itself). |
| [code_runner.py](code_runner.py) | `CodeRunner` confines persistent Python cells and provides `context_tools.self_context()`. |
| [halo.py](halo.py) | Shared window/reserve defaults and `Agent`, the model-callable adapter for ContextBench's runner. |

ContextBench supplies the tasks, family instructions, system prompt, stream runner, snapshots and graders in
`.contextbench/`. The editing objects, sandboxed cell worker, context guide, reminders and adapter above are ours.

### Using it from another harness

Create `Environment(count=..., window=..., reserve=..., sandbox=...)`, then `reset(system, instruction)` for each episode.
Call `deliver(text)` for each incoming message. Before asking the model, call `check_window()`, then send `context()`
and the `run_code` definition to it: OpenAI-style tools are `[{"type": "function", "function": TOOL}]`.
Pass the reply to `step(reply)`: either plain text (closed `python`/`py` fences run as a cell) or
`{"name": "run_code", "arguments": {"code": "..."}, "text": "optional prose"}`. The returned transition's `output`
is the tool result, or `None` for text alone; `context()` includes it for the next request. `step()` also checks the window
after applying the reply and can raise `ContextOverflow`; end the episode on either window check's overflow. Parse an
OpenAI-style call's JSON-string `arguments` first; for malformed JSON, set `error` to the refusal text the model should see.
See [local_model.LocalModel](local_model.py) for a worked OpenAI-compatible client. Call `close()` when done.

Supply a token counter over messages, including your model's chat template and tool overhead, a writable sandbox folder,
and Linux cell confinement: set `code_runner.ISOLATION = code_runner.settle("auto", sandbox)` to select bubblewrap or
Landlock. Both use the same worker under the system `/usr/bin/python3`, with bubblewrap at `/usr/bin/bwrap`, whatever Python
drives the harness; neither runs cells unconfined. See [Context environment](#context-environment) for limits.

Run this with Python 3.11+: save the block in the repository root or pipe it to `python3 -` from there.
The scripted model needs no ContextBench task, GPU or network.
Its counter is only a character estimate; replace it for a real model. The temporary episode folder stays on disk.

```python
import json
import tempfile
from pathlib import Path
import code_runner
from context_env import Environment, TOOL

sandbox = Path(tempfile.mkdtemp(prefix="context-demo-"))
code_runner.ISOLATION = code_runner.settle("auto", sandbox)

def count(messages):
    return (len(json.dumps(messages)) + 2) // 3  # Demonstration estimate.

replies = iter([
    {"name": "run_code", "arguments": {"code": '''import context_tools
from pathlib import Path
ctx = context_tools.self_context()
v = ctx.read()
message = v.messages[-1]
Path("original.txt").write_text(v.original(message.id).text, encoding="utf-8")
message.offload(preview="The scan found two modules")
print(ctx.write(v))'''}},
    "The scan is saved.",
])

def model(messages, tools):
    return next(replies)

env = Environment(count=count, window=32768, reserve=2048, sandbox=sandbox)
try:
    env.reset("You are a helpful assistant.", "Keep the scan available for later.")
    env.deliver("The scan found two modules, alpha and beta. " * 20)
    for _ in range(2):
        env.check_window()
        reply = model(env.context(), [{"type": "function", "function": TOOL}])
        transition = env.step(reply)
        if transition["output"] is not None:
            print(transition["output"], end="")  # [Stdout] followed by Receipt(changes=[...]).
finally:
    env.close()
```

`test_context_env.py` extracts and executes this exact block, checking the receipt, visible offload and saved original.
[Ideal policies and SFT rows](#ideal-policies-and-sft-rows) builds training rows from the same `Environment.step`.

## Fetch and test offline

```sh
python3 -S fetch_contextbench.py
python3 -S fetch_converter.py LLAMA-CPP-TARBALL    # only for --adapter with --gguf ("The llama.cpp adapter route")
python3 -S -m unittest -v
PYTHONDONTWRITEBYTECODE=1 python3 -S kv_check.py
python3 -S score.py --stub --out ".runs/stub-$(date -u +%Y%m%dT%H%M%SZ)"
python3 -S score.py --stub --temperature 0.7 --sample-seed 1 --out ".runs/stub-sampled"
python3 -S score.py --stub --mode context --split held_out --out ".runs/stub-held-out"
python3 -S score.py --stub --mode context --split held_out --wording wording/general-recipe.json --out ".runs/stub-recipe"
python3 -S eval.py --stub --seed 1 --per-family 2 --out "/tmp/eval-stub-1"      # both prompts; outside the folder; `--cells local` where namespaces are refused
python3 -S sft_rows.py --scripted-counter
bash -n run-base-5090.sh
```

`eval.py` with a model also fetches the one other pinned file, the public `o200k_base.tiktoken` vocabulary in `contextbench.json`
(`fetch_contextbench.fetch(vocabulary=True)`; the launcher reads its cache name from the same pin).
The fetcher retrieves 27 source/document files from
[ContextBench](https://github.com/RulinShao/ContextBench) at
`a92c98c037bc2fff678cad10015baccc3858cc49`, verifies `contextbench.json`,
and saves them in ignored `.contextbench/`. Existing files are checked without
network calls; mismatches stop without overwriting. The subset includes the
KV, log and needle generators, shared runner, token counter and graders, and `sudoku_sketchpad`'s generator, scaffold and
package file (`tasks/sudoku_sketchpad/`; the grader `graders/sudoku.py` was always in it).
It excludes release tasks, dataset rows, answer-key files and oracle solutions.
Generated development tasks use each family's official `write_outputs` to save
`chunks.jsonl`, `gold.json` and `meta.json` in a run-owned `instance/` folder.
These are fresh development references; no reference file goes beside source
or into model messages.
The GPU launcher uses `fetch_contextbench.py --verify-only`: missing or changed
sources stop the run without downloading or populating `.contextbench/`.
Fetch sources during offline preparation, before the card job.

ContextBench is by Rulin Shao and collaborators, licensed under Apache-2.0.
The upstream README and LICENSE remain with the unmodified source subset.
New log, needle and sudoku files use the same pin, checksum check and credit.

The baseline tests exercise all 32 development tasks through the stub and official graders,
full marks from small ideal KV controls on all twelve development KV seeds and
all eight training seeds, wrong answers, disjointness, refused seeds/families,
retained history, input/reply budget walls, protocol retries and the HTTP transport.
Launcher tests run the stub score from a read-only source copy with empty
caches and a Python audit hook that rejects file mutations outside the run
folder, including the new instance files. They also check missing-source refusal and inject a real log-writer
failure with a zero file-size limit. They execute no GPU stage or query. `ReuseTests` runs the
whole script with stand-ins for `nvidia-smi`, `docker` and `python3` on `PATH`; each records its path, arguments and
environment, and the lock file and port 8000 are swapped for the test's own. The stand-in `docker run` is a small
server that answers as vLLM does (`/health`, `/version`, `/v1/models`, and two greedy replies with log-probabilities
for the base's name and the adapter's; started with `--lora`, llama.cpp's `/lora-adapters` and the request's `lora` scale)
until `docker stop NAME` ends it. The tests pin the whole `docker run` command
the launcher builds, with and without an adapter, and the `docker run` that `--gguf` builds, with and without `--lora`; that every process
reads offline, in the run's own empty environment; that the install and the model's folder are left byte-for-byte as
they were; that a folder the container could not serve is refused before anything is made; that `fetch_contextbench.py
--verify-only` and the pin check run before the server starts; that a held lock refuses before `nvidia-smi` or any
installed program runs, that a finished launch releases it though a child of the server outlives it, and that a port
with a listener refuses while one with only TIME_WAIT leftovers does not ("The card lock and the port"); that an
adapter the server serves as the base stops the launch before any task is scored ("The adapter check");
`--temperature` and `--sample-seed` (see "Repeats"), every `--wording` case (see "Wording files") and every `--adapter`
case (see "Scoring a LoRA adapter" and "The llama.cpp adapter route"). Each guard was checked by changing it in a copy of the script or the code and
watching a test fail (see "Reuse and removal"). The stand-ins append their
records to one log under `flock`. Plain `echo >>` writes a record in pieces, and the server and the readiness
probe start together, so their records interleaved in about 4% of concurrent pairs (400 pairs in a scratch
check; 0 with the lock).
Each run preserves a new ignored `.runs/` directory; nothing is cleaned up.
Read-only source tests restore the owner's write bit on directories at teardown.
`kv_check.py` is an unlimited external dictionary reference, not a model score.
It observes only streamed SETs, with no access to generated references.
The suite runs its documented command as a subprocess and requires the official
full-mark KV result, covering the CLI as well as the shared episode function.

Offline tests use ContextBench's `approx_chars3` fallback because `-S` excludes
installed packages. They report `tokens_verified=0`, so exact benchmark budget
verification is not established by those tests. No vocabulary is downloaded.
The GPU script requires the official `o200k_base` tokenizer to load instead of
silently accepting this fallback. `eval.py` with a model builds that tokenizer's count itself in
an image with no tiktoken ("The budget counter" under "One command for the entry").

## General ability: `genbench.py`

GPQA Diamond (all 198 questions) and LiveCodeBench (the 300 most recent distinct problems by contest date) compare the
base with its trained adapter, greedy and thinking off. Each private run writes numeric `results.jsonl` rows with problem
id, correctness, output tokens and generation wall seconds; `summary.json` reports pass@1, mean tokens and seconds,
truncations, crashed checks and unparsed GPQA replies. GPQA is zero-shot, asks for step-by-step reasoning and a final `Answer: X` line,
and shuffles choices independently per question with seed 1729. Missing or malformed final answers count as wrong.

Pins are required full commit SHAs: GPQA's dataset revision, LiveCodeBench's dataset revision and its evaluator source
commit. No unverified revisions ship as defaults. Prepare a clean local checkout of
[LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) at the pinned evaluator commit, with its Python
dependencies already installed in the launcher's scoring Python. Preparation uses `huggingface_hub` from that same
environment; it installs nothing. Supply Qwen3.5's verified release date as `YYYY-MM-DD`. The manifest records these pins,
the date range, how many selected problems are strictly after release, file hashes and the evaluation settings. It
selects across all JSONL files in the pinned lite dataset snapshot and refuses conflicting duplicate problem ids.

```sh
PYTHON=INSTALL/tools/vllm/bin/python
"$PYTHON" genbench.py prepare --gpqa-revision GPQA_SHA --lcb-revision LCB_DATA_SHA \
    --lcb-source LCB_SOURCE --lcb-source-revision LCB_SOURCE_SHA --release-date YYYY-MM-DD --out DATA
./run-base-5090.sh --install INSTALL --genbench DATA BASE_RUN
./run-base-5090.sh --install INSTALL --genbench DATA --adapter CHECKPOINT TRAINED_RUN
python3 -S genbench.py compare BASE_RUN/score TRAINED_RUN/score > COMPARISON.json
```

`DATA`, both run folders and the source checkout must be outside the repository. Whoever runs it prepares the gated GPQA file
with the token available to the Hub client for that command. Data, answers and replies are never printed or committed;
replies are not retained. Errors report their type without quoting protected content. Scoring downloads nothing and
uses the existing launcher's pinned image, settings, adapter application check and OpenAI endpoint, with a 4,096-token
reply cap within the same 32,768-token window. There is no thinking-on mode here. The source checkout must remain clean
at its pin. Before any model request, made-up stdin and call-based problems must each pass a right solution and fail a
wrong one. A broken evaluator stops the run. After a problem's prompt loads, a dead or unreadable check counts wrong
with `crashed: true`, and the run continues. Literal `<think>` text is scored as it stands. `--mode context` is refused.

LCB supplies `CodeGenerationProblem`, `format_prompt_generation` with its OpenAI chat style, `extract_code` and
`run_test`. Both stdin and function-call tests therefore use upstream's own checking. A fresh bubblewrap sandbox per
problem mounts only evaluator source, the evaluator Python environment and this script read-only. It shares the cells'
namespace construction from `code_runner.py`, has no network, and enforces a 1 GiB address-space limit inherited by every
test, upstream's six-second limit per test, and a 30-minute outer checker ceiling. There is no host execution fallback.
The worker opens upstream's prompt resources from its source root, then returns to the cell folder. It registers inert
`datasets` and `anthropic` modules: only unused dataset loaders and Claude styles need those imports; the OpenAI prompt
and checker stay unchanged. No package is installed. Stderr keeps its real descriptor for upstream's `faulthandler`;
fd 1 goes to `/dev/null` and the result uses its saved descriptor, so model stdout cannot become the result protocol.
The reported seconds measure the generation request including tokenization, excluding checking and prompt preparation.

A slice scores part of the problems. `genbench.py run --ids FILE` takes a JSON list of problem ids as the result rows write
them, `platform:question_id` for LiveCodeBench and `gpqa:N` for GPQA, and scores only those, LiveCodeBench first, then GPQA,
each in its usual order whatever the list's order. `run-base-5090.sh --genbench-ids FILE` passes the file through and is
refused without `--genbench`. A benchmark with no listed id is skipped, its prompt preparation included. Before anything is
scored the run refuses an empty list, a repeated id, an id that is not a problem of the prepared data, and a file that is not
a JSON list of strings. `summary.json` then records the list file's sha256 and count under `ids`; a full run's report has no
such key, so a slice cannot pass for a full run. `compare` of a slice with a full run (or with a slice of the same list)
pairs on the ids the slice scored, per benchmark, and refuses unless the other run holds every one of them. A benchmark the
slice did not score is left out, and the output's `paired_on` gives the list's sha256 and the count paired per benchmark.
Every check below still applies, and a full run must still be complete beside a slice.

Comparison requires complete runs on one manifest: two full runs, or a slice complete for its own list. It reports trained
minus base in percentage points for each benchmark, with a paired 95% percentile interval from 10,000 bootstrap resamples of
problems (seed 1729). The two-point margin is established only when the interval's lower endpoint is at least -2; a
nonsignificant difference alone does not establish it. The 198- and 300-problem samples may be too small to establish that
margin, and a slice's fewer problems more so. Offline tests use made-up questions, an
API stand-in and the real evaluator when `GENBENCH_LCB_SOURCE` names its pinned checkout (otherwise a named skip).
`GENBENCH_LCB_PYTHON` optionally names its existing Python environment. Real-source tests cover encoded private tests,
known answers, crashes, stdout writes, literal tags, timeouts, memory limits and refused network access, all in bubblewrap.

Reuse and removal: the launcher previously always called `score.py`; `--genbench` changes only that final consumer.
Serving stays on one path. A slice filters `run`'s one loop, and `compare` filters the rows `paired` already takes: no second
scoring path and no new statistics. The cells' bubblewrap command was extracted rather than copied. Removing code alone could
not supply these benchmarks; no existing evaluator was replaced or left obsolete.

## Development slice

`split.json` reserves training seeds 1000–1007 for `kv_store`, `log_triage`,
`needle_retention` and `sudoku_sketchpad`; evaluation seeds 2000–2003, which only `sudoku_sketchpad` has, are held out: never
trained on, and scored only by `--split held_out` ("The held-out split"). The development tasks are:

| Family | Seeds | Tasks | Generated workload | Operations |
| --- | --- | ---: | --- | ---: |
| kv_store | 3000–3011 | 12 | 960 records, 24 words/value, 20 records/batch, 24 GETs | 72 |
| log_triage | 3012–3021 | 10 | 1,600 lines, 20 lines/batch, 20 queries | 100 |
| needle_retention | 3022–3031 | 10 | 32 chunks, 4 needles + 120 filler lines/chunk, 10 words/line | 32 |

Each development task has a unique seed, disjoint from training, evaluation
and release seeds 42–49. The release range comes from the pinned
[public dataset card](https://huggingface.co/datasets/context-language-model/ContextBench/raw/52bd961207ae9a0a79631c6fb65b162af9272983/README.md);
its revision and checksum are in `split.json`. No release row was inspected or generated, and the held-out tasks are
generated only by a `--split held_out` run. Different seeds do not prove that
synthetic content cannot overlap. This development slice is available for
iteration and cannot establish held-out generalization.

## The held-out split

**What held out means.** `split.json`'s `held_out` (the family `sudoku_sketchpad` at its seeds 2000–2003) is
**never trained on, and may be scored**: for the base model, an adapter or a baseline, at any time, for evaluation only. Never
trained on means in no SFT row and no RL episode. `sft_rows.py` refuses those seeds, for every family, and `run_episode`, which it calls,
refuses them too unless its caller is evaluating (`evaluation=True`, which only `score_slice` passes). The family itself is not held
out: `sudoku_sketchpad` is a training family at the training seeds 1000–1007, as the other three are, and has a scripted policy whose
rows go in the training set ("Ideal policies and SFT rows"). So a held-out sudoku score is a score on unseen seeds of a family that was
trained on, and not a transfer to a family never seen. That is all this section says, not how a
result may be described. **The release seeds 42–49 keep their fence in every mode:** `admitted`
refuses them for every family, evaluating or not, whatever `split.json` also lists them as (a test lists one as a training, a
development and a held-out seed at once and checks it is still refused), and so does a family outside the splits and a seed outside
them, unless the caller is evaluating and the seed is a **fresh** one: from `score.FRESH` (2^20) up, above every seed `split.json`
lists, for any of the four families ("Fresh seeds").

**How to run it.** One option, `--split held_out`, on `score.py` and on the launcher (default `development`, which is as before:
the launcher passes `--split` only when it is given). `--only sudoku_sketchpad:2000` takes one of the four, checked by the same
function as the development ones (`score.split_task`, before the server starts when it is the launcher's); without `--split
held_out` it is refused. The run scores exactly `split.json`'s held-out family at its held-out seeds: four tasks.

```sh
cd <the repository folder>     # `python3 -S fetch_contextbench.py` first (27 files)
INSTALL=.runs/<install>     # the install to reuse, offline
./run-base-5090.sh --install $INSTALL --mode context --split held_out .runs/<out>               # the 4B
./run-base-5090.sh --install $INSTALL --mode context --split held_out --adapter CHECKPOINT .runs/<out>   # with an adapter
./run-base-5090.sh --install $INSTALL --mode context --split held_out --gguf MODEL.gguf [--n-cpu-moe N] .runs/<out>
#   add --temperature 0.7 --sample-seed S for a sampled run; --only sudoku_sketchpad:2000 for one seed (a smoke)
python3 -S score.py --stub --mode context --split held_out --out .runs/stub-held                      # offline, no model
```

**What the rows say.** Every task row and every summary row has `split`: `development`, `held_out`, `fresh` (the judges' seeds' tasks) or `train` (a teacher's run of
the training seeds, `--split train`, whose episodes become rows: "A provider's model, rows from its episodes and the thinking switch";
an episode `sft_rows.py` plays itself says `train` in memory and writes no such row). A run scores one split, so a held-out run's `results.jsonl` is its own
file: four task rows and two summary rows (`sudoku_sketchpad` and `overall`, both over the four seeds), each `split: "held_out"`;
the development `overall` is never an average of both, and a development run has no held-out line. Nothing else on a row changed.

**What the family needed in the harness** (upstream paths under `.contextbench/contextbench/`; the first request of a held-out
episode is checked in `test_held_out.py`):

| Where | What it needs | What was done |
| --- | --- | --- |
| `score.PARAMETERS` | an entry per family (`PARAMETERS[family]` was a `KeyError`) | **rung t30 of ContextBench's own `clm_exp/configs/paper.yaml`** at the pinned commit `a92c98c` (lines 83-94; the file is a config, read as data, and not one of the pinned files): `box=4, givens=90, boards=1, turns=30`, one 16×16 board of which the first 30 moves are streamed (`turns` overrides `boards`; `tasks/sudoku_sketchpad/generate.py:144-152`), `figure_x` 30, appendix pressure 1.67, a main-figure rung. Chosen because it is the main-figure rung nearest the middle of the development levels' pressures (kv_store about 1.5, log_triage about 2.2, needle_retention about 3.9); the generator's own defaults (9×9, 51 moves) are no rung of the paper. Another rung (t4 … t150) is this one line, and every row records `parameters`. The stream is small (about 2,600 tokens by the character estimate); the pressure is the board the model reprints each turn. The test player's character-estimate plumbing results at the default window over all four held-out seeds are: a board **in the reply, baseline mode**: all 30 turns, reward 1.0, peak 28,105–28,110 tokens; **in the reply, context mode**: `budget_wall` at turn 28, reward 0.9; **printed through `run_code`, context mode**: `budget_wall` at turn 15, reward 0.5. These are not model turn forecasts. The untrained 27B trajectories reported for this fix reached the wall at turns **7–13**; on those contexts Qwen counted **1.16–1.65×** ContextBench's o200k count. Estimate headroom from the actual messages with the serving model's full-context counter, including its chat template, tools and cell output. |
| the task text | no family-specific branch | `context_env.admit_tool` swaps the reply delivery's no-tools sentence for the scaffold of record's disk sentence; sudoku's scaffold has none (`tasks/scaffold.py:85-88` does not match it, as for needle_retention) and its reply text never says "no tools" (`scaffold.py:55-61`), so the instruction is upstream's `delivery="reply"` text, byte for byte (`generate.py:298-309`). No prose of ours. |
| the grader | reads what the model's messages say | `graders/sudoku.py:80-104` takes each `<<<SKETCHPAD BEGIN>>>`…`END` block of `messages_text(frame)` (`graders/base.py:163-181`) of every message of every snapshot, and `runner.run` snapshots `agent.context()` (`runner.py:164-174`), which is `Environment.context()`. So a board in the reply (text or a fenced cell) or printed by a cell (the tool result) is read; a board only in a cell's code is not (a call's arguments are not message text), and a version is counted once any frame shows it. `test_held_out.py` plays the board from the instruction and the moves alone, three ways (reply, reply in context mode, `run_code` print), and the official grader gives 1.0, on `reward`, `reward_versioned` and `reward_final_em`; a cell that builds the board and prints nothing scores 0. A board written into a message (the scripted policy's way: `v.messages[-1].text = board`) is a message of the frame, so it is read ("Ideal policies and SFT rows"). |
| the protocol | none | The marker is `runner.py:181-197`'s, read by `halo.Agent` with ContextBench's own functions; sudoku's reply protocol is the same marker. `gold.meta.side` is there (`graders/sudoku.py:134-143`). `end_early`, the per-turn scores and the wall are family-independent. |

**Removal considered:** drop the held-out refusal from `score.py` outright and leave the fence to `sft_rows.py` alone. Not done:
the episode's refusal is what stopped a held-out row being written when the writer's own check was wrong (`test_the_episode_refuses_a_held_out_row_even_when_the_writer_would_let_it_through`
fools it), and it is one `if` in the one admission function. Replaced, not added: `development_task` became `split_task(text, split)`,
which is the same check over `split_tasks(split)`, the one list of tasks a run loops over; there is no second task list and no second
admission path. The launcher's `--only` pre-check line names `split_task` (its text is the one line of the launcher's calls that
differs from what it was before the split for a development run with `--only`); no other call, request or row of the 4B's development path changes except
the new `split` field.

**What the guards are.** Each was changed in a copy of the tree and a test failed (26 changes, none surviving): the release refusal,
the held-out refusal outside evaluation, the family-and-seed pair (an `or`), a sudoku task at a seed in no list, the held-out run's task
list (the development tasks; one seed), `--only` checked against the wrong split, `run_episode` always evaluating, `score_slice` not
evaluating, the `split` field on task rows and on summary rows (absent; wrong), `--split` not passed on or accepting `train`, the
`PARAMETERS` entry (absent; another level), each of `sft_rows.py`'s two checks, each of the three family files' pins, and in the
launcher `--split`'s value check, the split in the `--only` pre-check, `--split` on the score's line and its line in `run.log`.

**What the guards of the sudoku rows and the second prompt are.** Each was changed in a copy of the tree and a test failed (26 changes, none surviving).
**The sudoku policy**: it applies only the newest move, writes only when there is something to collapse, prints the board, leaves the `VERSION` line, reads the first block and not the last, and `FOLD` writing a changed line (the three older families' rows differ from the head before).
**The split**: `sudoku_sketchpad` not a training family; the family alone held out (every seed); a held-out seed held out for no one; a sudoku seed in no list admitted; `fresh_tasks` counting the held-out family a second time;
rows checking no seed, and rows checking no family. **The eval**: the recipe run first; the recipe left applied after the run; the second prompt on other tasks; the plain guide's result
naming a wording hash; the model loaded once for each prompt; eval taking a wording of its own; `eval.json` written only when both prompts are done; a wording file not read before the episodes; the thinking reserve not
passed on. **The recipe file**: its added line removed, moved, a letter of its text changed, and a name from
inside the project put in its `why`.

## The text the model sees

In context mode the model reads four fixed parts. They are ContextBench's own system prompt (the system message); a **reminder
section** and a **context guide**, the two paragraphs of the one user message that follows it; and the description of the
**`run_code` tool**. After them come ContextBench's own instruction for the family and its stream of operations and, each time the
window passes a 25% mark, the harness's **threshold notice**. Every string the harness sends is a plain string in
`context_env.py`, in the one table `TEXT`; no text is captured from another system, and none is read from a file. Baseline mode
sends ContextBench's text alone.

| part | where | what it says | characters / Qwen3.5-4B tokens now | before the cut |
| --- | --- | --- | --- | --- |
| system prompt | the system message (`runner.DEFAULT_SYSTEM_PROMPT`, `.contextbench/contextbench/runner.py:34`) | ContextBench's own, unchanged: the task is a stream, handle each operation, end the reply with the marker | 561 / 123 | 561 / 123 |
| reminder section | `TEXT["policy"]`, first paragraph of the one user message after it | the window is yours to manage; a reminder when the context passes 25%, 50% or 75% of the window, and after an edit at the next mark above its new size; a request that would not fit is refused and ends the episode | 227 / 59 | 905 / 218 |
| context guide | `TEXT["guide"]`, the rest of that message | the operations: read a View, write once, offload, edit a message's text, pin, collapse with a summary (a call goes with its result), `original`, dry run and `allow_loss` | 2,375 / 637 | 12,722 / 3,025 |
| `run_code` description | `TEXT["tool"]`, the tool's `description` (the whole definition is 832 characters / 203 tokens, 1,194 / 297 before) | what the tool does: Python in one worker, no network, variables kept between calls, a writable episode folder, what the cell printed or raised, `context_tools` gives the context, a stopped call restarts the worker | 464 / 102 | 663 / 158 |

The token counts are the Qwen3.5-4B tokenizer's (text alone, no chat template); the first row is the one text ContextBench
sends and the harness doesn't touch. The first request is the system message, this one user message, the family's instruction
(pinned) and the first operation. The threshold notice, the one other text of ours, is sent when the window passes a 25% mark and
says only live figures (below).

**Each fact of ours is said once in one window.** Nothing of ours repeats ContextBench's text or itself: not across our four
parts, not from one notice to the next. ContextBench repeats itself in one place, the marker rule (its system prompt and its
instruction both say how an operation ends); that is its own text, and it is left as it is.

| fact | stated in | not repeated in |
| --- | --- | --- |
| the stream does not fit; keep what later operations need | ContextBench's system prompt | the reminder, which says only how the window is run |
| the marker ends an operation; how answers are graded | ContextBench's instruction | every part of ours (the harness swaps one sentence of the instruction: `admit_tool`) |
| you manage the window; a reminder at 25%, 50% and 75% of the window, and after an edit at the next mark above its new size; a request that would not fit is refused and ends the episode | the reminder section | the notices (they used to repeat it), the guide |
| `ctx = context_tools.self_context()` is the context; a stopped call restarts the worker; the cell's output; no network; the episode folder | the tool description | the guide (it uses `ctx` and says no more of it) |
| the 30-second limit | the `timeout_seconds` parameter | the description |
| a View's messages and fields; one write per cell, taking effect when the cell ends; a View is good for the cell that read it; the three fixed messages | the guide | the notice, the tool |
| offload, its limits, the preview; `original`, the one way to read a message back by its id; edit a message's text; pin and the pin budget; collapse (a call goes with its result) and `replaces`; `allow_loss`; dry run | the guide, once each | the notice (it names the call by id and says no more), the stand-ins |
| how full the window is now, what can be edited by kind, the largest of each kind and the call that offloads it | the notice: live figures only | |

The per-message stand-ins are data about one message and say no more than that: an offloaded message's frame holds its id and its
preview (`[Input m000003 offloaded: PREVIEW]`), a summary's coverage line the ids it covers. How to read one back by its id is said
once, in the guide.

**What was dropped, and why.** The reminder section lost its list of what the harness lacks (a notebook kernel, top-level
awaiting, rich displays, images, pre-bound client handles, a command line, a home folder, subagents, background work, the
provider cache and the automatic 55% offload and 95% fold): the model has none of them, so naming them tells it nothing it can
use. It lost its timing advice too (tidy at each reminder, sooner for one result over a tenth of the window) and "counted again
from your last context edit", which the code did not do: the marks are 25%, 50% and 75% of the window, and an edit re-arms those
above its new size. The guide lost everything this work does not use: the
`pair` operations, `restore` and `offloaded = False`, `span`, the View's `prompt`, the receipt's lifecycle and its wait, the
change feed and history, `undo` and `replace`, Refs, in-flight rows, the automatic policies and their retention thresholds,
the caller's credential, the revisions record and every REST route. The tool description lost the missing handles and a
`background` parameter, which is out of the schema. The notice lost the policy sentence, the pin budget (the guide says it)
and its last line, which pointed to the guide. The code that served what was dropped is gone: `Pair`, `View.pair`,
`View.pairs`, `View.__delitem__`, `View.span`, `View.restore`, `View.widened`, `View.prompt`, `View.prompt_summary`,
`Message.offloaded`, the refusal of a background call in `code_runner.py`, and the four error messages (`unknown_call`,
`reversed_span`, `restore_ids`, `no_background`) they raised. The cut left more with no reader, and it went in the second commit:
`Message.age_steps` and `age_turns` (and their increments in `deliver`), `View.inflight` and `Context.inflight`, `Summary` and
`DryRun.prompt`, and the receipt's lifecycle (`base`, `origin`, `tokens`, `operations`, `timestamp`, `applies_at`, `status`,
`edit_id`, `revision`, `note`, `policy_note`, `failure`), so that a printed receipt shows only its `changes`, which the guide
explains. Before each removal its readers were searched in `score.py`, `sft_rows.py`, `policies.py`, the tests and the result
rows' counts: only tests read them, and they are changed.

**What the notice offers.** For each candidate it names the offload by the message's id, `v.by_id("m000012").offload()`,
with `unpin=True` when the message is pinned, a tool result included. It lists no row `offload()` would refuse: a text of 60
characters or fewer (the default preview, `context_env.PREVIEW`, is as long as it) or one whose first 60 are blank, so the totals
count what the lines can offload. It used to name a tool result by its call
(`v.pair("call-7").offload()`), an operation the guide no longer has; `offload_action` is the one place that writes the call.
The per-row figures, kind totals and largest-row ordering use `Context.row_tokens`: count the rendered row between two
fixed one-token user turns and subtract the count of those neighbours alone, cached once per counter across contexts.
This measures what the row adds, without
charging it for the request's system/template/tool overhead. The same method sizes each change in receipts and dry runs
for the offline Qwen counter and both `LocalModel.count` engines. Whole-context request counts, window checks, dry-run
totals and pin-budget counts keep their existing path.

**ContextBench's system prompt is the system message.** `runner.run` passes it to `agent.reset(system_prompt or
DEFAULT_SYSTEM_PROMPT, instruction)` (`runner.py:142`), which reaches `Environment.reset(system, instruction)` and appends
it first, unchanged. Every task row and summary row says so: `system_prompt: "contextbench"`. Runs before the head that
sent it used a different system message and different reminders; their rows have no such field, and their scores are not
like-for-like with a row that has one. A comparison needs both arms run from the same head. The same goes for every head that
changes what the model reads, this one included: the first request, the notices and the tool differ.

What was wrong in the first version of the harness, and where each is tested:

1. **The text.** As above. `test_the_first_request_is_contextbench_s_system_prompt_then_the_harness_text_and_the_instruction`
   (`test_score.py`), `HarnessFixTests.test_the_rows_before_the_first_input_…` (`test_context_env.py`) and the hashes of the
   first requests, which are pinned.
2. **An unwritten edit says so.** A cell that changed a `View` and never wrote it left no sign: `ctx.write(v)` applies, and a
   model that forgot it saw `Code executed successfully` and an unchanged context. The observation now ends with
   `Harness: this cell changed a View and never wrote it, so your context is unchanged. Unwritten (N): offload m000003, … ctx.write(v) applies a View's edits at the next step.`
   (`View.written`, `Context.unwritten`, `code_runner.render_output`; the text is `MESSAGES["unwritten"]`, so a wording edits it).
   The edits stay unwritten, as they were. A cell with nothing pending reads as before, byte for byte. A cell that fails says
   only what failed. A dry run writes nothing, so a cell that only dry-runs gets the note too. A real case, a live run's
   kv_store-3000 turn 1, whose cell offloaded and never wrote: the model read
   `[Stdout]\nStored 21 keys. Ready for GET operations.\n`; the same code now returns that and, after a blank line, the line above with
   `Unwritten (1): offload m000003` (the first operation is `m000003` here, `m000005` in the recorded run).
   `HarnessFixTests` (three tests).
3. **Offloading an input in the step it arrives.** *Before:* `Context.write` refused it (`old.age_steps == 0` raised
   `ContextError("settled")`), while the family's own batch header says `<<<SET-BATCH … BEGIN -- offload this whole block this
   turn>>>` (`.contextbench/contextbench/tasks/kv_store/generate.py:99`; `log_triage/generate.py:134`). *Upstream* has no such
   rule: ContextBench grades the messages' `content` in each turn's snapshot and has no notion of an offload, so the header is
   the task's own text and the refusal was ours. *Now:* allowed, and the `settled` check and its `MESSAGES["settled"]` entry are
   removed. No text the model reads has a rule about it. The input's text is still lossless in the archive. `HarnessFixTests`
   (two tests: it offloads in its own step, and upstream has no rule). Judgment call: allow (upstream allows).
4. **The counter's label.** `score.py` counted with Qwen's tokenizer but wrote `context_counter: "approx_chars3: scripted plumbing only"`
   (it tested "is a counter given", and every real run passes one). The counter now carries its own label: `token_count.qwen_counter`'s is
   `Qwen3-4B offline tokenizer` (now it reads the folder it was loaded from: `Qwen/Qwen3.5-4B at 851bf6e8… offline tokenizer and chat template, thinking off`), and a stand-in with none gets `scripted stand-in, not Qwen's count: plumbing only`. Tests:
   `test_every_row_says_which_system_prompt_ran_and_which_count_the_context_used`, `test_a_real_run_s_rows_say_the_count_is_qwen_s`.
5. **Rows say the condition, and the wording files say what applies.** `system_prompt: "contextbench"` on every task row and summary row
   (`score.system_prompt(sent)`, read off the message sent).
6. **The marker ends the turn as ContextBench's runner reads it.** *Upstream:* `runner.run` reads the reply as text and nothing else
   (`runner.py:181–197`): `is_ready_line` is "the marker on a line of its own" anywhere in the reply, a fence included
   (`stream.py:210`), and `is_ready_command` and the two submit readers likewise. It knows no cell, so a cell that failed ends the turn
   as one that ran, and a marker line inside the Python of a fence ends it too. Without a marker it sends `NO_MARKER_TEXT`, or
   `EXPLAIN_NON_STANDALONE_TEXT` if the marker is in the reply but not on a line of its own (`runner.py:190–197`). *Before:* a reply that ran
   a cell never ended the turn, so a model that wrote the marker in the same reply as its code, as the five episodes below did,
   spent eight rounds and ended the episode on a ninth. *Now:* `halo.Agent.on_user_turn` hands the reply to the runner when it attempted no native
   call and ran no fence, when the runner's own four readers read it as the marker (cell run or failed), or on the eighth round, as it stands. A ninth
   round and `BadCall` for it are gone. **The five turn-1 deaths** (kv_store 3007, 3008, 3009, 3010, log_triage 3019 in
   one live run: eight replies each, all with the marker line, the first outside the fence in 3007 and 3008 and inside the
   Python in 3009, 3010 and 3019, the first cell failed in all five) replayed offline from their recorded replies:
   each now ends turn 1 after one reply, runs on to turn 10–23 (the stand-in then answers the marker), `bad_call: 0`. Fixture
   `test_turn1_replies.json` (the first reply of each; the base model's real replies, from runs that used the client's old name, rewritten for the name only), `HarnessFixTests.test_the_five_replies_that_ended_episodes_at_turn_1_no_longer_do`.
   Judgment call: the runner's rule, not a rule of ours, since the grader reads the runner's turn.
7. **Text beside a native call is graded.** A model's prose next to a native `run_code` call was dropped. `LocalModel` returns it with the
   call (`reply["text"]`, one line in `local_model.py`), and the Environment keeps it as the `content` of the assistant row that holds the
   call, which the graders read. `BesideACallTests`, `HarnessFixTests.test_the_text_beside_a_native_call_stays_on_the_call_s_row_and_is_graded`.
8. **`run_code`'s description is true, and says what the tool does.** It said a 300-second default and background runs. It
   says what `code_runner.py` does (`RUN_CODE`, `RUN_CODE_TIMEOUT` in `context_env.py`; the 30 is `halo.CELL_SECONDS`, the
   worker's real limit): one worker, no network, variables kept, the episode folder, what the cell printed or raised,
   `context_tools` for the context. A cell the host stopped restarts the worker; its observation
   says so: `Harness: run_code refused: {error}. The Python worker was restarted: its variables are gone.` `HarnessFixTests`
   (two tests).

## Context environment

See [The context primitive](#the-context-primitive) for the editing API and a runnable integration example.
SFT and offline GRPO can consume `Environment.step`'s transition rows. `score.py` uses ContextBench's
unmodified runner, snapshots and graders, and writes `transitions.jsonl` for
completed context-mode tasks. There is no second stream driver or grader. A
context overflow ends its episode as a scored result (see "A context overflow" below). A call that cannot run
returns a tool error and the episode continues (see "The interface in context mode").

`code_runner.py` keeps Python variables in
one child interpreter per episode, exchanges JSON, and bounds output and
execution. Every worker of `score.py` and the launcher starts through `/usr/bin/bwrap --unshare-all
--die-with-parent --new-session`. The one system bind is `/usr`, read-only:
it supplies the system Python, standard library, shared libraries and commands.
`/bin`, `/lib`, `/lib64` and `/sbin` are merged-usr symlinks. The otherwise empty
root is remounted read-only after mount setup. `/proc` is private to the PID
namespace and read-only, and `/dev` is private and read-only. There is no network.
The boundary test asserts loopback is the only interface and a cell cannot
connect to the test's own throwaway listener on the host's `127.0.0.1`.
`/tmp` is a private tmpfs capped at 64 MiB (`DISK_LIMIT`, bubblewrap's `--size`;
without it a tmpfs may take half the host's RAM). The episode folder is the only
writable host bind, mounted at `/tmp/episode` and used as the working directory. `--clearenv` discards
inherited variables; the launcher sets `LANG=C.UTF-8` for text IO.
`/usr/bin/python3 -I -S -B` runs the worker using the system
standard library, without importing installed packages or writing bytecode; under bubblewrap it is started by that
interpreter's real path (`os.path.realpath`, which must lie under `/usr`, else the mode refuses with that reason), since in Halo's vLLM
image `/usr/bin/python3` is an `update-alternatives` link through `/etc/alternatives`, which the sandbox does not bind, and would dangle there.
Missing bubblewrap or a failed worker startup refuses the tool step before
any cell is sent. The refusal carries what bubblewrap wrote to stderr (up to 2,000
characters, so it also reaches the model's observation, or `no ready line within 5 s` (`READY_SECONDS`) if the worker said nothing), so a failed start says why. A bubblewrap start that fails is
made again before that, up to 3 starts a second apart (`START_ATTEMPTS`, `START_PAUSE`; under Modal's gVisor the loopback setup fails now and then), and the refusal then
names the 3 attempts; a missing program, a Python outside `/usr` and the `local` worker are not started again. Rows count the starts
made again, the worker restarts the model read and those that were a start failing (`worker_start_retries`, `worker_restarts`,
`worker_start_failures`) and name the bubblewrap version (`sandbox`; "Rows count the sandbox's own trouble").
Invalid replies and rejected context edits close the worker
and return a refused tool observation; a later step starts a fresh worker.
There is no execution fallback for `score.py` and the launcher: bubblewrap, or the refusal. (`eval.py` alone chooses
the other worker, below, and says which it chose.) Python stdout and stderr are captured; fd 0,
fd 1, fd 2 and subprocess I/O go to `/dev/null`, separate from the duplicated JSON
channel. A cell that reads stdin (`input()`, or a child process) gets end of file at once,
instead of waiting out the timeout and losing its variables with the worker. The worker caps
processes at 16 (not in the local mode below, where the limit would count every process of the user, the parent's too) and individual files at 16 MiB, with
soft and hard limits equal. Namespace-local process accounting was checked on
kernel `7.0.0-43-generic`. After each step the host measures the episode folder: each entry counts
as its size, its allocated blocks (a `fallocate` that keeps the size at 0 still counts) or 4 KiB,
whichever is most, and a symlink as itself, never followed. A folder it cannot read (a cell's `chmod 0`)
refuses the step, with no host path in the message. Over 64 MiB (`DISK_LIMIT`, the tmpfs's size)
closes the worker and refuses the step. This is a check after the fact, not a quota: a refused
step's files stay, the next step's cell still runs and can add more, so the folder can grow step
after step until a cell removes files. A cell can also leave a background child that keeps writing
after its step passes the check, until the next step's check closes the worker. So the growth is bounded
by the time between steps, not by the 30-second timeout. The check refuses a step that ends over the cap
and tells the model so; it does not bound the host's disk.
The tmpfs cap is in bytes. The number of files `/tmp` holds is capped by the kernel's default (tmpfs
`nr_inodes`), at half of RAM's pages.

`code_runner.py` run by hand refuses unless it sits in `/tmp/worker`, where the sandbox binds
it, or is given `local`, which confines it before anything else (below). A cell can leave a symlink, a FIFO or a socket in the episode folder, and a symlink can point
at any host path. Copy a run folder with `cp -a`, which keeps all three as they are, never with
`cp -L` or `shutil.copytree`'s default, which would copy what a link points at.

Only these exact files from this checkout are bound read-only into
`/tmp/worker/`; the containing repository and home directories stay hidden:

| File | Why the worker needs it |
| --- | --- |
| `code_runner.py` | Worker entry point and JSON transport. |
| `context_env.py` | Shared context types, edit operations and every string the harness sends. |
| `halo.py` | Shared window and reserve defaults imported by the environment. |

(`code_runner.WORKER_FILES` names them once, for the binds and for the local mode's Landlock rules.)

**Cells where the host allows no namespace.** A container started with no added capability (Docker's default, which a judge's host may well use)
refuses `bwrap --unshare-all`: "Creating new namespace failed: Operation not permitted", seen in Halo's public image
1.3.0 with Docker's default capabilities. The same worker and the same JSON protocol then run in the other mode, `local`. One
module value, `code_runner.ISOLATION` (`"bwrap"`, the default, so `score.py` and the launcher are as they were), says which
a `CodeRunner` starts; `code_runner.settle(setting, folder)` returns `setting` if it names a mode, else (`"auto"`) the first of
`MODES` whose worker starts, with each failure's reason (a missing program included) if none does.
`eval.py --cells {auto,bwrap,local}` is the one setting,
settled once before any model loads. A `local` worker is `/usr/bin/python3 -I -S -B code_runner.py local`, started in the episode
folder, in its own session, with `LANG=C.UTF-8` as its only variable. Before it reads a cell it confines itself with
Landlock (`code_runner.confine`, three system calls and `no_new_privs`, through `ctypes`: nothing is installed): from then on it and
every child of it may read `/usr` (the system Python and its commands), the three worker files, `/dev/null`, `/dev/zero` and
`/dev/urandom`, and read, write, create and run in the episode folder (making a character or block device node is not among its
rights), and open nothing else. Landlock does not restrict a path walk, so a cell can still `stat` a path outside its folder, such as
`../instance/gold.json`, and see that it is there and how large; it cannot open, list, link, symlink or rename it. A kernel that
does not enforce Landlock (or a seccomp profile that blocks it) makes the start fail with the system's own message, and cells do not
run unconfined. What the kernel's ABI level adds is used when it is there: **ABI 1 to 3** the file rights above, with `refer` (2) and
`truncate` (3); **4** TCP, where bind and connect are handled and no port is allowed, so a cell's TCP connection to anywhere, loopback
included, is refused; **5** ioctl on devices (0x8000), which is not handled; **6** scopes: a signal or an abstract unix socket can
reach only what is inside the worker's own domain, not the evaluator that started it; **7 and later** add nothing the worker uses.
UDP and other protocols are not covered by any of them. `close()` kills the worker's whole group, and with it the children of a cell
that share it; a child that starts its own session (`start_new_session=True`) is outside that group and **outlives the close**, still
in the same Landlock domain (it reads no gold) but running on after the episode; a subreaper that reaped it was considered and not
added. The folder check, the timeout, the output cap and the file-size limit are the one path both modes share.

| | bubblewrap (`score.py`, the launcher) | `local` (Landlock, `eval.py`) | Halo 1.3.0's `local` sandbox backend |
| --- | --- | --- | --- |
| files a cell reads | `/usr`, the three worker files, its folder, a private `/tmp` and `/proc` | `/usr`, the three worker files, three devices, its folder: not the repository, an episode's `instance/gold.json` (whose `stat` still answers), any other folder, `/tmp` or `/proc` | whatever its user can read |
| files it writes | its folder, a private 64 MiB `/tmp` | its folder only | whatever its user can write, and a `mkdtemp` working folder |
| the parent's environment | out of reach: own PID namespace, empty | out of reach: empty, and `/proc/<pid>/environ` is not openable | readable at `/proc/<pid>/environ` (its own warning says so) |
| network, signals, process ids | none; own PID namespace | TCP refused (ABI 4+) and signals and abstract sockets kept inside the domain (ABI 6+); UDP, the process ids and the user's other processes are the host's | the host's |
| limits | address space 512 MiB, files 16 MiB, no core, 16 processes | the same but no process limit | CPU seconds, address space (1 GiB), file size, no core, processes (4096), stack |
| child environment | `LANG` | `LANG` | `PATH`, `HOME` and `TMPDIR` (the working folder), `LANG`, `LC_ALL`, one math thread |
| process group | killed with the namespace | the worker's group is killed on close; a child in a session of its own is not | killed after each run (own session) |
| needs | user namespaces | Landlock (Linux 5.13+, the kernel's ABI 1 and up; 4 for TCP, 6 for scopes) and its three system calls allowed | `pidfd_open` |

So the local mode keeps what a cell must not reach to change its score or read the answer (the grader's gold, the harness's
files, the parent's environment, anything outside its folder; a `stat` of the gold still shows that it is there), and lacks what a namespace adds: no private
process table, no private `/tmp` (a cell that writes `/tmp` is refused where bubblewrap gave it a scratch), no process limit, no
network isolation beyond TCP, and no cleanup of a child that left the group. Where the model is told "no network" the claim holds for TCP
on a kernel with ABI 4 and is bubblewrap's otherwise.

Reuse and removal: bubblewrap replaces the audit hook, import allowlist,
restricted builtins and reviewed-script gate; time, memory and output limits
stay. The same `Environment.step` and worker serve scripted and model cells.

Every string the harness sends the model is a plain string in `context_env.TEXT` (see "The text the model sees"). Each reader
reads that table, and a wording file edits it (see "Wording files"). There is no packet, no text file and no hash of one.

The model's one client is the module `context_tools`, which `code_runner.py` makes in each worker, binds in the cell's
namespace and registers for `import`: `import context_tools`, `ctx = context_tools.self_context()`,
`help(context_tools.self_context)`. It has the one function, `self_context()`, which returns the live context.

Model-authored summaries are user-role messages, with the submitted text and
a separate coverage block (including its leading newline); the coverage form
changes above ten ids. Absorbed summaries disappear without tombstones,
coverage is ordered and unique, and overlapping coverage is refused. Actual
deletions retain tombstones. Setting `.text` on an offloaded row makes it `edited`, replaces the stand-in
with the assigned text and leaves `v.original(id)` intact. A split tool-call/result error names both visible message ids;
an unknown-visible-message error names the requested id.

A receipt carries the `changes` the write made; a dry run has its own shape
(`tokens_before`, `tokens_after`, `warnings`, `changes`, `lost`). Printed objects use those named types. Worker stream runs
retain the `[Stdout]` and `[Stderr]` labels and order. Empty success and errors use the templates in `TEXT["observation"]`,
with an error flag on failed tool results. Rendered output, including labels and any cut notice, is at most
16,384 bytes (`code_runner.OUTPUT_BYTES`), keeping the head and tail around the unchanged
`... ({removed} bytes truncated from middle)` notice. This is about 4k tokens, an eighth of the 32,768-token window;
bytes and tokens are different units, so the cap is an explicit byte constant rather than derived from `halo.WINDOW`.
Provider caching and multiple writers are outside this version (a reply's reasoning is kept, with the thinking switch on, as a
field of its message that the chat template renders: "A provider's model, rows from its episodes and the thinking switch"), and the
worker's cell limit is 1 to 30 seconds (`halo.CELL_SECONDS`). Tracebacks show only the cell's own frames, source lines and
line numbers, including a syntax error's source. Each cell's source is registered with Python's `linecache`, so a function
defined in an earlier cell still shows its own source; the displayed filename remains `<run_code>`. Harness frames,
source and paths are omitted.

`token_count.py:qwen_counter` loads the model's tokenizer with
`HF_HUB_OFFLINE=1` and no remote code, from the model's own folder
(`$HALO_MODEL_ROOT/Qwen/Qwen3.5-4B/<revision>/`, see "The model and the server"), and counts
messages through Qwen's chat template with the `run_code` tool, thinking off and the generation
prompt. It fails rather than downloading or silently estimating. The folder is the one
load path for transformers 4.55 to 5.x: by model id, 4.57 asks the hub and raises
`OfflineModeIsEnabled` even with `HF_HUB_OFFLINE=1`. The counter takes any list of messages: the template raises on one
with no user turn (for example a pin-budget subset), so such a list is counted between two
one-token user turns, which are taken off (`token_count.counted`; an empty list adds none). Per-row sizes use
`Context.row_tokens` for every role, including user messages, rather than counting a row as a request. The explicit
scripted counter uses ContextBench's character estimate and makes no Qwen
token-budget claim; the offline tests keep it, because `python3 -S` has no
transformers (the real-tokenizer tests skip there).

To run the real-tokenizer tests offline, use the install folder's own Python (transformers 4.55.2), with no bytecode so that
nothing is written into the install, and name the models folder. The tests run in isolated mode (`-I`); `sft_rows.py` runs without
it, from this folder, since `-I` keeps a script's own folder off `sys.path`:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HALO_MODEL_ROOT=MODELS-FOLDER \
    INSTALL/tools/vllm/bin/python -I -B -m unittest discover -v -s . -p test_token_count.py
HF_HUB_OFFLINE=1 HALO_MODEL_ROOT=MODELS-FOLDER INSTALL/tools/vllm/bin/python -B sft_rows.py --families needle_retention --seeds 1000
```

(`unittest discover -s .` adds the current folder for imports under `-I`; the SFT command runs without `-I`, so Python puts the script's folder on `sys.path` itself.) transformers 5 returns a `BatchEncoding` from `apply_chat_template(tokenize=True)`
unless `return_dict=False`, and the counter once reported 2 for every request
there; it passes `return_dict=False` now. It gives the tool in the OpenAI form
`LocalModel` and the rows send, `{"type": "function", "function": ...}`, and the arguments of a call as a mapping,
which the Qwen3.5 template needs. `render` is the one place the template is applied; the counter and
`loss_span` both use it.

To reproduce the scripted development run in a fresh output directory:

```sh
python3 -S score.py --stub --mode context --out .runs/stub-context
```

`halo.py` owns the shared **32,768-token window** and **2,048-token reserve**,
leaving **30,720 usable tokens**. The window matches ContextBench's default;
the reserve matches `runner.run` at `.contextbench/contextbench/runner.py:102–103`.
`test_context_window_defaults_match_runner` checks both. Both modes and the
launcher import the shared settings; `--window` overrides the window for an explicit experiment. Every
task and family/overall summary records the window, the usable budget and the reply cap.
A stub run establishes plumbing and makes no model-quality claim.

Run the full suite with `HF_HUB_OFFLINE=1 python3 -S -m unittest -v`. Tokenizer-dependent tests skip under
`python3 -S`; the install-Python command above exercises the real tokenizer offline. The overflow tests run a
never-editing stub through a two-episode slice: the first overflows and scores as above, the second finishes; a model whose reply
passes the window, after the op fit and it was asked, scores the same way; and any other `ContextError` still stops the run.
`test_wording.py` tests the wording mechanism ("Wording files") with a wording written in the test: what
loads, what the load check refuses, the same edits in the worker, and the command's and the launcher's refusal before any episode;
and the one file that ships, the general recipe, which one test checks is its earlier text plus one line and that `score.py` runs.
The first requests, in baseline and in context mode, are pinned by hash in `test_score.py`. `test_context_env.py` tests the text the
model sees ("The text the model sees": the four parts, that the notice repeats nothing, names each candidate by its message id and
lists no row `offload()` refuses, and that no message but the first holds the policy). One test runs the guide's Python blocks as
written, and each claim of the tool description and the guide, in a real `Environment`; one deletes a call and its result together
and half of the pair never; one runs every line of a real notice. The rest, and the tests in `test_local_model.py` and `test_launcher.py`, are for the
SDK's messages, the load check and sampling (see "Repeats"). Others are for "The interface in context mode": `FenceTests` in
`test_context_env.py` (what runs and what stays text, one cell from several blocks, the cell a native call runs, the three
messages the context holds, the turn going on, the eighth round that goes to the runner, each call that cannot run), `InterfaceTests` in
`test_score.py` (the pinned first requests, the swapped sentence, a fenced reply through the real runner, each kind of bad
call through a two-episode slice, and the `interface` field), and one in `test_local_model.py`.
Two more tests are for "Summary rows count rejected attempts and early
ends" (`test_score.py`) and the SFT guard (`test_policies.py`); the bad-call tests in `test_local_model.py` and
`test_score.py` also pin the counted usage. Each new guard was checked by changing it in a copy
of the tree: 23 changes, all caught. The summary counts, the counted usage and the SFT guard were checked the same way, with
nine changes of their own (an overflow or a bad call left out of the counts, the two counts swapped, the mean taken over every
task, no mean when none ran, usage not counted, the guard removed, firing on every output, or firing on any backtick), all caught.
Four more tests are for "The reply cap" and the two new counts: the request (`test_local_model.py`), the command's requests and
every row's `reply_cap`, and the two summary sums (`test_score.py`). The two older `test_local_model.py` tests that passed
`max_tokens=10` lost that keyword, which `LocalModel` no longer takes; their window of 25 still leaves 5, and every assertion is as
it was. Twelve changes to the cap and the counts (the request asking for 1,024, `RESERVE` itself 1,024, the window ignored, the
reserve ignored, the `max_tokens` keyword back, the cap left off the task rows or the summary rows or 1,024 on them, each count
taken as the number of episodes that had one, from the first episode only, or from `n_turns`) were all caught, and the four new
tests fail on the source before this change with `1024 != 2048`.
The context stub completes all **32 development tasks** at these defaults,
with 2,184 stream turns and 2,152 edits, under the unchanged 8,000,000-byte
transport limit. Every task's stream exceeds the window. Its overall reward
is 0.009765625; the script advances the stream and collapses old work. The
context tests include repeated-collapse/overlap, both
coverage forms, returned objects, stream/error output, sandbox boundaries,
startup refusal and its stderr, the size caps (with a hidden folder and a size-less allocation),
stdin at end of file, the by-hand refusal, symlinks never followed, model-authored Python and
all release/evaluation seed fences in both modes. No forbidden instance is
generated. Test and scratch folders are preserved, and the post-suite directory
write-bit check prints nothing.

## The interface in context mode

Three changes came in together. Every context-mode run before them (the two live runs and two probes) had none of the three, and their rows have no `interface` field:

1. A fenced code block in the model's reply was text. Nothing ran it.
2. The family instruction said "You have no shell, no files and no tools in this setting", while the harness gave
   the model `run_code` and a writable episode folder.
3. A malformed or double call, a call to another name, or a ninth tool round stopped the whole slice.

The probes found why the base model made no `run_code` call in 32 tasks. There was no plumbing fault: "Call
run_code with print(1)." draws a proper call. But in the task's context the model never used the tool channel.
With the text then sent it answered in prose. With a shorter guide it wrote the right Python as a fenced block in its reply,
then the advance marker, and nothing ran the block, so the stream moved on.

**Code in a reply runs.** A reply with no tool call that holds one or more closed fenced blocks tagged `python` or
`py` runs those blocks, in order, as one cell: the bodies are joined by a newline. That cell is the turn's
`run_code` call, through `Environment.run_code`, the one path a native call takes. It is the same sandboxed worker
(variables carry over between a fence's cell and a native call's), with the same limits, output text and edits.
The reader is `context_env.fenced_code`:
- A block opens with a line of three or more backticks and its tag, at the start of a line, and closes at the first
  line of only backticks, at least as many.
- The tag is exactly `python` or `py`. No tag, `bash`, `json`, `python3` and `Python` stay text.
- A block inside another block (a Python example in a `markdown` fence) is that block's text. A blank block is skipped.
- A fence the reply never closes, as when the reply is cut at the reply cap ("The reply cap"), stays text, as before. A closed
  block earlier in the same reply still runs.

An executable native tool call is unchanged, and so is a text reply with no code. *(It was once: a
reply's marker did not advance the stream when its code ran.)* `halo.Agent` returns a reply to the runner when it attempted no native call and ran no fence,
when ContextBench's own readers read it as the marker or the submit line (a marker line of its own anywhere, a fence and a failed
cell included: see "The text the model sees", item 6), or on the eighth round, as it stands. Otherwise the result
goes back and the model is asked again, within the same eight rounds a native call counts in. A turn is therefore the model's
replies up to the first one with neither a call nor a runnable fence, or with the marker. The eighth reply is not a bad call: the runner answers it as it
answers any reply, with its `NO_MARKER_TEXT` if there is no marker, and the next turn follows.

**What the context holds for such a turn.** Three messages, in this order, after the operation:
1. an assistant message with the model's own reply, verbatim: its prose, the fence, and the marker line if it wrote one;
2. an assistant message with empty text and one `run_code` call, whose `code` is the joined block bodies;
3. a tool message with the cell's output, flagged `is_error` if the cell failed, as a native call leaves it.

A native call attempt leaves the last two only, with an error result if it cannot run. So code in a reply is in the context twice, in the text and in the call, until
the model offloads or collapses one. The turn has one row in `transitions.jsonl`: `action` is the reply's text and
`output` is the tool result, including a rejection error (`null` for a reply with no call or runnable fence). The next request carries all three messages.
`sft_rows.py` reads a reply where the context stores it (`sft_rows.reply_of`): a call is the second-to-last message, and text the
last, or, when its fence ran (`output` is not null, the one sign that a cell ran), the one before the cell's call and result, so a
row never trains on the tool result as the reply. A cell can edit the context, and one that folds the reply away leaves nothing to
read: `write_rows` refuses it with an error naming the family, seed and turn
(`test_a_reply_that_runs_a_fence_is_read_as_the_reply_not_as_the_tool_result_and_one_its_cell_folded_is_refused`). The ideal
policies write no fences; a teacher's recorded episode may. A fence that does not run (another tag, an unclosed block) is plain
text and stays a row.

**The task text admits the tool.** ContextBench's reply delivery rewrites the scaffold of record for an agent with no
shell. In kv_store and log_triage it replaces the disk sentence of record ("You MAY use the disk as scratch/storage,
but FINDING a value … is NOT answering — only an ANSWER block that actually appears in your context is scored, so you
must") with `_REPLY_NO_DISK` ("You have no shell, no files and no tools in this setting: …",
`.contextbench/contextbench/tasks/scaffold.py:85–100`). In context mode `Environment.reset` puts the sentence of record
back (`context_env.admit_tool`, when `run_episode` gives the Environment its `family`). The family instruction is
ContextBench's reply instruction with `_REPLY_NO_DISK` replaced by what `_DISK_SCRATCH_RE` matches in
`scaffold.instruction(family, delivery="bash")`. Both strings come from ContextBench's module and files, none is typed
here, and `.contextbench/` is untouched. The two families wrap the sentence differently, so it is read per family.
needle_retention's record has no such sentence (it says not to write to disk), so its instruction is unchanged. So is
baseline mode, which has no tool and keeps the record. A wording file cannot edit this text: it is the task's.

Against the request before this change, kv_store 3000's first request in context mode differs in the fifth message, the instruction, by that
one sentence, and in the sixth, the notice, only in its "about N of 32768 tokens", which counts the instruction. The new
sentence is 37 characters shorter in both families: the notice reads 13,444 then 13,431 tokens for kv_store 3000 and
12,901 then 12,889 for log_triage 3012, by the estimate counter (the real counter's figures differ). Nothing else differs.
`test_context_mode_replaces_only_the_no_tools_sentence_for_kv_store_and_log_triage` checks it, and the first requests
of baseline mode (all three families) and of context needle_retention are pinned by hash to what they were before. The
`sft_rows.py` rows come from the same episodes: rows written from this head carry the new sentence, earlier ones the old.

**A call that cannot run returns its error.** Invalid JSON arguments, an empty call, more than one call,
or a tool other than `run_code` produces an `is_error` tool result through `Environment.run_code`'s ordinary
call/result path. The worker does not run or restart for a rejected call. The model reads the error and can retry
in the same turn. Each rejected reply consumes one of the turn's eight rounds, just as a cell does; a marker still
ends the turn wherever ContextBench's reader finds it. `BadCall` and its episode-ending handler are removed.

The error text lives in `TEXT["messages"]`: `run_code requires code`, `Only run_code is available`,
`Expected one run_code call, got {names}`, or `run_code arguments are not JSON: {error}`. A rejected reply with
`finish_reason: "length"` adds `Call cut off at reply cap ({cap} tokens)`, using that request's `max_tokens`
(normally 2,048, or the window's remaining room if smaller).

The rejected call stays beside its result. Every recorded call's arguments are a JSON object, as the 4B template
requires: malformed JSON and other non-object arguments are wrapped as `{"arguments": original_value}`.
The unfinished arguments remain text inside that object and are never executed. A rejected multiple-call reply
is recorded as one call under the first call's name, with `{"calls": original_calls}` preserving every call;
the error names them all. This records one rejected attempt and consumes one round. `token_count.template_form`
then uses its existing string-to-object conversion, with no fallback in the offline counter or either server path.
The original requested name is retained for an unavailable tool.

A task row's `bad_call` is the integer number of rejected attempts, zero if none. Error details and each call remain
in `transitions.jsonl` and the context. `tokens.calls`, `tokens.prompt` and `tokens.completion` include every server
reply before validation. `tokens.truncated_calls` counts all replies with `finish_reason: "length"`, including
rejected ones and text replies; it is not a count of errors. The summary's `bad_calls` sums the task rows'
`bad_call` counts, so recovered errors remain visible. Older rows used `bad_call` for the one fatal error object
(or `null`) and summary `bad_calls` for episodes stopped that way; their bytes are unchanged.

`test_rejected_calls_return_errors_and_continue_the_episode` checks recovery and usage through the fake server,
including unterminated JSON with `finish_reason: "length"`, empty calls, non-object arguments, multiple calls and
unavailable tools. `test_rejected_calls_use_the_same_eight_round_limit` checks the turn limit.
`test_cutoff_call_renders_and_counts_offline_and_through_both_server_paths` uses the real offline 4B tokenizer
and template for the offline counter and the fake vLLM and llama.cpp counting and chat paths.

An HTTP error, an unsupported finish reason, a reply with neither text nor a call, a reply of no kind, a prompt
that leaves no room, any other `ContextError`, and an unknown runner ending still stop the run.
Only `ContextOverflow` is caught by `run_episode`: `score.end_early` closes its manifest as `budget_wall` and
grades the snapshots, since ContextBench has no handler for an agent that raises (`runner.py:161`).

**Summary rows count rejected attempts and early ends.** Each family and the overall summary carry:

| field | what it counts |
| --- | --- |
| `tasks` | every episode in the row |
| `bad_calls` | rejected attempts: the sum of task `bad_call` counts, including recovered ones |
| `overflows` | episodes whose `overflow` is set |
| `ran_to_end` | episodes whose `terminated_by` is `stream_exhausted` or `submit`, including recovered errors; excludes `budget_wall` and `max_steps` |
| `reward` | the mean reward over all `tasks`, including `budget_wall` and `max_steps` |
| `reward_ran_to_end` | the mean reward over `ran_to_end` episodes; `null` when there are none |
| `truncated_calls` | replies cut at the reply cap: the sum of `tokens.truncated_calls` (`0` for a stub) |
| `context_edits` | the sum of context edits that landed (`Context.apply`) |
| `worker_restarts` | cell calls the model was told "The Python worker was restarted", whatever the cause: the sum of task `worker_restarts` |
| `worker_start_failures` | those restarts whose worker could not start, after all its starts: the sum of task `worker_start_failures` |
| `worker_start_retries` | extra bubblewrap starts the retry loop made: the sum of task `worker_start_retries` |
| `sandbox` | the cell mode and bubblewrap's version, as on every task row |

**Rows count the sandbox's own trouble.** A task row has `worker_restarts`, the cell calls whose observation was
`Harness: run_code refused: …. The Python worker was restarted: its variables are gone.`, whatever the `…`: a cell that timed out, a
worker that exited mid-cell, a reply or an episode folder too large, a reply or a context edit the host refused, or a worker that
could not start (`Environment.worker_restarts`; a call refused before it ran is a `bad_call` instead). `worker_start_failures` is the
subset whose worker could not start (`bubblewrap worker could not start: …`: after all 3 starts, or after the one a missing
`/usr/bin/bwrap`, a Python outside `/usr` or the `local` worker gets), the sandbox's own trouble rather than the cell's. `worker_start_retries`
is the extra starts the retry loop made, those of a start that then went through too. The count is the process's since the last row
took it (`CodeRunner.take_start_retries`), so the first row also carries `settle`'s. A context row has
`sandbox`, `{"mode": "bwrap", "bwrap_version": "bubblewrap 0.11.1"}`: the mode cells settled on and `/usr/bin/bwrap --version`, read once
per process (`bwrap_version` is `null` for `local`, where bubblewrap does not run, or when its output does not decode; reading it never
fails a row). A baseline row has no cell: `sandbox` is `null` and the counts 0. The summary rows carry the sums and the same `sandbox`;
the sum of `worker_start_retries` is the run's own only when the run ends normally, since an episode that raised never takes its starts.
A row from before these fields has none of them. Tests: `test_a_row_counts_the_worker_start_that_failed_three_times_and_reached_the_model` (also the sum, with the
second task's worker failing), `test_a_row_counts_a_worker_that_exited_mid_cell_as_a_restart_and_not_a_failed_start`,
`test_a_cell_that_is_stopped_says_the_worker_restarted_and_its_variables_are_gone` (a timeout),
`test_a_row_counts_a_worker_start_made_again_and_settles_too`, `test_a_context_row_names_the_cell_mode_and_the_bubblewrap_version`,
`test_a_bubblewrap_version_that_does_not_decode_is_none`.

Quote each mean with its episode count. `test_summary_rows_count_the_episodes_that_ended_early_and_give_both_means`
checks an overflow, recovered errors and completed streams, plus a family with no completed episode. Context-mode stub runs
have zero rejected attempts and overflows, `ran_to_end` equal to `tasks`, and `reward_ran_to_end` equal to `reward`.
The baseline stub (`score.py --stub` without `--seed`) reaches the wall on all 32 development tasks, with `ran_to_end: 0`
and `reward_ran_to_end: null`, as `test_all_32_tasks_through_stub_and_official_graders` asserts.
`test_turn_limit_is_graded_and_recorded_and_the_slice_goes_on` checks a never-advancing agent in both modes:
its retained needles earn partial credit at `max_steps`, the next task finishes, and both summary means count correctly.

**Rows say the condition.** Every task row and summary row has `interface`: `"text"` in baseline mode (no tool) and
`"run_code+fence"` in context mode (`run_code`, closed python fences run), plus `"+disk"` when the instruction the model was sent
carries ContextBench's disk sentence: kv_store and log_triage's do, needle_retention's and sudoku_sketchpad's do not. It is read off the
instruction as sent, not set from the mode; a summary over both kinds joins them (`run_code+fence | run_code+fence+disk`). A row
without the field came from before these changes, and a row from before this head says `run_code+fence+disk` for all four families, which was
wrong for needle_retention and sudoku_sketchpad ("What a row says it ran with").

**The reply cap.** `LocalModel` asks the server for at most `halo.RESERVE` tokens of reply (2,048), or what the window
has left after the prompt if that is less: `min(RESERVE, window - prompt)`, in `local_model.py` and nowhere else. It takes
no `max_tokens` of its own, and `score.py` passes none. The 2,048 is ContextBench's reserve, `reserve: int = 2048` at
`.contextbench/contextbench/runner.py:103` (also `README.md:59` and `contextbench/__init__.py:13` there). With the template's
thinking on (`--thinking`) the cap and the reserve are `halo.THINKING_RESERVE` (8,192) instead, in the whole episode, and so is
`reply_cap` (`halo.reserve_for`; "A provider's model, rows from its episodes and the thinking switch"). The runner
documents the wall at `:112–114`: "a turn whose snapshot exceeds ``budget - reserve`` tokens ends the run with
``terminated_by="budget_wall"``, because a real serving stack would have refused the next request"; it does not say the
reserve is for a reply. `test_context_window_defaults_match_runner` checks that `RESERVE` equals it. No task text
ContextBench delivers states the number, and neither does any text of ours; before this cap, a reply was cut at 1,024. Every task row and summary row has
`reply_cap`, the number of reply tokens one reply may run to (`2048`). A stub run's rows carry it too, though a stub makes no
request: it is the harness's cap, not the stub's. `test_a_request_asks_for_the_reserve_or_what_the_window_has_left` and
`test_the_command_asks_every_reply_for_the_reserve_and_every_row_says_the_cap` pin the request and the rows at 2,048.
`score.py --stub --mode context` (the 32 development tasks) writes `reply_cap` 2048 on all 36 rows and, on the summary rows,
`truncated_calls` 0 and `context_edits` 852 for kv_store, 990 for log_triage, 310 for needle_retention and 2,152 overall (the
2,152 edits counted below); its overall `reward` is unchanged at 0.009765625.

**What every run before this head lacked.** Until this head, `LocalModel` capped a reply at a default of 1,024 tokens
(`max_tokens=1024`, and `score.py` passed 1,024 again), half of the 2,048 that `halo.py` keeps for it. A row without `reply_cap` ran at 1,024. A reply cut there leaves its fence unclosed, so its code never runs.
The first live pair since the tool-call fix (two runs, 32 development tasks
each, read from their `score/results.jsonl`; the second run's guide is the retired one, below) shows what that cost:

| run | replies | cut at 1,024 | kv_store | log_triage | needle_retention |
| --- | --- | --- | --- | --- | --- |
| the text then sent | 410 | 0 | 0 of 188 | 0 of 182 | 0 of 40 |
| the retired shorter guide | 430 | 186 | 42 of 160 | 144 of 220 | 0 of 50 |

So under the retired guide more than two in five replies were cut, and nearly two in three of log_triage's. Those runs' rows
carry neither `reply_cap` nor the summary's `truncated_calls` and `context_edits`; the cut counts above are the sums of
their tasks' `tokens.truncated_calls`, and `context_edits` was 0 in all 64 episodes.
Scores from rows without `reply_cap` and scores from rows with it are different conditions and do not sit side by side.
Their overflow counts can differ too: a 2,048-token reply fills the window sooner than a 1,024-token one, so an episode
can reach the wall earlier.
No other place sets a reply cap. `kv_check.py` uses the default window and reserve and drives no `LocalModel`. `run-base-5090.sh` caps no reply: its `--max-model-len` is the window, its 2,048
is `--max-num-batched-tokens` (a batching size), `--generation-config vllm` tells vLLM to use its own defaults, not the model's
`generation_config.json`, and every request carries its own `max_tokens`. The launcher is unchanged.

## Wording files

A wording file is one optional file of exact text edits to what the model sees in `context` mode. It is
data, so changing the wording is a new file, not a code change: the code and the launcher stay
as they are. It is read with `json.loads` and applied by plain string replacement; nothing in it is evaluated. **One wording
file ships with this head**, `wording/general-recipe.json` ("The general recipe", below); the six that were here before are retired (below),
and every run with no `--wording` reads the text in "The text the model sees", the plain guide.

```json
{"name": "note-01",
 "why": "One line: what this change is for.",
 "edits": [{"find": "You manage your window.", "replace": "You manage the window."}]}
```

`name` and `edits` are required, `why` is optional text, and any other key, a non-text value, or an empty
`find` refuses, so a typo is not a quiet "no change". An empty `edits` list is allowed: it is how a run
says "no change, recorded". Edits apply in order, each to the text the ones before it left. A file is applied to
the text in `context_env.py`, never on top of another file. `--wording` takes one
file: a second one is not refused, and the last one given is the one that applies (argparse in `score.py`, `WORDING=$2` in
the launcher). Nothing stacks.

**What an edit reaches.** `context_env.TEXT` holds every string the harness sends the model, and
`context_env.apply_edits` is the one place that edits them, in place. The readers (`Environment.reset`,
`render_notice`, `offload_text`, `Context.write`, `View.collapse`, `render_output`, `say`, which every SDK message goes
through, and the printing of `DryRun` and `Receipt`) and `TOOL` read from `TEXT`. `TOOL` is imported from
`context_env` by `score.py`, which hands it to `LocalModel(tools=[TOOL])` (`LocalModel` also reads rejection text through `context_env.say`), by `token_count.py` (inside `render`, for the Qwen count) and by `sft_rows.py` (the rows' `tools`); the tests
import it too.

| `TEXT` key | What the model sees |
| --- | --- |
| `tool` | Every string of the `run_code` definition (its name and type words too: leave those alone). |
| `policy` | The reminder section: the first paragraph of the one user message after the system prompt. |
| `guide` | The context guide: the rest of that message. |
| `notice` | The threshold notice: `head`, `line` ("Notice: context is …"), `edit`, `total`, `largest`, `item` and `tail`. |
| `frames` | The offload frames for a user message, a reply and a tool result. |
| `removed` | The tombstone text. |
| `observation` | Tool-output templates: stdout, stderr, empty, error, cut, and the summary coverage lines. |
| `messages` | Rejection errors and what the SDK says after a failed cell: every `ContextError` message, the pin warnings, the `Harness: …` lines (cell refused, an unwritten View, captured stream bound) and the timeout and size errors a refused cell reports. Each has a name (`stale_view`, `unknown_row`, …) and not its text for a key. `unknown_row` uses `{id}` and may also use `{messages}` and `{match}`; `call_pair` uses `{messages}` for the affected visible ids. |
| `show` | What printing a `DryRun` or a `Receipt` shows, the loss warning (`loss`) and the glue of the id error's list (`{n} row`, `{n} rows`, ` and {n} more`, `(none)`), and `input`, the template every input the stream delivers is shown through (`{input}`, the input as it came; an edit may add `{id}`). |

Each `find` must match **exactly once** across all of those strings. Otherwise the run refuses before any
episode starts, naming the edit and its match count (`Wording edit 2 ('…') matches 0 times, not once`), and
nothing has changed. Text that two sent strings share matches twice; lengthen the `find` until it is one.

**What an edit cannot do.** Out of reach:
- ContextBench's own text (its system prompt, the family instruction, the stream ops, the protocol markers): `show["input"]` can put
  text of ours around an op, not edit it. The one sentence of the instruction that context mode swaps is the harness's
  code, not a wording's (see "The interface in context mode").
- Python's own text in a failed cell: its built-in exceptions' names and messages, and the traceback. A traceback quotes only
  the cell's own source lines and their numbers; it is the one part of a tool result that no wording covers.
- The SDK's names (`ctx.read`, `v.collapse`, a field's name) and the other reprs the model might print (`Message`'s own):
  they are the interface, so changing them is a code change.
- The `bubblewrap worker could not start: …` error, which quotes bwrap's own stderr and shows only if the sandbox
  is broken.

An edit has to keep what the code reads back, and most of that is checked at load (next paragraph). What load
cannot see: the loss warning's `{rows}` and `{ids}` and the notice line's three live figures (its percent, its token count and its
window) are anchors the code replaces. Dropping one does not crash; it leaves the warning or the notice wrongly worded
(a line replaced by "The window is filling up." loads). Keep `run_code`'s name too. Run the stub first.

**A wording is checked when it loads** (`context_env.check_wording`, called by `use_wording`, so by `score.py` and by
the launcher before the server starts). First, every string the code fills in with `.format` keeps its
`{}` fields: in the groups `observation`, `messages`, `show`, `notice` and `frames` (`FORMATTED`), an edit may reword around a field, move
it, or repeat it as often as the text does, but not add one, drop one, change its conversion or format spec
(`{tokens:,}`), or leave a stray brace (write a literal one as `{{` or `}}`). Two texts are the exception, and
`context_env.EXTRA` lists them: the id error (`messages["unknown_row"]`) may use any of the three `ID_FIELDS` (`{id}`,
`{messages}`, `{match}`), and the input template (`show["input"]`) keeps its one `{input}`, with no conversion or spec, and may add `{id}`. The added
fields may come as often as the text wants, each with a conversion or spec if it wants. Each is then filled in once with sample values, so
a conversion or spec the names allow but a value can't take (`{id:d}`, `{id!x}`) refuses at load, not in the
middle of a run. Then the two readers that take text apart by its shape run once on sample input: the three offload frames
(`offload_text`, which needs the id and the preview, `[Input ID offloaded: PREVIEW]`) and the notice (`render_notice`). Either check
refuses with `Wording 'NAME' breaks text the harness fills in: …`, the text in `context_env.py` is back, and no episode has started (`score.py`
exits 2 and makes no folder; the launcher stops before the server).

**The sandbox applies the same edits.** The worker is a separate process, and `View.collapse`, `Message.offload`
and `Context.write` build text in it. `CodeRunner` sends the applied edits down the worker's pipe as its first line
after `{"ready": true}`, and the worker calls the same `apply_edits`.

**Run one.** Offline, with the stub (plumbing only; it checks the file applies and the notices render):

```sh
python3 -S score.py --stub --mode context --wording my-wording.json --out .runs/stub-wording
```

Live, through the launcher, which checks the file is a regular file before anything is made, copies it to
`OUT/wording.json`, prints its sha256 in `run.log`, applies it once with its own Python before the server starts
(a wording that does not apply stops the launch there, not after the server's minutes of start-up), and gives
`score.py` the copy, so the run folder holds exactly the wording that ran:

```sh
./run-base-5090.sh --install "$INSTALL" --mode context --wording my-wording.json .runs/<out>
```

`--wording` with `--mode baseline` refuses, in `score.py` and in the launcher.

**What each row records.** Every task row and every summary row in `results.jsonl` has `wording` (the file's
`name`) and `wording_sha256` (the sha256 of the file's bytes), both `null` with no file, and `temperature` and
`sample_seed` (see "Repeats"), `interface` (see "The interface in context mode") and `system_prompt` (`"contextbench"` in both modes: baseline always sent
ContextBench's prompt, so the field separates the rows of this head from earlier context-mode rows, which have none). Rows
from before this head read other text: a score from one is not like-for-like with a row of this head's.

**Iteration uses training and development seeds.** The fence is `score.py`'s `admitted`, and it admits the training
seeds 1000–1007 and the development slice 3000–3031 (and, to a caller that is evaluating, a fresh seed: "One command for the entry"). The release seeds 42–49 stay refused in every mode. The evaluation seeds
2000–2003 (`sudoku_sketchpad`'s) are never trained on and are scored only by `--split held_out` ("The held-out split").

**The general recipe.** `wording/general-recipe.json` is the wording file `eval.py` scores its second prompt with, beside the plain
guide ("One command for the entry"). One edit, after the guide's last sentence (`and only the real write is refused.`): it tells the
model to work on its inputs by code, never to retype them (read from the View, change with Python, write the result back), with
one worked example, a list kept between two sentinel lines that each input changes by one entry. It is the text the experiments
used, with one line added to the example, right after "The task holds the first copy.", verbatim: *The task statement only
describes the format; the data is in the newest message that holds the whole block.* The line was written after seeing the
held-out sudoku failure. Nothing else of the text changed (a test removes the line and checks the rest against the text's sha256); the file's `name` is
`general-recipe` and its `why` says what it is. `score.py --wording wording/general-recipe.json` runs it as it is, and every row
says its name and the sha256 of the file.

**The six retired files.** `wording/` held six files, all written against text this head no longer sends: the guide, the old note,
the opening text or the `pair` operations. Each is deleted at this head. Rows from runs that used
one carry its name and the first eight characters of its sha256:

| name | sha256 | what it was, and why it is retired |
| --- | --- | --- |
| `iter-01` | `2f682abd…` | One paragraph at the top of the old skill text. Its `find` is no longer sent. |
| `guide-01` | `cae1f9b6…` | The guide replaced whole, with 26 further edits, written against the old guide, note and opening text. The cut guide of this head replaces it. |
| `guide-01-errors-01` | `0492fae8…` | `guide-01`, then `errors-01`'s two edits. |
| `guide-01-errors-01-ids-01` | `a9947530…` | `guide-01-errors-01`, then `ids-01`. |
| `errors-01` | `ecfc845c…` | Two edits that made the id errors teach the fix. The first rewrites `Unknown tool call`, the error of `v.pair()`, which is gone with its message `unknown_call`; the second carries the clause "the newest input only once the next one has arrived", which is no longer so (an input offloads in the step it arrives). Rebasing it would leave one edit, with a new sha256, and a published variant is never edited. Retired, not rebased. |
| `ids-01` | `79345dc1…` | One edit that showed each input's id (`[message id: {id}]`). It still applies, but its `why` names `v.pair` and `guide-01`, and the guide it was a variant of is gone; a variant is a new file written against the text it varies. Retired, not rebased. |

The runs those files made and their results are not in this file; nothing at this head depends on them.

## Repeats: sampling and its seed

A greedy run (temperature 0) is the same run again, so a repeat needs sampling. `score.py --temperature T
--sample-seed S` sets both. The defaults are 0 and 0, today's greedy run: the request is the one it was, and each
row has two new fields, `temperature` and `sample_seed`, at 0 and 0. `LocalModel` sends them as `temperature` and
`seed` in every chat request and changes nothing else in it: no `top_p` is sent, and the server's
`--generation-config vllm` loads no generation config, so vLLM's own defaults apply (`top_p` 1, no `top_k`, no
`min_p`) and a sampled run draws from the whole distribution, not under the model's own `generation_config.json`. (A llama.cpp
request sets those three too, to the same effect: "A llama.cpp server".)
Every task row and summary row in `results.jsonl` records both, in stub runs too (what was asked; a stub
ignores them).

```sh
./run-base-5090.sh --install .runs/<install> --mode context \
    --temperature 0.7 --sample-seed 1 .runs/<out>
```

A repeat is the same command with another `--sample-seed` and a new output folder; the greedy run is the command
without the two flags. The launcher checks both before it makes anything: a temperature is digits with an
optional fraction (`0`, `0.7`, `1.5`) and a seed is a whole number of up to 18 digits, or it is a usage error
(exit 2). `score.py` takes any temperature of at least 0 and any seed from 0 to 2**63 - 1.

**What vLLM does with the seed.** It was first read in version 0.14.0rc2.dev125 from a package cache. It was then read
in **0.11.0**, the version the launcher then installed (the launcher now serves v0.35.0,
whose sampler was not read here, so what follows is unchecked for it), in its install's `sampling_params.py`, `v1/worker/gpu_model_runner.py` and
`v1/sample/ops/topk_topp_sampler.py`, and the reading below holds there. Nothing here has run it live. A request with
temperature 0 is greedy and its seed is ignored; **only exactly 0 is greedy.** 0.11.0 first raises any `0 < temperature <
0.01` to 0.01, with a warning (`sampling_params.py:319–324`), and only then tests for greedy (`temperature < 1e-5`, line 353),
so the launcher's `0.0000001` records `1e-07` while the server samples at 0.01. Above 0, a request
with a seed gets its own `torch.Generator`, seeded with it, and its tokens are
drawn from that generator (`random_sample`'s exponential draws), so the same prompt, temperature and seed should
draw the same tokens again, up to the GPU's own numerical noise, which nothing here has measured. `LocalModel` sends
one seed with every request of a run, so each turn starts from the same generator state: the seed names the run,
not each turn. The request's seed is an int64 in the API
(`entrypoints/openai/protocol.py` in 0.11.0; 0.14.0rc2 has it in `entrypoints/openai/chat_completion/protocol.py`),
and -1 means none; the launcher takes neither a negative one nor one above 18 digits.

A repeat changes the model's draws and nothing else: the tasks stay the same 32 (seeds 3000–3031), so repeats
show how far a score moves with the model's sampling, and nothing about how it would do on other tasks.

## Scoring a LoRA adapter

`run-base-5090.sh --adapter DIR` serves the same base at the same revision with vLLM's own LoRA support and scores
through the adapter (with `--gguf`, llama.cpp serves it: see "The llama.cpp adapter route"). It is the one launcher with one more option. `DIR` is a PEFT LoRA folder, such as a training
run's `checkpoint-40/`. The base model's own runs on the same head are the comparison: the same command without it.

```sh
./run-base-5090.sh --install .runs/<install> --mode context \
    --adapter CHECKPOINT .runs/<out>
```

A repeat adds `--temperature 0.7 --sample-seed 1` and a new output folder (see "Repeats"); `--wording FILE` works as
before. `score.py --adapter DIR --adapter-check JSON` takes the same options for a server that is already up (the check
is what `adapter.py --check` printed).

**What it refuses, before anything is made.** `adapter.py`, which the launcher runs with its own `python3 -S` before it
creates the output folder, checks the card or starts anything, exits 1 with one line on stderr when:

- `DIR/adapter_config.json` is missing, unreadable or not JSON;
- the file is not a LoRA: `peft_type` is not `LORA`, or `r` is not a whole number of at least 1;
- its `base_model_name_or_path` neither ends in the served revision nor equals the served Hub id with that exact
  `revision` in its config; the shell launcher's default pin is `token_count.MODEL` and `REVISION`, while Modal supplies its requested pin;
- its rank `r` is above 64, the `--max-lora-rank` the server is started with (`adapter.MAX_RANK`), so a higher rank is an
  change to that one constant and a new source revision;
- `DIR/adapter_model.safetensors` is missing (the rows hash it);
- the resolved path has a `:` or a `,`, which docker's `-v` splits on. (An `=` is no longer refused: the server is given the
  fixed path `/adapter`, so `--lora-modules halo-adapter=/adapter` never holds the folder's own name.)

With `--gguf`, llama.cpp's checks replace the revision, rank and path checks (see "The llama.cpp adapter route").

An output folder inside `DIR` is refused too, as for `--install`, and `--adapter` with no value, or `""`, is a usage
error (exit 2). `score.py --adapter` makes the same check a usage error (exit 2) before any episode. Not checked:
vLLM's own refusals at load (`use_dora`, `modules_to_save`) and weights that do not fit the base. They show as "server exited
before ready" with the reason in `server.log`.

**What the server and the requests get.** The folder is mounted `-v DIR:/adapter:ro`, and three flags go after the
others: `--enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules halo-adapter=/adapter`. Every `/tokenize` and chat
request then has `"model": "halo-adapter"` and nothing else different, and the rows keep `model` and `revision` as the
base's. The base's requests name the model id the server reports (`/model`, the path it was started with).

**Read-only, in place, like the install.** The folder is not copied. The launcher resolves it (links followed) and gives
docker and the score that absolute path; the container reads `adapter_config.json` and `adapter_model.safetensors` from its
read-only mount. A test checks that the folder's tree is the same after a launch.

**What the rows record.** Every task row and every summary row has `adapter`, the resolved folder,
`adapter_sha256`, the sha256 of `adapter_model.safetensors` (read in chunks by `hashlib.file_digest`, never loaded),
`adapter_gguf_sha256`, the GGUF LoRA's on the llama.cpp route (null on vLLM's), and `adapter_check`, what the server
measured (below), or `null` for all four without `--adapter`. Stub runs record
them too: what was asked. The tokens a row counts are the base tokenizer's, as for the base model.

**Does it apply? The check.** See "The model and the server": before any task the launcher sends one fixed prompt, greedy, with
log-probabilities, to the base's name and the adapter's, and the launch is refused unless a token's log-probability differs by
more than 1e-4. Both values are in `run.log` and on every row. A run whose rows match the base model's to the digit has not
applied the adapter, and with this check it does not get as far as a row.

**The template and tokenizer.** The server is given no `--chat-template`, so it renders with the model folder's own
`chat_template.jinja`; context mode's counter loads the same folder offline. Whether v0.35.0 ever reads an adapter folder's own
template or tokenizer was not read in its code (it is not on this machine): a live run checks that the first `/tokenize` count
equals `token_count.qwen_counter`'s, which fails if the server rendered with another template. An adapter trained on
`Qwen3-4B-Instruct-2507` (`cdbee75f…`), as the earlier checkpoints were, is refused by the first check above for this base:
an adapter for this model has to be trained on it.

## Scoring against a URL

`run-base-5090.sh --url https://HOST[:PORT]` scores against a vLLM server that is already up, such as a rented Hugging Face
Inference Endpoint that runs the same pinned v0.35.0 image, in place of starting one. Run it with `HF_TOKEN` set for that one command (the
key is never an argument):

```sh
./run-base-5090.sh --install INSTALL --mode context --adapter CHECKPOINT --url https://HOST OUT
```

**What it skips:** the 5090's lock (a URL run holds none, so it runs while the card is busy), both GPU reads, the check for a listener at
port 8000, the `docker run` and the `docker stop`. **What it keeps, as it is:** the model folder's check (its tokenizer counts), the
readiness wait on `/health`, `read_server`, the adapter folder's check and `adapter.py --check`, and the same `score.py` call, with
`--endpoint` set to the URL and none of the server's flags (`--vllm-image`, `--dtype`, `--kv-type`, `--tool-parser`,
`--chat-template-kwargs`), which the launcher did not start the server with. The launcher refuses, before anything is made, `--url`
with `--gguf` (and `--n-cpu-moe`, which needs it), a URL that is not plain `https://host[:port]` (no user, password, path, query or
fragment; the refusal does not print it; a provider's base URL with `--api-model` may have a path), and an environment without
`HF_TOKEN` (or without the variable a provider's run names). `score.py` refuses a server whose `/version` is not
the pinned release (`local_model.VLLM_VERSION`, 0.35.0; a `+` build tag after it is the same release) or whose `max_model_len` is not
the window, before any task. The wait ends at once, with one line, on HTTP 401 or 403 and when the server's certificate fails
verification: no wait makes either right. It sends the reader to `server.log` only when this run started the server, which a URL run
does not.

**The key's route.** The key is in the launcher's own environment, set for that one command, and nowhere else: never an argument,
never printed, never written to a file of the run, and its value is expanded nowhere in the script. Its variable is `HF_TOKEN`, or the
one a provider's run names with `--key NAME` (the name is an argument; the value never is). The launcher asks only whether it is set
(`${!KEY:+set}`, `KEY` holding the name: a `bash -x` trace says `set`). Under `--url`, `run_keyed` builds a call's environment by
unsetting: in a subshell it unsets every exported name and every function but that variable (an `HF_TOKEN` beside a provider's key
goes too), exports the empty environment's own variables (`run`'s, none secret) and `exec`s the call, so the key is inherited, under
that one name, by the calls that ask the server (the readiness wait, `adapter.py --check` and `score.py`; a provider's run has the
score alone) and is on no `env` command line and in no trace. A readonly name the launcher inherited (`SHELLOPTS`, say) cannot be unset
and is left, which does not stop the call. `score.py`, `adapter.py` and the wait read the key only through `LocalModel`, which refuses,
before any request and naming only the variable, a value that is not visible ASCII or holds a `"` or `\` (a CR or LF in it would be
echoed by an HTTP error, and a `"` or `\` echoed in an error's JSON would be escaped, out of reach of the `[key]` replacement),
and sends it as `Authorization: Bearer` on every request to an https URL (the GETs and the POSTs) and none to `http://127.0.0.1`,
whatever the environment holds. Without `--url` the empty environment drops it, as it drops every variable. The model's code worker has
an empty environment of its own, in a sandbox with its own process table, so a cell cannot read it.

**The labels.** A row records what the server says of itself: `engine_version` (its `/version`), the id it serves (`model`), its
window (`window`: the run is refused unless the server's `max_model_len` is that) and `endpoint_host`, the URL's host. What the launcher
cannot read from a server it did not start is null, never the pinned value: `engine_image` (the digest), `quantisation` (the dtype),
`kv_type`, `tool_parser` and `thinking` (the server's own flags), and `revision`; the GPU is not on a row at all, and `gpu-before.xml`
and `gpu-launch.xml` are not made. `context_counter` says what counted, which is the model folder's tokenizer and template, as
always: the endpoint must serve the same revision with thinking off, the tool-call parser `qwen3_coder` and the window, and nothing
here can read the last three; the adapter check shows that the adapter applies, not what the base is. `run.log` says so in its
`Server:` line.

**Tests, offline.** `test_local_model.py` has a stub at loopback that stands in for the server, reached by an `https` URL whose
connection class is plain HTTP (the one part of the https path it replaces): every request carries the bearer, a GET and a POST alike,
a request to `http://127.0.0.1` carries none, an `https` URL without the key, or with one that is not visible ASCII or holds a `"` or
`\`, is refused before a
request (the message names the variable only), and every connection to an `https` URL is made from the host, the port and a timeout alone. `test_launcher.py` runs
the whole launcher against the same stub, started by hand, with a `python3` that makes `https://127.0.0.1:PORT` plain HTTP: no
`nvidia-smi`, no `docker`, no lock (it passes while the lock is held and a listener sits at the port), the exact calls with and
without an adapter, the key in the environment of the three calls and no other and in no argument (a stand-in `env` first on the path logs
every `env` the launcher starts, and none carries it), file, output, log or `bash -x` trace (a made-up sentinel string,
`test_local_model.SENTINEL`), the keyed calls' environment the same as the others' but for the key, a key that is not visible ASCII,
the refusals above, a server that wants another key, a server of another version or window, which the real `score.py` refuses, and the
wait against a throwaway self-signed server of its own at loopback (its certificate made by `openssl`; the test is skipped without it):
one line, at once, and the key never sent. `test_score.py` has the rows' fields and the refusals.

**What a first live URL run must check, which the offline tests cannot** (nothing here reached a real server): that each Python that
makes requests verifies the endpoint's certificate, with the default store it has (the empty environment sets no `SSL_CERT_FILE`): the
wait and `adapter.py --check` run under `python3`, `score.py` under the install's `python`, and their stores are not known to be the
same, so all three have to reach the host; that `/health`, `/version`, `/v1/models`, `/tokenize` and `/v1/chat/completions` answer with
the key; that `/version` reads 0.35.0 (or 0.35.0 with a `+` tag) and `max_model_len` 32768;
and that the endpoint was started with thinking off, `qwen3_coder` and the adapter as `halo-adapter` (the adapter check shows the last).

## A provider's model, rows from its episodes and the thinking switch

**The API route.** `--api-model ID --key NAME --cap USD [--prices IN OUT]`, with `--url https://HOST[:PORT]/PATH` the provider's
OpenAI-compatible base URL (its `/v1` included), scores a provider's model (OpenRouter, Nebius Token Factory or another) in context
mode through the same launcher, `score.py`, episode loop and client. `ApiModel` (`local_model.py`) is `LocalModel` with these
differences: the chat request goes to `PATH/chat/completions`; the count is the harness's own, not a server's `/tokenize`; and each
request is priced and kept. Nothing else is asked of the provider: no `/version`, `/v1/models`, `/tokenize` or `/health` (those checks
are a vLLM server's, and the launcher's readiness wait is skipped). The key is set for that one command, by a wrapper or by hand:

```sh
./run-base-5090.sh --install INSTALL --mode context --split train --only kv_store:1000 --wording wording/general-recipe.json \
    --url https://openrouter.ai/api/v1 --api-model PROVIDER/MODEL --key OPENROUTER_API_KEY --cap 2 OUT
./run-base-5090.sh --install INSTALL --mode context --split train --only kv_store:1000 --wording wording/general-recipe.json \
    --url https://BASE-URL/v1 --api-model MODEL --key PROVIDER_API_KEY --cap 2 --prices IN OUT OUT   # a provider that reports no cost
```

A teacher plays under the general recipe, `--wording wording/general-recipe.json` (the file `eval.py`'s second prompt reads), so its rows
carry that prompt: `sft_rows.py` reads such an episode as it reads any other (a test plays one under it).

`--split train` scores the training families at the training seeds (`split_tasks("train")`), the only seeds whose episodes may become
rows; `--only` takes one of them.

**What it sends.** The vLLM route's request, key for key and in the same order: `model` (the provider's id), `messages`, `temperature`
(0 unless `--temperature` says otherwise), `seed`, `max_tokens`, the one tool in OpenAI form and `parallel_tool_calls: false`; then,
where the run gives no prices, `usage: {"include": true}`, OpenRouter's ask for the cost. A reply is read as a vLLM reply is: its one
`run_code` call (OpenAI form, the arguments a JSON string), its text, and its reasoning under either name a provider uses, `reasoning`
or `reasoning_content`.

With `--thinking`, every API chat request also carries top-level `reasoning_effort: "high"`.
`--reasoning-effort LEVEL`, beside `--thinking` on the launcher and `score.py`, selects `minimal`, `low`, `medium`, `high`, `xhigh`
or `max`, from [Token Factory's documented levels](https://docs.tokenfactory.nebius.com/api-reference/inference/create-chat-completion).
Before any request or output folder, both commands refuse the option without `--thinking`, outside the API route, at an unknown
level, or at `none` (thinking on must ask for reasoning). The image command takes no such option. There is no model-specific field
or fallback: whether a provider's model honours the requested level needs a live test. Thinking off sends the same bytes as before;
thinking-on API requests add exactly this one field. The vLLM, llama.cpp and image requests do not change.

**The key's route** is `HF_TOKEN`'s ("Scoring against a URL") under the name the run gives: the launcher checks `--key` is a variable's
name, asks only whether that variable is set, and passes it, under that name and no other, to the score alone. `LocalModel` reads it
from the environment by that name, refuses it unset, not visible ASCII or holding a `"` or `\` (the message names the variable), and
sends it as the bearer.
A provider's error is quoted with the key replaced by `[key]`, should the provider echo it.

**The window is the 4B's.** `halo.WINDOW` and the reserve (`RESERVE`, or `THINKING_RESERVE` with thinking on) are as for the 4B, and
every count is the harness's own, `token_count.qwen_counter`, the 4B's tokenizer and chat template: the Environment's overflow rule and
notices, the request's `max_tokens = min(reserve, window - count)`, and a request whose count leaves no room is not sent. The
provider's `usage.prompt_tokens` is its own tokenizer's: recorded, never used, so `count_mismatches` counts every request of an API run.
The ContextBench budget is as it is.

**Usage, cost and the cap.** Each request's record is a line of its episode's `requests.jsonl`, written however the episode ended:
`request` (its number), `prompt_tokens`, `completion_tokens` and `reasoning_tokens` as the provider reports them (the last from
`usage.completion_tokens_details`, null where it is not), `cost_usd`, `finish_reason`, `content`, `tool_calls` and `reasoning`. The cost
is the reply's `usage.cost` (OpenRouter's, asked with `usage.include`), or, with `--prices IN OUT`, the tokens at those USD per 1M input
and output tokens; a reply with neither, or a cost that is not a number of at least 0, ends the run (its own tokens and cost are in no
record). Before every request the run's recorded total is checked against `--cap`: once it has reached the cap no request is sent, the
episode in progress ends ungraded (it has no task row), no later one starts, and `score.py` exits non-zero. However the run ends, at
the cap, on an error or on a reply it cannot price, it writes its summary rows (`score_slice` writes them in a `finally`, for every
route) and prints `Spend: {...}`. Every summary row has `spend`: the requests, the tokens, `cost_usd`, `cap_usd`, `prices_per_1m_usd`
and `stopped_at_cap`. The total can pass the cap by one request's cost.

**Errors.** No retry, as on the vLLM route: a reply other than HTTP 200 ends the run with `The provider answered HTTP
{status}: {its error.message, or else its body}` (at most 2,000 characters). The episodes before it keep their rows and records, and
the summary rows and `Spend:` say what the run spent.

**What a row says.** `engine` `api`, `model` the provider's id (`revision` null), `endpoint_host`, `thinking` the switch the harness
counted with (`off`, or `{"enable_thinking": true}`), `context_counter` the 4B's; the server's own labels (`engine_version`,
`engine_image`, `quantisation`, `kv_type`, `tool_parser`) are null. With thinking on, the recorded condition also has `reasoning_effort`
on every task and summary row in `results.jsonl`; the launcher's `run.log` records the level beside the thinking switch. Thinking off
adds no field. The recorded-episode row builder accepts the condition unchanged. Refused before anything is made: `--api-model` without `--key` and
`--cap` (or either without it, or `--prices` without it), baseline mode, `--stub`, a server's or an adapter's flag, a URL that is not
https or has a user, password, query or fragment, a `--key` that is not a variable's name, a cap that is not above 0, prices that are
both 0 (a cap the run would never reach), and the named variable unset.

**Rows from recorded episodes.** `sft_rows.py --episodes RUN [RUN ...]` reads run folders (`score.py --out`, the launcher's
`OUT/score`) and turns each request of each episode that scored 1.0 into a `recorded` row, but one whose reply the harness refused (two
calls, arguments that are not JSON, another tool's name or no code: `context_env.refusal`, the check `run_code` makes) or that was cut
at the reply cap (`reply_cap` on the reply, which `LocalModel` sets on text as on a call): the context as it was sent (the transition's
`observation`) and, as the target, the reply as the context stored it (`reply_of`, the policies' rows' reader too): a call in the policy
rows' form, its arguments a mapping, or text, and with thinking on its reasoning as `reasoning_content`. An episode that scored less
gives none (its `episodes` entry says `rows` 0). The guards are the policy rows', in the 4B's tokens: a row over `MAX_LENGTH` (24,576)
is dropped and counted, its prompt must be a token prefix of the whole row (`loss_span`, with the real tokenizer), and the episode's
tool must be the head's (its first request's `sent_sha256` recomputed with this head's tool). Before anything is made, every task row of
every folder must be at a training seed of a training family (`score.admitted` says `train`: a release, development, held-out or fresh
seed is refused, whatever it scored; the four families alike, `sudoku_sketchpad` at 1000–1007 too, which a test plays), in context mode, with the thinking switch the rows have. `meta.jsonl` names each row's `model`
(and no run folder, whose path would name the machine). With `--episodes` the policies' rows are written only for the `--families` named. The file is the one `halo launch sft` reads.

```sh
HF_HUB_OFFLINE=1 HALO_MODEL_ROOT=MODELS INSTALL/tools/vllm/bin/python -B sft_rows.py --episodes OUT/score [--thinking] --out ROWS
```

**The thinking switch.** One flag, `--thinking`, off by default, on `run-base-5090.sh`, `score.py`, `eval.py` and `sft_rows.py`.
Off, the switch changes nothing: every request and row is byte for byte what this code sends and writes without it. Tests pin the
first request of one episode on the vLLM route and on the image route (and, with the real tokenizer, the image route's ids), one row of
each kind and the whole row file. One recorded field changed with the switch, thinking off too: in context mode, a text reply cut at its
cap is `{"text", "reply_cap"}` in `transitions.jsonl`'s `action`, where it was a string. Only `sft_rows` reads `action`, and it takes
both forms. On:

- The chat template's switch is on wherever it is read: the vLLM server's `--default-chat-template-kwargs '{"enable_thinking": true}'`
  (the launcher also gives it `--reasoning-parser qwen3`, so a reply's reasoning comes back apart from its text), the counter (its label
  says `thinking on`), the image route's render, and the rows' span. The generation prompt ends `<think>\n` where off ends
  `<think>\n\n</think>\n\n`. API chat requests also ask for `reasoning_effort` as above.
- The reply cap and the reserve are `halo.THINKING_RESERVE`, 8,192, in the whole episode (the Agent, the Environment, the runner's
  reserve and `max_tokens`; `halo.reserve_for`). The ContextBench budget stays 32,768: a larger reserve is a stricter wall, never a
  looser one.
- A reply's reasoning (vLLM's parser's; the image route's text up to `</think>`, all of it if the reply was cut inside it; a
  provider's) is kept on its message as `reasoning_content` and sent back with it until a user message follows it. Qwen3.5's template
  renders it only after the last real user message (a tool result is not one), and `Environment.context()` drops it from every message
  before that one: the request, the snapshot and the transition hold what the template renders, and ContextBench's count is of that.
- A row keeps the reasoning in its think block, under the loss: the span is the reasoning, `</think>` and the reply.
- Refused: with `--gguf` (the llama.cpp route renders thinking off) and with a vLLM server at `--url` (it renders with its own switch);
  `score.py` also refuses a server started with kwargs that disagree with the run's switch, and `sft_rows.py` an episode that ran with
  the other switch.

With thinking off a reasoning teacher's reply is capped at 2,048 tokens, reasoning included: pick a teacher that does not reason, or
run with `--thinking`. A teacher's episodes at a vLLM server at `--url` say `thinking` null, and the rows refuse them.

**Tests, offline.** `test_api.py` runs a stand-in provider at loopback (an `https` URL made plain HTTP to it, as `KeyTests` does) that
wants a planted key and plays the ideal policy as the teacher: the request is the vLLM route's with the cost asked for, at the
provider's path, with the bearer; a tool call and a reasoning field under each name, recorded, and kept in the context only with
thinking on; the cost from the reply and from given prices, and a reply that cannot be priced; the cap stopping the run before its
next request (three requests sent at USD 0.004 against a cap of 0.01, the fourth not, the second episode never begun); a provider error
and a reply it cannot price each ending the run with its words, the key replaced, and its summary rows and `Spend:` written; a key
holding a `"` or `\` refused; a request that fits the provider's count but not the 4B's not sent, and
an episode the 4B's count puts over the window ending before any request; the refusals; and the planted key in no file, record, output
or argument of the run. Its last tests build rows from such a run, and from one whose first turn holds one of each refused reply, a
call cut at the cap and text cut at the cap (after the marker, or inside its reasoning), none of which gives a row. `test_launcher.py` runs the whole launcher for a provider: the key
given to the score alone, under its name (an `HF_TOKEN` beside it goes nowhere), in no argument (every `env` logged), file, output or
`bash -x` trace, no wait, and the refusals; and `--thinking`'s server line and score line. `test_policies.py` has the recorded rows
(full score, part score, the release, development, held-out and fresh seeds and a non-training family refused from planted folders
before any task is generated, another switch, mode or tool refused) and the 28a1ebc row pins; `test_score.py` and `test_eval.py` the
28a1ebc first requests and thinking on for each route, and `test_score.py` an episode with thinking on whose model never edits: no
request, snapshot or transition holds a reasoning before its last user message, and every snapshot's ContextBench count is the
template's; `test_token_count.py`, with the install's Python and the real tokenizer, the
image route's 28a1ebc ids, the think block, reasoning kept and dropped where the template does, the span, and rows from a full-score
recorded episode, thinking off and on, passing every guard.

The reasoning-effort tests check every request of an episode at the default and each permitted level, with the level on every
recorded condition; the refusals before any request, server check or output folder; and the launcher's forwarding and log.
First request bodies are pinned to `b475edf`: API thinking off, vLLM and image with either switch, and llama.cpp are byte-identical;
thinking-on API bodies differ by `reasoning_effort` alone, with or without given prices. The existing key and recorded-row tests
cover this field through the same paths.

**What a first live run must check** (nothing here reached a provider): that the provider takes the request as sent (`tools`,
`parallel_tool_calls`, `seed`, and `usage` where it is added) and the bearer; that OpenRouter's reply carries `usage.cost`, and a
provider without it is run with `--prices`; which name the reasoning comes under, and whether a provider accepts an assistant message's
`reasoning_content` when it is sent back (thinking on; a refusal ends the run with its words); that the teacher makes one
`run_code` call a turn in OpenAI form; that the install's Python verifies the provider's certificate with its default store; and, for
`--thinking` on the 4B's own server, that v0.35.0's `qwen3` reasoning parser and `qwen3_coder` together read a reply as the counter
expects (`count_mismatches` 0 and `thinking_replies` on the rows show it).

## A llama.cpp server: Qwen3.8-27B and Qwen4-35B-A3B

The question was why the baseline is so small a model, and whether a larger one gives a
better sense of it. Every 4B score so far sits at or near the do-nothing floor (0.049). If a capable model sits there too,
the harness is at fault; if it scores, the harness works and the gap is the 4B's. **The 4B stays the entry's model.** This
only adds baselines. `run-base-5090.sh --gguf FILE` serves a GGUF model with llama.cpp's own server instead of vLLM, and
nothing else in the run changes: the same selected tasks (32 development tasks by default), the same context mode and `run_code`, the same
window (32,768) and reply cap (2,048), greedy and `--temperature 0.7 --sample-seed S`, the same `--wording`. The vLLM of the time, 0.11,
had neither model's architecture (`Qwen3_5ForConditionalGeneration`, `Qwen4MoeForConditionalGeneration`), which is why.

| | file | size |
| --- | --- | --- |
| Qwen3.8-27B | unsloth's `Qwen3.8-27B-UD-Q6_K.gguf`, at `$HALO_MODEL_ROOT/unsloth/Qwen3.8-27B-GGUF/4ca720788d1e01f1bff70c033e0d0028fd02e502/` | one file, 21,983,677,344 bytes (20.5 GiB) |
| Qwen4-35B-A3B | ggml-org's `Qwen4-35B-A3B-GGUF` at revision `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`, Q4_K_M | three shards, 32,897,838,496 bytes (30.6 GiB of tensors); the first (`…-00001-of-00003.gguf`, 10.9 MB) holds the header alone and is the one to name |

**The commands.** `--install` is the folder the 4B runs use: the launcher's own Python (tiktoken for ContextBench's budget count)
still comes from it, and no vLLM is started. The 27B first, then the 35B (its folder follows the 27B's layout,
`$HALO_MODEL_ROOT/<org>/<repo>/<revision>/`; the glob finds the first shard whatever its exact name):

```sh
./run-base-5090.sh --install .runs/<install> --mode context \
    --gguf $HALO_MODEL_ROOT/unsloth/Qwen3.8-27B-GGUF/4ca720788d1e01f1bff70c033e0d0028fd02e502/Qwen3.8-27B-UD-Q6_K.gguf \
    .runs/<out>

./run-base-5090.sh --install .runs/<install> --mode context \
    --gguf "$(ls $HALO_MODEL_ROOT/ggml-org/Qwen4-35B-A3B-GGUF/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11/*-00001-of-00003.gguf)" \
    --n-cpu-moe 0 .runs/<out>
```

The 35B's `--n-cpu-moe` is the value its smoke settled on: 0 to start, and "Memory fit" says when to raise it. A repeat adds
`--temperature 0.7 --sample-seed 1` and a new output folder; `--wording FILE` works as before. `--sample-seed` goes to llama-server's
`--seed` as well as into every request, and the server's is a 32-bit number (0 to 4,294,967,295; from memory of llama.cpp, not checked here): give it a
seed in that range. Seeds 1 to 3 are fine; an 18-digit one, which the launcher's own check lets through, would stop at server start
("server exited before ready"). `--adapter` with `--gguf` converts the LoRA for llama.cpp and loads it with `--lora` ("The
llama.cpp adapter route"). `--n-cpu-moe` without `--gguf` is a usage error.

**What the launcher builds.** One `docker run`, in place of the `vllm serve` line, with the image pinned by digest in one
place in the script (`LLAMA_IMAGE=`: `server-cuda13-b13043`, published Dec 7, after llama.cpp added Qwen4 on Dec 3). For the 27B:

```sh
docker run --rm --gpus all --pull never --name halo-llama-<run folder>-<launcher pid> -p 127.0.0.1:8000:8080 \
    -v $HALO_MODEL_ROOT/unsloth/Qwen3.8-27B-GGUF/4ca720788d1e01f1bff70c033e0d0028fd02e502:/models:ro \
    ghcr.io/ggml-org/llama.cpp@sha256:9f64fc941b0ab89ce3e9a81c18b6ebcf868e08bc476f9a33561ec2dffe00dc0f \
    -m /models/Qwen3.8-27B-UD-Q6_K.gguf --host 0.0.0.0 --port 8080 -c 32768 -np 1 --jinja --no-prefill-assistant \
    -ngl 99 --flash-attn on --cache-type-k f16 --cache-type-v f16 --seed 0
```

For the 35B the folder is `…/ggml-org/Qwen4-35B-A3B-GGUF/a13293c9…`, `-m` names its first shard (llama.cpp finds the other two
beside it) and `--n-cpu-moe N` is added after `--seed` when N is above 0. The command is the launcher's own, run through the same empty
environment as every process it starts (`env -i`, a fresh `HOME`); it uses the default Docker socket.

- **The model's folder is mounted read-only,** at `/models`. The server listens on all of the container's interfaces and the
  port is published to the host's `127.0.0.1:8000` only, where the existing port check already refused a listener.
  `--pull never`: an image that is not on the machine is "server exited before ready" in `server.log`, not a download.
- **One slot, the whole window:** `-c 32768 -np 1`. `--jinja` uses the template in the GGUF, which tool calls need. All layers
  on the GPU (`-ngl 99`), flash attention, `--seed` the run's `--sample-seed` (0 by default; every request carries its own too).
- **`--no-prefill-assistant`:** by default llama-server takes a trailing assistant message out of the list as a prefill before the
  template runs. The notice's count of one reply row (`context_env.py`, `deliver`) then reached an empty template: the 27B's refuses
  one (HTTP 500, "No messages provided."), the 35B's does not. A count of a list that ends in a reply counted its text alone, without
  the turn's wrapper and end tokens, a few tokens under vLLM's (about 8 on the 4B's template). The pinned image's `--help` says that with
  the flag "if the last message is an assistant message then it will be treated as a full message and not prefilled", which is how vLLM
  renders it.
- **The KV cache is f16** for keys and values (`KV_TYPE` in the script, and on every row). The 27B's is 2.0 GiB at 32,768
  tokens: 16 full-attention layers of the 64 (`qwen35.full_attention_interval` 4), 4 KV heads, 256-wide keys and values, 2 bytes,
  64 KiB a token; its 48 recurrent layers hold about 0.16 GiB of state. It fits, so nothing smaller was chosen.
- **Cleanup stops the container by its exact name** (`docker stop NAME`; `--rm` removes it), then sends `kill -TERM` to the
  `docker run` client by the pid the launcher recorded when it started it, and waits for it. That second step is for a TERM that comes
  before the container exists: `docker stop` then finds nothing, and the client, which forwards the stop to the container it made,
  is what ends the wait. It is not a pattern kill, and there is no `docker rm -f`. The name has the run folder's name and the
  launcher's pid, and `run.log` has it on a `Container: NAME` line when the server starts, so a run killed hard (SIGKILL, which no trap
  catches) can be stopped by hand with `docker stop NAME`; the next launch's card check refuses to start over a container left running.
- **Unchanged:** the 5090 lock, `check_gpu` before setup and before serving, the readiness wait (llama.cpp's `/health` answers
  200 when it is ready, and the wait stops at once if the `docker run` process exits), and `fetch_contextbench.py --verify-only`.

**Before anything is made,** `gguf_files.py` (stdlib, run by the launcher's own `python3 -S`) refuses a model the server
cannot load or whose rows would be untrue: not a file, not a GGUF, a later shard named, a shard missing, a shard that is a link
(the container sees only the mounted folder, so a link out of it dangles: use the real file or a hard link, as the 27B's is), a
`:` or `,` in the folder's path (docker's mount splits on both), and **a chat template that does not read `enable_thinking`**. The
output folder inside the model's folder is refused as for `--install`.

**Memory fit** (the card has 32,607 MiB, the desktop takes about 0.7 GiB, so about 31.1 GiB is free).

- **27B:** 20.5 GiB of weights, 2.2 GiB of KV cache and state, about 1.5 GiB of compute buffers and the CUDA context: about 24 GiB.
  It fits whole, so `--n-cpu-moe` is 0 (the model is dense). An estimate, not a measurement.
- **35B-A3B, from its header and tensor table** (the three files are on disk; a stdlib read of the key-value header and the tensor
  list, with no tensor data read, no hashing and no copy). Architecture `qwen4exp`: 40 blocks, 256 routed experts with 8 used per
  token, expert feed-forward width 512, embedding width 2,048. Every fourth block is full attention (10 blocks: 16 heads, 2 KV heads,
  256-wide keys and values); the other 30 are recurrent. The tensors come to 32,886,833,664 bytes, 30.6 GiB:

  | tensors | size |
  | --- | --- |
  | the routed experts, `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps` (Q4_K, 0.141 GiB each a block): 40 blocks × 0.42 GiB | 16.9 GiB |
  | attention, recurrent, shared-expert, router and the other per-block weights (mostly Q8_0) | 2.0 GiB |
  | `output.weight` (Q8_0, 2,048 × 248,320) | 0.5 GiB |
  | `token_embd.weight` (Q8_0, the same shape) | 0.5 GiB |
  | `per_layer_token_embd.weight` (IQ4_NL): one lookup table of 160,003,584 rows (16 hash heads of about 10 million each) × 128 | 10.7 GiB |

  The cache is small: the f16 keys and values of the 10 attention blocks come to 20 KiB a token, 0.63 GiB at 32,768 tokens, and the
  recurrent state and the attention indexer (the header has one: 4 heads, 128-wide keys) are small beside it; say 0.7 GiB.
  **Start at `--n-cpu-moe 0`.** From memory of llama.cpp (its Qwen4 loader was not read here), the input layer's tensors, which are
  looked up by row and not multiplied, stay in system RAM whatever `-ngl` says: `token_embd.weight` and the 10.7 GiB table. Then the
  card holds 30.6 − 10.7 − 0.5 = 19.4 GiB of weights, 0.7 GiB of cache and state and about 1.5 GiB of buffers and the CUDA context:
  about 22 GiB of the 31.1 GiB free, an estimate and not a measurement. Twelve layers on the CPU would move 5.1 GiB of experts (12 ×
  0.42) for no reason, and every large prefill then pays for them over PCIe, on every turn; a start at 0 costs a launch if the
  assumption is wrong and nothing if it is right. (The README's first guess was 12, made before the file could be read: 3 GiB always
  on the card and 27.6 GiB of experts over 40–48 layers at 0.58–0.69 GiB. The real figures are 2 GiB, 40 layers at 0.42 GiB, and a
  10.7 GiB table that guess never counted.)
  **If the load fails** (`server exited before ready`, and `server.log` says it ran out of memory), the table is on the card after all
  and the whole file is there: 30.6 + 0.7 + 1.5 = about 33 GiB, over the 31.1. Raise `--n-cpu-moe` to **8** (3.4 GiB of experts to RAM:
  about 29.5 GiB), and to **12** if that fails too (5.1 GiB: about 27.8 GiB). If 12 fails, stop and read `server.log`; do not go on
  raising it blind. A failed load costs a launch and no episode. The 59 GiB of RAM holds the table, the embedding and the experts moved.
  llama.cpp allocates the cache at load, so a load that succeeds does not run out later. The smoke's peak card memory is the check,
  and `CUDA0 model buffer` in `server.log` says what the card holds.

**What differs from the 4B condition, and what does not.**

| | the 4B | here |
| --- | --- | --- |
| Engine | vLLM v0.35.0 in a container (the image by digest), BF16, 80% of the card | llama.cpp b13043 in a container, GGUF: Q6_K (the 27B, unsloth's UD mix) and Q4_K_M (the 35B) |
| Tokens | the Qwen3.5-4B tokenizer and chat template, thinking off | the model's own (a 248,320-token vocabulary for the 27B): the server counts, see below |
| Tool calls | `<tool_call>` XML in the 4B's template (`<function=run_code>`, `<parameter=code>…`), parsed by `--tool-call-parser qwen3_coder` | the model's own template: both write `<tool_call>`, `<function=run_code>`, `<parameter=code>…` (XML, not JSON), parsed by llama.cpp from the template itself |
| Thinking | **off,** through the template: `--default-chat-template-kwargs '{"enable_thinking": false}'` (on with `--thinking`) | **off,** through the template, in every request (`--thinking` is refused with `--gguf`) |
| Sampling at t0.7 | temperature alone (`--generation-config vllm`) | temperature alone: every llama.cpp request also sets `top_k` 0, `top_p` 1, `min_p` 0, because llama.cpp's own defaults (top_k 40, top_p 0.95, min_p 0.05) and the 27B's GGUF (`general.sampling.top_k` 20, `top_p` 0.95) would narrow the draw |
| Window, reply cap, tasks, wording, graders, sandbox | | the same |

**These scores are not like for like with the 4B's.** The engine, the quantisation, the tool-call format and the tokens all differ,
and the window is 32,768 of each model's own tokens (the server counts them), so the same text does not fill the same share of it:
the tokenizers differ, and so do the counts. A 27B or 35B row beside a 4B row shows what a larger model does in this harness, not a
gap that any one of those differences explains; the task's reporting rule (scores go side by side
only when their conditions match) applies, and each row says its engine, image, files, quantisation and counter.

**Counting.** With llama.cpp, `LocalModel.count(messages)` is the prompt the server will see: `POST /apply-template` with the
messages, the tools, `parallel_tool_calls` and the thinking switch (the server's own template, with the generation prompt
added), then `POST /tokenize` on the prompt it returns with `add_special` and `parse_special` true, the flags the chat call
tokenizes a prompt with, and the length of the token list. The window arithmetic in `__call__` is the 4B's. Those two endpoints
were chosen because llama.cpp's `/tokenize` takes text, not messages; they are the server's own, so nothing here duplicates a
template, and the offline counter is not used. **In context mode the Environment counts the same way**
(`run_episode` passes it `model.count`, as the baseline loop always did): its overflow rule, the `about N tokens` the model
reads in its cells and the notice thresholds are then in the server's tokens, as the 4B's are in the 4B's. The
row's `context_counter` says so. A count over an empty list is 0 (the template refuses none).

**The check every real run makes.** Every call compares its `count()` with the reply's `usage.prompt_tokens`; the task row's
`tokens.count_mismatches` and the summary row's `count_mismatches` count the calls where they differ. It stops nothing; a run
with a non-zero count had its window arithmetic on another number than the server's. The same line runs on the 4B (the same
server, so it is a check of the plumbing there, as "Scoring a LoRA adapter" says). Replies that thought are counted the same way,
as `thinking_replies`: a reply that carried `reasoning_content` or `reasoning` (llama.cpp sets the first; vLLM v0.35.0 sets it
only with a reasoning parser, which the launcher starts only with `--thinking`; a provider may set either) or whose content holds a
`<think>`. 0 is the thinking switch working, seen in the replies
and not only configured.

**Thinking off.** Every llama.cpp request that renders the template, the count's `/apply-template` and the chat call, carries
`"chat_template_kwargs": {"enable_thinking": false}`; the `/tokenize` that follows takes text and has no template to switch. Both
templates were read from the GGUFs' own `tokenizer.chat_template` (a stdlib read of the header, no download; the install's `gguf`
package needs numpy for Python 3.12, so it was not used), and `false` turns thinking off in both, by different means:

- **The 27B's** reads `enable_thinking` twice. At line 58 `enable_thinking is undefined or enable_thinking is true` is thinking on,
  with its reasoning-effort text, and at line 178 `enable_thinking is defined and enable_thinking is false` ends the generation prompt in
  `<think>\n\n</think>\n\n`, the empty think block.
- **The 35B's** has no empty block to add: `enable_thinking` is `true`, `false` or none, and the switch sets an *effort*. At lines 94–113,
  `false` (with no `reasoning_effort`) sets `effort = 'off'`; none or `true` gives `'high'` (so thinking is on by default), and `false`
  beside a `reasoning_effort` other than `off` is an error. The effort is written into a leading system turn at line 120:
  `<|im_start|>system\nReasoning effort is set to off.` (the tools follow in the same turn; the harness's own system message is a
  separate turn after it). The generation prompt (lines 221–226) is `<|im_start|>assistant\n<think>` and, for effort off,
  `</think>` at once: **`<think></think>`, with no newlines between**, and a finished assistant turn in the history renders
  `<think></think>` before its text (lines 199–202) the same way. So the 4B's, the 27B's and the 35B's prompts all differ at this point.

The launcher reads the template at the start of every `--gguf` run and refuses the run if `enable_thinking` is not in it, before anything
is made (`gguf_files.SWITCH` is the one constant to change, and `local_model.LLAMA` takes it from there): `python3 -S gguf_files.py
FIRST-SHARD` prints the path or the reason, and passes on both real first shards. The lines that show what `false` means are these
(from this folder):

```sh
python3 -S - FIRST-SHARD <<'PY'
import sys, gguf_files
template = gguf_files.metadata(sys.argv[1])["tokenizer.chat_template"]
for number, line in enumerate(template.splitlines(), 1):
    if "enable_thinking" in line or "<think>" in line:
        print(number, line.strip())
PY
```

For the 35B it prints the `enable_thinking` tests (lines 94–111) and the `<think>` lines of a history turn (199) and of the generation
prompt (223); the lines under them that decide it (`effort = 'off'` at 113, the `effort == 'off'` tests at 201 and 224, the `</think>` at 202
and 225) do not match the filter, so read lines 94–125 and 199–226 of the template whole when it matters. The 27B's two lines are above.
`thinking_replies` in the smoke is the live check of the reply, and the smoke also greps each episode's `transitions.jsonl` for
`<think>` (want 0): the count reads `reasoning_content`, which llama.cpp fills when it parses a think block out of a reply, and a
`<think>` still in `content`; the transitions' count is the same check made on the model's whole context.

**What the rows say.** Every task row and every summary row has seven new fields, on the 4B's rows too (a row without them is from
before them): `engine` (`vllm`, `llama.cpp`, or `transformers` for `eval.py`), `engine_image` (`image@digest`, or null), `gguf` (a list of `{name, sha256}`, one for
each file, hashed once, in `score.py`'s start, before any episode, or null), `quantisation` (the name `general.file_type` holds in the
first file, such as `Q4_K_M` or `Q6_K`, null for vLLM; unsloth's `UD-` mix is in the file's name), `n_cpu_moe`, `kv_type` and `thinking`
(`off`; for the 4B Instruct it has no thinking to turn off, so its rows say `off` as well). A task row's `tokens` has `count_mismatches`
and `thinking_replies` and the summary rows have both, for every model (null on a stub's task row). `model` is the GGUF's `general.name`
(`Qwen3.8-27B`) and `revision` is null: the sha256 says which bytes. The shell launcher's default vLLM rows are the 4B's; an explicit `--model-folder` labels and counts the selected model instead.
`score.py` takes `--gguf FILE --llama-image IMAGE@DIGEST --n-cpu-moe N --kv-type TYPE` (the launcher passes them) for a server already up.

**One episode alone.** `--only FAMILY:SEED` (launcher and `score.py`) runs one task of the split `--split` names (development
unless it says `held_out` or `train`); anything that is not one of that split's tasks (`split.json`'s 32, its four held-out ones,
or its training families at its training seeds) is
refused, before the server starts when it is the launcher's (so the release seeds 42–49 cannot be asked for in either, and the
held-out ones only with `--split held_out`). The summary rows of the families it did not run are left out. The smokes use it.

**The smokes, for the card.** One episode, `kv_store` 3000, for each model. None has been run.

```sh
cd <the repository folder>
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > /tmp/smoke-27b-memory.csv & SMI=$!
./run-base-5090.sh --install .runs/<install> --mode context --only kv_store:3000 \
    --gguf $HALO_MODEL_ROOT/unsloth/Qwen3.8-27B-GGUF/4ca720788d1e01f1bff70c033e0d0028fd02e502/Qwen3.8-27B-UD-Q6_K.gguf \
    .runs/<out>
kill "$SMI"

nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > /tmp/smoke-35b-memory.csv & SMI=$!
./run-base-5090.sh --install .runs/<install> --mode context --only kv_store:3000 \
    --gguf "$(ls $HALO_MODEL_ROOT/ggml-org/Qwen4-35B-A3B-GGUF/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11/*-00001-of-00003.gguf)" \
    --n-cpu-moe 0 .runs/<out>
kill "$SMI"
```

The 35B starts at `--n-cpu-moe 0` ("Memory fit" has the reason and the rule for raising it to 8, then 12, if the load fails).

Then, for each (`RUN` is the run folder, `MEM` its memory file):

```sh
python3 -S - RUN <<'PY'
import json, sys
out = sys.argv[1]
rows = [json.loads(line) for line in open(out + "/score/results.jsonl")]
task, summary = rows[0], rows[-1]
turns = [json.loads(line) for line in open(out + "/score/kv_store-3000/transitions.jsonl")]
print("engine", task["engine"], task["engine_image"], task["model"], task["quantisation"], task["n_cpu_moe"], task["kv_type"])
print("files", [(f["name"], f["sha256"][:12]) for f in task["gguf"]])
print("calls", task["tokens"]["calls"], "count_mismatches", summary["count_mismatches"], "(want 0)")
print("run_code calls parsed", sum(isinstance(t["action"], dict) for t in turns), "of", len(turns), "turns (want 2 or more);",
      "unparsed <tool_call> text", sum(isinstance(t["action"], str) and "<tool_call>" in t["action"] for t in turns), "(want 0)")
print("thinking", summary["thinking"], "replies that thought", summary["thinking_replies"], "(want 0);",
      "truncated replies", summary["truncated_calls"], "completion tokens", task["tokens"]["completion"])
print("counter", task["context_counter"], "| overflow", task["overflow"], "| reward", task["reward"])
PY
sort -n MEM | tail -1                                             # the peak card memory, MiB
grep -c '<think>' RUN/score/*/transitions.jsonl                   # each episode's: 0 is no thinking left inline in a reply
grep -E 'model buffer size|KV buffer|compute buffer|offloaded' RUN/server.log
```

What each shows: `count_mismatches` 0 is the count matching `usage.prompt_tokens` on every call; "run_code calls parsed" above 0 with no
unparsed `<tool_call>` text is llama.cpp reading the model's tool-call form; `thinking_replies` 0 and few completion tokens is
thinking off, and the `<think>` count of 0 in the transitions the same on the whole context; the memory file's largest number is the peak. A run that stops at "server exited before
ready" has the reason in `server.log`: a flag this image does not take, a load out of memory (raise `--n-cpu-moe`), a template error.

**"0 calls parsed" does not clear the tool-call arguments, and neither does 1.** Both templates refuse a tool call whose `arguments`
are a JSON string (the 27B's: "were passed as a JSON string"; the 35B's: "Expected dict"), and the harness stores every assistant
call's `arguments` as a JSON string, the OpenAI form (`context_env.tool_call`). Whether llama.cpp turns the strings into objects before
it renders is from memory, not checked. A request carries a call only after the model has made one, so the question is first asked at
the request after the first call, and a failure shows as an HTTP 500 that stops the run, not as a wrong score. A run in which the model
makes no call never reaches it (if it is 0 of N, the model made no call, which says nothing about the parser or the arguments: run it
again with `--temperature 0.7 --sample-seed 1`). **Only a run where the model calls `run_code` at least twice clears it.** A dict-argument
probe to `/apply-template` would settle it sooner, and does not need an episode.

**What was not run, and what is from memory.** No Docker, GPU or llama.cpp ran here. Read from the GGUFs: both templates, both
architectures, the 35B's tensor table, the file types. From memory of llama.cpp's server, and so what the smoke exists to check: that `/apply-template` accepts `tools`,
`parallel_tool_calls` and `chat_template_kwargs` as the chat call does, that it adds the generation prompt, that the chat call tokenizes the
rendered prompt with `add_special` and `parse_special` true, that `usage.prompt_tokens` is the whole prompt, that the image's entry point is
`llama-server` (so the flags are passed straight), that `--flash-attn on`, `--n-cpu-moe`, `--cache-type-k/v` and `--pull never` are
accepted by this build and Docker, that a template which takes tool-call arguments as objects (both refuse a JSON string) gets them parsed
from the OpenAI messages' strings (see above), and that llama.cpp keeps the 35B's input-layer tensors (the 10.7 GiB table among them) in
system RAM (the start of `--n-cpu-moe 0` rests on it). A wrong one is a count mismatch, an HTTP error (the run stops on one) or a server
that does not start. The Environment sizes individual rows with `Context.row_tokens`, between fixed user neighbours; `Context.tokens`
counts whole lists for writes and pin budgets. A list with no user turn renders under both templates, read offline
with a jinja2 render of the harness's message shapes. Speed is unmeasured: a recurrent
model's prompt is re-read from its last checkpoint, and experts on the CPU, if the load needs them, slow the prompt. A stuck model that
writes code and never the marker is stopped by the window, not by the eight-round limit: up to about 1,300 requests an episode by the
stand-in count. Each request also makes two whole-context count calls; notices and receipt changes add differential row counts,
so the smokes' `seconds` and call counts are measured before a full run.

## The llama.cpp adapter route

`run-base-5090.sh --gguf FILE --adapter DIR` scores a PEFT LoRA on llama.cpp: the base GGUF, image and settings of the untrained
arm, and the adapter, converted to a GGUF LoRA by llama.cpp's own converter, fused where the base GGUF fuses its weights, and loaded
at scale 1 with `--lora`. Nothing in it is a model's own: the conversion reads the base's shape from its config, the fusion reads
which tensors merge from the base GGUF and the converter, and the checks compare tensor names and shapes. Once, in the offline
preparation, fetch the converter; then the launch:

```sh
python3 -S fetch_converter.py LLAMA-CPP-TARBALL    # a local copy of the tarball; with no argument, converter.json's URL
HALO_MODEL_ROOT=<the folder holding ORG/MODEL/<revision>/config.json> ./run-base-5090.sh --install .runs/<install> \
    --mode context --gguf <the base GGUF, the untrained arm's> --adapter CHECKPOINT .runs/<out>
```

A hand run of anything that imports from `.converter/` (`adapter.py --convert` or `--fuse`, or the tests below) sets
`PYTHONDONTWRITEBYTECODE=1`, as the launcher does: a `__pycache__` written there is a file the pin does not hold, and every launch
refuses until it is gone.

**The converter, pinned.** `convert_lora_to_gguf.py` at llama.cpp commit `6606b17dd38199a6320ea788536ab14007ebe60c` (release b13043,
the build of the pinned image) and the files it imports, `conversion/*.py` and `gguf-py/gguf/*.py`: 147 files, each pinned by sha256 in
`converter.json` beside the commit's source tarball's sha256. `fetch_converter.py` takes the tarball by URL or as a local file, checks
its sha256, takes out only the pinned files, checks each and writes them to the ignored `.converter/`; nothing is written unless all of
them match. `--verify-only` fetches nothing and passes only if `.converter/` holds those files, each with its sha256, and no other file
and no link (a link to a folder would be imported from, and what a link points at can change); the conversion runs that check first,
so a changed, missing or extra file, or a link, stops the launch before the converter runs.
`convert_hf_to_gguf.py` is left out: the LoRA converter does not import it (only comments name it). The URL in `converter.json` is
GitHub's tarball of the commit, not fetched here (no network): if what it serves does not match the sha256, the fetch says so and
writes nothing, and a local copy is the way.

**The conversion.** After the install's pins are checked and before the server starts, `adapter.py --convert` runs the converter with
the install's Python, which had everything it imports (torch, numpy, safetensors, transformers, yaml, tqdm; nothing was added), in the
run's empty environment with `HF_HUB_OFFLINE=1`: `--base RUN/adapter/base`, `--outfile RUN/adapter/adapter.gguf`, `DIR`. The base is
the one the adapter config names, `base_model_name_or_path` (a hub id) at its `revision` (40 hex characters), found under
`HALO_MODEL_ROOT` as every model is; `RUN/adapter/base` is a copy of its `config.json` alone (a weights index beside it sends the
converter after shards it does not need). The base folder's other files, its `.py` files among them, are not read, and
`trust_remote_code` stays off: transformers 4.55.2 knows neither the 27B's `qwen3_5` nor the 35B's `qwen4_moe`, and the converter
reads `config.json` itself (its two `WARNING` lines say so). The output is f32, the converter's default and lossless from bf16. Then
the fusion (below), by the same Python. The 27B's rank-64 adapter (`checkpoint-220`, 933,960,144 bytes of bf16) became
1,867,713,728 bytes in 7 seconds on the CPU, fusion included (at most 1.5 GB of memory), the same bytes as before the fusion existed.
With an adapter, `--gguf` needs `HALO_MODEL_ROOT` for that config; the GGUF itself can be anywhere.

**The fused pairs.** llama.cpp's converter writes a model's two matmuls that read the same input as one tensor, the first's rows
above the second's, by its own table (`_SHARED_INPUT_MERGES` on the model's class). On Qwen4-35B-A3B's linear-attention layers that is
`attn_qkv_gate`, [qkv; gate] from `in_proj_qkv` and `in_proj_z`, and `ssm_beta_alpha`, [beta; alpha] from `in_proj_b` and `in_proj_a`.
For a LoRA it skips the merge and writes the halves, which such a base does not have. So `adapter.py --fuse LORA MODEL BASE`, which
`--convert` runs after the converter, makes one pair of each two the base holds merged: A′ = [A_a; A_b] and B′ = blockdiag(c_a·B_a,
c_b·B_b), with c_i = (r_a + r_b) / r_i, which is 2 at one rank. llama.cpp scales each pair by the file's one alpha over that pair's own
rank, B's (`src/llama-adapter.h`), so (alpha / 2r)·B′A′ = [(alpha / r)·B_a A_a; (alpha / r)·B_b A_b], each half's own change, while the
file's other pairs keep alpha / r (a doubled alpha would double them instead). A target on one half alone is its own A and its B with
zero rows for the other half, at its rank, with no factor. The halves are the converter's, after its own V-head reorder. Which pairs
merge, and in what order, come from the base GGUF's tensor list and the converter's table for the architecture in the base's config,
read by the install's Python with the pinned `gguf-py`, which also rewrites the file (only if something fused). Where the base holds
nothing merged, as unsloth's 27B holds `attn_qkv`, `attn_gate`, `ssm_beta` and `ssm_alpha` apart, the file is the converter's.

**The delta check.** On made-up weights W of the 35B's shapes (its first four layers), the converter's own base-model path (its class
for the config, its `prepare_tensors`, to the tensors it would write) gives convert(W + (alpha / r)·B·A) − convert(W), and every pair
of the fused LoRA must add exactly that at llama.cpp's scale. It does, to f32's cancellation (at most 3.3e-7 of the largest change):
both merged pairs, each pair with one of its halves alone, a pair at two ranks (4 and 8), and the kinds no merge touches
(`attn_q/k/v/output`, `ssm_out`). With a pair's halves swapped it misses by 100% or more, and without the 2 by 50%. On six layers of
the real 35B adapter's own B and A it agrees to 4.2e-6. `test_launcher.py`'s `delta_check` runs it; it needs the install's Python and
the fetched converter (about 40 seconds and 2.7 GB of memory), and is skipped under `python3 -S`:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 INSTALL/tools/vllm/bin/python -B -m unittest -v test_launcher.LlamaLoraTests
```

**Every target lands, or the launch stops.** Before the server starts, `adapter.placed` reads three headers and no tensor data: the
PEFT weights' (safetensors), the GGUF LoRA's tensor list and the base GGUF's, across its shards. Each `lora_a`/`lora_b` pair must be a
tensor the base holds, with the shape llama.cpp's loader checks (`lora_a`'s input width by `lora_b`'s output width), and the pairs must
be the targets one for one: in each layer (`layers.N` in a PEFT name, `blk.N` in a GGUF one), as many of each input and output width,
a fused pair standing for its halves' targets (the fusion says which). A target the converter dropped, split, fused or put on a
tensor the base does not have, a half left unfused among them, stops the launch (exit 1), each named by its PEFT name in `run.log`;
llama.cpp's own load would refuse a name or shape the base lacks, but not a target that never reached the file. Otherwise `run.log`
says `Adapter conversion: {"base": …, "targets": …, "tensors": …, "placed": …, "fused": …, "base_tensors": …}`. The 27B's adapter:
496 targets (`q/k/v/o_proj` on its 16 full-attention layers, `in_proj_qkv/z/a/b` and `out_proj` on its 48 linear-attention layers,
`gate/up/down_proj` on all 64), 992 tensors, none fused, 496 placed on the 866 tensors of unsloth's Q6_K, and no mismatch.

**The 35B.** Its adapter (`checkpoint-220`, rank 64, alpha 128; `q/k/v/o_proj` on its 10 full-attention layers, `in_proj_qkv/z/a/b`
and `out_proj` on its 30 linear-attention layers, the experts frozen; 130,060,184 bytes of bf16) became 354,896,640 bytes in 6 seconds on
the CPU (at most 1.1 GB of memory): 190 targets, 260 tensors, 60 pairs fused (`attn_qkv_gate` and `ssm_beta_alpha` on each
linear-attention layer, at rank 128), 190 placed on the 882 tensors of ggml-org's Q4_K_M, and no mismatch. Its targets are named
`model.layers.N.…`; `model.language_model.layers.N.…` converts the same.

**The scale.** llama.cpp scales a LoRA by `alpha / r`, one alpha for the file and r each pair's own. A config with `use_rslora` or a
per-module `alpha_pattern` would be served at a scale it was not trained at, so `adapter.py` refuses it before anything is made, as it
refuses a base it cannot find. vLLM's limits are not llama.cpp's: any rank, and `DIR`'s path may hold a `:` or `,` (it is not mounted);
the run folder is, so a `:` or `,` in its path is refused.

**The server.** The untrained arm's `docker run`, with the run's `adapter/` folder mounted read-only at `/lora` and `--lora
/lora/adapter.gguf` after `--seed`. llama-server applies it at scale 1 to every request, so the scored requests are the base run's,
byte for byte (a test pins them against those of 7b898d0, the head before this route), and nothing in them names the adapter. The f32
LoRA adds about 1.9 GB on the card to the 27B's 24 GiB ("Memory fit"), and about 0.33 GiB to the 35B's: estimates.

**The check.** Once the server is ready, `adapter.py --check ENDPOINT llama.cpp` reads `GET /lora-adapters`, which must list one
adapter, id 0, at scale 1, and sends the fixed prompt, greedy, with log-probabilities, twice: with `"lora": [{"id": 0, "scale": 0}]`
(the base) and without the field (as every scored request goes). The first token that differs, or whose log-probability differs by
more than 1e-4, is `Adapter check: …` in `run.log` and `adapter_check` on every row; no such token, or another list of adapters,
stops the launch before any task (exit 1, the container stopped). The endpoint and the field are b13043's, read in its source.

**What the rows record.** `adapter` (the resolved folder), `adapter_sha256` (its `adapter_model.safetensors`), `adapter_gguf_sha256`
(the GGUF LoRA the server loaded) and `adapter_check`. `score.py --gguf … --adapter DIR --adapter-check JSON --adapter-gguf FILE`
takes them for a server already up; `--adapter-gguf` goes with `--adapter` and `--gguf`, and they with it.

**What the first live run must show.** Nothing here ran a server, so the first run on the card is where these are first seen:

1. `run.log`: `Adapter conversion: {…}` with `placed` equal to `targets` (496 for the 27B; 190, with `"fused": 60`, for the 35B).
2. `server.log`: `loaded N tensors from lora file`, N the conversion's `tensors` (992; 260), and the LoRA's buffer on the card,
   `CUDA0 LoRA buffer size = … MiB` (about 1781 MiB for the 27B, 338 MiB for the 35B), not on the CPU.
3. `run.log`: `Adapter check: {…}`, a token whose log-probability the adapter changed, before the first task.
4. Every row's `adapter_gguf_sha256` is the sha256 of `RUN/adapter/adapter.gguf`.

**What was not run.** No llama-server, GPU or Docker ran here: `--lora`, `/lora-adapters` and the request's `lora` field are read in
b13043's source and exercised against stand-ins. The conversion, the fusion and the tensor check ran on the real 27B and 35B adapters
and on the base GGUFs' headers, and the delta check on made-up weights and the real 35B adapter's; the tarball's URL was not fetched.

## Training the submitted model

The submitted Qwen3.5-4B adapter is `checkpoint-586`: all four families, training seeds 1000–1007,
both Tool and Tool + strategy wording, thinking off. It trained for 586 steps in 66 minutes on one H200.
Prepare the pinned ContextBench sources ("Fetch and test offline") and run from the repository root.
The rows SHA256 below was produced with Python 3.12.15, transformers 4.55.2, tokenizers 0.21.1 and tiktoken 0.12.0.
The row command requires the full pinned Qwen3.5-4B folder under `HALO_MODEL_ROOT`, including the weights and index,
with all required files stored as regular files, not symlinks ("The model and the server").
For rows, tiktoken reads the o200k vocabulary from `TIKTOKEN_CACHE_DIR`. Prepare the model folder and that cache
online once with the commands below, or point the variables at existing prepared folders.
The `hf download` form below uses huggingface_hub 0.36.2.

```sh
export HALO_MODEL_ROOT="$PWD/.runs/models"
export TIKTOKEN_CACHE_DIR="$PWD/.runs/tiktoken"
hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --local-dir "$HALO_MODEL_ROOT/Qwen/Qwen3.5-4B/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
python3 -c 'import tiktoken; tiktoken.get_encoding("o200k_base")'
```

Then generate the rows offline:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -B sft_rows.py --trainer \
    --also-wording wording/general-recipe.json --out .runs/entry-4b
sha256sum .runs/entry-4b/rows.jsonl
sha256sum recipes/entry-4b.yaml
sha256sum modal_sft.py
```

The command builds on CPU, one family per process: kv_store, log_triage, needle_retention, sudoku_sketchpad,
first under Tool, then under Tool + strategy. It uses the generator's defaults (THIN 23, seeds 1000–1007),
keeps `{messages, tools}` in that order, and prints 3,882 rows. Before stripping metadata it checks each row's family,
training seed, last-message-only loss mask, mapping-valued tool arguments and wording identity. Policy episodes must
score 1.0 without overflow, and tokenizer loss-span checks must pass. Intermediate rows, metadata, episodes and summaries stay
beside the final file. `--scripted-counter` is for offline plumbing tests and does not reproduce these training rows.
Expected SHA256 values, in the order above:

```text
c4985057ece2e08e7c2029448d847abb8e4d9510e197140726aca68f6af95df3  .runs/entry-4b/rows.jsonl
7f9de677dbb10ac431886849a932186314cf9ac931373fc6b5c7c1e08e166e6f  recipes/entry-4b.yaml
c9be634696e90bc555fb690d91d6ab9f0df8b5754441f70e14b217911e19801a  modal_sft.py
```

[recipes/entry-4b.yaml](recipes/entry-4b.yaml) is byte-identical to the config used for the submission:
LoRA rank 64, alpha 128, learning rate 1e-4, max_length 24,576, seed 1208, test_size 0.02,
586 steps, evaluation and saving every 293 steps. [modal_sft.py](modal_sft.py) contains the launcher code used for that run;
only its introductory docstring was edited for publication. With Modal already installed and configured, these commands create
a new private volume, upload the two inputs, run Halo's `hopper-1.3.1` image pinned by digest, and retrieve the adapter:

```sh
export HALO_MODAL_VOLUME="context-entry-$(date -u +%Y%m%dT%H%M%SZ)"
export HALO_MODAL_IMAGE=public.ecr.aws/whitecircle/halo@sha256:3defddf3fa00265119fd36cb1914f045ac9ea94c78027fb5acd050e0c30eb112
export HALO_MODAL_GPU=H200 HALO_MODAL_TIMEOUT_S=7200
modal volume create "$HALO_MODAL_VOLUME"
modal volume put "$HALO_MODAL_VOLUME" .runs/entry-4b/rows.jsonl /in/rows.jsonl
modal volume put "$HALO_MODAL_VOLUME" recipes/entry-4b.yaml /in/sft.yaml
timeout 130m modal run modal_sft.py
mkdir -p .runs/entry-4b/checkpoint-586
modal volume get "$HALO_MODAL_VOLUME" /out/checkpoint-586 .runs/entry-4b/checkpoint-586
```

The retrieved adapter is in `.runs/entry-4b/checkpoint-586/checkpoint-586/`.
The launcher mounts that private volume at `/vol`, so the config's `/vol/in/rows.jsonl` and `/vol/out`
refer to the uploaded rows and saved checkpoints; its training command is `halo launch sft /vol/in/sft.yaml`.
The writeup's three 4B variants train for 294 steps on subsets of these same per-family rows: the Tool half,
the Tool + strategy half, or one wording per episode selected by seed parity.

The trainer export reuses the `sft_rows.py` generator, wording loader and episode loop, checks each source row,
and writes the trainer's messages-and-tools form. The config and launcher use that output directly.

## Ideal policies and SFT rows

`policies.py` holds one scripted policy per family: `kv_store`, `log_triage`,
`needle_retention` and `sudoku_sketchpad`. Each is a callable shaped like `ContextStub`. Given the
messages, it returns a `run_code` call that edits the context through the
`context_tools` module, or its answer text. No model is involved.
`run_episode(..., mode="context")` drives it through the same `Agent`,
`Environment`, ContextBench runner and official graders as the model; there is
no second episode loop. A policy keeps no state and sees only the messages: the
stream chunk, then what `run_code` printed. It never reads `gold.json`, the
generator's state or the seed, and a test replays every recorded turn through a
fresh instance and requires the same reply.

| Family | Stream turn | Answer turn |
| --- | --- | --- |
| `kv_store` | Collapse every row between the three fixed ones and the newest into one summary; `v.original(id)` still reads each. | A GET cell scans the saved SET batches, latest SET wins, and prints `SET key = value`. The reply gives that to a `KVStore` and returns its ANSWER blocks and the marker. |
| `log_triage` | The same collapse. | A QUERY cell searches the saved batch lines for `req=<id>` or for the level and service, and prints one value. The reply wraps it in an ANSWER block. |
| `needle_retention` | Cut every chunk that still has a `<<<FILLER-BLOCK` line to everything before it: header and needle lines stay verbatim. In its own run that is the newest chunk alone. | None; the final context is graded. |
| `sudoku_sketchpad` | Find the newest message that holds the whole sketchpad block (the starting one is in the instruction), apply every `Place` move after it to that block (the cell's tuple, then the `VERSION` line), write the block in place of the newest message's text, and collapse everything between the fixed rows and that message into one summary. In its own run one move follows the board, the newest; from an unedited context it is every move so far. | None; the board is in the newest message, so the cell prints nothing, and the reply is the marker. |

Every cell of the first two families collapses again after its work, so their
context stays flat. Needle's grows with its kept lines. The sudoku policy's stays flat too: the summary, the instruction and one
board (its peak is the instruction's size and one board, 4,069 tokens by the character estimate on seed 1000, the same at turn 30
as at turn 5), and nothing is printed or retyped: the grader reads the board in the rewritten message, a call's code is not text it
reads, and the call holds no board. **Every token figure in this section before "The length limit",
the table below and the 3,264-row figures included, was measured with `Qwen3-4B-Instruct-2507`'s tokenizer and template at earlier
heads (or is the character estimate's, where it says so). They are not `Qwen3.5-4B`'s. The file paragraph under "The file the SFT
run will use", the length table and the loss-span line are.** Against the 30,720-token
usable window, with that tokenizer and its chat template with the
`run_code` tool (real) beside ContextBench's character estimate, over all 56
development and training episodes of these three families in context mode (sudoku's are not in it), each scoring 1.0:

| Family | Episodes | Peak request, real / estimate | Peak continuation, real / estimate | Real ÷ estimate, all requests (min–max) |
| --- | ---: | ---: | ---: | ---: |
| `kv_store` | 20 | 12,039 / 15,199 | 10,742 / 13,851 | 0.77 (0.75–0.79) |
| `log_triage` | 18 | 11,641 / 14,143 | 10,556 / 13,345 | 0.79 (0.75–0.83) |
| `needle_retention` | 18 | 24,305 / 25,478 | 19,910 / 21,359 | 0.89 (0.76–0.97) |

A request is the messages the model sees at a step; a continuation is the context
after the step's tool result. Of 7,632 requests and 7,632 continuations, **none** is
over 30,720. The largest request is 24,305 (needle seed 1001, turn 62), the largest
continuation 19,910 (needle seed 1001, turn 63). The estimate was above the real
count everywhere, by 3% at the closest (needle). The needle figures are with the
policy's current cut (the loop below, a longer cell); before it they were 23,778 and 19,366 (real), 24,649 and 20,943
(estimate). The 3,264 rows run 9,249 / 10,495 /
23,876 tokens (min / median / max) by the real counter and 12,172 / 13,681 / 24,736 by
the estimate; the largest row is needle seed 1001, turn 62. These are the policy's own rows, all of them (`--thin 1`), as main wrote
them; needle's cut has since been rewritten (below), and a needle row is up to about 540 tokens longer. A row's real count includes
the generation prompt the counter appends, three tokens more than the row itself.
Every context-mode episode records both counts at each step in `transitions.jsonl` (`tokens.request`
and `tokens.continuation`), so these are read, not recounted. They were measured before the instruction's disk sentence was
swapped back (see "The interface in context mode"): that sentence is 37 characters shorter, so a kv_store or log_triage
request, continuation and row is a handful of tokens (12 or 13 by the estimate) below its figure here, and needle_retention's
are as they were. The real counter needs the venv command above and was not run for the change.
`KV` reuses `KVStore`'s `SET` and `GET` patterns (now shared constants), its
latest-SET-wins table and its ANSWER block format. `KVStore` itself stays the
baseline reference, and its test stays.

All four score reward **1.0 through the official graders, in `context` mode at
the 32,768 window**, on every development seed (kv 3000–3011, log 3012–3021,
needle 3022–3031; sudoku has none) and every training seed 1000–1007; the sudoku policy's
`reward_versioned`, `reward_final_em` and `reward_cell` are 1.0 on each of its eight as well. The KV and log policies
lean on the harness keeping every original readable with `v.original(id)` after
a collapse; each cell reads what it needs again and keeps nothing in a Python
variable. The sudoku policy needs no original: the board it reads is in a live message, the newest that holds the whole block.
A stream whose data could not be read back would need a policy that
holds it in the window or in a file. Nothing here needs that.

`sft_rows.py` writes the rows with one command, under `.runs/` (ignored; the
command is committed, the rows are not):

```sh
python3 -S sft_rows.py --scripted-counter [--out DIR] [--families F ...] [--seeds S ...] [--thin N] [--thinking] [--wording FILE] [--episodes RUN ...]
```

`--wording FILE` renders the policies' episodes under that wording, including the general recipe
(`wording/general-recipe.json`), through `context_env.use_wording`, as scoring does ("Wording files"). Each row,
its `meta.jsonl` line and the printed summary record `wording` (the file's name field) and `wording_sha256`
(the sha256 of the file's bytes), from `context_env.WORDING`. A malformed wording refuses before any episode or output folder
is made. `--wording` with `--episodes` also refuses up front: recorded requests must stay as sent. Without
`--wording`, the rows, meta and summary keep the same bytes as before.

Reuse and removal: the row builder reuses the one wording loader and the existing episode loop and row writer.
Removal alone cannot supply the missing wording option; no replaced mechanism or parallel text-editing path remains.

**Three kinds of row, one file.** For each family in `train.families` and seed in `train.seeds` it runs episodes through
`run_episode(mode="context")`, the same `Agent`, `Environment`, ContextBench runner and graders as every other run, and turns
lines of an episode's `transitions.jsonl` into rows in `rows.jsonl`. A line of `meta.jsonl` per row says which it is (`row`,
`family`, `seed`, `turn`, `kind`, plus the wording fields when applied; these fields except `row` are also on the row).
`turn` is where the row's observation sits in its episode's transitions.

| `kind` | The episode | The row's context | The row's target |
| --- | --- | --- | --- |
| `live_start` | `score.stub_model`: every turn answers the marker and makes no call, so nothing is ever edited. | A live context: the three fixed messages, then every chunk so far verbatim, each followed by its marker, and no call. | The policy's own answer to that context, `POLICIES[family]()(messages)`, stored as the context stores a turn. A first call. |
| `policy` | The ideal policy's own run. | The policy's own context: its earlier batches already collapsed or cut, its last call and result in view. | The policy's turn from that run, for one row in every `THIN` (23), for every call that answers a query, and for every answer to one. |
| `live_after` | One episode for each live-start row, at turn k: `sft_rows.acts_from(policy, k)` answers the marker until its call k, makes the policy's call there and answers the call's result as the policy does; then it does nothing. | The observation one step later, turn k + 1 (the row's `turn`): the live context at k as the policy's call left it, then that call and its result. | The policy's own answer to that context: the marker, or an answer. Never a call. |

A fourth kind, `recorded`, is one request of a teacher's episode that scored 1.0, read from a run folder (`--episodes`; "A
provider's model, rows from its episodes and the thinking switch"). It goes into the same file through the same writer and guards.

What each kind is for. `live_start` is the first call, made from a context nobody has edited. `live_after` is what a live model
holds right after it: one call and its result, the policy's next answer a marker (or an answer). `policy` is what only a run
that has already edited shows: a call to copy, the lookup or count cell a query needs, the marker after a result, the answer to a query.

Why: the SFT test adapter, trained on the policy's rows alone, answered every live turn with the marker. Fed its own
training rows it made the target's exact call mid-stream, where the policy's earlier call is in the context to copy, and
answered the marker on every first-turn row. Only 24 of the 1,632 call targets had no earlier call in their context, one per
seed and family, and a live episode starts with every batch verbatim and no call. A model that never makes the first call
never has one in its context to copy.

The `live_start` rows alone left two states a live model reaches without a row. **Right after its first call,** its context
holds that call and its result and the policy's next answer is the marker; a model that has just made one call has a call
to copy (the replay probe showed it copies calls), and without a row for this state it may call again, round after round,
until the eighth reply goes to the runner (it answers a reply with no marker, and the next turn follows). The earliest `policy` row
the thinning keeps is turn 22, in the policy's own edited context. **Answers:** the thinning kept 16 answer rows of 344, so almost nothing taught the text
answer that earns `kv_store` and `log_triage` reward. A `live_after` row for each live-start row and every answer row beside
the thinning give both. Neither is a call target.

**Why every query's own call.** The thinning kept a query's call by its place in the episode alone. Over the eight training seeds that was
8 `kv_store` lookup cells and 8 `log_triage` message lookups, one a seed in each, and no count cell: the grid never fell on one,
so the 80 count queries trained only the answer after the cell. The run that scored the first Qwen3.5-4B adapter on those rows
reports (not run here) that at a `GET` the model wrote the log lookup on `kv_store`'s batch markers, and that a log count query got
the message lookup. Each query's own call is a row now: every kv lookup (192), log message lookup (80) and log count cell (80).

The writer, the row shape, the loss mask, the tools, the length rule and the span check are one code path. Only the
episode run and where a target comes from differ: a `policy` row's target is the reply the episode's context holds; a
`live_start` row's is the policy's answer to the observation, built with `context_env.tool_call` (the one place the
`run_code` call's shape is written), numbered as the Environment numbers a call; a `live_after` row's is the reply the
episode's context holds, like a `policy` row's. Nothing new runs an episode: the writer reuses `run_episode`, `POLICIES`,
`score.stub_model` (the do-nothing policy) and `token_count`'s counter and span check, and adds only `target_kind`, `query_call`,
`acts_from` (a model that answers `stub_model`'s marker except at its calls k and k + 1), the thinning, `meta.jsonl` and the
length rule. `query_call` copies no header or body string of ContextBench's: it asks the policy that made the call (`Policy.work`,
the lookup or count a `GET` or `QUERY` op needs and nothing for a batch), the one reading of an op that already exists.

**What a live-start row's targets are.** The last message of every live-start context is a chunk, and the policy answers a
chunk with a call. So all of them are first calls, and none is a marker or an answer: those follow a tool result, which a
do-nothing context never holds. `target_kind(messages)` names a row's target `first_call` (no earlier call in its
messages), `copied_call` (one is there to copy), `marker` or `answer`; the summary's `targets` counts them by family and kind.
The first row of a live-start episode is the policy's own first row, byte for byte (a test).

**What a live-after row is.** The row is read off an episode, not built by hand: the model answers the marker until turn k,
then makes the policy's call and gives the policy's answer to its result. The row is that episode's observation at turn
k + 1 and the stored reply. Its context is not the live-start context with a call and a result appended: the policy's call
edits it (`kv_store`, `log_triage` fold every earlier row into one summary; `needle_retention` cuts the filler of every chunk), so
what a live model holds after the call is the context as the call left it. The three fixed messages, the newest chunk's
header and the call, byte for byte the live-start row's target, are in it; it holds that one call and its result and no other
(tests). Its target is the policy's answer to that context, which the policy gives as a function of the messages alone. The row
is byte-identical to the observation of the episode run that way, which a test runs with its own model (`acts_at`). At k = 0
it is the policy's own turn 1, byte for byte (a test). The model does nothing after turn k + 1, because the row cannot depend
on what follows; the episode then ends as every do-nothing episode does, at the window a few chunks on, and costs about a
tenth of a policy episode. `LiveAfterTests` pin all of this (one row for each live-start row, the context, the target, the
episode); `FileTests` the kept answers, the copied calls and the length drop; `QueryCallTests` that each kind of query's call is a row
(the kv lookup, the log message lookup, the log count cell) and that a call off the grid that answers no query is not.

**The policy acts from an unedited context.** `kv_store` and `log_triage` collapse every row between the three fixed ones and
the newest (`FOLD`), so their first call from any context lands on the policy's shape. `needle_retention` cut the newest
chunk's filler only; its `act` now cuts the filler of every chunk that still has it, one loop over `v.messages[FIXED:]`. In its
own run that is the newest chunk alone: an earlier chunk was cut when it arrived and has no `<<<FILLER-BLOCK` line, so the
loop leaves it as it is. One `act` serves both runs. `sudoku_sketchpad` does the same with moves: it applies every `Place` message
after the newest message that holds the whole block, one loop. In its own run the one move after the board is the newest (the
previous turn wrote the board over its move, and the call and result after it are no move); in an unedited context the board is the
instruction's and every move so far is still to apply, so the call from there lands on the board of that turn.
`test_the_first_call_at_turn_k_leaves_the_policys_own_shape` makes the
policy's call at turn k of a do-nothing run (k = 0, 1, 4, 9 for `kv_store`, `log_triage` and `sudoku_sketchpad`; 0, 1, 2 for `needle_retention`,
which a do-nothing run overflowed by its fifth chunk with the earlier opening text and overflows by its seventh now, by the scripted counter) and compares the context it leaves with the one the policy's own run
holds after its call at turn k. They are equal but for what a live context cannot have:
- **`kv_store`, `log_triage`, `sudoku_sketchpad`:** the summary's second text block, `[Summary covers …]`. It names the rows the summary covers. In
  the policy's own run those include each earlier turn's call and result; in the live one they are the chunks and markers.
  The summary's note, the three fixed messages, the newest chunk, the call and its result are equal.
- **`needle_retention`:** the live context holds no earlier call and result, two messages fewer per earlier turn: the policy's
  own run made a call at each, the live one made none. The message ids in each cut note (`v.original('m000007')`) and the
  call ids number the rows ever added, so they differ too. Every chunk, cut or not, is equal.
- The check would see the old cut: the same call with the old `act` leaves every earlier chunk's filler
  (`test_the_old_needle_cut_leaves_earlier_filler_so_the_check_would_see_it`). It would see a sudoku policy that applied only the
  newest move, too: its board is the instruction's with one move (`test_a_policy_that_applied_only_the_newest_move_leaves_the_wrong_board_so_the_first_call_check_sees_it`).

**Needle's own-run rows are not byte for byte main's.** The loop's code is longer than the old cut (a call is 17 Qwen
tokens longer), and the code is in every needle row: in the target, and in the context of each later row. The harness notice
counts the context and fires at each 25% of the window, so the longer code moves it by a turn in a few rows. Against main's
512 needle rows (the ones the test run trained on), none is byte-identical; all 512 are equal once each cell's code and the
notice are set aside; 14 have the notice in one and not the other. The contexts, replies, cell outputs and scores are the
old run's, and `test_needles_own_run_is_unchanged_but_for_the_code_of_its_cells_and_the_notice` checks that on two seeds.
Keeping the old text for the newest chunk and a second, looping one for a first call would have kept the bytes, with two cells
for one job in the training data. The longest needle row is now 24,420 tokens (was 23,876).

**The thinning, the answers and the query calls.** A policy row is kept when its 1-based place in its episode is a multiple of
`THIN` (`(turn + 1) % THIN == 0`), **when its target answers a query** (`target_kind` `answer`: text other than the
marker), **or when its target is the call that answers one** (`query_call`: a call made to an op that holds a query, the kv
lookup, the log message lookup or the log count cell; `needle_retention` has no queries). Every live-start row is kept, and one
`live_after` row for each. `THIN` is odd, 23: a call is always an even turn and
a reply an odd one, and an even step would keep only one of them. Turn 0 is never kept, since it is the live-start episode's
first row. `--thin 1` keeps every policy row. The choice is deterministic (no sampling; the writer run twice
writes the same bytes). The answers and the `live_after` targets are text, not calls, so the call targets are the live-start
first calls, the query calls and the thinning's other copied calls. Measured on the file below: 976 call targets, 568 of them
first calls (0.58; by family 0.40 `kv_store`, 0.47 `log_triage`, 0.80 `needle_retention`, 0.97 `sudoku_sketchpad`), where the thinning alone had 640 and
0.89 (0.85, 0.83, 0.80, 0.97). The first calls are no longer over two thirds of the call targets.
The copied calls are 408: 352 query calls (every one: 192 kv lookups, 80 log message lookups, 80 log count cells, where the
thinning kept 8, 8 and 0) and 56 others (`kv_store` 16, `log_triage` 24, `needle_retention` 8, `sudoku_sketchpad` 8), the thinning's alone. The answers
all stay: 352, one per query: 24 a seed for `kv_store` and 20 for `log_triage`; `needle_retention` and `sudoku_sketchpad` have none (a sudoku move is no query).

**The length limit.** `MAX_LENGTH` is 24,576, the SFT run's `max_length` (in its `sft.yaml`); the trainer
truncates a longer row, which would cut its target. A row over it by the Qwen counter (the generation prompt counted, three
tokens more than the row) is dropped, and each episode's entry in the summary says how many (`dropped`). None of the `policy`
rows is, and none of the `live_after` rows: each is a policy-sized context, its chunks already folded or cut. (At k = 0 a
`kv_store` or `log_triage` `live_after` row is longer than its live-start row, by the tool result and the marker, and fits all
the same.) A do-nothing episode grows by a chunk a turn, so its last turns are the ones dropped:

| Family | Live-start turns | Ends | Kept | Dropped per seed |
| --- | ---: | --- | ---: | ---: |
| `kv_store` | 22 | the Environment refuses step 23 (31,365–31,547 tokens) | turns 0–16 | 5 (17–21) |
| `log_triage` | 26 | the Environment refuses step 27 (31,488–31,620 tokens) | turns 0–19 | 6 (20–25) |
| `needle_retention` | 5 | the Environment refuses step 6 (30,853–31,055 tokens) | turns 0–3 | 1 (4) |

Every seed of a family ends in the same turn. These are seeds 1000–1007: per seed, 17, 20 and 4 live-start rows.

**The Tool-only rows** (real tokenizer, every family and seed, `THIN` 23; one half of the submitted model's rows): 1,952 rows,
31.7 MB. `live_start` 568 (`kv_store` 136, `log_triage` 160, `needle_retention` 32, `sudoku_sketchpad` 240); `live_after` 568, one for each (136, 160, 32, 240); `policy`
816 (`kv_store` 416, `log_triage` 368, `needle_retention` 16, `sudoku_sketchpad` 16): 408 copied calls, 56 markers and 352 answers. Targets: 568 first calls
and 408 copied calls, 624 markers (568 after a first call, 56 in the policy's run) and 352 answers. The three families' 1,456 rows are byte for byte
what the writer gave for them before sudoku was added (`rows.jsonl` and `meta.jsonl` of each, compared with a run of the head before; at the estimate counter
`test_the_three_older_families_rows_are_the_bytes_the_writer_gave_before_sudoku_was_added` pins each family's lines); `sudoku_sketchpad` adds 496. Tokens per row: 2,095 / 3,352 /
24,094 (min / median / max, a recount of the file with the install's tokenizer, mean 5,484.9; by family the medians are 2,645, 3,164, 8,297.5 and 6,204), the largest a `log_triage` seed 1005 live-start row at turn 19;
`sudoku_sketchpad`'s rows run 4,350 to 7,091, the largest a seed 1005 live-start row at turn 29. 96
do-nothing turns are dropped by the length limit (`kv_store` 40, `log_triage` 48, `needle_retention` 8), all live-start rows, and
nothing else; no `sudoku_sketchpad` row is, since a do-nothing sudoku episode ends at its 30th move, inside the window. Every policy episode scores 1.0.
`target_kind` and the summary count it all; the tests below pin the shape, not these figures. The file was written as four runs, one family each
(`--families`), and the counts above are their sum: one process that wrote all four was ended by a 16 GiB memory limit at about 1,190 rows, as it was at the earlier
commit (its memory grew by about 1.5 GB a minute while it counted).

It prints the row count, the targets by family and kind, tokens per row (min, median, max), the largest row with its
family, seed, turn and kind, each episode's turns, overflow, rows and drops, and the file size. The
default counter is `token_count.qwen_counter` (see the counter note above for
running it offline); `--scripted-counter` uses ContextBench's character
estimate and makes no Qwen claim, and counts rows high enough that fewer live-start rows fit. Episode folders (`episodes/FAMILY-SEED-KIND`, and
`episodes/FAMILY-SEED-live_after-K` for the one that gives the `live_after` row after the live-start row at turn K)
stay beside the rows. The command refuses
any family outside `train.families` and any seed outside `train.seeds` before
generating anything, so the held-out seeds 2000–2003, the release seeds 42–49 and the development seeds (for scoring) are all
refused, for each of the four families; so is a held-out task by the episode it would run
(`run_episode` without `evaluation=True`), which `test_held_out.py` reaches with the writer's own check fooled.

A `policy` row's `messages` are what the policy saw at that turn (working context, new chunk, tool results) plus its turn
as the last message, an assistant message in the shape `LocalModel` sends and the context stores, with the call's arguments a
mapping (`token_count.template_form`; "The model and the server" says why): a `run_code` tool call, or text. `loss_mask` is 0 for every message but that last one. `tools` is the `run_code` schema as
`LocalModel` sends it.

With the real tokenizer it also checks every row's loss span: the template renders
the messages before the reply, with the generation prompt, as a token prefix of the
whole row, so the loss starts where that prefix ends. The summary reports
`loss_span` as rows checked, rows passed and each failure's family, seed and turn. All
1,952 rows pass (transformers 4.55.2, the install's). The trained span is the reply plus `<|im_end|>` and the `\n` the
template adds after it; the mask is left as it is, and the trainer decides whether to
mask that `\n`.

**The trainer contract.** These checks describe the original Tool-only preparation; the submitted run's exact config
and launch command are under "Training the submitted model". Nothing trains on this machine;
`modal_sft.py` runs training on Modal.

1. **The same template and tool form.** `Qwen/Qwen3.5-4B` at `851bf6e8…`, thinking off (`enable_thinking` false: the
   generation prompt ends `<think>\n\n</think>\n\n`, and a reply after the last user message is rendered with the closed block;
   a file written with `--thinking` is the template's thinking on: the prompt ends `<think>\n` and the loss holds the reply's
   reasoning, its `</think>` and the reply), with
   `tools` as every row stores it, `[{"type": "function", "function": {...}}]`. The calls are XML
   (`<tool_call>\n<function=run_code>\n<parameter=code>…`), not the JSON of the model before.
2. **Tool-call `arguments` are mappings in the rows,** not the JSON strings of the server's request form. The Qwen3.5
   template reads `arguments|items` and raises `TypeError` on a string, so a trainer that renders a row through it needs the
   mapping (`template_form` makes it; applied twice it changes nothing). The template writes a string value (the code)
   as it is and a mapping or list as `tojson`, so the text a row renders to is the text the server renders after it parses
   the request's string: no ASCII caveat, and no double encoding to worry about, as there was with the Qwen3 template.
3. **Loss only on the final assistant message.** The span starts where the prompt render
   with the generation prompt ends. Tokenize each row as one template render, not message
   by message; put the loss on that remainder only, including for tool-call replies whose
   `content` is empty; decide the trailing `\n` after `<|im_end|>`. The rows' `loss_mask` is per
   message (0…0, 1); the trainer turns it into a token mask from the prefix.
4. **Add no end or begin token of its own.** The Qwen tokenizer adds none, and a rendered row
   already ends `<|im_end|>\n`; a trainer that appends its own `<|im_end|>` or a BOS doubles it.
5. **The library version.** The earlier counts and spans agreed on transformers 4.57.3 and 5.23.0 for all rows of the
   Qwen3 file. For this model, the install's 4.55.2 loads the folder and renders it (`test_token_count.py`'s real tests
   pass on it); 5.24.1, the trainer's, was not available here: `EXPECTED` in that test is what to compare there. Offline,
   `qwen_tokenizer()` loads the model's folder.
6. **Sequence length.** The longest row is 24,094 tokens and the median 3,352, and none passes 24,576, the
   test run's `max_length` (`MAX_LENGTH`; the writer drops a longer row and counts it). Do not set a shorter maximum:
   the trainer truncates past it, which cuts the target first.
7. **The row mix.** 568 first calls, 408 copied calls, 624 markers and 352 answers; confirm both shapes load. The trainer's own
   reader should pick rows by the meta's `kind` (`reload.py` writes its own `kind` over it), and a step count set by epochs: 1,952 rows.

## Baseline architecture and scores

`halo.py` owns `Agent`: a callable `model(messages) -> text`, a token counter, a window and a reply reserve.
The text baseline retains the whole history and sends only ContextBench's text. If the next input plus reserve
does not fit, or the reply pushes the retained context past the usable window, it raises `ContextOverflow`.
The overflowing input or reply stays in the final snapshot and is scored as a `budget_wall` by the existing scorer.
With an `Environment`, one operation takes up to eight model calls, one per native call attempt (including rejected ones) or reply that ran
fenced code (see "The interface in context mode"); the first reply with neither a call nor a runnable fence, or with the marker, is the
turn's reply, and the eighth goes to the runner as it stands.

`local_model.py` owns `LocalModel`, using `http.client` for `/v1/chat/completions` and `/tokenize` at loopback over plain HTTP, or at an
https URL ("Scoring against a URL"). It uses the server's Qwen chat template,
the temperature and seed it is given (zero and zero, greedy, unless `--temperature` and `--sample-seed` say
otherwise; see "Repeats") and a reply cap of `halo.RESERVE` tokens, or what the window has left if that is less
(see "The reply cap"). `/tokenize` gets the same `tools`
as the chat call, so in context mode it counts what the server renders (the schema is
about 635 tokens). Length-capped text
is retained and truncations counted; unsupported replies and HTTP errors stop. A double call, a call to another
name, or arguments that are not JSON return a tool error, and the episode continues.
At loopback it reads no credentials and sends no authorization header; at an https URL it sends `Authorization: Bearer` and the
key from the environment on every request, `HF_TOKEN` or the variable a provider's run names (it refuses a key that is not visible
ASCII). `ApiModel` is the same client for a provider ("A provider's model, rows from its episodes and the thinking switch"). No requests are retried automatically. `engine="llama.cpp"` is the one switch in it: the count
goes through that server's `/apply-template` and `/tokenize`, and the chat call and the count add the thinking switch ("A llama.cpp server").
Every call also compares its count with the reply's `usage.prompt_tokens` and keeps the mismatches (`count_mismatches`), and keeps
the replies that thought, by `reasoning_content` or a `<think>` in the content (`thinking_replies`).

`score.py` fences seeds before generating or writing an instance. It passes
the instance folder and our `Agent` directly to ContextBench's `runner.run`.
The official runner owns operation delivery, readiness/refusal handling,
snapshots and `grade_run`. We pass `max_turns=3 * len(chunks)` as our safety stop;
ContextBench calls `max_turns` "a safety stop, not part of the task" (`runner.py:114–115`).
It resets the same Agent with the public family instruction; the
model receives operations and conversation history, never reference objects.
At the turn limit, the runner grades the snapshots as for any ending, and the task row records
`terminated_by: max_steps`. Like `budget_wall`, this ends the episode and the slice goes on to the next task.
Only `stream_exhausted`, `submit`, `budget_wall` and `max_steps` are accepted runner endings.
An unknown ending or invalid run stops scoring and preserves evidence without a
completed summary or an invented zero grade.

**A context overflow** ends its episode, not the slice. The baseline `Agent` and `Environment.check_window` raise
`ContextOverflow` (a `ContextError`) when the context plus the 2,048 reserve passes the window, before
a request or once a reply or tool result has pushed it over, so the next request is never made;
`Agent` and the runner let it through, and `run_episode` is the one place that catches it
(`score.end_early`). The rule is ContextBench's own budget wall: a turn whose
context passes `budget - reserve` ends the run with `terminated_by="budget_wall"`, because a real
serving stack would have refused the next request (`runner.py:177–178`; documented at `:112–115`).
The context that hit the wall is the last snapshot, the manifest closes, and `grade_run` runs as for
any run (`runner.py:214–217`); `graders/base.py:588–594` allows exactly that over-budget tail frame
under `budget_wall`. So the grade is the family grader's, not a forced zero: `grader_valid` is 1
and `reward` is what the final context earns. KV and log answers arrive after the whole stream, so
an overflow before then scores 0. Needle retention counts the needle lines in the context that hit the
wall (20 of 128, 0.156, for a never-editing stub on seed 3022, offline, with the character estimate
as counter). The runner cannot end the run itself: it counts `o200k`, and the Environment
refuses on the Qwen count, which runs higher (the first live run refused at step 16 while the
runner's step-15 snapshot counted 24,525 `o200k` tokens, far under the 30,720 usable). `end_early`
therefore writes that last snapshot and the closing line through ContextBench's own `SnapshotLog`,
then calls `grade_run`. Calls that cannot run return tool errors ("The interface in context mode").
`agent_peak_tokens` in the row is the grader's `o200k` peak, so on an overflow row it sits below the usable
window while `overflow.tokens`, the Qwen count, sits above it (live run 2, kv_store seed 3000: 25,587 against
30,730). That is not a bug. The grader allows a wall stricter than the task's, and ours is on the Qwen count
the server renders (`graders/base.py`: "An agent may enforce a stricter wall"). Without that, a `budget_wall`
row with a peak under the wall would read like one.
The row names the overflow as `overflow: {"step": …, "tokens": …}`, the turn it happened on and the
active token count, and is `null` otherwise; `terminated_by` is `budget_wall`, and `n_turns`
and `n_ops` count that turn. `score.py` prints `, overflow` after the episode's line. Every other
error, including any other `ContextError`, still stops the run. A `budget_wall` that the runner
itself reached is scored the same way, with `overflow: null`.

The official `grade_run` validates snapshots and computes the task reward.
KV and log grades collect the last answer for each query across snapshots;
needle retention measures verbatim needle lines in the final snapshot.
`per_turn_scores` calls each official grader's `score` on the snapshot prefix
through that turn, against the complete task reference. These are cumulative
prefix rewards, not independent turn accuracies. The last equals the task
reward. Needle prefix rewards use the retained context at that turn. Nothing
reimplements matching or substitutes an average of these prefix rewards.

One `results.jsonl` holds 32 task rows and four summary rows (three families,
overall); with `--split held_out`, four task rows and two summary rows (`sudoku_sketchpad`, overall). A run that stops on an
error writes the summary rows of the episodes it finished, then raises. Every row says its
`split`. Each task records family, seed, parameters, interface, per-turn scores, turns,
operations, seconds, per-turn context token counts, model usage,
truncations, budget checks and model identity. Stub
usage is unknown (`null`). Summaries are unweighted means of task rewards,
plus total turns and seconds, and how many episodes ended early (see "Summary rows count rejected attempts and early ends"). Each task folder also contains
`instance/` with the official input/reference files, `contextbench_harness/`
with the runner's snapshots, stream record and result.
Instance and snapshot folders are new for each episode; overwrite is disabled.

## The model and the server

**The model.** `Qwen/Qwen3.5-4B` at revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` replaces `Qwen3-4B-Instruct-2507`
as the default for the scorer, SFT rows, counter and shell launcher. The Modal route supplies an explicit model folder. It is the multimodal class (`Qwen3_5ForConditionalGeneration`,
read from its `config.json`): 32 layers, every fourth of full attention (8) and the rest linear attention (24), a vocabulary of
248,320, BF16 weights in two files (9.32 GB by the index's `total_size`, the vision tower included). Nothing is downloaded:
the folder is read, read-only, from `$HALO_MODEL_ROOT/Qwen/Qwen3.5-4B/851bf6e8…/`, where `HALO_MODEL_ROOT` is the folder
that holds `Qwen/` (the launcher makes it absolute once, so the check, the mount and the scorer read one folder whatever the
caller's directory). `token_count.py` is the one place that names the model and its revision (`MODEL`, `REVISION`), the root's
variable and the thinking switch (`SWITCH`, `enable_thinking`). `score.py` (the rows' default `model` and `revision`), `sft_rows.py` and
the launcher read them there, and the launcher by running `python3 -S token_count.py`, which prints the folder or the
refusal; a test fails if any other tracked production `.py` or `.sh` file repeats the default id or revision.
For another vLLM model, `score.py --model-folder REPO/REVISION` selects one validated folder: both the row's identity and
its offline tokenizer and chat template read that selection. Modal constructs it from its single `--model REPO@REVISION` input. The folder is refused, before
anything is made, unless `config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`,
`model.safetensors.index.json` and every file the index names are regular files in it (a link out of it dangles in the container), its
path has no `:` or `,` (docker's `-v` splits on them), and its chat template reads `enable_thinking`. The output
folder may not be inside it.

**What went.** The Qwen3-4B pin (the model id and revision in `score.py`, `token_count.py` and the launcher, and the launcher's
snapshot paths and file list); the install's vLLM 0.11 serve path (`bin/vllm`, the `uv tool install` line and its `UV_*`
variables, `HF_HUB_CACHE`, the `vllm` version assertion, the `hermes` parser and `--disable-log-requests`); and the
fresh-install path, so `--install` is required. The install folder is now only the Python that scores
(`tools/vllm/bin/python`, with tiktoken 0.12.0, transformers 4.55.2 and tokenizers 0.21.1, checked before the server
starts) and tiktoken's vocabulary. The `--gguf` llama.cpp path is as it was.

**Tokenizer and chat template, thinking off.** Both come from the model's folder. With `enable_thinking` false the
template ends the generation prompt `<think>\n\n</think>\n\n`; an assistant turn after the last user message is rendered
with a closed think block and an earlier one without; with no user message it raises ("No user query found in messages"), which the counter works around for a list with no user turn
(`token_count.counted`; individual row sizes instead use `Context.row_tokens` for every role).
`token_count.render` and the counter pass the switch, and the server is started with `--default-chat-template-kwargs
'{"enable_thinking": false}'`, so its `/tokenize` count and its chat requests render the same text; the shell route's requests use that server default. The counter's label, which a row's `context_counter` says, reads the folder it was loaded from
(`Qwen/Qwen3.5-4B at 851bf6e8… offline tokenizer and chat template, thinking off`). With `--thinking` the switch is on in all three
(the server's kwargs, the counter, whose label then says `thinking on`, and the image route's render), and the shell route still uses that server default. Modal's concurrent rows send `chat_template_kwargs` on both count and chat requests,
so each row can choose its own thinking mode without restarting the server.
**Does the install's Python load and render it as transformers 5.24.1 (the trainer's) does?** It loads it: the install's
Python (transformers 4.55.2, tokenizers 0.21.1), run as `python -I -B` with `HF_HUB_OFFLINE=1`, loads the folder and
27 of the 30 tests of `test_token_count.py`, the 19 that need the real tokenizer among them, pass on it with
`PYTHONDONTWRITEBYTECODE=1`; the other 3 need the pinned o200k vocabulary in `.contextbench/`, which is not there, and skip. The earlier 16-test check found no install file newer than its start. It renders the
text the template says (the closed think block, the XML tool call, the prefix property the loss span needs). **Whether
5.24.1 renders the same cannot be shown here:** it is not installed on this machine and nothing is downloaded. What is
there instead is `EXPECTED` in `test_token_count.py`: the token ids of one fixed row, their sha256 and three counts, taken
under 4.55.2; the same test run under 5.24.1 compares them. Run it there before trusting a row count.

**Why vLLM v0.35.0.** Before v0.33 vLLM served a LoRA trained on the text-only class as the base model, with no error
(vllm-project/vllm issue 49354, fixed by pull 62224, as it was reported to this work; no network is used here and neither
page was opened), so a score "through the adapter" could be the base's. v0.35.0 is the release the run is pinned to; its
image ships CUDA 13.2.1 with `sm_120`, the 5090's architecture. The image is
`vllm/vllm-openai@sha256:d1fdd7c61c747b95f00d537e5209733025e207e32b6af81ab3028ccf424cbef0`, held in the launcher once and
never pulled by the launcher (`--pull never`): a machine that lacks it gets an error, not a download. No server of it
has run here. `--language-model-only` leaves the vision tower unbuilt, since the adapter is trained on the text-only class.
The adapter check below exists because the older failure was silent.

**The shared definition.** `vllm_settings.py` owns the dtype, KV type, tool parser, chat kwargs, window (from `halo.WINDOW`),
server arguments and scorer metadata flags. The shell launcher reads its quoted assignments and arrays; Modal imports its
`server_command` and `recorded_flags`. The shell default stays one sequence and GPU memory share 0.80, with its original
command unchanged. Modal defaults to one sequence per scorer, memory share 0.90, CUDA graphs on and 16,384 batched tokens;
its throughput values sit beside the launcher's in that same definition.

**The launcher's `docker run`.** One command for both engines: `docker run --rm --gpus all --pull never --name NAME -p
127.0.0.1:8000:8080` and the engine's arguments. The container's name is unique to the run (`halo-vllm-<run folder>-<pid>`, with any character
outside docker's `A-Za-z0-9_.-` in the folder's name made `_`, for both servers),
printed to `run.log` as `Container: NAME`, and stopped by `docker stop NAME` on every exit path, then the `docker run` client
by its recorded pid (the client forwards the stop, and a TERM that comes before the container exists leaves `docker stop`
nothing to find). The vLLM one, as the launcher builds it, with `MODEL` the folder `token_count.py` printed, `ADAPTER` the
resolved adapter folder (only with `--adapter`) and `WINDOW` `halo.WINDOW` (32768):

```sh
docker run --rm --gpus all --pull never --name halo-vllm-RUN-PID -p 127.0.0.1:8000:8080 \
    --user "$(id -u):$(id -g)" --cap-drop ALL --security-opt no-new-privileges --shm-size 8g \
    -v "$MODEL:/model:ro" -v "$ADAPTER:/adapter:ro" \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
    -e HOME=/tmp/home -e XDG_CACHE_HOME=/tmp/cache -e XDG_CONFIG_HOME=/tmp/config -e HF_HOME=/tmp/hf \
    -e VLLM_CACHE_ROOT=/tmp/vllm-cache -e VLLM_CONFIG_ROOT=/tmp/vllm-config \
    -e TRITON_CACHE_DIR=/tmp/triton -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
    --entrypoint vllm vllm/vllm-openai@sha256:d1fdd7c6…cbef0 \
    serve /model --host 0.0.0.0 --port 8080 --language-model-only --dtype bfloat16 --kv-cache-dtype auto \
    --max-model-len 32768 --gpu-memory-utilization 0.80 --max-num-seqs 1 --max-num-batched-tokens 2048 \
    --enable-chunked-prefill --enforce-eager --generation-config vllm --seed 0 \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules halo-adapter=/adapter
```

The port is published on loopback only; inside, the server listens on all interfaces. Our uid, no capability, no new
privilege; the model and the adapter are mounted read-only; the container's shared memory is its own 8 GB (`--shm-size 8g`, which
vLLM's container notes advise; `--ipc=host` would share the host's, and is not used); Hugging Face is offline; every cache is under the container's
`/tmp`, which goes with the container (`--rm`), so nothing is written to the model's folder, the adapter's or the install.
The last line is there only with `--adapter`. `qwen3_coder` is the parser for Qwen3.5's tool calls, which are XML
(`<tool_call>\n<function=run_code>\n<parameter=code>…`), where the old `hermes` read JSON. `--kv-cache-dtype auto` is the
model's own (BF16). Memory is an estimate, not a measurement: the weights are at most 8.68 GiB (the index's `total_size`,
which counts the vision tower `--language-model-only` leaves out); the KV cache is the 8 full-attention layers' only, 8 layers × 2 × 4
heads × 256 × 2 bytes = 32,768 bytes a token, 1 GiB at the 32,768-token window, and the 24 linear-attention layers keep
a fixed-size state instead, which is not estimated here; the 0.80 cap is 25.6 GiB of 32. Throughput is unmeasured; allow
hours for the 2,184 stream operations plus protocol calls.

**Tool-call arguments: mappings in the rows, strings in the requests.** The Qwen3.5 template reads a call's arguments
as `arguments|items`, so it needs a mapping: given the OpenAI form, a JSON string, it raises `TypeError` (shown with the
real tokenizer under 4.55.2 by `test_a_string_argument_raises_in_the_template…`). The server takes the OpenAI form, parses
the string and then renders, so a request is right as `LocalModel` sends it. A training row is rendered as given by the trainer's own
template, so a row must hold the mapping: `token_count.template_form` makes it (idempotent, and a message with no call is the
same object), and `sft_rows.py` writes, counts and finds the loss span of the mapping form. The Qwen3 template took a string
verbatim and `tojson`ed an object, so the old rows' strings rendered, and only for ASCII code ("Ideal policies and SFT rows", point 2); the
Qwen3.5 one does neither. **Does `sft_rows.py`'s count equal the server's?** The stand-in for the server's `/tokenize`
(`vllm_tokenize` in `test_token_count.py`) takes the same steps: it parses the string arguments, renders with the same template, the
tools, the default switch and the generation prompt, and tokenizes with no special tokens added. For five prefixes of one
row, with the real tokenizer, the text it renders is the text the rows' renderer makes, and the counts are equal, from the request's string form and from
the row's mapping form (`test_the_servers_tokenize_renders_the_text_the_rows_count_and_counts_the_same`, and the same
check on `sft_rows.py`'s own messages in `test_policies.py`). That is the same rendered text through a stand-in, not the server's
own count: the live check is below.

**The adapter check.** With `--adapter`, once the server is ready and before any task, the launcher runs `adapter.py --check
ENDPOINT`, which reads `/v1/models` (the adapter must be listed with the base as its parent), then sends one fixed short
prompt ("Name the capital of France, then the capital of Italy."), greedy, 12 tokens, with log-probabilities, to the base's
model name and to `halo-adapter`. It refuses (exit 1, no task scored, the container stopped) unless some token differs
between the two replies or has a log-probability that differs by more than 1e-4. What it measured, the first such token's
place, each side's log-probability and each side's token text (`{"token": 2, "base": -0.3, "adapter": -0.35, "base_text": "c",
"adapter_text": "c"}` in the stand-in), is printed to
`run.log` as `Adapter check: …` and passed to `score.py --adapter-check`, which writes it on every task and summary row as
`adapter_check` (null without an adapter, and in stub runs). `score.py` checks only what it was given, and refuses `--adapter` without `--adapter-check` (and the check without the adapter); the launcher is what
asked the server. Tested with a stand-in server that answers the adapter's name with the base's log-probabilities, as vLLM
before v0.33 did: the launch exits 1, `docker stop` runs, and `score.py` is never called. A reply the check cannot read (no
`choices`, no `logprobs`, null or non-number log-probabilities, a token with no text) is a refusal the same way, one line in `run.log`
that names what was missing, and no traceback.

**What a row says it ran with.** Every task and summary row records the settings the server was started with: `engine`,
`engine_version` (read from the server: vLLM's `/version`, llama.cpp's `/props`), `engine_image` (the digest the launcher
ran), `model` and `revision` (read from the served folder; at a `--url`, the id the server serves and null), `quantisation` (the dtype, or the GGUF's), `n_cpu_moe`, `kv_type`,
`thinking` (the chat-template kwargs used by that row, from the server default or the request's override),
`tool_parser` and `endpoint_host` (the host the server answered at: `127.0.0.1` for the launcher's own, the URL's for `--url`, null
in a stub run; a row from before `--url` has none); `sent_sha256`; with `gguf`, the files and their hashes; and, with `--adapter`, `adapter`, `adapter_sha256`,
`adapter_gguf_sha256` (with `--gguf`) and `adapter_check`. A stub run records `engine: "stub"` and nulls: what was asked, no server. `score.py` refuses to write a
row for a server whose `max_model_len` is not the window it was told, and for a LoRA adapter the server does not list.
An explicitly merged arm records `adapter_serving: "merged"` and uses the served weights' name rather than a LoRA name.
`sent_sha256` is the sha256 of the text every request starts with: in context mode the three fixed rows (the system message,
the reminder and guide, the instruction) and the `run_code` tool the requests carry, in baseline mode the system message and the
instruction. It covers what `system_prompt` and `interface` name only in part, so two rows with one value were sent one first
text, and an edit to the guide, the reminder or the tool's description changes it; a summary row joins its rows' values with
` | `. The instruction is one of the rows, so a family whose instruction holds the seed's board, `sudoku_sketchpad`, has its own
value at each seed; the other three have one each. A row from before this head has no `sent_sha256`. A
label is read from the thing it describes, so each row says what it ran with and
not what we meant to run. **Which labels in
older rows were wrong:**

- `context_counter: "approx_chars3: scripted plumbing only"` on the live rows written before ContextBench's own system prompt came in: they were counted with Qwen's
  tokenizer (point 4 of "The system prompt: ContextBench's own").
- `interface: "run_code+fence+disk"`, written for every context-mode row from the mode alone. `needle_retention`'s instruction and
  `sudoku_sketchpad`'s carry no disk sentence, so those rows were `run_code+fence`. It is now read off the first messages sent
  (the disk sentence is looked for in them).
- `thinking: "off"`, a constant on every row. On a vLLM row it described `Qwen3-4B-Instruct-2507`, which has no thinking switch
  at all, and nothing was turned off; on a llama.cpp row it was true because the request set the switch, but was not read
  from it. It is now read from the kwargs, and is `null` for a stub.
- `model` and `revision`, constants in `score.py` that the launcher did not read; it had its own copy of the revision. Both now
  come from the folder the server was given.
- `engine: "vllm"` with `engine_image: null` and no version: the row did not say which vLLM ran (0.11.0 was in the launcher
  only). `kv_type` was null on vLLM rows and is `auto`.
- `system_prompt: "contextbench"`, a constant on every row; now the name when the message sent is ContextBench's own
  and `sha256:…` of the text when it is not.
- A llama.cpp row's `context_counter` read `llama.cpp server's own template and tokenizer`, with no build; it now names the build
  read from `/props`.

No card files (`gpu-*.xml`, the `nvidia-smi` readings) exist at this head, so none is changed.

**The card lock and the port.** The launcher holds `/tmp/trn-5090.lock` on file descriptor 9 for the length of a job. Every
child inherited it, so a server process that outlived the launcher (a container's can) kept the lock after a finished
launch. Every process the launcher starts now has fd 9 closed (`run`, and `9>&-` on the `docker run` line); the lock is held by the
launcher's own shell alone. Proved with a stand-in `docker run` that leaves a `sleep 600` child behind it: the launch finishes, the child
is still running, and a non-blocking `flock` on the lock file succeeds, as does the next launch
(`test_a_finished_launch_releases_the_lock…`; with the `9>&-` removed from a copy, it fails). The port check asked "can I bind
it?", which a connection in TIME_WAIT answers no for up to a minute after the last run: docker's proxy leaves them at the port, so a
second launch straight after a first was refused with "Address already in use" though nothing listened. It now asks
"is anything listening?" by connecting, and a listener refuses with `Something already listens at the server port; refusing to start`. Proved with a
stand-in that leaves a server-closed connection in TIME_WAIT at the port, checked to refuse a plain bind, and two launches back to back on it
(`test_a_port_with_only_time_wait_leftovers_is_free…`); with the old bind in a copy of the script, it fails.

**How to run it.** Run it from the repository folder, with the model's root named:

```sh
export HALO_MODEL_ROOT=MODELS-FOLDER      # holds Qwen/Qwen3.5-4B/851bf6e8…/
./run-base-5090.sh --install INSTALLED-FOLDER [--mode baseline|context] [--wording FILE] [--adapter LORA-FOLDER]
    [--gguf MODEL-FILE-OR-FIRST-SHARD [--n-cpu-moe LAYERS]] [--split development|held_out|train] [--only FAMILY:SEED]
    [--seed S [--per-family N]]
    [--temperature T] [--sample-seed S] [--url https://HOST[:PORT]] [--thinking]
    [--url https://HOST[:PORT]/PATH --api-model ID --key NAME --cap USD [--prices IN OUT]] [NEW-OUTPUT-FOLDER]
./run-base-5090.sh --install .runs/<install> --mode context .runs/<out>   # the base, in the context interface
```

It needs Linux, a compatible NVIDIA driver and the NVIDIA container runtime, Docker with the image already on the machine
(`docker image ls` shows the digest), `nvidia-smi`, `flock`, `realpath -m`, Python, and `bwrap` for context mode. Without `--url` it
uses no network, account or token ("Scoring against a URL" and "A provider's model, rows from its episodes and the thinking
switch" are the cases that do).
The script creates `.runs/base-<UTC timestamp>/` (or the folder named) and refuses an existing folder, a held lock, a listener at
port 8000, an output folder inside the install, the model's folder or the adapter's, a model folder the container cannot serve,
and a card that is not exactly one 32 GB RTX 5090 with no compute process using 256 MiB or more (checked before setup and
again before serving; a process reporting `N/A` does not block it, and graphics-only processes, utilisation and total used
memory do not). Every process it starts gets an empty environment plus explicit paths (`HOME`, `TMPDIR`, `TIKTOKEN_CACHE_DIR`
and `HF_HOME` in the run folder, Hugging Face offline) and `HALO_MODEL_ROOT`, so the scorer loads the tokenizer from the same
folder; `fetch_contextbench.py --verify-only` runs first. Output goes to `run.log` without a log copier. It waits up to 30 minutes for the
server's health, runs the slice with `score.py --mode "$MODE" … --out OUT/score`, stops the container by name on exit
and writes `run.log`, `server.log` and `score/results.jsonl`; it does not rerun a failed server or task. If the `docker run` client
disappears before the server is ready it stops with `server exited before ready; inspect server.log; no retry`. Copy a run with `cp -a`
(a context-mode run's episode folders can hold the model's symlinks).
`--wording FILE` (context mode; see "Wording files") runs the same command with edited model-facing text; the launcher refuses a missing
or non-regular file, copies it to `OUT/wording.json`, prints its sha256, and applies it once with its own Python before the server starts.
`--install ""` and `--wording ""` are usage errors.

**What a live run must check, which the offline tests cannot.** Nothing here has served a model:

1. **The container starts** on the 5090 with the pinned image already pulled: `server.log` shows the model loaded and no refusal for
   `--language-model-only`, `--default-chat-template-kwargs` or the adapter.
2. **`run.log` says `Adapter check: {…}`** (with `--adapter`) and the container's name; `GET /v1/models` lists `halo-adapter` with the base as parent.
3. **The server's count is ours:** the first request's `/tokenize` count equals `token_count.qwen_counter(messages)` for the same messages.
   Comparing `usage.prompt_tokens` with `/tokenize` would only check the server against itself.
4. **A tool call comes back parsed:** a context-mode reply that calls `run_code` arrives as `tool_calls` (that is `qwen3_coder`), and a
   reply with no call arrives as text. A reply that holds the XML as text means the parser did not read it.
5. **5.24.1 renders `EXPECTED`** in `test_token_count.py` as 4.55.2 did.
6. **The model's folder, the adapter's and the install are unchanged** (their trees, and `adapter_model.safetensors`'s sha256 against the rows').
7. **The lock is free after the launch:** `flock -n /tmp/trn-5090.lock true` succeeds, and no `docker ps` row is left.

Shell syntax, the saved desktop reading, derived compute-threshold and card fixtures, and the existing-output refusal are checked for the
launch script, offline, against stand-ins; GPU-guard tests execute only its embedded XML validator, and the readiness test
uses a reaped local Python process. The full server lifecycle was not run.

## Scoring the judges' seeds through a served model

`score.py --seed S [--per-family N]` and the launcher score exactly the tasks `eval.py --seed S --per-family N` makes:
`score.fresh_tasks(S, N)`, with N defaulting to 1, 4N tasks per seed. They use context mode (selected automatically with
`--seed`), the same window, reserve, reply cap, prompts, counters and official graders as a split run.
`score.py --seed S --mode baseline` runs "No tool" on those same fresh tasks, with `interface: "text"`:
only ContextBench's text, no guide or code tool, the whole history retained until the input or reply reaches the budget wall.
It refuses `--wording`. No S makes a release task: the tasks' derived seeds stay above every list in `split.json`.
`--seed` refuses `--split` and `--only`; the launcher also refuses baseline mode and `--genbench`.
`--per-family` requires `--seed` and a positive integer.

With the install, model files and pinned converter already prepared offline, these commands score seed 1 under the general
recipe, greedy and thinking off. `INSTALL`, `MODEL_ROOT`, `MODEL.gguf`, `CHECKPOINT` and the output folders name local paths;
`MODEL_ROOT` holds the adapter's base config for GGUF, or the Hugging Face model's weights and tokenizer for vLLM.

```sh
HALO_MODEL_ROOT=MODEL_ROOT ./run-base-5090.sh --install INSTALL --seed 1 \
    --gguf MODEL.gguf --adapter CHECKPOINT --wording wording/general-recipe.json OUT-GGUF
HALO_MODEL_ROOT=MODEL_ROOT ./run-base-5090.sh --install INSTALL --seed 1 \
    --wording wording/general-recipe.json OUT-HF
```

Omit `--adapter` for an untrained GGUF; add it for trained Hugging Face weights served with their LoRA. Omit `--wording` for
the plain guide: `eval.py` scores both prompts, while each served command scores one. `--thinking` works as on a split
(vLLM only for local serving; llama.cpp stays thinking off). A server already up takes the same `score.py --endpoint` and
serving flags as a split. The serving engine and tool-call reader differ from the in-image eval's transformers generation
and reader. Precision is the GGUF's quantisation or vLLM's bf16 (the in-image eval also uses bf16); record those beside each measured result.

Each task and summary row says `split: "fresh"`, `eval_seed: S` and `per_family: N`; a task's existing `seed` remains its
derived task seed. `run.log` names S and N. Without `--seed`, commands and requests are unchanged.

Reuse and removal: this adds options to the existing launcher and scorer, calls `fresh_tasks` and
`score_slice(..., split="fresh", tasks=...)`, and reuses the evaluation fence. Removing the split restriction alone could
not choose the judges' tasks; no generator, fence, serving path or loop is added or replaced.
## Reproducing each row

`python3 modal_score.py` runs on a caller with an existing Modal SDK and launches Halo's vLLM companion image
`public.ecr.aws/whitecircle/halo@sha256:6494286ca18a42f7a8e76adda225d781c43dba63e2521f3fb14e62c57d8cce41`
(tag `vllm-0.32.0-1.3.1`, vLLM 0.32.0). The app clears the image's entrypoint (`ENTRYPOINT []`) because its default is vLLM, which
rejects the arguments Modal's runtime starts with; `run_container` starts the server itself. All weights and KV caches use bfloat16 (`--kv-cache-dtype auto`).
The source subset and o200k vocabulary must already be in `.contextbench/`, matching `contextbench.json`;
they are verified without downloading, before upload and again in the container. Model weights are downloaded only inside
the container at the exact Hub revision, without a token. The one package installed is bubblewrap: cells run through
`/usr/bin/bwrap`, which Halo's image lacks, and under Modal's gVisor bubblewrap is the only cell mode that works (the 11 Dec
probe: `bwrap` starts, `local`'s Landlock is refused). The image build runs Modal's `apt_install("bubblewrap")` right after
the registry image and before any local file (Modal refuses a build step after `add_local_*`). **The package version is not
pinned**: it comes from Ubuntu's archive when the layer is built, and Modal reuses that layer until the image's definition
changes. Rows record Halo's digest as `engine_image` and bubblewrap's version in `sandbox`. `--plan` prints the server and
scorer argv locally with no Modal import or network. Output folders must be new. To stage the vocabulary from an existing
launcher install without a download, copy its pinned cache file and verify the complete source subset and vocabulary:

```sh
INSTALL=PREPARED_INSTALL
VOCAB=$(python3 -S -c 'import hashlib,json; print(hashlib.sha1(json.load(open("contextbench.json"))["vocabulary"]["url"].encode()).hexdigest())')
cp "$INSTALL/tiktoken/$VOCAB" .contextbench/o200k_base.tiktoken
python3 -S -c 'import fetch_contextbench; fetch_contextbench.fetch(verify_only=True, vocabulary=True)'
```

Hub weights alone, one seed under the general recipe, on one Modal H200:

```sh
python3 modal_score.py --model Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0 \
    --seed 1 --prompts general-recipe --gpu H200 --timeout 3600 --out .runs/base-27b
```

These commands score each untrained model on seeds 1, 2 and 3 in all three conditions, thinking off.
`--no-tool` adds "No tool" once per seed on the base server, labelled `base/no-tool`: only ContextBench's text,
no guide or code tool, with the whole history retained until the input or reply reaches the budget wall.
It has no adapter or prompt variants. Each command uses one Modal container and one server, shared by every row's independent
`score.py --seed S --per-family N` process (`N` defaults to 1). All processes start before any are awaited.

```sh
python3 modal_score.py --model Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0 \
    --seed 1 2 3 --prompts plain-guide general-recipe --no-tool \
    --gpu H200 --timeout 7200 --out .runs/rows-27b
python3 modal_score.py --model Qwen/Qwen4-35B-A3B@c93e56b88723044caa5fb44d752795e41f7a0cc8 \
    --seed 1 2 3 --prompts plain-guide general-recipe --no-tool \
    --gpu H200 --timeout 7200 --out .runs/rows-35b
python3 modal_score.py --model Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
    --seed 1 2 3 --prompts plain-guide general-recipe --no-tool \
    --gpu H200 --timeout 7200 --out .runs/rows-4b
```

For each trained 4B variant, `CHECKPOINT` is its local PEFT folder. Select only that arm to score the two tool conditions:

```sh
python3 modal_score.py --model Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
    --adapter variant=CHECKPOINT --arms variant --seed 1 2 3 --prompts plain-guide general-recipe \
    --gpu H200 --timeout 7200 --out .runs/variant-4b
```

For an individual tool row, select one prompt and seed and omit `--no-tool`; give it a new `--out`.
The entry's official command is below. `--thinking` remains available for untrained appendix measurements.

`--max-num-seqs` defaults to each container's scorer count, including no-tool rows: 9 for each untrained command, 6 for a variant.
The Modal app requests 16 CPUs, 32 GiB RAM, 512 GiB ephemeral disk and GPU memory share 0.90;
512 GiB is Modal's minimum disk request, and it covers the 35B's base plus merged weights (about 140 GB) and HF cache with margin.
`--gpu-memory-utilization` and `--max-num-seqs` can override capacity.
`vllm_settings.py` keeps Modal's CUDA graphs on and `--max-num-batched-tokens 16384` beside the shell launcher's unchanged
eager/2,048-token values. Add `--enforce-eager` if graph capture fails; the default stays graphs on.
These change speed, not the evaluation settings: each scorer explicitly receives window 32,768,
temperature 0 and sampling seed 0, with no Modal option to change them. Reserves, graders and prompt files are `eval.py`'s.
Batched greedy decoding is not bit-identical across batch compositions, so a one-row rerun repeats tasks and settings,
not necessarily every reply. H200 is the starting allocation for the large models; B200 offers more room. Confirm headroom
from the server log's maximum-concurrency line. For example, the 27B has about 55.6 GB of bf16 weights and roughly 2 GiB
of full-window attention KV per stream, plus recurrent state and runtime overhead. These are capacity estimates, not throughput measurements.

Each named LoRA is served under its arm name; `adapter.read` validates its base and files, then `adapter.applies` compares
that name with the base before any episode. If image inspection or that check shows unsupported LoRA for an architecture,
explicitly add `--merge-adapters`: each arm runs its own server and container using the committed `merge_lora.py`, the
entry measurement's exact merge (sha256 `541fb1c6e7ef3c6574b729b845e45aa91b98378fdc7b1e9cdd19fafb3aba0d03`). It maps the text-only
adapter keys onto the base's text weights, computes `W + (alpha/r) B@A` in float32 and rounds once to the base dtype.
It works shard by shard with torch and safetensors, with no PEFT, transformers model-class or accelerate dependency for merging.
Any unmapped key, shape mismatch or unchanged adapted weight stops before serving. For the 35B, a key absent from its own
text weights is refused by name; there is no additional architecture mapping.

For the 4B entry the two merged shards are the measured ones, `c37f6cd1…` and `819bf356…`, and all 248 of 248 adapted weights
must change. This command checks their full sha256s before starting the server:

```sh
python3 modal_score.py --model Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
    --adapter entry=ENTRY --arms entry --merge-adapters \
    --expect-merged-shards entry=c37f6cd1b42489bd6034bb1668dbda546ebe07b9a08d0b80d4170061c2cf7ea6,819bf3561dddabda326df909e547a4e9c604752203ec90301d18bc17ab76bebf \
    --seed 1 2 3 --prompts plain-guide general-recipe --gpu H200 --timeout 7200 --out .runs/merged-entry
```

Every task and summary row records the server's vLLM version, the image digest, bfloat16, allocated `gpu_type`, arm,
adapter weight sha256 and application check (or merge record), and effective thinking kwargs. `gpu_type` is read from
`nvidia-smi --query-gpu=name` inside the container. `server_argv_sha256` hashes the exact server argv as compact UTF-8 JSON;
`cuda_graphs`, `max_num_batched_tokens`, `max_num_seqs` and `gpu_memory_utilization` record its throughput settings;
`ephemeral_disk_mib` records the requested disk (524,288 MiB).
Merged rows also carry `merged_shards` (names and sha256s), `changed_weights` and `adapted_weights`, and their `adapter_check`
names the merge script and its sha256. Qwen's chat template keeps
reasoning inside a tool loop until a new user message; no reasoning-dropping experiment is added. A scorer failure is
reported after its peers finish. At the timeout, only the processes this invocation started are stopped.
For each `ARM/PROMPT/seed-S/thinking-MODE/`, only `results.jsonl`, the concatenated episodes' `transitions.jsonl` (unfinished traces included)
and `run.log` return; a server log also returns. A row that never started writes nothing. No episode directory, instance
or gold file is copied back. Cell probes live beside the scorer output, outside what `score_slice` creates and what returns.

The entry's in-image judges' route remains `eval.py`, in Halo's training image (`hopper-1.3.1`), bfloat16, with both prompts:

```sh
python3 merge_lora.py check BASE ENTRY
python3 merge_lora.py merge BASE ENTRY MERGED_WEIGHTS
python3 eval.py --model MERGED_WEIGHTS --seed 1 --per-family 1 --out /tmp/entry-eval-1
```

`BASE` is the pinned base folder and `ENTRY` the adapter folder; the committed merge creates the full model folder
`MERGED_WEIGHTS` used by the entry's measurement. `eval.py` also accepts a pinned Hub model id (`REPO@REVISION`),
and does not take a LoRA folder. The Modal measurements differ in engine (vLLM serving versus in-process transformers) and tool-call reader
(the image's `qwen3_coder` parser versus `transformers_model.tool_calls`, its local reader). Report the serving location,
GPU, engine and precision beside every measured row; a command does not establish a measured equivalence.
On the llama.cpp route the chat-template render also differs, and its server's tokenizer counts the window, whereas the
vLLM and in-image routes use the served model's local transformers tokenizer and template for the context budget.

Reuse and removal: extracted the shell's serving flags and recorded settings into `vllm_settings.py` and removed their
inline definitions. Both launchers use them; row composition adds no episode driver or grader. Removal alone could not
supply Modal orchestration. The second PEFT merge was removed; both Modal serving and in-image evaluation reuse the entry's committed merge.
Fresh no-tool rows remove baseline's seed restriction and reuse its scorer and Modal's row loop; no parallel scorer is added.

## One command for the entry: `eval.py`

The competition's reproduce command runs from a clean checkout on Halo's public image (Halo 1.3.0: Python 3.12.3, torch 2.11.0+cu130,
transformers 5.24.1, peft 0.22.0, flash_attn; no vLLM, llama.cpp, tiktoken or Docker), on one node, and it installs nothing, needs no
token, uploads nothing, downloads only public models and data, calls a script through an interpreter and writes outside the
repository. `eval.py` is that one command: it scores one model on fresh tasks under two prompts, the plain guide and the general
recipe, and prints its score under each, the plain guide's first.

```sh
python3 eval.py --model Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --seed 1 --out /tmp/eval-1
python3 eval.py --model REPO --seed 1 --per-family 4 --out /tmp/eval-1-trained   # a trained model by its own id (the latest revision, which the output names)
```

| flag | meaning |
| --- | --- |
| `--model REPO[@REVISION]` | The Hub id and the revision to load. A folder of the model's files works as well, with no revision: how the offline checks below load the base. |
| `--seed S` | Any integer: the judges' choice, a release seed or a listed one included. Each task's own seed is made from it ("Fresh seeds"). |
| `--per-family N` | Tasks of each family, default 1: 4N episodes. |
| `--out DIR` | A new folder, outside this one: `episodes/` (what `score.py --out` writes: one folder per episode and `results.jsonl`), `cells/` and `eval.json`. |
| `--cells auto\|bwrap\|local` | How a cell is confined ("Cells where the host allows no namespace"); `auto` takes the first of the two that starts. |
| `--stub` | In place of `--model`: the scripted reply and the character estimate, for the plumbing. |
| `--thinking` | The chat template's thinking on, under both prompts, with the reply cap and reserve `halo.THINKING_RESERVE`. Off by default, and off is the headline. |

There is no flag for the window or the decoding: the window is `halo.WINDOW` (32,768), the reply cap `halo.RESERVE`, decoding greedy,
thinking off, as the launcher's defaults. With `--thinking` (the launcher's switch) both prompts run with the template's thinking on
and `eval.json` and each line say `thinking` `on`; they say nothing of it otherwise, and a thinking-off run's output is the one it was.
The two modes are two invocations, each scored against its own base.

**Two prompts.** The command scores the same tasks twice, under each prompt in `eval.PROMPTS`, the plain guide first. **`plain-guide`** is the
text of "The text the model sees" as it is sent when no wording file is given (what `score.py` and the launcher send by default); it is the
headline. **`general-recipe`** is that text with the general recipe's one edit, `wording/general-recipe.json` ("Wording files"): the
file is committed, so the second prompt is the same text on every run. One model is loaded, once, and serves both: the second prompt
reuses the model, its tokenizer and its counter, and both use the same tasks, the seeds `fresh_tasks` derives from `--seed`, and the
same `--per-family`. Only the text the model reads differs, so the two scores are like for like. The command takes no wording file of
its own: the second prompt is the recipe, and a wording of your own goes through `score.py --wording` or the launcher.
The recipe file is read and checked before any episode, so a bad one is refused up front. A model's run is twice the episodes of the
one-prompt command it was before.

**What it prints and writes.** Standard output is one line for each prompt, the plain guide's first, as it is scored (the first appears
when its episodes are done): `prompt=plain-guide reward=0.1250 kv_store=… log_triage=… needle_retention=… sudoku_sketchpad=…
episodes=4 model=Qwen/Qwen3.5-4B revision=851bf6e8… seed=1 window=32768`, then the same for `prompt=general-recipe`. Each line
is the prompt, the ContextBench reward (0 to 1, the mean over the seed's episodes) and each family's mean over its
`--per-family` tasks. Progress, the per-episode lines and the pin check go to standard error.
`OUT/eval.json` is written after each prompt, so a failure in the second leaves the headline's. It has `metric`, `model`, `revision`, `seed`, `window` (and `thinking`, when on), `per_family`, the cell mode that ran (`cells`), the budget counter
(`budget_counter`), and `results`: an object with a key for each prompt, in that order, `plain-guide` then `general-recipe`, each
holding `reward`, `families`, `episodes`, `wording_sha256` (the sha256 of the wording file's bytes; `null` for the plain guide) and `rows`:
each episode's row, as `score.py` writes it, with its own `wording` and `wording_sha256`. `OUT/episodes/plain-guide/` and
`OUT/episodes/general-recipe/` each hold what `score.py --out` writes. A trained model
named with no revision is run at what the Hub resolves it to, and `revision` says which.

**What it runs.** The one episode loop: `eval.py` calls `score.score_slice` once for each prompt, which calls `run_episode` for each task, and that runs `halo.Agent`, the
`Environment`, ContextBench's runner and its graders, in context mode, unchanged; `score_slice` takes `tasks=` (a list of tasks) where it
took only a split's. Before each prompt `eval.py` applies its wording with `context_env.use_wording`, the function behind `--wording`, and when it
ends it puts today's text back, so a caller in the same process reads the plain guide. The first request of each prompt, under each family, is token for token the one
`eval.py` sent at the head before two prompts, once with no wording and once with `--wording` the general recipe's file
(`FIRST_REQUESTS` in `test_eval.py`; the token ids with the real tokenizer in `test_token_count.py`). The model is `transformers_model.TransformersModel`, the counter the model's own tokenizer
(`token_count.qwen_counter(tokenizer, label)`), and the rows say `engine: transformers` with its version and `bfloat16`.
When `.contextbench/` is absent, or has a file missing, `fetch_contextbench.fetch()` downloads the public files (no token) and checks every
file against its pin before anything is imported from them; an existing file is only checked. A model's run takes one more, the o200k
vocabulary ("The budget counter"). `HF_HUB_DISABLE_IMPLICIT_TOKEN`,
`HF_HUB_DISABLE_TELEMETRY` and `DO_NOT_TRACK` are set, so no token or report leaves with a download, and `sys.dont_write_bytecode`
keeps `__pycache__` out of this folder.

**Fresh seeds.** `--seed S` is any integer, because the judges choose it: 42 to 49 and every seed `split.json` lists included. No task is at S
itself. `--per-family N` (default 1) makes N tasks of each of the four training families, at `score.PARAMETERS`' sizes (72, 100 and 32
stream operations and 30 sudoku moves), in `split.json`'s order: **4N episodes per seed and prompt**, 4 by default.
`score.fresh_tasks(S, N)` gives each task its own seed from a hash of (S, family, index), at least `score.FRESH` (2^20) and below 2^31.
Every seed any list of `split.json` holds (the release seeds 42–49, the training seeds 1000–1007, the held-out 2000–2003, the development
3000–3031) is below `FRESH`, which a test checks, so no S makes a release seed or one of those, and the same S gives the same instances
every time (a test hashes them). `score.admitted(family, seed, evaluation=True)` says `fresh` for a seed from `FRESH` up in each of the
four families, and only to a caller that is evaluating: `sft_rows.py` and every caller that builds training rows pass no `evaluation`, so a
fresh seed, `sudoku_sketchpad`'s included, is refused them as before, and an unlisted seed below `FRESH` is refused everyone. The seeds
sudoku trains on, 1000–1007, are the training seeds the other families have, below `FRESH` and in that test's list. If
`split.json` ever lists a seed at or above `FRESH`, the test fails and `FRESH` moves up with them. The one list stays
`split.json`: `fresh_tasks` reads it for the families, and the instances are made at run time by the pinned generators, so no instance, answer
or held-out gold is in the repository (the episodes, gold included, are under `--out`). `eval.py` checks its options before it fetches
anything or makes a folder.

**Serving: in this process, not `transformers serve`.** Two routes were weighed.
(a) `transformers serve` as a local server, scored through `LocalModel`'s HTTP client. Read in the image (not run): its chat endpoint
refuses `parallel_tool_calls` (and `tool_choice`, `logprobs` and others) with an error, and `LocalModel` sends `parallel_tool_calls: false`
with every tool request; it has no `/tokenize`, which `LocalModel.count` calls, and no `/version` or `max_model_len` for `read_server`;
a tool call reaches the client through its own response parser, not `qwen3_coder`'s; and it is a second process to start, wait for and
stop, on a port, whose version differs between the 1.3.0 and 1.3.1 images (5.24.1 and 5.26.0). (`LocalModel` itself refuses no server: the
check for vLLM 0.35.0 is `score.py`'s, for a server at an https URL.) Taking (a) would need a `transformers` engine in `LocalModel` with a
local count, the payload cut to what the server takes, and a reader of the tool call: the work of (b), and a process besides.
(b) **taken**: `TransformersModel` is a `LocalModel` whose `fetch`, the one seam its HTTP goes through, answers `/tokenize` and
`/v1/chat/completions` from this process. So the request (`messages`, the tool, `parallel_tool_calls: false`, the reply cap `min(RESERVE,
window − prompt)`), its checks, its usage counts, `thinking_replies` and the reading of a tool-call reply (`one_call`, `arguments_json`,
`reply_cap`) are `LocalModel.__call__`'s, the one path of the vLLM and llama.cpp runs; there is no second client. What `transformers_model.py` adds is what vLLM does between
request and model:

- **The prompt.** `apply_chat_template(template_form(messages), tools=…, tokenize=False, add_generation_prompt=True,
  enable_thinking=False)`, then the tokenizer with no special token added: the steps of the stand-in for vLLM's `/tokenize`
  (`vllm_tokenize` in `test_token_count.py`), with the tool-call arguments as mappings, as the server parses them. That the first request
  of every one of the four families is the same token for token on both routes, on the real tokenizer, is
  `test_the_first_request_of_every_family_is_the_same_tokens_on_both_routes` (run it with the install's Python, as the other tests there). The
  system prompt, the reminder, the guide, the tool, the frames and the notices are `context_env.TEXT`'s, untouched, and the host path's bytes are as they were.
- **The reply.** Greedy (`do_sample=False`), at most the request's `max_tokens` new tokens, stopped at the tokenizer's end-of-turn id
  (`<|im_end|>`) and at the model config's own end of text (`<|endoftext|>`, 248044), in bfloat16 on the GPU if there is one; decoded
  without special tokens and with no cleanup, as vLLM's detokenizer does. `finish_reason` is `length` if the cap ended the reply, calls or
  not, else `tool_calls` if a call was read, else `stop`. A request with a temperature above 0 or a seed is refused, as this route is
  greedy only. There is no prefix cache, so every request prefills its whole context: slower than vLLM, and no difference in what the model
  reads. (That vLLM stops at both ids is from how it behaves, with no copy of its source here: a first GPU run settles it.)
- **Tool calls.** `tool_calls(text, tools)` reads Qwen3.5's XML (`<tool_call><function=NAME><parameter=NAME>…`) as vLLM's `qwen3_coder`
  reads a finished reply: the text before the first call is the reply's text; one newline comes off each end of a value; `null` is None; a value
  is a number where the tool's schema says an integer and the text reads as one, else a string; a call still open at the end of the text
  (a reply cut at the cap) is a call, but a parameter still open there is left out; a name with no `>` leaves the whole reply as text. The
  host's recorded runs of the 4B show what vLLM 0.35 handed over for a call cut inside its first parameter: `arguments: {}` and
  `finish_reason: length`, and the Environment told the model the call was cut off. That is what this route gives too, and the evidence
  covers a cut inside the first parameter only (no reply's raw text was recorded); a cut after a first closed parameter is read by the
  same rule, with nothing to check it against. **The rest of this reading is written from how that parser behaves, with no copy of vLLM's
  source here to compare it with**: a first GPU run should show `<tool_call>` in no reply's text. A closed python fence in a reply is read
  by `Environment.step`, the one place for both routes.

**Cells.** `--cells auto` runs cells under bubblewrap where the host allows namespaces, and otherwise confined by Landlock (see "Cells where
the host allows no namespace" under "Context environment", with what each keeps and lacks beside Halo's `local` sandbox backend). The mode
is settled once, before the model loads, and the output names it.

**The budget counter.** ContextBench counts a snapshot's tokens with tiktoken's `o200k_base`, and with a `len // 3` character estimate
(`approx_chars3`) where it cannot import tiktoken. The estimate runs from about 0.6 to 1.5 times the o200k count of the same context, so it
can end an episode a step before the exact count would (the runner's wall is 30,720). The image has no tiktoken and nothing may be
installed, so a model's run builds the o200k count itself, with no install: `fetch_contextbench.fetch(vocabulary=True)` downloads the
public `o200k_base.tiktoken` file with no token and checks its sha256 against the pin in `contextbench.json`, as it checks ContextBench's
files; `token_count.o200k` builds tiktoken's split pattern and ranks as a `tokenizers` BPE (about two seconds); and `eval.use_o200k()` hands
that encoder to ContextBench's counter (`contextbench.tokens`), so `encoder_name()` reads `tiktoken:o200k_base`, the graders recount with it and report
`tokens_verified` 1, and `eval.json`'s `budget_counter` and each row's `tokens.context_method` say so. It counts what tiktoken counts: on 1,135
recorded snapshots of the host's runs of the 4B, here (tokenizers 0.21.1, with tiktoken 0.12.0 beside it) and in Halo's image (tokenizers
0.23.1, no tiktoken), it equals the recorded o200k count in every one, and here every piece equals tiktoken's too; a test pins ten counts and compares
with tiktoken where it is installed. **The pin is one**: `contextbench.json`'s `vocabulary` (URL and sha256) is read by the fetcher and by the
launcher, which takes tiktoken's cache name for the URL from it where it had a copy of that name. The vocabulary is fetched only for a model's run: `--stub`
keeps the estimate and says so, as the offline tests do. The model's own count, the Environment's refusal at the window, is the Qwen tokenizer's on both routes.

**Adapters.** `eval.py` takes full weights, made by the committed `merge_lora.py` command in "Reproducing each row".
The measurement's merge maps the text-only names onto the multimodal base's own text weights and stops on any unmapped
key or unchanged adapted weight. PEFT's automatic loading on the multimodal class can leave a text-only adapter's weights
unapplied; it is not a second merge path here.

**Checking it in the image without a GPU.** Everything but the speed of the model can be seen on a CPU, in a container with the image's own
defaults: `docker run --name NAME --network none --cpus 16 --memory 48g`, no `--gpus` and no added capability, this folder (a copy of it) and the
model folder mounted read-only, a `--tmpfs` for `--out`, and `HF_HUB_OFFLINE=1`, `PYTHONDONTWRITEBYTECODE=1`. There the stub run
(`python3 eval.py --stub --seed S --per-family 2 --cells local --out /out/s`) completes with cells in the no-namespace mode, the o200k count
equals the recorded one (`python3 -I` on `token_count.o200k` and a folder of snapshots), and the base model loads and answers on the CPU. One thing differs: the image's `fla` and `causal_conv1d` kernels are CUDA's, and transformers picks them on import
even where there is no GPU, so a model on a CPU needs them hidden (`sys.modules['fla'] = None` and the same for `causal_conv1d` before the model loads) so that
transformers takes its torch path. `eval.py` does not do this: on a GPU the kernels are what the model uses, and a run on a GPU with them is
the one this README has not seen.

**Removal considered:** `transformers serve` and the HTTP between it and `LocalModel` for the image (route (a) above) were not added, so the image route has
no process to start and stop and no second client; and bubblewrap was not replaced by Landlock for the host, where it also gives a private
network, process table and `/tmp`, and where the earlier runs used it. Nothing the change makes obsolete was left: `CodeRunner`'s three
worker-file names are `WORKER_FILES` now, one list for the binds and the rules; the launcher's own copy of the vocabulary's cache name
is derived from the one pin; and `model_folder` has no stand-in parameters, as `--model` takes a folder.

## Reuse and removal

Reasoning effort reuses `ApiModel.post` for every chat request and the existing `condition` for task and summary records.
No client, row writer or model-specific path is added. Removal considered: deleting code cannot make the provider receive the
missing reasoning request; the existing path needs one field. No replaced mechanism is left behind.

Deleted the local turn driver and its recorder setup in favor of the pinned
official `runner.run`.
The model, stub and ideal KV policy share that path. ContextBench owns instance
writing, protocol, snapshots and grading; `halo.Agent` owns model calls and
the server owns model tokenization. `kv_check.py` supplies only its ideal policy
and a small reference command. No runner fork, monkeypatch, training-framework integration
or code from another system was added.

Removed automatic folding, its notes path and its bookkeeping: baseline retains history and uses the same
`ContextOverflow` scoring as context mode. SFT rows use `Environment.step` and need no fold.
The model's tool text is in `context_env.TEXT`.

The ideal policies add no episode loop, grader or recorder. They are plain
callables for `run_episode`, and the rows come from the `transitions.jsonl` it
already writes. `KVStore` supplies the KV policy's patterns, table and answer
format. Considered removing `KVStore` for the harness policy and rejected: it
answers from a table held outside the context, so a row from it would teach a
model to recall values that are not in its messages. Considered removing
`ContextStub`; it stays as the model-free plumbing control whose cell works for
every family and claims nothing.

The sandbox caps add no second mechanism: `DISK_LIMIT` is one constant for the tmpfs and the
folder check, and the folder check is the only walk of the episode folder. Removal considered:
the per-file `RLIMIT_FSIZE` against the new caps. It stays, because the folder check runs only
after a step and the limit stops one huge write inside it. The `--worker` argument that nothing
read is gone, replaced by the by-hand guard; the snapshot-folder load replaces the by-id load,
one path for transformers 4.57.x and 5.x. `cp -a` is the one documented copy; a copy helper of ours
would be a second path, and it fails on a cell's FIFO or socket where `cp -a` does not.

The launcher has one path: `run-base-5090.sh` takes `--install` (required), and the install, offline and score-mode choices
are each one `if` or one variable in the script. The fresh-install path (and its `uv tool install`, the `UV_*` variables, the
`bin/vllm` link and the vLLM version assertion) was removed with the Qwen3-4B pin: nothing but a run of the old install
could still use it, and a launcher that can download a package is a path the offline checks cannot cover. What the install is now
(the Python that scores and tiktoken's vocabulary) is a folder that an install made earlier already is. Considered a second offline variable
(`TRANSFORMERS_OFFLINE`) for the scorer; transformers 4.55.2 reads only `HF_HUB_OFFLINE`, so there is one (the container gets both,
being a newer stack). The tests add no helper script: the stand-ins are a few lines each, written by the test, and the stand-in
server is a string in `test_launcher.py`.

The overflow rule adds no second result path: the catch is one `except` in `run_episode`, and the row
comes from the code that builds every row. `halo.Agent` is unchanged and still raises, which its
unweakened test requires. Removal considered: drop the new `end_at_wall` and let the runner reach its own
wall. Not practical; "A context overflow" above says why. What it replaces is the
crash: a ContextBench-valid score, not a second scorer. Two small removals came with it: the lazy
`context_env` imports in `score.py` are plain imports now, and the stream's rendered operations are built
once, for the overflow's operation count and for `streamed_tokens`.

The wording file adds one function, `context_env.apply_edits`, and every reader of the model's text reads
`context_env.TEXT`: there is no per-reader hook and no second path. The sandbox's worker calls the same function, with the
edits on the pipe it already has, not through a new file or bind. The launcher's change is two `if`s and a copy; its pre-server
check calls `use_wording`, the function `score.py` calls. `TEXT` is what lets "exactly once" mean once in what the model sees.

Sampling adds a temperature and a seed to `LocalModel`'s one payload, two keywords to `run_episode` and
`score_slice`, two flags to `score.py`, and one `${VAR:+…}` each to the launcher: no second request builder and no
second row writer. Removal considered: read the settings off the model object, so the rows and the launcher need no
flags of their own. Not practical: a stub model has none, and a stub run should say what was asked; the rows
record the command's settings. `score.py`'s `__main__` body became `main(argv=None)`, so a test can run the command
against a stand-in transport without a subprocess.

The SDK's messages are one more group in the one `TEXT` table, read through one function, `say`; `ContextError`
takes a name and looks it up. `DryRun`'s and `Receipt`'s reprs are templates now (today's text is what the
dataclass would print). One mechanism went with it: `Context.write` once told a pin
warning from the loss warning by its first words (`startswith("Unpin", "Pin budget")`), so an edit to those words
would have switched the refusal off; it is a flag now. `apply_edits`' `not edit["find"]` clause is gone: an empty
`find` matches everywhere (its count is the length plus one in every string), so the match count refuses it.

Code in a reply adds no second executor. A fence reaches `Environment.run_code`, which is the body of `step`'s
native-call branch moved into a method, so a fence and a native call share the worker, its limits, its result text and
`step`'s one `check_window`; `halo.Agent`'s loop got shorter (`step(reply)["output"] is None` replaces the
`isinstance(reply, str)` test, and one test serves both kinds of reply). Calls that cannot run now use the same
call/result append as cells; `BadCall`, its score handler, and the early-ending reason parameter are gone.
`end_early` serves only the budget wall. The eight-round bound remains, including rejected attempts, so a model
that always writes code or repeats a bad call cannot loop forever within a turn.

Reuse and removal for call recovery and the output cap: reuse `Environment.run_code`, `tool_call`, `TEXT`, the existing
counters and `render_output`'s head/tail cut. Remove the fatal bad-call mechanism; add no executor, renderer, or counter path.
Removal considered: removing `BadCall` and its handler works once errors flow through the ordinary tool result;
removing the output renderer would lose stream labels, tracebacks and the byte-counted cut notice, so it stays.

The summary counts add no second builder: the four fields are in the one dict `score_slice` writes for every family and
for overall, from the task rows it already holds. `LocalModel`'s counting is the same four lines moved up, to before the
reply is read, so there is still one counting path and the bad call needs no case of its own. The SFT guard is one `if`
on two fields the transition already has. Removal considered: no new summary fields, leaving a reader to count the task
rows. Not practical: no report script exists here, so each reader would re-count by hand and quote a mean without its N.
Also considered: build the SFT reply from `action` instead of reading it by position, which would drop the `[-2]`/`[-1]`
guess. Not done: it would write the assistant message's shape a second time, beside the one the context stores.

The adapter adds no second launcher or request builder: `--adapter` is one `${ADAPTER:+…}` on the server line and one on the
score line, one check before the output folder is made, and one `model` name in the one `LocalModel`; the rows take
two fields through the one keyword `adapter`, as sampling took two. The check is one small module, `adapter.py`, because
the launcher and `score.py` both read the folder and the launcher cannot import `score.py` before it has made anything.
Removal considered: no launcher check, leaving the refusals to vLLM. Not practical: vLLM checks the rank only at load
after the minutes of start-up, and never checks which base the adapter was trained on.

The adapter's guards were each changed in a copy and a test failed, 35 changes: each of the three flags and the
adapter's name in `--lora-modules`, the score's `--adapter`, the output-folder guard, each refusal and its edge (rank
64 and 65, a rank that is `true` or 0, the revision as a prefix or inside the path, an `=` alone), `adapter.py`'s
exit status, the request's model name, the fields on a task row and on a summary row, and the usage error; none survived.

The llama.cpp adapter route adds no second launcher, request builder, check or row writer. With `--gguf`, `--adapter` is one
`${LORA:+…}` mount and one flag on the one server line, one conversion line, one argument on the check's line and one flag on the
score line; `adapter.read` takes the engine, `adapter.applies` picks the two sides of its one comparison by it, and the rows take one
more field through the one keyword `adapter`. It replaces the refusal of `--adapter` with `--gguf`, in the launcher and in `score.py`,
which is deleted. `gguf_files.metadata` reads the tensor list it used to skip. Removal considered: no tensor check, leaving it to
llama.cpp's load, which refuses a tensor the base lacks or holds in another shape. Not enough: a target the converter drops never
reaches the load, and the adapter would be served in part with no error. Also considered: one fetcher for ContextBench and the
converter. Not done: ContextBench's files come one by one from raw URLs and the converter's 147 from one tarball, so a shared fetcher
would carry both ways; `fetch_converter.py` is 58 lines in `fetch_contextbench.py`'s shape. And considered: merging the LoRA into a new
base GGUF. Not done: it needs the base's full weights and a new file, which is no longer the untrained arm's base.

The fusion is one step after the converter, `adapter.fuse`, run by the same Python through the one `adapter.py`, and one argument to
`placed`; it reads the converter's own merge table and writes with its own `gguf-py`, and nothing names a model. Removal considered:
none of the route's code is made obsolete by it, and the 35B's `in_proj_*` refusal it replaces was the tensor check's, which stays.
Also considered: a patch to the converter (its `LoraTorchTensor` refuses to concatenate halves whose A differ), which would no longer
be llama.cpp's own at the pin; and the file's alpha doubled, which would double every unfused pair's scale too.

Each new guard was checked by changing it in a copy of the tree and watching a test fail: 68 changes, among them
the two flags' checks and pass-throughs, the load check (each of its four groups, its spec, conversion and
multiplicity rules, and each of the frames and the notice), the pin flag, and each place a message, a repr or the
glue is read. The seven changes that survived an earlier check of the wording tests (the tombstone, the warning, the notice's head and line,
the two edit-shape checks, and the dead clause) are among them, and none of the 68 survives.

The id errors add no second error path: they are the two entries of the one `MESSAGES` table, raised by the same two
`raise ContextError` lines, read through `say`, and edited by the same wording file and `apply_edits`; the only new
code is `View.hint` (the fields), the one-line exception in `check_wording`, and two constants. Removal considered: no code
at all, the guide listing the ids instead. Not practical: it can't name the ids in view at the moment of the error, which
is the whole variant: the repeats show the model passing labels for ids, with the listing line in front of it. The loss warning's inline "first
three, then and N more" is gone, replaced by `listed`, which the new lists call too, so the glue has one reader. Also
considered: a conditional sentence for `{match}` (a third table entry, or a format trick), or matching the id given loosely
(hyphens for spaces); both would add a mechanism for one hint, so `{match}` is the id or `(none)` and the text reads true in
both cases. The combined wording file is a copy by necessity (one `--wording`, no include), kept honest by a test, with no
generator script in the tree.

The input label adds no second rendering path and no switch. It is one entry of the one `TEXT` table, `show["input"]`, whose
today's text is `{input}`, and one function, `Context.render`, which the places that made `m.provider()` rows for the model now
call, so what a request, a count and a printed prompt show cannot differ. `Context.is_input` is `View.hint`'s inline filter
lifted out and corrected (note C), so there is one definition of an input. `check_wording`'s id-error exception became one
table, `EXTRA`, that the template uses too, and note B's check is its one added loop; the generator command in the README is now
one command for every combined file. Removal considered: no code at all, by teaching the model to print `[m.id for m in
v.messages]` first. Not practical: it costs a cell every turn of the stream, and the model's failures are on the input it is
reading. Also considered, and not done: put the label in the stored text at `deliver`, which is the shortest change. It would
put the label into every `v.original(id).text` a cell reads, the default previews and `score.end_early`'s count of delivered
ops (`m.text in ops`), which would read 0 on every early end; rendering it is what keeps the input as it came.

The llama.cpp path adds no second launcher, client, row writer or counter. `--gguf` is the one `if` that picks the arguments of the one `docker run` line, which both engines now share; the card
lock, both card checks, the readiness wait and the score line are shared. `LocalModel` has one `engine` switch, in `count` and in the chat
payload. The rows take seven fields through one keyword, `condition`, as sampling and the adapter took theirs. In context mode the
Environment's counter is `model.count` where the server is llama.cpp's, in place of the offline Qwen3-4B tokenizer, which is not the
27B's or the 35B's. `gguf_files.py` is a module for the reason `adapter.py` is: the launcher and `score.py` both read the files, and the
launcher cannot import `score.py` before it has made anything. Removal considered: serve the GGUFs through vLLM's own GGUF loader and add
nothing. Not practical, 0.11 had neither architecture (and v0.35.0's GGUF support is not something this folder has read). Also considered: read the
image, the CPU-expert count and the KV type off the server (`/props`), so the rows need no flags; it reports none of the three.
`--only` is a separate addition: the launcher had no way to run one task, and stopping it mid-slice does not work
(bash holds its trap until `score.py` exits). It filters the list the slice already loops over. The counter's label is one
attribute, as the 4B's is: `LocalModel.count.label`.

The llama.cpp path's guards were each changed in a copy of the tree and a test failed, 57 changes, none surviving: the image's digest,
the loopback bind, the read-only mount, `--pull never`, the container's name and the name `docker stop` is given, each server flag
(`--flash-attn`, `-np`, `--jinja`, `-ngl`, `--seed`, the KV type, `--n-cpu-moe`), the `--adapter` refusal in the launcher and in `score.py`,
the model check and the container's use of vLLM's branch, `--only` and its pre-check, the thinking switch in the count and in the
chat call (and its absence from vLLM's requests), the sampler neutralisation, `add_special`, the tools and `parallel_tool_calls`
in the count, the mismatch and thinking-reply counters, the Environment's counter, the row fields and the summary's, and each of
`gguf_files.py`'s refusals and its template check. Five were made twice, because the first change did not run (a syntax error, or
arguments unittest refused), which says nothing. A wrong name given to `docker stop` is caught by the launcher's tests timing out
(120 s each) with the stand-in server left running, not by an assertion.
Two more were made on the tree with the tool-call fix in it, each in a fresh `git archive` copy, and each caught: the
counter's label line deleted (`LlamaTests.test_a_llama_cpp_run_counts_with_its_server…` fails: a llama.cpp row would say "scripted
stand-in", which is untrue) and the cleanup's `kill -TERM` skipped for `--gguf` (the stand-in `docker stop` that finds no container
then leaves the launcher waiting, and `test_a_stop_that_finds_no_container_still_ends_the_docker_run_client…` fails on its 30 s timeout;
the stand-in left behind was stopped by its recorded pid).

`--no-prefill-assistant`, taken out of the launcher's server line in a copy of the tree, fails `ReuseTests.test_a_gguf_replaces_the_server_with_one_docker_run…`
(the one test that pins llama-server's arguments); the other 51 tests of `test_launcher.py` pass. Removal considered, now that both
engines render a trailing reply as a full message: the notice's row-as-request sizing and the llama branch of
`LocalModel.count`. The row-as-request calls are now replaced by shared `Context.row_tokens` subtraction;
llama-server's `/tokenize` takes text, not messages, so `/apply-template` stays the way to render them. The empty-list guard stays too: an
empty list still reaches the 27B's template's own "No messages provided." (the 35B's renders one). The two llama.cpp result files from
before the flag (two smoke runs of `needle_retention` 3022) counted a trailing reply as its text alone; only
their per-turn `continuation` counts and an overflow's `tokens` differ, and no score does.

The text change of "The text the model sees" removes more than it adds. Gone: `packet.json` and its hash, `observation_text.json`, the
packet's reader (`_extract`, `packet_literal`, `_literal` and its regex, the cache branch), the harness note, `SELF_MANAGED`, `Pair`
and the operations that served the guide's dropped half (`View.pair`, `pairs`, `__delitem__`, `span`, `restore`, `widened`, `prompt`,
`prompt_summary`, `Message.offloaded`, and `Context.write`'s restore branch), the refusal of a background call and its test, four
error messages, and the six wording files with the tests of each. Added: `TEXT`'s plain strings for the policy, the guide, the
tool and the observation templates, and one line in the stub's cell. A write that puts a summary's covered originals back by hand
is now refused as `arbitrary`, like any message the context does not hold. Removal considered and not done here: the id error's extra
fields. (The stand-ins' pointer to `original(id)` stayed in this commit and went in the next.)

The second commit of the text change removes more again. Gone: the reminder's timing advice; each stand-in's `Full content:
context_tools.self_context().read().original("ID")` and the summary suffixes' `original(…)` call (the stand-in holds the id and the
preview, and the guide says once how to read a message back); the guide's repeats ("write its difference once" beside "a cell
writes once", a third mention of `allow_loss`, "and removal" with no way to do it); the in-flight state, the rows' ages, `Summary`,
`DryRun.prompt` and the receipt's lifecycle, each after a search for its readers (see "What was dropped"). Added: `PREVIEW` (one constant, the 60
characters `offload()` keeps, read by the notice as well) and three tests. Removal considered: the `OPERATIONS` table, which the
receipt no longer reads; it stays, because the unwritten-edit note names each call from it. Kept: `--wording`, which the testbed
fence keeps.

The system-prompt change removes more than it adds. Gone: `context_env.opening()`, the `system` and `opening` entries of
`TEXT`, two of the five fixed rows, the `settled` check and its message, the ninth-round `BadCall` and its counter, the dead
`View.pending` field, the earlier opening text's hash pins in the tests and the tests of wording files whose subject no
longer loads. Added: `FIXED` (one constant, which the policies, the SFT rows and the tests read in place of five literals),
`View.written` and `Context.unwritten` (one list, one note, built from the `OPERATIONS` table), the
tool's three descriptions as three strings in the one `TEXT` table, and the counter's `label`. There is one path for a native
call's text and a fence's cell, and one for the marker (ContextBench's own four readers; no copy of them). Removal considered:
drop the context guide as well as the opening text. Kept: it is the only text that lists the SDK's calls, which `run_code`'s
description cannot (it would be longer than the guide's useful part), and the reminder section is the harness's own facts; both are
one message, so the request is four messages instead of seven. Considered and not done: a `--system-prompt` switch back to the old text (not
wanted, "no switch back"); editing the six wording files to fit the new text (they were the record of the runs that used them: a
successor is a new file; at the head of "The text the model sees" they were retired); counting a dry run as a write (it applies nothing, and the model that wants to know whether its edit
applied should be told).

The move to Qwen3.5-4B adds no second place for the model, no second render path and no second launcher. The model, its revision
and its thinking switch are three names in `token_count.py`; the scorer, the SFT writer and the launcher read them there, and a
test fails if another tracked file repeats them. Gone: the Qwen3-4B pin and its tokenizer-by-id load, the install's `uv tool
install` and vLLM 0.11 serve path with its version assertion (the install is now the Python that scores and tiktoken's
vocabulary, which an install made earlier already is), `score.py`'s own model constant, and the launcher's direct
`bin/vllm serve` (one `docker run` line serves both engines now). Added: `template_form` (the one place a tool call's arguments
become a mapping, for the template, the SFT count, the loss span and the written row), `counted` (the count of a request whose
messages the template will not take alone), `adapter.py`'s `applies`, and four small readers in `score.py` (`interface`,
`system_prompt`, `thinking`, `agreed`) that make a recorded label the value of the thing it describes. The `--gguf` path
is unchanged: the same 14 stand-in calls in the same order with the same arguments as before this change (the model's own temporary
folder aside, which differs between two runs), and an environment that differs only by the six variables the removed
install path set (`HF_HUB_CACHE`, the four `UV_*` and `VLLM_NO_USAGE_STATS`): none is added or changed. Checked by running both.
Removal considered, and not done: render the request's tool-call arguments as mappings too, so one form serves every reader.
Not practical: the server takes the OpenAI string form and parses it before it renders ("Tool-call arguments" above), so the
request keeps the string and only the offline render needs the mapping. Considered and rejected: a copy of the chat template
in the tree (the folder's is the one the server loads, so a copy could drift from it), a second launcher flag for the adapter's
check (it runs whenever there is an adapter, with no switch to forget), and counting rows from a stand-in tokenizer (a count the
server's `/tokenize` does not agree with is a wrong count; the test feeds the same rendered text to both).

The guards of this change were each changed in a copy of the tree and a test failed: 43 changes (and 3 unchanged copies that
passed, to show the copies run), of which 40 were caught the first time. The three that no test caught were the adapter's listing check in `adapter.py` (the launcher's stand-in server
always listed the adapter under the base), `score.py`'s model and revision (every test's folder was the one the constants name),
and the check that `--gguf` is given its three flags (the test passed on the later failure that there is no server, and
asserted only the exit code). Each got a test (a server that lists the adapter under no model and under another; a folder
named for another model; the usage message asserted), and the three changes were made again and caught. The changes: each
`docker run` flag and its mount mode, the pinned image, `--pull never`, the lock's descriptor closed for the server's children
and for the `docker run` client, the port check, the adapter check and its margin, the label readers, and the folder checks
(a link, a `:` or `,` in the path, the template's switch).

The text hash adds one function, `score.sent_sha256`, and one field on the rows `run_episode` already writes (the summaries take
it through `agreed`, as they take `interface`): no second row writer and no new table. What it hashes is what is already in hand,
`sent[:FIXED]` and `TOOL`, so an edit to any text of ours that a request starts with changes it without a list of parts to keep in
step. Removal considered: drop `system_prompt` and `interface` now that one hash covers what they name. Not practical: they say
which prompt and which interface in words a reader can read, and the hash says only whether two rows were sent the same. Also
considered and rejected: a hash of each part (four fields for one question) and a hash of the whole first request (it holds the
first operation, which differs by seed). The launcher's container-name substitution is one line after the branch, for both
servers, in place of the one that was before the llama server's `docker run` alone. `--shm-size 8g` is one flag. The adapter
check's refusal of a reply it cannot read is one `try` in the one place it reads one, not a case per field; `thinking_replies`
is one expression that reads what came back.

These guards were each changed in a copy of the tree and a test failed: 17 changes (and one unchanged copy that passed),
none surviving: each part of the hash (the guide and reminder rows, the tool, a baseline's two rows, the summary's join, the
task rows' field), the container name's substitution (for each server), `--shm-size` and its absence of `--ipc=host`, the
absolute model root, the adapter check's refusal (and its reach past a missing key) and its token texts, and each half of
`thinking_replies` and its guard against a reply with no content.

The URL path adds no second launcher, client, wait or score line. `--url` is one `if` that leaves out the lock, the card's reads, the
listener check and the `docker run`, and one `elif` that leaves the score the server's flags it was not given; `ENDPOINT` is the one
address the wait, the adapter check and (as `--endpoint`) the score are given, and `LocalModel` is the one client, with one added
method, `fetch`, which `post` and the wait share (the wait no longer opens its own `http.client` connection). Removal considered:
the loopback-only check in `LocalModel.__init__`. It folds into the URL check rather than sitting beside it: the one test of an
endpoint is now "https, or plain HTTP to loopback, and no user, password, path, query or fragment", where it was the second half alone,
and the launcher's `https://host[:port]` pattern is that check's stricter form, so no second grammar was written. Also considered:
read the image, the dtype and the parser off the server; it reports none of them (the same finding as for `--gguf`), so they are null.
Not done: create, pause or delete an endpoint.

Reuse and removal for row sizing and cell diagnostics: notices and receipt changes share `Context.row_tokens`;
no counter-specific row path is added. Removing request overhead from the counters themselves was considered and
rejected because whole-context requests must retain it. The offloaded text setter reuses the existing `edited` state,
and tracebacks reuse Python's source cache and formatter. Tests keep their temporary directories under `TMPDIR`
(or the platform default), leaving `.runs/` untouched. The guide, reminder, notice sentences, tool and frames keep their bytes.

Reuse and removal for `eval.py`: it adds no loop, client, grader or reader of a reply of its own. `main` fetches the pinned files, makes the
tasks (`score.fresh_tasks(S, N)`), settles the cell mode and calls `score.score_slice`, which took one parameter (`tasks`) and one split name
(`fresh`) for it; `score.admitted` has one more branch (a seed from `FRESH` up), and `fresh_tasks` is the one function that makes the seeds. `TransformersModel` is a `LocalModel`
whose one seam, `fetch`, is answered in this process, so the request, the cap, the usage checks and the reading of a reply are the code of the vLLM
and llama.cpp runs; `transformers_model.py` is only the template, the generation and the tool-call reader that a server would have done.
`CodeRunner` has one added mode beside bubblewrap, not a second runner: the worker is the same file and the same protocol, and the mode picks
its command, its environment and how `close` ends it. `token_count.qwen_counter` takes a label where it had a constant, so the base and a trained
model go through the one function, and `model_folder` is as it was: `--model` takes a folder. The exact o200k count is one more source in the fetcher's loop (a dict of
sources where it looped over the files), one function that builds the encoder where tiktoken is not installed (`token_count.o200k`) and one hook that hands it to
ContextBench's counter (`eval.use_o200k`); the launcher's runs keep tiktoken itself, and the launcher's own copy of the vocabulary's cache name is gone, derived from the
one pin. Nothing was left that the change makes obsolete; no wording file, retired path or flag for the old way was added. Removal considered
and not done: dropping tiktoken from the launcher for the same encoder (its runs are recorded with tiktoken's counts), and a subreaper to end a cell's children that left its group.

These guards were each changed in a copy of the tree and a test failed: 40 changes, none surviving (one more, dropping the end-of-turn id
before decoding, changed no output and was deleted as dead code). **The image route's prompt**: the thinking switch off, the generation prompt, tool-call
arguments as mappings (the last on a request after a tool call, which the first request of an episode does not hold). **The stops and the reply**: the config's end of text a
stop, `length` whenever the cap ended the reply, a parameter still open left out, a request with a temperature or with a seed refused. **The tool-call reader**: the
newline at each end of a value, an integer by the schema, the text before a call. **The cells**: the worker confined, the whole disk not readable, the parent's folder not writable, a
cell's children ended on close, `local` not the default and `auto` not trying it first, TCP refused, signals and abstract sockets kept inside, and (as root, so in the image) no device node in the
folder's rights. **The seeds**: `FRESH` above every release and listed seed, the family and the index in each task's seed, `fresh` only from `FRESH` up
and only to an evaluating caller, `sudoku_sketchpad` a fresh family as the others are, `admitted` saying `fresh`. **The vocabulary**: its pin checked and
a wrong one refused and left alone, fetched only when asked for (and so not by a stub run), the encoder named `o200k_base`, the split pattern's digits, a merge at its own
rank, and the launcher's cache name read from the pin. **The command**: `--out` inside the repository, `--stub` with `--model`, `--per-family` 0, the
options checked after the fetch, the settled mode not reaching the runner.

Reuse and removal for the eval's second prompt and sudoku's rows: `eval.py` calls `score.score_slice` once for each entry of `PROMPTS`, with one model
load, one counter and one task list, and `use_wording`, which `score.py --wording` already used, sets the text before each and puts it back after.
**Removed:** eval's own `--wording` (the recipe is a file the eval carries, so the option had nothing left to do); in `score.admitted`, the second
`family not in train.families` check (it repeated the first) and the held-out-families term in the first (a held-out family is now a training family, and
only its held-out seeds are held out); and the `fresh_tasks` loop over the held-out families, since the held-out family is already among the
training ones, so its fresh tasks and every derived seed are the ones the eval made before. The `held_out.families` key stays: `admitted` reads it with
the seeds to decide a pair. `--thinking`, which the API route's branch added, runs through both prompts unchanged: one argument, as it was. **Reused:** `Sudoku` is a `Policy` as the others are and overrides `act` alone; its `work` is the base's and empty, so
no sudoku row is a query call, and the writer, the live-after episodes, the thinning, the length limit and the loss-span check run it with no branch for it.
Its first turn writes the board over the newest message with nothing yet to collapse, and `FOLD` wrote inside `if ids:`, so `FOLD` is now `COLLAPSE` followed by the
write (the same bytes: the first two families' cells did not change). `Policy.__call__` looks up the newest `=== ` chunk with a default and by `str(content)`, since a
sudoku context's newest message is a board, not a chunk, and a summary's content is a list. **One choice of shape:** the sudoku cell rewrites the board in the newest message
and prints nothing, the shape the general recipe teaches, where the `kv_store` and `log_triage` cells print what they read and leave the rest to `v.original`.
The board it writes is message text, which is what the grader reads; a call's code is not.
Nothing the change makes obsolete was left: no flag, wording file or second path for the way before.

The API route, the rows from episodes and the thinking switch add no second client, loop, launcher or row writer. `ApiModel` is
`LocalModel` with its own `count` (the harness's counter), its path and a record of each request; the one new piece is `Spend`, the
cap's arithmetic. The launcher's `--url` path takes a provider as it is, the key's name in a variable where `HF_TOKEN` was written (the
check and `run_keyed` are the same lines), with the readiness wait skipped. `sft_rows.write_rows` has one writer (`write`) for the
policies' rows and the recorded ones and one reader of a reply (`reply_of`) for both, and the recorded rows read the transitions every
run already writes. The switch is one argument through the functions that already passed the template's kwargs, and one function,
`halo.reserve_for`. Removed: the row builder's refusal of a reply whose fence ran (it is read where it is), its `nonlocal` bookkeeping
of the counter's label, and the second tokenizer `play` had `run_episode` load (it now passes the counter it counts with). Removal
considered and not done: making `--key` required on every `--url` run, which would drop the `HF_TOKEN` default but change every
existing URL run's command; and dropping `--prices` for the reported cost alone, which would leave a provider that reports none with
no cap.

The second round reuses as well. Earlier reasoning leaves the context in `Environment.context()`, the one place every request, snapshot
and transition is built, by the template's own rule (the last user message, a summary included); clearing a message's
reasoning when a chunk is delivered was considered, one line fewer, and not done, since a summary a collapse puts after a reply is a
user message too. The row builder's refusal check is `run_code`'s own, moved into `context_env.refusal`; a cut reply is the
`reply_cap` `LocalModel` already set on a call, now on text too, in the same lines. The spend is written by the summary rows every run
already writes, now in a `finally`. Removed: the `-I` from the rows command and its wrapper, and the run folder from `meta.jsonl`
(its name is `score` for every launcher run, and its path names the machine).
