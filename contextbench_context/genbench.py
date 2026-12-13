"""Paired general-ability checks: GPQA Diamond and LiveCodeBench, through the existing launcher.

The run-owned dataset manifest pins data and upstream evaluator source. Only numeric results leave the data folder;
LCB owns its prompts, extraction and checking, inside the cells' bubblewrap boundary. No model is loaded here.
"""

import argparse
import contextlib
import csv
from datetime import date, datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
SEED = 1729
TEST_SECONDS = 6
MEMORY_BYTES = 1024**3
REPLY_TOKENS = 4096
GPQA = "Idavidrein/gpqa"
LCB = "livecodebench/code_generation_lite"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def revision(value):
    if not re.fullmatch("[0-9a-f]{40}", value):
        raise ValueError("A pin must be a full lowercase commit SHA")
    return value


def outside(path):
    path = Path(path).resolve()
    if path == ROOT or ROOT in path.parents:
        raise ValueError("Benchmark data and runs must be outside the repository")
    return path


def source_pin(folder, commit):
    folder = outside(folder)
    head = subprocess.check_output(["git", "-C", str(folder), "rev-parse", "HEAD"], text=True).strip()
    changed = subprocess.check_output(["git", "-C", str(folder), "status", "--porcelain", "--untracked-files=all"], text=True)
    if head != revision(commit) or changed:
        raise ValueError("LCB source must be a clean checkout at its pinned commit")
    return folder


def gpqa_prompt(row, index):
    """One independent deterministic permutation per row, so model order cannot change a question's choices."""
    choices = [row["Correct Answer"], *(row[f"Incorrect Answer {n}"] for n in (1, 2, 3))]
    order = list(range(4))
    random.Random(SEED + index).shuffle(order)
    prompt = ("Answer this multiple-choice question. Explain your reasoning step by step, then end with a single "
              "line exactly in the form Answer: X, where X is A, B, C, or D.\n\n" + row["Question"] + "\n\n"
              + "\n".join(f"{letter}. {choices[n]}" for letter, n in zip("ABCD", order)))
    return [{"role": "user", "content": prompt}], "ABCD"[order.index(0)]


def gpqa_answer(reply):
    lines = reply.strip().splitlines()
    answers = re.findall(r"^Answer: ([ABCD])$", reply.strip(), re.MULTILINE)
    return answers[0] if len(answers) == 1 and lines[-1] == f"Answer: {answers[0]}" else None


def contest_date(row):
    return datetime.fromisoformat(row["contest_date"].replace("Z", "+00:00")).date()


def problem_id(row):
    return f"{row['platform']}:{row['question_id']}"


def row_id(benchmark, index, problem):
    return f"gpqa:{index}" if benchmark == "gpqa" else problem_id(problem)


def read_ids(path, benchmarks):
    """A slice's list, refused before anything is made unless it is a nonempty JSON list of distinct ids of this data."""
    raw = Path(path).read_bytes()
    ids = json.loads(raw)
    known = {row_id(b, n, p) for b, problems in benchmarks for n, p in enumerate(problems)}
    if not (isinstance(ids, list) and ids and all(type(i) is str for i in ids) and len(set(ids)) == len(ids)
            and set(ids) <= known):
        raise ValueError("--ids must be a nonempty JSON list of distinct problem ids of the prepared data")
    return set(ids), {"sha256": hashlib.sha256(raw).hexdigest(), "count": len(ids)}


def latest(rows, release):
    unique = {}
    for row in rows:
        key = problem_id(row)
        if key in unique and unique[key] != row:
            raise ValueError("LCB contains conflicting versions of one problem")
        unique[key] = row
    selected = sorted(unique.values(), key=lambda r: (contest_date(r), problem_id(r)), reverse=True)[:300]
    if len(selected) != 300:
        raise ValueError("LCB must contain at least 300 distinct problems")
    dates = [contest_date(r) for r in selected]
    return selected, {"count": 300, "date_first": str(min(dates)), "date_last": str(max(dates)),
                      "release_date": str(release), "after_release": sum(d > release for d in dates)}


def prepare(args):
    """Only explicit preparation downloads data; all scoring and checking are offline."""
    from huggingface_hub import hf_hub_download, snapshot_download
    gpqa_revision, lcb_revision = revision(args.gpqa_revision), revision(args.lcb_revision)
    source = source_pin(args.lcb_source, args.lcb_source_revision)
    out = outside(args.out)
    out.mkdir(parents=True, exist_ok=False)
    # The Hub client handles gated access; nothing prints a credential or a response body.
    gpqa = Path(hf_hub_download(GPQA, "gpqa_diamond.csv", repo_type="dataset", revision=gpqa_revision,
                              local_dir=out / "gpqa"))
    lcb = Path(snapshot_download(LCB, repo_type="dataset", revision=lcb_revision,
                                 allow_patterns=["*.jsonl"], local_dir=out / "lcb"))
    rows = []
    for file in sorted(lcb.rglob("*.jsonl")):
        with file.open() as stream:
            rows.extend(json.loads(line) for line in stream if line.strip())
    selected, slice_info = latest(rows, date.fromisoformat(args.release_date))
    (out / "lcb.json").write_text(json.dumps(selected))
    manifest = {"gpqa_revision": gpqa_revision, "lcb_revision": lcb_revision,
                "lcb_source": str(source), "lcb_source_revision": args.lcb_source_revision,
                "files": {"gpqa/gpqa_diamond.csv": sha(gpqa), "lcb.json": sha(out / "lcb.json")},
                "slice": slice_info, "shuffle_seed": SEED, "test_seconds": TEST_SECONDS,
                "memory_bytes": MEMORY_BYTES, "reply_tokens": REPLY_TOKENS}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    load(out)
    print(json.dumps({"prepared": True, "slice": slice_info}))


def load(folder):
    folder = outside(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    for key in ("gpqa_revision", "lcb_revision", "lcb_source_revision"):
        revision(manifest[key])
    source_pin(manifest["lcb_source"], manifest["lcb_source_revision"])
    expected_files = {"gpqa/gpqa_diamond.csv", "lcb.json"}
    if set(manifest["files"]) != expected_files or any(sha(folder / f) != manifest["files"][f] for f in expected_files):
        raise ValueError("Prepared benchmark files do not match the manifest")
    settings = {"shuffle_seed": SEED, "test_seconds": TEST_SECONDS, "memory_bytes": MEMORY_BYTES,
                "reply_tokens": REPLY_TOKENS}
    if any(manifest[k] != v for k, v in settings.items()):
        raise ValueError("Prepared benchmark settings differ from this script")
    with (folder / "gpqa/gpqa_diamond.csv").open(newline="") as stream:
        gpqa = list(csv.DictReader(stream))
    if len(gpqa) != 198:
        raise ValueError("GPQA Diamond must contain exactly 198 questions")
    for n, row in enumerate(gpqa):
        gpqa_prompt(row, n)
    lcb, info = latest(json.loads((folder / "lcb.json").read_text()), date.fromisoformat(manifest["slice"]["release_date"]))
    if info != manifest["slice"]:
        raise ValueError("LCB slice differs from its manifest")
    return manifest, gpqa, lcb


def lcb_worker(request):
    """Upstream code only: its problem type decodes tests, its prompt, extractor and checker own the format."""
    if Path(__file__).resolve() != Path("/tmp/genbench.py") or Path.cwd() != Path("/tmp/episode"):
        raise ValueError("The evaluator worker runs only inside bubblewrap")
    import resource
    from types import ModuleType
    os.chdir("/tmp/lcb-source")  # Upstream opens its prompt resources relative to its source root.
    datasets, anthropic = ModuleType("datasets"), ModuleType("anthropic")
    datasets.load_dataset = None  # The dataset loaders and Claude prompt styles are unused here.
    anthropic.HUMAN_PROMPT = anthropic.AI_PROMPT = ""
    sys.modules.update(datasets=datasets, anthropic=anthropic)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
    resource.setrlimit(resource.RLIMIT_NPROC, (16, 16))
    sys.path.insert(0, "/tmp/lcb-source")
    with contextlib.redirect_stdout(io.StringIO()):
        from lcb_runner.benchmarks.code_generation import CodeGenerationProblem
        from lcb_runner.lm_styles import LMStyle
        from lcb_runner.prompts.code_generation import format_prompt_generation
        from lcb_runner.utils.extraction_utils import extract_code
        from lcb_runner.evaluation.testing_util import run_test
        os.chdir("/tmp/episode")
        problem = CodeGenerationProblem(**request["problem"])
        if request["action"] == "prompt":
            return format_prompt_generation(problem, LMStyle.OpenAIChat)
        sample = problem.get_evaluation_sample()
        tests = json.loads(sample["input_output"])
        count = len(tests["inputs"])
        if not count or count != len(tests["outputs"]):
            raise ValueError("LCB problem has no complete tests")
        code = extract_code(request["reply"], LMStyle.OpenAIChat)
        results, _ = run_test(sample, test=code, debug=False, timeout=TEST_SECONDS)
        # Upstream uses negative error codes; truthiness would mistakenly pass those.
        return {"correct": len(results) == count and all(r == True for r in results), "tests": count}


def sandbox(source, directory, request, timeout):
    from code_runner import bubblewrap
    directory.mkdir(parents=True, exist_ok=False)
    mounts = [(source, "/tmp/lcb-source"), (Path(__file__).resolve(), "/tmp/genbench.py")]
    for prefix in {Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()}:
        if prefix != Path("/usr") and Path("/usr") not in prefix.parents:
            mounts.append((prefix, prefix))
    command = bubblewrap(directory, [sys.executable, "-I", "-B", "/tmp/genbench.py", "worker"], mounts)
    # No fallback to host execution, no key, no data directory or model mounted. The namespace dies with its init.
    # An anonymous protocol file also inherits RLIMIT_FSIZE, unlike a pipe an escaping print could fill indefinitely.
    with tempfile.TemporaryFile() as output:
        try:
            done = subprocess.run(command, input=json.dumps(request), text=True, stdout=output,
                                  stderr=subprocess.DEVNULL, env={}, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"correct": False, "timeout": True, "crashed": True}
        output.seek(0)
        data = output.read(1024**2 + 1)
    try:
        if done.returncode or len(data) > 1024**2:
            raise ValueError("Invalid evaluator result")
        result = json.loads(data)
        if request["action"] == "check" and (not isinstance(result, dict) or type(result.get("correct")) is not bool):
            raise ValueError("Invalid evaluator result")
        return result
    except ValueError:
        if request["action"] == "check":
            return {"correct": False, "crashed": True}
        raise RuntimeError("LCB sandbox or upstream evaluator failed; no benchmark text retained") from None


def checker_problem(call_based=False):
    """Made-up known-answer problem, independent of benchmark data, for checking the pinned evaluator."""
    def test(n):
        return {"input": str(n), "output": str(2 * n), "testtype": "functional" if call_based else "stdin"}
    return {"question_title": "Made-up doubling", "question_content": "Read an integer and return its double.",
            "platform": "leetcode" if call_based else "atcoder", "question_id": "made-up", "contest_id": "made-up",
            "contest_date": "2025-01-01T00:00:00", "difficulty": "easy",
            "starter_code": "class Solution:\n    def double(self, n: int) -> int:\n        " if call_based else "",
            "public_test_cases": json.dumps([test(3)]), "private_test_cases": json.dumps([test(5)]),
            "metadata": json.dumps({"func_name": "double"} if call_based else {})}


def known_answers(source, directory):
    """Refuse a run before model requests unless both checker paths accept right solutions and reject wrong ones."""
    for call_based in (False, True):
        for expected in (True, False):
            expression = "n * 2" if expected else "n"
            code = (f"class Solution:\n    def double(self, n): return {expression}" if call_based else
                    f"n = int(input())\nprint({expression})")
            result = sandbox(source, directory / f"{call_based}-{expected}",
                             {"action": "check", "problem": checker_problem(call_based),
                              "reply": f"```python\n{code}\n```"}, 60)
            if result["correct"] is not expected or result.get("crashed") or result.get("timeout"):
                raise RuntimeError("LCB known-answer check failed; no model request sent")


def summary(rows):
    n = len(rows)
    return {"count": n, "pass_at_1": sum(r["correct"] for r in rows) / n,
            "unparsed": sum(r.get("unparsed", False) for r in rows),
            "crashed": sum(r.get("crashed", False) for r in rows),
            "output_tokens_per_problem": sum(r["output_tokens"] for r in rows) / n,
            "seconds_per_problem": sum(r["seconds"] for r in rows) / n,
            "truncated": sum(r.get("truncated", False) for r in rows)}


def run(args):
    from local_model import LocalModel, VLLM_VERSION, read_server
    from halo import WINDOW
    from token_count import MODEL, REVISION
    import adapter
    manifest, gpqa, lcb = load(args.data)
    benchmarks = (("lcb", lcb), ("gpqa", gpqa))
    wanted, listed = read_ids(args.ids, benchmarks) if args.ids else (None, None)
    out = outside(args.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "cells").mkdir()
    known_answers(manifest["lcb_source"], out / "cells" / "checker")
    provenance = adapter.read(args.adapter, json.loads(args.adapter_check)) if args.adapter else adapter.NO_ADAPTER
    server = read_server("http://127.0.0.1:8000", "vllm")
    if server["engine_version"].split("+")[0] != VLLM_VERSION or server["window"] != WINDOW:
        raise ValueError("Server version or window differs from the launcher")
    client = LocalModel(model=adapter.NAME if args.adapter else server["model"], version=server["engine_version"])
    client.reserve = REPLY_TOKENS
    rows = []
    identity = {"model": MODEL, "revision": REVISION, **provenance, "server": server,
                "manifest_sha256": sha(Path(args.data) / "manifest.json"), "data": manifest,
                "serving": {k: getattr(args, k) for k in ("vllm_image", "dtype", "kv_type", "tool_parser", "chat_template_kwargs")},
                "thinking": "off", "temperature": 0, **({} if wanted is None else {"ids": listed})}
    for benchmark, problems in benchmarks:
        scored = [(n, p) for n, p in enumerate(problems) if wanted is None or row_id(benchmark, n, p) in wanted]
        if not scored:  # A benchmark with no listed id is skipped whole, its prompts included.
            continue
        for index, problem in scored:
            cell = out / "cells" / str(index)
            if benchmark == "gpqa":
                messages, answer = gpqa_prompt(problem, index)
            else:
                messages = sandbox(manifest["lcb_source"], cell.with_name(f"{index}-prompt"),
                                   {"action": "prompt", "problem": problem}, 60)
                if not isinstance(messages, list):
                    raise ValueError("LCB chat prompt must be a list of messages")
            tokens, truncated = client.completion_tokens, client.truncated_calls
            started = time.monotonic()
            reply = client(messages)
            seconds = time.monotonic() - started
            if benchmark == "gpqa":
                parsed = gpqa_answer(reply)
                result = {"correct": parsed == answer, "unparsed": parsed is None}
            else:
                # The upstream problem object determines the actual test count inside the sandbox. A generous outer
                # ceiling bounds a broken checker; the six-second limit is applied by upstream to each test.
                result = sandbox(manifest["lcb_source"], cell, {"action": "check", "problem": problem, "reply": reply}, 1800)
            row = {"benchmark": benchmark, "id": row_id(benchmark, index, problem),
                   **result, "output_tokens": client.completion_tokens - tokens, "seconds": seconds,
                   "truncated": client.truncated_calls > truncated}
            with (out / "results.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            rows.append(row)
        report = {"benchmark": benchmark, **summary([r for r in rows if r["benchmark"] == benchmark])}
        print(json.dumps(report))
        reports = {b: summary([r for r in rows if r["benchmark"] == b]) for b in ("gpqa", "lcb")
                   if any(r["benchmark"] == b for r in rows)}
        (out / "summary.json").write_text(json.dumps({**identity, "scores": reports}, indent=2) + "\n")


def paired(base, trained, samples=10000):
    """Percentile bootstrap of paired differences, in percentage points, with one fixed RNG per benchmark."""
    def indexed(rows):
        table = {(r["benchmark"], r["id"]): r for r in rows}
        if len(table) != len(rows) or any(type(r["correct"]) is not bool for r in rows):
            raise ValueError("Results must have unique ids and boolean correctness")
        return table
    a, b = indexed(base), indexed(trained)
    if not a or a.keys() != b.keys():
        raise ValueError("Paired comparison requires identical nonempty problem sets")
    reports = {}
    for benchmark in sorted({k[0] for k in a}):
        keys = sorted(k for k in a if k[0] == benchmark)
        diffs = [int(b[k]["correct"]) - int(a[k]["correct"]) for k in keys]
        n, rng = len(diffs), random.Random(SEED)
        draws = sorted(100 * sum(rng.choices(diffs, k=n)) / n for _ in range(samples))
        def quantile(p):
            at = (samples - 1) * p
            lo, hi = math.floor(at), math.ceil(at)
            return draws[lo] + (draws[hi] - draws[lo]) * (at - lo)
        low, high = quantile(.025), quantile(.975)
        reports[benchmark] = {"count": n, "trained_minus_base_pp": 100 * sum(diffs) / n,
                              "paired_95_interval_pp": [low, high], "margin_pp": 2,
                              "within_margin_at_95": low >= -2, "bootstrap_samples": samples, "seed": SEED,
                              "base": summary([a[k] for k in keys]), "trained": summary([b[k] for k in keys])}
    return reports


def compare_runs(base, trained):
    """Complete runs on one manifest, base then its trained adapter, paired on all their problems; with a slice, on the
    ids it scored, which the other run must hold. The paired statistics are `paired`'s, run on the matched rows."""
    folders = [Path(base), Path(trained)]
    reports = [json.loads((p / "summary.json").read_text()) for p in folders]
    if reports[0]["manifest_sha256"] != reports[1]["manifest_sha256"]:
        raise ValueError("Paired runs must use the same prepared manifest")
    if (reports[0]["adapter"] is not None or reports[1]["adapter"] is None
            or any(reports[0][k] != reports[1][k] for k in ("model", "revision", "serving", "thinking", "temperature"))):
        raise ValueError("Compare the base then its trained adapter under identical settings")
    rows = [[json.loads(line) for line in (p / "results.jsonl").read_text().splitlines()] for p in folders]
    slices = [(r["ids"], table) for r, table in zip(reports, rows) if "ids" in r]
    if len(slices) == 2 and slices[0][0] != slices[1][0]:
        raise ValueError("Two slices must list the same ids")
    for report, table in zip(reports, rows):
        counts = {b: sum(r["benchmark"] == b for r in table) for b in ("gpqa", "lcb")}
        if not (len(table) == report["ids"]["count"] if "ids" in report else counts == {"gpqa": 198, "lcb": 300}):
            raise ValueError("Paired runs must both be complete")
    if not slices:
        return paired(*rows)
    scored = {(r["benchmark"], r["id"]) for r in slices[0][1]}
    # A slice id the other run lacks leaves the matched rows unequal, which `paired` refuses.
    result = paired(*([r for r in table if (r["benchmark"], r["id"]) in scored] for table in rows))
    return {"paired_on": {"sha256": slices[0][0]["sha256"], "count": {b: r["count"] for b, r in result.items()}}, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="fetch pinned datasets into a new external folder")
    for name in ("gpqa-revision", "lcb-revision", "lcb-source", "lcb-source-revision", "release-date", "out"):
        prep.add_argument("--" + name, required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("--data", required=True)
    score = commands.add_parser("run", help="called by the existing launcher after its server and adapter checks")
    score.add_argument("--data", required=True)
    score.add_argument("--out", required=True)
    score.add_argument("--adapter")
    score.add_argument("--adapter-check")
    score.add_argument("--ids", help="a JSON list of problem ids: score only those, in the usual order")
    for name in ("vllm-image", "dtype", "kv-type", "tool-parser", "chat-template-kwargs"):
        score.add_argument("--" + name, required=True)
    compare = commands.add_parser("compare")
    compare.add_argument("base")
    compare.add_argument("trained")
    commands.add_parser("worker")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args)
        elif args.command == "validate":
            load(args.data)
        elif args.command == "run":
            if bool(args.adapter) != bool(args.adapter_check):
                raise ValueError("The adapter requires the launcher's application check")
            run(args)
        elif args.command == "worker":
            with os.fdopen(os.dup(1), "w") as protocol, open(os.devnull, "w") as sink:
                os.dup2(sink.fileno(), 1)  # Model writes through sys.__stdout__ or fd 1 cannot become results.
                json.dump(lcb_worker(json.load(sys.stdin)), protocol)
        else:
            print(json.dumps(compare_runs(args.base, args.trained), indent=2))
    except Exception as error:
        # Dataset/library exceptions can quote a protected question, candidate, or gated response. Never echo them.
        print(f"genbench {args.command} failed ({type(error).__name__}); check pins, prerequisites and inputs", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
