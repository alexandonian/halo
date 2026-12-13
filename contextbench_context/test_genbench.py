"""Made-up data and an upstream API stand-in; no benchmark content or model is needed.

The API stand-in checks the boundary. Set GENBENCH_LCB_SOURCE to a pinned upstream checkout for real-evaluator checks,
and GENBENCH_LCB_PYTHON to its Python environment when it differs from this interpreter. All upstream code stays sandboxed.
"""

import argparse
import base64
import contextlib
import csv
from datetime import date, timedelta
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import unittest
import zlib
from unittest.mock import patch

import genbench as g
from test_plumbing import scratch

QUESTION = {"Question": "Which made-up item is round?", "Correct Answer": "A toy ring",
            "Incorrect Answer 1": "A toy cube", "Incorrect Answer 2": "A toy pyramid", "Incorrect Answer 3": "A toy rod"}


def problem(index=0):
    return {"platform": "made-up", "question_id": str(index),
            "contest_date": str(date(2025, 1, 1) + timedelta(days=index)),
            "question_content": "Read an integer and print its double.",
            "inputs": ["3\n", "5\n"], "outputs": ["6", "10"]}


def source():
    """Only the upstream call signatures are represented; this is not a replacement evaluator."""
    folder = scratch() / "source"
    files = {
        "lcb_runner/benchmarks/code_generation.py": '''
import json
class CodeGenerationProblem:
    def __init__(self, **row): self.row = row
    def get_evaluation_sample(self):
        row = self.row
        if "public_test_cases" in row:
            tests = json.loads(row["public_test_cases"]) + json.loads(row["private_test_cases"])
            row = {"inputs": [t["input"] for t in tests], "outputs": [t["output"] for t in tests],
                   "fn_name": json.loads(row["metadata"]).get("func_name")}
        return {"input_output": json.dumps(row)}
''',
        "lcb_runner/lm_styles.py": 'class LMStyle:\n    OpenAIChat = "chat"\n',
        "lcb_runner/prompts/code_generation.py": '''
def format_prompt_generation(problem, style):
    assert style == "chat"
    return [{"role": "user", "content": problem.row["question_content"]}]
''',
        "lcb_runner/utils/extraction_utils.py": '''
def extract_code(reply, style):
    assert style == "chat"
    return reply.split("```python\\n")[1].split("```")[0]
''',
        "lcb_runner/evaluation/testing_util.py": '''
import contextlib
import faulthandler
import io
import json
import signal
import sys
def run_test(sample, test, debug, timeout):
    assert debug is False and timeout == 6
    faulthandler.enable()
    rows, results = json.loads(sample["input_output"]), []
    def expired(*_): raise TimeoutError()
    signal.signal(signal.SIGALRM, expired)
    for given, expected in zip(rows["inputs"], rows["outputs"]):
        old, sys.stdin = sys.stdin, io.StringIO(given)
        stream = io.StringIO()
        signal.setitimer(signal.ITIMER_REAL, timeout)
        try:
            with contextlib.redirect_stdout(stream):
                namespace = {"__name__": "__main__"}
                exec(test, namespace)
                if rows.get("fn_name"):
                    args = json.loads(given)
                    print(getattr(namespace["Solution"](), rows["fn_name"])(*(args if isinstance(args, list) else [args])))
            results.append(stream.getvalue().strip() == expected)
        except BaseException: results.append(-1)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            sys.stdin = old
    return results, {}
'''}
    for name, text in files.items():
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    for args in (("init", "-q"), ("add", "."),
                 ("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "API stand-in")):
        subprocess.run(["git", "-C", str(folder), *args], check=True, capture_output=True)
    commit = subprocess.check_output(["git", "-C", str(folder), "rev-parse", "HEAD"], text=True).strip()
    return folder, commit


def data():
    folder = scratch() / "data"
    (folder / "gpqa").mkdir(parents=True)
    with (folder / "gpqa/gpqa_diamond.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=QUESTION)
        writer.writeheader()
        writer.writerows([QUESTION] * 198)
    rows, info = g.latest([problem(n) for n in range(305)], date(2025, 4, 1))
    (folder / "lcb.json").write_text(json.dumps(rows))
    upstream, commit = source()
    manifest = {"gpqa_revision": "a" * 40, "lcb_revision": "b" * 40, "lcb_source": str(upstream),
                "lcb_source_revision": commit, "slice": info, "shuffle_seed": g.SEED,
                "test_seconds": g.TEST_SECONDS, "memory_bytes": g.MEMORY_BYTES, "reply_tokens": g.REPLY_TOKENS,
                "files": {name: g.sha(folder / name) for name in ("gpqa/gpqa_diamond.csv", "lcb.json")}}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return folder


def run_args(folder, out, ids=None):
    """`run`'s arguments as the parser makes them; `ids` is a list to write as JSON, or the file's own text."""
    if ids is not None:
        listing = scratch() / "ids.json"
        listing.write_text(ids if isinstance(ids, str) else json.dumps(ids))
        ids = str(listing)
    return argparse.Namespace(data=str(folder), out=str(out), adapter=None, adapter_check=None, ids=ids,
                              vllm_image="pinned-image", dtype="bfloat16", kv_type="auto", tool_parser="parser",
                              chat_template_kwargs='{"enable_thinking": false}')


@contextlib.contextmanager
def stand_ins():
    """The model answers `Answer: A` and a made-up LCB problem passes when its number is even. `seen` counts the
    servers read, the prompts prepared (by question id) and the requests the model was sent."""
    from local_model import VLLM_VERSION
    seen = argparse.Namespace(servers=0, prompted=[], requests=0)
    class Client:
        completion_tokens = truncated_calls = 0
        def __init__(self, **_): pass
        def __call__(self, messages):
            seen.requests += 1
            self.completion_tokens += 7
            return "Answer: A"
    def sandbox(_, __, request, timeout):
        question = request["problem"]["question_id"]
        if request["action"] == "prompt":
            seen.prompted.append(question)
            return [{"role": "user", "content": "Made-up prompt"}]
        return {"correct": "n * 2" in request["reply"] if question == "made-up" else int(question) % 2 == 0}
    def read_server(*_):
        seen.servers += 1
        return {"engine_version": VLLM_VERSION, "window": 32768, "model": "base"}
    with patch("local_model.read_server", read_server), patch("local_model.LocalModel", Client), \
            patch.object(g, "sandbox", sandbox), contextlib.redirect_stdout(io.StringIO()):
        yield seen


def results(folder):
    return [json.loads(line) for line in (Path(folder) / "results.jsonl").read_text().splitlines()]


def full_rows(correct=lambda benchmark, name: False):
    """All 498 rows of a full run in its usual order; `correct` gives each one's result."""
    names = [("lcb", f"made-up:{n}") for n in range(304, 4, -1)] + [("gpqa", f"gpqa:{n}") for n in range(198)]
    return [{"benchmark": b, "id": name, "correct": correct(b, name), "output_tokens": 5, "seconds": .5} for b, name in names]


IDENTITY = {"model": "m", "revision": "r", "serving": {"dtype": "bfloat16"}, "thinking": "off", "temperature": 0,
            "manifest_sha256": "c" * 64}


def planted(rows, adapter, **more):
    """A finished run's folder as `compare_runs` reads it; `more` adds to its summary (a slice's ids, say)."""
    folder = scratch()
    (folder / "summary.json").write_text(json.dumps({**IDENTITY, "adapter": adapter, **more}))
    (folder / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return folder


def planted_slice(names, adapter, correct=lambda benchmark, name: False, listing="d" * 64):
    rows = [r for r in full_rows(correct) if r["id"] in names]
    return planted(rows, adapter, ids={"sha256": listing, "count": len(rows)})


def cli(*argv):
    with patch.object(sys, "argv", ["genbench.py", *argv]), contextlib.redirect_stdout(io.StringIO()) as said, \
            contextlib.redirect_stderr(io.StringIO()) as complained:
        code = g.main()
    return code, said.getvalue(), complained.getvalue()


class PromptTests(unittest.TestCase):
    def test_worker_refuses_direct_host_execution(self):
        with self.assertRaisesRegex(ValueError, "only inside bubblewrap"):
            g.lcb_worker({})

    def test_zero_shot_reasoning_final_line_and_strict_parser(self):
        prompt, answer = g.gpqa_prompt(QUESTION, 0)
        text = prompt[0]["content"]
        self.assertIn("step by step", text)
        self.assertIn(f"{answer}. A toy ring", text)
        self.assertEqual(len(prompt), 1)
        self.assertEqual(g.gpqa_answer("Made-up reasoning.\nAnswer: B\n"), "B")
        for reply in ("", "B", "Answer: b", "Answer: B.", "Answer: B\nMore text", "Answer: A\nAnswer: B",
                      "The Answer: B", "Answer: AB", "Answer: E"):
            with self.subTest(reply=reply):
                self.assertIsNone(g.gpqa_answer(reply))

    def test_shuffle_is_fixed_independent_of_call_order_and_global_rng(self):
        first = [g.gpqa_prompt(QUESTION, n) for n in range(10)]
        random.Random(1).random()
        self.assertEqual(first, list(reversed([g.gpqa_prompt(QUESTION, n) for n in reversed(range(10))])))
        self.assertEqual(g.gpqa_prompt(QUESTION, 0)[1], "D")
        self.assertGreater(len({str(p) for p in first}), 1)

    def test_latest_300_deduplicates_and_reports_strictly_after_release(self):
        rows = [problem(n) for n in range(305)]
        selected, info = g.latest([*reversed(rows), rows[0]], date(2025, 4, 1))
        self.assertEqual([int(r["question_id"]) for r in selected], list(reversed(range(5, 305))))
        self.assertEqual(info["after_release"], 214)
        self.assertEqual(info["date_first"], "2025-01-06")
        with self.assertRaises(ValueError):
            g.latest(rows[:20], date(2025, 1, 1))


class SandboxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.upstream, cls.commit = source()

    def check(self, code, row=None, timeout=20):
        return g.sandbox(self.upstream, scratch() / "cell",
                         {"action": "check", "problem": row or problem(), "reply": f"```python\n{code}\n```"}, timeout)

    def test_upstream_prompt_extraction_all_tests_and_negative_error_codes(self):
        prompt = g.sandbox(self.upstream, scratch() / "prompt", {"action": "prompt", "problem": problem()}, 10)
        self.assertEqual(prompt, [{"role": "user", "content": problem()["question_content"]}])
        self.assertEqual(self.check("print(int(input()) * 2)"), {"correct": True, "tests": 2})
        self.assertFalse(self.check("print(6)")["correct"])
        self.assertFalse(self.check("raise RuntimeError('made up')")["correct"])
        function = {**problem(), "fn_name": "double", "inputs": ["[3]", "[5]"]}
        self.assertTrue(self.check("class Solution:\n def double(self, n): return n * 2", function)["correct"])

    def test_per_test_timeout_and_outer_timeout(self):
        one = {**problem(), "inputs": [""], "outputs": [""]}
        self.assertFalse(self.check("while True: pass", one)["correct"])
        self.assertEqual(self.check("while True: pass", one, timeout=.2), {"correct": False, "timeout": True, "crashed": True})

    def test_network_is_refused_and_memory_is_limited(self):
        one = {**problem(), "inputs": [""], "outputs": ["refused"]}
        code = ("import socket\ntry:\n socket.create_connection(('198.51.100.1', 9), timeout=.2)\n"
                "except OSError:\n print('refused')")
        self.assertTrue(self.check(code, one)["correct"])
        self.assertFalse(self.check("bytearray(2 * 1024**3)", one)["correct"])


class ResultsTests(unittest.TestCase):
    def test_broken_known_answers_stop_before_any_model_request(self):
        folder = data()
        for result in ({"correct": False}, {"correct": True}, {"correct": False, "crashed": True}):
            args = run_args(folder, scratch() / "run")
            with patch.object(g, "sandbox", return_value=result), patch("local_model.read_server") as server, \
                    self.assertRaisesRegex(RuntimeError, "known-answer check failed"):
                g.run(args)
            server.assert_not_called()
        self.assertEqual(g.REPLY_TOKENS, 4096)

    def test_unreadable_check_is_crashed_but_an_unreadable_prompt_stops(self):
        def unreadable(command, **kwargs):
            kwargs["stdout"].write(b"invalid protocol")
            return subprocess.CompletedProcess(command, 0)
        with patch.object(g.subprocess, "run", side_effect=unreadable):
            self.assertEqual(g.sandbox(scratch(), scratch() / "check", {"action": "check"}, 10),
                             {"correct": False, "crashed": True})
            with self.assertRaises(RuntimeError):
                g.sandbox(scratch(), scratch() / "prompt", {"action": "prompt"}, 10)

    def test_paired_fixed_seed_interval_covers_paired_differences_and_margin(self):
        def row(n, correct):
            return {"benchmark": "made-up", "id": str(n), "correct": correct, "output_tokens": 12, "seconds": .5}
        base = [row(n, n < 50) for n in range(100)]
        trained = [row(n, 10 <= n < 60) for n in range(100)]
        result = g.paired(base, trained)["made-up"]
        self.assertEqual(result, g.paired(base, list(reversed(trained)))["made-up"])
        self.assertEqual(result["trained_minus_base_pp"], 0)
        self.assertLess(result["paired_95_interval_pp"][0], -2)
        self.assertGreater(result["paired_95_interval_pp"][1], 2)
        self.assertFalse(result["within_margin_at_95"])
        self.assertTrue(g.paired(base, base)["made-up"]["within_margin_at_95"])
        self.assertEqual(g.paired([row(0, True)], [row(0, False)])["made-up"]["paired_95_interval_pp"], [-100, -100])
        for other in (trained[:-1], [*trained, trained[0]], [{**r, "correct": 1} for r in trained]):
            with self.assertRaises(ValueError):
                g.paired(base, other)

    def test_manifest_full_counts_hashes_and_pinned_source(self):
        folder = data()
        manifest, gpqa, lcb = g.load(folder)
        self.assertEqual((len(gpqa), len(lcb)), (198, 300))
        (folder / "lcb.json").write_text("[]")
        with self.assertRaises(ValueError):
            g.load(folder)
        with self.assertRaises(ValueError):
            g.source_pin(manifest["lcb_source"], "c" * 40)
        with self.assertRaises(ValueError):
            g.outside(g.ROOT / "benchmark-data")

    def test_run_emits_only_metrics_and_a_summary_for_both_benchmarks(self):
        folder, out = data(), scratch() / "results"
        args = run_args(folder, out)
        from local_model import VLLM_VERSION
        class Client:
            completion_tokens = truncated_calls = 0
            thinking_replies = 1
            def __init__(self, **_): pass
            def __call__(self, messages):
                self.completion_tokens += 7
                return "<think>Made-up reply."
        def sandbox(_, __, request, timeout):
            if request["action"] == "prompt":
                return [{"role": "user", "content": "Made-up prompt"}]
            return {"correct": "n * 2" in request["reply"]} if request["problem"]["question_id"] == "made-up" else {"correct": False, "crashed": True}
        with patch("local_model.read_server", return_value={"engine_version": VLLM_VERSION, "window": 32768, "model": "base"}), \
                patch("local_model.LocalModel", Client), patch.object(g, "sandbox", sandbox), \
                contextlib.redirect_stdout(io.StringIO()) as said:
            g.run(args)
        rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 498)
        self.assertTrue(all(r["output_tokens"] == 7 and r["seconds"] >= 0 for r in rows))
        self.assertEqual(json.loads((out / "summary.json").read_text())["scores"]["gpqa"]["count"], 198)
        self.assertEqual(json.loads((out / "summary.json").read_text())["scores"]["gpqa"]["unparsed"], 198)
        self.assertEqual(json.loads((out / "summary.json").read_text())["scores"]["lcb"]["crashed"], 300)
        for text in ((out / "results.jsonl").read_text(), said.getvalue(), (out / "summary.json").read_text()):
            self.assertNotIn("Made-up reply", text)
            self.assertNotIn(QUESTION["Question"], text)


class SliceTests(unittest.TestCase):
    LISTED = ["gpqa:7", "made-up:10", "gpqa:3", "made-up:300", "made-up:7"]  # not in the usual order
    USUAL = ["made-up:300", "made-up:10", "made-up:7", "gpqa:3", "gpqa:7"]

    def test_a_slice_scores_exactly_its_listed_problems_in_the_usual_order_and_records_its_list(self):
        folder, out = data(), scratch() / "results"
        args = run_args(folder, out, self.LISTED)
        with stand_ins() as seen:
            g.run(args)
        rows = results(out)
        self.assertEqual([r["id"] for r in rows], self.USUAL)
        self.assertEqual([r["benchmark"] for r in rows], ["lcb"] * 3 + ["gpqa"] * 2)
        self.assertEqual((seen.prompted, seen.requests), (["300", "10", "7"], 5))
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["ids"], {"sha256": hashlib.sha256(Path(args.ids).read_bytes()).hexdigest(), "count": 5})
        self.assertEqual({b: s["count"] for b, s in summary["scores"].items()}, {"lcb": 3, "gpqa": 2})

    def test_a_benchmark_with_no_listed_id_is_skipped_whole_prompts_included(self):
        for names, kept in ((["gpqa:4", "gpqa:2"], "gpqa"), (["made-up:9", "made-up:8"], "lcb")):
            out = scratch() / "results"
            with self.subTest(kept=kept), stand_ins() as seen:
                g.run(run_args(data(), out, names))
            self.assertEqual({r["benchmark"] for r in results(out)}, {kept})
            self.assertEqual(list(json.loads((out / "summary.json").read_text())["scores"]), [kept])
            self.assertEqual((seen.requests, bool(seen.prompted)), (2, kept == "lcb"))

    def refused(self, text):
        out = scratch() / "results"
        with stand_ins() as seen, self.assertRaises(ValueError):
            g.run(run_args(data(), out, text))
        self.assertFalse(out.exists())
        self.assertEqual((seen.servers, seen.prompted, seen.requests), (0, [], 0))

    def test_a_list_that_is_not_a_unique_nonempty_list_of_problem_ids_is_refused_before_anything_is_made(self):
        for ids in ([], ["gpqa:1", "made-up:9", "gpqa:1"], ["made-up:4"], ["gpqa:198"], ["gpqa:-1"], ["gpqa:07"], ["nowhere:1"],
                    ["gpqa:1", 2], [1], [None], [["gpqa:1"]], ["gpqa:1", True], {"gpqa:1": True}, 5, None):
            with self.subTest(ids=ids):
                self.refused(json.dumps(ids))
        for text in ('"gpqa:1"', "", "not json", '["gpqa:1"'):  # a string, no JSON, a cut-off list
            with self.subTest(text=text):
                self.refused(text)

    def test_a_full_run_has_the_same_rows_order_and_report_without_a_list(self):
        folder, out, listed = data(), scratch() / "full", scratch() / "listed"
        everything = [r["id"] for r in full_rows()]
        with stand_ins():
            g.run(run_args(folder, out))
            g.run(run_args(folder, listed, everything))
        rows = results(out)
        self.assertEqual([r["id"] for r in rows], everything)
        self.assertEqual({r["benchmark"] for r in rows[:300]}, {"lcb"})
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(sorted(summary), sorted(["model", "revision", "adapter", "adapter_sha256", "adapter_gguf_sha256",
                                                  "adapter_check", "server", "manifest_sha256", "data", "serving",
                                                  "thinking", "temperature", "scores"]))
        # Listing every problem takes the same loop: the same rows, and only the report's record of the list differs.
        self.assertEqual([(r["id"], r["correct"]) for r in results(listed)], [(r["id"], r["correct"]) for r in rows])
        self.assertEqual(json.loads((listed / "summary.json").read_text())["ids"]["count"], 498)

    def test_run_takes_ids_from_the_command_line(self):
        with patch.object(g, "run") as run:
            self.assertEqual(cli("run", "--data", "d", "--out", "o", "--ids", "list.json", "--vllm-image", "i", "--dtype", "t",
                                 "--kv-type", "k", "--tool-parser", "p", "--chat-template-kwargs", "{}")[0], 0)
            cli("run", "--data", "d", "--out", "o", "--vllm-image", "i", "--dtype", "t", "--kv-type", "k",
                "--tool-parser", "p", "--chat-template-kwargs", "{}")
        self.assertEqual([c.args[0].ids for c in run.call_args_list], ["list.json", None])

    def test_compare_of_a_full_base_and_a_slice_pairs_on_the_slice(self):
        folder, out = data(), scratch() / "results"
        args = run_args(folder, out, self.LISTED)
        with stand_ins():
            g.run(args)
        summary = json.loads((out / "summary.json").read_text())
        trained = results(out)
        (out / "summary.json").write_text(json.dumps({**summary, "adapter": "adapter"}))
        base = full_rows(lambda benchmark, name: name in ("made-up:7", "made-up:10", "gpqa:3"))
        folders = [planted(base, None, **{k: summary[k] for k in IDENTITY}), out]
        expected = g.paired([r for r in base if r["id"] in self.LISTED], trained)
        self.assertEqual(g.compare_runs(*folders), {
            "paired_on": {"sha256": hashlib.sha256(Path(args.ids).read_bytes()).hexdigest(), "count": {"lcb": 3, "gpqa": 2}},
            **expected})
        self.assertEqual((expected["lcb"]["count"], expected["gpqa"]["count"]), (3, 2))
        code, printed, _ = cli("compare", *map(str, folders))
        self.assertEqual((code, json.loads(printed)), (0, json.loads(json.dumps(g.compare_runs(*folders)))))

    def test_compare_leaves_out_a_benchmark_the_slice_did_not_score(self):
        for kept, names in (("lcb", ["made-up:9", "made-up:8"]), ("gpqa", ["gpqa:9", "gpqa:8"])):
            with self.subTest(kept=kept):
                result = g.compare_runs(planted(full_rows(), None), planted_slice(names, "adapter"))
                self.assertEqual(sorted(result), sorted(["paired_on", kept]))
                self.assertEqual(result["paired_on"], {"sha256": "d" * 64, "count": {kept: 2}})

    def test_compare_refuses_a_slice_id_the_other_run_lacks_and_an_incomplete_run_of_either_kind(self):
        names = ["made-up:9", "made-up:8", "gpqa:5"]
        slice_ = planted_slice(names, "adapter")
        lacking = [{**r, "id": "made-up:99999"} if r["id"] == "made-up:8" else r for r in full_rows()]  # still 300 and 198 rows
        with self.assertRaisesRegex(ValueError, "identical nonempty problem sets"):
            g.compare_runs(planted(lacking, None), slice_)
        with self.assertRaisesRegex(ValueError, "identical nonempty problem sets"):
            g.compare_runs(planted_slice(names, None), planted(lacking, "adapter"))
        for short in (full_rows()[1:], full_rows()[:-1]):  # a full run must be complete beside a slice
            with self.assertRaisesRegex(ValueError, "both be complete"):
                g.compare_runs(planted(short, None), slice_)
            with self.assertRaisesRegex(ValueError, "both be complete"):
                g.compare_runs(planted_slice(names, None), planted(short, "adapter"))
        rows = [r for r in full_rows() if r["id"] in names]
        unfinished = planted(rows[:-1], "adapter", ids={"sha256": "d" * 64, "count": 3})  # a slice stopped part way
        with self.assertRaisesRegex(ValueError, "both be complete"):
            g.compare_runs(planted(full_rows(), None), unfinished)

    def test_compare_of_two_slices_needs_the_one_list(self):
        names = ["made-up:9", "gpqa:5"]
        pair = g.compare_runs(planted_slice(names, None), planted_slice(names, "adapter", lambda b, name: True))
        self.assertEqual(pair["paired_on"], {"sha256": "d" * 64, "count": {"lcb": 1, "gpqa": 1}})
        with self.assertRaisesRegex(ValueError, "same ids"):
            g.compare_runs(planted_slice(names, None), planted_slice(names, "adapter", listing="e" * 64))

    def test_compare_keeps_every_check_it_makes_with_a_slice(self):
        names = ["made-up:9", "gpqa:5"]
        for change in ({"manifest_sha256": "f" * 64}, {"model": "other"}, {"revision": "other"}, {"serving": {}},
                       {"thinking": "on"}, {"temperature": 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                g.compare_runs(planted(full_rows(), None, **change), planted_slice(names, "adapter"))
        for base, trained in ((None, None), ("adapter", "adapter"), ("adapter", None)):
            with self.subTest(base=base, trained=trained), self.assertRaisesRegex(ValueError, "base then its trained adapter"):
                g.compare_runs(planted(full_rows(), base), planted_slice(names, trained))

    def test_two_full_runs_compare_as_before(self):
        base = full_rows(lambda benchmark, name: int(name.split(":")[1]) % 3 == 0)
        trained = full_rows(lambda benchmark, name: int(name.split(":")[1]) % 2 == 0)
        result = g.compare_runs(planted(base, None), planted(trained, "adapter"))
        self.assertEqual(result, g.paired(base, trained))
        self.assertEqual((sorted(result), result["lcb"]["count"], result["gpqa"]["count"]), (["gpqa", "lcb"], 300, 198))
        for short in (base[1:], base[:-1]):
            with self.assertRaisesRegex(ValueError, "both be complete"):
                g.compare_runs(planted(short, None), planted(trained, "adapter"))
            with self.assertRaisesRegex(ValueError, "both be complete"):
                g.compare_runs(planted(base, None), planted(short, "adapter"))
        self.assertEqual(cli("compare", str(planted(short, None)), str(planted(trained, "adapter")))[0], 1)


class RealEvaluatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.environ.get("GENBENCH_LCB_SOURCE"):
            raise unittest.SkipTest("real LiveCodeBench source absent: set GENBENCH_LCB_SOURCE to the pinned checkout")
        cls.upstream = Path(os.environ["GENBENCH_LCB_SOURCE"]).resolve()
        if not (cls.upstream / "lcb_runner/evaluation/testing_util.py").is_file():
            raise unittest.SkipTest("GENBENCH_LCB_SOURCE lacks the real LiveCodeBench evaluator")
        python = os.environ.get("GENBENCH_LCB_PYTHON", sys.executable)
        # Read interpreter paths only; upstream imports and test execution occur only in genbench.sandbox.
        cls.python, cls.prefix, cls.base_prefix = json.loads(subprocess.check_output(
            [python, "-I", "-c", "import json,sys; print(json.dumps([sys.executable,sys.prefix,sys.base_prefix]))"], text=True))

    def interpreter(self):
        return patch.multiple(g.sys, executable=self.python, prefix=self.prefix, base_prefix=self.base_prefix)

    def check(self, reply, row=None):
        with self.interpreter():
            return g.sandbox(self.upstream, scratch() / "check", {"action": "check", "problem": row or g.checker_problem(),
                                                                 "reply": reply}, 60)

    def test_known_answers_and_source_relative_prompt_resources(self):
        with self.interpreter():
            g.known_answers(self.upstream, scratch() / "known")
            messages = g.sandbox(self.upstream, scratch() / "prompt",
                                 {"action": "prompt", "problem": g.checker_problem()}, 60)
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertTrue(g.checker_problem()["question_content"] in messages[1]["content"])

    def test_stdin_and_call_based_with_encoded_private_tests(self):
        for call in (False, True):
            row = g.checker_problem(call)
            private = [{"input": str(n), "output": str(2 * n), "testtype": "functional" if call else "stdin"} for n in (5, 7)]
            row["private_test_cases"] = base64.b64encode(zlib.compress(pickle.dumps(json.dumps(private)))).decode()
            right = "class Solution:\n def double(self, n): return 2*n" if call else "print(2*int(input()))"
            wrong = "class Solution:\n def double(self, n): return 6" if call else "print(6)"
            with self.subTest(call_based=call):
                self.assertEqual(self.check(f"```python\n{right}\n```", row), {"correct": True, "tests": 3})
                self.assertFalse(self.check(f"```python\n{wrong}\n```", row)["correct"])

    def test_dead_silent_and_stdout_writes_cannot_forge_results(self):
        call = "import sys\nclass Solution:\n def double(self, n): sys.exit(0)"
        self.assertEqual(self.check(f"```python\n{call}\n```", g.checker_problem(True)), {"correct": False, "crashed": True})
        for code in ("import os\nos._exit(3)",
                     "import sys,os\nsys.__stdout__.write('{\"correct\":true,\"tests\":2}'); sys.__stdout__.flush(); os._exit(0)"):
            self.assertEqual(self.check(f"```python\n{code}\n```"), {"correct": False, "crashed": True})
        prefix = "import sys\nsys.__stdout__.write('{\"correct\":true,\"tests\":2}'); sys.__stdout__.flush()\n"
        self.assertFalse(self.check(f"```python\n{prefix}print(0)\n```")["correct"])
        self.assertTrue(self.check(f"```python\n{prefix}print(2*int(input()))\n```")["correct"])

    def test_think_literal_time_memory_and_network_limits(self):
        self.assertTrue(self.check("A literal <think> tag.\n```python\nprint(2*int(input()))\n```")["correct"])
        for code in ("while True: pass", "bytearray(2 * 1024**3)"):
            self.assertFalse(self.check(f"```python\n{code}\n```")["correct"])
        code = ("import socket\ntry:\n socket.create_connection(('198.51.100.1', 9), timeout=.2)\n"
                "except OSError:\n print(2*int(input()))")
        self.assertTrue(self.check(f"```python\n{code}\n```")["correct"])


if __name__ == "__main__":
    unittest.main()
