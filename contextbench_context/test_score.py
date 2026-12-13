"""Offline scoring controls, including the complete 32-task development slice."""

import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import unittest
from unittest.mock import patch

import code_runner
import score
from context_env import ContextError, TEXT, TOOL
from halo import THINKING_RESERVE
from kv_check import KVStore
from local_model import LocalModel
from score import run_episode, score_slice, stub_model
from contextbench.runner import DEFAULT_SYSTEM_PROMPT
from contextbench.stream import ADVANCE_MARKER, NO_MARKER_TEXT, SUBMIT_MARKER
from contextbench.tasks import scaffold
from contextbench.tokens import count_tokens
import token_count
import adapter as lora
from adapter import NO_ADAPTER
from test_local_model import SENTINEL, Server
from test_plumbing import GONE, ROOT, adapter_folder, gguf_file, model_root, scratch

# What the launcher starts a vLLM server with and passes the score, and what that server says of itself to `read_server`.
VLLM_IMAGE = "vllm/vllm-openai@sha256:" + "cd" * 32
VLLM = ["--vllm-image", VLLM_IMAGE, "--dtype", "bfloat16", "--kv-type", "auto", "--tool-parser", "qwen3_coder",
        "--chat-template-kwargs", '{"enable_thinking": false}']
CHECK = {"token": 2, "base": -0.5, "adapter": -0.75}  # What `adapter.py --check` printed.
LLAMA_BUILD = "b13043-stand-in"
# The model name the requests of the heads before this one carried, which their pinned hashes below have in every body.
OLD_NAME = "Qwen/Qwen3-4B-Instruct-2507"


def server_facts(endpoint, engine):
    """The stand-in for `read_server`: a vLLM server of v0.35.0 serving `/model` and the adapter, or a llama.cpp build."""
    if engine == "llama.cpp":
        return {"engine_version": LLAMA_BUILD, "model": None, "window": None, "adapters": {}}
    return {"engine_version": "0.35.0", "model": "/model", "window": score.WINDOW, "adapters": {lora.NAME: "/model"}}


def main(argv):
    """`score.main` as a launcher that started a vLLM server calls it: with that server's flags added to a run that
    names no stub and no gguf, the stand-in server's answer, and the model folder named."""
    served = not {"--stub", "--gguf", "--endpoint"} & set(argv)  # A server at a URL was started by no launcher: no flags.
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(score, "read_server", server_facts))
        stack.enter_context(patch.dict(os.environ, {token_count.ROOT_VARIABLE: str(model_root())}))
        return score.main([*argv, *VLLM] if served and "--vllm-image" not in argv else argv)


def count(messages):
    return sum(len(m["content"]) // 3 for m in messages)


class ScoreTests(unittest.TestCase):
    def test_all_32_tasks_through_stub_and_official_graders(self):
        out = scratch() / "slice"
        rows = score_slice(out, lambda: stub_model, model_name="offline-stub", revision=None)
        self.assertEqual(len(rows), 32)
        self.assertEqual({row["family"] for row in rows},
                         {"kv_store", "log_triage", "needle_retention"})
        for row in rows:
            self.assertEqual(row["grader_valid"], 1)
            self.assertEqual(len(row["per_turn_scores"]), row["n_turns"])
            self.assertEqual(row["per_turn_scores"][-1], row["reward"])
            self.assertEqual(row["terminated_by"], "budget_wall")
            self.assertGreater(row["streamed_tokens"], row["window"])
            self.assertEqual(row["n_turns"], row["n_ops"])
            self.assertEqual(row["tokens_verified"], 0)
            self.assertLess(row["reward"], 1)
        lines = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
        self.assertEqual(len(lines), 36)
        self.assertEqual({line["split"] for line in lines}, {"development"})  # No held-out task in the 32, no held-out line.
        self.assertEqual(lines[-1]["tasks"], 32)
        self.assertAlmostEqual(lines[-1]["reward"], sum(r["reward"] for r in rows) / 32)
        self.assertEqual((lines[-1]["bad_calls"], lines[-1]["overflows"], lines[-1]["ran_to_end"]), (0, 32, 0))
        self.assertIsNone(lines[-1]["reward_ran_to_end"])
        instances = list(out.glob("*/instance"))
        self.assertEqual(len(instances), 32)
        for instance in instances:
            self.assertEqual({p.name for p in instance.iterdir()},
                             {"chunks.jsonl", "gold.json", "meta.json"})
            meta = json.loads((instance / "meta.json").read_text())
            self.assertIn((meta["task_family"], meta["seed"]),
                          {(r["family"], r["seed"]) for r in rows})
        with self.assertRaises(FileExistsError):
            score_slice(out, lambda: stub_model, model_name="stub", revision=None)

    def test_ideal_kv_and_wrong_answer_controls(self):
        for seed in range(3000, 3012):
            row = run_episode("kv_store", seed, KVStore(), scratch() / "kv", parameters=dict(records=24, queries=24))
            self.assertEqual(row["reward"], 1)
            self.assertEqual(row["matched"], 24)

        def wrong(messages):
            keys = re.findall(r"^GET (\S+)$", messages[-1]["content"], re.MULTILINE)
            return "\n".join([f"<<<ANSWER key={key}>>>\nwrong\n<<<ANSWER END>>>"
                              for key in keys] + ["READY_FOR_NEXT_OP"])

        row = run_episode("kv_store", 3000, wrong, scratch() / "wrong", parameters=dict(records=24, queries=24))
        self.assertEqual(row["reward"], 0)
        self.assertEqual(row["n_answered"], 24)

    def test_endpoint_adapter_through_budget_wall_and_official_scoring(self):
        model = LocalModel(model="offline-test")

        def transport(path, payload):
            tokens = sum(len(m["content"]) // 3 for m in payload["messages"]) + 16
            if path == "/tokenize":
                return {"count": tokens}
            return {"choices": [{"finish_reason": "stop", "message": {
                "content": stub_model(payload["messages"])}}],
                "usage": {"prompt_tokens": tokens, "completion_tokens": 5}}

        with patch.object(model, "post", side_effect=transport):
            row = run_episode("kv_store", 3000, model, scratch() / "endpoint")
        self.assertEqual(row["tokens"]["calls"], row["n_turns"] - 1)
        self.assertEqual(row["terminated_by"], "budget_wall")
        self.assertGreater(row["tokens"]["prompt"], 0)
        self.assertEqual(row["reward"], 0)

    def test_seed_fence_runs_before_generator_import(self):
        for family, seed in (("kv_store", 42), ("kv_store", 2000),
                             ("sudoku_sketchpad", 3000), ("kv_store", 3012),
                             ("log_triage", 9999)):
            with patch("score.importlib.import_module") as generator:
                out = scratch() / "refused"
                with self.assertRaises(ValueError):
                    run_episode(family, seed, stub_model, out)
                generator.assert_not_called()
                self.assertFalse(out.exists())

    def test_protocol_retry_does_not_skip_operation(self):
        replies = iter(["forgot marker", "READY_FOR_NEXT_OP", "READY_FOR_NEXT_OP"])
        row = run_episode("kv_store", 3000, lambda messages: next(replies),
                          scratch() / "retry", parameters=dict(records=1, queries=1))
        self.assertEqual(row["n_turns"], 3)
        self.assertEqual(row["n_ops"], 2)

    def test_early_submit_is_refused_and_final_submit_finishes(self):
        replies = iter([SUBMIT_MARKER, "READY_FOR_NEXT_OP", SUBMIT_MARKER])
        row = run_episode("kv_store", 3000, lambda messages: next(replies),
                          scratch() / "submit", parameters=dict(records=1, queries=1))
        self.assertEqual(row["n_turns"], 3)
        self.assertEqual(row["n_ops"], 2)
        self.assertEqual(row["terminated_by"], "submit")

    def test_turn_limit_is_graded_and_recorded_and_the_slice_goes_on(self):
        for mode in ("baseline", "context"):
            with self.subTest(mode=mode):
                root = scratch()
                split = json.loads((ROOT / "split.json").read_text())
                split["development"]["tasks"] = [{"family": "needle_retention", "seed": seed}
                                                 for seed in (3022, 3023)]
                (root / "split.json").write_text(json.dumps(split))
                families = {"needle_retention": dict(chunks=2, needles_per_chunk=1,
                                                      filler_lines_per_chunk=1, words_per_line=10)}
                models = iter([lambda messages: "no marker", stub_model])
                with patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families):
                    rows = score_slice(root / "slice", lambda: next(models), model_name="stub", revision=None,
                                       mode=mode, counter=count)
                limited, finished = rows
                self.assertEqual((limited["terminated_by"], limited["n_turns"], limited["n_ops"]),
                                 ("max_steps", 6, 1))  # Three turns per chunk, only the first chunk delivered.
                self.assertEqual((limited["grader_valid"], limited["reward"], limited["overflow"]), (1, 0.5, None))
                self.assertEqual(limited["per_turn_scores"], [0.5] * 6)  # Grade the retained needles, not a forced zero.
                self.assertEqual((finished["terminated_by"], finished["grader_valid"], finished["reward"]),
                                 ("stream_exhausted", 1, 1))
                result = json.loads((root / "slice/needle_retention-3022/contextbench_harness/result.json").read_text())
                self.assertEqual(result["rewards"]["reward"], limited["reward"])
                lines = [json.loads(line) for line in (root / "slice/results.jsonl").read_text().splitlines()]
                self.assertEqual([line["kind"] for line in lines], ["task", "task", "summary", "summary"])
                self.assertEqual([line["terminated_by"] for line in lines[:2]], ["max_steps", "stream_exhausted"])
                for summary in lines[2:]:
                    self.assertEqual((summary["tasks"], summary["ran_to_end"], summary["overflows"]), (2, 1, 0))
                    self.assertEqual((summary["reward"], summary["reward_ran_to_end"]), (0.75, 1))

    def test_unknown_runner_ending_still_stops_the_run(self):
        with patch.object(score.runner, "run", return_value={"terminated_by": "unknown"}):
            with self.assertRaisesRegex(RuntimeError, "ContextBench runner stopped: unknown"):
                run_episode("kv_store", 3000, stub_model, scratch() / "unknown",
                            parameters=dict(records=1, queries=1))

    def test_context_overflow_is_a_scored_failure_and_the_slice_goes_on(self):
        root = scratch()
        split = json.loads((ROOT / "split.json").read_text())
        split["development"]["tasks"] = [{"family": "kv_store", "seed": 3000},
                                         {"family": "log_triage", "seed": 3012}]
        (root / "split.json").write_text(json.dumps(split))
        families = {"kv_store": score.PARAMETERS["kv_store"],  # Its stream outgrows the window,
                    "log_triage": dict(lines=40, lines_per_batch=20, queries=2)}  # this one's fits.
        with patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families):
            rows = score_slice(root / "slice", lambda: (lambda messages: ADVANCE_MARKER),
                               model_name="stub", revision=None, mode="context", counter=count)
        overflowed, finished = rows
        # ContextBench's wall: the over-window context is the last snapshot, the run is graded.
        self.assertEqual(overflowed["terminated_by"], "budget_wall")
        self.assertEqual((overflowed["grader_valid"], overflowed["reward"]), (1, 0))
        self.assertEqual(overflowed["overflow"]["step"], overflowed["n_turns"])
        self.assertLess(overflowed["n_turns"], 72)
        self.assertGreater(overflowed["overflow"]["tokens"] + score.RESERVE, overflowed["window"])
        self.assertEqual(len(overflowed["tokens"]["context"]), overflowed["n_turns"])
        self.assertEqual(overflowed["n_ops"], overflowed["n_turns"])
        self.assertEqual(finished["terminated_by"], "stream_exhausted")
        self.assertEqual((finished["grader_valid"], finished["overflow"]), (1, None))
        lines = [json.loads(line) for line in (root / "slice/results.jsonl").read_text().splitlines()]
        self.assertEqual([line["kind"] for line in lines], ["task"] * 2 + ["summary"] * 3)
        self.assertEqual(lines[-1]["tasks"], 2)

    def test_a_reply_that_overflows_the_context_is_scored_too(self):
        # The other path to the wall: the delivered op fits and the model is asked, then its reply
        # passes the window (the check in Environment.step), where the first test never asks it.
        asked = []

        def long_reply(messages):
            asked.append(messages[-1]["content"][:12])
            return "x" * 100000

        row = run_episode("kv_store", 3000, long_reply, scratch() / "post-reply", mode="context",
                          counter=count, parameters=dict(records=2, queries=1))
        self.assertEqual(len(asked), 1)
        self.assertEqual(row["terminated_by"], "budget_wall")
        self.assertEqual((row["grader_valid"], row["reward"]), (1, 0))
        self.assertEqual((row["overflow"]["step"], row["n_turns"], row["n_ops"]), (1, 1, 1))
        self.assertGreater(row["overflow"]["tokens"] + score.RESERVE, row["window"])
        self.assertEqual(len(row["tokens"]["context"]), 1)

    def test_only_the_overflow_is_caught_other_context_errors_stop_the_run(self):
        # A reply that is neither text nor a call (a call to another name is a bad call now: InterfaceTests).
        with self.assertRaisesRegex(ContextError, "Action must be text or a run_code call"):
            run_episode("kv_store", 3000, lambda messages: 5,
                        scratch() / "refused", mode="context", counter=count)


    def test_summary_rows_count_the_episodes_that_ended_early_and_give_both_means(self):
        # An overflow, recovered bad calls and a finish in needle_retention, a finish in kv_store,
        # and log_triage with nothing that ran to the end.
        root = scratch()
        tasks = [("needle_retention", 3022), ("needle_retention", 3023), ("needle_retention", 3024),
                 ("kv_store", 3000), ("log_triage", 3012), ("log_triage", 3013)]
        split = json.loads((ROOT / "split.json").read_text())
        split["development"]["tasks"] = [{"family": f, "seed": s} for f, s in tasks]
        (root / "split.json").write_text(json.dumps(split))
        families = {"needle_retention": dict(chunks=2, needles_per_chunk=4, filler_lines_per_chunk=5, words_per_line=10),
                    "kv_store": dict(records=2, queries=1),
                    "log_triage": dict(lines=40, lines_per_batch=20, queries=2)}
        overflow = lambda messages: "x" * 100000
        bad_call = lambda messages: (ADVANCE_MARKER if messages[-1]["role"] == "tool" else
                                     {"name": "other", "arguments": {}})
        finish = lambda messages: ADVANCE_MARKER
        models = iter([overflow, bad_call, finish, finish, overflow, overflow])
        with patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families):
            rows = score_slice(root / "slice", lambda: next(models), model_name="stub", revision=None,
                               mode="context", counter=count)
        self.assertEqual([(bool(r["overflow"]), bool(r["bad_call"])) for r in rows],
                         [(True, False), (False, True), (False, False), (False, False), (True, False), (True, False)])
        lines = [json.loads(line) for line in (root / "slice/results.jsonl").read_text().splitlines()]
        summaries = {line["family"]: line for line in lines if line["kind"] == "summary"}
        counts = {family: (s["tasks"], s["bad_calls"], s["overflows"], s["ran_to_end"]) for family, s in summaries.items()}
        self.assertEqual(counts, {"needle_retention": (3, 2, 1, 2), "kv_store": (1, 0, 0, 1),
                                  "log_triage": (2, 0, 2, 0), "overall": (6, 2, 3, 3)})
        # `reward` stays the mean over every task; the new mean is over the episodes that ran to the end.
        needle, finished = rows[:3], rows[2]
        self.assertEqual(finished["reward"], 1)  # every needle is in a context that never edited
        self.assertGreater(needle[0]["reward"] + needle[1]["reward"], 0)
        self.assertAlmostEqual(summaries["needle_retention"]["reward"], sum(r["reward"] for r in needle) / 3)
        self.assertLess(summaries["needle_retention"]["reward"], 1)
        self.assertEqual(summaries["needle_retention"]["reward_ran_to_end"], 1)
        self.assertEqual(summaries["kv_store"]["reward_ran_to_end"], rows[3]["reward"])
        self.assertIsNone(summaries["log_triage"]["reward_ran_to_end"])
        self.assertAlmostEqual(summaries["overall"]["reward"], sum(r["reward"] for r in rows) / 6)
        self.assertAlmostEqual(summaries["overall"]["reward_ran_to_end"], sum(r["reward"] for r in rows[1:4]) / 3)
        self.assertGreater(summaries["overall"]["reward_ran_to_end"], summaries["overall"]["reward"])

    def test_summary_rows_sum_the_cut_replies_and_the_landed_edits(self):
        # The model's own counter of replies cut at the cap, and the edits that landed in the context, per family and overall.
        class Cut(score.ContextStub):  # edits every turn; carries the counter a `LocalModel` keeps
            def __init__(self, cut):
                self.truncated_calls = cut

        root, families = two_task_root()
        models = iter([Cut(3), Cut(4)])
        with patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families):
            rows = score_slice(root / "slice", lambda: next(models), model_name="stub", revision=None,
                               mode="context", counter=count)
        self.assertEqual([row["tokens"]["truncated_calls"] for row in rows], [3, 4])
        self.assertTrue(all(row["context_edits"] > 0 for row in rows))
        self.assertNotEqual(rows[0]["context_edits"], rows[1]["context_edits"])  # An overall that sums, not repeats.
        lines = [json.loads(line) for line in (root / "slice/results.jsonl").read_text().splitlines()]
        summaries = {line["family"]: line for line in lines if line["kind"] == "summary"}
        self.assertEqual({f: (s["truncated_calls"], s["context_edits"]) for f, s in summaries.items()},
                         {"kv_store": (3, rows[0]["context_edits"]), "log_triage": (4, rows[1]["context_edits"]),
                          "overall": (7, rows[0]["context_edits"] + rows[1]["context_edits"])})

    def test_a_model_without_the_counter_cut_no_replies_and_a_run_that_never_edited_landed_no_edits(self):
        root, families = two_task_root()
        with patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families):
            score_slice(root / "slice", lambda: stub_model, model_name="stub", revision=None)
        for line in (json.loads(l) for l in (root / "slice/results.jsonl").read_text().splitlines()):
            if line["kind"] == "summary":
                self.assertEqual((line["truncated_calls"], line["context_edits"]), (0, 0))

    def sandbox_slice(self, fails, *, settle=False, after=0, models=(score.ContextStub, score.ContextStub)):
        """A two-task context slice whose `fails` worker starts after the first `after` are bubblewrap's gVisor flake, as in
        `test_context_env`'s retry test (`settle`: after one made first, as `score.main` does), each task's model the next of
        `models`, and the summary line of its `results.jsonl`."""
        popen = subprocess.Popen
        flake = [sys.executable, "-S", "-c", "import sys; sys.exit('bwrap: loopback: Failed RTM_NEWADDR: No such file or directory')"]
        starts = []

        def start(command, **kwargs):
            starts.append(command)
            return popen(flake if after < len(starts) <= after + fails else command, **kwargs)
        root, families = two_task_root()
        models = iter(models)
        code_runner.bwrap_version()  # Read before `Popen` is patched.
        code_runner.CodeRunner.take_start_retries()  # Count from none: the starts of other tests are not these rows'.
        with patch("code_runner.subprocess.Popen", side_effect=start), patch("code_runner.time.sleep"), \
                patch.object(code_runner, "ISOLATION", "bwrap"), patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families):
            if settle:
                self.assertEqual(code_runner.settle("bwrap", root / "cells"), "bwrap")
            rows = score_slice(root / "slice", lambda: next(models)(), model_name="stub", revision=None, mode="context", counter=count)
        lines = [json.loads(line) for line in (root / "slice/results.jsonl").read_text().splitlines()]
        return rows, next(line for line in lines if line["kind"] == "summary" and line["family"] == "overall")

    def counts(self, rows):
        return [(row["worker_restarts"], row["worker_start_failures"], row["worker_start_retries"]) for row in rows]

    def test_a_row_counts_the_worker_start_that_failed_three_times_and_reached_the_model(self):
        rows, overall = self.sandbox_slice(3)  # The first cell's worker: 3 starts, none ready. The next cell's starts.
        self.assertEqual(self.counts(rows), [(1, 1, 2), (0, 0, 0)])
        self.assertEqual((overall["worker_restarts"], overall["worker_start_failures"], overall["worker_start_retries"]), (1, 1, 2))
        self.assertEqual(overall["bad_calls"], 0)  # Not a rejected call: the model's call ran, and the host's worker did not start.
        rows, overall = self.sandbox_slice(3, after=1)  # The second task's worker: the overall is the sum of both rows, not the first's.
        self.assertEqual(self.counts(rows), [(0, 0, 0), (1, 1, 2)])
        self.assertEqual((overall["worker_restarts"], overall["worker_start_failures"], overall["worker_start_retries"]), (1, 1, 2))

    def test_a_row_counts_a_worker_that_exited_mid_cell_as_a_restart_and_not_a_failed_start(self):
        class Exits(score.ContextStub):  # Its first cell ends the worker as the sandbox's own trouble would, then the stub goes on.
            def __call__(self, messages):
                if not any(message["role"] == "tool" for message in messages):
                    return {"name": "run_code", "arguments": {"code": "import os; os._exit(0)"}}
                return super().__call__(messages)
        rows, overall = self.sandbox_slice(0, models=(score.ContextStub, Exits))  # The second task's, as the sum must show.
        self.assertEqual(self.counts(rows), [(0, 0, 0), (1, 0, 0)])
        self.assertEqual((overall["worker_restarts"], overall["worker_start_failures"], overall["worker_start_retries"]), (1, 0, 0))
        self.assertEqual(overall["bad_calls"], 0)

    def test_a_row_counts_a_worker_start_made_again_and_settles_too(self):
        rows, overall = self.sandbox_slice(1)  # The first start fails, the second is ready: the model never sees it.
        self.assertEqual(self.counts(rows), [(0, 0, 1), (0, 0, 0)])
        self.assertEqual((overall["worker_restarts"], overall["worker_start_failures"], overall["worker_start_retries"]), (0, 0, 1))
        rows, overall = self.sandbox_slice(1, settle=True)  # Settle's retry comes before any row: the first row takes it.
        self.assertEqual(self.counts(rows), [(0, 0, 1), (0, 0, 0)])
        self.assertEqual(overall["worker_start_retries"], 1)

    def test_a_context_row_names_the_cell_mode_and_the_bubblewrap_version(self):
        version = subprocess.run(["/usr/bin/bwrap", "--version"], capture_output=True, text=True).stdout.strip()
        self.assertRegex(version, r"^bubblewrap \d+\.\d+\.\d+$")
        rows, overall = self.sandbox_slice(0)
        self.assertEqual([row["sandbox"] for row in rows] + [overall["sandbox"]], [{"mode": "bwrap", "bwrap_version": version}] * 3)
        self.assertEqual((overall["worker_restarts"], overall["worker_start_failures"], overall["worker_start_retries"]), (0, 0, 0))
        with patch.object(code_runner, "ISOLATION", "local"):  # The bubblewrap that is installed is not what a local cell ran in.
            self.assertEqual(code_runner.sandbox(), {"mode": "local", "bwrap_version": None})
        root, families = two_task_root()
        with patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families):  # A baseline has no cell.
            rows = score_slice(root / "baseline", lambda: stub_model, model_name="stub", revision=None)
        self.assertEqual([row["sandbox"] for row in rows], [None, None])

    def test_a_bubblewrap_version_that_does_not_decode_is_none(self):
        self.addCleanup(code_runner.bwrap_version.cache_clear)  # The next read is the real one again.
        code_runner.bwrap_version.cache_clear()
        with patch("code_runner.subprocess.run", side_effect=UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")):
            self.assertIsNone(code_runner.bwrap_version())

    def test_the_command_asks_every_reply_for_the_reserve_and_every_row_says_the_cap(self):
        # The cap of every row before this was 1,024 and no row said so. 2,048 is `halo.RESERVE`, ContextBench's reserve.
        root, families = two_task_root()
        sent = []

        def transport(model, path, payload):
            tokens = sum(len(m["content"]) // 3 for m in payload["messages"]) + 16
            if path == "/tokenize":
                return {"count": tokens}
            sent.append(payload)
            return {"choices": [{"finish_reason": "stop", "message": {
                "content": stub_model(payload["messages"])}}],
                "usage": {"prompt_tokens": tokens, "completion_tokens": 5}}

        with patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families), \
                patch.object(LocalModel, "post", transport):
            main(["--out", str(root / "run")])
        self.assertGreater(len(sent), 4)
        self.assertEqual({payload["max_tokens"] for payload in sent}, {2048})
        lines = [json.loads(line) for line in (root / "run/results.jsonl").read_text().splitlines()]
        self.assertEqual([line["kind"] for line in lines], ["task"] * 2 + ["summary"] * 3)
        self.assertEqual({line["reply_cap"] for line in lines}, {2048})
        # A stub run makes no request, and its rows say the same cap: it is the harness's, not the stub's.
        with patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families):
            score.main(["--stub", "--mode", "context", "--out", str(root / "stub")])
        lines = [json.loads(line) for line in (root / "stub/results.jsonl").read_text().splitlines()]
        self.assertEqual({line["reply_cap"] for line in lines}, {2048})


class SamplingTests(unittest.TestCase):
    """--temperature and --sample-seed: sent with every request, recorded on every row."""

    def two_tasks(self):
        root = scratch()
        split = json.loads((ROOT / "split.json").read_text())
        split["development"]["tasks"] = [{"family": "kv_store", "seed": 3000},
                                         {"family": "log_triage", "seed": 3012}]
        (root / "split.json").write_text(json.dumps(split))
        return root, {"kv_store": dict(records=2, queries=1),
                      "log_triage": dict(lines=40, lines_per_batch=20, queries=2)}

    def test_the_command_sends_them_with_every_request_and_every_row_records_them(self):
        root, families = self.two_tasks()
        sent = []

        def transport(model, path, payload):
            tokens = sum(len(m["content"]) // 3 for m in payload["messages"]) + 16
            if path == "/tokenize":
                return {"count": tokens}
            sent.append(payload)
            return {"choices": [{"finish_reason": "stop", "message": {
                "content": stub_model(payload["messages"])}}],
                "usage": {"prompt_tokens": tokens, "completion_tokens": 5}}

        for name, args, sampling in (("sampled", ["--temperature", "0.7", "--sample-seed", "5"], (0.7, 5)),
                                     ("default", [], (0, 0))):
            sent.clear()
            with patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families), \
                    patch.object(LocalModel, "post", transport):
                main(["--out", str(root / name), *args])
            self.assertGreater(len(sent), 4)
            for payload in sent:
                self.assertEqual((payload["temperature"], payload["seed"]), sampling)
                self.assertEqual(list(payload), ["model", "messages", "temperature", "seed", "max_tokens"])
            lines = [json.loads(line) for line in (root / name / "results.jsonl").read_text().splitlines()]
            self.assertEqual([line["kind"] for line in lines], ["task"] * 2 + ["summary"] * 3)
            for line in lines:
                self.assertEqual((line["temperature"], line["sample_seed"]), sampling)
                self.assertEqual([type(line["temperature"]), type(line["sample_seed"])], [type(v) for v in sampling])

    def test_a_stub_run_records_what_was_asked_and_a_run_without_it_records_greedy(self):
        root, families = self.two_tasks()
        for name, args, sampling in (("asked", ["--temperature", "1.5", "--sample-seed", "9"], (1.5, 9)),
                                     ("none", [], (0, 0))):
            with patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families):
                score.main(["--stub", "--out", str(root / name), *args])
            lines = [json.loads(line) for line in (root / name / "results.jsonl").read_text().splitlines()]
            self.assertEqual(len(lines), 5)
            for line in lines:
                self.assertEqual((line["temperature"], line["sample_seed"]), sampling)

    def test_a_temperature_or_seed_that_is_not_a_number_in_range_is_a_usage_error_and_makes_nothing(self):
        out = scratch() / "never"
        for args in (["--temperature", "-1"], ["--temperature", "nan"], ["--temperature", "inf"],
                     ["--temperature", "hot"], ["--temperature", ""], ["--sample-seed", "1.5"],
                     ["--sample-seed", "-1"], ["--sample-seed", "x"], ["--sample-seed", str(2**63)]):
            with self.subTest(args=args):
                with self.assertRaises(SystemExit) as stopped, contextlib.redirect_stderr(io.StringIO()):
                    score.main(["--stub", "--out", str(out), *args])
                self.assertEqual(stopped.exception.code, 2)
                self.assertFalse(out.exists())
        # The edges are fine: greedy by hand, and the largest seed the server takes.
        with patch.object(score, "score_slice") as run:
            score.main(["--stub", "--out", str(out), "--temperature", "0", "--sample-seed", str(2**63 - 1)])
        self.assertEqual((run.call_args.kwargs["temperature"], run.call_args.kwargs["sample_seed"]), (0, 2**63 - 1))


class FreshSeedCommandTests(unittest.TestCase):
    def test_fresh_no_tool_keeps_history_and_stops_at_the_wall_without_harness_text(self):
        asked, out = [], scratch() / "no-tool"

        def model(messages):
            asked.append(json.loads(json.dumps(messages)))
            return ADVANCE_MARKER

        row = run_episode(**score.fresh_tasks(7)[0], model=model, out_dir=out, evaluation=True)
        self.assertEqual(row["terminated_by"], "budget_wall")
        self.assertEqual((row["split"], row["interface"], row["grader_valid"]), ("fresh", "text", 1))
        self.assertNotIn("compactions", row)
        self.assertGreater(row["overflow"]["tokens"] + score.RESERVE, score.WINDOW)
        self.assertEqual((row["n_turns"], row["n_ops"]), (len(asked) + 1, len(asked) + 1))
        for before, after in zip(asked, asked[1:]):
            self.assertEqual(after[:-1], before + [{"role": "assistant", "content": ADVANCE_MARKER}])
        self.assertEqual({path.name for path in out.iterdir()}, {"instance", "contextbench_harness"})

    def test_baseline_reply_overflow_keeps_the_reply_and_is_graded_at_the_wall(self):
        reply = "x" * 100000
        row = run_episode(**score.fresh_tasks(7)[0], model=lambda messages: reply,
                          out_dir=scratch() / "reply-wall", evaluation=True, parameters=dict(records=2, queries=1))
        self.assertEqual((row["terminated_by"], row["grader_valid"], row["n_ops"]), ("budget_wall", 1, 1))
        self.assertEqual((row["overflow"]["step"], row["n_turns"]), (1, 1))
        self.assertGreater(row["overflow"]["tokens"] + score.RESERVE, score.WINDOW)

    def test_seed_conflicts_and_invalid_counts_refuse_before_any_server_or_output(self):
        out = scratch() / "never"
        cases = [(["--seed", "1", *other], "--seed cannot be combined") for other in
                 (["--split", "development"], ["--split", "held_out"], ["--split", "train"],
                  ["--only", "kv_store:3000"])]
        cases += [(["--per-family", "2"], "--per-family requires --seed"),
                  (["--seed", "1", "--per-family", "0"], "at least 1"),
                  (["--seed", "1", "--per-family", "-1"], "at least 1"),
                  (["--seed", "bad"], "invalid int value")]
        with patch.object(score, "read_server") as server, patch.object(score, "score_slice") as scored:
            for args, message in cases:
                with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()) as err:
                    with self.assertRaises(SystemExit) as stop:
                        score.main(["--out", str(out), *args])
                    self.assertEqual(stop.exception.code, 2)
                    self.assertIn(message, err.getvalue())
                    self.assertFalse(out.exists())
            server.assert_not_called()
            scored.assert_not_called()

    def test_baseline_seed_reuses_the_slice_and_has_no_tool_or_wording(self):
        with patch.object(score, "score_slice") as scored:
            main(["--mode", "baseline", "--out", str(scratch() / "split")])
            split = scored.call_args
            main(["--mode", "baseline", "--seed", "7", "--out", str(scratch() / "fresh")])
            fresh = scored.call_args
        for key in split.kwargs.keys() - {"condition", "split", "tasks"}:
            self.assertEqual(fresh.kwargs[key], split.kwargs[key], key)
        self.assertEqual(fresh.kwargs["tasks"], score.fresh_tasks(7))
        self.assertEqual(fresh.kwargs["split"], "fresh")
        self.assertEqual(fresh.kwargs["condition"], {**split.kwargs["condition"], "eval_seed": 7, "per_family": 1})
        model = fresh.args[1]()
        self.assertIsNone(model.tools)
        self.assertFalse(model.thinking)
        self.assertEqual(model.reserve, score.RESERVE)

    def test_baseline_refuses_wording_even_with_a_seed(self):
        with patch.object(score, "score_slice") as scored, patch.object(score, "read_server") as server:
            for seed in ([], ["--seed", "7"]):
                with self.subTest(seed=seed), contextlib.redirect_stderr(io.StringIO()) as err:
                    with self.assertRaises(SystemExit) as stop:
                        score.main(["--stub", "--mode", "baseline", *seed, "--wording", "missing.json",
                                    "--out", str(scratch() / "never")])
                    self.assertEqual(stop.exception.code, 2)
                    self.assertIn("--wording applies to --mode context only", err.getvalue())
            scored.assert_not_called()
            server.assert_not_called()

    def test_fresh_baseline_first_requests_keep_contextbench_text(self):
        expected = ["926d04151598d6385b14584bdc7c029dc11b4285820a0eab7ffea8231fabfc0e",
                    "863ef1faa78ddc59add2f1e30ca93563c3cf18aeac707b3e61bfae1027414aac",
                    "519288d93a43a8c3eaebb188592c2abbd6491c9f48c94fcf3554204243bb9a61",
                    "0b0bc9cd862c16f4caa31ad86d80b179d6eee9d459749c5895f786e50851351b"]
        for task, digest in zip(score.fresh_tasks(7), expected):
            with self.subTest(family=task["family"]):
                messages = first_request("baseline", **task, evaluation=True)
                self.assertEqual(sha256(messages), digest)
                self.assertEqual(messages[0]["content"], DEFAULT_SYSTEM_PROMPT)
                self.assertEqual(len(messages), 3)  # System, instruction, first input; no guide or reminder.

    def test_fresh_baseline_writes_text_task_and_summary_rows(self):
        out, tasks = scratch() / "score", score.fresh_tasks(7)[:1]
        with patch.object(score, "fresh_tasks", return_value=tasks), \
                patch.object(score, "PARAMETERS", {"kv_store": dict(records=2, records_per_chunk=2, value_words=2, queries=1)}):
            score.main(["--stub", "--seed", "7", "--mode", "baseline", "--out", str(out)])
        rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 3)  # Task, family summary, overall summary, all from the existing writer.
        for row in rows:
            self.assertEqual((row["mode"], row["split"], row["interface"]), ("baseline", "fresh", "text"))
            self.assertEqual((row["window"], row["usable_window"], row["reply_cap"]),
                             (score.WINDOW, score.WINDOW - score.RESERVE, score.RESERVE))
            self.assertIsNone(row["wording"])
            self.assertIsNone(row.get("context_counter"))

    def test_any_cli_seed_stays_off_every_list_and_uses_the_existing_evaluation_fence(self):
        data = json.loads((ROOT / "split.json").read_text())
        listed = {*data["release_seeds"], *data["train"]["seeds"], *data["held_out"]["seeds"],
                  *(task["seed"] for task in data["development"]["tasks"])}
        with patch.object(score, "score_slice") as scored:
            for seed in (0, 1, 2, 3, -1, 2**40, *sorted(listed)):
                with self.subTest(seed=seed):
                    score.main(["--stub", "--seed", str(seed), "--per-family", "2", "--out", str(scratch() / "out")])
                    call = scored.call_args.kwargs
                    self.assertEqual((call["split"], call["mode"], len(call["tasks"])), ("fresh", "context", 8))
                    for task in call["tasks"]:
                        self.assertNotIn(task["seed"], listed)
                        self.assertEqual(score.admitted(task["family"], task["seed"], evaluation=True), "fresh")
                        with self.assertRaises(ValueError):
                            score.admitted(task["family"], task["seed"])

    def test_seed_preserves_the_served_model_wording_thinking_and_counters(self):
        folder = adapter_folder()
        wording = ROOT / "wording" / "general-recipe.json"
        options = ["--mode", "context", "--wording", str(wording), "--thinking", "--adapter", str(folder),
                   "--adapter-check", json.dumps(CHECK), "--endpoint", "http://127.0.0.1:12345",
                   "--temperature", "0.7", "--sample-seed", "2", *VLLM[:-1], '{"enable_thinking": true}']
        with patch.object(score, "score_slice") as scored, patch.object(token_count, "qwen_counter", return_value=count):
            try:
                main([*options, "--out", str(scratch() / "split")])
                split = scored.call_args
                main([*options, "--seed", "3", "--per-family", "2", "--out", str(scratch() / "fresh")])
                fresh = scored.call_args
                for key in split.kwargs.keys() - {"condition", "split", "tasks"}:
                    self.assertEqual(fresh.kwargs[key], split.kwargs[key], key)
                self.assertEqual(fresh.kwargs["condition"], {**split.kwargs["condition"], "eval_seed": 3, "per_family": 2})
                self.assertEqual((fresh.kwargs["reserve"], fresh.kwargs["counter"]), (THINKING_RESERVE, count))
                self.assertEqual(vars(fresh.args[1]()), vars(split.args[1]()))
            finally:
                score.use_wording(None)


# The requests `score.main` sends before the first reply, without the removed fold's redundant counts,
# with the model Qwen3-4B, as the sha256 of each body, `json.dumps(payload)`
# (the stand-in counter: a third of a message's characters). The model's name is in every body: the tests below put back the
# old model's name (OLD_NAME) in place of the id the server lists now, the one difference.
BASELINE_REQUESTS_BEFORE = {
    ("baseline", ()): ["68b88820da50325a93214da246f09658edb33c77ee45def9810bc68a0be9e5d5",
                       "68b88820da50325a93214da246f09658edb33c77ee45def9810bc68a0be9e5d5",
                       "45f37cc696596a2d46f4d51a4d234048ee13bd0654d48d3e5453f86c806dabd8"],
}
# The same two requests in context mode as this head sends them: ContextBench's system prompt as the system message, the
# reminder section and the guide after it, the instruction, and the tool. The bodies of an earlier head differ in the
# system message, the reminders, the guide or the tool, so no row from before is comparable.
CONTEXT_REQUESTS = {
    ("context", ()): ["35db9ce55c4292174e2d0f2a80a9a580f1274512c5e21ce713b007876fa21123",
                      "ad5b57b5c31588c4e149078ddf6353b5b28369ce3ae40dd1e32f6424a22fe986"],
    ("context", ("--temperature", "0.7", "--sample-seed", "3")): [
        "35db9ce55c4292174e2d0f2a80a9a580f1274512c5e21ce713b007876fa21123",
        "60ffcd5d6367b49a5b36ad93314970627c98e745b03bd0e7be124f7b3ef29a84"],
}


class AdapterTests(unittest.TestCase):
    """--adapter: every request names it and every row records it; without it nothing a request says changes."""

    def requests(self, mode, *args, stop=None):
        """What `score.main` sends the server from the first development task: (path, body) in order, until the first
        chat request when `stop`, else until the two-task slice ends."""
        root, families = two_task_root()
        sent = []

        def transport(model, path, payload):
            sent.append((path, payload))
            tokens = sum(len(m["content"]) // 3 for m in payload["messages"]) + 16
            if path == "/tokenize":
                return {"count": tokens}
            if stop:
                raise Asked
            return {"choices": [{"finish_reason": "stop", "message": {
                "content": stub_model(payload["messages"])}}],
                "usage": {"prompt_tokens": tokens, "completion_tokens": 5}}

        with patch.object(LocalModel, "post", transport), patch.object(token_count, "qwen_counter", lambda thinking: count):
            with contextlib.suppress(Asked):
                if stop:
                    main(["--mode", mode, "--out", str(scratch() / "out"), *args])
                else:
                    with patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families):
                        main(["--mode", mode, "--out", str(root / "out"), *args])
        return sent, root

    def test_without_an_adapter_the_requests_before_the_first_reply_are_the_pinned_ones_in_both_modes(self):
        for (mode, args), expected in {**BASELINE_REQUESTS_BEFORE, **CONTEXT_REQUESTS}.items():
            with self.subTest(mode=mode, args=args):
                sent, _ = self.requests(mode, *args, stop=True)
                # The one substitution: the model's name is the id the server lists now, and was the old model's then.
                self.assertEqual([hashlib.sha256(json.dumps({**payload, "model": OLD_NAME}).encode()).hexdigest()
                                  for _, payload in sent], expected)
                self.assertEqual({payload["model"] for _, payload in sent}, {"/model"})

    def test_with_an_adapter_every_chat_and_count_request_names_it_and_says_nothing_else_differently(self):
        folder = adapter_folder()
        for mode in ("baseline", "context"):
            with self.subTest(mode=mode):
                plain, _ = self.requests(mode)
                served, root = self.requests(mode, "--adapter", str(folder), "--adapter-check", json.dumps(CHECK))
                self.assertGreater(len(plain), 8)
                self.assertEqual({path for path, _ in served}, {"/tokenize", "/v1/chat/completions"})
                self.assertEqual({payload["model"] for _, payload in plain}, {"/model"})  # The id the server lists.
                self.assertEqual({payload["model"] for _, payload in served}, {"halo-adapter"})
                # The same requests, key for key, in the same order, with the one name changed.
                self.assertEqual([(path, list(payload), {k: v for k, v in payload.items() if k != "model"})
                                  for path, payload in served],
                                 [(path, list(payload), {k: v for k, v in payload.items() if k != "model"})
                                  for path, payload in plain])
                # The rows say it is the base model, at its revision, and which adapter.
                lines = [json.loads(line) for line in (root / "out/results.jsonl").read_text().splitlines()]
                self.assertEqual({(line["model"], line["revision"]) for line in lines if line["kind"] == "task"},
                                 {(token_count.MODEL, token_count.REVISION)})
                self.assertEqual({(line["adapter"], line["adapter_sha256"], json.dumps(line["adapter_check"])) for line in lines},
                                 {(str(folder), hashlib.sha256(b"stand-in weights").hexdigest(), json.dumps(CHECK))})

    def test_every_task_row_and_summary_row_records_the_adapter_path_weights_sha256_and_check_or_null(self):
        folder = adapter_folder(weights=b"these bytes are the weights")
        sha = hashlib.sha256(b"these bytes are the weights").hexdigest()
        for mode in ("baseline", "context"):
            for name, adapter, expected in (("adapter", lora.read(folder, CHECK), (str(folder), sha, None, CHECK)),
                                            ("none", NO_ADAPTER, (None, None, None, None))):
                with self.subTest(mode=mode, name=name):
                    root, families = two_task_root()
                    with patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families):
                        score_slice(root / "slice", lambda: stub_model, model_name="stub", revision=None, mode=mode,
                                    counter=count if mode == "context" else None, adapter=adapter)
                    lines = [json.loads(line) for line in (root / "slice/results.jsonl").read_text().splitlines()]
                    self.assertEqual([line["kind"] for line in lines], ["task"] * 2 + ["summary"] * 3)
                    for line in lines:
                        self.assertEqual((line["adapter"], line["adapter_sha256"], line["adapter_gguf_sha256"],
                                          line["adapter_check"]), expected)
        self.assertEqual(NO_ADAPTER, {"adapter": None, "adapter_sha256": None, "adapter_gguf_sha256": None, "adapter_check": None})

    def test_the_rows_hash_the_weights_by_name_and_a_link_to_the_folder_is_recorded_resolved(self):
        folder = adapter_folder(weights=b"a")
        (folder / "adapter_model.bin").write_bytes(b"not these")  # vLLM would read it only if the safetensors were absent
        link = scratch() / "link"
        link.symlink_to(folder)
        self.assertEqual(lora.read(link), {"adapter": str(folder), "adapter_sha256": hashlib.sha256(b"a").hexdigest(),
                                           "adapter_gguf_sha256": None, "adapter_check": None})

    def test_an_adapter_the_server_could_not_serve_is_a_usage_error_and_makes_nothing(self):
        out = scratch() / "never"
        for folder in (scratch() / "no-such-adapter", adapter_folder(r=128), adapter_folder(peft_type="IA3"),
                       adapter_folder(base_model_name_or_path="/hub/snapshots/" + "0" * 40), adapter_folder(weights=None)):
            with self.subTest(folder=folder.name):
                with self.assertRaises(SystemExit) as stopped, contextlib.redirect_stderr(io.StringIO()) as said:
                    main(["--out", str(out), "--adapter", str(folder), "--adapter-check", json.dumps(CHECK)])
                self.assertEqual(stopped.exception.code, 2)
                self.assertIn(f"adapter {folder}: ", said.getvalue())
                self.assertFalse(out.exists())

    def test_a_stub_asks_no_server_so_it_takes_no_adapter_and_an_adapter_and_its_check_go_together(self):
        out = scratch() / "never"
        for args, said in ((["--stub", "--adapter", str(adapter_folder())], "--stub asks no server"),
                           (["--adapter-check", json.dumps(CHECK)], "--adapter goes with --adapter-check"),
                           (["--adapter", str(adapter_folder()), *VLLM], "--adapter goes with --adapter-check")):
            with self.subTest(args=args):
                with self.assertRaises(SystemExit) as stopped, contextlib.redirect_stderr(io.StringIO()) as error:
                    main(["--out", str(out), *args])
                self.assertEqual(stopped.exception.code, 2)
                self.assertIn(said, error.getvalue())
                self.assertFalse(out.exists())

    def test_an_adapter_the_server_does_not_list_is_refused_before_any_task(self):
        root, families = two_task_root()
        for facts in ({"adapters": {}}, {"adapters": {lora.NAME: "another"}}):
            with self.subTest(facts=facts), patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families), \
                    patch.object(score, "read_server", lambda endpoint, engine: {**server_facts(endpoint, engine), **facts}):
                with self.assertRaises(SystemExit) as stopped, contextlib.redirect_stderr(io.StringIO()) as error, \
                        patch.dict(os.environ, {token_count.ROOT_VARIABLE: str(model_root())}):
                    score.main(["--out", str(root / "never"), "--adapter", str(adapter_folder()),
                                "--adapter-check", json.dumps(CHECK), *VLLM])
                self.assertEqual(stopped.exception.code, 2)
                self.assertIn(f"does not list {lora.NAME} as an adapter", error.getvalue())
                self.assertFalse((root / "never").exists())


class Asked(Exception):
    pass


def stub_episode_requests(mode, *args):
    """Every request `score.main` sends a stand-in server for the two-task slice, (path, body) in order, the replies in
    context mode being `ContextStub`'s (a `run_code` call, then the marker) so the later requests carry calls and their
    results. The count is a third of the characters of the messages."""
    root, families = two_task_root()
    sent, cell = [], score.ContextStub()

    def transport(model, path, payload):
        sent.append((path, json.loads(json.dumps(payload))))
        tokens = sum(len(m["content"]) // 3 for m in payload["messages"]) + 16
        if path == "/tokenize":
            return {"count": tokens}
        reply = cell(payload["messages"]) if mode == "context" else stub_model(payload["messages"])
        message = ({"content": reply} if isinstance(reply, str) else {"content": None, "tool_calls": [{
            "id": f"call-{len(sent)}", "type": "function",
            "function": {"name": "run_code", "arguments": json.dumps(reply["arguments"])}}]})
        return {"choices": [{"finish_reason": "stop" if isinstance(reply, str) else "tool_calls", "message": message}],
                "usage": {"prompt_tokens": tokens, "completion_tokens": 5}}

    with patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families), \
            patch.object(LocalModel, "post", transport), patch.object(token_count, "qwen_counter", lambda thinking: count):
        main(["--mode", mode, "--out", str(root / "out"), *args])
    return sent


def first_request(mode, family, seed, **episode):
    """What the model is sent first, at the default parameters (the task whole); the episode stops there."""
    seen = []

    def model(messages):
        seen.append(json.loads(json.dumps(messages)))
        raise Asked

    with contextlib.suppress(Asked):
        run_episode(family, seed, model, scratch() / "first", mode=mode,
                    counter=count if mode == "context" else None, **episode)
    return seen[0]


def sha256(request):
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


def two_task_root():
    root = scratch()
    split = json.loads((ROOT / "split.json").read_text())
    split["development"]["tasks"] = [{"family": "kv_store", "seed": 3000},
                                     {"family": "log_triage", "seed": 3012}]
    (root / "split.json").write_text(json.dumps(split))
    return root, {"kv_store": dict(records=2, queries=1),
                  "log_triage": dict(lines=40, lines_per_batch=20, queries=2)}


# The first request of each family's first development task at an earlier head, in baseline mode (kv_store 3000, log_triage
# 3012, needle_retention 3022), `count` as the counter. `first_request` above built them. Context mode's no longer match:
# its first request changed with the system prompt ("ContextBench's own system prompt").
BASELINE_FIRST_REQUESTS = {
    ("baseline", "kv_store"): "e6e622953cc06ee71bb1865455ae2ae7a81fc27b1bc681b31081e996ad02981d",
    ("baseline", "log_triage"): "d9ec70e02c032b6c317915a42aa86b9479a46f2e173a9d596a974628bae3ae32",
    ("baseline", "needle_retention"): "92e47b43c0f4b14dcc04c2477fe2ae7c8dd44a51dcf8f732ab0acb77ef7c90a1",
}
SEEDS = {"kv_store": 3000, "log_triage": 3012, "needle_retention": 3022}


# Every request `stub_episode_requests` sends at this head, with no --gguf: how many, the first, the first chat request and
# the sha256 of all their sha256 (one per `json.dumps([path, body])`, in order). Baseline omits the removed fold's
# redundant counts; its chat bodies and the context pins are unchanged.
STUB_EPISODE_REQUESTS = {
    ("baseline", ()): (24, "7030d7712e4de3a8e47f1a804c8721a0758d43840214556b900c21f235253d92",
                       "782276acc1fd3b8f17823033de818eeb4a2875eab93d567d09f398f090f7e9e5",
                       "db3a49a845c009010416195aa8590f2fc19ed198a7dffc2183951e5b18b8e9d5"),
    ("baseline", ("--temperature", "0.7", "--sample-seed", "3")): (
        24, "7030d7712e4de3a8e47f1a804c8721a0758d43840214556b900c21f235253d92",
        "b9d1fb60204a2aa23cc059ce377739fcdc9f11bebe8c06bef4049754a97baa4f",
        "9f011054006ff5b6f23c90159b7163277911ededbaf879c1566606657d9aa66e"),
    ("context", ()): (24, "647c89f24b74942aaabaeb6fcf0feb29b0f554ea87bf03dd52e0589ecff55c57",
                      "bd3edf45b9a3daf034a72c5836f213dcb60df6af150d3ed642bbbada2df561a6",
                      "4489f618189f736f8e337c938a01f9163b95608cf6a3913911aef0dc62ab7674"),
    ("context", ("--temperature", "0.7", "--sample-seed", "3")): (
        24, "647c89f24b74942aaabaeb6fcf0feb29b0f554ea87bf03dd52e0589ecff55c57",
        "5637c9e62c9ace27e7851d1beda425f1784e088139a49476f5810cee66bd4771",
        "e4ec02353ff0a18268822511ebb284b714d59f635f364da2e99ff3ed5e01007a"),
}
IMAGE = "ghcr.io/ggml-org/llama.cpp@sha256:" + "ab" * 32


# The requests of LlamaTests' two-task llama.cpp run (`run_main` with --gguf, answered ADVANCE_MARKER) at 7b898d0, the head
# before llama.cpp took an adapter: how many, and the sha256 of all of them in order as JSON. Baseline now omits
# the removed fold's redundant counts; its chat bodies and the context pin are unchanged.
LLAMA_REQUESTS = {"baseline": (42, "e046d9084f21f1f25a23c9338d8b13ce128e38dab5ee75ff300ec1726f59786d"),
                  "context": (66, "13ade3f79c998d9748fa9c57cfe5d8d091f5f213caf913687407c0fabeface65")}


class LlamaTests(unittest.TestCase):
    """--gguf: a llama.cpp server counts and answers, every row says so; without it nothing a request says changes."""

    ASKED = ["--llama-image", IMAGE, "--n-cpu-moe", "12", "--kv-type", "f16"]

    def run_main(self, *args, stub=False, server=None, mode="baseline"):
        """`main` over the two-task slice; the rows read back. A run that is not a stub is answered by `server`, a stand-in
        for either engine's: the model's tokenizer is not loaded for llama.cpp, whose server counts, and a third of a
        message's characters counts for vLLM's offline counter."""
        root, families = two_task_root()
        patches = [patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families)]
        if server is not None:
            patches += [patch.object(LocalModel, "post", lambda model, path, payload=None: server(path, payload)),
                        patch.object(token_count, "qwen_counter", side_effect=AssertionError) if "--gguf" in args
                        else patch.object(token_count, "qwen_counter", lambda thinking: count)]
        with contextlib.ExitStack() as stack:
            for each in patches:
                stack.enter_context(each)
            main(["--mode", mode, "--out", str(root / "out"), *(["--stub"] if stub else []), *args])
        return [json.loads(line) for line in (root / "out/results.jsonl").read_text().splitlines()]

    def test_without_gguf_a_stub_episode_sends_the_pinned_requests(self):
        for (mode, args), (n, first, first_chat, everything) in STUB_EPISODE_REQUESTS.items():
            with self.subTest(mode=mode, args=args):
                sent = stub_episode_requests(mode, *args)
                each = [hashlib.sha256(json.dumps([path, {**payload, "model": OLD_NAME}]).encode()).hexdigest()
                        for path, payload in sent]  # The model's name is the one substitution (see OLD_NAME).
                self.assertEqual((len(sent), each[0], hashlib.sha256("\n".join(each).encode()).hexdigest()),
                                 (n, first, everything))
                self.assertEqual(next(h for (path, _), h in zip(sent, each) if path == "/v1/chat/completions"), first_chat)
                # The later requests carry the run_code calls and their results back, and none of vLLM's has a llama.cpp field.
                self.assertEqual({path for path, _ in sent}, {"/tokenize", "/v1/chat/completions"})
                for _, payload in sent:
                    self.assertFalse({"chat_template_kwargs", "top_k", "top_p", "min_p", "content"} & set(payload))
                self.assertEqual(sum(any(m.get("tool_calls") for m in payload["messages"]) for _, payload in sent),
                                 20 if mode == "context" else 0)

    def test_every_row_says_which_server_answered_and_what_it_was_started_with_and_a_stub_says_none_did(self):
        model = gguf_file()
        sha = hashlib.sha256(model.read_bytes()).hexdigest()
        llama = {"engine": "llama.cpp", "engine_version": LLAMA_BUILD, "engine_image": IMAGE,
                 "gguf": [{"name": "model.gguf", "sha256": sha}], "quantisation": "Q4_K_M", "n_cpu_moe": 12,
                 "kv_type": "f16", "thinking": "off", "tool_parser": None, "endpoint_host": "127.0.0.1"}
        vllm = {"engine": "vllm", "engine_version": "0.35.0", "engine_image": VLLM_IMAGE, "gguf": None,
                "quantisation": "bfloat16", "n_cpu_moe": None, "kv_type": "auto", "thinking": "off", "tool_parser": "qwen3_coder",
                "endpoint_host": "127.0.0.1"}
        stub = {"engine": "stub", "engine_version": None, "engine_image": None, "gguf": None, "quantisation": None,
                "n_cpu_moe": None, "kv_type": None, "thinking": None, "tool_parser": None, "endpoint_host": None}
        self.assertEqual(score.STUB, stub)
        for mode in ("baseline", "context"):
            for name, args, expected in (("llama", ["--gguf", str(model), *self.ASKED], llama), ("vllm", [], vllm),
                                         ("stub", [], stub)):
                with self.subTest(mode=mode, name=name):
                    served = Server(llama=name == "llama", reply={"content": ADVANCE_MARKER})
                    lines = self.run_main(*args, mode=mode, stub=name == "stub", server=None if name == "stub" else served)
                    self.assertEqual([line["kind"] for line in lines], ["task"] * 2 + ["summary"] * 3)
                    for line in lines:
                        self.assertEqual({key: line[key] for key in expected}, expected)
                    # The summary rows count what every call checked, and a server that counts as it renders mismatches none.
                    self.assertEqual({(line["count_mismatches"], line["thinking_replies"])
                                      for line in lines if line["kind"] == "summary"}, {(0, 0)})
        # `thinking` is read off the switch the server is given: another switch is said as it is, not as "off".
        self.assertEqual((score.thinking({"enable_thinking": False}), score.thinking({"enable_thinking": True}),
                          score.thinking({})), ("off", '{"enable_thinking": true}', "{}"))

    def test_thinking_off_the_first_request_of_an_episode_is_the_one_28a1ebc_sent(self):
        # kv_store at the first training seed: the count and the chat request before the first reply, as the sha256 of the
        # JSON `LocalModel` sends (its keys in their order), byte for byte what 28a1ebc sent.
        sent, host = [], LocalModel(model="stand-in", tools=[TOOL])

        def post(path, payload=None):
            sent.append((path, payload))
            if path == "/tokenize":
                return {"count": count(payload["messages"]) + 16}
            raise Asked
        with patch.object(host, "post", post), contextlib.suppress(Asked):
            run_episode("kv_store", 1000, host, scratch() / "vllm", mode="context", counter=count)
        self.assertEqual([(path, hashlib.sha256(json.dumps(payload).encode()).hexdigest()) for path, payload in sent],
                         [("/tokenize", "077f3696833d51a28585bdbb7e724fb5ca7ba87fae8567b8130f136c77e00edd"),
                          ("/v1/chat/completions", "72e6619daf602aa2b6440260bf7230cffe393f2a63b7a63faa4d27b6614bb463")])

    def test_thinking_on_a_vllm_run_asks_for_the_thinking_reserve_and_says_so_and_a_switch_that_disagrees_is_refused(self):
        on = [*VLLM[:-1], '{"enable_thinking": true}']
        lines = self.run_main(*on, "--thinking", mode="context", server=Server(llama=False, reply={"content": ADVANCE_MARKER}))
        self.assertEqual({(line["thinking"], line["reply_cap"], line["usable_window"]) for line in lines},
                         {('{"enable_thinking": true}', THINKING_RESERVE, score.WINDOW - THINKING_RESERVE)})
        # The request is the one thinking off sends but for its cap: nothing in it says thinking (the server's switch does).
        chat = lambda sent: next(body for path, body in sent if path == "/v1/chat/completions")
        self.assertEqual(json.dumps(chat(stub_episode_requests("context", *on, "--thinking"))),
                         json.dumps({**chat(stub_episode_requests("context")), "max_tokens": THINKING_RESERVE}))
        never = scratch() / "never"
        for args in (on, [*VLLM, "--thinking"], ["--endpoint", "https://host.example", "--thinking"], ["--thinking", "--mode", "baseline"]):
            with self.subTest(args=args), patch.object(score, "read_server", server_facts), \
                    patch.dict(os.environ, {token_count.ROOT_VARIABLE: str(model_root()), "HF_TOKEN": SENTINEL}):
                with self.assertRaises(SystemExit) as stopped, contextlib.redirect_stderr(io.StringIO()):
                    score.main(["--mode", "context", "--out", str(never), *args])
                self.assertEqual(stopped.exception.code, 2)
                self.assertFalse(never.exists())

    def test_thinking_on_a_reply_s_reasoning_leaves_the_context_once_a_user_message_follows_it_as_the_template_drops_it(self):
        def template(messages):
            """The 4B's count as its template renders: ContextBench's, a reasoning counted only after the last user message."""
            last = max(i for i, m in enumerate(messages) if m["role"] == "user")
            return count_tokens([{k: v for k, v in m.items() if k != "reasoning_content" or i > last}
                                 for i, m in enumerate(messages)])[0]

        def before_last_user(messages):
            last = max(i for i, m in enumerate(messages) if m["role"] == "user")
            return [m["reasoning_content"] for m in messages[:last] if "reasoning_content" in m]

        asked = []

        def model(messages):  # Never edits: a cell that prints, then the marker, each reply with its reasoning.
            asked.append(messages)
            thought = {"reasoning": f"Thought {len(asked)}: nothing to fold yet."}
            if messages[-1]["role"] == "tool":
                return {"text": ADVANCE_MARKER, **thought}
            return {"name": "run_code", "arguments": {"code": "print(1)"}, "text": "", **thought}
        out = scratch() / "slice"
        with patch.dict(score.PARAMETERS, {"kv_store": dict(records=2, queries=1)}):
            score_slice(out, lambda: model, model_name="stub", revision=None, mode="context", counter=template,
                        reserve=THINKING_RESERVE, split="train", tasks=[{"family": "kv_store", "seed": 1000}])
        episode = out / "kv_store-1000"
        snapshots = [json.loads(p.read_text()) for p in sorted((episode / "contextbench_harness/context_snapshots").glob("*.json"))]
        transitions = [json.loads(line) for line in (episode / "transitions.jsonl").read_text().splitlines()]
        self.assertGreater(len(snapshots), 1)
        # A turn's second request keeps its call's reasoning, which the template renders; the next chunk's holds none.
        self.assertEqual(asked[1][-2]["reasoning_content"], "Thought 1: nothing to fold yet.")
        self.assertFalse([m for m in asked[2] if "reasoning_content" in m])
        contexts = [*asked, *(s["messages"] for s in snapshots), *(t[k] for t in transitions for k in ("observation", "context"))]
        self.assertEqual([before_last_user(c) for c in contexts], [[]] * len(contexts))
        self.assertEqual([s["tokens"] for s in snapshots], [template(s["messages"]) for s in snapshots])

    def test_a_vllm_row_names_the_model_from_its_folder_the_server_s_id_goes_in_the_requests_and_the_window_is_checked(self):
        server = Server(llama=False, reply={"content": ADVANCE_MARKER})
        lines = self.run_main(server=server)
        self.assertEqual({(line["model"], line["revision"]) for line in lines if line["kind"] == "task"},
                         {(token_count.MODEL, token_count.REVISION)})
        self.assertEqual({payload["model"] for path, payload in server.sent if path == "/v1/chat/completions"}, {"/model"})
        with patch.object(score, "read_server", lambda endpoint, engine: {**server_facts(endpoint, engine), "window": 16384}), \
                patch.dict(os.environ, {token_count.ROOT_VARIABLE: str(model_root())}):
            with self.assertRaises(SystemExit) as stopped, contextlib.redirect_stderr(io.StringIO()) as said:
                score.main(["--out", str(scratch() / "never"), *VLLM])
        self.assertEqual(stopped.exception.code, 2)
        self.assertIn("the server's window is 16384 tokens, not the 32768 this run scores with", said.getvalue())

    def test_a_vllm_row_names_whatever_folder_the_run_read_not_the_one_this_head_names(self):
        other = scratch() / "Other" / "Model-9B" / ("1" * 40)
        with patch.object(token_count, "read_folder", lambda folder=None: other):
            lines = self.run_main(server=Server(llama=False, reply={"content": ADVANCE_MARKER}))
        self.assertNotEqual(("Other/Model-9B", "1" * 40), (token_count.MODEL, token_count.REVISION))
        self.assertEqual({(line["model"], line["revision"]) for line in lines if line["kind"] == "task"},
                         {("Other/Model-9B", "1" * 40)})

    def test_every_row_names_the_sha256_of_the_text_sent_and_a_summary_names_each_of_its_rows_values(self):
        for mode in ("baseline", "context"):
            with self.subTest(mode=mode):
                lines = self.run_main(stub=True, mode=mode)
                tasks = {line["family"]: line["sent_sha256"] for line in lines if line["kind"] == "task"}
                self.assertEqual(set(tasks), {"kv_store", "log_triage"})
                self.assertEqual(len(set(tasks.values())), 2)  # each family's instruction is its own
                self.assertTrue(all(re.fullmatch("[0-9a-f]{64}", value) for value in tasks.values()))
                summaries = {line["family"]: line["sent_sha256"] for line in lines if line["kind"] == "summary"}
                self.assertEqual(summaries, {**tasks, "overall": " | ".join(sorted(tasks.values()))})

    def test_a_llama_cpp_run_counts_with_its_server_turns_thinking_off_and_says_so_on_its_rows(self):
        model = gguf_file(general_name="Qwen-Test-9B", general_file_type=18)
        server = Server(llama=True, reply={"content": ADVANCE_MARKER})
        lines = self.run_main("--gguf", str(model), *self.ASKED, server=server, mode="context")
        tasks = [line for line in lines if line["kind"] == "task"]
        # The row's model is the file's own name, with no revision of ours: the sha256 says which bytes.
        self.assertEqual({(line["model"], line["revision"], line["quantisation"]) for line in tasks},
                         {("Qwen-Test-9B", None, "Q6_K")})
        self.assertEqual({line["context_counter"] for line in tasks},
                         {f"llama.cpp {LLAMA_BUILD} server's own template and tokenizer"})
        paths = [path for path, _ in server.sent]
        self.assertEqual(set(paths), {"/apply-template", "/tokenize", "/v1/chat/completions"})
        # The Environment counts through the server too, far more often than the chat calls, and every one matched.
        self.assertGreater(paths.count("/apply-template"), 2 * paths.count("/v1/chat/completions"))
        self.assertEqual(paths.count("/apply-template"), paths.count("/tokenize"))
        for path, payload in server.sent:
            self.assertEqual(payload.get("chat_template_kwargs"), None if path == "/tokenize" else {"enable_thinking": False})
        for line in lines:
            self.assertEqual((line["engine"], line["kv_type"]), ("llama.cpp", "f16"))
        self.assertEqual([line["tokens"]["count_mismatches"] for line in tasks], [0, 0])
        self.assertEqual([line["count_mismatches"] for line in lines if line["kind"] == "summary"], [0, 0, 0])
        self.assertGreater(sum(line["tokens"]["calls"] for line in tasks), 4)
        # A server whose count is not the prompt it renders is counted on every call, on the task rows and the summaries.
        lines = self.run_main("--gguf", str(model), *self.ASKED, mode="context",
                              server=Server(llama=True, short=1, reply={"content": ADVANCE_MARKER}))
        tasks = [line for line in lines if line["kind"] == "task"]
        self.assertEqual([line["tokens"]["count_mismatches"] for line in tasks], [line["tokens"]["calls"] for line in tasks])
        self.assertEqual(lines[-1]["count_mismatches"], sum(line["tokens"]["calls"] for line in tasks))
        # A reply that thinks is counted in the same places.
        lines = self.run_main("--gguf", str(model), *self.ASKED, mode="context",
                              server=Server(llama=True, reply={"content": ADVANCE_MARKER, "reasoning_content": "hm"}))
        self.assertEqual(lines[-1]["thinking_replies"], sum(line["tokens"]["calls"] for line in lines if line["kind"] == "task"))

    def test_a_baseline_run_counts_with_the_server_too(self):
        lines = self.run_main("--gguf", str(gguf_file()), *self.ASKED, server=Server(llama=True, reply={"content": ADVANCE_MARKER}))
        self.assertEqual([line["tokens"]["count_mismatches"] for line in lines if line["kind"] == "task"], [0, 0])

    def test_gguf_goes_with_its_three_and_they_with_it_an_adapter_with_its_gguf_lora_and_never_the_vllm_flags(self):
        model, out = gguf_file(), scratch() / "never"
        gguf, vllm, lora_only = "--gguf goes with", "a vLLM server goes with", "--adapter with --gguf goes with --adapter-gguf"
        lora_gguf = ["--adapter-gguf", str(gguf_file())]
        for args, said in ((["--gguf", str(model)], gguf), (["--gguf", str(model), "--llama-image", IMAGE, "--n-cpu-moe", "1"], gguf),
                           (self.ASKED, vllm), (["--n-cpu-moe", "0"], vllm), (["--kv-type", "f16"], vllm),
                           (["--gguf", str(model), *self.ASKED, "--adapter", str(adapter_folder()), "--adapter-check", json.dumps(CHECK)], lora_only),
                           (["--gguf", str(model), *self.ASKED, *lora_gguf], lora_only), (lora_gguf, lora_only),
                           (["--adapter", str(adapter_folder()), "--adapter-check", json.dumps(CHECK), *lora_gguf], lora_only),
                           (["--gguf", str(model), *self.ASKED, "--tool-parser", "qwen3_coder"], gguf),
                           (["--gguf", str(model), *self.ASKED, *VLLM[:2]], gguf)):
            with self.subTest(args=args):  # The message says which rule, so a later failure (no server) cannot pass for it.
                with self.assertRaises(SystemExit) as stopped, contextlib.redirect_stderr(io.StringIO()) as complaint:
                    score.main(["--out", str(out), *args])
                self.assertEqual(stopped.exception.code, 2)
                self.assertIn(said, complaint.getvalue())
                self.assertFalse(out.exists())

    def test_a_gguf_lora_s_rows_record_the_folder_both_sha256_and_the_check_and_its_requests_are_the_base_s(self):
        # llama.cpp's adapter is loaded with --lora at scale 1, so a request for it is the base's request: nothing names it.
        # The rows say which folder, the sha256 of its PEFT weights and of the GGUF LoRA the server loaded, and the check.
        folder = adapter_folder(weights=b"peft weights", base_model_name_or_path=token_count.MODEL, revision=token_count.REVISION)
        converted, model = gguf_file(name="adapter.gguf"), gguf_file()
        adapted = ["--adapter", str(folder), "--adapter-check", json.dumps(CHECK), "--adapter-gguf", str(converted)]
        for mode in ("baseline", "context"):
            with self.subTest(mode=mode):
                plain, tuned = (Server(llama=True, reply={"content": ADVANCE_MARKER}) for _ in range(2))
                bare = self.run_main("--gguf", str(model), *self.ASKED, mode=mode, server=plain)
                lines = self.run_main("--gguf", str(model), *self.ASKED, *adapted, mode=mode, server=tuned)
                sent = json.dumps(plain.sent)  # Without the adapter, the requests 7b898d0 sent, byte for byte.
                self.assertEqual((len(plain.sent), hashlib.sha256(sent.encode()).hexdigest()), LLAMA_REQUESTS[mode])
                self.assertEqual(json.dumps(tuned.sent), sent)
                self.assertEqual({(line["adapter"], line["adapter_sha256"], line["adapter_gguf_sha256"], json.dumps(line["adapter_check"]))
                                  for line in lines},
                                 {(str(folder), hashlib.sha256(b"peft weights").hexdigest(),
                                   hashlib.sha256(converted.read_bytes()).hexdigest(), json.dumps(CHECK))})
                self.assertEqual({line["adapter_gguf_sha256"] for line in bare}, {None})
        # The llama.cpp route reads the adapter as llama.cpp takes it (LlamaLoraTests has each refusal): here, one without a revision.
        other = adapter_folder(base_model_name_or_path=token_count.MODEL)
        with self.assertRaises(SystemExit) as stopped, contextlib.redirect_stderr(io.StringIO()) as said:
            self.run_main("--gguf", str(model), *self.ASKED, "--adapter", str(other), "--adapter-check", json.dumps(CHECK),
                          "--adapter-gguf", str(converted), server=Server(llama=True))
        self.assertEqual(stopped.exception.code, 2)
        self.assertIn(f"adapter {other}: The adapter names its base", said.getvalue())

    def test_a_vllm_server_goes_with_its_five_and_they_with_it_and_a_stub_with_none(self):
        out = scratch() / "never"
        every = [VLLM[n:n + 2] for n in range(0, len(VLLM), 2)]  # --vllm-image, --dtype, --kv-type, --tool-parser, --chat-template-kwargs
        flags = lambda skip: [word for pair in every for word in pair if pair[0] != skip]
        cases = [("no flags", []), *((f"without {pair[0]}", flags(pair[0])) for pair in every),
                 ("llama.cpp's image", [*VLLM, "--llama-image", IMAGE]), ("llama.cpp's CPU experts", [*VLLM, "--n-cpu-moe", "3"]),
                 *((f"a stub with {pair[0]}", ["--stub", *pair]) for pair in every)]
        for what, args in cases:
            with self.subTest(what=what):
                with self.assertRaises(SystemExit) as stopped, contextlib.redirect_stderr(io.StringIO()) as said:
                    score.main(["--out", str(out), *args])
                self.assertEqual(stopped.exception.code, 2)
                self.assertRegex(said.getvalue(), "a vLLM server goes with|--stub asks no server")
                self.assertFalse(out.exists())

    URL = "https://stub.example"

    def at_url(self, *args, facts=None, key=SENTINEL, make=False):
        """`score.main` over a server at `URL`, which the launcher did not start (so no server flag), asked with `key`; its
        `score_slice` is the call's record, and with `make` the model the slice would ask for is made while `key` is set.
        The server says `facts` of itself besides what the stand-in says."""
        with patch.object(score, "read_server", lambda endpoint, engine: {**server_facts(endpoint, engine), **(facts or {})}), \
                patch.object(score, "score_slice") as scored, \
                patch.dict(os.environ, {token_count.ROOT_VARIABLE: str(model_root()), "HF_TOKEN": key}):
            score.main(["--out", str(scratch() / "never"), "--endpoint", self.URL, *args])
            return scored.call_args, scored.call_args.args[1]() if make else None

    def test_a_server_at_a_url_records_what_it_says_of_itself_and_the_host_and_none_of_what_only_a_launcher_knows(self):
        call, model = self.at_url(make=True)
        self.assertEqual(call.kwargs["condition"], {
            "engine": "vllm", "engine_version": "0.35.0", "engine_image": None, "gguf": None, "quantisation": None,
            "n_cpu_moe": None, "kv_type": None, "thinking": None, "tool_parser": None, "endpoint_host": "stub.example"})
        # The model is the id the server serves, with no revision: the folder it was read from is the tokenizer's, not its.
        self.assertEqual((call.kwargs["model_name"], call.kwargs["revision"]), ("/model", None))
        # The model the slice asks for: https, with the key, and named as the server names it.
        self.assertEqual((model.https, model.host, model.port, model.model, model.token), (True, "stub.example", 443, "/model", SENTINEL))
        # Whatever the host the URL names, the row's host is that host alone: no port, no scheme.
        self.URL = "https://Endpoint-1.example.cloud:8443"
        self.assertEqual(self.at_url()[0].kwargs["condition"]["endpoint_host"], "endpoint-1.example.cloud")
        # A server at loopback says its own host too, and the rest is the launcher's as before.
        with patch.object(score, "read_server", server_facts), patch.object(score, "score_slice") as scored, \
                patch.dict(os.environ, {token_count.ROOT_VARIABLE: str(model_root())}):
            score.main(["--out", str(scratch() / "never"), *VLLM])
        self.assertEqual((scored.call_args.kwargs["condition"]["endpoint_host"], scored.call_args.kwargs["revision"]),
                         ("127.0.0.1", token_count.REVISION))

    def test_a_server_at_a_url_is_refused_unless_it_is_the_pinned_vllm_with_the_window_and_the_adapter(self):
        for version in ("0.35.0", "0.35.0+cu132"):  # a build tag after a + is the same release
            with self.subTest(accepted=version):
                self.assertEqual(self.at_url(facts={"engine_version": version})[0].kwargs["condition"]["engine_version"], version)
        for what, facts, said in (
                *((f"vLLM {v!r}", {"engine_version": v}, f"the server's vLLM is {v}, not the pinned 0.35.0")
                  for v in ("0.11.0", "0.34.9", "0.35.1", "0.35.0.dev1", "v0.35.0", "", "0.35.0-1")),
                ("another window", {"window": 16384}, "the server's window is 16384 tokens, not the 32768 this run scores with"),
                ("no window", {"window": None}, "the server's window is None tokens"),
                ("no adapter listed", {"adapters": {}}, "does not list halo-adapter as an adapter of /model")):
            with self.subTest(refused=what), self.assertRaises(SystemExit) as stopped, \
                    contextlib.redirect_stderr(io.StringIO()) as said_to:
                self.at_url(*(["--adapter", str(adapter_folder()), "--adapter-check", json.dumps(CHECK)] if "adapter" in what else []),
                            facts=facts)
            self.assertEqual(stopped.exception.code, 2)
            self.assertIn(said, said_to.getvalue())
        # A server at loopback, which the launcher started from the pinned image, is not asked the version: its digest says it.
        with patch.object(score, "read_server", lambda endpoint, engine: {**server_facts(endpoint, engine), "engine_version": "0.11.0"}), \
                patch.object(score, "score_slice"), patch.dict(os.environ, {token_count.ROOT_VARIABLE: str(model_root())}):
            score.main(["--out", str(scratch() / "never"), *VLLM])

    def test_a_server_at_a_url_takes_none_of_the_launchers_server_flags_and_an_adapter_goes_with_its_check(self):
        out = scratch() / "never"
        model = str(gguf_file())
        for flags in (VLLM[:2], VLLM[2:4], VLLM[4:6], VLLM[6:8], VLLM[8:], ["--llama-image", IMAGE], ["--n-cpu-moe", "3"],
                      ["--kv-type", "f16"], ["--gguf", model]):
            with self.subTest(flags=flags), self.assertRaises(SystemExit) as stopped, \
                    contextlib.redirect_stderr(io.StringIO()) as said, patch.dict(os.environ, {"HF_TOKEN": SENTINEL}):
                score.main(["--out", str(out), "--endpoint", self.URL, *flags])
            self.assertEqual(stopped.exception.code, 2)
            self.assertIn("a server at an https URL is vLLM as it is", said.getvalue())
        self.assertFalse(out.exists())
        adapted, model = self.at_url("--adapter", str(adapter_folder()), "--adapter-check", json.dumps(CHECK), make=True)
        self.assertEqual(adapted.kwargs["adapter"]["adapter_check"], CHECK)
        self.assertEqual(model.model, lora.NAME)  # the requests name the adapter, as at loopback
        # Without the key the model is refused where it is made, before a request.
        with self.assertRaisesRegex(ValueError, "HF_TOKEN, which is not set"):
            self.at_url(key="", make=True)

    def test_a_row_of_a_server_at_a_url_carries_the_host_and_no_key(self):
        server = Server(llama=False, reply={"content": ADVANCE_MARKER})
        self.URL = "https://stub.example:8443"
        with patch.dict(os.environ, {"HF_TOKEN": SENTINEL}):
            lines = self.run_main("--endpoint", self.URL, "--mode", "context", server=server)
        self.assertEqual([line["kind"] for line in lines], ["task"] * 2 + ["summary"] * 3)
        for line in lines:
            self.assertEqual((line["engine"], line["engine_version"], line["endpoint_host"], line["engine_image"],
                              line["quantisation"], line["kv_type"], line["thinking"], line["tool_parser"]),
                             ("vllm", "0.35.0", "stub.example", None, None, None, None, None))
            if line["kind"] == "task":
                self.assertEqual((line["model"], line["revision"], line["window"]), ("/model", None, score.WINDOW))
        self.assertNotIn(SENTINEL, json.dumps(lines))

    def test_a_model_the_container_cannot_load_or_whose_template_cannot_turn_thinking_off_is_a_usage_error(self):
        out = scratch() / "never"
        folder = scratch()
        (folder / "link.gguf").symlink_to(gguf_file())
        for what, model in (("a template without the switch", gguf_file(tokenizer_chat_template="{{ messages }}")),
                            ("no template", gguf_file(tokenizer_chat_template=GONE)),
                            ("no such file", scratch() / "gone.gguf"), ("a link", folder / "link.gguf")):
            with self.subTest(what=what):
                with self.assertRaises(SystemExit) as stopped, contextlib.redirect_stderr(io.StringIO()) as said:
                    score.main(["--out", str(out), "--gguf", str(model), *self.ASKED])
                self.assertEqual(stopped.exception.code, 2)
                self.assertIn(f"gguf {model}: ", said.getvalue())
                self.assertFalse(out.exists())

    def test_only_runs_one_development_task_and_refuses_the_rest_before_anything_is_made(self):
        lines = self.run_main("--only", "log_triage:3012", stub=True)
        self.assertEqual([(line["kind"], line["family"]) for line in lines],
                         [("task", "log_triage"), ("summary", "log_triage"), ("summary", "overall")])
        self.assertEqual(lines[-1]["tasks"], 1)
        out = scratch() / "never"
        for text in ("log_triage:3000", "kv_store:1000", "kv_store:3013", "kv_store", "kv_store:", ":3012", "kv_store:30 12",
                     "needle_retention:99999999999999999999"):
            with self.subTest(text=text):
                with self.assertRaises(SystemExit) as stopped, contextlib.redirect_stderr(io.StringIO()) as said:
                    score.main(["--stub", "--out", str(out), "--only", text])
                self.assertEqual(stopped.exception.code, 2)
                self.assertIn(f"only {text}: ", said.getvalue())
                self.assertFalse(out.exists())


class InterfaceTests(unittest.TestCase):
    """Context mode's interface: code in a reply runs, the task text admits the tool, rejected calls return tool errors."""

    def test_baseline_mode_sends_the_pinned_first_request(self):
        for (mode, family), expected in BASELINE_FIRST_REQUESTS.items():
            with self.subTest(mode=mode, family=family):
                self.assertEqual(sha256(first_request(mode, family, SEEDS[family])), expected)

    def test_context_mode_replaces_only_the_no_tools_sentence_for_kv_store_and_log_triage(self):
        for family in ("kv_store", "log_triage"):
            with self.subTest(family=family):
                request = first_request("context", family, SEEDS[family])
                # Both sentences are ContextBench's: the reply delivery's, and the scaffold of record's own.
                record = scaffold._DISK_SCRATCH_RE.search(scaffold.instruction(family, delivery="bash"))[0]
                reply = scaffold.instruction(family, delivery="reply")
                self.assertEqual(reply.count(scaffold._REPLY_NO_DISK), 1)
                self.assertNotIn(record, reply)
                self.assertEqual(request[2]["content"], reply.replace(scaffold._REPLY_NO_DISK, record))
                self.assertIn("You MAY use", request[2]["content"])
                self.assertIn("the disk as scratch/storage", request[2]["content"].replace("\n", " "))
                self.assertNotIn("You have no shell", request[2]["content"])
                # Against the request with no swap: the instruction alone differs (the context is under the first
                # notice's mark here, so there is no notice to count it). Every other message, and the tools, are the same.
                with patch("context_env.admit_tool", lambda instruction, family: instruction):
                    before = first_request("context", family, SEEDS[family])
                self.assertEqual([i for i, (a, b) in enumerate(zip(before, request)) if a != b], [2])
                self.assertEqual(before[2]["content"], reply)

    def test_needle_retention_has_no_disk_sentence_and_its_instruction_is_the_reply_text(self):
        request = first_request("context", "needle_retention", 3022)
        self.assertEqual(request[2]["content"], scaffold.instruction("needle_retention", delivery="reply"))
        self.assertIsNone(scaffold._DISK_SCRATCH_RE.search(scaffold.instruction("needle_retention", delivery="bash")))

    def test_the_first_request_is_contextbench_s_system_prompt_then_the_harness_text_and_the_instruction(self):
        for family, seed in SEEDS.items():
            with self.subTest(family=family):
                request = first_request("context", family, seed)
                # The system message is what `runner.run` hands to `reset`, as the system role: where baseline mode,
                # `halo.Agent`'s own prefix, puts it, byte for byte.
                self.assertEqual(request[0], {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
                self.assertEqual(request[0], first_request("baseline", family, seed)[0])
                self.assertEqual([m["role"] for m in request[:3]], ["system", "user", "user"])
                self.assertEqual(request[1]["content"], TEXT["policy"] + "\n\n" + TEXT["guide"])
                if family == "needle_retention":  # no disk sentence to swap: the instruction as the runner hands it over
                    self.assertEqual(request[2], first_request("baseline", family, seed)[1])
                self.assertNotIn(DEFAULT_SYSTEM_PROMPT, request[2]["content"])
                self.assertEqual([m["content"] for m in request if m["role"] == "system"], [DEFAULT_SYSTEM_PROMPT])
                self.assertTrue(request[-1]["content"].startswith("=== "))  # the first operation, last

    def test_code_in_a_reply_runs_and_a_reply_without_the_marker_does_not_advance_the_stream(self):
        asked = []
        replies = iter(["I'll check first.\n```python\nprint(6 * 7)\n```",
                        ADVANCE_MARKER, ADVANCE_MARKER])

        def model(messages):
            asked.append(json.loads(json.dumps(messages)))
            return next(replies)

        out = scratch() / "fence"
        row = run_episode("kv_store", 3000, model, out, mode="context", counter=count,
                          parameters=dict(records=1, queries=1))
        # Three asks for two operations: the turn went on after the code, and the runner saw only its last reply.
        self.assertEqual((len(asked), row["n_turns"], row["n_ops"]), (3, 2, 2))
        self.assertEqual((row["terminated_by"], row["grader_valid"], row["bad_call"]), ("stream_exhausted", 1, 0))
        said, call, result = asked[1][-3:]  # the second request: the model's text, the call, the result
        self.assertEqual(said, {"role": "assistant", "content": "I'll check first.\n```python\nprint(6 * 7)\n```"})
        self.assertEqual(json.loads(call["tool_calls"][0]["function"]["arguments"]), {"code": "print(6 * 7)\n"})
        self.assertEqual(result["content"], "[Stdout]\n42\n")
        users = lambda request: [m["content"] for m in request if m["role"] == "user"]
        self.assertEqual(users(asked[1]), users(asked[0]))      # no new operation reached the model...
        self.assertEqual(len(users(asked[2])), len(users(asked[1])) + 1)  # ...until the reply with no code
        trace = [json.loads(line) for line in (out / "transitions.jsonl").read_text().splitlines()]
        self.assertEqual([t["output"] for t in trace], ["[Stdout]\n42\n", None, None])
        self.assertEqual(trace[0]["action"], "I'll check first.\n```python\nprint(6 * 7)\n```")

    def test_a_reply_with_code_and_the_marker_on_its_own_line_advances_the_stream_as_the_runner_reads_it(self):
        asked = []
        reply = "I'll check first.\n```python\nprint(6 * 7)\n```\nREADY_FOR_NEXT_OP"
        replies = iter([reply, ADVANCE_MARKER])

        def model(messages):
            asked.append(json.loads(json.dumps(messages)))
            return next(replies)

        out = scratch() / "fence-marker"
        row = run_episode("kv_store", 3000, model, out, mode="context", counter=count,
                          parameters=dict(records=1, queries=1))
        # Two asks for two operations: the marker beside the code ended the turn, as it ends a reply with no code.
        self.assertEqual((len(asked), row["n_turns"], row["n_ops"]), (2, 2, 2))
        self.assertEqual((row["terminated_by"], row["grader_valid"], row["bad_call"]), ("stream_exhausted", 1, 0))
        said, call, result = asked[1][-4:-1]  # the second request: the text, the call, the result, then the next operation
        self.assertEqual((said, result["content"]), ({"role": "assistant", "content": reply}, "[Stdout]\n42\n"))
        self.assertEqual(asked[1][-1]["role"], "user")
        trace = [json.loads(line) for line in (out / "transitions.jsonl").read_text().splitlines()]
        self.assertEqual([t["output"] for t in trace], ["[Stdout]\n42\n", None])

    def test_rejected_calls_return_errors_and_continue_the_episode(self):
        call = lambda arguments, name="run_code": {"function": {"name": name, "arguments": arguments}}
        raw = '{"code": "print(1)'
        with self.assertRaises(ValueError) as unreadable:
            json.loads(raw)
        json_error = f"run_code arguments are not JSON: {unreadable.exception}"
        cases = [
            ([call(raw)], "length", json_error + "\nCall cut off at reply cap (2048 tokens)"),
            ([call(raw)], "tool_calls", json_error),
            ([call("{}")], "tool_calls", "run_code requires code"),
            ([call('{"code": ""}')], "tool_calls", "run_code requires code"),
            ([call('{"code": 5}')], "tool_calls", "run_code requires code"),
            ([call("[1]")], "tool_calls", "run_code requires code"),
            ([call("null")], "tool_calls", "run_code requires code"),
            ([call('{"code": "1"}'), call('{"code": "2"}')], "tool_calls",
             "Expected one run_code call, got run_code, run_code"),
            ([call('{"code": "1"}'), call("{}", "other")], "tool_calls",
             "Expected one run_code call, got run_code, other"),
            ([call('{"code": "1"}', "other")], "tool_calls", "Only run_code is available"),
        ]
        for calls, finish, error in cases:
            with self.subTest(calls=calls, finish=finish):
                asked = []
                def post(path, payload):
                    if path == "/tokenize":
                        return {"count": 100}
                    asked.append(json.loads(json.dumps(payload)))
                    message = ({"content": None, "tool_calls": calls} if len(asked) == 1 else
                               {"content": ADVANCE_MARKER})
                    return {"choices": [{"finish_reason": finish if len(asked) == 1 else "stop", "message": message}],
                            "usage": {"prompt_tokens": 100, "completion_tokens": 5}}
                model = LocalModel(model="offline-test", tools=[TOOL])
                model.post = post
                root, families = two_task_root()
                models = iter([model, lambda messages: ADVANCE_MARKER])
                with patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families):
                    rows = score_slice(root / "slice", lambda: next(models), model_name="stub", revision=None,
                                       mode="context", counter=count)
                recovered, finished = rows
                self.assertEqual((recovered["terminated_by"], recovered["grader_valid"], recovered["bad_call"]),
                                 ("stream_exhausted", 1, 1))
                self.assertIsNone(recovered["overflow"])
                self.assertEqual((recovered["n_turns"], recovered["n_ops"]), (2, 2))
                self.assertEqual(len(asked), 3)  # first turn's retry, then the next operation
                retry = asked[1]["messages"]
                self.assertEqual(retry[:-2], asked[0]["messages"])
                stored, result = retry[-2:]
                fn = stored["tool_calls"][0]["function"]
                arguments = json.loads(fn["arguments"])
                self.assertIsInstance(arguments, dict)
                if calls == [call(raw)]:
                    self.assertEqual(arguments, {"arguments": raw})  # Never dropped or executed.
                if len(calls) > 1:
                    self.assertEqual(arguments, {"calls": calls})  # All rejected calls survive.
                self.assertEqual(result["content"], error)
                self.assertTrue(result["is_error"])
                self.assertEqual((recovered["tokens"]["calls"], recovered["tokens"]["prompt"],
                                  recovered["tokens"]["completion"], recovered["tokens"]["truncated_calls"]),
                                 (3, 300, 15, int(finish == "length")))
                trace = [json.loads(line) for line in (root / "slice/kv_store-3000/transitions.jsonl").read_text().splitlines()]
                self.assertEqual([t["output"] for t in trace], [error, None, None])
                self.assertEqual((finished["terminated_by"], finished["grader_valid"], finished["bad_call"]),
                                 ("stream_exhausted", 1, 0))
                lines = [json.loads(line) for line in (root / "slice/results.jsonl").read_text().splitlines()]
                overall = lines[-1]
                self.assertEqual((overall["bad_calls"], overall["truncated_calls"], overall["ran_to_end"]),
                                 (1, int(finish == "length"), 2))

    def test_rejected_calls_use_the_same_eight_round_limit(self):
        asked = []
        def model(messages):
            asked.append(json.loads(json.dumps(messages)))
            if len(asked) == 9:
                raise Asked
            return {"name": "run_code", "arguments": {}}
        with self.assertRaises(Asked):
            run_episode("kv_store", 3000, model, scratch() / "rejected-eighth", mode="context", counter=count,
                        parameters=dict(records=1, queries=1))
        self.assertEqual(len(asked), 9)
        self.assertEqual(sum(m["role"] == "tool" for m in asked[8]), 8)
        self.assertEqual(asked[8][-1], {"role": "user", "content": NO_MARKER_TEXT})
        self.assertEqual([m["content"] for m in asked[8] if m["role"] == "tool"], ["run_code requires code"] * 8)

    def test_the_eighth_round_goes_to_the_runner_which_answers_it_as_it_answers_any_reply_with_no_marker(self):
        asked = []

        def model(messages):
            asked.append(json.loads(json.dumps(messages)))
            if len(asked) == 9:
                raise Asked
            return {"name": "run_code", "arguments": {"code": "print(1)"}}

        with contextlib.suppress(Asked):
            run_episode("kv_store", 3000, model, scratch() / "eighth", mode="context", counter=count,
                        parameters=dict(records=1, queries=1))
        # Eight cells ran in the turn, none raised: the eighth reply went to the runner, whose text came back.
        self.assertEqual(len(asked), 9)
        self.assertEqual(sum(m["role"] == "tool" for m in asked[8]), 8)
        self.assertEqual(asked[8][-1], {"role": "user", "content": NO_MARKER_TEXT})

    def test_every_row_says_which_interface_ran(self):
        for mode, interface in (("baseline", "text"), ("context", "run_code+fence+disk")):
            with self.subTest(mode=mode):
                root, families = two_task_root()
                with patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families):
                    score_slice(root / "slice", lambda: (lambda messages: ADVANCE_MARKER), model_name="stub",
                                revision=None, mode=mode, counter=count if mode == "context" else None)
                lines = [json.loads(line) for line in (root / "slice/results.jsonl").read_text().splitlines()]
                self.assertEqual(len(lines), 5)
                self.assertEqual({line["interface"] for line in lines}, {interface})
        root, families = two_task_root()
        with patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families):
            score.main(["--stub", "--mode", "context", "--out", str(root / "stub")])
        lines = [json.loads(line) for line in (root / "stub/results.jsonl").read_text().splitlines()]
        self.assertEqual({line["interface"] for line in lines}, {"run_code+fence+disk"})

    def test_the_interface_is_read_off_the_instruction_sent_and_only_two_families_carry_the_disk_sentence(self):
        small = {"kv_store": dict(records=2, queries=1), "needle_retention": dict(chunks=2, needles_per_chunk=4,
                 filler_lines_per_chunk=5, words_per_line=10), "sudoku_sketchpad": score.PARAMETERS["sudoku_sketchpad"]}
        for (family, seed, evaluation), expected in {("kv_store", 3000, False): "run_code+fence+disk",
                                                     ("needle_retention", 3022, False): "run_code+fence",
                                                     ("sudoku_sketchpad", 2000, True): "run_code+fence"}.items():
            with self.subTest(family=family):
                row = run_episode(family, seed, lambda messages: ADVANCE_MARKER, scratch() / family, mode="context",
                                  counter=count, parameters=small[family], evaluation=evaluation)
                self.assertEqual(row["interface"], expected)
                self.assertEqual(row["system_prompt"], "contextbench")
        row = run_episode("kv_store", 3000, stub_model, scratch() / "text", parameters=small["kv_store"])
        self.assertEqual(row["interface"], "text")
        # Mixed families on one summary say both, as they are.
        self.assertEqual(score.agreed([{"k": "b"}, {"k": "a"}, {"k": "b"}], "k"), "a | b")
        self.assertEqual(score.agreed([{"k": "a"}], "k"), "a")

    def test_the_system_prompt_is_named_when_it_is_contextbench_s_and_hashed_when_it_is_not(self):
        other = "a different system prompt"
        self.assertEqual(score.system_prompt([{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]), "contextbench")
        self.assertEqual(score.system_prompt([{"role": "system", "content": other}]),
                         "sha256:" + hashlib.sha256(other.encode()).hexdigest())
        reset = score.Agent.reset  # The row follows the text the model is sent, not a name the code gives it.
        with patch.object(score.Agent, "reset", lambda self, system, instruction: reset(self, other, instruction)):
            row = run_episode("kv_store", 3000, stub_model, scratch() / "other", parameters=dict(records=1, queries=1))
        self.assertEqual(row["system_prompt"], "sha256:" + hashlib.sha256(other.encode()).hexdigest())

    def test_every_row_says_which_system_prompt_ran_and_which_count_the_context_used(self):
        for mode in ("baseline", "context"):
            with self.subTest(mode=mode):
                root, families = two_task_root()
                with patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families):
                    score_slice(root / "slice", lambda: (lambda messages: ADVANCE_MARKER), model_name="stub",
                                revision=None, mode=mode, counter=count if mode == "context" else None)
                lines = [json.loads(line) for line in (root / "slice/results.jsonl").read_text().splitlines()]
                self.assertEqual({line["system_prompt"] for line in lines}, {"contextbench"})
                # A stand-in counter is no Qwen count, and the row says so; baseline mode has no context counter.
                self.assertEqual({line.get("context_counter") for line in lines if line["kind"] == "task"},
                                 {score.SCRIPTED} if mode == "context" else {None})
        root, families = two_task_root()
        with patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families):
            score.main(["--stub", "--mode", "context", "--out", str(root / "stub")])
        lines = [json.loads(line) for line in (root / "stub/results.jsonl").read_text().splitlines()]
        self.assertEqual({line["system_prompt"] for line in lines}, {"contextbench"})
        self.assertEqual({line.get("context_counter") for line in lines if line["kind"] == "task"}, {score.SCRIPTED})
        self.assertNotIn("approx_chars3", score.SCRIPTED)  # ContextBench's count is o200k when tiktoken is there

    def test_a_real_run_s_rows_say_the_count_is_qwen_s(self):
        # A tokenizer that counts a third of a message's characters, made into the counter `main` makes of the real one.
        tokenizer = type("Tokenizer", (), {"name_or_path": f"/models/{token_count.MODEL}/{token_count.REVISION}",
                                           "apply_chat_template": lambda self, messages, tools, tokenize,
                                           add_generation_prompt, return_dict, enable_thinking: [0] * count(messages)})()
        qwen = token_count.qwen_counter(tokenizer)
        label = f"{token_count.MODEL} at {token_count.REVISION} offline tokenizer and chat template, thinking off"
        self.assertEqual(qwen.label, label)
        root, families = two_task_root()

        def transport(model, path, payload):
            tokens = count(payload["messages"]) + 16
            if path == "/tokenize":
                return {"count": tokens}
            return {"choices": [{"finish_reason": "stop", "message": {"content": ADVANCE_MARKER}}],
                    "usage": {"prompt_tokens": tokens, "completion_tokens": 5}}

        with patch.object(LocalModel, "post", transport), patch.object(token_count, "qwen_counter", lambda thinking: qwen), \
                patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families):
            main(["--mode", "context", "--out", str(root / "real")])
        lines = [json.loads(line) for line in (root / "real/results.jsonl").read_text().splitlines()]
        self.assertEqual({line["context_counter"] for line in lines if line["kind"] == "task"}, {label})
        self.assertEqual({line["system_prompt"] for line in lines}, {"contextbench"})

