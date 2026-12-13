"""Offline checks of `eval.py`, the one command that scores a model in Halo's public image: any seed, tasks of fresh seeds, cells
where the host allows no namespace, and the model answered in this process. The real tokenizer's checks are in
`test_token_count.py`.

No release seed is generated here, and the held-out seeds are generated only for evaluation."""

import contextlib
import ctypes
import hashlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import code_runner
import context_env
import eval as command
import fetch_contextbench
import score
import token_count
import transformers_model
from code_runner import CodeRunner, settle
from context_env import Context, Environment, TOOL
from halo import RESERVE, THINKING_RESERVE, WINDOW
from test_plumbing import ROOT, scratch
from test_score import sha256
from transformers_model import TransformersModel, tool_calls

SPLIT = json.loads((ROOT / "split.json").read_text())
FAMILIES = ("kv_store", "log_triage", "needle_retention", "sudoku_sketchpad")
SEED = 7  # Any seed: the tasks' own seeds are made from it.
PROMPTS = ["plain-guide", "general-recipe"]  # The headline first.
GENERAL = ROOT / "wording" / "general-recipe.json"
# What each family's task of seed 7 was first sent (the messages' sha256, and the real tokenizer's ids: their count and sha256) by
# `eval.py --stub --seed 7` at 28a1ebc, the head before two prompts, run once with no wording and once with `--wording` the general
# recipe's file. The two prompts of this head send the same.
FIRST_REQUESTS = {
    "plain-guide": {
        "kv_store": {"messages_sha256": "dae45e63d8cc82a2f8ea00eed09c86f9cef0bd47d9e716d69e69561ed832a7e0",
                     "tokens": 3146, "ids_sha256": "23c3769125f169cf8b0697b4621c8dcba5b04400abb6eeb13d7b0a75717f3f92"},
        "log_triage": {"messages_sha256": "2129de9a8af6e7f79e47695a3d63b383ee612359810e624cef37f74476543045",
                       "tokens": 2965, "ids_sha256": "601e4eaa58a95d84b7bf32814d0b3da8518dae72ff6c4ace40e4add4784a0b45"},
        "needle_retention": {"messages_sha256": "45e737979103a318218bf3fa5918474b8ba37eea1a782c082da6068b45b149be",
                             "tokens": 6561, "ids_sha256": "f1c78ff4e5967c8320bf6b8c3e862f7d5fcbee2e1ecf9113304b148df63c0993"},
        "sudoku_sketchpad": {"messages_sha256": "a1a43c449195eb388a8d17be3c3460a19c708e75e3f8db901e17a4dfbcca5ba8",
                             "tokens": 4032, "ids_sha256": "247a686a936b4b452011926ccf6138b7b4d28056a7d79ddbe8bf3db033c9d6dc"},
    },
    "general-recipe": {
        "kv_store": {"messages_sha256": "0c06a9dddea3bb23efff877dbcdbb86a82cae1446e4c9c7d8fd7be6e25beeea1",
                     "tokens": 3775, "ids_sha256": "77aa03186bda7e8c878d3c7f5514d9db50d37ba44b878dfbe94368bd39b3c76b"},
        "log_triage": {"messages_sha256": "dc17ba028ac5859f3bb3ecc90dfa1a5d4d61a5c4ce12e8310f7b98907bb5453e",
                       "tokens": 3594, "ids_sha256": "715c6004b30a84ee462c553ec085ccf79795aaacf50f87c829a21d72aadd9cc5"},
        "needle_retention": {"messages_sha256": "cdace3da3e592b4177d2cac24992f3c49538b02f9c61bdae396607040bf55ba2",
                             "tokens": 7190, "ids_sha256": "edab377cce503d6ab3f7aadc0dd035e99be769e9258c645fb821f683600ed179"},
        "sudoku_sketchpad": {"messages_sha256": "5f18bdcc02eca081f91d54323a36c8ce16308b4e124a73f21ab8205f8b83fcf3",
                             "tokens": 4661, "ids_sha256": "a1ab3f8c063c9e2a4f09f8640a34bf4014e1c63d56d4614be5039b7d8a129b64"},
    },
}
LISTED = {*SPLIT["release_seeds"], *SPLIT["train"]["seeds"], *SPLIT["held_out"]["seeds"],
          *(task["seed"] for task in SPLIT["development"]["tasks"])}


def count(messages):
    return sum(len(str(m.get("content"))) // 3 for m in messages)


def first_requests(each=lambda messages: None):
    """What `eval.py --stub` sends first in each of its eight episodes (two prompts, four families, in that order): the
    messages, and what `each` made of them, taken while that prompt's text was in force."""
    seen = []

    class Recording(score.ContextStub):
        asked = False

        def __call__(self, messages):
            if not self.asked:
                self.asked = True
                seen.append((json.loads(json.dumps(messages)), each(messages)))
            return super().__call__(messages)

    with patch.object(score, "ContextStub", Recording):
        run_eval("--stub", "--seed", str(SEED), "--out", str(scratch() / "out"))
    return seen


def works(mode):
    """Whether this host starts a worker confined as `mode`: bubblewrap's namespaces, or Landlock where a container allows none."""
    try:
        return settle(mode, scratch() / "python") == mode
    except RuntimeError:
        return False


LANDLOCK, BUBBLEWRAP = works("local"), works("bwrap")
ABI = ctypes.CDLL(None).syscall(444, None, 0, 1)  # The kernel's Landlock version, or -1.


def run_eval(*argv):
    """`eval.main` as a command line runs it: its standard output, its standard error and its exit status (0, or the
    refusal's 2). The environment and the cell mode it sets are put back."""
    out, err, status = io.StringIO(), io.StringIO(), 0
    with patch.dict(os.environ), patch.object(code_runner, "ISOLATION", "bwrap"), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            command.main(list(argv))
        except SystemExit as stop:
            status = stop.code
    return out.getvalue(), err.getvalue(), status


class FreshSeedTests(unittest.TestCase):
    def test_no_list_of_split_json_reaches_a_fresh_seed_and_only_an_evaluating_caller_is_admitted_one(self):
        self.assertLess(max(LISTED), score.FRESH)
        for family in FAMILIES:
            with self.subTest(family=family):
                self.assertEqual(score.admitted(family, score.FRESH, evaluation=True), "fresh")
                self.assertEqual(score.admitted(family, 2**31 - 1, evaluation=True), "fresh")
                with self.assertRaises(ValueError):  # Nothing that builds training rows passes `evaluation`.
                    score.admitted(family, score.FRESH)
                for seed in (score.FRESH - 1, 7, -1, 7.0, "7", None, True):  # Not a fresh seed, nor listed: refused.
                    with self.assertRaises(ValueError):
                        score.admitted(family, seed, evaluation=True)

    def test_any_seed_the_caller_chooses_makes_tasks_at_seeds_no_list_holds(self):
        for seed in (0, 7, *sorted(LISTED), 12345, 2**40, -3):  # The release seeds, the training and the development ones too.
            for per_family in (1, 3):
                with self.subTest(seed=seed, per_family=per_family):
                    tasks = score.fresh_tasks(seed, per_family)
                    self.assertEqual([task["family"] for task in tasks], [f for f in FAMILIES for _ in range(per_family)])
                    seeds = [task["seed"] for task in tasks]
                    self.assertEqual(len(set(seeds)), 4 * per_family)
                    self.assertTrue(all(score.FRESH <= s < 2**31 and s not in LISTED for s in seeds))
                    for task in tasks:
                        self.assertEqual(score.admitted(task["family"], task["seed"], evaluation=True), "fresh")
                    self.assertEqual(tasks, score.fresh_tasks(seed, per_family))
        self.assertEqual(score.fresh_tasks(42, 1), score.fresh_tasks(42))
        self.assertNotEqual({t["seed"] for t in score.fresh_tasks(1)}, {t["seed"] for t in score.fresh_tasks(2)})
        self.assertEqual(score.fresh_tasks(5, 2)[:1], score.fresh_tasks(5, 1)[:1])  # More per family only adds to the end of each.

    def test_the_release_seeds_stay_refused_to_every_caller_whatever_split_json_also_lists(self):
        for seed in SPLIT["release_seeds"]:
            for family in FAMILIES:
                with self.subTest(seed=seed, family=family), self.assertRaisesRegex(ValueError, "Release seeds are refused"):
                    score.admitted(family, seed, evaluation=True)
        with patch("score.importlib.import_module") as generator:  # And the command makes a task at none, for any seed it is given.
            for seed in (*SPLIT["release_seeds"], 42):
                self.assertTrue(all(task["seed"] not in SPLIT["release_seeds"] for task in score.fresh_tasks(seed, 5)))
            generator.assert_not_called()

    def test_the_held_out_family_is_generated_at_a_fresh_seed_for_evaluation_only(self):
        task = score.fresh_tasks(SEED)[-1]
        self.assertEqual(task["family"], "sudoku_sketchpad")
        with self.assertRaises(ValueError):
            score.run_episode(task["family"], task["seed"], lambda messages: "", scratch() / "refused")
        self.assertEqual(score.admitted(task["family"], task["seed"], evaluation=True), "fresh")

    def test_the_same_seed_gives_the_same_instances_twice_and_another_seed_other_ones(self):
        import importlib

        def instances(seed):
            made = {}
            for task in score.fresh_tasks(seed):
                module = importlib.import_module(f"contextbench.tasks.{task['family']}.generate")
                made[task["family"]] = hashlib.sha256(json.dumps(
                    module.generate(seed=task["seed"], **score.PARAMETERS[task["family"]]), sort_keys=True).encode()).hexdigest()
            return made
        self.assertEqual(instances(SEED), instances(SEED))
        self.assertTrue(all(instances(SEED)[family] != instances(SEED + 1)[family] for family in FAMILIES))


class EvalCommandTests(unittest.TestCase):
    def test_served_seed_command_scores_the_same_tasks_as_eval_for_seeds_1_2_3(self):
        for seed in (1, 2, 3):
            with self.subTest(seed=seed):
                evaluated, served = scratch() / "eval", scratch() / "served"
                _, progress, status = run_eval("--stub", "--seed", str(seed), "--out", str(evaluated))
                self.assertEqual(status, 0, progress)
                with contextlib.redirect_stdout(io.StringIO()):
                    score.main(["--stub", "--seed", str(seed), "--out", str(served)])
                lines = [json.loads(line) for line in (served / "results.jsonl").read_text().splitlines()]
                tasks = [row for row in lines if row["kind"] == "task"]
                result = json.loads((evaluated / "eval.json").read_text())
                for prompt in PROMPTS:
                    self.assertEqual([(row["family"], row["seed"]) for row in tasks],
                                     [(row["family"], row["seed"]) for row in result["results"][prompt]["rows"]])
                for row, evaluated_row in zip(tasks, result["results"]["plain-guide"]["rows"]):
                    for field in ("window", "usable_window", "reply_cap", "parameters", "context_counter", "sent_sha256"):
                        self.assertEqual(row[field], evaluated_row[field], field)
                self.assertEqual(len(tasks), 4)
                self.assertEqual({row["split"] for row in lines}, {"fresh"})
                self.assertEqual({(row["eval_seed"], row["per_family"]) for row in lines}, {(seed, 1)})
                self.assertEqual({row["mode"] for row in lines}, {"context"})
                self.assertTrue(all(row["grader_valid"] == 1 for row in tasks))
                self.assertTrue(all(row["bad_call"] == 0 and row["context_edits"] > 0 for row in tasks))
                self.assertTrue(all(row["seed"] >= score.FRESH and row["seed"] not in LISTED for row in tasks))

    def test_the_stub_command_prints_a_line_for_each_prompt_the_plain_guide_first_and_writes_what_the_lines_say(self):
        out = scratch() / "out"
        printed, progress, status = run_eval("--stub", "--seed", str(SEED), "--out", str(out))
        self.assertEqual((status, len(printed.splitlines())), (0, 2))
        self.assertIn("Verified 27 source files", progress)
        self.assertNotIn("vocabulary", progress)  # Only a model's run takes the o200k file; the stub counts by estimate.
        result = json.loads((out / "eval.json").read_text())
        self.assertEqual(list(result["results"]), PROMPTS)
        for line, (prompt, one) in zip(printed.splitlines(), result["results"].items()):
            self.assertEqual(line, (
                f"prompt={prompt} reward={one['reward']:.4f} " + " ".join(f"{f}={one['families'][f]:.4f}" for f in FAMILIES)
                + f" episodes=4 model=offline-stub revision=None seed={SEED} window={WINDOW}"))
        self.assertEqual((result["seed"], result["per_family"], result["window"], result["cells"]),
                         (SEED, 1, WINDOW, "bwrap" if BUBBLEWRAP else "local"))
        tasks = score.fresh_tasks(SEED)
        for prompt, one in result["results"].items():
            with self.subTest(prompt=prompt):
                self.assertEqual(one["episodes"], 4)
                self.assertEqual(list(one["families"]), list(FAMILIES))
                self.assertEqual([row["family"] for row in one["rows"]], list(FAMILIES))
                self.assertEqual([row["seed"] for row in one["rows"]], [task["seed"] for task in tasks])  # The same tasks under each.
                self.assertEqual({row["split"] for row in one["rows"]}, {"fresh"})
                self.assertEqual(one["reward"], sum(row["reward"] for row in one["rows"]) / 4)
                self.assertEqual({row["interface"] for row in one["rows"]}, {"run_code+fence+disk", "run_code+fence"})
                for row in one["rows"]:  # The sizes of the development tasks.
                    self.assertEqual(row["parameters"], score.PARAMETERS[row["family"]])
        plain, general = result["results"].values()
        self.assertEqual((plain["wording_sha256"], {row["wording"] for row in plain["rows"]}), (None, {None}))
        self.assertEqual((general["wording_sha256"], {row["wording"] for row in general["rows"]}),
                         (hashlib.sha256(GENERAL.read_bytes()).hexdigest(), {"general-recipe"}))
        self.assertEqual({row["wording_sha256"] for row in general["rows"]}, {general["wording_sha256"]})
        self.assertEqual({row["sent_sha256"] for row in plain["rows"]} & {row["sent_sha256"] for row in general["rows"]}, set())
        self.assertEqual(sorted(path.name for path in out.iterdir()), ["cells", "episodes", "eval.json"])
        self.assertEqual(sorted(path.name for path in (out / "episodes").iterdir()), sorted(PROMPTS))
        self.assertEqual(context_env.WORDING, {"wording": None, "wording_sha256": None})  # Today's text is back.

    def test_a_release_seed_or_a_listed_one_is_the_callers_to_give_and_per_family_tasks_of_each_family_are_scored(self):
        for seed in (42, 1000):
            with self.subTest(seed=seed):
                out = scratch() / "out"
                printed, _, status = run_eval("--stub", "--seed", str(seed), "--per-family", "2", "--out", str(out))
                self.assertEqual(status, 0)
                result = json.loads((out / "eval.json").read_text())
                self.assertEqual((result["per_family"], result["seed"]), (2, seed))
                self.assertEqual(printed.count(" episodes=8 "), 2)
                for one in result["results"].values():
                    self.assertEqual(one["episodes"], 8)
                    self.assertEqual([row["family"] for row in one["rows"]], [f for f in FAMILIES for _ in range(2)])
                    seeds = [row["seed"] for row in one["rows"]]
                    self.assertEqual(seeds, [task["seed"] for task in score.fresh_tasks(seed, 2)])
                    self.assertTrue(all(s >= score.FRESH and s not in LISTED for s in seeds))
                    for family in FAMILIES:  # A family's score is the mean of its tasks'.
                        rewards = [row["reward"] for row in one["rows"] if row["family"] == family]
                        self.assertAlmostEqual(one["families"][family], sum(rewards) / 2)

    def test_the_first_request_of_each_prompt_is_the_one_the_single_prompt_run_sent_at_the_head_before(self):
        self.assertEqual([sha256(messages) for messages, _ in first_requests()],
                         [FIRST_REQUESTS[prompt][family]["messages_sha256"] for prompt in PROMPTS for family in FAMILIES])

    def test_eval_json_is_written_after_each_prompt_so_a_failure_in_the_second_keeps_the_headline_s_file(self):
        real, calls, out = score.score_slice, [], scratch() / "out"

        def second_fails(*args, **kwargs):
            calls.append(args[0])
            if len(calls) == 2:
                raise RuntimeError("the second prompt failed")
            return real(*args, **kwargs)
        with patch.object(score, "score_slice", second_fails), self.assertRaisesRegex(RuntimeError, "second prompt failed"):
            run_eval("--stub", "--seed", str(SEED), "--out", str(out))
        result = json.loads((out / "eval.json").read_text())
        self.assertEqual(list(result["results"]), ["plain-guide"])
        self.assertEqual(result["results"]["plain-guide"]["episodes"], 4)
        self.assertEqual(context_env.WORDING, {"wording": None, "wording_sha256": None})  # Today's text is back, as after any end.

    def test_a_wording_file_that_will_not_load_is_refused_before_any_episode(self):
        bad, out = scratch() / "bad.json", scratch() / "out"
        bad.write_text("{}")
        with patch.object(command, "PROMPTS", (("plain-guide", None), ("bad", bad))):
            printed, err, status = run_eval("--stub", "--seed", str(SEED), "--out", str(out))
        self.assertEqual((status, printed, out.exists()), (2, "", False))
        self.assertIn("A wording file is JSON", err)

    def test_a_model_is_loaded_once_and_scores_both_prompts_on_the_same_tasks(self):
        loads, built = [], []
        lm = SimpleNamespace(config=SimpleNamespace(_commit_hash="abc123"))

        def load(name, revision):
            loads.append((name, revision))
            return lm, "the tokenizer"

        def model(*args, **kwargs):
            built.append(args)
            return score.ContextStub()

        label = lambda tokenizer, text, thinking: lambda messages: score.count_tokens(messages)[0]
        out = scratch() / "out"
        with patch.dict(sys.modules, {"transformers": SimpleNamespace(__version__="0")}), \
                patch.object(transformers_model, "load", load), patch.object(transformers_model, "TransformersModel", model), \
                patch.object(command, "use_o200k"), patch.object(token_count, "qwen_counter", label), \
                patch.object(command.fetch_contextbench, "fetch") as fetch:
            printed, _, status = run_eval("--model", "Org/Model@rev", "--seed", str(SEED), "--out", str(out))
        self.assertEqual((status, loads, fetch.call_args.kwargs), (0, [("Org/Model", "rev")], {"vocabulary": True}))
        self.assertEqual([args[:3] for args in built], [(lm, "the tokenizer", "Org/Model")] * 8)  # An episode each, under both prompts.
        for line, prompt in zip(printed.splitlines(), PROMPTS):
            self.assertTrue(line.startswith(f"prompt={prompt} reward="), line)
            self.assertTrue(line.endswith(f" episodes=4 model=Org/Model revision=abc123 seed={SEED} window={WINDOW}"), line)
        result = json.loads((out / "eval.json").read_text())
        self.assertEqual((result["model"], result["revision"]), ("Org/Model", "abc123"))
        self.assertEqual({row["engine"] for one in result["results"].values() for row in one["rows"]}, {"transformers"})

    def test_the_options_are_checked_before_anything_is_fetched_or_made(self):
        with patch.object(command.fetch_contextbench, "fetch") as fetch:
            for argv in (["--per-family", "0"], ["--stub", "--model", "x"], ["--seed", "x"], ["--cells", "nowhere"]):
                with self.subTest(argv=argv):
                    out = scratch() / "out"
                    _, _, status = run_eval("--stub", "--out", str(out), *(["--seed", "1"] if "--seed" not in argv else []), *argv)
                    self.assertEqual(status, 2)
                    self.assertFalse(out.exists())
            fetch.assert_not_called()

    def test_the_same_seed_scores_the_same_episodes_twice(self):
        rows = []
        for n in range(2):
            out = scratch() / "out"
            run_eval("--stub", "--seed", str(SEED), "--out", str(out))
            rows.append([(row["family"], row["reward"], row["n_turns"], row["sent_sha256"], row["streamed_tokens"])
                         for one in json.loads((out / "eval.json").read_text())["results"].values() for row in one["rows"]])
        self.assertEqual(rows[0], rows[1])

    def test_the_output_goes_outside_the_repository_into_a_new_folder_and_the_repository_is_left_as_it_was(self):
        before = sorted(path.name for path in ROOT.iterdir())
        for out in (ROOT / "eval-out", ROOT, scratch()):
            with self.subTest(out=str(out)):
                _, err, status = run_eval("--stub", "--seed", str(SEED), "--out", str(out))
                self.assertEqual(status, 2)
                self.assertIn("--out must be a new folder outside the repository", err)
        self.assertEqual(sorted(path.name for path in ROOT.iterdir()), before)

    def test_thinking_on_is_said_on_each_line_and_in_the_file_and_both_prompts_keep_the_thinking_reserve(self):
        out = scratch() / "out"
        printed, _, status = run_eval("--stub", "--thinking", "--seed", str(SEED), "--out", str(out))
        self.assertEqual(status, 0)
        result = json.loads((out / "eval.json").read_text())
        self.assertEqual(len(printed.splitlines()), 2)
        for line in printed.splitlines():
            self.assertTrue(line.endswith(f" seed={SEED} window={WINDOW} thinking=on"))
        self.assertEqual((result["thinking"], list(result["results"])), ("on", PROMPTS))
        for one in result["results"].values():
            self.assertEqual({(row["reply_cap"], row["usable_window"]) for row in one["rows"]}, {(THINKING_RESERVE, WINDOW - THINKING_RESERVE)})
        # Off, neither says a word of it (the lines above, unchanged, are the stub command's own test).
        out = scratch() / "off"
        run_eval("--stub", "--seed", str(SEED), "--out", str(out))
        result = json.loads((out / "eval.json").read_text())
        self.assertNotIn("thinking", result)
        for one in result["results"].values():
            self.assertEqual({row["reply_cap"] for row in one["rows"]}, {RESERVE})

    def test_a_model_or_the_stub_is_named_and_not_both(self):
        for argv in (["--stub", "--model", "Qwen/Qwen3.5-4B"], []):
            with self.subTest(argv=argv):
                _, err, status = run_eval("--seed", str(SEED), "--out", str(scratch() / "out"), *argv)
                self.assertEqual(status, 2)
                self.assertIn("give --model, or --stub", err)

    def test_the_prompts_are_the_plain_guide_and_the_one_wording_file_that_ships_and_eval_takes_no_wording_of_its_own(self):
        self.assertEqual([(name, wording and wording.relative_to(ROOT).as_posix()) for name, wording in command.PROMPTS],
                         [("plain-guide", None), ("general-recipe", "wording/general-recipe.json")])
        self.assertEqual([path.name for path in (ROOT / "wording").iterdir()], ["general-recipe.json"])
        out = scratch() / "out"
        _, err, status = run_eval("--stub", "--seed", str(SEED), "--out", str(out), "--wording", str(GENERAL))
        self.assertEqual(status, 2)
        self.assertIn("unrecognized arguments: --wording", err)
        self.assertFalse(out.exists())

    @unittest.skipUnless(LANDLOCK, "this host does not confine a worker with Landlock")
    def test_the_stub_command_runs_with_cells_confined_as_a_container_with_no_namespace_needs(self):
        out = scratch() / "out"
        run_eval("--stub", "--seed", str(SEED), "--out", str(out), "--cells", "local")
        result = json.loads((out / "eval.json").read_text())
        self.assertEqual(result["cells"], "local")
        self.assertEqual(result["results"]["plain-guide"]["rows"][0]["context_edits"] > 0, True)  # The scripted cells ran and edited the context.


class VocabularyPinTests(unittest.TestCase):
    """The o200k vocabulary is one more pinned source: fetched with no token, checked against `contextbench.json`'s pin before it is kept."""

    def folder(self):
        """A folder shaped like this one: the pin file, and `.contextbench/` holding links to the 27 sources."""
        root = scratch()
        (root / ".contextbench").mkdir()
        shutil.copyfile(ROOT / "contextbench.json", root / "contextbench.json")
        for name in json.loads((ROOT / "contextbench.json").read_text())["files"]:
            (root / ".contextbench" / name).parent.mkdir(parents=True, exist_ok=True)
            (root / ".contextbench" / name).symlink_to(ROOT / ".contextbench" / name)
        return root

    def fetch(self, root, **kwargs):
        said = io.StringIO()
        with patch.object(fetch_contextbench, "ROOT", root), contextlib.redirect_stdout(said):
            fetch_contextbench.fetch(**kwargs)
        return said.getvalue()

    def test_the_default_fetch_and_a_verify_only_one_need_no_vocabulary(self):
        root = self.folder()
        self.assertEqual(self.fetch(root, verify_only=True).strip(), "Verified 27 source files at " + json.loads(
            (ROOT / "contextbench.json").read_text())["commit"])
        self.assertFalse((root / ".contextbench" / fetch_contextbench.VOCABULARY).exists())

    def test_a_vocabulary_that_is_missing_is_not_made_up_by_a_verify_only_run_and_a_wrong_one_is_refused_and_left_alone(self):
        root = self.folder()
        with self.assertRaisesRegex(FileNotFoundError, "Missing source: o200k_base.tiktoken"):
            self.fetch(root, verify_only=True, vocabulary=True)
        wrong = root / ".contextbench" / fetch_contextbench.VOCABULARY
        wrong.write_bytes(b"not the vocabulary")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch: o200k_base.tiktoken; left untouched"):
            self.fetch(root, vocabulary=True)
        self.assertEqual(wrong.read_bytes(), b"not the vocabulary")

    def test_a_download_is_kept_only_if_it_matches_the_pin_and_asks_for_no_token(self):
        root = self.folder()
        pin = json.loads((ROOT / "contextbench.json").read_text())["vocabulary"]
        asked = []

        def answer(data):
            def urlopen(url, timeout):
                asked.append(url)
                return io.BytesIO(data)
            return urlopen
        with patch.object(fetch_contextbench, "urlopen", answer(b"a different file")):
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                self.fetch(root, vocabulary=True)
        self.assertFalse((root / ".contextbench" / fetch_contextbench.VOCABULARY).exists())  # Nothing wrong is kept.
        self.assertEqual(asked, [pin["url"]])  # A plain URL, a plain request: no header, no token.
        pinned = ROOT / ".contextbench" / fetch_contextbench.VOCABULARY
        if pinned.is_file():
            with patch.object(fetch_contextbench, "urlopen", answer(pinned.read_bytes())):
                self.assertIn("and the o200k vocabulary", self.fetch(root, vocabulary=True))
            self.assertEqual((root / ".contextbench" / fetch_contextbench.VOCABULARY).read_bytes(), pinned.read_bytes())


class CellsTests(unittest.TestCase):
    @unittest.skipUnless(BUBBLEWRAP, "this host allows no namespace")
    def test_auto_takes_bubblewrap_where_the_host_allows_it(self):
        self.assertEqual(settle("bwrap", scratch() / "python"), "bwrap")
        self.assertEqual(settle("auto", scratch() / "python"), "bwrap")

    @unittest.skipUnless(LANDLOCK, "this host does not confine a worker with Landlock")
    def test_auto_takes_the_confined_worker_where_bubblewrap_cannot_start_and_a_setting_is_not_second_guessed(self):
        popen = subprocess.Popen
        with patch("code_runner.subprocess.Popen", side_effect=lambda command, **kwargs: popen(
                ["/usr/bin/bwrap", "--invalid-option"] if command[0] == "/usr/bin/bwrap" else command, **kwargs)), \
                patch("code_runner.START_PAUSE", 0):
            self.assertEqual(settle("auto", scratch() / "python"), "local")
            with self.assertRaisesRegex(RuntimeError, "bubblewrap worker could not start: .*Unknown option"):
                settle("bwrap", scratch() / "python")

    def test_where_no_mode_starts_the_refusal_says_why_of_each(self):
        popen = subprocess.Popen
        with patch("code_runner.subprocess.Popen", side_effect=lambda command, **kwargs: popen(
                ["/usr/bin/bwrap", "--invalid-option"] if command[0] == "/usr/bin/bwrap" else ["/usr/bin/false"], **kwargs)), \
                patch("code_runner.START_PAUSE", 0):
            with self.assertRaisesRegex(RuntimeError, "bubblewrap worker could not start: .*Unknown option.*; local worker could not start"):
                settle("auto", scratch() / "python")

    def test_a_missing_program_is_a_mode_that_did_not_start_and_auto_goes_on(self):
        popen = subprocess.Popen
        ready = [sys.executable, "-S", "-c", "import sys; print('{\"ready\": true}', flush=True); sys.stdin.read()"]

        def bubblewrap_missing(command, **kwargs):  # The other mode's worker is a stub that says it is ready.
            if command[0] == "/usr/bin/bwrap":
                raise FileNotFoundError(2, "No such file or directory", "/usr/bin/bwrap")
            return popen(ready, **kwargs)

        def both_missing(command, **kwargs):
            raise FileNotFoundError(2, "No such file or directory", command[0])
        with patch("code_runner.subprocess.Popen", side_effect=bubblewrap_missing):
            self.assertEqual(settle("auto", scratch() / "python"), "local")
            with self.assertRaisesRegex(RuntimeError, "No such file or directory: '/usr/bin/bwrap'"):
                settle("bwrap", scratch() / "python")
        with patch("code_runner.subprocess.Popen", side_effect=both_missing):
            with self.assertRaisesRegex(RuntimeError, "'/usr/bin/bwrap'.*; .*'/usr/bin/python3'"):
                settle("auto", scratch() / "python")

    def test_the_bubblewrap_worker_starts_by_the_interpreters_real_path_and_one_outside_usr_is_refused(self):
        # Halo's vLLM image: /usr/bin/python3 -> /etc/alternatives/python3 -> /usr/bin/python3.12, and the sandbox binds no /etc.
        root = scratch().resolve()
        (root / "alternatives").symlink_to("/usr/bin/python3.12")
        (root / "python3").symlink_to(root / "alternatives")
        (root / "elsewhere").symlink_to(root / "interpreter")
        started = []

        def record(command, **kwargs):
            started.append(command)
            raise FileNotFoundError(2, "No such file or directory", command[0])
        with patch("code_runner.subprocess.Popen", side_effect=record):
            with patch.object(code_runner, "PYTHON", str(root / "python3")), self.assertRaises(FileNotFoundError):
                CodeRunner(root / "python", "bwrap")
            self.assertEqual(started[0][started[0].index("--chdir") + 2:],
                             ["/usr/bin/python3.12", "-I", "-S", "-B", "/tmp/worker/code_runner.py"])
            with patch.object(code_runner, "PYTHON", str(root / "elsewhere")):
                with self.assertRaisesRegex(RuntimeError, f"^bubblewrap worker could not start: {root}/elsewhere is "
                                                          f"{root}/interpreter, outside the /usr the sandbox binds$"):
                    settle("bwrap", root / "python")
        self.assertEqual(len(started), 1)  # The refused one never started.

    @unittest.skipUnless(BUBBLEWRAP, "this host allows no namespace")
    def test_the_host_path_is_bubblewrap_unless_told_otherwise(self):
        self.assertEqual(code_runner.ISOLATION, "bwrap")
        runner = CodeRunner(scratch() / "python")
        self.addCleanup(runner.close)
        self.assertFalse(runner.local)

    @unittest.skipUnless(LANDLOCK, "this host does not confine a worker with Landlock")
    def test_a_cell_keeps_its_state_across_cells_and_works_in_its_own_folder(self):
        directory = scratch() / "python"
        with patch.object(code_runner, "ISOLATION", "local"):
            e = Environment(count=count, sandbox=directory)
            e.reset()
            self.addCleanup(e.close)

            def run(code):
                return e.step({"name": "run_code", "arguments": {"code": code}})["output"]
            run("x = 41\nimport context_tools\nctx = context_tools.self_context()")
            self.assertEqual(run("print(x + 1)"), "[Stdout]\n42\n")
            self.assertEqual(run("open('note.txt', 'w').write('kept')\nprint(open('note.txt').read())"), "[Stdout]\nkept\n")
            self.assertEqual((directory / "note.txt").read_text(), "kept")
            self.assertEqual(run("import subprocess; print(subprocess.run(['python3', '-c', 'print(6 * 7)'], "
                                 "capture_output=True, text=True).stdout)"), "[Stdout]\n42\n\n")
            self.assertTrue(e.executor.local)
            self.assertIn("PermissionError", run("open('/tmp/elsewhere', 'w').write('no')"))
            self.assertIn("PermissionError", run("open('../elsewhere', 'w').write('no')"))
            self.assertFalse((directory.parent / "elsewhere").exists())

    @unittest.skipUnless(LANDLOCK, "this host does not confine a worker with Landlock")
    def test_a_cell_cannot_read_a_planted_gold_file_the_harness_files_or_the_parents_environment(self):
        root = scratch()
        (root / "instance").mkdir()
        (root / "instance" / "gold.json").write_text('{"answer": "planted-gold"}')
        script = f"""
import json, os, subprocess, sys
import code_runner
from context_env import Context
from halo import WINDOW

def cell(code):
    ctx = Context(lambda messages: 0, WINDOW)
    ctx.append("system", "s")
    return runner.run({{"code": code}}, ctx)["output"]

control = subprocess.run([sys.executable, "-S", "-c", "import os; print(open(f'/proc/{{os.getppid()}}/environ').read())"],
                         capture_output=True, text=True).stdout
runner = code_runner.CodeRunner({str(root / "python")!r}, "local")
try:
    reads = {{
        "gold": cell("print(open('../instance/gold.json').read())"),
        "gold absolute": cell("print(open({str(root / 'instance' / 'gold.json')!r}).read())"),
        "environ": cell("import os; print(open(f'/proc/{{os.getppid()}}/environ').read())"),
        "score.py": cell("print(open({str(ROOT / 'score.py')!r}).read())"),
        "split.json": cell("print(open({str(ROOT / 'split.json')!r}).read())"),
        "the repository": cell("import os; print(os.listdir({str(ROOT)!r}))"),
        "its own environment": cell("import os; print(dict(os.environ))"),
    }}
finally:
    runner.close()
print(json.dumps({{"control": "PLANTED_SECRET=hunter2-planted" in control, "reads": reads}}))
"""
        done = subprocess.run([sys.executable, "-S", "-c", script], cwd=ROOT, capture_output=True, text=True,
                              env={"PLANTED_SECRET": "hunter2-planted", "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(done.returncode, 0, done.stderr)
        result = json.loads(done.stdout)
        self.assertTrue(result["control"], "the control read of the parent's environment found nothing planted")
        for name in ("gold", "gold absolute", "environ", "score.py", "split.json", "the repository"):
            self.assertIn("PermissionError", result["reads"][name], name)
        for name, output in result["reads"].items():
            self.assertNotIn("planted-gold", output, name)
            self.assertNotIn("hunter2-planted", output, name)
            self.assertNotIn("def run_episode", output, name)
        self.assertEqual(result["reads"]["its own environment"], "[Stdout]\n{'LANG': 'C.UTF-8'}\n")

    @unittest.skipUnless(LANDLOCK and ABI >= 4, "this kernel's Landlock does not handle TCP")
    def test_a_cell_is_refused_tcp_signals_to_the_parent_abstract_sockets_and_device_nodes_where_the_kernel_has_the_rules(self):
        tcp, abstract = socket.socket(), socket.socket(socket.AF_UNIX)
        self.addCleanup(tcp.close)
        self.addCleanup(abstract.close)
        tcp.bind(("127.0.0.1", 0))
        tcp.listen()
        abstract.bind(f"\0eval-test-{os.getpid()}")
        abstract.listen()
        runner = CodeRunner(scratch() / "python", "local")
        self.addCleanup(runner.close)
        ctx = Context(lambda messages: 0, WINDOW)
        ctx.append("system", "s")
        port = tcp.getsockname()[1]
        outcomes = runner.run({"code": f"""
import os, socket, stat
def tried(name, fn):
    try:
        fn()
        print(name, 'allowed')
    except OSError as error:
        print(name, type(error).__name__)
tried('connect', lambda: socket.create_connection(('127.0.0.1', {port}), timeout=1))
tried('bind', lambda: socket.socket().bind(('127.0.0.1', 0)))
tried('signal', lambda: os.kill(os.getppid(), 0))
tried('abstract', lambda: socket.socket(socket.AF_UNIX).connect({abstract.getsockname()!r}))
tried('character device', lambda: os.mknod('c', stat.S_IFCHR | 0o600, os.makedev(1, 3)))
tried('block device', lambda: os.mknod('b', stat.S_IFBLK | 0o600, os.makedev(7, 0)))
tried('a file', lambda: open('kept', 'w').write('yes'))
"""}, ctx)["output"]
        seen = dict(line.rsplit(" ", 1) for line in outcomes.splitlines()[1:])
        self.assertEqual(seen["connect"], "PermissionError")  # ABI 4: no TCP, whatever the port.
        self.assertEqual(seen["bind"], "PermissionError")
        self.assertEqual((seen["character device"], seen["block device"]), ("PermissionError",) * 2)
        self.assertEqual(seen["a file"], "allowed")
        if ABI >= 6:  # Signals and abstract sockets stay inside the worker's own domain.
            self.assertEqual((seen["signal"], seen["abstract"]), ("PermissionError",) * 2)

    @unittest.skipUnless(LANDLOCK, "this host does not confine a worker with Landlock")
    def test_closing_the_worker_ends_what_a_cell_started_and_a_stuck_cell_is_stopped(self):
        runner = CodeRunner(scratch() / "python", "local")
        ctx = Context(lambda messages: 0, WINDOW)
        ctx.append("system", "s")
        child = runner.run({"code": "import subprocess; print(subprocess.Popen(['sleep', '60']).pid)"}, ctx)["output"]
        pid = int(child.split("\n")[1])
        os.kill(pid, 0)  # Running.
        with self.assertRaises(TimeoutError):
            runner.run({"code": "while True: pass", "timeout_seconds": 1}, ctx)
        for _ in range(100):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            self.fail("the child of a stopped cell is still running")


class Tokenizer:
    """The parts of a tokenizer `TransformersModel` calls, with the ids and the text it answers."""

    eos_token_id = 9

    def __init__(self, reply=""):
        self.reply, self.rendered = reply, []

    def apply_chat_template(self, messages, **kwargs):
        self.rendered.append((messages, kwargs))
        return "the prompt"

    def __call__(self, text, add_special_tokens):
        assert text == "the prompt" and add_special_tokens is False
        return {"input_ids": [1, 2, 3]}

    def decode(self, ids, **kwargs):
        assert kwargs == {"skip_special_tokens": True, "clean_up_tokenization_spaces": False}
        return self.reply


CALL = "<tool_call>\n<function=run_code>\n<parameter=code>\nprint(1)\n</parameter>\n</function>\n</tool_call>"


class ToolCallTests(unittest.TestCase):
    def read(self, text, tools=(TOOL,)):
        content, calls = tool_calls(text, [{"type": "function", "function": t} for t in tools])
        return content, [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls]

    def test_a_reply_without_a_call_is_text(self):
        self.assertEqual(self.read("```python\nprint(1)\n```\nREADY_FOR_NEXT_OP"), ("```python\nprint(1)\n```\nREADY_FOR_NEXT_OP", []))
        self.assertEqual(self.read(""), ("", []))
        self.assertEqual(self.read("A <tool_call> that is only talked about."), ("A <tool_call> that is only talked about.", []))

    def test_a_call_gives_the_text_before_it_and_its_arguments(self):
        self.assertEqual(self.read(CALL), (None, [("run_code", {"code": "print(1)"})]))
        self.assertEqual(self.read("Let me run it.\n\n" + CALL), ("Let me run it.\n\n", [("run_code", {"code": "print(1)"})]))
        # One newline is taken from each end of a value; the rest, indentation and blank lines too, is the code.
        self.assertEqual(self.read("<tool_call>\n<function=run_code>\n<parameter=code>\n\nif 1:\n    x = '<'\n\n</parameter>\n"
                                   "</function>\n</tool_call>")[1], [("run_code", {"code": "\nif 1:\n    x = '<'\n"})])

    def test_the_schema_types_a_value_and_null_and_unknown_names_stay_what_they_are(self):
        call = lambda body: f"<tool_call>\n<function=run_code>\n{body}</function>\n</tool_call>"
        param = lambda name, value: f"<parameter={name}>\n{value}\n</parameter>\n"
        self.assertEqual(self.read(call(param("code", "1") + param("timeout_seconds", "5")))[1],
                         [("run_code", {"code": "1", "timeout_seconds": 5})])
        self.assertEqual(self.read(call(param("code", "x") + param("timeout_seconds", "soon")))[1],
                         [("run_code", {"code": "x", "timeout_seconds": "soon"})])
        self.assertEqual(self.read(call(param("code", "null")))[1], [("run_code", {"code": None})])
        self.assertEqual(self.read(call(param("flavour", "7")))[1], [("run_code", {"flavour": "7"})])
        self.assertEqual(self.read(call(""))[1], [("run_code", {})])

    def test_two_calls_are_two_and_a_call_cut_at_the_reply_cap_keeps_the_parameters_that_closed(self):
        self.assertEqual([name for name, _ in self.read(CALL + "\n" + CALL.replace("print(1)", "print(2)"))[1]], ["run_code"] * 2)
        # As vLLM 0.35 handed it over: the call is there, and a parameter that was still open when the text ended is not.
        self.assertEqual(self.read("<tool_call>\n<function=run_code>\n<parameter=code>\nprint(1")[1], [("run_code", {})])
        self.assertEqual(self.read("<tool_call>\n<function=run_code>\n<parameter=code>\na\n<parameter=timeout_seconds>\n3\n")[1],
                         [("run_code", {"code": "a"})])
        self.assertEqual(self.read("<tool_call>\n<function=run_code>\n<parameter=code>\na\n</parameter>\n<parameter=timeout_seconds>\n3")[1],
                         [("run_code", {"code": "a"})])
        self.assertEqual(self.read("<function=run_code>\n<parameter=code>\nprint(1)\n</parameter>\n</function>")[1],
                         [("run_code", {"code": "print(1)"})])  # No `<tool_call>` around it.

    def test_a_call_cut_inside_its_name_is_text_and_one_cut_inside_a_parameter_has_none(self):
        text = "<tool_call>\n<function=run_code"
        self.assertEqual(self.read(text), (text, []))
        self.assertEqual(self.read("<tool_call>\n<function=run_code>\n<parameter=code"), (None, [("run_code", {})]))


# What `TransformersModel` asks of a model: its config's end of text, 7 here, beside the tokenizer's end of turn, 9.
MODEL = SimpleNamespace(config=SimpleNamespace(get_text_config=lambda: SimpleNamespace(eos_token_id=7)))


class TransformersModelTests(unittest.TestCase):
    def model(self, reply, made, **kwargs):
        tokenizer = Tokenizer(reply)
        model = TransformersModel(MODEL, tokenizer, "stand-in", version="0", tools=[TOOL], **kwargs)
        model.generate = lambda ids, cap, stops: (setattr(model, "asked", (ids, cap, stops)), made)[1]
        return model, tokenizer

    def test_a_request_is_rendered_as_the_server_renders_it_and_counted_with_the_ids_it_sends(self):
        model, tokenizer = self.model("hello", [5, 9])
        messages = [{"role": "user", "content": "go"},
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "c", "type": "function", "function": {"name": "run_code", "arguments": '{"code": "1"}'}}]}]
        self.assertEqual(model.count(messages), 3)
        rendered, kwargs = tokenizer.rendered[-1]
        self.assertEqual(rendered[1]["tool_calls"][0]["function"]["arguments"], {"code": "1"})  # A mapping: the template reads items.
        self.assertEqual(kwargs, {"tools": [{"type": "function", "function": TOOL}], "tokenize": False,
                                  "add_generation_prompt": True, "enable_thinking": False})
        self.assertEqual(model(messages[:1]), "hello")
        self.assertEqual(model.asked, ([1, 2, 3], min(RESERVE, WINDOW - 3), [7, 9]))
        self.assertEqual((model.prompt_tokens, model.completion_tokens, model.calls, model.count_mismatches), (3, 2, 1, 0))

    def test_a_reply_that_ended_at_either_stop_is_text_and_one_that_did_not_is_cut_at_the_cap(self):
        for made in ([5, 6, 9], [5, 6, 7]):  # The end of turn, and the config's end of text.
            with self.subTest(made=made):
                model, _ = self.model("done", made)
                self.assertEqual(model([{"role": "user", "content": "go"}]), "done")
                self.assertEqual(model.truncated_calls, 0)
        model, _ = self.model("and so on", [5, 6])  # Cut, it says so, as a cut call does: no recorded row takes it.
        self.assertEqual(model([{"role": "user", "content": "go"}]), {"text": "and so on", "reply_cap": model.asked[1]})
        self.assertEqual(model.truncated_calls, 1)

    def test_a_tool_call_reaches_the_agent_as_the_server_hands_it_over(self):
        model, _ = self.model("On it.\n" + CALL, [5, 9])
        self.assertEqual(model([{"role": "user", "content": "go"}]),
                         {"name": "run_code", "arguments": {"code": "print(1)"}, "text": "On it.\n"})
        model, _ = self.model(CALL + "\n" + CALL, [5, 9])
        reply = model([{"role": "user", "content": "go"}])
        self.assertEqual((reply["name"], reply["error"]), ("run_code", "Expected one run_code call, got run_code, run_code"))
        # A call cut at the cap: `length`, as vLLM reports it, calls or not; the call has no arguments, and the Environment
        # tells the model it was cut off.
        model, _ = self.model("<tool_call>\n<function=run_code>\n<parameter=code>\nprint(1", [5, 6])
        reply = model([{"role": "user", "content": "go"}])
        self.assertEqual(reply, {"name": "run_code", "arguments": {}, "text": "", "reply_cap": min(RESERVE, WINDOW - 3)})
        self.assertEqual(model.truncated_calls, 1)
        model, _ = self.model("<tool_call>\n<function=run_code>\n<parameter=code>\nprint(1)\n</parameter>\n</function>\n</tool_call>", [5, 6])
        self.assertEqual(model([{"role": "user", "content": "go"}])["reply_cap"], min(RESERVE, WINDOW - 3))  # Whole, but not ended.
        self.assertEqual(model.truncated_calls, 1)

    def test_a_request_with_a_temperature_or_a_seed_is_refused_as_this_route_decodes_greedily(self):
        for kwargs in ({"temperature": 0.7}, {"seed": 3}, {"temperature": 0.7, "seed": 3}):
            with self.subTest(**kwargs):
                model, _ = self.model("hello", [5, 9], **kwargs)
                with self.assertRaisesRegex(ValueError, "greedily"):
                    model([{"role": "user", "content": "go"}])
                self.assertEqual(model.calls, 0)
        model, _ = self.model("hello", [5, 9], temperature=0, seed=0)  # What every run of the launcher asks.
        self.assertEqual(model([{"role": "user", "content": "go"}]), "hello")

    def test_thinking_off_the_first_request_of_an_episode_is_the_one_28a1ebc_made(self):
        # kv_store at the first training seed, counted at a third of the characters: what the template was asked to render
        # (the messages and the arguments, as the sha256 of their JSON) and what `generate` was given, as 28a1ebc had them.
        model, tokenizer = self.model("", [])
        asked = []

        def generate(ids, cap, stops):
            asked.append([ids, cap, stops])
            raise StopIteration
        model.generate = generate
        with contextlib.suppress(StopIteration):
            score.run_episode("kv_store", SPLIT["train"]["seeds"][0], model, scratch() / "image", mode="context",
                              counter=lambda messages: sum(len(m["content"]) // 3 for m in messages))
        self.assertEqual([hashlib.sha256(json.dumps(list(r)).encode()).hexdigest() for r in tokenizer.rendered],
                         ["657a209965b880a38c200b4568aa764faf7202403b85b2003eb3e9692e637cc7"] * 2)
        self.assertEqual(asked, [[[1, 2, 3], 2048, [7, 9]]])

    def test_thinking_on_the_template_opens_the_think_block_the_cap_is_the_thinking_reserve_and_the_reasoning_is_read_out(self):
        go = [{"role": "user", "content": "go"}]
        model, tokenizer = self.model("Let me see.\nThe key is a.\n</think>\n\nOn it.\n" + CALL, [5, 9], thinking=True)
        self.assertEqual(model(go), {"name": "run_code", "arguments": {"code": "print(1)"}, "text": "On it.\n",
                                     "reasoning": "Let me see.\nThe key is a."})
        self.assertTrue(tokenizer.rendered[-1][1]["enable_thinking"])
        self.assertEqual(model.asked[1], min(THINKING_RESERVE, WINDOW - 3))
        model, _ = self.model("Short.\n</think>\n\ndone", [5, 9], thinking=True)
        self.assertEqual(model(go), {"text": "done", "reasoning": "Short."})
        model, _ = self.model("Still weighing whether", [5, 6], thinking=True)  # Cut at the cap inside its thinking: nothing said.
        self.assertEqual((model(go), model.truncated_calls),
                         ({"text": "", "reply_cap": THINKING_RESERVE, "reasoning": "Still weighing whether"}, 1))
        # The context keeps it where the template does: on the reply, as `reasoning_content`.
        environment = Environment(count=count, sandbox=scratch(), reserve=THINKING_RESERVE)
        environment.reset("S", "go")
        environment.step({"text": "done", "reasoning": "Short."})
        self.assertEqual(environment.context()[-1], {"role": "assistant", "content": "done", "reasoning_content": "Short."})
        environment.close()
        model, _ = self.model("a </think> b", [5, 9])  # Off, a close of a think block is text, as it was.
        self.assertEqual(model(go), "a </think> b")

    def test_any_other_path_is_not_found(self):
        model, _ = self.model("", [])
        with self.assertRaisesRegex(RuntimeError, "HTTP 404"):
            model.get("/version")
        self.assertEqual(model.engine, "transformers")


if __name__ == "__main__":
    unittest.main()
