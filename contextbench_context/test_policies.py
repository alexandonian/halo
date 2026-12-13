"""Offline tests for the ideal harness policies and the SFT rows; training and development seeds only."""

from collections import Counter
import functools
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest
from unittest.mock import patch

import context_env
from context_env import FIXED, TOOL, tool_call
from policies import KV, Needle, OPEN, POLICIES, Sudoku, call
import score
from halo import THINKING_RESERVE, reserve_for
from score import PARAMETERS, ROOT, run_episode, stub_model
from contextbench import tokens
from contextbench.stream import ADVANCE_MARKER, Op, render_op
from contextbench.tokens import count_tokens
from sft_rows import MAX_LENGTH, THIN, target_kind, trainer_row, write_rows
import token_count
from token_count import qwen_counter
from test_plumbing import scratch
from local_model import LocalModel
from test_token_count import Falsy, openai_form, vllm_tokenize
from test_wording import LINE

SPLIT = json.loads((ROOT / "split.json").read_text())
TRAIN = SPLIT["train"]["seeds"]
DEVELOPMENT = [task["seed"] for task in SPLIT["development"]["tasks"]]
KINDS = ("live_start", "policy", "live_after")


def scripted(messages):
    return count_tokens(messages)[0]


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def policy_transitions(summary, episode_):
    """The transitions of a policy episode the file was written from."""
    folder = Path(summary["path"]).parent / "episodes" / f"{episode_['family']}-{episode_['seed']}-policy"
    return [json.loads(line) for line in (folder / "transitions.jsonl").read_text().splitlines()]


def query_calls(transitions):
    """The turns of a policy episode whose call answers a query, read from ContextBench's own header on the op: a
    kv op is `get N` and a log op `query N`, where a batch or a chunk is neither."""
    return {t for t, row in enumerate(transitions) if isinstance(row["action"], dict)
            and row["observation"][-1]["content"].startswith(("=== get ", "=== query "))}


def stream(family, seed):
    """The chunks as the stream delivers them (the generator's operations; the answers are not read)."""
    instance = importlib.import_module(f"contextbench.tasks.{family}.generate").generate(seed=seed, **PARAMETERS[family])
    return [render_op(Op.from_dict(chunk), remaining=len(instance["chunks"]) - step)
            for step, chunk in enumerate(instance["chunks"], 1)]


@functools.cache
def default_file():
    """The file the SFT run will use, at the defaults and the estimate counter, written once for the tests that read it."""
    summary = write_rows(scratch() / "all", scripted=True)
    return summary, read_rows(summary["path"]), read_rows(summary["meta"])


def episode(family, seed, model):
    folder = scratch() / family
    run_episode(family, seed, model, folder, mode="context", counter=scripted)
    return [json.loads(line) for line in (folder / "transitions.jsonl").read_text().splitlines()]


class Recorder:
    def __init__(self, policy):
        self.policy, self.seen = policy, []

    def __call__(self, messages):
        reply = self.policy(messages)
        self.seen.append((messages, reply))
        return reply


class PolicyTests(unittest.TestCase):
    def test_full_marks_on_development_and_training_seeds(self):
        for family, policy in POLICIES.items():
            seeds = [t["seed"] for t in SPLIT["development"]["tasks"] if t["family"] == family]
            for seed in seeds + TRAIN:
                with self.subTest(family=family, seed=seed):
                    row = run_episode(family, seed, policy(), scratch() / family,
                                      mode="context", counter=scripted)
                    self.assertEqual(row["grader_valid"], 1)
                    self.assertEqual(row["reward"], 1)
                    self.assertEqual((row["window"], row["usable_window"]), (32768, 30720))
                    self.assertEqual(row["n_turns"], row["n_ops"])
                    self.assertLessEqual(row["agent_peak_tokens"], 30720)
                    self.assertGreater(row["context_edits"], 0)

    def test_replies_are_a_function_of_the_messages_alone(self):
        for family, policy in POLICIES.items():
            recorder = Recorder(policy())
            run_episode(family, TRAIN[0], recorder, scratch() / family, mode="context",
                        counter=scripted)
            fresh = policy()  # Never saw an earlier turn, the instance or its reference.
            self.assertEqual(vars(fresh), {})
            self.assertTrue(recorder.seen)
            for messages, reply in recorder.seen:
                self.assertEqual(fresh(messages), reply)

    def test_kv_reply_is_kvstore_bookkeeping_latest_set_wins(self):
        reply = KV().reply("=== get 0 (0 op(s) remaining after this) ===\nGET K00001\n(Report it.)",
                           "SET K00001 = old\nSET K00001 = new\n")
        self.assertEqual(reply, "<<<ANSWER key=K00001>>>\nnew\n<<<ANSWER END>>>\nREADY_FOR_NEXT_OP")


class RowTests(unittest.TestCase):
    def test_a_row_is_one_policy_turn_and_only_that_turn_is_marked(self):
        out = scratch() / "rows"
        summary = write_rows(out, seeds=TRAIN[:1], scripted=True, thin=1)
        rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), summary["rows"])
        self.assertEqual({row["family"] for row in rows}, set(POLICIES))
        self.assertEqual(summary["bytes"], (out / "rows.jsonl").stat().st_size)
        low, middle, high = summary["tokens_per_row"].values()
        self.assertTrue(0 < low <= middle <= high)
        self.assertEqual(summary["largest_row"]["tokens"], high)
        self.assertIsNone(summary["loss_span"])  # Only the real tokenizer checks it.
        for row in rows:
            self.assertEqual(row["seed"], TRAIN[0])
            reply = row["messages"][-1]
            self.assertEqual(reply["role"], "assistant")
            self.assertEqual(row["loss_mask"], [0] * (len(row["messages"]) - 1) + [1])
            self.assertEqual(row["tools"], [{"type": "function", "function": TOOL}])
            self.assertTrue(low <= scripted(row["messages"]) <= high)
            if "tool_calls" in reply:  # The shape LocalModel's replies take in the context.
                (call,) = reply["tool_calls"]
                self.assertEqual((call["type"], call["function"]["name"]), ("function", "run_code"))
                self.assertIn("code", call["function"]["arguments"])  # A mapping, as the template takes it.
            else:
                self.assertIsInstance(reply["content"], str)
        transitions = [json.loads(line) for line in
                       (out / "episodes" / f"kv_store-{TRAIN[0]}-policy" / "transitions.jsonl").read_text().splitlines()]
        for t in transitions:  # The episode records what the counter measured at each step.
            self.assertEqual(t["tokens"], {"request": scripted(t["observation"]),
                                           "continuation": scripted(t["context"])})
        policy = [row for row in rows if row["kind"] == "policy"]
        kv = [row for row in policy if row["family"] == "kv_store"]
        self.assertEqual([row["messages"][:-1] for row in kv],
                         [token_count.template_form(t["observation"]) for t in transitions])
        for before, after in zip(policy, policy[1:]):  # The model sees its own turn on the next row.
            if before["family"] == after["family"]:
                self.assertIn(before["messages"][-1], after["messages"])

    @unittest.skipUnless(importlib.util.find_spec("transformers") and os.environ.get(token_count.ROOT_VARIABLE),
                         "needs transformers and HALO_MODEL_ROOT at the real model folder")
    def test_real_tokenizer_rows_fit_the_window_and_split_the_loss(self):
        # ContextBench counts the episodes' snapshots without tiktoken, as in the image: this Python's tiktoken would fetch its
        # vocabulary where it has none cached.
        with patch.object(tokens, "_ENCODER", None), patch.object(tokens, "_ENCODER_NAME", "_failed"):
            summary = write_rows(scratch() / "real", ["needle_retention"], TRAIN[:1], thin=1)  # Every policy row, every kind.
        self.assertEqual({row["kind"] for row in read_rows(summary["path"])}, set(KINDS))
        self.assertEqual(summary["loss_span"], {"checked": summary["rows"], "passed": summary["rows"],
                                                "failures": []})
        self.assertEqual(summary["counter"], f"{token_count.MODEL} at {token_count.REVISION} offline tokenizer and chat template, thinking off")
        self.assertLessEqual(summary["largest_row"]["tokens"], MAX_LENGTH)
        self.assertEqual(summary["largest_row"]["seed"], TRAIN[0])
        counter = qwen_counter()  # Recounted from the rows as written, not from the writer's own figures.
        for row in read_rows(summary["path"]):
            self.assertLessEqual(counter(row["messages"]), MAX_LENGTH)
        # A row's calls hold mappings. What the server's `/tokenize` counts of the same messages in the form `LocalModel`
        # sends (the arguments a JSON string) is what the writer counted, for the prompt and for the whole row.
        tokenizer = token_count.qwen_tokenizer()
        server = LocalModel(model="stand-in", tools=[context_env.TOOL])
        rows = [row for row in read_rows(summary["path"]) if any(m.get("tool_calls") for m in row["messages"])]
        self.assertGreater(len(rows), 4)
        for row in rows:
            self.assertTrue(all(isinstance(c["function"]["arguments"], dict)
                                for m in row["messages"] for c in m.get("tool_calls", [])))
            for messages in (row["messages"][:-1], row["messages"]):
                with patch.object(server, "post", vllm_tokenize(tokenizer)):
                    self.assertEqual(server.count(openai_form(messages)), counter(messages))

    def test_every_row_is_checked_with_a_tokenizer_that_has_no_length(self):
        fake = Falsy()  # Its renders are never a prefix, so a check that ran would fail every row.
        with patch("sft_rows.qwen_tokenizer", return_value=fake), patch("token_count.qwen_tokenizer", return_value=fake):
            summary = write_rows(scratch() / "falsy", ["needle_retention"], TRAIN[:1])
        loss = summary["loss_span"]
        self.assertEqual((loss["checked"], loss["passed"], len(loss["failures"])),
                         (summary["rows"], 0, summary["rows"]))

    def test_rows_refuse_every_family_s_held_out_development_and_release_seeds_and_any_other_family_before_generating(self):
        refused = [([family], [seed]) for family in POLICIES for seed in
                   [*SPLIT["held_out"]["seeds"], *DEVELOPMENT, *SPLIT["release_seeds"]]]
        refused += [(None, [TRAIN[0], 2000]), (["elsewhere"], None), (["kv_store", "elsewhere"], None)]
        for families, seeds in refused:
            with patch("score.importlib.import_module") as generator:
                out = scratch() / "refused"
                with self.assertRaises(ValueError):
                    write_rows(out, families, seeds, scripted=True)
                generator.assert_not_called()
                self.assertFalse(out.exists())

    def test_documented_command_writes_rows_and_refuses_development_seeds(self):
        def command(*arguments):
            return subprocess.run(
                [sys.executable, "-S", "sft_rows.py", "--scripted-counter", *arguments], cwd=ROOT,
                env={"PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True)

        done = command("--families", "needle_retention", "--seeds", str(TRAIN[0]),
                       "--out", str(scratch() / "cli"))
        self.assertEqual(done.returncode, 0, done.stderr)
        kept = {kind: sum(e["rows"] for e in json.loads(done.stdout)["episodes"] if e["kind"] == kind)
                for kind in KINDS}
        # The policy's turns 22 and 45 of its 64 ((turn + 1) % 23 == 0; it answers no query), and a row after each first call.
        # A live start is kept while the do-nothing run's context still fits: the three fixed rows leave room for five.
        self.assertEqual(kept, {"live_start": 5, "policy": 2, "live_after": 5})
        every = command("--families", "needle_retention", "--seeds", str(TRAIN[0]), "--thin", "1",
                        "--out", str(scratch() / "cli-every"))
        self.assertEqual(every.returncode, 0, every.stderr)
        (policy,) = (e for e in json.loads(every.stdout)["episodes"] if e["kind"] == "policy")
        self.assertEqual((policy["rows"] + policy["dropped"], policy["turns"]), (64, 64))  # Every turn of today's run.
        self.assertNotEqual(command("--thin", "0", "--out", str(scratch() / "cli-thin")).returncode, 0)
        refused = command("--seeds", str(DEVELOPMENT[0]), "--out", str(scratch() / "cli-refused"))
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("training families and training seeds only", refused.stderr)

    def test_a_reply_that_runs_a_fence_is_read_as_the_reply_not_as_the_tool_result_and_one_its_cell_folded_is_refused(self):
        # Such a turn leaves the cell's call and result after the reply, so reading the reply at [-1] would train on the
        # tool result: it is read where it is. A cell can edit the context, and one that folds the reply away leaves nothing
        # to read: the build stops. A fence that never runs (another tag) is plain text and stays a row.
        def answering(text):  # A policy answers a chunk with its call (a row's target always is one) and a result with `text`.
            class Answers(KV):
                def reply(self, chunk, output):
                    return text
            return Answers

        fenced = "Check.\n```python\nprint(1)\n```\nREADY_FOR_NEXT_OP"
        with patch.dict(POLICIES, {"kv_store": answering(fenced)}):
            out = scratch() / "fenced"
            write_rows(out, ["kv_store"], TRAIN[:1], scripted=True)
        replies = [row["messages"][-1] for row in read_rows(out / "rows.jsonl") if not row["messages"][-1].get("tool_calls")]
        self.assertTrue(replies)
        self.assertEqual({json.dumps(reply) for reply in replies}, {json.dumps({"role": "assistant", "content": fenced})})
        fold = f"v.collapse([m.id for m in v.messages[{FIXED}:]], summary='folded')\nctx.write(v, allow_loss=True)\n"
        folding = "Folded.\n```python\n" + OPEN + fold + "```\nREADY_FOR_NEXT_OP"  # The reply too, which is the newest row.
        with patch.dict(POLICIES, {"kv_store": answering(folding)}):
            with self.assertRaisesRegex(ValueError, r"kv_store seed %d turn 1: .*its cell changed the reply" % TRAIN[0]):
                write_rows(scratch() / "folded", ["kv_store"], TRAIN[:1], scripted=True)
        text = "```bash\nls\n```\nREADY_FOR_NEXT_OP"
        with patch.dict(POLICIES, {"kv_store": answering(text)}):
            out = scratch() / "unrun"
            write_rows(out, ["kv_store"], TRAIN[:1], scripted=True)
        rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
        replies = [row["messages"][-1] for row in rows if not row["messages"][-1].get("tool_calls")]
        self.assertTrue(replies and len(replies) < len(rows))  # Replies and first calls both.
        self.assertEqual({reply["content"] for reply in replies}, {text})


# The first row of each kind that 28a1ebc wrote for kv_store at the first training seed with the estimate counter, as the
# sha256 of its line, and the file's: thinking off, this head writes the same bytes.
ROWS_28A1EBC = {"live_start": "e225b66620b4224ef6ba8f948bf3faf3ab7c4de985298a335285b59bdae855d5",
                "policy": "0b11d3cb124ab342e1d71e74a5658c4d7d4a3cfb91c316f2301a7ea167001e7c",
                "live_after": "151bdf98c6f664368ebc6a35e5392d3c441078335382125bf565cd01bd860750"}
FILE_28A1EBC = (84, "ac53a196c332308f61b26c13e32c7f930534f998d9f822417539ded1c6f4c119")


def recorded_run(model=None, thinking=False, seed=TRAIN[0], tool=None, family="kv_store"):
    """A run folder as `score.py --api-model --split train` writes one, of the task at `seed` (kv_store's short one), played by
    `model` (the family's ideal policy) with the thinking switch `thinking`; `tool` is the tool its requests carried."""
    out = scratch() / "run"
    condition = {**score.STUB, "engine": "api", "thinking": score.thinking({token_count.SWITCH: thinking})}
    short = {"kv_store": dict(records=2, queries=1)} if family == "kv_store" else {}
    with patch.dict(score.PARAMETERS, short), patch.object(score, "TOOL", tool or context_env.TOOL):
        score.score_slice(out, lambda: model or POLICIES[family](), model_name="example-org/teacher-model", revision=None,
                          mode="context", counter=scripted, reserve=reserve_for(thinking), condition=condition, split="train",
                          tasks=[{"family": family, "seed": seed}])
    return out


class RecordedTests(unittest.TestCase):
    """Rows from a run folder of recorded episodes (`--episodes`): a row a request of each episode that scored 1.0."""

    def test_a_full_score_episode_gives_a_row_per_request_and_a_part_score_one_gives_none(self):
        full, part = recorded_run(), recorded_run(stub_model)
        summary = write_rows(scratch() / "rows", scripted=True, runs=[full, part])
        transitions = [json.loads(line) for line in (full / f"kv_store-{TRAIN[0]}" / "transitions.jsonl").read_text().splitlines()]
        rows = read_rows(summary["path"])
        self.assertEqual([(e["reward"], e["rows"], e["dropped"]) for e in summary["episodes"]], [(1.0, len(transitions), 0), (0.0, 0, 0)])
        self.assertEqual({row["kind"] for row in rows}, {"recorded"})  # No policy row: none was asked for.
        for transition, row in zip(transitions, rows):  # The context as sent, and the reply as the context keeps it.
            self.assertEqual(row["messages"][:-1], token_count.template_form(transition["observation"]))
            reply = row["messages"][-1]
            if isinstance(transition["action"], dict):
                self.assertEqual(reply["tool_calls"][0]["function"]["arguments"], transition["action"]["arguments"])
            else:
                self.assertEqual(reply, {"role": "assistant", "content": transition["action"]})
            self.assertLessEqual(scripted(row["messages"]), MAX_LENGTH)
        self.assertEqual({(m["kind"], m["model"], "run" in m) for m in read_rows(summary["meta"])},
                         {("recorded", "example-org/teacher-model", False)})
        self.assertIsNone(write_rows(scratch() / "none", scripted=True, runs=[part])["tokens_per_row"])

    def test_a_release_development_held_out_or_fresh_seed_is_refused_before_anything_is_made(self):
        # The run folders are planted: no episode is played and no task generated at those seeds. One beside them is good.
        good = recorded_run()
        held_out = SPLIT["held_out"]["seeds"][0]
        for family, seed, why in (*((family, SPLIT["release_seeds"][0], "Release seeds are refused") for family in POLICIES),
                                  *((family, seed, "") for family in POLICIES for seed in (DEVELOPMENT[0], held_out)),
                                  ("kv_store", score.FRESH, "Seed is not admitted"), ("elsewhere", TRAIN[0], "Only training families")):
            with self.subTest(family=family, seed=seed):
                run = scratch()
                (run / "results.jsonl").write_text(json.dumps({"kind": "task", "family": family, "seed": seed, "mode": "context",
                                                               "thinking": "off", "reward": 0.0}) + "\n")
                out = scratch() / "refused"
                with patch("score.importlib.import_module") as generator, self.assertRaises(ValueError) as refused:
                    write_rows(out, scripted=True, runs=[good, run])
                self.assertIn(f"{family} seed {seed} is not a training seed ({why}", str(refused.exception))
                generator.assert_not_called()
                self.assertFalse(out.exists())

    def test_a_teacher_run_under_the_general_recipe_gives_rows_the_check_accepts_and_they_carry_its_prompt(self):
        recipe = ROOT / "wording" / "general-recipe.json"
        context_env.use_wording(recipe)
        try:
            run = recorded_run()
        finally:
            context_env.use_wording(None)
        rows = read_rows(write_rows(scratch() / "rows", scripted=True, runs=[run])["path"])
        self.assertTrue(rows)
        self.assertTrue(all(LINE in row["messages"][1]["content"] for row in rows))

    def test_sudoku_s_training_seeds_reach_teacher_rows_as_the_other_families_do(self):
        run = recorded_run(family="sudoku_sketchpad", seed=TRAIN[1])
        summary = write_rows(scratch() / "rows", scripted=True, runs=[run])
        rows = read_rows(summary["path"])
        self.assertEqual({(row["family"], row["seed"], row["kind"]) for row in rows}, {("sudoku_sketchpad", TRAIN[1], "recorded")})
        self.assertEqual([(e["reward"], e["rows"], e["dropped"]) for e in summary["episodes"]], [(1.0, len(rows), 0)])

    def test_an_episode_of_another_mode_thinking_switch_or_tool_is_refused(self):
        run = recorded_run()
        with self.assertRaisesRegex(ValueError, r'ran context mode with thinking off, and these rows are context mode with thinking '
                                                r'\{"enable_thinking": true\}'):
            write_rows(scratch() / "x", scripted=True, thinking=True, runs=[run])
        other = {**context_env.TOOL, "description": context_env.TOOL["description"] + " Another head's text."}
        with self.assertRaisesRegex(ValueError, "was not sent the head's tool"):
            write_rows(scratch() / "x", scripted=True, runs=[recorded_run(tool=other)])
        baseline = scratch()
        (baseline / "results.jsonl").write_text(json.dumps({"kind": "task", "family": "kv_store", "seed": TRAIN[0], "mode": "baseline",
                                                            "thinking": "off", "reward": 1.0}) + "\n")
        with self.assertRaisesRegex(ValueError, "ran baseline mode"):
            write_rows(scratch() / "x", scripted=True, runs=[baseline])

    def test_with_thinking_on_a_reply_s_reasoning_is_on_its_row_and_the_policies_rows_play_at_the_thinking_reserve(self):
        def thinking(messages):  # The policy, saying why first.
            action = POLICIES["kv_store"]()(messages)
            return {**({"text": action} if isinstance(action, str) else action), "reasoning": f"Turn {len(messages)}."}
        run = recorded_run(thinking, thinking=True)
        rows = read_rows(write_rows(scratch() / "rows", scripted=True, thinking=True, runs=[run])["path"])
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(row["messages"][-1]["reasoning_content"], f"Turn {len(row['messages']) - 1}.")
        summary = [json.loads(line) for line in (run / "results.jsonl").read_text().splitlines()]
        self.assertEqual({(r["reply_cap"], r["thinking"]) for r in summary}, {(THINKING_RESERVE, '{"enable_thinking": true}')})


class ThinkingOffTests(unittest.TestCase):
    def test_thinking_off_every_kind_of_row_is_the_bytes_28a1ebc_wrote(self):
        summary = write_rows(scratch() / "off", ["kv_store"], TRAIN[:1], scripted=True)
        lines = Path(summary["path"]).read_text().splitlines()
        first = {}
        for line in lines:
            first.setdefault(json.loads(line)["kind"], hashlib.sha256(line.encode()).hexdigest())
        self.assertEqual(first, ROWS_28A1EBC)
        self.assertEqual((len(lines), hashlib.sha256(Path(summary["path"]).read_bytes()).hexdigest()), FILE_28A1EBC)


class RowWordingTests(unittest.TestCase):
    def command(self, *arguments, families=("needle_retention",)):
        folder = scratch()
        done = subprocess.run(
            [sys.executable, "-S", str(ROOT / "sft_rows.py"), "--scripted-counter", "--families", *families,
             "--seeds", str(TRAIN[0]), "--out", "rows", *map(str, arguments)], cwd=folder,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True)
        return done, folder / "rows"

    def test_no_wording_rows_meta_and_printed_summary_are_the_base_bytes(self):
        # needle_retention, seed 1000, default thinning: pinned from 6b693fd, with the relative output folder "rows".
        done, out = self.command()
        self.assertEqual(done.returncode, 0, done.stderr)
        for data, expected in (
                ((out / "rows.jsonl").read_bytes(), "261b0ec30f01ae625ee2ce9cf99875511f35bacb8baa27efd63d0bfa6f782c61"),
                ((out / "meta.jsonl").read_bytes(), "3eb5926d2a8ea0d0153467654ac95d890c13d5357ba6e1d6f85e668effc84ce1"),
                (done.stdout.encode(), "6f7b3169f0fdd15433e9d2971a11985c7b48a0f4551e067bab002a1d793bbfa4")):
            self.assertEqual(hashlib.sha256(data).hexdigest(), expected)

    def test_wording_reaches_rows_and_metadata_and_keeps_the_scripted_cells(self):
        recipe = ROOT / "wording" / "general-recipe.json"
        plain, plain_out = self.command()
        done, out = self.command("--wording", recipe)
        self.assertEqual(plain.returncode, 0, plain.stderr)
        self.assertEqual(done.returncode, 0, done.stderr)
        wording = json.loads(recipe.read_bytes())
        identity = {"wording": wording["name"], "wording_sha256": hashlib.sha256(recipe.read_bytes()).hexdigest()}
        summary = json.loads(done.stdout)
        rows, meta = read_rows(out / "rows.jsonl"), read_rows(out / "meta.jsonl")
        self.assertEqual((len(rows), len(meta)), (summary["rows"], summary["rows"]))
        self.assertTrue(rows)
        guide = context_env._TODAY["guide"]
        for edit in wording["edits"]:
            guide = guide.replace(edit["find"], edit["replace"])
        before = {(r["kind"], r["turn"]): r for r in read_rows(plain_out / "rows.jsonl")}
        for row, metadata in zip(rows, meta):
            for record in (summary, row, metadata):
                self.assertEqual({key: record[key] for key in identity}, identity)
            self.assertEqual(row["messages"][0], before[row["kind"], row["turn"]]["messages"][0])
            self.assertEqual(row["messages"][1]["content"], context_env._TODAY["policy"] + "\n\n" + guide)
            # The recipe edits the user guide; ContextBench's system prompt is outside its reach.
            self.assertIn(LINE, row["messages"][1]["content"])
            self.assertEqual([m for m in row["messages"] if m["role"] == "assistant"],
                             [m for m in before[row["kind"], row["turn"]]["messages"] if m["role"] == "assistant"])

    def test_malformed_wording_refuses_before_making_output(self):
        path = scratch() / "wording.json"
        for data, reason in (("{", "Expecting property name"), ('{"name": "bad"}', "A wording file is JSON"),
                             ('{"name": "bad", "edits": [{"find": "absent text", "replace": "x"}]}', "matches 0 times")):
            with self.subTest(data=data):
                path.write_text(data)
                done, out = self.command("--wording", path)
                self.assertEqual(done.returncode, 2, done.stderr)
                self.assertIn(reason, done.stderr)
                self.assertFalse(out.exists())

    def test_wording_with_recorded_episodes_refuses_before_reading_or_writing(self):
        done, out = self.command("--wording", ROOT / "wording" / "general-recipe.json",
                                 "--episodes", scratch() / "not-a-run")
        self.assertEqual(done.returncode, 2, done.stderr)
        self.assertIn("--wording cannot be used with --episodes", done.stderr)
        self.assertFalse(out.exists())


class TrainerTests(unittest.TestCase):
    def test_submitted_config_is_the_exact_training_file(self):
        self.assertEqual(hashlib.sha256((ROOT / "recipes" / "entry-4b.yaml").read_bytes()).hexdigest(),
                         "7f9de677dbb10ac431886849a932186314cf9ac931373fc6b5c7c1e08e166e6f")

    def test_export_refuses_wrong_family_seed_loss_mask_arguments_or_wording(self):
        messages = token_count.template_form([
            {"role": "user", "content": "test"},
            {"role": "assistant", "content": "", "tool_calls": [tool_call("call-1", {"code": "print(1)"})]}])
        row = {"family": "needle_retention", "seed": TRAIN[0], "messages": messages, "loss_mask": [0, 1],
               "tools": [{"type": "function", "function": TOOL}]}
        condition = {"wording": None, "wording_sha256": None}
        self.assertEqual(trainer_row(row, row["family"], TRAIN, condition), {"messages": messages, "tools": row["tools"]})
        for changes, reason in (({"family": "elsewhere"}, "outside"), ({"seed": 2000}, "outside"),
                                ({"loss_mask": [1, 1]}, "loss mask other than its last message"),
                                ({"loss_mask": [1, 0]}, "loss mask other than its last message"),
                                ({"loss_mask": [1]}, "loss mask other than its last message"),
                                ({"wording": "different"}, "requested wording")):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, reason):
                trainer_row({**row, **changes}, row["family"], TRAIN, condition)
        messages[-1]["tool_calls"][0]["function"]["arguments"] = '{"code": "print(1)"}'
        with self.assertRaisesRegex(ValueError, "not a mapping"):
            trainer_row(row, row["family"], TRAIN, condition)

    def test_trainer_command_keeps_wording_then_family_order_and_exact_serialization(self):
        command = RowWordingTests().command
        recipe = ROOT / "wording" / "general-recipe.json"
        families = ("needle_retention", "sudoku_sketchpad")
        expected = []
        for options in ((), ("--wording", recipe)):
            for family in families:
                done, out = command(*options, families=(family,))
                self.assertEqual(done.returncode, 0, done.stderr)
                rows = read_rows(out / "rows.jsonl")
                self.assertTrue(rows)
                expected.extend(json.dumps({"messages": row["messages"], "tools": row["tools"]}) + "\n" for row in rows)
        done, out = command("--trainer", "--also-wording", recipe, families=families)
        self.assertEqual(done.returncode, 0, done.stderr)
        data = (out / "rows.jsonl").read_bytes()
        self.assertEqual(data, "".join(expected).encode())
        summary = json.loads(done.stdout)
        self.assertEqual(summary["rows"], len(expected))
        self.assertEqual(summary["sha256"], hashlib.sha256(data).hexdigest())


class LiveStartTests(unittest.TestCase):
    """The rows of a live, unedited context: every chunk so far verbatim, no call, and the policy's answer."""

    @classmethod
    def setUpClass(cls):
        out = scratch() / "live"
        cls.rows = read_rows(write_rows(out, seeds=TRAIN[:1], scripted=True, thin=1)["path"])  # thin=1: every policy row too
        cls.live = [row for row in cls.rows if row["kind"] == "live_start"]

    def test_the_context_holds_no_call_and_every_chunk_so_far_verbatim(self):
        for family in POLICIES:
            live = [row for row in self.live if row["family"] == family]
            chunks = stream(family, TRAIN[0])
            self.assertEqual([row["turn"] for row in live], list(range(len(live))))  # A prefix: only the longest are dropped.
            self.assertGreater(len(live), 1)
            for row in live:
                context = row["messages"][:-1]
                with self.subTest(family=family, turn=row["turn"]):
                    self.assertFalse(any(m.get("tool_calls") or m["role"] == "tool" for m in context))
                    self.assertEqual([m["content"] for m in context if m["role"] == "user"
                                      and m["content"].startswith("=== ")], chunks[:row["turn"] + 1])
                    self.assertEqual({m["content"] for m in context if m["role"] == "assistant"} - {ADVANCE_MARKER}, set())
                    self.assertEqual(sum(m["role"] == "assistant" for m in context), row["turn"])  # A marker for each earlier chunk.

    def test_the_target_is_the_policys_answer_to_that_context_and_a_first_call(self):
        for row in self.live:
            context, target = row["messages"][:-1], row["messages"][-1]
            with self.subTest(family=row["family"], turn=row["turn"]):
                action = POLICIES[row["family"]]()(context)
                self.assertEqual((target["role"], target["content"]), ("assistant", ""))
                (stored,) = target["tool_calls"]
                # The arguments are the mapping the template takes, the same call `tool_call` stores as a JSON string.
                self.assertEqual(stored["function"], {"name": "run_code", "arguments": action["arguments"]})
                self.assertEqual(json.dumps(stored["function"]["arguments"]), tool_call("", action["arguments"])["function"]["arguments"])
                self.assertEqual(target_kind(row["messages"]), "first_call")

    def test_the_first_row_is_the_policys_own_first_row(self):
        for family in POLICIES:
            first = {row["kind"]: row for row in self.rows if row["family"] == family and row["turn"] == 0}
            self.assertEqual(first["live_start"]["messages"], first["policy"]["messages"])

    def test_the_row_after_the_first_call_at_turn_0_is_the_policys_own_turn_1(self):
        for family in POLICIES:  # Its run made the same call at turn 0, so its turn 1 is the state after the first call.
            second = {row["kind"]: row for row in self.rows if row["family"] == family and row["turn"] == 1}
            self.assertEqual(second["live_after"]["messages"], second["policy"]["messages"])


def acts_at(family, k):
    """A model that answers the marker until stream turn k, makes the policy's call there, and then does nothing."""
    policy = POLICIES[family]()

    def model(messages):
        markers = sum(m["role"] == "assistant" and m["content"] == ADVANCE_MARKER for m in messages)
        first = markers == k and not any(m.get("tool_calls") for m in messages)
        return policy(messages) if first or messages[-1]["role"] == "tool" else ADVANCE_MARKER
    return model


def shape(context):
    """A context as the first-call test compares it. Left out, because a live context cannot match them: every call
    and result but the newest pair (it made none), a summary's line naming the rows it covers, and the call and
    message ids, which count the rows ever added."""
    newest = max(i for i, m in enumerate(context) if m.get("tool_calls"))
    kept = [{**m, "content": m["content"][:1] if isinstance(m["content"], list) else m["content"]}
            for i, m in enumerate(context)
            if not (m.get("tool_calls") or m.get("tool_call_id")) or i in (newest, newest + 1)]
    return re.sub(r"call-\d+|\bm\d{6}\b", "ID", json.dumps(kept))


class FirstCallTests(unittest.TestCase):
    """The policy's call from a context nobody edited leaves the context its own run holds at that turn."""

    def test_the_first_call_at_turn_k_leaves_the_policys_own_shape(self):
        for family, ks in {"kv_store": (0, 1, 4, 9), "log_triage": (0, 1, 4, 9), "needle_retention": (0, 1, 2),
                           "sudoku_sketchpad": (0, 1, 4, 9)}.items():
            own = episode(family, TRAIN[0], POLICIES[family]())
            for k in ks:
                with self.subTest(family=family, k=k):
                    first = episode(family, TRAIN[0], acts_at(family, k))[k]
                    self.assertIsInstance(first["action"], dict)
                    self.assertEqual(shape(first["context"]), shape(own[2 * k]["context"]))
                    self.assertEqual(first["output"], own[2 * k]["output"])

    def test_the_old_needle_cut_leaves_earlier_filler_so_the_check_would_see_it(self):
        with patch.object(Needle, "act", OldNeedle.act):
            first = episode("needle_retention", TRAIN[0], acts_at("needle_retention", 2))[2]
        own = episode("needle_retention", TRAIN[0], Needle())
        self.assertNotEqual(shape(first["context"]), shape(own[4]["context"]))
        self.assertIn("<<<FILLER-BLOCK", json.dumps(first["context"]))

    def test_needles_own_run_is_unchanged_but_for_the_code_of_its_cells_and_the_notice(self):
        # The cut now loops over every chunk with filler, and its code is longer for it. In its own run only the
        # newest chunk has any, so the context, every reply and every score are the old act's. The rows differ
        # from the old rows in that code, and in the harness notice, which quotes the context's size and fires at
        # a size: a longer cell moves it by a turn here and there. Set those two aside and they are the same.
        def scrub(value):
            if isinstance(value, dict):
                return {key: "CODE" if key == "code" else scrub(item) for key, item in value.items() if key != "tokens"}
            if isinstance(value, list):
                return [scrub(item) for item in value if not (isinstance(item, dict) and isinstance(item.get("content"), str)
                                                              and item["content"].startswith("<system-reminder>"))]
            return json.dumps(scrub(json.loads(value))) if isinstance(value, str) and value.startswith('{"code"') else value

        for seed in TRAIN[:2]:
            new = episode("needle_retention", seed, Needle())
            with patch.object(Needle, "act", OldNeedle.act):
                old = episode("needle_retention", seed, Needle())
            self.assertNotEqual(new, old)
            self.assertEqual(json.dumps(scrub(new)), json.dumps(scrub(old)))
            self.assertEqual(new[-1]["action"], ADVANCE_MARKER)


class OldNeedle(Needle):
    """Main's `act`: it cut the newest chunk's filler only."""

    def act(self, chunk):
        return call(OPEN + "m = v.messages[-1]\nkeep = m.text.partition('<<<FILLER-BLOCK')[0]\n"
                    "m.text = keep + '[Filler block cut; the whole chunk is v.original(%r)]' % m.id\n"
                    "ctx.write(v, allow_loss=True)\n")


class NewestMoveSudoku(Sudoku):
    """The sudoku policy if it applied only the newest move to the board it finds, and not every move after it."""

    def act(self, chunk):
        code = super().act(chunk)["arguments"]["code"]
        assert "v.messages[held + 1:]" in code
        return call(code.replace("v.messages[held + 1:]", "v.messages[-1:]"))


class SudokuTests(unittest.TestCase):
    """The sudoku policy keeps the board in the newest message: what the grader reads is that message, not a call's code."""

    def test_every_measure_of_the_grader_is_full_on_each_training_seed_and_the_board_is_in_one_rewritten_message(self):
        for seed in TRAIN:
            with self.subTest(seed=seed):
                folder = scratch() / "sudoku"
                row = run_episode("sudoku_sketchpad", seed, Sudoku(), folder, mode="context", counter=scripted)
                self.assertEqual((row["split"], row["terminated_by"], row["n_turns"], row["n_ops"]),
                                 ("train", "stream_exhausted", 30, 30))
                self.assertEqual([row[key] for key in ("reward", "reward_versioned", "reward_final_em", "reward_cell")], [1.0] * 4)
                self.assertEqual((row["matched"], row["total"]), (30.0, 30.0))
                transitions = [json.loads(line) for line in (folder / "transitions.jsonl").read_text().splitlines()]
                for t in transitions:
                    if isinstance(t["action"], dict):  # A call reads the board and writes it back: it never holds one.
                        self.assertIsNone(re.search(r"\(\d+,\d+,[.\w]\)", t["action"]["arguments"]["code"]))
                        self.assertNotIn("SKETCHPAD", t["output"])  # And prints none.
                last = transitions[-1]["context"]
                holders = [m for m in last if isinstance(m["content"], str) and "<<<SKETCHPAD BEGIN>>>" in m["content"]]
                self.assertEqual(len(holders), 2)  # The instruction, and the one message that holds the board.
                self.assertTrue(holders[1]["content"].startswith("<<<SKETCHPAD BEGIN>>>\nVERSION: 30\n"))
                self.assertLess(transitions[-1]["tokens"]["continuation"], 1.1 * transitions[10]["tokens"]["continuation"])  # Flat.

    def test_a_row_is_built_for_every_turn_of_a_do_nothing_run_and_the_policys_own_run_scores_full_marks(self):
        summary = write_rows(scratch() / "sudoku-rows", ["sudoku_sketchpad"], TRAIN, scripted=True)
        rows = read_rows(summary["path"])
        self.assertEqual({row["seed"] for row in rows}, set(TRAIN))
        # 30 turns, and the context of a do-nothing run is never near the window: every live-start row and its live-after row are
        # kept, and of the policy's own 60 turns the thinning keeps two (it answers no query).
        self.assertEqual(Counter(row["kind"] for row in rows), {"live_start": 30 * len(TRAIN), "live_after": 30 * len(TRAIN),
                                                                "policy": 2 * len(TRAIN)})
        self.assertEqual({e["reward"] for e in summary["episodes"] if e["kind"] == "policy"}, {1.0})
        self.assertEqual({e["dropped"] for e in summary["episodes"]}, {0})

    def test_a_policy_that_applied_only_the_newest_move_leaves_the_wrong_board_so_the_first_call_check_sees_it(self):
        # From a context nobody edited, the board is the instruction's and every move so far is still to apply.
        with patch.dict(POLICIES, {"sudoku_sketchpad": NewestMoveSudoku}):
            first = episode("sudoku_sketchpad", TRAIN[0], acts_at("sudoku_sketchpad", 4))[4]
        own = episode("sudoku_sketchpad", TRAIN[0], Sudoku())
        self.assertNotEqual(shape(first["context"]), shape(own[8]["context"]))
        self.assertEqual(shape(episode("sudoku_sketchpad", TRAIN[0], acts_at("sudoku_sketchpad", 4))[4]["context"]),
                         shape(own[8]["context"]))


class LiveAfterTests(unittest.TestCase):
    """The state right after a first call, which a live model reaches and no other row holds: for the live-start
    row at turn k, its context after the policy's call there, and the policy's answer to the call's result."""

    @classmethod
    def setUpClass(cls):
        cls.summary, cls.rows, _ = default_file()
        cls.live = {(r["family"], r["seed"], r["turn"]): r for r in cls.rows if r["kind"] == "live_start"}
        cls.after = {(r["family"], r["seed"], r["turn"] - 1): r for r in cls.rows if r["kind"] == "live_after"}

    def test_one_row_for_each_live_start_row_unless_the_length_limit_drops_it(self):
        dropped = {(e["family"], e["seed"], e["after"]) for e in self.summary["episodes"] if e["kind"] == "live_after"
                   and e["dropped"]}
        self.assertEqual(set(self.live), set(self.after) | dropped)
        self.assertEqual(set(self.after) & dropped, set())
        self.assertGreater(len(self.after), len(POLICIES))
        self.assertEqual({e["rows"] + e["dropped"] for e in self.summary["episodes"] if e["kind"] == "live_after"}, {1})

    def test_the_context_is_the_live_start_context_after_one_call_and_its_result(self):
        # Its call edits the context (the policy folds or cuts the chunks), so the chunks of the live-start context are
        # not all verbatim here: what stays is the fixed messages, the newest chunk's header, and one call.
        for (family, seed, k), row in self.after.items():
            live, context = self.live[family, seed, k]["messages"], row["messages"][:-1]
            with self.subTest(family=family, seed=seed, k=k):
                (call,) = [m for m in context if m.get("tool_calls")]
                (result,) = [m for m in context if m["role"] == "tool"]
                self.assertEqual(context[-2:], [call, result])
                self.assertEqual(result["tool_call_id"], call["tool_calls"][0]["id"])
                self.assertEqual(call, live[-1])  # The policy's call from that live context, id and all.
                self.assertEqual(context[:FIXED], live[:FIXED])
                header = live[-2]["content"].splitlines()[0]
                kept = [m["content"] for m in context if m["role"] == "user" and isinstance(m["content"], str)]
                # The newest chunk stays, as its header; the sudoku policy writes the board over it, as the version it carries.
                self.assertTrue(any(text.startswith(header) for text in kept) or
                                family == "sudoku_sketchpad" and any(text.startswith(("<<<SKETCHPAD BEGIN>>>\nVERSION: %d\n" % (k + 1))) for text in kept))

    def test_the_target_is_the_policys_answer_to_that_context(self):
        for (family, seed, k), row in self.after.items():
            context, target = row["messages"][:-1], row["messages"][-1]
            with self.subTest(family=family, seed=seed, k=k):
                self.assertEqual(row["turn"], k + 1)
                self.assertEqual((target["role"], target["content"]), ("assistant", POLICIES[family]()(context)))
                self.assertNotIn("tool_calls", target)
                self.assertIn(target_kind(row["messages"]), ("marker", "answer"))

    def test_each_row_is_byte_identical_to_the_observation_of_an_episode_run_that_way(self):
        # The model answers the marker until turn k and makes the policy's call there; the row is the next observation.
        for (family, seed, k), row in self.after.items():
            if seed == TRAIN[0]:
                with self.subTest(family=family, k=k):
                    shown = episode(family, seed, acts_at(family, k))[k + 1]
                    self.assertEqual(json.dumps(row["messages"]),
                                     json.dumps(token_count.template_form(shown["observation"] + [shown["context"][-1]])))


class FileTests(unittest.TestCase):
    """The file the SFT run will use: every family and training seed, three kinds, the policy's rows thinned."""

    @classmethod
    def setUpClass(cls):
        cls.summary, cls.rows, cls.meta = default_file()

    def test_the_three_older_families_rows_are_the_bytes_the_writer_gave_before_sudoku_was_added(self):
        # The default file at the estimate counter, each family's lines in file order, as they were at the head before this family's rows.
        before = {"kv_store": (672, "fa10003915ab9bf9295883022535a41b8b93678912d22dcc66ebd701c9c3e67a"),
                  "log_triage": (816, "0b7353c33f4c6f4f769db22225e25562abed1c882f23f14d7b6e84213b832dd3"),
                  "needle_retention": (96, "6dfa873865069ad0cf00240fc096f4e53720effe61bdff1c1cc88de34c6f9e91")}
        lines = Path(self.summary["path"]).read_text().splitlines()
        for family, (count, digest) in before.items():
            with self.subTest(family=family):
                mine = [line for line in lines if json.loads(line)["family"] == family]
                self.assertEqual((len(mine), hashlib.sha256("\n".join(mine).encode()).hexdigest()), (count, digest))

    def test_meta_names_each_row_and_its_kind(self):
        self.assertEqual(len(self.meta), len(self.rows))
        for i, (row, meta) in enumerate(zip(self.rows, self.meta)):
            self.assertEqual(meta, {"row": i, **{key: row[key] for key in ("family", "seed", "turn", "kind")}})
        self.assertEqual({(row["family"], row["kind"]) for row in self.rows},
                         {(family, kind) for family in POLICIES for kind in KINDS})
        self.assertEqual({row["seed"] for row in self.rows}, set(TRAIN))

    def test_the_targets_are_counted_by_family_and_kind_and_the_first_calls_are_the_live_start_rows(self):
        kinds = [target_kind(row["messages"]) for row in self.rows]
        self.assertTrue({"first_call", "copied_call", "marker", "answer"} <= set(kinds))  # The policy's replies stay in the file.
        counts = Counter(zip((row["family"] for row in self.rows), (row["kind"] for row in self.rows), kinds))
        self.assertEqual({family: {kind: {what: n for (f, k, what), n in counts.items() if (f, k) == (family, kind)}
                                   for kind in KINDS} for family in POLICIES}, self.summary["targets"])
        for row, kind in zip(self.rows, kinds):  # The first calls are the live-start rows: a policy row's earlier call is its to copy.
            self.assertEqual(kind == "first_call", row["kind"] == "live_start")
            if row["kind"] == "live_after":  # The state after a first call is answered with a marker or text, never a call.
                self.assertIn(kind, ("marker", "answer"))

    def test_the_copied_calls_are_the_thinnings_and_the_queries_alone_so_the_kept_answers_and_live_after_rows_move_nothing(self):
        kinds = [(row["kind"], target_kind(row["messages"])) for row in self.rows]
        wanted = 0
        for e in self.summary["episodes"]:
            if e["kind"] == "policy":
                transitions = policy_transitions(self.summary, e)
                asked = query_calls(transitions)
                wanted += sum(isinstance(row["action"], dict) and ((t + 1) % THIN == 0 or t in asked)
                              for t, row in enumerate(transitions))
        self.assertEqual(kinds.count(("policy", "copied_call")), wanted)
        self.assertEqual(sorted(Counter(kind for _, kind in kinds if kind.endswith("_call"))), ["copied_call", "first_call"])
        self.assertEqual({what for kind, what in kinds if kind == "live_after"} - {"marker", "answer"}, set())

    def test_the_thinning_keeps_every_nth_policy_row_and_every_query_call_and_answer_and_is_deterministic(self):
        for episode_ in self.summary["episodes"]:
            if episode_["kind"] == "policy":
                turns = [row["turn"] for row in self.rows if (row["family"], row["seed"], row["kind"]) ==
                         (episode_["family"], episode_["seed"], "policy")]
                transitions = policy_transitions(self.summary, episode_)
                answered = self.answered(transitions)
                asked = query_calls(transitions)
                wanted = [t for t in range(episode_["turns"]) if (t + 1) % THIN == 0 or t in answered or t in asked]
                self.assertEqual(turns, wanted[:len(turns)])
                self.assertEqual(len(turns) + episode_["dropped"], len(wanted))
        again = write_rows(scratch() / "again", ["kv_store", "needle_retention"], TRAIN[:2], scripted=True)
        wanted = [i for i, row in enumerate(self.rows) if row["family"] in ("kv_store", "needle_retention")
                  and row["seed"] in TRAIN[:2]]
        self.assertEqual(Path(again["path"]).read_text().splitlines(), [json.dumps(self.rows[i]) for i in wanted])
        self.assertEqual(Path(again["meta"]).read_text().splitlines(),
                         [json.dumps({**self.meta[i], "row": n}) for n, i in enumerate(wanted)])

    @staticmethod
    def answered(transitions):
        """The turns of a policy episode whose reply is text other than the marker: its answers to queries."""
        return {t for t, row in enumerate(transitions) if isinstance(row["action"], str) and row["action"] != ADVANCE_MARKER}

    def test_every_answer_to_a_query_is_a_row_beside_the_thinning(self):
        for episode_ in self.summary["episodes"]:
            if episode_["kind"] == "policy":
                with self.subTest(family=episode_["family"], seed=episode_["seed"]):
                    kept = {row["turn"] for row in self.rows if (row["family"], row["seed"], row["kind"]) ==
                            (episode_["family"], episode_["seed"], "policy") and target_kind(row["messages"]) == "answer"}
                    self.assertEqual(kept, self.answered(policy_transitions(self.summary, episode_)))
                    self.assertEqual(len(kept), PARAMETERS[episode_["family"]].get("queries", 0))  # One answer per query.

    def test_no_row_is_over_the_trainers_max_length(self):
        self.assertLessEqual(max(scripted(row["messages"]) for row in self.rows), MAX_LENGTH)
        self.assertLessEqual(self.summary["tokens_per_row"]["max"], MAX_LENGTH)

    def test_rows_over_the_length_are_dropped_and_counted_longest_first(self):
        with patch("sft_rows.MAX_LENGTH", 15000):
            summary = write_rows(scratch() / "short", ["kv_store"], TRAIN[:1], scripted=True)
        rows = read_rows(summary["path"])
        self.assertLessEqual(max(scripted(row["messages"]) for row in rows), 15000)
        (live,) = (e for e in summary["episodes"] if e["kind"] == "live_start")
        self.assertGreater(live["dropped"], 0)
        self.assertEqual(live["rows"] + live["dropped"], live["turns"])
        self.assertEqual([row["turn"] for row in rows if row["kind"] == "live_start"], list(range(live["rows"])))

    def test_a_live_after_row_over_the_length_is_dropped_and_counted(self):
        first, after = (next(row for row in self.rows if (row["family"], row["seed"], row["kind"], row["turn"]) ==
                             ("kv_store", TRAIN[0], kind, turn)) for kind, turn in (("live_start", 0), ("live_after", 1)))
        limit = scripted(first["messages"])  # Room for the live-start row at turn 0 and not for the row after its call.
        self.assertGreater(scripted(after["messages"]), limit)
        with patch("sft_rows.MAX_LENGTH", limit):
            summary = write_rows(scratch() / "tight", ["kv_store"], TRAIN[:1], scripted=True)
        rows = read_rows(summary["path"])
        self.assertLessEqual(max(scripted(row["messages"]) for row in rows), limit)
        self.assertNotIn(("live_after", 1), [(row["kind"], row["turn"]) for row in rows])
        self.assertEqual([(e["after"], e["rows"], e["dropped"]) for e in summary["episodes"] if e["kind"] == "live_after"][0],
                         (0, 0, 1))


class QueryCallTests(unittest.TestCase):
    """The call a policy makes to answer a query is a row wherever it falls in its episode; a call that answers none
    is a row on the `THIN` grid alone. The file is the default one: every family and training seed."""

    @classmethod
    def setUpClass(cls):
        cls.summary, cls.rows, _ = default_file()

    def calls(self, family, seed):
        """The policy rows of an episode whose target is a call, by the op they answer (the row's last user message)."""
        return {row["messages"][-2]["content"]: row for row in self.rows if (row["family"], row["seed"], row["kind"]) ==
                (family, seed, "policy") and row["messages"][-1].get("tool_calls")}

    def assert_every_query_of_a_kind_has_its_call_kept(self, family, is_kind, cell):
        """`is_kind` picks the queries out of the stream by their header and body; each one's call is a row with `cell`
        in its code, and some of those calls are off the grid, which would not have kept them."""
        off_grid = 0
        for seed in TRAIN:
            kept = self.calls(family, seed)
            queries = [op for op in stream(family, seed) if is_kind(op)]
            self.assertTrue(queries)
            for op in queries:
                with self.subTest(family=family, seed=seed, op=op.splitlines()[0]):
                    self.assertIn(op, kept)
                    self.assertIn(cell, kept[op]["messages"][-1]["tool_calls"][0]["function"]["arguments"]["code"])
                    off_grid += (kept[op]["turn"] + 1) % THIN != 0
        self.assertGreater(off_grid, 0)

    def test_the_kv_lookup_is_kept(self):
        self.assert_every_query_of_a_kind_has_its_call_kept("kv_store", lambda op: op.startswith("=== get "), "table[key]")

    def test_the_log_message_lookup_is_kept(self):
        self.assert_every_query_of_a_kind_has_its_call_kept(
            "log_triage", lambda op: op.startswith("=== query ") and "req=" in op, "l.split(")

    def test_the_log_count_cell_is_kept(self):
        self.assert_every_query_of_a_kind_has_its_call_kept(
            "log_triage", lambda op: op.startswith("=== query ") and "req=" not in op, "print(sum(")

    def test_a_call_off_the_grid_that_answers_no_query_is_not_kept(self):
        off_grid = Counter()
        for episode_ in self.summary["episodes"]:
            if episode_["kind"] == "policy":
                transitions = policy_transitions(self.summary, episode_)
                asked = query_calls(transitions)
                kept = {row["turn"] for row in self.rows if (row["family"], row["seed"], row["kind"]) ==
                        (episode_["family"], episode_["seed"], "policy")}
                for t, row in enumerate(transitions):
                    if isinstance(row["action"], dict) and t not in asked and (t + 1) % THIN:
                        off_grid[episode_["family"]] += 1
                        self.assertNotIn(t, kept)
        self.assertEqual(set(off_grid), set(POLICIES))  # Every family has some, needle_retention's calls all of them.


if __name__ == "__main__":
    unittest.main()
