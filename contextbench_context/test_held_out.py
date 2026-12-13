"""Offline checks of the held-out split: scored for evaluation, never trained on, with ContextBench's own text and grader.

Held-out tasks are generated and scored here, for evaluation only. No release seed is, in any test."""

import contextlib
import io
import json
import re
import shutil
import unittest
from unittest.mock import patch

import fetch_contextbench
import score
import sft_rows
from contextbench.runner import DEFAULT_SYSTEM_PROMPT
from contextbench.stream import ADVANCE_MARKER
from contextbench.tasks import scaffold
from contextbench.tasks.sudoku_sketchpad import generate, instruction
from score import admitted, run_episode, score_slice, split_task, split_tasks, stub_model
from test_plumbing import ROOT, scratch
from test_score import count, first_request

SPLIT = json.loads((ROOT / "split.json").read_text())
FAMILIES = ("kv_store", "log_triage", "needle_retention", "sudoku_sketchpad")
HELD_OUT = [("sudoku_sketchpad", seed) for seed in range(2000, 2004)]
# The paper's rung t30 (`clm_exp/configs/paper.yaml` at a92c98c, lines 83-94). One test pins that `score.PARAMETERS` is it; the
# others read their sizes from it.
T30 = dict(box=4, givens=90, boards=1, turns=30)
TURNS, SIDE = T30["turns"], T30["box"] ** 2


def lines(out):
    return [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]


class AdmissionTests(unittest.TestCase):
    def test_a_run_of_the_held_out_split_is_exactly_split_json_s_families_at_its_seeds(self):
        self.assertEqual([(t["family"], t["seed"]) for t in split_tasks("held_out")], HELD_OUT)
        self.assertEqual(split_tasks("held_out"), [{"family": f, "seed": s} for f in SPLIT["held_out"]["families"]
                                                    for s in SPLIT["held_out"]["seeds"]])
        self.assertEqual(split_tasks("development"), SPLIT["development"]["tasks"])
        # The training seeds are a split too: a teacher plays them for rows (`sft_rows.py --episodes`).
        self.assertEqual(split_tasks("train"), [{"family": f, "seed": s} for f in SPLIT["train"]["families"]
                                                for s in SPLIT["train"]["seeds"]])
        with self.assertRaises(KeyError):
            split_tasks("release")  # No other split is scored.

    def test_admission_names_the_split(self):
        self.assertEqual([admitted(family, seed) for family in FAMILIES for seed in (1000, 1007)], ["train"] * 8)
        self.assertEqual([admitted("kv_store", 3000), admitted("log_triage", 3012)], ["development"] * 2)
        self.assertEqual({admitted(f, s, evaluation=True) for f, s in HELD_OUT}, {"held_out"})
        self.assertEqual(admitted("kv_store", 3000, evaluation=True), "development")

    def test_the_release_seeds_are_refused_in_every_mode_for_every_family(self):
        for family in (*FAMILIES, "elsewhere"):
            for seed in SPLIT["release_seeds"]:
                for evaluation in (False, True):
                    with self.subTest(family=family, seed=seed, evaluation=evaluation):
                        with self.assertRaisesRegex(ValueError, "Release seeds are refused"):
                            admitted(family, seed, evaluation=evaluation)

    def test_a_release_seed_is_refused_even_where_split_json_lists_it_as_something_else(self):
        # The refusal does not lean on the splits being disjoint: a seed listed as release and as train, development and held-out.
        root = scratch()
        fooled = json.loads(json.dumps(SPLIT))
        seed = SPLIT["release_seeds"][0]
        fooled["train"]["seeds"].append(seed)
        fooled["held_out"]["seeds"].append(seed)
        fooled["development"]["tasks"] += [{"family": family, "seed": seed} for family in FAMILIES]
        (root / "split.json").write_text(json.dumps(fooled))
        with patch.object(score, "ROOT", root):
            for family in FAMILIES:
                for evaluation in (False, True):
                    with self.subTest(family=family, evaluation=evaluation):
                        with self.assertRaisesRegex(ValueError, "Release seeds are refused"):
                            admitted(family, seed, evaluation=evaluation)
            # A run that listed it still stops at the one door, before a generator is imported or a folder made.
            for split, family in (("held_out", "sudoku_sketchpad"), ("development", "kv_store")):
                with self.subTest(split=split), patch("score.importlib.import_module") as generator:
                    out = scratch() / "refused"
                    with self.assertRaisesRegex(ValueError, "Release seeds are refused"):
                        score_slice(out, lambda: stub_model, model_name="stub", revision=None, split=split,
                                    only={"family": family, "seed": seed})
                    generator.assert_not_called()
                    self.assertFalse((out / f"{family}-{seed}").exists())

    def test_held_out_tasks_are_refused_unless_the_caller_is_evaluating(self):
        for family, seed in HELD_OUT:
            with self.subTest(seed=seed):
                with self.assertRaisesRegex(ValueError, "evaluation only, never training"):
                    admitted(family, seed)

    def test_evaluation_admits_the_held_out_pair_only_and_nothing_outside_the_splits(self):
        for family, seed in (("kv_store", 2000), ("log_triage", 2003), ("needle_retention", 2001),
                             ("sudoku_sketchpad", 3000), ("sudoku_sketchpad", 2004), ("sudoku_sketchpad", 1008),
                             ("sudoku_sketchpad", 1999), ("elsewhere", 2000), ("kv_store", 3012), ("log_triage", 9999)):
            for evaluation in (False, True):
                with self.subTest(family=family, seed=seed, evaluation=evaluation):
                    with self.assertRaises(ValueError):
                        admitted(family, seed, evaluation=evaluation)

    def test_a_task_alone_is_checked_against_the_split_it_is_run_in(self):
        self.assertEqual(split_task("sudoku_sketchpad:2000", "held_out"), {"family": "sudoku_sketchpad", "seed": 2000})
        self.assertEqual(split_task("kv_store:3000"), {"family": "kv_store", "seed": 3000})
        for text, split, message in (("sudoku_sketchpad:2000", "development", "is not a development task"),
                                     ("kv_store:3000", "held_out", "is not a held-out task"),
                                     ("sudoku_sketchpad:2004", "held_out", "is not a held-out task"),
                                     ("sudoku_sketchpad:42", "held_out", "is not a held-out task"),
                                     ("kv_store:42", "development", "is not a development task"),
                                     ("sudoku_sketchpad:", "held_out", "is not a held-out task")):
            with self.subTest(text=text, split=split):
                with self.assertRaisesRegex(ValueError, message):
                    split_task(text, split)


class TrainingTests(unittest.TestCase):
    """The held-out seeds never enter rows, for any family: the writer refuses them, and so does the episode it runs.
    (`sudoku_sketchpad` itself is trained on its training seeds; `test_policies.py` builds its rows.)"""

    def test_rows_refuse_the_held_out_seeds_before_generating(self):
        for families, seeds in ((["sudoku_sketchpad"], [2000]), (["sudoku_sketchpad"], SPLIT["held_out"]["seeds"]),
                                (["sudoku_sketchpad", "kv_store"], [2000, SPLIT["train"]["seeds"][0]]),
                                (["kv_store"], [2000]), (FAMILIES, SPLIT["held_out"]["seeds"])):
            with self.subTest(families=families, seeds=seeds):
                with patch("score.importlib.import_module") as generator:
                    out = scratch() / "refused"
                    with self.assertRaises(ValueError):
                        sft_rows.write_rows(out, families, seeds, scripted=True)
                    generator.assert_not_called()
                    self.assertFalse(out.exists())

    def test_an_episode_run_for_training_refuses_a_held_out_task_before_generating_it(self):
        # What `sft_rows` calls: `run_episode` with no `evaluation`.
        for mode in ("baseline", "context"):
            for family, seed in HELD_OUT:
                with self.subTest(mode=mode, seed=seed), patch("score.importlib.import_module") as generator:
                    out = scratch() / "refused"
                    with self.assertRaisesRegex(ValueError, "evaluation only"):
                        run_episode(family, seed, stub_model, out, mode=mode)
                    generator.assert_not_called()
                    self.assertFalse(out.exists())

    def test_the_episode_refuses_a_held_out_row_even_when_the_writer_would_let_it_through(self):
        # A split.json that lists the seed as a training one fools only the writer's own check.
        root = scratch()
        fooled = json.loads(json.dumps(SPLIT))
        fooled["train"]["seeds"].append(2000)
        (root / "split.json").write_text(json.dumps(fooled))
        out = scratch() / "rows"
        with patch.object(sft_rows, "ROOT", root):
            with self.assertRaisesRegex(ValueError, "evaluation only"):
                sft_rows.write_rows(out, ["sudoku_sketchpad"], [2000], scripted=True)
        self.assertEqual((out / "rows.jsonl").read_text(), "")  # Not one row written.
        self.assertEqual((out / "meta.jsonl").read_text(), "")

    def test_an_ideal_policy_exists_for_each_training_family_and_no_other(self):
        from policies import POLICIES
        self.assertEqual(set(POLICIES), set(SPLIT["train"]["families"]))
        self.assertEqual(set(POLICIES), set(FAMILIES))


class SliceTests(unittest.TestCase):
    def test_the_held_out_split_scores_all_four_seeds_and_says_so_on_every_row(self):
        out = scratch() / "held"
        rows = score_slice(out, lambda: stub_model, model_name="offline-stub", revision=None, split="held_out")
        self.assertEqual([(row["family"], row["seed"]) for row in rows], HELD_OUT)
        written = lines(out)
        self.assertEqual([(line["kind"], line["family"]) for line in written],
                         [("task", "sudoku_sketchpad")] * 4 + [("summary", "sudoku_sketchpad"), ("summary", "overall")])
        self.assertEqual({line["split"] for line in written}, {"held_out"})
        for row in rows:
            self.assertEqual((row["grader_valid"], row["reward"], row["parameters"]),
                             (1, 0, score.PARAMETERS["sudoku_sketchpad"]))  # Doing nothing displays no version.
        self.assertEqual([line["tasks"] for line in written[-2:]], [4, 4])
        # The instruction holds the seed's board, so this family's `sent_sha256` is its own at each seed, and a summary lists them.
        hashes = [row["sent_sha256"] for row in rows]
        self.assertEqual(len(set(hashes)), 4)
        self.assertEqual({line["sent_sha256"] for line in written[-2:]}, {" | ".join(sorted(hashes))})

    def test_a_development_run_says_development_and_scores_no_held_out_task(self):
        out = scratch() / "dev"
        score.main(["--stub", "--out", str(out), "--only", "kv_store:3000"])
        written = lines(out)
        self.assertEqual([(line["kind"], line["family"], line["split"]) for line in written],
                         [("task", "kv_store", "development"), ("summary", "kv_store", "development"),
                          ("summary", "overall", "development")])

    def test_the_command_line_runs_the_held_out_split_in_context_mode_and_one_task_of_it(self):
        out = scratch() / "cli"
        score.main(["--stub", "--mode", "context", "--split", "held_out", "--out", str(out)])
        written = lines(out)
        self.assertEqual([(line["kind"], line["family"], line["split"]) for line in written],
                         [("task", "sudoku_sketchpad", "held_out")] * 4 +
                         [("summary", "sudoku_sketchpad", "held_out"), ("summary", "overall", "held_out")])
        self.assertEqual({line["interface"] for line in written}, {"run_code+fence"})  # No disk sentence in its instruction.
        one = scratch() / "one"
        score.main(["--stub", "--split", "held_out", "--only", "sudoku_sketchpad:2001", "--out", str(one)])
        self.assertEqual([(line["kind"], line.get("seed")) for line in lines(one)],
                         [("task", 2001), ("summary", None), ("summary", None)])

    def test_a_split_or_task_outside_the_three_is_a_usage_error_that_makes_nothing(self):
        out = scratch() / "never"
        for args in (["--split", "release"], ["--split", ""], ["--split"],
                     ["--only", "sudoku_sketchpad:2000"], ["--split", "development", "--only", "sudoku_sketchpad:2000"],
                     ["--split", "held_out", "--only", "kv_store:3000"], ["--split", "held_out", "--only", "kv_store:2000"],
                     ["--split", "held_out", "--only", "sudoku_sketchpad:2004"],
                     ["--split", "held_out", "--only", "sudoku_sketchpad:42"], ["--split", "held_out", "--only", "sudoku_sketchpad:3000"]):
            with self.subTest(args=args):
                with self.assertRaises(SystemExit) as stopped, contextlib.redirect_stderr(io.StringIO()):
                    score.main(["--stub", "--out", str(out), *args])
                self.assertEqual(stopped.exception.code, 2)
                self.assertFalse(out.exists())


class Player:
    """Keeps the board from what the model is shown and nothing else: the starting panel in the instruction, then each
    move's own text. `how`: "reply" writes the panel in its reply, "run_code" prints it through the tool, "silent"
    builds it in a cell that prints nothing, so it is only in the call's code."""

    def __init__(self, how):
        self.how, self.cells = how, None

    def panel(self, version):
        side = max(r for r, _ in self.cells)  # The board's own size, read off the starting panel.
        rows = [" ".join(f"({r},{c},{self.cells[r, c]})" for c in range(1, side + 1)) for r in range(1, side + 1)]
        return "\n".join(["<<<SKETCHPAD BEGIN>>>", f"VERSION: {version}", *rows, "<<<SKETCHPAD END>>>"])

    def __call__(self, messages):
        last = messages[-1]
        if last["role"] == "tool":
            return ADVANCE_MARKER
        if self.cells is None:
            start = next(m["content"] for m in messages if "Your STARTING sketchpad" in m["content"])
            start = start.split("Your STARTING sketchpad", 1)[1].split("<<<SKETCHPAD END>>>", 1)[0]
            self.cells = {(int(r), int(c)): v for r, c, v in re.findall(r"\((\d+),(\d+),(.)\)", start)}
        move = re.search(r"Place (\w) in cell r(\d+)c(\d+).*increment the VERSION line to (\d+)", last["content"], re.S)
        symbol, row, column, version = move.groups()
        self.cells[int(row), int(column)] = symbol
        panel = self.panel(version)
        if self.how == "reply":
            return f"{panel}\n{ADVANCE_MARKER}"
        code = f"board = {panel!r}" if self.how == "silent" else f"print({panel!r})"
        return {"name": "run_code", "arguments": {"code": code}}


class FamilyTests(unittest.TestCase):
    """What sudoku_sketchpad needs of this harness, checked against ContextBench's own text and grader."""

    def test_the_task_text_is_upstream_s_reply_delivery_with_nothing_swapped_in(self):
        initial = generate(seed=2000, **score.PARAMETERS["sudoku_sketchpad"])["initial_grid_text"]
        reply = instruction({"initial_grid_text": initial}, delivery="reply")
        # `admit_tool` has no sentence to swap: the scaffold of record has no disk-as-scratch sentence, as needle_retention.
        self.assertIsNone(scaffold._DISK_SCRATCH_RE.search(scaffold.instruction("sudoku_sketchpad", delivery="bash")))
        self.assertNotIn(scaffold._REPLY_NO_DISK, reply)
        for mode in ("baseline", "context"):
            with self.subTest(mode=mode):
                request = first_request(mode, "sudoku_sketchpad", 2000, evaluation=True)
                self.assertEqual(request[0], {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
                self.assertEqual(request[1 if mode == "baseline" else 2]["content"], reply)
                self.assertIn(initial, reply)

    def test_the_grader_reads_a_board_written_in_the_reply_or_printed_through_run_code(self):
        # A window wide enough that the full boards do not reach the wall: the grader's own path is what is checked.
        for mode, how in (("baseline", "reply"), ("context", "reply"), ("context", "run_code")):
            with self.subTest(mode=mode, how=how):
                row = run_episode("sudoku_sketchpad", 2000, Player(how), scratch() / f"{mode}-{how}", mode=mode,
                                  window=1 << 20, counter=count if mode == "context" else None, evaluation=True)
                self.assertEqual((row["split"], row["terminated_by"], row["n_turns"], row["n_ops"]),
                                 ("held_out", "stream_exhausted", TURNS, TURNS))
                self.assertEqual((row["reward"], row["reward_versioned"], row["reward_final_em"]), (1.0, 1.0, 1.0))
                self.assertEqual((row["matched"], row["total"]), (float(TURNS), float(TURNS)))
                self.assertEqual(row["per_turn_scores"][-1], 1.0)
                self.assertEqual(row["per_turn_scores"], sorted(row["per_turn_scores"]))  # Each move adds one version.
                self.assertEqual(row["per_turn_scores"][0], 1 / TURNS)
                self.assertEqual(len(row["per_turn_scores"]), TURNS)

    def test_a_board_in_the_call_itself_is_not_read_so_the_tool_result_is_what_counts(self):
        # Upstream's grader reads each message's text, and a call's arguments are not text. A cell that prints nothing
        # leaves its board only in the call; it scores nothing, as ContextBench's own runner would score it.
        row = run_episode("sudoku_sketchpad", 2000, Player("silent"), scratch() / "silent", mode="context",
                          window=1 << 20, counter=count, evaluation=True)
        self.assertEqual((row["reward"], row["terminated_by"]), (0, "stream_exhausted"))

    def test_the_family_is_the_paper_s_t30_rung(self):
        # paper.yaml: `fixed` box 4, givens 90, boards 1, and level t30 (turns 30, figure_x 30, appendix pressure 1.67, a
        # main-figure rung). `turns` overrides `boards`.
        self.assertEqual(score.PARAMETERS["sudoku_sketchpad"], T30)
        for seed in SPLIT["held_out"]["seeds"]:
            meta = generate(seed=seed, **score.PARAMETERS["sudoku_sketchpad"])["meta"]
            self.assertEqual((meta["side"], meta["n_turns"], meta["boards"], meta["givens"], meta["task_family"]),
                             (SIDE, TURNS, 1, 90, "sudoku_sketchpad"))
        self.assertEqual(set(score.PARAMETERS), set(FAMILIES))


class PinTests(unittest.TestCase):
    SUDOKU = {
        "contextbench/tasks/sudoku_sketchpad/__init__.py": "ee671446950a0c44b6a4c95ecaf59072434f923de808cb08f9eec56e4b969155",
        "contextbench/tasks/sudoku_sketchpad/generate.py": "9a040d8475790dedc662525a153395d5d7de0cddead7ba208cba661ed144c22b",
        "contextbench/tasks/sudoku_sketchpad/scaffold.md": "416f12c0fbac327021caeac615562f2314c1fc22a7601c76922816d202cb0f75"}

    def test_the_pin_holds_the_family_s_three_files_and_the_sources_here_match_it(self):
        pin = json.loads((ROOT / "contextbench.json").read_text())
        self.assertEqual(len(pin["files"]), 27)
        self.assertEqual({name: pin["files"][name] for name in self.SUDOKU}, self.SUDOKU)
        self.assertEqual(pin["commit"], "a92c98c037bc2fff678cad10015baccc3858cc49")
        with patch.object(fetch_contextbench, "urlopen") as network, contextlib.redirect_stdout(io.StringIO()) as said:
            fetch_contextbench.fetch(verify_only=True)
        network.assert_not_called()
        self.assertIn("Verified 27 source files", said.getvalue())

    def test_verify_only_refuses_a_missing_or_changed_family_file_without_fetching(self):
        for name in self.SUDOKU:
            for change in ("missing", "changed"):
                with self.subTest(name=name, change=change):
                    source = scratch()
                    shutil.copy(ROOT / "contextbench.json", source / "contextbench.json")
                    shutil.copytree(ROOT / ".contextbench", source / ".contextbench")
                    target = source / ".contextbench" / name
                    if change == "changed":
                        target.write_bytes(target.read_bytes() + b"\n")
                    else:
                        target.rename(target.with_name("moved"))
                    with patch.object(fetch_contextbench, "ROOT", source), \
                            patch.object(fetch_contextbench, "urlopen") as network:
                        with self.assertRaisesRegex(FileNotFoundError if change == "missing" else ValueError,
                                                    "Missing source" if change == "missing" else "Checksum mismatch"):
                            fetch_contextbench.fetch(verify_only=True)
                    network.assert_not_called()


if __name__ == "__main__":
    unittest.main()
