"""Offline contract checks; only training-family synthetic operations are generated."""

import itertools
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from halo import Agent, WINDOW, RESERVE
from context_env import ContextOverflow
from kv_check import KVStore, run_kv
from token_count import FILES, MODEL, REVISION

ROOT = Path(__file__).resolve().parent
GONE = object()  # In `adapter_folder`: a config key left out.


def scratch():
    return Path(tempfile.mkdtemp(prefix="halo-"))


def adapter_folder(name="adapter", weights=b"stand-in weights", **config):
    """A folder shaped like checkpoint-40: a LoRA of rank 64 on the served revision. `config` overrides a key of
    its adapter_config.json, `GONE` leaves one out; `weights=None` leaves the weights out. No weight is real."""
    folder = scratch() / name
    folder.mkdir()
    config = {"peft_type": "LORA", "r": 64, "lora_alpha": 128,
              "base_model_name_or_path": f"/hub/snapshots/{REVISION}", **config}
    (folder / "adapter_config.json").write_text(json.dumps({k: v for k, v in config.items() if v is not GONE}))
    if weights is not None:
        (folder / "adapter_model.safetensors").write_bytes(weights)
    return folder


def model_root(without=(), template="{{ enable_thinking }}"):
    """A folder laid out as `token_count.model_folder` reads it, `<root>/Qwen/Qwen3.5-4B/<revision>/`: the files the
    launcher checks, a two-shard weights index and shards of stand-in bytes. Its path is what `HALO_MODEL_ROOT` says.
    `without` names files to leave out and `template` is the chat template's text. No weight is real."""
    root = scratch()
    folder = root / MODEL / REVISION
    folder.mkdir(parents=True)
    shards = ["model.safetensors-00001-of-00002.safetensors", "model.safetensors-00002-of-00002.safetensors"]
    files = {name: "{}" for name in FILES} | {
        "chat_template.jinja": template, **{shard: "stand-in weights" for shard in shards},
        "model.safetensors.index.json": json.dumps({"weight_map": {"a": shards[0], "b": shards[1], "c": shards[1]}})}
    for name in files.keys() - set(without):
        (folder / name).write_text(files[name])
    return root


def gguf_file(folder=None, name="model.gguf", tensors=None, **keys):
    """A GGUF with only a header: the keys `gguf_files` reads and, with `tensors` ({name: shape}), each tensor's name,
    shape, type and offset, and no tensor data. `keys` overrides one (its dots written as underscores: general_name),
    `GONE` leaves one out. Strings and whole numbers only."""
    keys = {"general.name": "Test-Model", "general.file_type": 15, "tokenizer.chat_template": "{{ enable_thinking }}",
            **{key.replace("_", ".", 1): value for key, value in keys.items()}}
    tensors = tensors or {}
    text = lambda value: struct.pack("<Q", len(value.encode())) + value.encode()
    body = b"".join(text(key) + (struct.pack("<I", 8) + text(value) if isinstance(value, str)
                                 else struct.pack("<II", 4, value))
                    for key, value in keys.items() if value is not GONE)
    body += b"".join(text(tensor) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, 0, 0) for tensor, shape in tensors.items())
    folder = scratch() if folder is None else folder
    folder.mkdir(exist_ok=True)
    (folder / name).write_bytes(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), sum(v is not GONE for v in keys.values())) + body)
    return folder / name


def peft_weights(targets):
    """The bytes of an adapter_model.safetensors that is its header alone: a lora_A and a lora_B weight for each target
    ({module: (rank, in, out)}), in torch's order (A is rank × in, B out × rank). No weight is there to load."""
    header = {f"{module}.lora_{kind}.weight": {"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]}
              for module, (rank, fan_in, fan_out) in targets.items()
              for kind, shape in (("A", [rank, fan_in]), ("B", [fan_out, rank]))}
    data = json.dumps(header).encode()
    return struct.pack("<Q", len(data)) + data


def characters(messages):
    return sum(len(message["content"]) for message in messages)


class AgentTests(unittest.TestCase):
    def make_agent(self, model):
        agent = Agent(model, count=characters, window=120, reserve=20)
        agent.reset("S", "I")
        return agent

    def test_history_is_retained_past_the_old_threshold(self):
        asked = []
        agent = self.make_agent(lambda messages: asked.append(messages) or "r")
        agent.on_user_turn("a" * 72)
        agent.on_user_turn("b")
        self.assertEqual(asked[1], asked[0] + [{"role": "assistant", "content": "r"},
                                              {"role": "user", "content": "b"}])
        self.assertEqual(len(agent.context()), 6)

    def test_exact_window_boundary_fits_and_the_next_input_is_retained_but_not_sent(self):
        asked = []
        agent = self.make_agent(lambda messages: asked.append(messages) or "r")
        agent.on_user_turn("a" * 97)  # 2 fixed characters + 97 input + 1 reply = 100 usable.
        self.assertEqual(characters(agent.context()), 100)
        with self.assertRaises(ContextOverflow) as stop:
            agent.on_user_turn("b")
        self.assertEqual(stop.exception.tokens, 101)
        self.assertEqual(len(asked), 1)
        self.assertEqual(agent.context()[-1], {"role": "user", "content": "b"})

    def test_oversized_operation_never_calls_model(self):
        agent = self.make_agent(lambda messages: self.fail("Model called for an operation that cannot fit"))
        with self.assertRaises(ContextOverflow):
            agent.on_user_turn("x" * 99)

    def test_oversized_reply_is_retained_for_the_wall_snapshot(self):
        agent = self.make_agent(lambda messages: "x" * 99)
        with self.assertRaises(ContextOverflow) as stop:
            agent.on_user_turn("a")
        self.assertEqual(stop.exception.tokens, 102)
        self.assertEqual(agent.context()[-1], {"role": "assistant", "content": "x" * 99})


class KVTests(unittest.TestCase):
    def test_documented_kv_command_returns_official_full_marks(self):
        completed = subprocess.run(
            [sys.executable, "-S", "kv_check.py"], cwd=ROOT,
            env={"PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = json.loads(completed.stdout)
        self.assertEqual(result["grader_valid"], 1)
        self.assertEqual(result["reward"], 1)
        self.assertEqual((result["matched"], result["total"]), (24, 24))
        self.assertEqual(result["grade_mode"], "harness")
        self.assertEqual(result["graded_from"], "snapshots")

    def test_kv_policy_uses_latest_observed_set(self):
        policy = KVStore()
        policy([{"content": "SET K00001 = old"}])
        policy([{"content": "SET K00001 = new"}])
        self.assertEqual(policy([{"content": "GET K00001"}]),
                         "<<<ANSWER key=K00001>>>\nnew\n<<<ANSWER END>>>\nREADY_FOR_NEXT_OP")

    def test_full_marks_from_contextbench_grader_on_all_training_seeds(self):
        split = json.loads((ROOT / "split.json").read_text())
        for seed in split["train"]["seeds"]:
            with self.subTest(seed=seed):
                result = run_kv(seed, scratch() / "kv")
                self.assertEqual(result["grader_valid"], 1.0, result)
                self.assertEqual(result["reward"], 1.0)
                self.assertEqual(result["matched"], 24)
                self.assertEqual(result["total"], 24)
                self.assertEqual(result["n_turns"], 48)
                self.assertEqual(result["n_snapshots"], 48)
                self.assertEqual(result["graded_from"], "snapshots")
                self.assertEqual(result["grade_mode"], "harness")
                self.assertEqual(result["budget_checked"], "enforced")
                self.assertEqual(result["tokens_verified"], 0)
                self.assertEqual(result["n_snapshots_over_budget"], 0)
                self.assertLessEqual(result["agent_peak_tokens"], WINDOW - RESERVE)


class SplitTests(unittest.TestCase):
    def test_release_training_and_held_out_seeds_are_disjoint(self):
        split = json.loads((ROOT / "split.json").read_text())
        release = set(split["release_seeds"])
        train = set(split["train"]["seeds"])
        held_out = set(split["held_out"]["seeds"])
        self.assertEqual(release, set(range(42, 50)))
        self.assertTrue(train and held_out)
        self.assertTrue(release.isdisjoint(train | held_out))
        self.assertTrue(train.isdisjoint(held_out))
        tasks = split["development"]["tasks"]
        dev = {task["seed"] for task in tasks}
        self.assertEqual(len(tasks), 32)
        self.assertEqual(len(dev), 32)
        for left, right in itertools.combinations((release, train, held_out, dev), 2):
            self.assertTrue(left.isdisjoint(right))
        self.assertLessEqual({task["family"] for task in tasks},
                             set(split["train"]["families"]))
        families = set(split["train"]["families"])
        held_families = set(split["held_out"]["families"])
        self.assertEqual(held_families, {"sudoku_sketchpad"})  # Trained at the training seeds, held out at its own.
        self.assertEqual(families, {"kv_store", "log_triage", "needle_retention", "sudoku_sketchpad"})


if __name__ == "__main__":
    unittest.main()
