"""Offline container commands, concurrent scorers, named adapters and allowlisted copy-back."""

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import unittest
from unittest.mock import Mock, patch

import adapter
import code_runner
import modal_score as command
import score
import token_count
from types import SimpleNamespace
from local_model import LocalModel
from test_local_model import Server
from test_plumbing import ROOT, adapter_folder, model_root, scratch
from token_count import MODEL, REVISION
from vllm_settings import recorded_flags, server_command, server_record


def staged(steps=()):
    """A stand-in for a Modal image: each build step returns a new one that remembers every step taken to reach it."""
    image = Mock(steps=steps)
    for step in ("apt_install", "entrypoint", "env", "add_local_file"):
        getattr(image, step).side_effect = lambda *args, step=step, **kwargs: staged(steps + ((step, args),))
    return image


class ModalCommandTests(unittest.TestCase):
    def cli(self, *extra):
        return subprocess.run([sys.executable, "-S", str(ROOT / "modal_score.py"), "--plan",
                               "--model", f"{MODEL}@{REVISION}", "--seed", "1", "--out", str(scratch() / "out"),
                               *map(str, extra)], capture_output=True, text=True)

    def plan(self, *extra):
        result = self.cli(*extra)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_hub_weights_container_commands(self):
        spec, = self.plan()
        self.assertEqual(spec["server"][:3], ["vllm", "serve", f"/models/{MODEL}/{REVISION}"])
        self.assertNotIn("--enforce-eager", spec["server"])
        self.assertEqual(server_record(spec["server"])["max_num_seqs"], 2)
        self.assertEqual(server_record(spec["server"])["gpu_memory_utilization"], .90)
        self.assertEqual(server_record(spec["server"])["max_num_batched_tokens"], 16384)
        self.assertNotIn("--enable-lora", spec["server"])
        self.assertEqual([row["prompt"] for row in spec["rows"]], ["plain-guide", "general-recipe"])
        for row in spec["rows"]:
            self.assertEqual(row["scorer"][1:6], ["/repo/score.py", "--seed", "1", "--per-family", "1"])
            self.assertIn(command.IMAGE, row["scorer"])
            self.assertIn("bfloat16", row["scorer"])
            for flag, expected in (("--window", "32768"), ("--temperature", "0"), ("--sample-seed", "0")):
                self.assertEqual(row["scorer"][row["scorer"].index(flag) + 1], expected)
            self.assertEqual("--wording" in row["scorer"], row["prompt"] == "general-recipe")

    def test_adapter_container_commands(self):
        spec, = self.plan("--adapter", f"safety={adapter_folder()}", "--adapter", f"entry={adapter_folder()}",
                          "--seed", "1", "2", "3", "--base-thinking")
        self.assertEqual(spec["arms"], ["base", "safety", "entry"])
        self.assertEqual(spec["server"][-8:], ["--enable-lora", "--max-lora-rank", "64", "--max-loras", "2", "--lora-modules",
                                               "safety=/adapters/safety", "entry=/adapters/entry"][-8:])
        self.assertEqual(len(spec["rows"]), 24)
        self.assertEqual(server_record(spec["server"])["max_num_seqs"], 24)
        self.assertEqual(len({row["label"] for row in spec["rows"]}), 24)
        self.assertIn("--reasoning-parser", spec["server"])
        self.assertEqual(spec["server"][spec["server"].index("--default-chat-template-kwargs") + 1], '{"enable_thinking": false}')
        for row in spec["rows"]:
            scorer = row["scorer"]
            self.assertEqual(json.loads(scorer[scorer.index("--server-argv") + 1]), spec["server"])
            self.assertEqual(row["thinking"], "--thinking" in scorer)
            self.assertIn("--request-template", scorer)
            self.assertEqual("--adapter" in scorer, row["arm"] != "base")
            if row["arm"] != "base":
                self.assertEqual(scorer[scorer.index("--adapter-name") + 1], row["arm"])
                self.assertFalse(row["thinking"])

    def test_no_tool_adds_three_base_rows_per_model_and_counts_their_sequences(self):
        for name, revision in ((MODEL, REVISION),
                               ("Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"),
                               ("Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8")):
            with self.subTest(model=name):
                before, = self.plan("--model", f"{name}@{revision}", "--seed", "1", "2", "3", "--base-thinking")
                after, = self.plan("--model", f"{name}@{revision}", "--seed", "1", "2", "3", "--base-thinking", "--no-tool")
                self.assertEqual(len(after["rows"]), len(before["rows"]) + 3)
                self.assertEqual(server_record(after["server"])["max_num_seqs"], len(after["rows"]))
                rows = [row for row in after["rows"] if row["prompt"] == "no-tool"]
                self.assertEqual([row["seed"] for row in rows], [1, 2, 3])
                for row in rows:
                    self.assertEqual((row["arm"], row["thinking"]), ("base", False))
                    scorer = row["scorer"]
                    self.assertEqual(scorer[scorer.index("--mode") + 1], "baseline")
                    self.assertEqual(json.loads(scorer[scorer.index("--chat-template-kwargs") + 1]), {"enable_thinking": False})
                    for flag in ("--adapter", "--wording", "--thinking"):
                        self.assertNotIn(flag, scorer)

    def test_no_tool_uses_only_the_base_server_with_merged_or_selected_adapters(self):
        for merge in ([], ["--merge-adapters"]):
            with self.subTest(merge=merge):
                specs = self.plan("--adapter", f"entry={adapter_folder()}", "--arms", "entry", "--thinking",
                                  "--seed", "1", "2", "3", "--prompts", "general-recipe", "--no-tool", *merge)
                rows = [(spec, row) for spec in specs for row in spec["rows"] if row["prompt"] == "no-tool"]
                self.assertEqual(len(rows), 3)
                for spec, row in rows:
                    self.assertIn("base", spec["arms"])
                    self.assertFalse(spec["merge"])
                    self.assertFalse(row["thinking"])
                    self.assertEqual(spec["server"][2], f"/models/{MODEL}/{REVISION}")
                self.assertEqual(sum(len(spec["rows"]) for spec in specs), 6)

    def test_eager_override_and_disk_are_in_the_plan_and_row_condition(self):
        for eager in ([], ["--enforce-eager"]):
            with self.subTest(eager=eager):
                spec, = self.plan("--prompts", "plain-guide", "--no-tool", *eager)
                self.assertEqual("--enforce-eager" in spec["server"], bool(eager))
                self.assertEqual(spec["ephemeral_disk_mib"], 524288)
                folder = model_root() / MODEL / REVISION
                for row in spec["rows"]:
                    scorer = row["scorer"][2:]
                    scorer[scorer.index("--model-folder") + 1] = str(folder)
                    with patch.object(score, "read_server", return_value={"model": "weights", "adapters": {},
                                      "window": score.WINDOW, "engine_version": command.VERSION}), \
                            patch.object(token_count, "qwen_counter"), patch.object(token_count, "qwen_tokenizer"), \
                            patch.object(score, "score_slice") as sliced, patch.object(code_runner, "settle"), \
                            patch.object(code_runner, "ISOLATION", "bwrap"), \
                            patch.object(command.fetch_contextbench, "fetch"), patch("eval.use_o200k"):
                        score.main(scorer)
                    condition = sliced.call_args.kwargs["condition"]
                    self.assertEqual(condition["ephemeral_disk_mib"], spec["ephemeral_disk_mib"])
                    self.assertEqual(condition["cuda_graphs"], not eager)
                    if row["prompt"] == "no-tool":
                        self.assertEqual(sliced.call_args.kwargs["mode"], "baseline")
                        model = sliced.call_args.args[1]()
                        self.assertEqual(model.model, "weights")
                        self.assertIsNone(model.tools)
                        self.assertFalse(model.thinking)

    def launch(self):
        remote = SimpleNamespace(remote=lambda *args: {"log": b"", "rows": {}, "statuses": [], "error": None})
        app = SimpleNamespace(function=Mock(return_value=lambda function: remote), run=contextlib.nullcontext)
        modal = SimpleNamespace(App=lambda name: app, Image=SimpleNamespace(from_registry=lambda name: staged((("from_registry", (name,)),))))
        with patch.dict(sys.modules, {"modal": modal}), patch.object(command.fetch_contextbench, "fetch"):
            command.main(["--model", f"{MODEL}@{REVISION}", "--seed", "1", "--out", str(scratch() / "out")])
        return app

    def test_disk_request_reaches_the_modal_function(self):
        self.assertEqual(self.launch().function.call_args.kwargs["ephemeral_disk"], 524288)

    def image_steps(self):
        """Every step behind the image that reaches the function, then those steps but the local files."""
        steps = self.launch().function.call_args.kwargs["image"].steps
        return steps, [step for step in steps if step[0] != "add_local_file"]

    def test_image_entrypoint_is_cleared(self):
        # Halo's vLLM image starts vLLM as its ENTRYPOINT, which rejects Modal's own arguments; ENTRYPOINT [] clears it.
        # The image that reaches the function is the last step's result, so a result dropped on the way loses its step.
        steps, build = self.image_steps()
        self.assertEqual(steps[-1][0], "add_local_file")
        self.assertIn(("entrypoint", ([],)), build)

    def test_image_is_halos_with_bubblewrap_installed_before_any_local_file(self):
        # Halo's vLLM image has no /usr/bin/bwrap, which code_runner runs; apt puts it there. Modal refuses a build step after add_local_*.
        steps, build = self.image_steps()
        self.assertEqual(build[0], ("from_registry", (command.IMAGE,)))
        self.assertIn(("apt_install", ("bubblewrap",)), build)
        names = [name for name, _ in steps]
        self.assertLess(names.index("apt_install"), names.index("add_local_file"))

    def test_one_row_and_explicit_merged_fallback(self):
        spec, = self.plan("--adapter", f"entry={adapter_folder()}", "--arms", "entry", "--prompts", "general-recipe",
                          "--thinking", "--merge-adapters", "--max-num-seqs", "2", "--gpu-memory-utilization", "0.85")
        self.assertTrue(spec["merge"])
        self.assertEqual(spec["server"][2], f"/merged/{MODEL}/{REVISION}")
        self.assertNotIn("--enable-lora", spec["server"])
        self.assertEqual(spec["server"][spec["server"].index("--max-num-seqs") + 1], "2")
        self.assertEqual(spec["server"][spec["server"].index("--gpu-memory-utilization") + 1], "0.85")
        row, = spec["rows"]
        self.assertEqual(row["scorer"][row["scorer"].index("--adapter-mode") + 1], "merged")
        specs = self.plan("--adapter", f"entry={adapter_folder()}", "--merge-adapters")
        self.assertEqual([s["arms"] for s in specs], [["base"], ["entry"]])
        self.assertEqual([server_record(s["server"])["max_num_seqs"] for s in specs], [2, 2])
        expected = "ab" * 32
        spec, = self.plan("--adapter", f"entry={adapter_folder()}", "--merge-adapters", "--arms", "entry",
                          "--expect-merged-shards", f"entry={expected}")
        self.assertEqual(spec["expected_shards"], [expected])

    def test_refusals_before_modal_or_output(self):
        for args, message in ((["--adapter", f"entry={adapter_folder(weights=None)}"], "no adapter_model.safetensors"),
                              (["--seed", "1", "--split", "development"], "unrecognized arguments"),
                              (["--prompts", "unknown"], "invalid choice"),
                              (["--adapter", f"base={adapter_folder()}"], "base is reserved"),
                              (["--arms", "unknown"], "--arms must name"),
                              (["--model", "../..@" + "a" * 40], "--model must be")):
            with self.subTest(args=args):
                result = self.cli(*args)
                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)

    def test_launchers_share_the_same_server_arguments(self):
        server, = command.plan(f"{MODEL}@{REVISION}", ["base", "entry"], [1], ["plain-guide"], max_seqs=1)
        self.assertEqual(server["server"], server_command(f"/models/{MODEL}/{REVISION}",
                                                        adapters=[("entry", "/adapters/entry")], host="127.0.0.1", modal=True))

    def test_adapter_hub_pin_is_checked_against_the_selected_model(self):
        folder = adapter_folder(base_model_name_or_path="Other/Model", revision="b" * 40)
        self.assertEqual(adapter.read(folder, model="Other/Model", revision="b" * 40)["adapter"], str(folder))
        with self.assertRaisesRegex(ValueError, "not on the served revision"):
            adapter.read(folder, model="Other/Model", revision="c" * 40)


class ConcurrentTests(unittest.TestCase):
    def test_cells_are_settled_beside_the_real_stub_score_output(self):
        out = scratch() / "score"
        with patch.object(code_runner, "ISOLATION", "bwrap"), \
                patch.object(score, "PARAMETERS", {"kv_store": dict(records=2, records_per_chunk=2, value_words=2, queries=1)}):
            score.main(["--stub", "--mode", "context", "--only", "kv_store:3000", "--cells", "auto", "--out", str(out)])
        rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
        self.assertEqual([row["kind"] for row in rows], ["task", "summary", "summary"])
        self.assertTrue((out / "kv_store-3000" / "transitions.jsonl").is_file())
        self.assertFalse((out / "cells").exists())
        self.assertTrue(out.with_name("score-cells").is_dir())

    def test_unstarted_rows_write_nothing(self):
        self.assertEqual(command.artifacts(scratch() / "never-started"), {})

    def test_a_large_model_is_labelled_and_counted_as_itself_and_two_adapters_name_their_requests(self):
        name, revision = "Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
        folder = scratch() / name / revision
        shutil.copytree(model_root() / MODEL / REVISION, folder)
        tokenizer = SimpleNamespace(name_or_path=str(folder), apply_chat_template=lambda *args, **kwargs: list(range(27)))
        transport = Server(llama=False)
        facts = {"model": "large-weights", "adapters": {arm: "large-weights" for arm in ("safety", "entry")},
                 "window": score.WINDOW, "engine_version": command.VERSION}
        for arm in ("safety", "entry"):
            lora = adapter_folder(base_model_name_or_path=name, revision=revision, weights=arm.encode())
            with patch.object(score, "read_server", return_value=facts), \
                    patch.object(token_count, "qwen_tokenizer", return_value=tokenizer) as load, \
                    patch.object(score, "score_slice") as sliced, \
                    patch.object(LocalModel, "post", lambda client, path, payload: transport(path, payload)):
                score.main(["--seed", "1", "--out", str(scratch() / "out"), "--model-folder", str(folder),
                            "--adapter", str(lora), "--adapter-name", arm, "--adapter-check", '{"token":0}',
                            *recorded_flags(command.IMAGE)])
                load.assert_called_once_with(folder)
                settings = sliced.call_args.kwargs
                self.assertEqual((settings["model_name"], settings["revision"]), (name, revision))
                self.assertEqual(settings["counter"]([{"role": "user", "content": "test"}]), 27)
                self.assertIn(f"{name} at {revision}", settings["counter"].label)
                self.assertEqual(settings["tasks"], score.fresh_tasks(1))
                self.assertEqual(settings["split"], "fresh")
                sliced.call_args.args[1]()([{"role": "user", "content": "test"}])
        self.assertEqual([payload["model"] for _, payload in transport.sent], ["safety", "safety", "entry", "entry"])

    def test_timeout_stops_only_the_started_scorers_and_keeps_their_logs(self):
        folder = scratch()
        rows = [{"label": str(index), "arm": "base", "scorer": [sys.executable, "-S", "-c",
                 "import time; print('started', flush=True); time.sleep(30)"]} for index in range(2)]
        with patch.object(command, "RUN", folder), patch.object(command, "REPO", ROOT):
            statuses = command.score_rows(rows, {}, time.monotonic() + .5, dict(os.environ))
        self.assertEqual([row["exit_code"] for row in statuses], [124, 124])
        self.assertTrue(all("started" in (folder / str(index) / "run.log").read_text() for index in range(2)))

    def test_named_adapter_check_checks_the_requested_name_and_refuses_the_base(self):
        asked = []
        def reply(client, path, payload):
            asked.append(payload["model"])
            return {"choices": [{"logprobs": {"content": [{"token": "a", "logprob":
                     -.5 if payload["model"] == "safety" else -.1}]}}]}
        with patch.object(adapter, "read_server", return_value={"model": "weights", "adapters": {"safety": "weights"}}), \
                patch.object(LocalModel, "post", reply):
            self.assertEqual(adapter.applies(command.ENDPOINT, name="safety")["adapter"], -.5)
            with self.assertRaisesRegex(ValueError, "does not list entry"):
                adapter.applies(command.ENDPOINT, name="entry")
        self.assertEqual(asked, ["weights", "safety"])

    def test_each_adapter_is_checked_before_any_scorer_and_a_failed_check_refuses_all(self):
        spec, = command.plan(f"{MODEL}@{REVISION}", ["base", "safety", "entry"], [1], ["plain-guide"])
        events = []
        server = SimpleNamespace(poll=lambda: None, terminate=lambda: events.append("stop"), wait=lambda timeout: 0)
        hub = SimpleNamespace(snapshot_download=lambda *args, **kwargs: events.append("download"))
        def check(endpoint, *, name):
            events.append(name)
            return {"token": 0, "base": -.1, "adapter": -.5}
        with patch.object(command, "RUN", scratch()), patch.dict(sys.modules, {"huggingface_hub": hub}), \
                patch("importlib.metadata.version", return_value=command.VERSION), \
                patch.object(command.fetch_contextbench, "fetch"), patch.object(adapter, "read", return_value={}), \
                patch.object(token_count, "read_folder"), patch.object(command.subprocess, "Popen", return_value=server), \
                patch.object(command.subprocess, "check_output", return_value="NVIDIA H200\n") as gpu, \
                patch.object(LocalModel, "fetch", return_value=(200, b"{}")), \
                patch.object(command, "read_server", return_value={"engine_version": command.VERSION}), \
                patch.object(adapter, "applies", side_effect=check), \
                patch.object(command, "score_rows", side_effect=lambda *args, **kwargs: events.append("score") or []) as scorers:
            result = command.run_container(f"{MODEL}@{REVISION}", spec, 30)
            self.assertIsNone(result["error"])
            self.assertEqual(events, ["download", "safety", "entry", "score", "stop"])
            self.assertEqual(set(scorers.call_args.args[1]), {"safety", "entry"})
            self.assertEqual(scorers.call_args.kwargs["gpu"], "NVIDIA H200")
            gpu.assert_called_once_with(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True)
            scorers.reset_mock()
            with patch.object(adapter, "applies", side_effect=ValueError("adapter does not apply")):
                failed = command.run_container(f"{MODEL}@{REVISION}", spec, 30)
            self.assertIn("adapter does not apply", failed["error"])
            scorers.assert_not_called()

    def test_rows_record_provenance_and_counts_and_chats_use_each_rows_thinking(self):
        folder = model_root() / MODEL / REVISION
        lora = adapter_folder()
        for mode in ("lora", "merged"):
            for thought in (False, True):
                transport = Server(llama=False)
                with patch.object(score, "read_server", return_value={"model": "weights", "adapters": {"safety": "weights"},
                                  "window": score.WINDOW, "engine_version": command.VERSION}), \
                        patch.object(token_count, "qwen_tokenizer"), patch.object(token_count, "qwen_counter"), \
                        patch.object(score, "score_slice") as sliced, \
                        patch.object(LocalModel, "post", lambda client, path, payload: transport(path, payload)):
                    score.main(["--out", str(scratch() / "out"), "--mode", "context", "--model-folder", str(folder),
                                "--gpu-type", "H200", "--arm", "safety", "--adapter", str(lora), "--adapter-name", "safety",
                                "--adapter-mode", mode, "--adapter-check", json.dumps({"token": 0, "changed_weights": 248,
                                 "adapted_weights": 248, "merged_shards": [{"name": "one", "sha256": "ab" * 32}]}),
                                "--request-template", "--server-argv", json.dumps(server_command("weights", modal=True)),
                                *recorded_flags(command.IMAGE, thought), *(["--thinking"] if thought else [])])
                    row = sliced.call_args.kwargs["condition"]
                    self.assertEqual((row["engine"], row["engine_version"], row["engine_image"], row["quantisation"], row["gpu_type"]),
                                     ("vllm", command.VERSION, command.IMAGE, "bfloat16", "H200"))
                    self.assertEqual(row["adapter_serving"], mode)
                    self.assertTrue(row["cuda_graphs"])
                    self.assertEqual(row["max_num_batched_tokens"], 16384)
                    self.assertEqual(row["server_argv_sha256"], hashlib.sha256(json.dumps(server_command("weights", modal=True),
                                     separators=(",", ":"), ensure_ascii=False).encode()).hexdigest())
                    if mode == "merged":
                        self.assertEqual((row["changed_weights"], row["adapted_weights"]), (248, 248))
                        self.assertEqual(row["merged_shards"], [{"name": "one", "sha256": "ab" * 32}])
                    self.assertEqual(sliced.call_args.kwargs["adapter"]["adapter_sha256"], adapter.read(lora)["adapter_sha256"])
                    model = sliced.call_args.args[1]()
                    self.assertEqual(model.model, "safety" if mode == "lora" else "weights")
                    model([{"role": "user", "content": "test"}])
                self.assertEqual([payload["chat_template_kwargs"] for _, payload in transport.sent],
                                 [{"enable_thinking": thought}] * 2)

    def test_merged_container_uses_the_committed_merge_and_checks_shards_before_serving(self):
        spec, = command.plan(f"{MODEL}@{REVISION}", ["entry"], [1], ["plain-guide"], merge=True)
        spec["expected_shards"] = ["ab" * 32]
        server = SimpleNamespace(poll=lambda: None, terminate=lambda: None, wait=lambda timeout: 0)
        with patch.object(command, "RUN", scratch()), patch.object(command, "REPO", ROOT), \
                patch.dict(sys.modules, {"huggingface_hub": SimpleNamespace(snapshot_download=lambda *args, **kwargs: None)}), \
                patch("importlib.metadata.version", return_value=command.VERSION), \
                patch.object(command.fetch_contextbench, "fetch"), patch.object(adapter, "read", return_value={}), \
                patch.object(token_count, "read_folder"), patch.object(command.subprocess, "Popen", return_value=server) as serve, \
                patch.object(command.subprocess, "check_output", return_value="NVIDIA H200\n"), \
                patch.object(command.subprocess, "run") as merge, patch.object(command, "sha256", return_value="ab" * 32), \
                patch.object(command.merge_lora, "plan", return_value=({"w": ("a", "b")}, 2, {"w": "one.safetensors"})) as mapping, \
                patch.object(LocalModel, "fetch", return_value=(200, b"{}")), \
                patch.object(command, "read_server", return_value={"engine_version": command.VERSION}), \
                patch.object(command, "score_rows", return_value=[]) as scorers:
            result = command.run_container(f"{MODEL}@{REVISION}", spec, 30)
            self.assertIsNone(result["error"])
            self.assertEqual(merge.call_args.args[0][:3], ["python3", str(ROOT / "merge_lora.py"), "merge"])
            record = scorers.call_args.args[1]["entry"]
            self.assertEqual((record["changed_weights"], record["adapted_weights"]), (1, 1))
            self.assertEqual(record["merged_shards"], [{"name": "one.safetensors", "sha256": "ab" * 32}])
            scorers.reset_mock()
            serve.reset_mock()
            spec["expected_shards"] = ["cd" * 32]
            bad_hash = command.run_container(f"{MODEL}@{REVISION}", spec, 30)
            self.assertIn("differ from --expect-merged-shards", bad_hash["error"])
            serve.assert_not_called()
            scorers.assert_not_called()
            self.assertTrue(all(files == {} for files in bad_hash["rows"].values()))
            with patch.object(command.merge_lora, "plan", side_effect=SystemExit("STOP: the base holds no unmapped.weight")):
                bad_key = command.run_container(f"{MODEL}@{REVISION}", spec, 30)
            self.assertIn("unmapped.weight", bad_key["error"])
            serve.assert_not_called()

    def test_all_scorers_start_and_a_failed_scorer_does_not_stop_its_peers(self):
        folder = scratch()
        # The middle scorer cannot finish until the last one starts. The first fails immediately.
        marker = folder / "last-started"
        scripts = ["raise SystemExit(7)",
                   "import pathlib, time; p = pathlib.Path(" + repr(str(marker)) + "); "
                   "deadline = time.monotonic() + 5\nwhile not p.exists() and time.monotonic() < deadline: time.sleep(.01)\n"
                   "assert p.exists(); print('finished')",
                   "from pathlib import Path; Path(" + repr(str(marker)) + ").write_text('started')"]
        rows = [{"label": str(index), "arm": "base", "scorer": [sys.executable, "-S", "-c", script, "--gpu-type", "requested"]}
                for index, script in enumerate(scripts)]
        with patch.object(command, "RUN", folder), patch.object(command, "REPO", ROOT):
            statuses = command.score_rows(rows, {}, time.monotonic() + 10, dict(os.environ), gpu="NVIDIA H200")
        self.assertEqual([r["exit_code"] for r in statuses], [7, 0, 0])
        self.assertIn("finished", (folder / "1/run.log").read_text())
        self.assertTrue(all("NVIDIA H200" in (folder / str(index) / "run.log").read_text() for index in range(3)))
        self.assertTrue(all((folder / str(index) / "run.log").is_file() for index in range(3)))

    def test_only_results_traces_and_logs_return_never_instances_or_gold(self):
        folder = scratch()
        episode = folder / "score" / "kv_store-1048576"
        episode.mkdir(parents=True)
        (episode / "instance").mkdir()
        (episode / "instance" / "gold.json").write_text('"test-only secret"')
        (episode / "instance" / "transitions.jsonl").write_text('"never read"')
        (folder / "score" / "instance").mkdir()
        (folder / "score" / "instance" / "transitions.jsonl").write_text('"never read"')
        (episode / "gold.json").write_text('"never read"')
        (episode / "transitions.jsonl").write_text('{"event":"turn"}\n')
        (folder / "score" / "results.jsonl").write_text('{"kind":"task","family":"kv_store","seed":1048576}\n')
        (folder / "run.log").write_text("log\n")
        forbidden = {episode / "gold.json", episode / "instance" / "gold.json",
                     episode / "instance" / "transitions.jsonl", folder / "score" / "instance" / "transitions.jsonl"}
        real = Path.open
        def guarded(path, *args, **kwargs):
            self.assertNotIn(path, forbidden)
            return real(path, *args, **kwargs)
        with patch.object(Path, "open", guarded):
            result = command.artifacts(folder)
        self.assertEqual(set(result), set(command.FILES))
        self.assertEqual(result["transitions.jsonl"], b'{"event":"turn"}\n')
        elsewhere = scratch() / "transitions.jsonl"
        elsewhere.write_text("never read")
        other = folder / "score" / "log_triage-1048577"
        other.symlink_to(elsewhere.parent, target_is_directory=True)
        with (folder / "score" / "results.jsonl").open("a") as output:
            output.write('{"kind":"task","family":"log_triage","seed":1048577}\n')
        self.assertEqual(command.artifacts(folder)["transitions.jsonl"], b'{"event":"turn"}\n')
        # A timeout may leave a partial result row; collect bytes without parsing or losing its trace.
        with (folder / "score" / "results.jsonl").open("a") as output:
            output.write('{"kind":')
        self.assertEqual(command.artifacts(folder)["transitions.jsonl"], b'{"event":"turn"}\n')


if __name__ == "__main__":
    unittest.main()
