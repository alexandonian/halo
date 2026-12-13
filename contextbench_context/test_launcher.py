"""Offline launcher checks; execute isolated guards and setup, never GPU commands."""

import fcntl
import contextlib
import hashlib
import http.server
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import resource
import shlex
import shutil
import signal
import socket
import ssl
import struct
import subprocess
import sys
import tarfile
import threading
import time
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import adapter
import fetch_contextbench
import fetch_converter
import gguf_files
import local_model
import vllm_settings
import token_count
from test_local_model import SENTINEL
from test_plumbing import GONE, ROOT, adapter_folder, gguf_file, model_root, peft_weights, scratch
from token_count import MODEL, REVISION


# Guard fields copied unchanged from a saved nvidia-smi reading (Dec 3, 23:58 PT).
DESKTOP_GPU_XML = """<nvidia_smi_log><gpu>
<product_name>NVIDIA GeForce RTX 5090</product_name>
<fb_memory_usage><total>32607 MiB</total><used>722 MiB</used></fb_memory_usage>
<utilization><gpu_util>0 %</gpu_util></utilization>
<processes>
<process_info><type>G</type><used_memory>280 MiB</used_memory></process_info>
<process_info><type>C+G</type><used_memory>68 MiB</used_memory></process_info>
<process_info><type>G</type><used_memory>8 MiB</used_memory></process_info>
<process_info><type>C+G</type><used_memory>82 MiB</used_memory></process_info>
<process_info><type>G</type><used_memory>131 MiB</used_memory></process_info>
</processes></gpu></nvidia_smi_log>"""


class LauncherTests(unittest.TestCase):
    def test_tokenizer_versions_are_pinned_and_checked_and_no_vllm_is_asked_of_the_install(self):
        script = (ROOT / "run-base-5090.sh").read_text()
        versions = {"tiktoken": "0.12.0", "transformers": "4.55.2", "tokenizers": "0.21.1"}
        validator = script.split('"$PYTHON" - <<\'PY\'\n', 1)[1].split("\nPY\n", 1)[0]
        self.assertNotIn("vllm", validator)  # The server is a container: the install is only the Python that scores.
        with patch("importlib.metadata.version", side_effect=versions.__getitem__), \
                patch("score.encoder_name", return_value="tiktoken:o200k_base"):
            exec(validator, {})
            for package, wrong in (("transformers", "5.26.0"), ("tokenizers", "0.22.0"), ("tiktoken", "0.11.0")):
                with self.subTest(package=package), patch.dict(versions, {package: wrong}):
                    with self.assertRaises(AssertionError):
                        exec(validator, {})
        self.assertNotIn("uv tool install", script)  # No second path: nothing is installed or downloaded by the launcher.

    def test_the_server_parses_qwen3_5_s_xml_tool_calls_with_its_parser_and_the_hermes_parser_is_gone(self):
        command = vllm_settings.server_command("/model")
        self.assertEqual(command[command.index("--tool-call-parser") + 1], "qwen3_coder")
        self.assertIn("--enable-auto-tool-choice", command)
        self.assertNotIn("hermes", command)

    def readiness(self):
        """The readiness wait's Python, as the launcher holds it."""
        script = (ROOT / "run-base-5090.sh").read_text()
        return script.split(' - "$ENDPOINT" ${server_pid:+"$server_pid"} <<\'PY\'\n', 1)[1].split("\nPY\n", 1)[0]

    def test_server_exit_before_ready_has_plain_error_and_no_retry(self):
        with subprocess.Popen([sys.executable, "-S", "-c", "pass"]) as server:
            server.wait(timeout=5)
            result = subprocess.run([sys.executable, "-S", "-c", self.readiness(), "http://127.0.0.1:1", str(server.pid)],
                                    capture_output=True, text=True, timeout=5, cwd=ROOT)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stderr,
                         "server exited before ready; inspect server.log; no retry\n")

    def test_a_wait_that_runs_out_sends_the_reader_to_server_log_only_when_this_run_started_the_server(self):
        for argv, said in ((["-", "http://127.0.0.1:1"], "Server startup timed out; no retry"),  # at a URL there is no server.log
                           (["-", "http://127.0.0.1:1", str(os.getpid())], "Server startup timed out; inspect server.log; no retry")):
            with self.subTest(argv=argv), patch.object(sys, "argv", argv), patch("time.monotonic", side_effect=[0, 2000]):
                with self.assertRaises(SystemExit) as ended:
                    exec(self.readiness(), {})
                self.assertEqual(ended.exception.code, said)

    @unittest.skipUnless(shutil.which("openssl"), "openssl makes the test's own throwaway certificate")
    def test_a_server_whose_certificate_fails_verification_ends_the_wait_at_once_with_one_line_that_says_so(self):
        folder, (key, cert) = scratch(), ("key.pem", "cert.pem")
        subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes", "-days", "1",
                        "-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1", "-keyout", key, "-out", cert],
                       cwd=folder, check=True, capture_output=True)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(folder / cert, folder / key)
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(0.1)
        done, accepted = threading.Event(), []

        def serve():  # a TLS server of its own: no certificate authority the client knows signed it
            while not done.is_set():
                try:
                    connection = listener.accept()[0]
                except OSError:
                    continue
                accepted.append(1)
                try:
                    context.wrap_socket(connection, server_side=True).close()
                except OSError:
                    connection.close()  # the client ends the handshake

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(done.set)
        self.addCleanup(listener.close)
        result = subprocess.run([sys.executable, "-S", "-c", self.readiness(), f"https://127.0.0.1:{listener.getsockname()[1]}"],
                                env={"HF_TOKEN": SENTINEL}, capture_output=True, text=True, timeout=30, cwd=ROOT)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertRegex(result.stderr, r"^The server's certificate failed verification \(.*certificate verify failed.*\); no retry\n$")
        self.assertEqual(len(result.stderr.splitlines()), 1)
        self.assertNotIn(SENTINEL, result.stderr + result.stdout)
        self.assertEqual(accepted, [1])  # asked once, and the key was never sent: the handshake did not finish

    def check_gpu(self, xml, expected_error=None):
        # Run the launcher's exact Python validator, never its shell/GPU commands.
        script = (ROOT / "run-base-5090.sh").read_text()
        validator = script.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
        fixture = scratch() / "gpu.xml"
        ET.ElementTree(xml).write(fixture)
        result = subprocess.run([sys.executable, "-S", "-c", validator, str(fixture)],
                                capture_output=True, text=True)
        if expected_error is None:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(expected_error, result.stderr)

    def test_gpu_saved_desktop_reading_passes(self):
        self.check_gpu(ET.fromstring(DESKTOP_GPU_XML))

    def test_gpu_compute_threshold_includes_c_and_c_plus_g(self):
        for process_type in ("C", "C+G"):
            for memory in (255, 256, 300):
                with self.subTest(process_type=process_type, memory=memory):
                    xml = ET.fromstring(DESKTOP_GPU_XML)
                    process = ET.SubElement(xml.find("gpu/processes"), "process_info")
                    ET.SubElement(process, "type").text = process_type
                    ET.SubElement(process, "used_memory").text = f"{memory} MiB"
                    self.check_gpu(xml, "at least 256 MiB" if memory >= 256 else None)

    def test_gpu_unavailable_memory_does_not_hide_later_compute_use(self):
        for process_type in ("C", "C+G"):
            with self.subTest(process_type=process_type):
                xml = ET.fromstring(DESKTOP_GPU_XML)
                for memory in ("N/A", "256 MiB"):
                    process = ET.SubElement(xml.find("gpu/processes"), "process_info")
                    ET.SubElement(process, "type").text = process_type
                    ET.SubElement(process, "used_memory").text = memory
                    self.check_gpu(xml, None if memory == "N/A" else "at least 256 MiB")

    def test_gpu_graphics_utilization_and_total_used_memory_do_not_block(self):
        xml = ET.fromstring(DESKTOP_GPU_XML)
        xml.find("gpu/processes/process_info/used_memory").text = "300 MiB"
        xml.find("gpu/utilization/gpu_util").text = "100 %"
        xml.find("gpu/fb_memory_usage/used").text = "30000 MiB"
        self.check_gpu(xml)

    def test_gpu_requires_one_32gb_rtx_5090(self):
        xml = ET.fromstring(DESKTOP_GPU_XML)
        xml.append(ET.fromstring(DESKTOP_GPU_XML).find("gpu"))
        self.check_gpu(xml, "exactly one RTX 5090")
        xml = ET.fromstring(DESKTOP_GPU_XML)
        xml.find("gpu/fb_memory_usage/total").text = "16384 MiB"
        self.check_gpu(xml, "32 GB card")
        xml = ET.fromstring(DESKTOP_GPU_XML)
        xml.find("gpu/product_name").text = "NVIDIA GeForce RTX 4090"
        self.check_gpu(xml, "exactly one RTX 5090")
        self.check_gpu(ET.Element("nvidia_smi_log"), "exactly one RTX 5090")

    def run_setup(self, source, out, tail, **kwargs):
        script = (source / "run-base-5090.sh").read_text()
        prefix, separator, _ = script.partition("# Cooperate with the card's existing lock")
        self.assertTrue(separator)
        install = scratch() / "installed"  # What `--install` needs: a Python, and tiktoken's vocabulary, which is copied.
        (install / "tools/vllm/bin").mkdir(parents=True)
        (install / "tools/vllm/bin/python").write_text("")
        (install / "tiktoken").mkdir()
        (install / "tiktoken" / VOCAB).write_text("vocabulary")
        return subprocess.run(
            ["bash", "-c", prefix + tail, str(source / "run-base-5090.sh"), "--install", str(install), str(out)],
            cwd=source, env={"PATH": str(Path(sys.executable).parent) + os.pathsep + os.defpath,
                             token_count.ROOT_VARIABLE: str(model_root())},
            capture_output=True, text=True, **kwargs)

    def test_read_only_source_and_empty_caches_allow_only_run_owned_writes(self):
        base = scratch()
        source, out = base / "source", base / "run"
        source.mkdir()
        def restore_owner_write():
            for folder in [source, *(p for p in source.rglob("*") if p.is_dir())]:
                folder.chmod(folder.stat().st_mode | 0o200)
        self.addCleanup(restore_owner_write)
        files = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
        pin = json.loads((ROOT / "contextbench.json").read_text())
        files += [".contextbench/" + name for name in pin["files"]]
        for name in files:
            target = source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
            target.chmod(0o444)
        for folder in sorted((p for p in source.rglob("*") if p.is_dir()), reverse=True):
            folder.chmod(0o555)
        source.chmod(0o555)
        before = {p.relative_to(source): p.stat().st_mtime_ns for p in source.rglob("*")}
        # The score is stdlib-only offline. Audit file mutations in that process,
        # so attempted writes fail even if the test user can override chmod.
        bootstrap = '''
import json, os, runpy, sys
from pathlib import Path
source, out = map(Path, sys.argv[1:])
assert os.environ['PYTHONDONTWRITEBYTECODE'] == '1'
for name, folder in [('TMPDIR', 'tmp'), ('TIKTOKEN_CACHE_DIR', 'tiktoken')]:
    assert Path(os.environ[name]) == out / folder
    assert sorted(p.name for p in (out / folder).iterdir()) == ([] if folder == 'tmp' else ['fb374d419588a4632f3f557e76b4b70aebbca790'])
write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
def check(path):
    if not isinstance(path, int) and not Path(os.fsdecode(path)).resolve().is_relative_to(out):
        raise PermissionError('write outside run folder')
def audit(event, args):
    if event == 'open' and args[2] & write_flags:
        check(args[0])
    elif event in {'os.mkdir', 'os.remove', 'os.rmdir', 'os.chmod', 'os.truncate', 'os.utime'}:
        check(args[0])
    elif event in {'os.rename', 'os.link', 'os.symlink'}:
        check(args[0]); check(args[1])
    elif event == 'subprocess.Popen':
        raise PermissionError('offline score must not spawn a process')
sys.addaudithook(audit)
try:
    (source / 'forbidden-write').write_text('must fail')
except PermissionError as error:
    assert str(error) == 'write outside run folder'
else:
    raise AssertionError('outside-write guard did not fire')
sys.path.insert(0, str(source))
sys.argv = ['score.py', '--stub', '--out', str(out / 'score')]
runpy.run_path(str(source / 'score.py'), run_name='__main__')
rows = [json.loads(line) for line in (out / 'score/results.jsonl').read_text().splitlines()]
assert len(rows) == 36 and rows[-1]['tasks'] == 32
instances = list((out / 'score').glob('*/instance'))
assert len(instances) == 32
assert all(p.is_relative_to(out) for p in instances)
assert all({p.name for p in folder.iterdir()} == {'chunks.jsonl', 'gold.json', 'meta.json'}
           for folder in instances)
(out / 'tmp/probe').write_text('run-owned temporary file')
(out / 'tiktoken/probe').write_text('run-owned cache path; no vocabulary download')
'''
        tail = ('"${clean[@]}" python3 -S "$ROOT/fetch_contextbench.py" --verify-only\n'
                '"${clean[@]}" python3 -S -c ' + shlex.quote(bootstrap) + ' "$ROOT" "$OUT"\n')
        result = self.run_setup(source, out, tail)
        self.assertEqual(result.returncode, 0, (result.stderr, (out / "run.log").read_text()))
        self.assertEqual(before, {p.relative_to(source): p.stat().st_mtime_ns
                                  for p in source.rglob("*")})
        self.assertFalse(list(source.rglob("*.pyc")))
        self.assertTrue((out / "tmp/probe").is_file())
        self.assertTrue((out / "tiktoken/probe").is_file())

    def test_verify_only_missing_source_never_fetches_or_populates(self):
        source = scratch()
        (source / "contextbench.json").write_text(json.dumps({
            "commit": "unused", "files": {"contextbench/missing.py": "unused"}}))
        with patch.object(fetch_contextbench, "ROOT", source), \
                patch.object(fetch_contextbench, "urlopen") as network:
            with self.assertRaises(FileNotFoundError):
                fetch_contextbench.fetch(verify_only=True)
        network.assert_not_called()
        self.assertEqual([p.name for p in source.iterdir()], ["contextbench.json"])

    def test_failing_log_writer_stops_before_setup_continues(self):
        out = scratch() / "run"

        def fail_regular_file_writes():
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))

        result = self.run_setup(ROOT, out, 'mkdir -- "$OUT/continued"\n',
                                preexec_fn=fail_regular_file_writes)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((out / "run.log").stat().st_size, 0)
        self.assertFalse((out / "continued").exists())
        self.assertFalse((out / "home").exists())


VOCAB = "fb374d419588a4632f3f557e76b4b70aebbca790"
# What --install needs in a folder: the Python that scores and tiktoken's vocabulary. The servers are containers.
INSTALLED = ["tools/vllm/bin/python", f"tiktoken/{VOCAB}"]
SHARD = "model.safetensors-00002-of-00002.safetensors"

# What --gguf serves with: the image llama.cpp's CUDA 13 server is published in (tag server-cuda13-b13043, Dec 7), by digest.
LLAMA_IMAGE = "ghcr.io/ggml-org/llama.cpp@sha256:9f64fc941b0ab89ce3e9a81c18b6ebcf868e08bc476f9a33561ec2dffe00dc0f"
# What the default serves with: vLLM v0.35.0's image (CUDA 13.2.1, sm_120, Dec 8), by digest.
VLLM_IMAGE = "vllm/vllm-openai@sha256:d1fdd7c61c747b95f00d537e5209733025e207e32b6af81ab3028ccf424cbef0"
THINKING_OFF = '{"enable_thinking": false}'
# What the score is told of the server it was given, in the order the launcher passes it.
SERVED = ["--vllm-image", VLLM_IMAGE, "--dtype", "bfloat16", "--kv-type", "auto", "--tool-parser", "qwen3_coder",
          "--chat-template-kwargs", THINKING_OFF]
# The check of --only before the server starts (a split's own tasks, development when --split is not given).
SPLIT_CHECK = "import score, sys; score.split_task(*sys.argv[1:])"
# The check of --wording before the server starts.
WORDING_CHECK = "import sys, context_env; context_env.use_wording(sys.argv[1])"
# What a launch at a URL runs python3 as, for a stand-in server with no TLS: the same program, with `https` to a host made
# plain HTTP to the stand-in at 127.0.0.1. Each call of the launcher is `python3 -S` (or the installed python) and a script on stdin, a `-c` or a file.
SHIM = '''
import http.client
import os
import runpy
import sys

http.client.HTTPSConnection = http.client.HTTPConnection
program, *rest = sys.argv[2:] if sys.argv[1] == "-S" else sys.argv[1:]
if program in ("-", "-c"):
    text = sys.stdin.read() if program == "-" else rest.pop(0)
    sys.argv, sys.path[0] = [program, *rest], ""
    exec(compile(text, "<stdin>", "exec"), {"__name__": "__main__"})
else:
    sys.argv, sys.path[0] = [program, *rest], os.path.dirname(os.path.abspath(program))
    runpy.run_path(program, run_name="__main__")
'''
# What the stand-in server's two replies differ by (SERVER below): the base and the adapter agree at tokens 0 and 1.
CHECK = {"token": 2, "base": -0.3, "adapter": -0.35, "base_text": "c", "adapter_text": "c"}
# A small LoRA (rank, in, out per PEFT target), the base tensors llama.cpp's converter puts each on, in ggml's order (in, out),
# and the base GGUF's tensors: those and one no target touches.
TARGETS = {"base_model.model.model.layers.0.self_attn.q_proj": (8, 64, 96),
           "base_model.model.model.layers.0.self_attn.o_proj": (8, 96, 64),
           "base_model.model.model.layers.1.mlp.down_proj": (8, 128, 64)}
PLACED = {"blk.0.attn_q.weight": [64, 96], "blk.0.attn_output.weight": [96, 64], "blk.1.ffn_down.weight": [128, 64]}
BASE_TENSORS = {**PLACED, "token_embd.weight": [64, 1000]}
TRAINED_ON = {"base_model_name_or_path": MODEL, "revision": REVISION}  # The base whose config model_root() holds.


def lora_tensors(placed=PLACED, rank=8):
    """A GGUF LoRA's tensors as the converter writes them: for each base tensor, lora_a (in × rank) and lora_b (rank × out)."""
    return {f"{name}.lora_{kind}": shape for name, (fan_in, fan_out) in placed.items()
            for kind, shape in (("a", [fan_in, rank]), ("b", [rank, fan_out]))}


# The delta check runs where the converter runs: the install's Python (numpy, torch, safetensors), the converter fetched.
FUSION = all(importlib.util.find_spec(m) for m in ("numpy", "torch", "safetensors")) and (ROOT / fetch_converter.FOLDER).is_dir()
# Qwen4-35B-A3B's config (Qwen/Qwen4-35B-A3B at c93e56b8…) as far as its linear and full attention go, cut to its first four
# layers, and the shapes (out, in) of the weights LoRA targets there.
QWEN4 = {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe", "text_config": {
    "hidden_size": 2048, "num_hidden_layers": 4, "layer_types": ["linear_attention"] * 3 + ["full_attention"],
    "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
    "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256, "mtp_num_hidden_layers": 1}}
QWEN4_SHAPES = {"linear_attn.in_proj_qkv": (8192, 2048), "linear_attn.in_proj_z": (4096, 2048),
                "linear_attn.in_proj_b": (32, 2048), "linear_attn.in_proj_a": (32, 2048), "linear_attn.out_proj": (2048, 4096),
                "self_attn.q_proj": (8192, 2048), "self_attn.k_proj": (512, 2048), "self_attn.v_proj": (512, 2048),
                "self_attn.o_proj": (2048, 4096)}
# The base weights each layer has (a merge's other half too: the converter merges a layer's two halves or neither), and the
# adapter's targets with their ranks: layer 0 every kind; layer 1 one half of each merge (the first of [qkv; gate], the second
# of [beta; alpha]); layer 2 the two halves of one merge at two ranks; layer 3 the full attention.
DELTA_BASE = {0: [m for m in QWEN4_SHAPES if m.startswith("linear")], 1: [m for m in QWEN4_SHAPES if "in_proj" in m],
              2: ["linear_attn.in_proj_b", "linear_attn.in_proj_a"], 3: [m for m in QWEN4_SHAPES if m.startswith("self")]}
DELTA_TARGETS = ({(0, m): 8 for m in DELTA_BASE[0]} | {(1, "linear_attn.in_proj_qkv"): 8, (1, "linear_attn.in_proj_a"): 8}
                 | {(2, "linear_attn.in_proj_b"): 4, (2, "linear_attn.in_proj_a"): 8} | {(3, m): 8 for m in DELTA_BASE[3]})
DELTA_FIRST = {"attn_qkv_gate": 8192, "ssm_beta_alpha": 32}  # the rows of each merge's first half, in_proj_qkv's and in_proj_b's


def delta_check(alpha=16):
    """The delta check, in the install's Python: made-up base weights W of the 35B's shapes (DELTA_BASE) and a made-up
    adapter on them (DELTA_TARGETS; B and A, scaled alpha / r) through the pinned converter. W and W + alpha / r·B·A go
    through its own base-model path (its class for the config, its `prepare_tensors`, to the tensors it would write, f32;
    no vocabulary or file); the adapter through `adapter.convert` (the LoRA converter, `fuse`, `placed`) against a base
    GGUF of those tensors' names and shapes, and against one that holds each merge's halves apart (the converter's path
    with no merge, as unsloth's 27B holds them). Returns what `convert` counted against each and, for each pair of the
    fused GGUF LoRA, the largest difference between what it adds at llama.cpp's scale (the file's alpha over the pair's own
    rank, B's) and what the adapter adds to the converted base, relative to the largest of the latter: as it is, with its
    merge's halves swapped, and halved (without the 2)."""
    import numpy
    import torch
    from safetensors.torch import save_file
    converter = ROOT / fetch_converter.FOLDER
    with patch.object(sys, "path", [str(converter), str(converter / "gguf-py"), *sys.path]), \
            patch.object(sys, "dont_write_bytecode", True):  # .converter/ must still verify
        import gguf
        from conversion import ModelType, get_model_architecture, get_model_class
        model = get_model_class(get_model_architecture(QWEN4, ModelType.TEXT))
        root, generator = model_root(), torch.Generator().manual_seed(1210)
        config = root / "Qwen/Qwen4-35B-A3B" / ("c" * 40)
        config.mkdir(parents=True)
        (config / "config.json").write_text(json.dumps(QWEN4))
        weights, tuned, peft = {}, {}, {}
        for (layer, module) in ((layer, module) for layer, modules in DELTA_BASE.items() for module in modules):
            name = f"model.layers.{layer}.{module}.weight"
            weights[name] = torch.randn(*QWEN4_SHAPES[module], generator=generator) * 0.02
            tuned[name] = weights[name].clone()
            if rank := DELTA_TARGETS.get((layer, module)):
                a = (torch.randn(rank, QWEN4_SHAPES[module][1], generator=generator) * 0.02).bfloat16()
                b = (torch.randn(QWEN4_SHAPES[module][0], rank, generator=generator) * 0.02).bfloat16()
                peft[f"base_model.model.{name[:-len('.weight')]}.lora_A.weight"] = a
                peft[f"base_model.model.{name[:-len('.weight')]}.lora_B.weight"] = b
                tuned[name] += alpha / rank * (b.float() @ a.float())

        def converted(given, merges=model._SHARED_INPUT_MERGES):
            class Base(model):  # the base-model path to the tensors, as the LoRA converter's own subclass takes it
                model_arch, _SHARED_INPUT_MERGES = model.model_arch, merges

                def generate_extra_tensors(self):
                    return ()

                def get_tensors(self):
                    yield from given.items()

            base = Base(config, gguf.LlamaFileType.ALL_F32, config / "unused.gguf", eager=True, hparams=QWEN4)
            base.prepare_tensors()
            return {name: info.tensor for name, info in base.gguf_writer.tensors[0].items()}

        before, after = converted(weights), converted(tuned)
        folder, out = adapter_folder(weights=None, base_model_name_or_path="Qwen/Qwen4-35B-A3B", revision="c" * 40, r=8,
                                     lora_alpha=alpha), scratch() / "adapter"
        save_file(peft, str(folder / adapter.WEIGHTS))
        base, apart = (gguf_file(tensors={name: list(tensor.shape[::-1]) for name, tensor in each.items()})
                       for each in (before, converted(weights, merges=())))
        with patch.dict(os.environ, {token_count.ROOT_VARIABLE: str(root), "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}), \
                contextlib.redirect_stdout(io.StringIO()):
            counts = [adapter.convert(sys.executable, folder, each, place) for each, place in ((base, out), (apart, scratch()))]
        lora = gguf.GGUFReader(out / adapter.LORA)
    scale = lora.get_field("adapter.lora.alpha").contents()
    pairs = {}
    for tensor in lora.tensors:
        stem, _, kind = tensor.name.rpartition(".lora_")
        pairs.setdefault(stem, {})[kind] = tensor.data.astype(numpy.float64)
    errors = {}
    for name, pair in pairs.items():
        added = scale / len(pair["a"]) * (pair["b"] @ pair["a"])
        delta = after[name].astype(numpy.float64) - before[name].astype(numpy.float64)
        error = lambda each: float(numpy.abs(each - delta).max() / numpy.abs(delta).max())
        rows = DELTA_FIRST.get(name.split(".")[2])
        errors[name] = (error(added), rows and error(numpy.concatenate([added[rows:], added[:rows]])), error(added / 2))
    return counts, errors, sorted(before)


# The stand-in vLLM: what `docker run` serves in the tests. It reads what it was started with (the window, whether it was
# given an adapter) and answers as a vLLM server does: /health, /version, /v1/models, and two greedy replies with
# log-probabilities, the adapter's differing at one token unless the file `same` is there (the server that serves the
# base as the adapter, which vLLM before v0.33 did).
# A file `bearer` beside `same` is the key the server wants, as `Bearer KEY` in every request's Authorization header: any other
# is answered 401, and the header each request carried is kept, a line to a request, in the file `seen`. A file `version` is
# what /version says (0.35.0 without it). Started by hand, with the flags a `docker run` would give, it is a server at a URL.
# It lists the adapter under the base unless a file `unlisted` (not listed) or `other-parent` (listed under another
# model) is beside `same`. A file `reply` there changes the replies: `other-token` has the adapter say another third
# token, and the rest are replies that do not hold what the check reads. Started as llama-server with --lora, it holds that
# one adapter at scale 1 (/lora-adapters), and a request is the adapter's unless its `lora` field sets the scale to 0.
SERVER = '''
import http.server
import json
import os
import sys

published, same, *flags = sys.argv[1:]
here = os.path.dirname(same)  # The files there change what the server says: `unlisted`, `other-parent` and `reply`.
window = int(flags[flags.index("--max-model-len") + 1]) if "--max-model-len" in flags else None  # llama.cpp: -c
adapters = ["halo-adapter"] if "--lora-modules" in flags else []
held = [{"id": 0, "path": flags[flags.index("--lora") + 1], "scale": 1.0}] if "--lora" in flags else []
BASE, TUNED = [-0.1, -0.2, -0.3, -0.4], [-0.1, -0.2, -0.35, -0.4]


class Server(http.server.BaseHTTPRequestHandler):
    def send(self, body, status=200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def allowed(self):
        if not os.path.exists(os.path.join(here, "bearer")):
            return True
        got = self.headers.get("Authorization")
        with open(os.path.join(here, "seen"), "a") as seen:
            seen.write(f"{got}\\n")
        if got == "Bearer " + open(os.path.join(here, "bearer")).read():
            return True
        self.send({}, 401)

    def do_GET(self):
        if not self.allowed():
            return
        models = [{"id": "/model", "parent": None, "max_model_len": window}]
        if not os.path.exists(os.path.join(here, "unlisted")):
            parent = "/other" if os.path.exists(os.path.join(here, "other-parent")) else "/model"
            models += [{"id": name, "parent": parent} for name in adapters]
        version = open(os.path.join(here, "version")).read() if os.path.exists(os.path.join(here, "version")) else "0.35.0"
        routes = {"/health": {}, "/version": {"version": version}, "/v1/models": {"data": models}, "/lora-adapters": held}
        self.send(routes.get(self.path, {}), 200 if self.path in routes else 404)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not self.allowed():
            return
        asked = request.get("model") == "halo-adapter" or held and request.get("lora") != [{"id": 0, "scale": 0}]
        tuned = asked and not os.path.exists(same)
        how = open(os.path.join(here, "reply")).read() if os.path.exists(os.path.join(here, "reply")) else ""
        tokens = "abxd" if tuned and how == "other-token" else "abcd"
        content = [{"token": token, "logprob": logprob} for token, logprob in zip(tokens, TUNED if tuned else BASE)]
        body = {"choices": [{"logprobs": {"content": content}, "message": {"content": "abcd"}}]}
        self.send({"no-choices": {}, "empty-choices": {"choices": []}, "no-logprobs": {"choices": [{"message": {}}]},
                   "null-content": {"choices": [{"logprobs": {"content": None}}]},
                   "string-logprob": {"choices": [{"logprobs": {"content": [{"token": "a", "logprob": "abc"}]}}]},
                   "missing-token": {"choices": [{"logprobs": {"content": [{"logprob": -0.1}]}}]}}.get(how, body))

    def log_message(self, *args):
        pass


http.server.HTTPServer(("127.0.0.1", int(published.split(":")[1])), Server).serve_forever()
'''


def docker_run(model, *extra, seed="0"):
    """The one `docker run` --gguf makes (the published port and the container's name, the run's own, left as the test
    names them). The model's folder is mounted read-only, the server listens on all the container's interfaces and is
    published to the host's loopback, and every flag after the image is llama-server's."""
    return ["run", "--rm", "--gpus", "all", "--pull", "never", "--name", "NAME", "-p", "127.0.0.1:PORT:8080",
            "-v", f"{model.parent}:/models:ro", LLAMA_IMAGE, "-m", f"/models/{model.name}", "--host", "0.0.0.0",
            "--port", "8080", "-c", "32768", "-np", "1", "--jinja", "--no-prefill-assistant", "-ngl", "99", "--flash-attn", "on",
            "--cache-type-k", "f16", "--cache-type-v", "f16", "--seed", seed, *extra]


def vllm_run(model, adapter=None):
    """The one `docker run` the default makes. Our uid, no capability, no new privilege; the model's folder (and the
    adapter's) read-only; Hugging Face offline; every cache under the container's /tmp; then vLLM's own flags."""
    return ["run", "--rm", "--gpus", "all", "--pull", "never", "--name", "NAME", "-p", "127.0.0.1:PORT:8080",
            "--user", f"{os.getuid()}:{os.getgid()}", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--shm-size", "8g", "-v", f"{model}:/model:ro", *(["-v", f"{adapter}:/adapter:ro"] if adapter else []),
            "-e", "HF_HUB_OFFLINE=1", "-e", "TRANSFORMERS_OFFLINE=1", "-e", "VLLM_NO_USAGE_STATS=1", "-e", "DO_NOT_TRACK=1",
            "-e", "HOME=/tmp/home", "-e", "XDG_CACHE_HOME=/tmp/cache", "-e", "XDG_CONFIG_HOME=/tmp/config",
            "-e", "HF_HOME=/tmp/hf", "-e", "VLLM_CACHE_ROOT=/tmp/vllm-cache", "-e", "VLLM_CONFIG_ROOT=/tmp/vllm-config",
            "-e", "TRITON_CACHE_DIR=/tmp/triton", "-e", "TORCHINDUCTOR_CACHE_DIR=/tmp/inductor",
            "--entrypoint", "vllm", VLLM_IMAGE, "serve", "/model", "--host", "0.0.0.0", "--port", "8080",
            "--language-model-only", "--dtype", "bfloat16", "--kv-cache-dtype", "auto", "--max-model-len", "32768",
            "--gpu-memory-utilization", "0.80", "--max-num-seqs", "1", "--max-num-batched-tokens", "2048",
            "--enable-chunked-prefill", "--enforce-eager", "--generation-config", "vllm", "--seed", "0",
            "--default-chat-template-kwargs", THINKING_OFF, "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
            *(["--enable-lora", "--max-lora-rank", "64", "--max-loras", "1", "--lora-modules", "halo-adapter=/adapter"]
              if adapter else [])]


def launch_shape(first, out, run, score, after_verify=(), check=False, convert=(), root=ROOT):
    """What the stand-ins saw of a launch, in order: each call's program and arguments. `first` is what runs before
    anything is made (the model's check), `after_verify` the checks of --wording and --only, `convert` the GGUF LoRA's
    making and `check` the adapter's (llama.cpp's with a conversion), the code in `root`."""
    return [*first, ("nvidia-smi", ["-q", "-x"]), ("python3", ["-S", "-", f"{out}/gpu-before.xml"]),
            ("python3", ["-S", "fetch_contextbench.py", "--verify-only"]), *after_verify, ("python", ["-"]), *convert,
            ("python3", ["-S", "-"]), ("nvidia-smi", ["-q", "-x"]),
            ("python3", ["-S", "-", f"{out}/gpu-launch.xml"]),
            ("python3", ["-S", "-c", "from halo import WINDOW; print(WINDOW)"]), ("docker", run),
            ("python3", ["-S", "-", "ENDPOINT", "PID"]),
            *([("python3", ["-S", f"{root}/adapter.py", "--check", "ENDPOINT", *(["llama.cpp"] if convert else [])])]
              if check else []),
            ("python", ["score.py", *score, "--out", f"{out}/score"]), ("docker", ["stop", "NAME"])]


class ReuseTests(unittest.TestCase):
    """The whole launcher, with stand-ins for nvidia-smi, python and docker on PATH.

    Each stand-in appends what it was run as, with and in to one log. No GPU, server or network: `docker run` is a
    stand-in server (SERVER) that listens where `-p` publishes until `docker stop NAME` ends it.
    The lock file and port 8000 belong to the machine, so every run gets its own copies of both.
    """

    def setUp(self):
        self.base = scratch()
        self.log = self.base / "calls.log"
        self.seen = 0
        self.port = None
        self.stand = self.base / "stand"
        self.stand.mkdir()
        self.root = model_root()  # the folder HALO_MODEL_ROOT names
        self.model = self.root / MODEL / REVISION
        (self.base / "gpu.xml").write_text(DESKTOP_GPU_XML)
        # An `env` first on the PATH logs the arguments of every `env` the launcher starts, then is the real one: what a value on
        # `env`'s own command line looks like, which the other stand-ins cannot see (`env` has exec'd them by then).
        shim = self.stand / "env"
        shim.write_text(f'#!/bin/bash\nprintf "ENVARGV %s\\n" "$*" >> {self.base}/env-argv.log\nexec /usr/bin/env "$@"\n')
        shim.chmod(0o755)
        python = shlex.quote(sys.executable)
        self.stand_in("nvidia-smi", f"cat {self.base / 'gpu.xml'}")
        self.stand_in("python3", f'exec {python} "$@"')  # the launcher's own checks really run
        self.stand_in("python", "")  # the installed folder's python: pins and the score, recorded
        (self.stand / "server.py").write_text(SERVER)
        # docker's stand-in serves as a container does: `run` listens where `-p` publishes until `stop NAME` ends it, or
        # `stop` finds no such container (as before `docker run` has made one) when the file `no-container` is there.
        # With the file `lingering`, `run` and `stop` also leave a child that outlives them (a container's process can),
        # its pid in `lingering.pid`: a child like that must not hold the card's lock.
        (self.base / "containers").mkdir()
        self.stand_in("docker", f"""[ -e {self.base}/lingering ] && {{ sleep 600 </dev/null >/dev/null 2>&1 & echo $! >> {self.base}/lingering.pid; }}
if [ "$1" = stop ]; then [ -e {self.base}/no-container ] && exit 1
    kill "$(cat {self.base}/containers/"$2")"; exit; fi
args=("$@")
while [ $# -gt 0 ]; do
    [ "$1" = --name ] && name=$2
    [ "$1" = -p ] && published=$2
    shift
done
echo $$ > {self.base}/containers/"$name"
exec {python} {self.stand}/server.py "$published" {self.base}/same-logprobs "${{args[@]}}" """)
        self.addCleanup(self.end_lingering)

    def end_lingering(self):
        """Ends the children a test made linger, by the pids it recorded (and no other process)."""
        for pid in (self.base / "lingering.pid").read_text().split() if (self.base / "lingering.pid").exists() else []:
            try:
                os.kill(int(pid), signal.SIGTERM)
            except ProcessLookupError:
                pass

    def stand_in(self, name, body):
        path = self.stand / name
        # The server and the readiness probe start at about the same time, and bash's echo writes a
        # record in pieces: two plain appends interleaved, 4% of the time. The flock keeps each whole. A stand-in does not trace
        # itself (a call can inherit SHELLOPTS): it holds its whole environment, the key included, as the real callee does.
        path.write_text('#!/bin/bash\nset +x\nrecord=$({ echo "== $0"; printf "arg %s\\n" "$@"; env; })\n'
                        f'{{ flock 9; echo "$record" >&9; }} 9>>{shlex.quote(str(self.log))}\n{body}\n')
        path.chmod(0o755)

    def make_install(self, omit=None):
        """A folder shaped like an earlier run's install: the Python that scores and tiktoken's vocabulary. Nothing is deleted."""
        install = scratch() / "installed"
        for name in INSTALLED:
            target = install / name
            if name == omit:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if name == "tools/vllm/bin/python":
                shutil.copyfile(self.stand / "python", target)
                target.chmod(0o755)
            else:
                target.write_text("x")
        return install

    def launch(self, *args, occupied=False, leftovers=False, port=None, root="own", timeout=120, cwd=None, environment=None,
               source=ROOT):
        """Run the launcher on its own copy of the lock and port. `occupied` keeps something listening there;
        `leftovers` leaves what docker's proxy leaves at the port after a run, a connection in TIME_WAIT, with nothing
        listening; `port` is the port of an earlier launch; `root` is HALO_MODEL_ROOT (unset for None); `cwd` is the caller's directory;
        `environment` is what the launcher is given besides those (a key, say); `source` is the code's folder."""
        text = (source / "run-base-5090.sh").read_text()
        self.assertEqual(text.count("/tmp/trn-5090.lock"), 1)
        self.assertEqual(text.count("8000"), 3, "the port check, the docker publish and the endpoint a launch asks")
        root = self.root if root == "own" else root
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port or 0))
            self.port = sock.getsockname()[1]
            sock.listen()
            if leftovers:  # The side that closes first keeps the TIME_WAIT: here the server's, as docker's proxy is.
                with socket.create_connection(("127.0.0.1", self.port)) as client:
                    sock.accept()[0].close()
                    self.assertEqual(client.recv(1), b"")
            text = text.replace("/tmp/trn-5090.lock", shlex.quote(str(self.base / "lock"))).replace("8000", str(self.port))
            path = os.pathsep.join([str(self.stand), str(Path(sys.executable).parent), os.defpath])
            if not occupied:
                sock.close()
                if leftovers:  # Nothing listens, and a bind without SO_REUSEADDR is still refused.
                    with socket.socket() as plain, self.assertRaises(OSError):
                        plain.bind(("127.0.0.1", self.port))
            return subprocess.run(["bash", "-c", text, str(source / "run-base-5090.sh"), *map(str, args)],
                                  env={"PATH": path, **({} if root is None else {token_count.ROOT_VARIABLE: str(root)}),
                                       **(environment or {})},
                                  capture_output=True, text=True, timeout=timeout, cwd=cwd)

    def calls(self):
        calls = []
        for line in self.log.read_text().splitlines() if self.log.exists() else []:
            if line.startswith("== "):
                calls.append({"path": Path(line[3:]), "args": [], "env": {}})
            elif line.startswith("arg "):
                calls[-1]["args"].append(line[4:])
            else:
                name, _, value = line.partition("=")
                calls[-1]["env"][name] = value
        # The pure settings renderer is checked separately; these snapshots pin the existing launch stages and argv.
        self.rendered = [call for call in calls if len(call["args"]) > 1 and call["args"][1].endswith("/vllm_settings.py")]
        return [call for call in calls if call not in self.rendered]

    def run_ok(self, *args, **kwargs):
        """Run a launch that must succeed; return the stand-in calls it made."""
        result = self.launch(*args, **kwargs)
        self.assertEqual(result.returncode, 0, (result.stderr, (Path(args[-1]) / "run.log").read_text()))
        calls = self.calls()[self.seen:]
        self.seen += len(calls)
        return calls

    def tree(self, folder):
        return {str(p.relative_to(folder)): (p.is_symlink(), p.lstat().st_mtime_ns, p.lstat().st_size)
                for p in sorted(folder.rglob("*"))}

    def shape(self, calls):
        """Each call's program and arguments, as `launch_shape`: the server's port, its container's name, the
        adapter check's endpoint and the readiness probe's pid are the run's own, and the server and the probe start
        together, so their records come in either order."""
        shapes = []
        for call in calls:
            args = list(call["args"])
            if call["path"].name == "docker":
                name = args[args.index("--name") + 1] if args[0] == "run" else args[1]
                self.assertRegex(name, r"^halo-(llama|vllm)-[A-Za-z0-9_.-]+-\d+$")
                if args[0] == "run":
                    self.assertRegex(args[args.index("-p") + 1], r"^127\.0\.0\.1:\d+:8080$")
                    args[args.index("-p") + 1], args[args.index("--name") + 1] = "127.0.0.1:PORT:8080", "NAME"
                else:
                    args[1] = "NAME"
            elif args[:2] == ["-S", "-"] and args[2:3] and args[2].startswith("http://127.0.0.1"):  # the readiness wait
                self.assertRegex(args[2], r"^http://127\.0\.0\.1:\d+$")
                args[2:3] = ["ENDPOINT"]
                if args[3:]:
                    self.assertTrue(args[3].isdigit())
                    args[3] = "PID"
            elif args[2:3] == ["--check"] and args[3].startswith("http://127.0.0.1"):
                self.assertRegex(args[3], r"^http://127\.0\.0\.1:\d+$")
                args[3] = "ENDPOINT"
            shapes.append((call["path"].name, args))
        serve = next((n for n, (name, args) in enumerate(shapes) if name == "docker" and args[0] == "run"), None)
        probe = next((n for n, (_, args) in enumerate(shapes) if args[:2] == ["-S", "-"] and args[2:] == ["ENDPOINT", "PID"]), None)
        if serve is not None and probe < serve:
            shapes[serve], shapes[probe] = shapes[probe], shapes[serve]
        return shapes

    def served(self, calls):
        """The `docker run` of a launch's calls, as its arguments."""
        run, = [c["args"] for c in calls if c["path"].name == "docker" and c["args"][0] == "run"]
        return run

    def scored(self, calls):
        return [c["args"] for c in calls if "score.py" in c["args"]]

    def checked_model(self):
        return ("python3", ["-S", f"{ROOT}/token_count.py"])

    def test_the_script_takes_tiktoken_s_cache_name_from_the_one_pin_and_pins_both_images_by_digest_once_and_names_no_model(self):
        script = (ROOT / "run-base-5090.sh").read_text()
        # The vocabulary is pinned once, in contextbench.json (the fetcher and `eval.py` read it too); the launcher takes
        # tiktoken's cache name for its URL from there, and that name is the one the stand-in install holds.
        pin = json.loads((ROOT / "contextbench.json").read_text())["vocabulary"]
        self.assertEqual(hashlib.sha1(pin["url"].encode()).hexdigest(), VOCAB)
        self.assertEqual(len(pin["sha256"]), 64)
        self.assertIn("contextbench.json", script.partition("VOCAB=")[2].partition("\n")[0])
        self.assertNotIn(VOCAB, script)
        self.assertNotIn(pin["url"], script)
        for name, image in (("VLLM_IMAGE", VLLM_IMAGE), ("LLAMA_IMAGE", LLAMA_IMAGE)):
            self.assertEqual(script.count(image), 1)
            self.assertIn(f"\n{name}={image}\n", script)
        self.assertEqual(vllm_settings.DTYPE, "bfloat16")
        self.assertIn("    KV_TYPE=f16\n", script)  # llama.cpp's; vLLM's is `auto`, the model's own
        self.assertIn("    KV_TYPE=$VLLM_KV_TYPE\n", script)
        self.assertEqual(vllm_settings.chat_kwargs(), THINKING_OFF)
        # One model in one place: token_count.py has the id and the revision, and no other script or the launcher repeats them.
        for path in subprocess.check_output(["git", "ls-files", "*.py", "*.sh"], cwd=ROOT, text=True).split():
            if path != "token_count.py" and not path.startswith("test_"):
                with self.subTest(path=path):
                    text = (ROOT / path).read_text()
                    self.assertNotIn(REVISION, text)
                    self.assertNotIn(MODEL, text)

    def test_shared_settings_renderer_runs_once_without_inherited_credentials(self):
        self.run_ok("--install", self.make_install(), "--adapter", adapter_folder(), self.base / "run",
                    environment={"HF_TOKEN": SENTINEL})
        renderer, = self.rendered
        self.assertEqual(renderer["args"], ["-S", f"{ROOT}/vllm_settings.py", "--image", VLLM_IMAGE, "--adapter", "/adapter"])
        self.assertNotIn("HF_TOKEN", renderer["env"])
        self.assertEqual(renderer["env"]["PYTHONDONTWRITEBYTECODE"], "1")

    def test_the_install_is_only_the_python_that_scores_and_vllm_is_never_run_on_the_host(self):
        install, out = self.make_install(), self.base / "run"
        before, root_before = self.tree(install), self.tree(self.root)
        calls = self.run_ok("--install", install, out)
        self.assertEqual({c["path"].name for c in calls}, {"nvidia-smi", "python3", "python", "docker"})
        self.assertEqual(self.scored(calls), [["score.py", "--mode", "baseline", *SERVED, "--out", f"{out}/score"]])
        self.assertEqual([c["path"] for c in calls if "score.py" in c["args"]], [install / "tools/vllm/bin/python"])
        self.assertEqual(self.tree(install), before)  # read, never written
        self.assertEqual(self.tree(self.root), root_before)
        for name in ["run.log", "server.log", "gpu-before.xml", "gpu-launch.xml", f"tiktoken/{VOCAB}"]:
            self.assertTrue((out / name).is_file(), name)

    def test_every_process_the_launch_starts_gets_the_empty_environment_offline_and_the_run_s_own_home(self):
        install, out = self.make_install(), self.base / "run"
        calls = self.run_ok("--install", install, out)
        for call in calls:
            if call["args"][:2] == ["-S", f"{ROOT}/token_count.py"]:
                continue  # the model's check is before the run's folder: no run HOME, and the root it reads
            with self.subTest(call=call["path"].name, args=call["args"][:2]):
                env = call["env"]
                self.assertEqual((env["HOME"], env["HF_HOME"], env["PYTHONDONTWRITEBYTECODE"], env["HF_HUB_OFFLINE"]),
                                 (f"{out}/home", f"{out}/huggingface", "1", "1"))
                self.assertFalse({"HF_HUB_CACHE", "UV_TOOL_DIR", "VLLM_USE_MODELSCOPE"} & env.keys())
                self.assertEqual(env[token_count.ROOT_VARIABLE], str(self.root))  # score.py loads the same tokenizer

    def test_the_install_may_not_lack_its_python_or_the_vocabulary_nor_hold_the_run(self):
        for n, name in enumerate(INSTALLED):
            with self.subTest(name=name):
                install, out = self.make_install(omit=name), self.base / f"run-{n}"
                result = self.launch("--install", install, out)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertEqual(result.stderr, f"The installed folder lacks {name}: {install}\n")
                self.assertFalse(out.exists())
                self.assertEqual(self.calls(), [])
        result = self.launch("--install", self.base / "no-such-folder", self.base / "run-none")
        self.assertEqual(result.returncode, 1)
        self.assertFalse((self.base / "run-none").exists())
        install = self.make_install()
        before = self.tree(install)
        result = self.launch("--install", install, install / "run")
        self.assertEqual((result.returncode, result.stderr), (1, f"Output folder is inside the installed folder: {install}/run\n"))
        self.assertEqual(self.tree(install), before)
        self.assertEqual(self.calls(), [])

    def test_the_mode_reaches_the_score_and_a_bad_argument_stops_before_anything_is_made(self):
        install, out = self.make_install(), self.base / "run"
        calls = self.run_ok("--install", install, "--mode", "context", out)
        self.assertEqual(self.scored(calls), [["score.py", "--mode", "context", *SERVED, "--out", f"{out}/score"]])
        never = self.base / "never"
        before = len(self.calls())
        for args in (["--install", install, "--mode", "scored", never], ["--install", install, "--mode"], ["--install"],
                     ["--install", install, "--other", never], ["--install", install, never, never], [never],
                     ["--install", "", never], ["--install", "", "--mode", "context", never]):
            with self.subTest(args=args):  # no --install at all, an empty one, no value, or one too many
                result = self.launch(*args)
                self.assertEqual(result.returncode, 2)
                self.assertIn("Usage:", result.stderr)
                self.assertFalse(never.exists())
                self.assertEqual(len(self.calls()), before)

    def test_seed_reaches_the_score_and_log_without_changing_the_server(self):
        install, out = self.make_install(), self.base / "seed"
        result = self.launch("--install", install, "--seed", "1", "--per-family", "2", out)
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertEqual(self.shape(calls), launch_shape(
            [self.checked_model()], out, vllm_run(self.model),
            ["--mode", "context", *SERVED, "--seed", "1", "--per-family", "2"]))
        self.assertIn("Evaluation seed: 1; tasks per family: 2\n", (out / "run.log").read_text())

    def test_seed_conflicts_and_invalid_counts_refuse_before_any_check_or_output(self):
        never = self.base / "never"
        for other in (["--split", "development"], ["--split", "held_out"], ["--split", "train"],
                      ["--only", "kv_store:3000"], ["--genbench", self.base], ["--mode", "baseline"]):
            for args in (["--seed", "1", *other], [*other, "--seed", "1"]):
                with self.subTest(args=args):
                    result = self.launch("--install", self.base / "absent", *args, never)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("--seed cannot be combined", result.stderr)
        for args in (["--per-family", "2"], ["--seed", "1", "--per-family", "0"],
                     ["--seed", "1", "--per-family", "-1"], ["--seed", "bad"], ["--seed"], ["--per-family"]):
            with self.subTest(args=args):
                self.assertEqual(self.launch("--install", self.base / "absent", *args).returncode, 2)
        self.assertFalse(never.exists())
        self.assertEqual(self.calls(), [])

    def test_seed_composes_with_adapter_gguf_wording_and_thinking_on_the_same_launch_path(self):
        source, model = self.lora_source(), gguf_file(tensors=BASE_TENSORS)
        folder = adapter_folder(weights=peft_weights(TARGETS), **TRAINED_ON)
        gguf_file(self.base, "converted.gguf", tensors=lora_tensors())
        install = self.make_install()
        for n, options in enumerate(([], ["--adapter", adapter_folder()], ["--gguf", model],
                                     ["--gguf", model, "--adapter", folder],
                                     ["--wording", ROOT / "wording/general-recipe.json"], ["--thinking"])):
            with self.subTest(options=options):
                plain, fresh = self.base / f"plain-{n}", self.base / f"fresh-{n}"
                before = self.run_ok("--install", install, "--mode", "context", *options, plain, source=source)
                after = self.run_ok("--install", install, *options, "--seed", "0", fresh, source=source)
                shape = [(name, [word.replace(str(plain), str(fresh)) for word in args]) for name, args in self.shape(before)]
                for name, args in shape:
                    if name == "python" and args[:1] == ["score.py"]:
                        args[-2:-2] = ["--seed", "0"]
                self.assertEqual(self.shape(after), shape)
                self.assertIn("Evaluation seed: 0; tasks per family: 1\n", (fresh / "run.log").read_text())

    def test_the_pins_are_checked_in_the_installed_python_after_the_source_and_before_the_server_starts(self):
        install, out = self.make_install(), self.base / "run"
        calls = self.run_ok("--install", install, out)
        pins = [n for n, c in enumerate(calls) if c["path"] == install / "tools/vllm/bin/python" and c["args"] == ["-"]]
        verify = [n for n, c in enumerate(calls) if c["args"] == ["-S", "fetch_contextbench.py", "--verify-only"]]
        serve = [n for n, c in enumerate(calls) if c["path"].name == "docker" and c["args"][0] == "run"]
        self.assertEqual((len(pins), len(verify), len(serve)), (1, 1, 1))
        self.assertLess(verify[0], pins[0])
        self.assertLess(pins[0], serve[0])

    def test_a_held_lock_refuses_before_the_card_or_the_install_is_touched(self):
        install, out = self.make_install(), self.base / "run"
        with open(self.base / "lock", "w") as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = self.launch("--install", install, out)
        self.assertEqual(result.returncode, 1)
        self.assertIn("The 5090 lock is held; refusing to start.", (out / "run.log").read_text())
        self.assertEqual([c["path"].name for c in self.calls()], ["python3"])  # the model's check alone, not even nvidia-smi
        self.assertFalse((out / "gpu-before.xml").exists())

    def test_a_finished_launch_releases_the_lock_though_a_child_of_the_server_outlives_it(self):
        (self.base / "lingering").touch()
        install = self.make_install()
        self.run_ok("--install", install, self.base / "first")
        pids = list(map(int, (self.base / "lingering.pid").read_text().split()))
        self.assertEqual(len(pids), 2)  # One left by `docker run`, one by `docker stop`.
        for pid in pids:
            os.kill(pid, 0)  # Still running, as a container's process can be after its `docker run` is gone.
        with open(self.base / "lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # Held by it, this raises.
        self.run_ok("--install", install, self.base / "second")  # And the next launch is not refused.
        self.assertEqual(len((self.base / "lingering.pid").read_text().split()), 4)

    def test_a_port_with_a_listener_refuses_before_the_server_starts(self):
        install, out = self.make_install(), self.base / "run"
        result = self.launch("--install", install, out, occupied=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("Something already listens at the server port; refusing to start", (out / "run.log").read_text())
        calls = self.calls()
        self.assertNotIn("docker", {c["path"].name for c in calls})
        self.assertEqual(self.scored(calls), [])
        self.assertTrue((out / "gpu-before.xml").is_file())  # it got as far as the checks
        self.assertFalse((out / "gpu-launch.xml").exists())  # and no further

    def test_a_port_with_only_time_wait_leftovers_is_free_so_launches_run_back_to_back(self):
        # What docker's proxy leaves at the port for up to a minute after a run: a bind refuses it, nothing listens.
        install = self.make_install()
        self.run_ok("--install", install, self.base / "first", leftovers=True)
        self.run_ok("--install", install, self.base / "second", leftovers=True, port=self.port)
        self.assertEqual((self.base / "second/run.log").read_text().splitlines()[-1], "Run exit status: 0")

    def wording_file(self, edits=(), name="t"):
        path = self.base / "wording.json"
        path.write_text(json.dumps({"name": name, "why": "a test", "edits": [
            {"find": find, "replace": replace} for find, replace in edits]}))
        return path

    def test_wording_is_checked_copied_recorded_and_passed_to_the_score(self):
        install, out = self.make_install(), self.base / "run"
        wording = self.wording_file([("You manage your window. ", "You manage the window. ")], name="w1")
        calls = self.run_ok("--install", install, "--mode", "context", "--wording", wording, out)
        sha = hashlib.sha256(wording.read_bytes()).hexdigest()
        self.assertEqual((out / "wording.json").read_bytes(), wording.read_bytes())
        self.assertIn(f"Wording: {wording}, copied to {out}/wording.json; sha256 {sha}\n", (out / "run.log").read_text())
        self.assertEqual(self.scored(calls), [
            ["score.py", "--mode", "context", "--wording", f"{out}/wording.json", *SERVED, "--out", f"{out}/score"]])
        # The wording was applied once, by the launcher's own python, before the server started.
        checks = [n for n, c in enumerate(calls) if c["args"][:2] == ["-S", "-c"] and c["args"][-1] == f"{out}/wording.json"]
        self.assertEqual(len(checks), 1)
        self.assertLess(checks[0], [n for n, c in enumerate(calls) if c["path"].name == "docker"][0])
        # Without it, nothing about the wording appears.
        calls = self.run_ok("--install", install, "--mode", "context", self.base / "plain")
        self.assertEqual(self.scored(calls), [["score.py", "--mode", "context", *SERVED, "--out", f"{self.base}/plain/score"]])
        self.assertFalse((self.base / "plain/wording.json").exists())
        self.assertNotIn("Wording", (self.base / "plain/run.log").read_text())

    def test_a_wording_that_is_missing_not_a_file_or_empty_refuses_before_anything_is_made(self):
        install, never = self.make_install(), self.base / "never"
        for wording in (self.base / "missing.json", self.base, Path("/dev/null")):
            with self.subTest(wording=wording):
                result = self.launch("--install", install, "--mode", "context", "--wording", wording, never)
                self.assertEqual((result.returncode, result.stderr),
                                 (1, f"The wording is not a regular file: {wording}\n"))
                self.assertFalse(never.exists())
                self.assertEqual(self.calls(), [])
        for args in (["--wording", "", never], ["--wording"], ["--wording", self.wording_file(), never]):
            with self.subTest(args=args):  # no value, or baseline mode: the usage error
                result = self.launch("--install", install, *args)
                self.assertEqual(result.returncode, 2)
                self.assertIn("Usage:", result.stderr)
                self.assertFalse(never.exists())

    def test_the_sampling_reaches_the_score_and_a_non_number_stops_the_launch_before_anything_is_made(self):
        install, out = self.make_install(), self.base / "run"
        calls = self.run_ok("--install", install, "--temperature", "0.7", "--sample-seed", "3", out)
        self.assertEqual(self.scored(calls), [["score.py", "--mode", "baseline", "--temperature", "0.7",
                                               "--sample-seed", "3", *SERVED, "--out", f"{out}/score"]])
        # Greedy by hand still passes: "0" is a value, not an absent flag. Each flag stands alone.
        wording = self.wording_file()
        calls = self.run_ok("--install", install, "--mode", "context", "--wording", wording,
                            "--temperature", "0", self.base / "run-t")
        self.assertEqual(self.scored(calls), [["score.py", "--mode", "context", "--wording",
                                               f"{self.base}/run-t/wording.json", "--temperature", "0", *SERVED,
                                               "--out", f"{self.base}/run-t/score"]])
        calls = self.run_ok("--install", install, "--sample-seed", "12", self.base / "run-s")
        self.assertEqual(self.scored(calls), [["score.py", "--mode", "baseline", "--sample-seed", "12", *SERVED,
                                               "--out", f"{self.base}/run-s/score"]])
        never = self.base / "never"
        for flag, value in (*(("--temperature", v) for v in ("", "hot", "-1", "0.", ".5", "1e-3", "1,5", "nan", "0.7x")),
                            *(("--sample-seed", v) for v in ("", "x", "-1", "1.5", "1e3", "1" * 19))):
            with self.subTest(flag=flag, value=value):
                before = len(self.calls())
                result = self.launch("--install", install, flag, value, never)
                self.assertEqual(result.returncode, 2)
                self.assertIn("Usage:", result.stderr)
                self.assertFalse(never.exists())
                self.assertEqual(len(self.calls()), before)
        for flag in ("--temperature", "--sample-seed"):  # a flag with no value
            result = self.launch("--install", install, flag)
            self.assertEqual(result.returncode, 2)
            self.assertIn("Usage:", result.stderr)

    def test_a_wording_that_breaks_a_template_stops_the_launch_before_the_server_starts(self):
        install, out = self.make_install(), self.base / "run"
        wording = self.wording_file([("[Stdout]\n{text}", "[Stdout]")])  # drops the field that carries the output
        result = self.launch("--install", install, "--mode", "context", "--wording", wording, out)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("breaks text the harness fills in: ValueError: an edit changed the {} fields of "
                      "observation 'stdout'",
                      (out / "run.log").read_text())
        calls = self.calls()
        self.assertNotIn("docker", {c["path"].name for c in calls})
        self.assertEqual(self.scored(calls), [])

    def test_a_wording_that_does_not_apply_stops_the_launch_before_the_server_starts(self):
        install, out = self.make_install(), self.base / "run"
        wording = self.wording_file([("no such text anywhere", "x")])
        result = self.launch("--install", install, "--mode", "context", "--wording", wording, out)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Wording edit 1 ('no such text anywhere') matches 0 times, not once",
                      (out / "run.log").read_text())
        calls = self.calls()
        self.assertNotIn("docker", {c["path"].name for c in calls})
        self.assertEqual(self.scored(calls), [])
        self.assertTrue((out / "wording.json").is_file())  # the run folder still says what was tried

    def test_genbench_reuses_the_exact_vllm_command_with_and_without_the_adapter(self):
        from test_genbench import data
        prepared, install = data(), self.make_install()
        for trained in (False, True):
            folder = adapter_folder() if trained else None
            out = self.base / ("trained-bench" if trained else "base-bench")
            calls = self.run_ok("--install", install, "--genbench", prepared,
                                *(["--adapter", folder] if trained else []), out)
            run = self.shape(calls)
            self.assertIn(("docker", vllm_run(self.model, folder)), run)
            scored, = [c for c in calls if "genbench.py" in c["args"] and "run" in c["args"]]
            expected = ["genbench.py", "run", "--data", str(prepared), *SERVED]
            if trained:
                expected += ["--adapter", str(folder), "--adapter-check", json.dumps(CHECK)]
            self.assertEqual(scored["args"], [*expected, "--out", f"{out}/score"])
            self.assertEqual(self.scored(calls), [])

    def test_genbench_refuses_context_mode_before_any_setup(self):
        done = self.launch("--install", "unused", "--mode", "context", "--genbench", "unused", self.base / "run")
        self.assertEqual(done.returncode, 2)
        self.assertFalse((self.base / "run").exists())
        self.assertEqual(self.calls(), [])

    def test_genbench_ids_go_to_the_run_after_the_adapter_by_their_absolute_path(self):
        from test_genbench import data
        prepared, install, ids = data(), self.make_install(), self.base / "ids.json"
        ids.write_text('["gpqa:1"]')
        for trained, listed in ((False, "ids.json"), (True, str(ids))):  # relative to the caller's folder, or absolute
            folder = adapter_folder() if trained else None
            out = self.base / ("trained-ids" if trained else "base-ids")
            calls = self.run_ok("--install", install, "--genbench", prepared, "--genbench-ids", listed,
                                *(["--adapter", folder] if trained else []), out, cwd=self.base)
            scored, = [c for c in calls if "genbench.py" in c["args"] and "run" in c["args"]]
            expected = ["genbench.py", "run", "--data", str(prepared), *SERVED]
            if trained:
                expected += ["--adapter", str(folder), "--adapter-check", json.dumps(CHECK)]
            self.assertEqual(scored["args"], [*expected, "--ids", str(ids), "--out", f"{out}/score"])

    def test_genbench_ids_without_genbench_are_refused_and_a_missing_list_stops_the_launch_before_the_server(self):
        ids, never = self.base / "ids.json", self.base / "never"
        ids.write_text('["gpqa:1"]')
        for args in (["--genbench-ids", ids], ["--mode", "context", "--genbench-ids", ids], ["--seed", "1", "--genbench-ids", ids]):
            with self.subTest(args=args):
                result = self.launch("--install", "unused", *args, never)
                self.assertEqual(result.returncode, 2)
                self.assertIn("--genbench-ids requires --genbench", result.stderr)
                self.assertFalse(never.exists())
                self.assertEqual(self.calls(), [])
        self.assertEqual(self.launch("--install", "unused", "--genbench", self.base, "--genbench-ids").returncode, 2)
        self.assertIn("--genbench-ids FILE", self.launch("--install", "unused", "--bad").stderr)  # the usage names it
        missing = self.base / "missing.json"
        from test_genbench import data
        result = self.launch("--install", self.make_install(), "--genbench", data(), "--genbench-ids", missing, never)
        self.assertEqual((result.returncode, result.stderr), (1, f"The ids list is not a regular file: {missing}\n"))
        self.assertFalse(never.exists())
        self.assertNotIn("docker", {c["path"].name for c in self.calls()})

    def test_the_default_is_one_docker_run_of_the_pinned_vllm_image_stopped_by_its_name(self):
        install, out = self.make_install(), self.base / "run"
        calls = self.run_ok("--install", install, "--mode", "context", out)
        self.assertEqual(self.shape(calls), launch_shape([self.checked_model()], out, vllm_run(self.model),
                                                         ["--mode", "context", *SERVED]))
        run = self.served(calls)
        stop, = [c["args"] for c in calls if c["path"].name == "docker" and c["args"][0] == "stop"]
        name = run[run.index("--name") + 1]
        self.assertEqual(stop, ["stop", name])  # the exact name, which `run` was given
        self.assertEqual(name.rsplit("-", 1)[0], "halo-vllm-run")  # the run's folder, and its pid
        log = (out / "run.log").read_text().splitlines()
        self.assertEqual(log[:3], [f"Run directory: {out}", f"Installed folder: {install} (offline); score mode: context",
                                   f"Model: {self.model} (vLLM {VLLM_IMAGE}, read-only; bfloat16, auto KV cache, "
                                   f"tool parser qwen3_coder, chat template kwargs {THINKING_OFF})"])
        self.assertIn(f"Container: {name}", log)  # so a run killed hard can be stopped by hand
        self.assertEqual(log[-1], "Run exit status: 0")
        self.assertNotIn("Adapter", "\n".join(log))
        # A container that is not a vLLM, a pull, a published port on any interface, a root user: none of them.
        self.assertEqual(run[run.index("-p") + 1].split(":")[0], "127.0.0.1")
        self.assertEqual(run.count("--pull"), 1)
        self.assertEqual(run[run.index("--pull") + 1], "never")
        self.assertEqual(run[run.index("--user") + 1], f"{os.getuid()}:{os.getgid()}")
        self.assertEqual(run[run.index("--cap-drop") + 1], "ALL")
        self.assertEqual(run[run.index("--security-opt") + 1], "no-new-privileges")
        self.assertEqual([v for v in run if v.endswith(":ro")], [f"{self.model}:/model:ro"])
        self.assertEqual(run[run.index("--default-chat-template-kwargs") + 1], THINKING_OFF)

    def test_a_stop_that_finds_no_container_still_ends_the_docker_run_client_the_launcher_waits_on(self):
        # A TERM that comes before `docker run` has made the container: `docker stop NAME` finds nothing. The client is
        # ended by its own recorded pid as well (it forwards the stop to a container if there is one); a launcher that
        # only stopped by name would wait for it for ever, which the short timeout turns into a failure.
        (self.base / "no-container").touch()
        out = self.base / "run"
        result = self.launch("--install", self.make_install(), "--mode", "context", out, timeout=30)
        self.assertEqual(result.returncode, 0, (result.stderr, (out / "run.log").read_text()))
        stop, = [c["args"] for c in self.calls() if c["path"].name == "docker" and c["args"][0] == "stop"]
        pid = int((self.base / "containers" / stop[1]).read_text())
        with self.assertRaises(ProcessLookupError):  # ended, and waited for
            os.kill(pid, 0)
        self.assertEqual((out / "run.log").read_text().splitlines()[-1], "Run exit status: 0")

    def test_the_model_s_folder_is_the_one_the_container_can_serve_or_the_launch_stops_before_anything_is_made(self):
        install, never = self.make_install(), self.base / "never"
        linked = model_root()
        (linked / MODEL / REVISION / SHARD).unlink()
        (linked / MODEL / REVISION / SHARD).symlink_to(self.model / SHARD)  # a link out of the folder
        colon = scratch() / "a:b"
        shutil.copytree(self.root, colon)
        for what, root, said in (
                ("no root", None, f"Set {token_count.ROOT_VARIABLE}"),
                ("no index", model_root(without=[token_count.FILES[-1]]), f"has no readable {token_count.FILES[-1]}"),
                *((f"no {name}", model_root(without=[name]), f"lacks {name} as a regular file")
                  for name in (*token_count.FILES[:-1], SHARD)),
                ("a template without the switch", model_root(template="{{ messages }}"), "does not read enable_thinking"),
                ("a link", linked, f"lacks {SHARD} as a regular file"),
                ("a colon in the path", colon, "has a : or a , in its path")):
            with self.subTest(what=what):
                before = len(self.calls())
                result = self.launch("--install", install, never, root=root)
                self.assertEqual(result.returncode, 1)
                self.assertIn(said, result.stderr)
                self.assertFalse(never.exists())
                self.assertEqual([c["path"].name for c in self.calls()[before:]], ["python3"])  # the check alone
        result = self.launch("--install", install, self.model / "run")
        self.assertEqual((result.returncode, result.stderr),
                         (1, f"Output folder is inside the model's folder: {self.model}/run\n"))
        self.assertFalse((self.model / "run").exists())

    def test_an_adapter_changes_the_launch_in_its_mount_its_flags_and_its_check_and_no_others(self):
        install, folder = self.make_install(), adapter_folder()
        link = self.base / "link"
        link.symlink_to(folder)
        sampling = ["--temperature", "0.7", "--sample-seed", "3"]
        plain = self.run_ok("--install", install, "--mode", "context", *sampling, self.base / "plain")
        # However it is named, the mount and the score get the resolved folder: docker mounts an absolute path, and a
        # link would put a second name in the rows.
        for n, given in enumerate((folder, link, os.path.relpath(folder))):
            with self.subTest(given=given):
                out = self.base / f"run-{n}"
                calls = self.run_ok("--install", install, "--mode", "context", "--adapter", given, *sampling, out)
                served = ["--adapter", str(folder), "--adapter-check", json.dumps(CHECK), *sampling, *SERVED]
                self.assertEqual(self.shape(calls), launch_shape(
                    [("python3", ["-S", f"{ROOT}/adapter.py", str(given)]), self.checked_model()], out,
                    vllm_run(self.model, folder), ["--mode", "context", *served], check=True))
                # The checks write no bytecode into the source; the rest is two new calls, no new variable in any other.
                self.assertEqual(calls[0]["env"]["PYTHONDONTWRITEBYTECODE"], "1")
                plain_envs = [sorted(c["env"]) for c in plain]
                after = [sorted(c["env"]) for c in calls[1:] if c["args"][1:2] != [f"{ROOT}/adapter.py"]]
                self.assertEqual(after, plain_envs)
                log = (out / "run.log").read_text()
                self.assertIn(f"Adapter: {folder} (LoRA, served as halo-adapter, read-only)\n", log)
                self.assertIn(f"Adapter check: {json.dumps(CHECK)}\n", log)  # what the server measured, in the log

    def test_the_adapter_folder_is_read_never_written_and_the_run_may_not_sit_inside_it(self):
        install, folder = self.make_install(), adapter_folder()
        before = self.tree(folder)
        self.run_ok("--install", install, "--adapter", folder, self.base / "run")
        self.assertEqual(self.tree(folder), before)
        calls = len(self.calls())
        result = self.launch("--install", install, "--adapter", folder, folder / "run")
        self.assertEqual((result.returncode, result.stderr), (1, f"Output folder is inside the adapter folder: {folder}/run\n"))
        self.assertEqual(self.tree(folder), before)
        self.assertEqual([c["path"].name for c in self.calls()[calls:]], ["python3"])  # the folder check alone

    def test_an_adapter_the_server_serves_as_the_base_stops_the_launch_before_any_task_is_scored(self):
        install, out = self.make_install(), self.base / "run"
        (self.base / "same-logprobs").touch()  # the stand-in server answers the adapter's name with the base's log-probabilities
        result = self.launch("--install", install, "--adapter", adapter_folder(), out)
        self.assertEqual(result.returncode, 1, result.stderr)
        log = (out / "run.log").read_text()
        self.assertIn("The adapter does not apply: 4 tokens of the base's reply and of halo-adapter's have the same "
                      "log-probabilities", log)
        self.assertNotIn("Adapter check:", log)
        calls = self.calls()
        self.assertEqual(self.scored(calls), [])  # no task was scored
        self.assertEqual([c["args"][0] for c in calls if c["path"].name == "docker"], ["run", "stop"])  # and the server stopped
        self.assertEqual(log.splitlines()[-1], "Run exit status: 1")
        # The same launch with the server serving the adapter passes.
        (self.base / "same-logprobs").unlink()
        calls = self.run_ok("--install", install, "--adapter", adapter_folder(), self.base / "passes")
        self.assertEqual(len(self.scored(calls)), 1)

    def test_an_adapter_the_server_does_not_list_under_the_base_stops_the_launch_before_any_task_is_scored(self):
        install = self.make_install()
        for name, listed in (("unlisted", "not listed"), ("other-parent", "listed under another model")):
            with self.subTest(listed=listed):
                (self.base / name).touch()
                out = self.base / f"run-{name}"
                before = len(self.calls())
                result = self.launch("--install", install, "--adapter", adapter_folder(), out)
                (self.base / name).unlink()
                self.assertEqual(result.returncode, 1, result.stderr)
                log = (out / "run.log").read_text()
                self.assertIn("The server does not list halo-adapter as an adapter of /model", log)
                self.assertNotIn("The adapter does not apply", log)  # it stopped at the listing, not at the log-probabilities
                calls = self.calls()[before:]
                self.assertEqual(self.scored(calls), [])
                self.assertEqual([c["args"][0] for c in calls if c["path"].name == "docker"], ["run", "stop"])
                self.assertEqual(log.splitlines()[-1], "Run exit status: 1")

    def test_a_reply_the_adapter_check_cannot_read_stops_the_launch_in_one_line_never_a_traceback(self):
        install = self.make_install()
        for n, (how, said) in enumerate((("no-choices", "KeyError: 'choices'"), ("empty-choices", "IndexError"), ("no-logprobs", "KeyError: 'logprobs'"),
                                         ("null-content", "TypeError"), ("string-logprob", "ValueError"),
                                         ("missing-token", "KeyError: 'token'"))):
            with self.subTest(reply=how):
                (self.base / "reply").write_text(how)
                out, before = self.base / f"run-{n}", len(self.calls())
                result = self.launch("--install", install, "--adapter", adapter_folder(), out)
                self.assertEqual(result.returncode, 1, result.stderr)
                log = (out / "run.log").read_text()
                refusal, = [line for line in log.splitlines() if line.startswith("The reply of ")]
                self.assertIn("has no readable log-probabilities for its tokens", refusal)
                self.assertIn(said, refusal)  # what was missing
                self.assertNotIn("Traceback", log)
                calls = self.calls()[before:]
                self.assertEqual(self.scored(calls), [])
                self.assertEqual([c["args"][0] for c in calls if c["path"].name == "docker"], ["run", "stop"])
                self.assertEqual(log.splitlines()[-1], "Run exit status: 1")
        (self.base / "reply").write_text("")  # the same launch with a reply it can read passes
        self.run_ok("--install", install, "--adapter", adapter_folder(), self.base / "passes")

    def test_the_adapter_check_records_each_side_s_token_beside_its_log_probability(self):
        install = self.make_install()
        (self.base / "reply").write_text("other-token")  # the adapter says `x` where the base says `c`
        out = self.base / "run"
        calls = self.run_ok("--install", install, "--adapter", adapter_folder(), out)
        measured = {**CHECK, "adapter_text": "x"}
        self.assertIn(f"Adapter check: {json.dumps(measured)}\n", (out / "run.log").read_text())
        score, = self.scored(calls)
        self.assertEqual(json.loads(score[score.index("--adapter-check") + 1]), measured)

    def test_a_relative_model_root_is_made_absolute_once_for_the_check_the_mount_and_the_scorer(self):
        install, out, elsewhere = self.make_install(), self.base / "run", self.base / "elsewhere"
        elsewhere.mkdir()
        root = os.path.relpath(self.root, elsewhere)  # right from the caller's directory, wrong from the script's
        calls = self.run_ok("--install", install, "--mode", "context", out, root=root, cwd=elsewhere)
        roots = {c["env"].get("HALO_MODEL_ROOT") for c in calls if "HALO_MODEL_ROOT" in c["env"]}
        self.assertEqual(roots, {os.path.realpath(self.root)})  # the check's, the scorer's and every other call's
        self.assertEqual(self.served(calls)[self.served(calls).index("-v") + 1],
                         f"{os.path.realpath(self.model)}:/model:ro")

    def test_a_run_folder_whose_name_docker_refuses_still_gets_a_container_name_it_accepts(self):
        for kind, extra in (("vllm", []), ("llama", ["--gguf", gguf_file()])):
            with self.subTest(server=kind):
                out = self.base / f"odd +@ name {kind}"
                calls = self.run_ok("--install", self.make_install(), *extra, out)
                run, = [c["args"] for c in calls if c["path"].name == "docker" and c["args"][0] == "run"]
                stop, = [c["args"] for c in calls if c["path"].name == "docker" and c["args"][0] == "stop"]
                name = run[run.index("--name") + 1]
                self.assertRegex(name, rf"^halo-{kind}-odd____name_{kind}-\d+$")  # docker's own set: [A-Za-z0-9_.-]
                self.assertEqual(stop, ["stop", name])
                self.assertIn(f"Container: {name}", (out / "run.log").read_text().splitlines())

    def test_an_adapter_the_server_cannot_serve_stops_the_launch_before_anything_is_made(self):
        install, other = self.make_install(), "0" * 40
        empty = scratch() / "empty"
        empty.mkdir()
        not_json, a_list = adapter_folder(), adapter_folder()
        (not_json / "adapter_config.json").write_text("{not json")
        (a_list / "adapter_config.json").write_text("[]")
        unreadable = lambda folder: f"{folder} has no readable adapter_config.json: "  # then the OS's or the parser's words
        not_lora = lambda folder: f"{folder}'s adapter_config.json is not a LoRA (peft_type LORA with a whole-number r)\n"
        trained_on = lambda base: lambda folder: (
            f"{folder} was trained on {base!r}, not on the served revision {REVISION}\n")
        too_big = lambda rank: lambda folder: f"{folder}'s LoRA rank {rank} is above the 64 the server is started with\n"
        no_weights = lambda folder: f"{folder} has no adapter_model.safetensors\n"
        odd_path = lambda folder: f"{folder} has a : or a , in its path, which docker's mount cannot take\n"
        cases = [
            ("no config", empty, unreadable), ("a folder that is not there", self.base / "no-such-adapter", unreadable),
            ("a config that is not JSON", not_json, unreadable), ("a config that is a list", a_list, not_lora),
            ("another kind of adapter", adapter_folder(peft_type="PREFIX_TUNING"), not_lora),
            ("no peft_type", adapter_folder(peft_type=GONE), not_lora),
            ("no rank", adapter_folder(r=GONE), not_lora),
            ("a rank that is a string", adapter_folder(r="64"), not_lora),
            ("a rank that is true", adapter_folder(r=True), not_lora),
            ("a rank of 0", adapter_folder(r=0), not_lora),
            ("another revision", adapter_folder(base_model_name_or_path=f"/hub/snapshots/{other}"),
             trained_on(f"/hub/snapshots/{other}")),
            ("a hub id, no revision", adapter_folder(base_model_name_or_path=MODEL), trained_on(MODEL)),
            ("no base", adapter_folder(base_model_name_or_path=GONE), trained_on(None)),
            ("the revision inside the path", adapter_folder(base_model_name_or_path=f"/hub/{REVISION}/snapshot"),
             trained_on(f"/hub/{REVISION}/snapshot")),
            ("the revision with a character more", adapter_folder(base_model_name_or_path=f"/hub/snapshots/{REVISION}0"),
             trained_on(f"/hub/snapshots/{REVISION}0")),
            ("rank 65", adapter_folder(r=65), too_big(65)), ("rank 128", adapter_folder(r=128), too_big(128)),
            ("no weights", adapter_folder(weights=None), no_weights),
            ("a : in the path", adapter_folder("a:b"), odd_path), ("a , in the path", adapter_folder("a,b"), odd_path),
        ]
        for n, (what, folder, said) in enumerate(cases):
            with self.subTest(what=what):
                out, before = self.base / f"never-{n}", len(self.calls())
                result = self.launch("--install", install, "--adapter", folder, out)
                self.assertEqual(result.returncode, 1, result.stderr)
                if said is unreadable:
                    self.assertTrue(result.stderr.startswith(said(folder)), result.stderr)
                else:
                    self.assertEqual(result.stderr, said(folder))
                self.assertFalse(out.exists())
                # Only the check itself ran: no card, no install, no server.
                self.assertEqual([c["path"].name for c in self.calls()[before:]], ["python3"])
        # The edges: a rank of 64, and a = in the path (the container's own path is /adapter), are served.
        self.run_ok("--install", install, "--adapter", adapter_folder(r=64), self.base / "edge")
        self.run_ok("--install", install, "--adapter", adapter_folder("a=b"), self.base / "equals")
        for args in (["--adapter"], ["--adapter", ""]):  # no value
            with self.subTest(args=args):
                before = len(self.calls())
                result = self.launch("--install", install, *args)
                self.assertEqual(result.returncode, 2)
                self.assertIn("Usage:", result.stderr)
                self.assertEqual(len(self.calls()), before)

    def test_the_script_s_adapter_name_and_rank_are_adapter_py_s(self):
        script = (ROOT / "run-base-5090.sh").read_text()
        self.assertIn(f"ADAPTER_NAME={adapter.NAME}\n", script)
        self.assertEqual(vllm_settings.MAX_RANK, adapter.MAX_RANK)
        # The ranks v0.35.0's `--max-lora-rank` takes (read from its source in the pinned image); any other is refused at start.
        self.assertIn(adapter.MAX_RANK, (1, 8, 16, 32, 64, 128, 256, 320, 512))

    def test_the_script_s_vllm_release_is_the_one_a_server_at_a_url_must_report(self):
        script = (ROOT / "run-base-5090.sh").read_text()
        self.assertIn(f"The default is vLLM v{local_model.VLLM_VERSION} (", script)  # the release of the image pinned by digest
        self.assertEqual(local_model.KEY, "HF_TOKEN")
        # The value is expanded nowhere: the one `${!KEY` asks whether the variable KEY names (HF_TOKEN, or a provider's --key) is
        # set (and a trace shows `set`, not the value), and the one function that passes it, to three calls, lets it through by name.
        self.assertEqual((script.count("${!KEY"), script.count("${!KEY:+set}"), script.count("${!"), script.count("${HF_TOKEN"),
                          script.count("$HF_TOKEN"), script.count("run_keyed ")), (1, 1, 1, 0, 0, 3))

    def gguf_launch(self, model, *args, out=None):
        out = self.base / "run" if out is None else out
        return out, self.run_ok("--install", self.make_install(), "--mode", "context", "--gguf", model, *args, out)

    def test_a_gguf_replaces_the_server_with_one_docker_run_and_stops_it_by_its_name(self):
        model = gguf_file()
        out, calls = self.gguf_launch(model, "--n-cpu-moe", "12", "--sample-seed", "3", "--only", "kv_store:3000")
        self.assertEqual([c["path"].name for c in calls if c["path"].name in ("vllm", "uv")], [])
        stop, = [c["args"] for c in calls if c["path"].name == "docker" and c["args"][0] == "stop"]
        run = self.served(calls)
        self.assertEqual(stop, ["stop", run[run.index("--name") + 1]])  # the exact name, which `run` was given
        self.assertEqual(self.shape(calls), launch_shape(
            [("python3", ["-S", f"{ROOT}/gguf_files.py", str(model)])],  # the model is checked before anything is made
            out, docker_run(model, "--n-cpu-moe", "12", seed="3"),
            ["--mode", "context", "--sample-seed", "3", "--gguf", str(model), "--llama-image", LLAMA_IMAGE,
             "--n-cpu-moe", "12", "--kv-type", "f16", "--only", "kv_store:3000"],
            after_verify=[("python3", ["-S", "-c", SPLIT_CHECK, "kv_store:3000"])]))
        self.assertEqual(run[run.index("--name") + 1].rsplit("-", 1)[0], "halo-llama-run")  # the run's folder, and its pid
        log = (out / "run.log").read_text().splitlines()
        self.assertIn(f"Container: {run[run.index('--name') + 1]}", log)  # so a run killed hard can be stopped by hand
        self.assertEqual(log[2], f"Model: {model} (llama.cpp {LLAMA_IMAGE}, read-only; 12 layers' experts on the CPU, f16 KV cache)")
        self.assertEqual(log[-1], "Run exit status: 0")

    def test_without_n_cpu_moe_the_flag_is_left_out_and_the_rows_record_none_of_them_kept_on_the_cpu(self):
        model = gguf_file()
        out, calls = self.gguf_launch(model)
        self.assertNotIn("--n-cpu-moe", self.served(calls))
        score, = self.scored(calls)
        self.assertEqual(score[score.index("--n-cpu-moe"):][:2], ["--n-cpu-moe", "0"])
        self.assertNotIn("--only", score)

    def test_every_process_the_gguf_launch_starts_gets_the_empty_environment_and_the_run_s_own_home(self):
        out, calls = self.gguf_launch(gguf_file())
        for call in (c for c in calls if c["path"].name in ("docker", "python", "nvidia-smi")):
            with self.subTest(call=call["path"].name, args=call["args"][:2]):
                self.assertEqual((call["env"]["HOME"], call["env"]["PYTHONDONTWRITEBYTECODE"], call["env"]["HF_HUB_OFFLINE"]),
                                 (f"{out}/home", "1", "1"))
        self.assertEqual({c["path"].name for c in calls}, {"nvidia-smi", "python3", "python", "docker"})
        self.assertFalse([c for c in calls if token_count.ROOT_VARIABLE in c["env"]])  # no model root: the GGUF is the model

    def test_the_names_of_the_containers_are_unique_to_a_run(self):
        names = set()
        for n in range(2):
            _, calls = self.gguf_launch(gguf_file(), out=self.base / f"run-{n}")
            names.add(self.served(calls)[self.served(calls).index("--name") + 1])
        for n in range(2):
            calls = self.run_ok("--install", self.make_install(), self.base / f"vllm-{n}")
            names.add(self.served(calls)[self.served(calls).index("--name") + 1])
        self.assertEqual(len(names), 4)

    def lora_source(self):
        """A copy of the code with the converter fetched: a stand-in for llama.cpp's convert_lora_to_gguf.py, pinned in the
        copy's converter.json. The install's python, which runs it, writes the file `converted.gguf` (if there is one) where
        it is told to, and stops (exit 1) if there is none; asked to fuse it, it fuses nothing."""
        source = scratch() / "source"
        shutil.copytree(ROOT, source, ignore=shutil.ignore_patterns(".git", "__pycache__", fetch_converter.FOLDER))
        (source / fetch_converter.FOLDER).mkdir()
        (source / fetch_converter.FOLDER / "convert_lora_to_gguf.py").write_text("stand-in\n")
        pin = json.loads((source / "converter.json").read_text())
        (source / "converter.json").write_text(json.dumps(
            {**pin, "files": {"convert_lora_to_gguf.py": hashlib.sha256(b"stand-in\n").hexdigest()}}))
        self.stand_in("python", f'[ "$2" = --fuse ] && {{ echo "{{}}"; exit 0; }}; '
                                f'for a in "$@"; do [ "$prev" = --outfile ] && {{ cp {self.base}/converted.gguf "$a" || exit 1; }}; '
                                f'prev=$a; done; exit 0')
        return source

    def test_a_gguf_with_an_adapter_converts_it_mounts_it_loads_it_with_lora_checks_it_and_scores_it(self):
        source, model = self.lora_source(), gguf_file(tensors=BASE_TENSORS)
        install, folder = self.make_install(), adapter_folder(weights=peft_weights(TARGETS), **TRAINED_ON)
        converted = gguf_file(self.base, "converted.gguf", tensors=lora_tensors())
        before, out = self.tree(folder), self.base / "run"
        calls = self.run_ok("--install", install, "--mode", "context", "--gguf", model, "--adapter", folder, out, source=source)
        lora, python = out / "adapter" / adapter.LORA, f"{install}/tools/vllm/bin/python"
        run = docker_run(model, "--lora", f"/lora/{adapter.LORA}")  # the base's server as without one, and the LoRA
        run[run.index(LLAMA_IMAGE):run.index(LLAMA_IMAGE)] = ["-v", f"{out}/adapter:/lora:ro"]
        self.assertEqual(self.shape(calls), launch_shape(
            [("python3", ["-S", f"{source}/adapter.py", str(folder), "llama.cpp"]),
             ("python3", ["-S", f"{source}/gguf_files.py", str(model)])], out, run,
            ["--mode", "context", "--adapter", str(folder), "--adapter-check", json.dumps(CHECK), "--adapter-gguf", str(lora),
             "--gguf", str(model), "--llama-image", LLAMA_IMAGE, "--n-cpu-moe", "0", "--kv-type", "f16"], check=True,
            convert=[("python3", ["-S", f"{source}/adapter.py", "--convert", python, str(folder), str(model), f"{out}/adapter"]),
                     ("python", [f"{source}/.converter/convert_lora_to_gguf.py", "--base", f"{out}/adapter/base",
                                 "--outfile", str(lora), str(folder)]),
                     ("python", [f"{source}/adapter.py", "--fuse", str(lora), str(model), f"{out}/adapter/base"])], root=source))
        # The converter runs offline in the run's own home, over a copy of the base's config.json alone; the adapter is read only.
        converter, = [c for c in calls if c["args"][:1] == [f"{source}/.converter/convert_lora_to_gguf.py"]]
        self.assertEqual((converter["env"]["HF_HUB_OFFLINE"], converter["env"]["HOME"], converter["env"]["HALO_MODEL_ROOT"]),
                         ("1", f"{out}/home", os.path.realpath(self.root)))
        self.assertEqual(os.listdir(out / "adapter" / "base"), ["config.json"])
        self.assertEqual((lora.read_bytes(), self.tree(folder)), (converted.read_bytes(), before))
        log = (out / "run.log").read_text()
        self.assertIn(f"Adapter: {folder} (LoRA, converted to {lora}, which llama-server loads with --lora, read-only)\n", log)
        self.assertIn("Adapter conversion: " + json.dumps({"base": f"{os.path.realpath(self.model)}", "targets": 3, "tensors": 6,
                                                           "placed": 3, "fused": 0, "base_tensors": 4}) + "\n", log)
        self.assertIn(f"Adapter check: {json.dumps(CHECK)}\n", log)
        # A server whose replies the LoRA does not change stops the launch before any task, and the server is stopped.
        (self.base / "same-logprobs").touch()
        result = self.launch("--install", install, "--gguf", model, "--adapter", folder, self.base / "same", source=source)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("The adapter does not apply: 4 tokens", (self.base / "same" / "run.log").read_text())
        calls = self.calls()[self.seen:]
        self.assertEqual((self.scored(calls), [c["args"][0] for c in calls if c["path"].name == "docker"]), ([], ["run", "stop"]))

    def test_a_gguf_lora_that_is_not_made_by_the_pinned_converter_or_would_be_served_in_part_stops_before_the_server(self):
        source, model = self.lora_source(), gguf_file(tensors=BASE_TENSORS)
        install, folder = self.make_install(), adapter_folder(weights=peft_weights(TARGETS), **TRAINED_ON)
        converter = source / fetch_converter.FOLDER / "convert_lora_to_gguf.py"
        down = "base_model.model.model.layers.1.mlp.down_proj"
        dropped = lora_tensors({name: shape for name, shape in PLACED.items() if name != "blk.1.ffn_down.weight"})
        for n, (what, change, said, converted) in enumerate((
                ("the converter stops", lambda: None, "llama.cpp's converter stopped; its reason is above", True),
                ("a target dropped", lambda: gguf_file(self.base, "converted.gguf", tensors=dropped),
                 "1 of the adapter's targets did not land on the base, so it would be served in part: "
                 f"layer 1, 128→64: 1 target(s) (['{down}']), 0 converted pair(s)", True),
                ("another converter", lambda: converter.write_text("changed\n"),
                 f"Checksum mismatch: {fetch_converter.FOLDER}/convert_lora_to_gguf.py is not the pinned converter's; "
                 "left untouched", False))):
            with self.subTest(what=what):
                change()
                out, before = self.base / f"never-{n}", len(self.calls())
                result = self.launch("--install", install, "--gguf", model, "--adapter", folder, out, source=source)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(said + "\n", (out / "run.log").read_text())
                calls = self.calls()[before:]
                ran = [c for c in calls if c["args"][:1] == [str(converter)]]
                self.assertEqual((len(ran), [c for c in calls if c["path"].name == "docker"]), (int(converted), []))

    def test_an_adapter_llama_cpp_cannot_be_given_stops_the_gguf_launch_before_anything_is_made(self):
        install, model, other = self.make_install(), gguf_file(), "1" * 40
        folder = adapter_folder(**TRAINED_ON)
        cases = [("no config of its base", adapter_folder(base_model_name_or_path=MODEL, revision=other), "own", "never",
                  f"{os.path.realpath(self.root)}/{MODEL}/{other} has no config.json: llama.cpp's converter reads the shape "
                  "of the adapter's base from it"),
                 ("no model root", folder, None, "never", f"Set HALO_MODEL_ROOT to the folder that holds {MODEL}/{REVISION}/, "
                                                          "the base's config"),
                 ("rsLoRA", adapter_folder(use_rslora=True, **TRAINED_ON), "own", "never", "is scaled by rsLoRA or a "
                                                                                           "per-module alpha, which llama.cpp's alpha / r is not"),
                 ("a run folder docker cannot mount", folder, "own", "a,b", "Output folder has a : or a , in its path, which "
                                                                            "docker's mount of the GGUF LoRA cannot take")]
        for what, given, root, name, said in cases:
            with self.subTest(what=what):
                out, before = self.base / name, len(self.calls())
                result = self.launch("--install", install, "--gguf", model, "--adapter", given, out, root=root)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(said, result.stderr)
                self.assertFalse(out.exists())
                self.assertEqual([c["path"].name for c in self.calls()[before:]], ["python3"])  # the adapter's check alone

    def test_an_n_cpu_moe_without_a_gguf_or_a_bad_value_is_a_usage_error(self):
        install, model, never = self.make_install(), gguf_file(), self.base / "never"
        before = len(self.calls())
        for args in (["--n-cpu-moe", "3"], ["--gguf", ""], ["--gguf", model, "--n-cpu-moe"],
                     *(["--gguf", model, "--n-cpu-moe", v] for v in ("", "-1", "x", "01", "1.5", "1000", "3 ")),
                     ["--split"], *(["--split", v] for v in ("", "release", "held-out", "Held_out", "held_out ")),
                     ["--only"], *(["--only", v] for v in ("", "kv_store", "kv_store:", ":3000", "KV:3000", "kv_store:3000x",
                                                           "kv_store:" + "1" * 19))):
            with self.subTest(args=args):
                result = self.launch("--install", install, *args, never)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(never.exists())
        for flag in ("--gguf", "--n-cpu-moe", "--split", "--only"):  # a flag with no value
            self.assertEqual(self.launch("--install", install, "--gguf", model, flag).returncode, 2)
        self.assertEqual(len(self.calls()), before)  # nothing ran, not even a check
        # An n-cpu-moe of 0 is a value, and the edge of three digits is served.
        self.gguf_launch(model, "--n-cpu-moe", "0", out=self.base / "zero")
        self.gguf_launch(model, "--n-cpu-moe", "999", out=self.base / "wide")

    def test_a_model_the_container_cannot_load_stops_the_launch_before_anything_is_made(self):
        install, never = self.make_install(), self.base / "never"
        folder = scratch()
        (folder / "link.gguf").symlink_to(gguf_file())
        shards = [gguf_file(folder, f"m-0000{n}-of-00003.gguf") for n in (1, 3)]
        colon = gguf_file(scratch() / "a:b")
        inside = gguf_file()
        for what, model, said in (
                ("no such file", self.base / "gone.gguf", "is not a file"),
                ("a template without the switch", gguf_file(tokenizer_chat_template="{{ messages }}"), "does not read enable_thinking"),
                ("no template", gguf_file(tokenizer_chat_template=GONE), "does not read enable_thinking"),
                ("not a GGUF", scratch() / "x.gguf", "is not a GGUF file"),
                ("a later shard", shards[1], "is not the first shard; name the file ending -00001-of-00003.gguf"),
                ("a shard missing", shards[0], "00002-of-00003.gguf is not a regular file in the model's folder"),
                ("a link", folder / "link.gguf", "is not a regular file in the model's folder"),
                ("a colon in the folder", colon, "has a : or a , in its path")):
            if what == "not a GGUF":
                model.write_bytes(b"GGUF? no")
            with self.subTest(what=what):
                result = self.launch("--install", install, "--gguf", model, never)
                self.assertEqual(result.returncode, 1)
                self.assertIn(said, result.stderr)
                self.assertFalse(never.exists())
        result = self.launch("--install", install, "--gguf", inside, inside.parent / "run")
        self.assertEqual((result.returncode, result.stderr),
                         (1, f"Output folder is inside the model's folder: {inside.parent}/run\n"))
        self.assertFalse((inside.parent / "run").exists())
        self.assertEqual({c["path"].name for c in self.calls()}, {"python3"})  # the checks alone: no card, no server

    def test_the_model_s_folder_is_read_never_written(self):
        model = gguf_file()
        before = self.tree(model.parent)
        self.gguf_launch(model)
        self.assertEqual(self.tree(model.parent), before)

    def test_an_only_that_is_not_a_development_task_stops_the_launch_before_the_server_starts(self):
        install, out = self.make_install(), self.base / "run"
        for args in ((), ("--gguf", gguf_file())):
            for only in ("kv_store:1000", "log_triage:3000"):
                with self.subTest(args=args, only=only):
                    result = self.launch("--install", install, *args, "--only", only, self.base / f"{only}-{len(args)}")
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(f"{only} is not a development task", (self.base / f"{only}-{len(args)}/run.log").read_text())
        self.assertNotIn("docker", {c["path"].name for c in self.calls()})  # no server of either kind
        # A development task passes, and reaches the score as given.
        calls = self.run_ok("--install", install, "--only", "needle_retention:3022", out)
        self.assertEqual(self.scored(calls), [["score.py", "--mode", "baseline", *SERVED, "--only", "needle_retention:3022",
                                               "--out", f"{out}/score"]])

    def test_a_split_reaches_the_score_and_the_log_and_the_only_is_checked_against_it(self):
        install, out = self.make_install(), self.base / "run"
        for split, only in (("held_out", "sudoku_sketchpad:2000"), ("development", "kv_store:3000")):
            with self.subTest(split=split):
                out = self.base / f"run-{split}"
                calls = self.run_ok("--install", install, "--mode", "context", "--split", split, "--only", only, out)
                self.assertEqual(self.shape(calls), launch_shape(
                    [self.checked_model()], out, vllm_run(self.model),
                    ["--mode", "context", *SERVED, "--split", split, "--only", only],
                    after_verify=[("python3", ["-S", "-c", SPLIT_CHECK, only, split])]))  # after the sources are verified
                self.assertEqual((out / "run.log").read_text().splitlines()[2],
                                 f"Split: {split} (held_out is scored for evaluation only, never trained on)")
        # A held-out run of all four seeds, with an adapter and sampling: only --split is new on the score's line.
        out = self.base / "all"
        calls = self.run_ok("--install", install, "--split", "held_out", "--adapter", adapter_folder(), "--temperature", "0.7", out)
        score, = self.scored(calls)
        self.assertEqual(score[:1] + score[score.index("--split"):], ["score.py", "--split", "held_out", "--out", f"{out}/score"])
        # Without --split the score is asked for the development tasks as before: no --split on its line, no line in the log.
        out = self.base / "plain"
        calls = self.run_ok("--install", install, "--only", "kv_store:3000", out)
        self.assertEqual(self.scored(calls), [["score.py", "--mode", "baseline", *SERVED, "--only", "kv_store:3000",
                                               "--out", f"{out}/score"]])
        self.assertNotIn("Split:", (out / "run.log").read_text())

    def test_an_only_outside_the_split_stops_the_launch_before_the_server_starts_whichever_split_it_is(self):
        install = self.make_install()
        for n, (split, only, said) in enumerate((
                ((), "sudoku_sketchpad:2000", "is not a development task"),  # held-out needs --split held_out
                (("--split", "development"), "sudoku_sketchpad:2000", "is not a development task"),
                (("--split", "held_out"), "kv_store:3000", "is not a held-out task"),
                (("--split", "held_out"), "kv_store:2000", "is not a held-out task"),
                (("--split", "held_out"), "sudoku_sketchpad:2004", "is not a held-out task"),
                (("--split", "held_out"), "sudoku_sketchpad:42", "is not a held-out task"))):
            for gguf in ((), ("--gguf", gguf_file())):
                with self.subTest(split=split, only=only, gguf=bool(gguf)):
                    out = self.base / f"refused-{n}-{len(gguf)}"
                    result = self.launch("--install", install, *split, *gguf, "--only", only, out)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(f"{only} {said}", (out / "run.log").read_text())
        self.assertNotIn("docker", {c["path"].name for c in self.calls()})  # no server of either kind
        # With --gguf the split goes through to the score the same way, after the server's own flags.
        model = gguf_file()
        out, calls = self.gguf_launch(model, "--split", "held_out", "--only", "sudoku_sketchpad:2003", out=self.base / "g")
        score, = self.scored(calls)
        self.assertEqual(score[score.index("--kv-type"):], ["--kv-type", "f16", "--split", "held_out", "--only",
                                                             "sudoku_sketchpad:2003", "--out", f"{out}/score"])


    # --url: a vLLM server that is already up, reached over https. The stand-in server (SERVER) is started by hand at a port of
    # its own, and a stand-in python3 makes `https://127.0.0.1:PORT` connect as plain HTTP to it (SHIM): the one change, so the
    # readiness wait, the adapter check and the score run the code that takes https, with the key in their environment.

    def url_up(self, *flags, want=SENTINEL, window=32768):
        """The stand-in server at a port of its own, with `window`, that wants `want` as a bearer, and the https URL of it."""
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        (self.base / "bearer").write_text(want)
        server = subprocess.Popen([sys.executable, str(self.stand / "server.py"), f"127.0.0.1:{port}",
                                   str(self.base / "same-logprobs"), "--max-model-len", str(window), *flags])
        self.addCleanup(server.wait, 5)
        self.addCleanup(server.terminate)  # the process this test started, by its handle
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                time.sleep(0.05)
        (self.stand / "shim.py").write_text(SHIM)
        python = shlex.quote(sys.executable)
        self.stand_in("python3", f'exec {python} -S {self.stand}/shim.py "$@"')
        return f"https://127.0.0.1:{port}"

    def url_shape(self, first, out, url, score, after_verify=(), check=False):
        """`launch_shape` of a launch at `url`: no card, no lock, no server, the wait and the score asked at the URL."""
        return [*first, ("python3", ["-S", "fetch_contextbench.py", "--verify-only"]), *after_verify, ("python", ["-"]),
                ("python3", ["-S", "-c", "from halo import WINDOW; print(WINDOW)"]), ("python3", ["-S", "-", url]),
                *([("python3", ["-S", f"{ROOT}/adapter.py", "--check", url])] if check else []),
                ("python", ["score.py", *score, "--out", f"{out}/score"])]

    def keyed(self, calls, url):
        """The calls that were given HF_TOKEN: the readiness wait, the adapter check and the score, by what each is."""
        return [("wait" if c["args"][:2] == ["-S", "-"] and c["args"][2:] == [url] else
                 "adapter check" if c["args"][2:3] == ["--check"] else "score" if "score.py" in c["args"] else c["args"])
                for c in calls if "HF_TOKEN" in c["env"]]

    def nowhere(self, result, calls, out):
        """The key is in no call's arguments (`env`'s included: every `env` the launcher started logged its own), in nothing the
        launcher printed and in no file of the run's folder."""
        self.assertFalse([c["args"] for c in calls if any(SENTINEL in word for word in c["args"])])
        envs = (self.base / "env-argv.log").read_text().splitlines()
        self.assertTrue([line for line in envs if line.startswith("ENVARGV -i ")])  # the `env -i` of the clean calls went through it
        self.assertEqual([line.replace(SENTINEL, "<KEY>")[:120] for line in envs if SENTINEL in line], [])
        self.assertNotIn(SENTINEL, result.stdout + result.stderr)
        files = [p for p in out.rglob("*") if p.is_file()]
        self.assertTrue(files)
        self.assertEqual([str(p) for p in files if SENTINEL.encode() in p.read_bytes() or SENTINEL in p.name], [])

    def test_a_url_run_starts_no_server_reads_no_card_and_holds_no_lock_and_scores_with_the_endpoint(self):
        url, out = self.url_up(), self.base / "run"
        install = self.make_install()
        with open(self.base / "lock", "w") as held:  # The card is busy: a run at a URL does not need it.
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = self.launch("--install", install, "--url", url, out, occupied=True, environment={"HF_TOKEN": SENTINEL})
        self.assertEqual(result.returncode, 0, (result.stderr, (out / "run.log").read_text()))
        calls = self.calls()
        self.assertEqual({c["path"].name for c in calls}, {"python3", "python"})  # no nvidia-smi, no docker
        self.assertEqual(self.shape(calls), self.url_shape([self.checked_model()], out, url, ["--mode", "baseline", "--endpoint", url]))
        self.assertEqual(self.scored(calls), [["score.py", "--mode", "baseline", "--endpoint", url, "--out", f"{out}/score"]])
        log = (out / "run.log").read_text().splitlines()
        self.assertEqual(log[:3], [f"Run directory: {out}", f"Installed folder: {install} (offline); score mode: baseline",
                                   f"Server: {url} (vLLM, already up and not started here: its image, dtype, KV cache and tool "
                                   f"parser are not read). Tokenizer and chat template: {self.model} (read-only)"])
        self.assertEqual(log[-1], "Run exit status: 0")
        self.assertEqual([n for n in ("gpu-before.xml", "gpu-launch.xml", "server.log") if (out / n).exists()], [])
        self.assertFalse([line for line in log if line.startswith(("Model:", "Server PID", "Container"))])
        # The wait asked /health with the key, and so was every request the stand-in saw.
        self.assertEqual(set((self.base / "seen").read_text().splitlines()), {f"Bearer {SENTINEL}"})
        self.assertEqual(self.keyed(calls, url), ["wait", "score"])

    def test_the_key_goes_to_the_wait_the_adapter_check_and_the_score_and_to_no_other_call_never_as_an_argument_or_in_a_file(self):
        url, out = self.url_up("--lora-modules", "halo-adapter=/x"), self.base / "run"
        install, folder, wording = self.make_install(), adapter_folder(), self.wording_file()
        result = self.launch("--install", install, "--url", url, "--mode", "context", "--wording", wording, "--adapter", folder,
                             "--split", "held_out", "--only", "sudoku_sketchpad:2000", "--temperature", "0.7", "--sample-seed", "3",
                             out, environment={"HF_TOKEN": SENTINEL})
        self.assertEqual(result.returncode, 0, (result.stderr, (out / "run.log").read_text()))
        calls = self.calls()
        self.assertEqual(self.keyed(calls, url), ["wait", "adapter check", "score"])
        for call in calls:
            if "HF_TOKEN" in call["env"]:
                self.assertEqual(call["env"]["HF_TOKEN"], SENTINEL)  # that one name, and the value as it was given
                self.assertEqual(call["env"]["HOME"], f"{out}/home")  # in the same clean environment as every call
        self.assertEqual(self.shape(calls), self.url_shape(
            [("python3", ["-S", f"{ROOT}/adapter.py", str(folder)]), self.checked_model()], out, url,
            ["--mode", "context", "--wording", f"{out}/wording.json", "--adapter", str(folder), "--adapter-check", json.dumps(CHECK),
             "--temperature", "0.7", "--sample-seed", "3", "--endpoint", url, "--split", "held_out", "--only", "sudoku_sketchpad:2000"],
            after_verify=[("python3", ["-S", "-c", WORDING_CHECK, f"{out}/wording.json"]),
                          ("python3", ["-S", "-c", SPLIT_CHECK, "sudoku_sketchpad:2000", "held_out"])], check=True))
        self.assertEqual(set((self.base / "seen").read_text().splitlines()), {f"Bearer {SENTINEL}"})
        self.assertGreaterEqual(len((self.base / "seen").read_text().splitlines()), 4)  # the wait, the listing, two replies
        self.nowhere(result, calls, out)

    def test_a_keyed_call_gets_the_clean_environment_and_the_key_and_nothing_else_the_launcher_inherited(self):
        url, out = self.url_up(), self.base / "run"
        # A variable, and a function the launcher's environment exports (bash imports it, and passes it on, as it does a variable).
        result = self.launch("--install", self.make_install(), "--url", url, out,
                             environment={"HF_TOKEN": SENTINEL, "UNRELATED": "inherited", "BASH_FUNC_leaked%%": "() { :; }"})
        self.assertEqual(result.returncode, 0, (result.stderr, (out / "run.log").read_text()))
        calls = self.calls()
        cleaned = [c for c in calls if "HOME" in c["env"]]  # every call but the check of the model, which has an environment of its own
        self.assertEqual(self.keyed(cleaned, url), ["wait", "score"])
        self.assertGreater(len(cleaned), 4)
        # Each has the same names and values as a call with no key: HF_TOKEN is the only difference.
        self.assertEqual(len({tuple(sorted((k, v) for k, v in c["env"].items() if k not in ("HF_TOKEN", "_"))) for c in cleaned}), 1)
        self.assertNotIn("UNRELATED", self.log.read_text())
        self.assertNotIn("leaked", self.log.read_text())

    def test_a_trace_of_the_launcher_does_not_show_the_key_and_an_inherited_name_it_cannot_unset_does_not_stop_the_calls(self):
        # With SHELLOPTS in its environment bash makes it readonly, so `unset` of it fails: the launcher goes on, and every
        # command it runs is printed to its stderr.
        url, out = self.url_up(), self.base / "run"
        result = self.launch("--install", self.make_install(), "--url", url, out, environment={"HF_TOKEN": SENTINEL, "SHELLOPTS": "xtrace"})
        self.assertEqual(result.returncode, 0, (result.stderr, (out / "run.log").read_text()))
        self.assertIn("run_keyed python3 -S - " + url, (out / "run.log").read_text())  # the trace is there
        calls = self.calls()
        self.assertEqual(self.keyed(calls, url), ["wait", "score"])
        self.nowhere(result, calls, out)

    def test_a_key_that_is_not_visible_ascii_is_refused_before_any_request_and_never_printed(self):
        url, install = self.url_up(), self.make_install()
        for n, key in enumerate((SENTINEL + "\r\n", SENTINEL + "\n", SENTINEL + " x", SENTINEL + "\u00e9")):
            out = self.base / f"run-{n}"
            with self.subTest(key=key):
                result = self.launch("--install", install, "--url", url, out, environment={"HF_TOKEN": key})
                log = (out / "run.log").read_text()
                self.assertEqual(result.returncode, 1, (result.stderr, log))
                self.assertIn("A server at an https URL is asked with HF_TOKEN, which is not set or is not made of visible ASCII", log)
                self.assertFalse((self.base / "seen").exists())  # the server was asked nothing
                self.assertEqual(self.scored(self.calls()), [])
                self.nowhere(result, self.calls(), out)

    def test_without_a_url_a_key_in_the_launcher_s_environment_reaches_no_call_and_no_file(self):
        install, out = self.make_install(), self.base / "run"
        result = self.launch("--install", install, "--adapter", adapter_folder(), out, environment={"HF_TOKEN": SENTINEL})
        self.assertEqual(result.returncode, 0, (result.stderr, (out / "run.log").read_text()))
        calls = self.calls()
        self.assertEqual(self.keyed(calls, "unused"), [])
        self.assertEqual({c["path"].name for c in calls}, {"nvidia-smi", "python3", "python", "docker"})
        self.nowhere(result, calls, out)
        gguf = self.base / "gguf-run"
        result = self.launch("--install", install, "--gguf", gguf_file(), gguf, environment={"HF_TOKEN": SENTINEL})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.keyed(self.calls(), "unused"), [])
        self.nowhere(result, self.calls(), gguf)

    def test_a_url_that_is_not_plain_https_a_gguf_beside_it_or_no_key_stops_the_launch_before_anything_is_made(self):
        install, never = self.make_install(), self.base / "never"
        key = {"HF_TOKEN": SENTINEL}
        asked = "--url is https://HOST[:PORT], with no user, password, path, query or fragment\n"
        for url in ("http://host.example", "http://127.0.0.1:8000", "https://host.example/", "https://host.example/v1",
                    "https://user:secret-pw@host.example", "https://secret-user@host.example", "https://host.example?x=1",
                    "https://host.example#x", "https://host.example:", "https://host.example:123456", "https://host.example:80:80",
                    "https://", "https:///host.example", "https://[::1]:8000", "https://host example", "HTTPS://host.example",
                    "host.example", "ftp://host.example", " https://host.example", "https://host.example "):
            with self.subTest(url=url):
                result = self.launch("--install", install, "--url", url, never, environment=key)
                self.assertEqual((result.returncode, result.stderr), (2, asked))  # and the message never says the URL
                self.assertFalse(never.exists())
        gguf = "--url is a vLLM server already up; it cannot go with --gguf or --n-cpu-moe (which needs it)\n"
        for args in (["--gguf", gguf_file()], ["--gguf", gguf_file(), "--n-cpu-moe", "3"]):
            with self.subTest(args=args):
                result = self.launch("--install", install, "--url", "https://host.example", *args, never, environment=key)
                self.assertEqual((result.returncode, result.stderr), (2, gguf))
                self.assertFalse(never.exists())
        result = self.launch("--install", install, "--url", "https://host.example", "--n-cpu-moe", "3", never, environment=key)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Usage:", result.stderr)
        for args in (["--url"], ["--url", ""]):  # no value
            result = self.launch("--install", install, *args, environment=key)
            self.assertEqual(result.returncode, 2)
            self.assertIn("Usage:", result.stderr)
        for environment in ({}, {"HF_TOKEN": ""}):
            with self.subTest(key=environment):
                result = self.launch("--install", install, "--url", "https://host.example", never, environment=environment)
                self.assertEqual((result.returncode, result.stderr),
                                 (1, "--url needs HF_TOKEN set for this one command\n"))
                self.assertFalse(never.exists())
        self.assertEqual(self.calls(), [])  # not even a check ran
        # The same URL, with a port and the key, passes the arguments (the wait finds nothing there, for the test's own server is
        # not): the launch is made, and it was the launcher's check of the arguments that let it by.
        url = self.url_up()
        self.run_ok("--install", install, "--url", url, "--only", "needle_retention:3022", self.base / "passes", environment=key)

    def test_a_server_that_refuses_the_key_ends_the_wait_at_once_with_one_line_that_says_neither_key(self):
        url, out = self.url_up(want="another-key"), self.base / "run"
        result = self.launch("--install", self.make_install(), "--url", url, out, environment={"HF_TOKEN": SENTINEL}, timeout=30)
        self.assertEqual(result.returncode, 1, (result.stderr, (out / "run.log").read_text()))
        log = (out / "run.log").read_text()
        self.assertIn("The server refused the key (HTTP 401); no retry\n", log)
        self.assertEqual(log.splitlines()[-1], "Run exit status: 1")
        self.assertEqual(self.scored(self.calls()), [])  # no task was scored
        self.assertEqual(set((self.base / "seen").read_text().splitlines()), {f"Bearer {SENTINEL}"})  # it was asked with it
        self.nowhere(result, self.calls(), out)
        self.assertNotIn("another-key", log)

    def test_a_server_at_a_url_that_is_not_the_pinned_vllm_or_has_another_window_stops_the_launch_before_any_task(self):
        for what, window, version, said in (
                ("another version", 32768, "0.11.0", "the server's vLLM is 0.11.0, not the pinned 0.35.0"),
                ("a nearby version", 32768, "0.35.1", "the server's vLLM is 0.35.1, not the pinned 0.35.0"),
                ("another window", 16384, "0.35.0", "the server's window is 16384 tokens, not the 32768")):
            with self.subTest(what=what):
                url = self.url_up(window=window)
                (self.base / "version").write_text(version)
                self.stand_in("python", f'if [ "$1" = score.py ]; then exec {shlex.quote(sys.executable)} -S {self.stand}/shim.py "$@"; fi')
                out = self.base / f"run-{version}-{window}"
                result = self.launch("--install", self.make_install(), "--url", url, out, environment={"HF_TOKEN": SENTINEL})
                log = (out / "run.log").read_text()
                self.assertEqual(result.returncode, 2, (result.stderr, log))
                self.assertIn(said, log)
                self.assertFalse((out / "score").exists())  # no task, no row
                self.nowhere(result, self.calls(), out)


    # --api-model: a provider's model at its OpenAI-compatible base URL (a path is part of it), the key in the variable --key
    # names. A provider has no /health: there is no wait, and the score is the one call given the key. No request is made
    # here: the score is the stand-in `python`, which records its arguments and environment (test_api runs score.py itself).

    def api_launch(self, *args, out=None, key="PROVIDER_KEY", environment=None):
        out = self.base / "api" if out is None else out
        return out, self.launch("--install", self.make_install(), "--mode", "context", "--url", "https://provider.example/api/v1",
                                "--api-model", "example-org/teacher-model", "--key", key, "--cap", "2", *args, out,
                                environment={"PROVIDER_KEY": SENTINEL} if environment is None else environment)

    def test_an_api_run_gives_the_named_key_to_the_score_alone_never_as_an_argument_in_a_file_or_in_a_trace(self):
        url = "https://provider.example/api/v1"
        # HF_TOKEN is in the launcher's environment too: a provider's run passes the key it names, and that one alone.
        out, result = self.api_launch("--prices", "0.1", "0.4", "--split", "train", "--only", "kv_store:1000",
                                      environment={"PROVIDER_KEY": SENTINEL, "HF_TOKEN": "hf-other", "SHELLOPTS": "xtrace"})
        log = (out / "run.log").read_text()
        self.assertEqual(result.returncode, 0, (result.stderr, log))
        calls = self.calls()
        self.assertEqual({c["path"].name for c in calls}, {"python3", "python"})  # no card, no server
        score = ["--mode", "context", "--endpoint", url, "--split", "train", "--only", "kv_store:1000",
                 "--api-model", "example-org/teacher-model", "--key", "PROVIDER_KEY", "--cap", "2", "--prices", "0.1", "0.4"]
        self.assertEqual(self.shape(calls), [
            self.checked_model(), ("python3", ["-S", "fetch_contextbench.py", "--verify-only"]),
            ("python3", ["-S", "-c", SPLIT_CHECK, "kv_store:1000", "train"]), ("python", ["-"]),
            ("python3", ["-S", "-c", "from halo import WINDOW; print(WINDOW)"]),  # and no wait
            ("python", ["score.py", *score, "--out", f"{out}/score"])])
        keyed = [c for c in calls if "PROVIDER_KEY" in c["env"]]
        self.assertEqual([c["args"][:1] for c in keyed], [["score.py"]])
        self.assertEqual(keyed[0]["env"]["PROVIDER_KEY"], SENTINEL)
        self.assertFalse([c for c in calls if "HF_TOKEN" in c["env"]])
        self.assertIn(f"Server: {url} (a provider's OpenAI-compatible API: model example-org/teacher-model, its key in "
                      f"PROVIDER_KEY; spend cap USD 2, USD 0.1 and 0.4 per 1M input and output tokens). The window is counted in "
                      f"the tokens of the tokenizer and chat template at {self.model} (read-only)", log)
        self.assertIn("+ [[ -n set ]]", result.stderr)  # the trace, before the log is made: the key's check shows `set`
        self.assertIn("+ run_keyed ", log)
        self.nowhere(result, calls, out)

    def test_an_api_run_without_its_key_cap_or_url_or_with_a_server_s_flags_stops_before_anything_is_made(self):
        never = self.base / "never"
        for args, environment, said in (
                (["--cap", "abc"], None, "Usage:"), (["--prices", "1"], None, "Usage:"),
                ([], {}, "--url needs PROVIDER_KEY set for this one command\n"),
                ([], {"PROVIDER_KEY": ""}, "--url needs PROVIDER_KEY set for this one command\n"),
                (["--adapter", "x"], None, "--api-model is a provider's model at --url; it cannot go without one, or with --adapter\n")):
            with self.subTest(args=args, environment=environment):
                result = self.api_launch(*args, out=never, environment=environment)[1]
                self.assertIn(said, result.stderr)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(never.exists())
        install, key = self.make_install(), {"PROVIDER_KEY": SENTINEL}
        for args in (["--api-model", "m", "--key", "PROVIDER_KEY"], ["--api-model", "m", "--cap", "2"], ["--key", "PROVIDER_KEY", "--cap", "2"],
                     ["--prices", "1", "2"], ["--api-model", "m", "--key", "not-a-name", "--cap", "2"],
                     ["--api-model", "m x", "--key", "PROVIDER_KEY", "--cap", "2"]):
            with self.subTest(args=args):
                result = self.launch("--install", install, "--mode", "context", "--url", "https://provider.example/v1", *args, never,
                                     environment=key)
                self.assertEqual(result.returncode, 2)
                self.assertIn("Usage:", result.stderr)
        result = self.launch("--install", install, "--url", "https://provider.example/v1", "--api-model", "m", "--key", "PROVIDER_KEY",
                             "--cap", "2", never, environment=key)  # baseline mode
        self.assertIn("Usage:", result.stderr)
        result = self.launch("--install", install, "--mode", "context", "--api-model", "m", "--key", "PROVIDER_KEY", "--cap", "2", never,
                             environment=key)  # no --url
        self.assertEqual(result.stderr, "--api-model is a provider's model at --url; it cannot go without one, or with --adapter\n")
        for url in ("http://provider.example/v1", "https://provider.example/v1?x=1", "https://user:pw@provider.example/v1",
                    "https://provider.example/v1#x", "https://provider.example/a b"):
            with self.subTest(url=url):
                result = self.launch("--install", install, "--mode", "context", "--url", url, "--api-model", "m", "--key", "PROVIDER_KEY",
                                     "--cap", "2", never, environment=key)
                self.assertEqual((result.returncode, result.stderr),
                                 (2, "--url is https://HOST[:PORT][/PATH], with no user, password, query or fragment\n"))
        self.assertFalse(never.exists())
        self.assertEqual(self.calls(), [])  # not even a check ran

    def test_thinking_turns_the_template_s_switch_on_for_the_server_and_the_score_and_reads_the_reasoning_out(self):
        install, out = self.make_install(), self.base / "run"
        calls = self.run_ok("--install", install, "--mode", "context", "--thinking", out)
        on = '{"enable_thinking": true}'
        run = [on if word == THINKING_OFF else word for word in vllm_run(self.model)]
        run[run.index("qwen3_coder") + 1:run.index("qwen3_coder") + 1] = ["--reasoning-parser", "qwen3"]
        self.assertEqual(self.shape(calls), launch_shape([self.checked_model()], out, run, [
            "--mode", "context", *[on if word == THINKING_OFF else word for word in SERVED], "--thinking"]))
        self.assertIn("Thinking: on (the chat template's switch; the reply cap and the reserve are halo.THINKING_RESERVE)",
                      (out / "run.log").read_text().splitlines())
        # With --api-model the score is told; with --gguf (thinking off through its template) or a vLLM at a URL it is refused.
        api, result = self.api_launch("--thinking", out=self.base / "api")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Reasoning effort: high (asked on every API chat request)", (api / "run.log").read_text())
        self.assertEqual(self.scored(self.calls())[-1][-9:], ["--thinking", "--api-model", "example-org/teacher-model", "--key",
                                                             "PROVIDER_KEY", "--cap", "2", "--out", f"{api}/score"])
        refused = ("--thinking goes with a vLLM server this run starts or --api-model: the llama.cpp route renders thinking off, and a "
                   "server at a URL renders with its own switch\n")
        for args in (["--gguf", gguf_file()], ["--url", "https://host.example"]):
            with self.subTest(args=args):
                result = self.launch("--install", install, "--mode", "context", "--thinking", *args, self.base / "never",
                                     environment={"HF_TOKEN": SENTINEL})
                self.assertEqual((result.returncode, result.stderr), (2, refused))
        result = self.launch("--install", install, "--thinking", self.base / "never")  # baseline mode
        self.assertIn("Usage:", result.stderr)
        self.assertFalse((self.base / "never").exists())

    def test_api_reasoning_effort_is_passed_to_the_score_and_logged_without_the_key(self):
        for level in ("minimal", "low", "medium", "high", "xhigh", "max"):
            with self.subTest(level=level):
                out, result = self.api_launch("--thinking", "--reasoning-effort", level, out=self.base / level)
                self.assertEqual(result.returncode, 0, result.stderr)
                calls = self.calls()
                args = self.scored(calls)[-1]
                self.assertEqual(args[args.index("--reasoning-effort"):args.index("--reasoning-effort") + 2],
                                 ["--reasoning-effort", level])
                self.assertIn(f"Reasoning effort: {level} (asked on every API chat request)", (out / "run.log").read_text())
                self.nowhere(result, calls, out)

    def test_reasoning_effort_refuses_before_any_check_without_thinking_off_the_api_route_or_at_an_invalid_level(self):
        api = ["--url", "https://provider.example/v1", "--api-model", "m", "--key", "PROVIDER_KEY", "--cap", "1"]
        cases = [[*api, "--reasoning-effort", "high"], [*api, "--thinking", "--reasoning-effort", "none"]]
        cases += [[*api, "--thinking", "--reasoning-effort", level] for level in ("off", "null", "HIGH", "", "unknown")]
        cases += [[*route, *switch, "--reasoning-effort", "high"]
                  for route in ([], ["--url", "https://host.example"], ["--gguf", "absent.gguf"])
                  for switch in ([], ["--thinking"])]
        never = self.base / "never"
        for flags in cases:
            with self.subTest(flags=flags):
                result = self.launch("--install", self.base / "absent", "--mode", "context", *flags, never,
                                     environment={"PROVIDER_KEY": SENTINEL})
                self.assertEqual(result.returncode, 2)
                self.assertFalse(never.exists())
                self.assertNotIn(SENTINEL, result.stderr)
        self.assertEqual(self.calls(), [])

class GgufTests(unittest.TestCase):
    """gguf_files: what the launcher checks of a model and the rows record of it."""

    def test_a_model_is_its_files_in_order_with_their_sha256_and_its_own_name_and_quantisation(self):
        folder = scratch()
        shards = [gguf_file(folder, f"Big-Q4_K_M-0000{n}-of-00003.gguf", general_name=f"Big {n}") for n in (1, 2, 3)]
        for ftype, name in ((0, "F32"), (1, "F16"), (7, "Q8_0"), (15, "Q4_K_M"), (18, "Q6_K"), (32, "BF16"), (99, "file_type 99")):
            single = gguf_file(scratch(), "one.gguf", general_file_type=ftype, general_name="One")
            self.assertEqual(gguf_files.read(single), {"path": str(single), "model": "One", "quantisation": name, "gguf": [
                {"name": "one.gguf", "sha256": hashlib.sha256(single.read_bytes()).hexdigest()}]})
        read = gguf_files.read(shards[0])
        self.assertEqual((read["path"], read["model"], read["quantisation"]), (str(shards[0]), "Big 1", "Q4_K_M"))
        self.assertEqual(read["gguf"], [{"name": f"Big-Q4_K_M-0000{n}-of-00003.gguf",
                                         "sha256": hashlib.sha256(shards[n - 1].read_bytes()).hexdigest()} for n in (1, 2, 3)])
        self.assertEqual([f["sha256"] for f in gguf_files.read(shards[0], digest=False)["gguf"]], [None] * 3)
        self.assertEqual(gguf_files.read(gguf_file(scratch(), general_file_type=GONE))["quantisation"], None)
        self.assertEqual(gguf_files.read(os.path.relpath(shards[0]))["path"], str(shards[0]))  # however it is named

    def test_the_header_reader_takes_every_kind_of_value(self):
        pack = lambda fmt, *v: struct.pack(fmt, *v)
        text = lambda t: pack("<Q", len(t.encode())) + t.encode()
        values = [(0, pack("<B", 7), 7), (1, pack("<b", -7), -7), (2, pack("<H", 600), 600), (3, pack("<h", -600), -600),
                  (4, pack("<I", 70000), 70000), (5, pack("<i", -70000), -70000), (6, pack("<f", 0.5), 0.5),
                  (7, pack("<?", True), True), (8, text("héllo"), "héllo"), (10, pack("<Q", 2**40), 2**40),
                  (11, pack("<q", -2**40), -2**40), (12, pack("<d", 0.1), 0.1),
                  (9, pack("<IQ", 8, 2) + text("a") + text("bc"), ["a", "bc"]), (9, pack("<IQ", 4, 3) + pack("<III", 1, 2, 3), [1, 2, 3])]
        body = b"".join(text(f"k{n}") + pack("<I", kind) + raw for n, (kind, raw, _) in enumerate(values))
        path = scratch() / "all.gguf"
        path.write_bytes(b"GGUF" + pack("<IQQ", 3, 0, len(values)) + body)
        self.assertEqual(gguf_files.metadata(path), {f"k{n}": value for n, (_, _, value) in enumerate(values)})
        for bad, said in ((b"GGUF" + pack("<IQQ", 9, 0, 0), "not a GGUF file of version 2 or 3"), (b"GGUX", "not a GGUF file"),
                          (b"GGUF" + pack("<IQQ", 3, 0, 1) + text("k") + pack("<I", 13), "value of type 13")):
            path.write_bytes(bad)
            with self.assertRaisesRegex(ValueError, said):
                gguf_files.metadata(path)

    def test_the_launcher_s_check_prints_the_first_file_or_the_refusal_and_reads_nothing_else(self):
        model = gguf_file()
        run = lambda path: subprocess.run([sys.executable, "-S", str(ROOT / "gguf_files.py"), str(path)],
                                          capture_output=True, text=True, env={"PYTHONDONTWRITEBYTECODE": "1"})
        ok, bad = run(model), run(model.parent / "gone.gguf")
        self.assertEqual((ok.returncode, ok.stdout, ok.stderr), (0, f"{model}\n", ""))
        self.assertEqual((bad.returncode, bad.stdout, bad.stderr), (1, "", f"{model.parent}/gone.gguf is not a file\n"))
        self.assertEqual(len(list(model.parent.iterdir())), 1)


class LoraStandIn(http.server.BaseHTTPRequestHandler):
    """llama-server's adapter API as b13043 answers it, at loopback: GET /lora-adapters lists `server.held`, and a chat
    request's `lora` field sets the scale of each adapter it names for that request (0 for one it does not name; without
    the field, the scale each was loaded at). Its reply's log-probabilities are the base's at scale 0 and the adapter's
    otherwise, unless `server.inert` (a LoRA that changes nothing). Each chat request is kept in `server.seen`."""

    def answer(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.answer(self.server.held)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append(request)
        scales = {each["id"]: each["scale"] for each in request.get("lora") or self.server.held}
        tuned = any(scales.get(each["id"], 0) for each in self.server.held) and not self.server.inert
        content = [{"token": t, "logprob": p} for t, p in zip("abcd", [-0.1, -0.2, -0.35 if tuned else -0.3, -0.4])]
        self.answer({"choices": [{"logprobs": {"content": content}, "message": {"content": "abcd"}}]})

    def log_message(self, *args):
        pass


class LlamaLoraTests(unittest.TestCase):
    """The llama.cpp adapter route's parts: the converter's fetch, the base's config, the fusion, the check that every
    target landed, and the check that the server's LoRA applies."""

    @unittest.skipUnless(FUSION, "needs the install's Python (numpy, torch, safetensors) and the converter in .converter/")
    def test_the_fused_lora_adds_to_the_35b_s_converted_base_what_the_adapter_adds_and_a_wrong_fusion_does_not(self):
        counts, errors, converted = delta_check()
        self.assertEqual([{key: value for key, value in each.items() if key != "base"} for each in counts],
                         [{"targets": 13, "tensors": 20, "placed": 13, "fused": 5, "base_tensors": 10},
                          {"targets": 13, "tensors": 26, "placed": 13, "fused": 0, "base_tensors": 15}])  # halves apart: as made
        self.assertEqual(sorted(errors), converted)  # a pair on every tensor the adapter changes, and on no other
        for name, (exact, swapped, halved) in errors.items():
            with self.subTest(name=name):
                self.assertLess(exact, 1e-4)  # f32's cancellation in (W + ΔW) − W
                self.assertGreater(halved, 0.4)
                if swapped is not None:
                    self.assertGreater(swapped, 0.5)

    def test_the_header_reader_gives_each_tensor_s_shape_in_ggml_s_order(self):
        shapes = {}
        self.assertEqual(gguf_files.metadata(gguf_file(tensors={"a.weight": [64, 96], "b": [7]}), shapes)["general.name"], "Test-Model")
        self.assertEqual(shapes, {"a.weight": [64, 96], "b": [7]})

    def test_every_target_must_land_on_a_tensor_of_the_base_with_its_shape_or_the_adapter_is_refused_by_its_names(self):
        weights = scratch() / adapter.WEIGHTS
        weights.write_bytes(peft_weights(TARGETS))
        folder, other = scratch(), {**BASE_TENSORS, "blk.0.attn_q.weight": [64, 128]}
        model = gguf_file(folder, "Base-00001-of-00002.gguf", tensors=dict(list(BASE_TENSORS.items())[:2]))
        gguf_file(folder, "Base-00002-of-00002.gguf", tensors=dict(list(BASE_TENSORS.items())[2:]))  # read across its shards
        lora = lambda placed=PLACED: gguf_file(name=adapter.LORA, tensors=lora_tensors(placed))
        self.assertEqual(adapter.placed(weights, lora(), model), {"targets": 3, "tensors": 6, "placed": 3, "fused": 0,
                                                                  "base_tensors": 4})
        q, _, down = TARGETS
        without = lambda name: {n: shape for n, shape in PLACED.items() if n != name}
        for what, converted, base, said in (
                ("dropped", lora(without("blk.1.ffn_down.weight")), model,
                 f"layer 1, 128→64: 1 target(s) (['{down}']), 0 converted pair(s)"),
                ("on a tensor the base does not have", lora({**without("blk.0.attn_q.weight"), "blk.0.attn_qkv.weight": [64, 96]}),
                 model, f"['{q}'] (64→96) became blk.0.attn_qkv.weight, which the base does not have"),
                ("on a tensor of another shape", lora(), gguf_file(tensors=other),
                 f"['{q}'] (64→96) became blk.0.attn_q.weight, which the base holds as [64, 128]")):
            with self.subTest(what=what), self.assertRaises(ValueError) as refused:
                adapter.placed(weights, converted, base)
            self.assertEqual(str(refused.exception), "1 of the adapter's targets did not land on the base, so it would be "
                                                     f"served in part: {said}")

    def test_a_fused_pair_stands_for_its_halves_targets_and_a_target_still_on_no_tensor_is_refused_by_its_name(self):
        name = "base_model.model.model.layers.{}.linear_attn.{}".format
        targets = {name(0, m): (8, 64, out) for m, out in (("in_proj_qkv", 96), ("in_proj_z", 32), ("in_proj_b", 4),
                                                            ("in_proj_a", 4))} | {name(1, "in_proj_qkv"): (8, 64, 96)}
        weights = scratch() / adapter.WEIGHTS
        weights.write_bytes(peft_weights(targets))
        merged = {"blk.0.attn_qkv_gate.weight": [64, 128], "blk.0.ssm_beta_alpha.weight": [64, 8]}
        fused = {"blk.0.attn_qkv_gate.weight": {"blk.0.attn_qkv.weight": 96, "blk.0.attn_gate.weight": 32},
                 "blk.0.ssm_beta_alpha.weight": {"blk.0.ssm_beta.weight": 4, "blk.0.ssm_alpha.weight": 4}}
        lone = {"blk.1.attn_qkv_gate.weight": [64, 128]}  # layer 1's one half, fused alone with zero rows for the other
        model = gguf_file(tensors=merged | lone)
        lora = gguf_file(name=adapter.LORA, tensors=lora_tensors(merged, rank=16) | lora_tensors(lone))
        self.assertEqual(adapter.placed(weights, lora, model, fused | {"blk.1.attn_qkv_gate.weight": {"blk.1.attn_qkv.weight": 96}}),
                         {"targets": 5, "tensors": 6, "placed": 5, "fused": 3, "base_tensors": 3})
        qkv = name(1, "in_proj_qkv")
        for what, converted, base, account, said in (
                ("a half the base does not hold merged", lora_tensors({"blk.1.attn_qkv.weight": [64, 96]}),
                 gguf_file(tensors=merged), {}, f"['{qkv}'] (64→96) became blk.1.attn_qkv.weight, which the base does not have"),
                ("a fused pair whose halves are not the targets", lora_tensors(lone), model,
                 {"blk.1.attn_qkv_gate.weight": {"blk.1.attn_gate.weight": 32}},
                 f"layer 1, 64→32: 0 target(s) (no target), 1 converted pair(s); layer 1, 64→96: 1 target(s) (['{qkv}']), "
                 "0 converted pair(s)")):
            with self.subTest(what=what), self.assertRaises(ValueError) as refused:
                adapter.placed(weights, gguf_file(name=adapter.LORA, tensors=lora_tensors(merged, rank=16) | converted),
                               base, fused | account)
            self.assertRegex(str(refused.exception), r"^\d of the adapter's targets did not land on the base, so it would be "
                                                     f"served in part: {re.escape(said)}$")

    def test_the_llama_cpp_route_reads_the_base_s_config_under_the_model_root_and_keeps_the_scale_llama_cpp_keeps(self):
        root = model_root()
        with patch.dict(os.environ, {token_count.ROOT_VARIABLE: str(root)}):
            self.assertEqual(adapter.base_folder(TRAINED_ON), root / MODEL / REVISION)
            # vLLM's limits are not llama.cpp's: a rank above its 64, and a , in the path (the folder is not mounted).
            folder = adapter_folder("a,b", r=128, **TRAINED_ON)
            self.assertEqual(adapter.read(folder, engine="llama.cpp")["adapter"], str(folder))
            other = "1" * 40
            for config, said in (
                    ({"revision": GONE}, f"The adapter names its base {MODEL!r} at revision None: llama.cpp's converter needs "
                                         "a hub id and a revision, to find the base's config"),
                    ({"base_model_name_or_path": f"/hub/snapshots/{REVISION}"}, "llama.cpp's converter needs a hub id"),
                    ({"base_model_name_or_path": "../Qwen"}, "llama.cpp's converter needs a hub id"),
                    ({"revision": other}, f"{root}/{MODEL}/{other} has no config.json: llama.cpp's converter reads the "
                                          "shape of the adapter's base from it"),
                    ({"use_rslora": True}, "is scaled by rsLoRA or a per-module alpha, which llama.cpp's alpha / r is not"),
                    ({"alpha_pattern": {"q_proj": 32}}, "is scaled by rsLoRA or a per-module alpha")):
                with self.subTest(config=config), self.assertRaisesRegex(ValueError, re.escape(said)):
                    adapter.read(adapter_folder(**{**TRAINED_ON, **config}), engine="llama.cpp")
            del os.environ[token_count.ROOT_VARIABLE]
            with self.assertRaisesRegex(ValueError, f"^Set {token_count.ROOT_VARIABLE} to the folder that holds "):
                adapter.read(adapter_folder(**TRAINED_ON), engine="llama.cpp")

    def llama_server(self, held, inert=False):
        server = http.server.HTTPServer(("127.0.0.1", 0), LoraStandIn)
        server.held, server.inert, server.seen = held, inert, []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}", server

    def test_the_llama_cpp_check_asks_the_one_adapter_at_scale_0_and_as_scored_and_refuses_one_that_changes_nothing(self):
        held = [{"id": 0, "path": f"/lora/{adapter.LORA}", "scale": 1.0, "task_name": "", "prompt_prefix": ""}]
        endpoint, server = self.llama_server(held)
        self.assertEqual(adapter.applies(endpoint, "llama.cpp"), CHECK)
        asked = {"messages": [{"role": "user", "content": adapter.CHECK_PROMPT}], "temperature": 0,
                 "max_tokens": adapter.CHECK_TOKENS, "logprobs": True, **local_model.LLAMA}
        self.assertEqual(server.seen, [{"lora": [{"id": 0, "scale": 0}], **asked}, asked])  # the base's, then as scored
        endpoint, _ = self.llama_server(held, inert=True)
        with self.assertRaisesRegex(ValueError, "^The adapter does not apply: 4 tokens of the base's reply and of halo-adapter's"):
            adapter.applies(endpoint, "llama.cpp")
        for other in ([], [{**held[0], "scale": 0.5}], [held[0], {**held[0], "id": 1}], {"error": "none"}):
            with self.subTest(held=other):
                endpoint, server = self.llama_server(other)
                with self.assertRaisesRegex(ValueError, "^The server does not hold one adapter at scale 1: "):
                    adapter.applies(endpoint, "llama.cpp")
                self.assertEqual(server.seen, [])

    def test_the_converter_comes_from_the_pinned_tarball_alone_and_every_file_is_checked_before_it_is_used(self):
        files = {"convert_lora_to_gguf.py": b"convert\n", "conversion/__init__.py": b"", "gguf-py/gguf/gguf.py": b"x = 1\n"}
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w:gz") as tar:
            for name, body in {**files, "README.md": b"not pinned", "ggml/src/ggml.c": b"int x;"}.items():
                member = tarfile.TarInfo(f"ggml-org-llama.cpp-0123abc/{name}")
                member.size = len(body)
                tar.addfile(member, io.BytesIO(body))
        tarball = scratch() / "llama.cpp.tar.gz"
        tarball.write_bytes(data.getvalue())
        sha = lambda body: hashlib.sha256(body).hexdigest()
        pin = {"commit": "a" * 40, "release": "b1", "url": "https://example.invalid/llama.cpp.tar.gz",
               "sha256": sha(tarball.read_bytes()), "files": {name: sha(body) for name, body in files.items()}}
        root, wrong = scratch(), scratch() / "other.tar.gz"
        wrong.write_bytes(tarball.read_bytes() + b"\0")
        (root / "converter.json").write_text(json.dumps(pin))
        folder = root / fetch_converter.FOLDER
        fetched = lambda: {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}
        with patch.object(fetch_converter, "ROOT", root), patch.object(fetch_converter, "urlopen") as network, \
                contextlib.redirect_stdout(io.StringIO()) as said:
            with self.assertRaisesRegex(ValueError, r"does not hold the pinned converter alone \(missing: \['conversion/"):
                fetch_converter.fetch(verify_only=True)
            with self.assertRaisesRegex(ValueError, f"^Checksum mismatch: {wrong} is not llama.cpp's tarball at a{{40}}; nothing written$"):
                fetch_converter.fetch(str(wrong))
            self.assertFalse(folder.exists())
            fetch_converter.fetch(str(tarball))
            self.assertEqual(fetched(), files)  # the pinned files alone
            fetch_converter.fetch(verify_only=True)
            network.assert_not_called()
            self.assertEqual(said.getvalue(), f"Verified 3 converter files at llama.cpp {'a' * 40} (b1)\n" * 2)
            (folder / "conversion/__init__.py").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, f"^Checksum mismatch: {fetch_converter.FOLDER}/conversion/__init__.py is "
                                                    "not the pinned converter's; left untouched$"):
                fetch_converter.fetch(verify_only=True)
            (folder / "conversion/__init__.py").write_bytes(b"")
            (folder / "conversion/extra.py").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, r"extra: \['conversion/extra.py'\]"):
                fetch_converter.fetch()
            self.assertEqual(fetched(), {**files, "conversion/extra.py": b""})
        # A link in the folder is refused though what it points at holds the pinned bytes: a folder the converter would
        # import from, or one of the pinned files.
        for link in ("yaml", "conversion/__init__.py"):
            each, elsewhere = scratch(), scratch() / "elsewhere"  # the pinned file's bytes, or an empty folder
            (each / "converter.json").write_text(json.dumps(pin))
            for name, body in files.items():
                (each / fetch_converter.FOLDER / name).parent.mkdir(parents=True, exist_ok=True)
                (elsewhere if name == link else each / fetch_converter.FOLDER / name).write_bytes(body)
            elsewhere.exists() or elsewhere.mkdir()
            (each / fetch_converter.FOLDER / link).symlink_to(elsewhere)
            with self.subTest(link=link), patch.object(fetch_converter, "ROOT", each), \
                    self.assertRaisesRegex(ValueError, rf"extra: \[\], links: \['{link}'\]\); fetch it before the GPU run$"):
                fetch_converter.fetch(verify_only=True)
        # By its URL (no network: the answer is the tarball), and a pinned file the tarball does not hold as pinned.
        for each, changed in ((scratch(), {}), (scratch(), {"conversion/__init__.py": sha(b"other")})):
            (each / "converter.json").write_text(json.dumps({**pin, "files": {**pin["files"], **changed}}))
            with patch.object(fetch_converter, "ROOT", each), contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(fetch_converter, "urlopen", return_value=io.BytesIO(tarball.read_bytes())) as network:
                if changed:
                    with self.assertRaisesRegex(ValueError, "^Checksum mismatch: conversion/__init__.py in https://"):
                        fetch_converter.fetch()
                    self.assertFalse((each / fetch_converter.FOLDER).exists())
                else:
                    fetch_converter.fetch()
            network.assert_called_once_with(pin["url"], timeout=60)
        # The pin itself: llama.cpp's release b13043, and the converter's files alone.
        pin = json.loads((ROOT / "converter.json").read_text())
        self.assertEqual((pin["commit"], pin["release"]), ("6606b17dd38199a6320ea788536ab14007ebe60c", "b13043"))
        self.assertIn(pin["commit"], pin["url"])
        self.assertIn("convert_lora_to_gguf.py", pin["files"])
        self.assertEqual({name.split("/")[0] for name in pin["files"]}, {"convert_lora_to_gguf.py", "conversion", "gguf-py"})
