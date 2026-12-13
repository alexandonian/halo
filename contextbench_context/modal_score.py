"""One Halo vLLM server per model on Modal, with separate concurrent score.py processes.

Plans compose named arms, eval.PROMPTS, seeds and thinking modes, with optional no-tool
base rows. Each function requests 512 GiB ephemeral disk; --enforce-eager disables
CUDA graphs when needed. The server command
comes from vllm_settings; adapter.applies checks each served LoRA before scoring.
Only allowlisted result, transition and log bytes return. --plan needs only stdlib;
Modal and model libraries are imported only when a launch or merge needs them.
"""

import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
import traceback

import adapter
import fetch_contextbench
import merge_lora
from eval import PROMPTS
from gguf_files import sha256
from halo import WINDOW
from local_model import LocalModel, read_server
from vllm_settings import MODAL_GPU_MEMORY, recorded_flags, server_command

ROOT = Path(__file__).resolve().parent
RUN = Path("/run")
REPO = Path("/repo")
IMAGE = "public.ecr.aws/whitecircle/halo@sha256:6494286ca18a42f7a8e76adda225d781c43dba63e2521f3fb14e62c57d8cce41"
VERSION = "0.32.0"  # Halo's vllm-0.32.0-1.3.1 companion to hopper-1.3.1.
FILES = ("results.jsonl", "transitions.jsonl", "run.log")
ENDPOINT = "http://127.0.0.1:8080"
EPHEMERAL_DISK_MIB = 524288  # 512 GiB, Modal's minimum request; the 35B's base plus merged weights and the Hub cache fit with margin.


def model_pin(value):
    name, _, revision = value.partition("@")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", value) or any(part in {".", ".."} for part in name.split("/")):
        raise ValueError("--model must be REPO@REVISION, with a full 40-character commit SHA")
    return name, revision


def plan(model, arms, seeds, prompts, *, per_family=1, thinking=False, base_thinking=False,
         merge=False, max_seqs=None, gpu_memory=MODAL_GPU_MEMORY, no_tool=False, enforce_eager=False):
    """Serializable server and scorer argv, also used unchanged by the container."""
    name, revision = model_pin(model)
    groups = [[arm] for arm in arms] if merge else [list(arms)]
    if no_tool and "base" not in arms:
        if merge:
            groups.insert(0, ["base"])
        else:
            groups[0].insert(0, "base")
    servers = []
    for group in groups:
        model_folder = f"/{'merged' if merge and group != ['base'] else 'models'}/{name}/{revision}"
        rows = []
        for arm in group:
            for prompt in (prompts if arm in arms else []) + (["no-tool"] if no_tool and arm == "base" else []):
                baseline = prompt == "no-tool"
                for seed in seeds:
                    for thought in ([False] if baseline else [False, True] if base_thinking and arm == "base" else [thinking]):
                        label = f"{arm}/{prompt}/seed-{seed}/thinking-{'on' if thought else 'off'}"
                        wording = None if baseline else dict(PROMPTS)[prompt]
                        scorer = ["python3", "/repo/score.py", "--seed", str(seed), "--per-family", str(per_family),
                                  "--window", str(WINDOW), "--temperature", "0", "--sample-seed", "0",
                                  "--mode", "baseline" if baseline else "context", "--endpoint", ENDPOINT, "--model-folder", model_folder,
                                  "--gpu-type", "<allocated GPU name>", "--ephemeral-disk-mib", str(EPHEMERAL_DISK_MIB),
                                  *([] if baseline else ["--cells", "auto"]), "--official-budget", "--request-template",
                                  "--arm", arm, *recorded_flags(IMAGE, thought), "--out", f"/run/{label}/score",
                                  *(["--thinking"] if thought else []),
                                  *(["--wording", "/repo/wording/" + wording.name] if wording else []),
                                  *(["--adapter", f"/adapters/{arm}", "--adapter-name", arm,
                                     "--adapter-mode", "merged" if merge else "lora", "--adapter-check", "null"] if arm != "base" else [])]
                        rows.append({"label": label, "arm": arm, "seed": seed, "prompt": prompt, "thinking": thought, "scorer": scorer})
        loras = [(arm, f"/adapters/{arm}") for arm in group if arm != "base"] if not merge else []
        server = server_command(model_folder, adapters=loras, reasoning=any(row["thinking"] for row in rows),
                                host="127.0.0.1", max_seqs=max_seqs or len(rows), gpu_memory=gpu_memory, modal=True,
                                enforce_eager=enforce_eager)
        for row in rows:
            row["scorer"].extend(["--server-argv", json.dumps(server)])
        servers.append({"arms": group, "merge": merge and group != ["base"], "rows": rows, "server": server,
                        "ephemeral_disk_mib": EPHEMERAL_DISK_MIB})
    return servers


def artifacts(run):
    """Allowlisted bytes only, including an unfinished episode's trace after a failure or timeout."""
    run = Path(run)
    if not run.is_dir():
        return {}
    result = {}
    results = run / "score" / "results.jsonl"
    if results.is_file() and not results.is_symlink() and not results.parent.is_symlink():
        result["results.jsonl"] = results.read_bytes()
    traces = [] if results.parent.is_symlink() else sorted(results.parent.glob("*/transitions.jsonl"))
    traces = [path for path in traces if re.fullmatch(r"[a-z_]+-[0-9]+", path.parent.name)
              and not path.parent.is_symlink() and not path.is_symlink() and path.is_file()]
    if traces:
        result["transitions.jsonl"] = b"".join(path.read_bytes() for path in traces)
    log = run / "run.log"
    if log.is_file() and not log.is_symlink():
        result["run.log"] = log.read_bytes()
    return result


def stop(process):
    """Reap only the process this invocation started."""
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def score_rows(rows, checks, deadline, env, *, gpu=None):
    """Start every scorer before waiting. A nonzero exit is collected without stopping its peers."""
    running, results = [], []
    with contextlib.ExitStack() as logs:
        try:
            for row in rows:
                out = RUN / row["label"]
                out.mkdir(parents=True)
                log = logs.enter_context((out / "run.log").open("w", buffering=1))
                command = list(row["scorer"])
                if gpu is not None:
                    command[command.index("--gpu-type") + 1] = gpu
                if row["arm"] in checks:
                    command[command.index("--adapter-check") + 1] = json.dumps(checks[row["arm"]])
                print(shlex.join(command), file=log)
                try:
                    running.append((row, subprocess.Popen(command, cwd=REPO, stdout=log, stderr=log, env=env)))
                except OSError as failure:
                    print(f"{type(failure).__name__}: {failure}", file=log)
                    results.append({"label": row["label"], "exit_code": 127})
            for row, process in running:
                try:
                    code = process.wait(timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    code = 124
                    stop(process)
                results.append({"label": row["label"], "exit_code": code})
        finally:
            for _, process in running:
                stop(process)
    return results


def run_container(model, spec, timeout):
    """One remote invocation, one server, all row processes; no instance leaves this function."""
    run = RUN
    run.mkdir(exist_ok=True)
    server, error, statuses = None, None, []
    deadline = time.monotonic() + timeout
    with (run / "run.log").open("w", buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            from importlib.metadata import version
            if version("vllm").partition("+")[0] != VERSION:
                raise ValueError(f"The image must contain vLLM {VERSION}")
            gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
            if not gpu or len(gpu.splitlines()) != 1:
                raise ValueError("Expected one allocated GPU name")
            print(f"GPU: {gpu}")
            fetch_contextbench.fetch(verify_only=True, vocabulary=True)
            name, revision = model_pin(model)
            for arm in spec["arms"]:
                if arm != "base":
                    print(json.dumps(adapter.read(f"/adapters/{arm}", model=name, revision=revision)))
            from huggingface_hub import snapshot_download
            # Downloads of public weights happen only here, with no credential and no installation.
            folder = f"/models/{name}/{revision}"
            snapshot_download(name, revision=revision, local_dir=folder, token=False)
            import token_count
            token_count.read_folder(folder)
            env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1",
                   "DO_NOT_TRACK": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "PYTHONDONTWRITEBYTECODE": "1"}
            checks = {}
            if spec["merge"]:
                arm, = spec["arms"]
                lora, merged = f"/adapters/{arm}", spec["server"][2]
                pairs, _, weights = merge_lora.plan(folder, lora)
                subprocess.run(["python3", str(REPO / "merge_lora.py"), "merge", folder, lora, merged],
                               stdout=log, stderr=log, env=env, check=True, timeout=max(1, deadline - time.monotonic()))
                # A successful merge refuses any unchanged adapted weight, so every planned weight changed.
                checks[arm] = {"method": "merge_lora.py", "merge_script_sha256": sha256(REPO / "merge_lora.py"),
                               "changed_weights": len(pairs), "adapted_weights": len(pairs),
                               "merged_shards": [{"name": shard, "sha256": sha256(Path(merged) / shard)}
                                                 for shard in sorted(set(weights.values()))]}
                if spec.get("expected_shards") is not None and [shard["sha256"] for shard in checks[arm]["merged_shards"]] != spec["expected_shards"]:
                    raise ValueError(f"Merged shards for {arm} differ from --expect-merged-shards; no episode scored")
            print(shlex.join(spec["server"]))
            server = subprocess.Popen(spec["server"], stdout=log, stderr=log, env=env)
            client = LocalModel(ENDPOINT, model=None)
            while True:
                if server.poll() is not None:
                    raise RuntimeError("vLLM exited before ready; see run.log")
                if time.monotonic() >= deadline:
                    raise TimeoutError("vLLM startup exceeded the run timeout")
                try:
                    if client.fetch("/health", timeout=2)[0] == 200:
                        break
                except OSError:
                    pass
                time.sleep(1)
            if str(read_server(ENDPOINT, "vllm")["engine_version"]).partition("+")[0] != VERSION:
                raise ValueError(f"The server must report vLLM {VERSION}")
            if not spec["merge"]:
                checks = {arm: adapter.applies(ENDPOINT, name=arm) for arm in spec["arms"] if arm != "base"}
            statuses = score_rows(spec["rows"], checks, deadline, env, gpu=gpu)
        except (Exception, SystemExit) as failure:
            error = f"{type(failure).__name__}: {failure}"
            traceback.print_exc()
        finally:
            if server is not None:
                stop(server)
    return {"error": error, "statuses": statuses, "log": (run / "run.log").read_bytes(),
            "rows": {row["label"]: artifacts(run / row["label"]) for row in spec["rows"]}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, metavar="REPO@REVISION")
    parser.add_argument("--adapter", action="append", default=[], metavar="NAME=FOLDER")
    parser.add_argument("--arms", nargs="+", help="Default: base and every named adapter; select one for a single row")
    parser.add_argument("--seed", type=int, nargs="+", required=True, metavar="S")
    parser.add_argument("--per-family", type=int, default=1)
    parser.add_argument("--prompts", nargs="+", choices=[name for name, _ in PROMPTS], default=[name for name, _ in PROMPTS])
    parser.add_argument("--no-tool", action="store_true", help="Add one base, thinking-off baseline per seed, without prompt variants")
    parser.add_argument("--enforce-eager", action="store_true", help="Disable CUDA graphs for the Modal server (graphs on by default)")
    thoughts = parser.add_mutually_exclusive_group()
    thoughts.add_argument("--thinking", action="store_true", help="Thinking on for every requested row; off by default")
    thoughts.add_argument("--base-thinking", action="store_true", help="Add thinking-on rows for the base; all other rows stay off")
    parser.add_argument("--merge-adapters", action="store_true", help="Use the entry measurement's merge_lora.py: one server per arm")
    parser.add_argument("--expect-merged-shards", action="append", default=[], metavar="ARM=SHA256,SHA256,...",
                        help="With --merge-adapters: require these hashes in sorted shard-name order before serving")
    parser.add_argument("--gpu", choices=["H100", "H200", "B200"], default="H200")
    parser.add_argument("--max-num-seqs", type=int, help="Default: the number of scorer processes in each container")
    parser.add_argument("--gpu-memory-utilization", default=MODAL_GPU_MEMORY)
    parser.add_argument("--timeout", type=int, default=3600, help="Seconds per server, including preparation and scoring")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", action="store_true", help="Print commands without importing Modal or fetching anything")
    args = parser.parse_args(argv)
    try:
        name, revision = model_pin(args.model)
        if (min(args.per_family, args.timeout) < 1 or args.max_num_seqs is not None and args.max_num_seqs < 1
                or not 0 < float(args.gpu_memory_utilization) <= 1):
            raise ValueError("Counts and timeout must be positive; GPU memory share must be in (0, 1]")
        if args.out.exists():
            raise ValueError("--out must be a new folder")
        adapters = {}
        for value in args.adapter:
            arm, equals, folder = value.partition("=")
            if not equals or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", arm) or arm == "base" or arm in adapters:
                raise ValueError("--adapter requires a unique NAME=FOLDER; base is reserved")
            adapters[arm] = Path(adapter.read(folder, model=name, revision=revision)["adapter"])
        arms = list(dict.fromkeys(args.arms or ["base", *adapters]))
        if set(arms) - {"base", *adapters}:
            raise ValueError("--arms must name base or a supplied adapter")
        expected = {}
        for value in args.expect_merged_shards:
            arm, _, digests = value.partition("=")
            if not args.merge_adapters or arm not in arms or arm == "base" or arm in expected or not re.fullmatch(r"[0-9a-f]{64}(,[0-9a-f]{64})*", digests):
                raise ValueError("--expect-merged-shards needs --merge-adapters and a unique selected adapter ARM=SHA256,...")
            expected[arm] = digests.split(",")
        specs = plan(args.model, arms, list(dict.fromkeys(args.seed)), list(dict.fromkeys(args.prompts)),
                     per_family=args.per_family, thinking=args.thinking, base_thinking=args.base_thinking,
                     merge=args.merge_adapters, max_seqs=args.max_num_seqs, gpu_memory=args.gpu_memory_utilization,
                     no_tool=args.no_tool, enforce_eager=args.enforce_eager)
        for spec in specs:
            if spec["merge"] and spec["arms"][0] in expected:
                spec["expected_shards"] = expected[spec["arms"][0]]
        if args.plan:
            print(json.dumps(specs, indent=2))
            return
        fetch_contextbench.fetch(verify_only=True, vocabulary=True)
    except (OSError, ValueError) as failure:
        parser.error(str(failure))
    import modal  # Installed on the caller; the one package installed is bubblewrap, in the image's build below.
    import modal_score  # Import the remote function by module name from the explicitly mounted source.
    app = modal.App("halo-score")
    # Halo's vLLM image has no bubblewrap, the only cell mode gVisor allows: apt puts /usr/bin/bwrap in, unpinned, at build time.
    # Modal refuses a build step after add_local_*, so this comes first. The image's ENTRYPOINT is vLLM, which rejects Modal's
    # `python -m modal._container_entrypoint` arguments; run_container starts vLLM itself.
    image = modal.Image.from_registry(IMAGE).apt_install("bubblewrap").entrypoint([]).env(
        {"PYTHONPATH": "/repo", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1"})
    for source in sorted(ROOT.glob("*.py")):
        if not source.name.startswith("test_"):
            image = image.add_local_file(source, f"/repo/{source.name}")
    for relative in ("contextbench.json", "split.json", "wording/general-recipe.json"):
        image = image.add_local_file(ROOT / relative, f"/repo/{relative}")
    pin = json.loads((ROOT / "contextbench.json").read_text())
    for relative in [*pin["files"], fetch_contextbench.VOCABULARY]:
        image = image.add_local_file(ROOT / ".contextbench" / relative, f"/repo/.contextbench/{relative}")
    for arm in arms:
        if arm != "base":
            for relative in ("adapter_config.json", adapter.WEIGHTS):
                image = image.add_local_file(adapters[arm] / relative, f"/adapters/{arm}/{relative}")
    workers = [(spec, app.function(name=f"score-{index}", image=image, gpu=args.gpu, timeout=args.timeout + 60,
                                   cpu=16, memory=32768, ephemeral_disk=spec["ephemeral_disk_mib"], max_containers=1,
                                   include_source=False)(modal_score.run_container)) for index, spec in enumerate(specs)]
    args.out.mkdir(parents=True)
    failures = []
    with app.run():
        for spec, remote in workers:
            result = remote.remote(args.model, spec, args.timeout)
            (args.out / ("server-" + "-".join(spec["arms"]) + ".log")).write_bytes(result["log"])
            for label, files in result["rows"].items():
                if not files:
                    continue
                out = args.out / label
                out.mkdir(parents=True)
                for relative in FILES:
                    if relative in files:
                        (out / relative).write_bytes(files[relative])
            failures.extend(f"{row['label']}: exit {row['exit_code']}" for row in result["statuses"] if row["exit_code"])
            if result["error"]:
                failures.append(result["error"])
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
