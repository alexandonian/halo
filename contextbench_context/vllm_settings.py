"""One vLLM command and its scorer metadata, shared by the shell and Modal launchers.

Keep serving changes here: server_command and recorded_flags describe the same settings.
The shell interface emits quoted assignments; importing this module starts nothing.
"""

import argparse
import hashlib
import json
import shlex

from adapter import MAX_RANK, NAME
from halo import WINDOW

DTYPE = "bfloat16"
KV_TYPE = "auto"
TOOL_PARSER = "qwen3_coder"
MAX_SEQS = 1
GPU_MEMORY = "0.80"
MODAL_GPU_MEMORY = "0.90"
MAX_BATCHED_TOKENS = 2048
MODAL_MAX_BATCHED_TOKENS = 16384


def chat_kwargs(thinking=False):
    return json.dumps({"enable_thinking": thinking})


def server_command(model, *, adapters=(), thinking=False, reasoning=False, host="0.0.0.0",
                   max_seqs=MAX_SEQS, gpu_memory=None, modal=False, enforce_eager=False):
    """The image's executable and arguments, without Docker or Modal transport settings."""
    gpu_memory = gpu_memory or (MODAL_GPU_MEMORY if modal else GPU_MEMORY)
    return ["vllm", "serve", str(model), "--host", host, "--port", "8080", "--language-model-only",
            "--dtype", DTYPE, "--kv-cache-dtype", KV_TYPE, "--max-model-len", str(WINDOW),
            "--gpu-memory-utilization", str(gpu_memory), "--max-num-seqs", str(max_seqs), "--max-num-batched-tokens",
            str(MODAL_MAX_BATCHED_TOKENS if modal else MAX_BATCHED_TOKENS),
            "--enable-chunked-prefill", *(["--enforce-eager"] if enforce_eager or not modal else []), "--generation-config", "vllm", "--seed", "0",
            "--default-chat-template-kwargs", chat_kwargs(thinking), "--enable-auto-tool-choice",
            "--tool-call-parser", TOOL_PARSER, *(["--reasoning-parser", "qwen3"] if thinking or reasoning else []),
            *(["--enable-lora", "--max-lora-rank", str(MAX_RANK), "--max-loras", str(len(adapters)),
               "--lora-modules", *(f"{name}={path}" for name, path in adapters)] if adapters else [])]


def server_record(argv):
    """Hash the exact argv as compact UTF-8 JSON, and name the engine's throughput settings."""
    value = lambda flag: argv[argv.index(flag) + 1]
    return {"server_argv_sha256": hashlib.sha256(json.dumps(argv, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest(),
            "cuda_graphs": "--enforce-eager" not in argv, "max_num_batched_tokens": int(value("--max-num-batched-tokens")),
            "max_num_seqs": int(value("--max-num-seqs")), "gpu_memory_utilization": float(value("--gpu-memory-utilization"))}


def recorded_flags(image, thinking=False):
    """The flags score.py records on every task and summary row."""
    return ["--vllm-image", image, "--dtype", DTYPE, "--kv-type", KV_TYPE, "--tool-parser", TOOL_PARSER,
            "--chat-template-kwargs", chat_kwargs(thinking)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--adapter")
    args = parser.parse_args()
    for name, value in {"DTYPE": DTYPE, "TOOL_PARSER": TOOL_PARSER, "CHAT_KWARGS": chat_kwargs(args.thinking),
                        "VLLM_KV_TYPE": KV_TYPE}.items():
        print(f"{name}={shlex.quote(value)}")
    print("VLLM_COMMAND=(" + shlex.join(server_command("/model", adapters=[(NAME, args.adapter)] if args.adapter else [],
                                                   thinking=args.thinking)) + ")")
    print("VLLM_RECORDED=(" + shlex.join(recorded_flags(args.image, args.thinking)) + ")")
