#!/usr/bin/env bash
# Scores a model on split tasks or the judges' fresh tasks: a container server (vLLM, or llama.cpp with --gguf), a vLLM server at --url or a provider's model at --url with --api-model, then score.py against it.
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "$0")" && pwd)
usage() {
    echo "Usage: $0 --install INSTALLED-FOLDER [--mode baseline|context] [--wording FILE, context mode]
    [--temperature T, default 0] [--sample-seed S, default 0] [--adapter LORA-FOLDER]
    [--gguf MODEL-FILE-OR-FIRST-SHARD [--n-cpu-moe LAYERS, default 0]] [--split development|held_out|train, default development]
    [--only FAMILY:SEED, a task of the split] [--url https://HOST[:PORT], a vLLM server already up in place of one started here;
    needs HF_TOKEN set for that one command] [--api-model ID --key NAME --cap USD [--prices IN OUT], with --url
    https://HOST[:PORT]/PATH: a provider's model at its OpenAI-compatible base URL, the key in the variable NAME, set for that
    one command; a spend cap, and USD per 1M input and output tokens if its replies report no cost]
    [--thinking, context mode: the chat template's thinking on] [--reasoning-effort LEVEL, thinking-on API only, default high]
    [--seed S [--per-family N, default 1], the judges' fresh tasks in context mode, without --split or --only]
    [--genbench PREPARED-DATA, greedy thinking-off vLLM: GPQA Diamond and LiveCodeBench instead of ContextBench
    [--genbench-ids FILE, a JSON list of its problem ids: score only those]]
    [new-output-folder]" >&2
    exit 2
}
INSTALL= MODE=baseline WORDING= TEMPERATURE= SAMPLE_SEED= ADAPTER= GGUF= N_CPU_MOE= SPLIT= ONLY= URL=
API_MODEL= KEY= CAP= PRICE_IN= PRICE_OUT= THINKING= REASONING_EFFORT=
GENBENCH= GENBENCH_IDS= SEED= PER_FAMILY= MODE_SET=
while (( $# )); do
    case $1 in
        --install) (( $# > 1 )) && [[ -n $2 ]] || usage; INSTALL=$2; shift 2 ;;
        --mode) (( $# > 1 )) || usage; MODE=$2; MODE_SET=1; shift 2 ;;
        --wording) (( $# > 1 )) && [[ -n $2 ]] || usage; WORDING=$2; shift 2 ;;
        --temperature) (( $# > 1 )) && [[ $2 =~ ^[0-9]+(\.[0-9]+)?$ ]] || usage; TEMPERATURE=$2; shift 2 ;;
        --sample-seed) (( $# > 1 )) && [[ $2 =~ ^[0-9]{1,18}$ ]] || usage; SAMPLE_SEED=$2; shift 2 ;;
        --adapter) (( $# > 1 )) && [[ -n $2 ]] || usage; ADAPTER=$2; shift 2 ;;
        --gguf) (( $# > 1 )) && [[ -n $2 ]] || usage; GGUF=$2; shift 2 ;;
        --n-cpu-moe) (( $# > 1 )) && [[ $2 =~ ^(0|[1-9][0-9]{0,2})$ ]] || usage; N_CPU_MOE=$2; shift 2 ;;
        --split) (( $# > 1 )) && [[ $2 == development || $2 == held_out || $2 == train ]] || usage; SPLIT=$2; shift 2 ;;
        --only) (( $# > 1 )) && [[ $2 =~ ^[a-z_]+:[0-9]{1,18}$ ]] || usage; ONLY=$2; shift 2 ;;
        --seed) (( $# > 1 )) && [[ $2 =~ ^[+-]?[0-9]+$ ]] || usage; SEED=$2; shift 2 ;;
        --per-family) (( $# > 1 )) && [[ $2 =~ ^[1-9][0-9]*$ ]] || usage; PER_FAMILY=$2; shift 2 ;;
        --url) (( $# > 1 )) && [[ -n $2 ]] || usage; URL=$2; shift 2 ;;
        --api-model) (( $# > 1 )) && [[ $2 =~ ^[A-Za-z0-9._:/@+-]+$ ]] || usage; API_MODEL=$2; shift 2 ;;
        --key) (( $# > 1 )) && [[ $2 =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || usage; KEY=$2; shift 2 ;;
        --cap) (( $# > 1 )) && [[ $2 =~ ^[0-9]+(\.[0-9]+)?$ ]] || usage; CAP=$2; shift 2 ;;
        --prices) (( $# > 2 )) && [[ $2 =~ ^[0-9]+(\.[0-9]+)?$ && $3 =~ ^[0-9]+(\.[0-9]+)?$ ]] || usage
            PRICE_IN=$2 PRICE_OUT=$3; shift 3 ;;
        --thinking) THINKING=1; shift ;;
        --genbench) (( $# > 1 )) && [[ -n $2 ]] || usage; GENBENCH=$(realpath -m -- "$2"); shift 2 ;;
        --genbench-ids) (( $# > 1 )) && [[ -n $2 ]] || usage; GENBENCH_IDS=$(realpath -m -- "$2"); shift 2 ;;
        --reasoning-effort) (( $# > 1 )) && [[ $2 =~ ^(none|minimal|low|medium|high|xhigh|max)$ ]] || usage
            REASONING_EFFORT=$2; shift 2 ;;
        -*) usage ;;
        *) break ;;
    esac
done
[[ -z $SEED || ( -z $SPLIT$ONLY$GENBENCH && ( -z $MODE_SET || $MODE != baseline ) ) ]] \
    || { echo "--seed cannot be combined with --split, --only, --genbench or --mode baseline" >&2; exit 2; }
[[ -z $PER_FAMILY || -n $SEED ]] || { echo "--per-family requires --seed and is at least 1" >&2; exit 2; }
[[ -z $SEED || -n $MODE_SET ]] || MODE=context
(( $# <= 1 )) && [[ -n $INSTALL && ( $MODE == baseline || $MODE == context ) ]] && [[ -z $WORDING || $MODE == context ]] \
    && [[ -z $N_CPU_MOE || -n $GGUF ]] && [[ -z $THINKING$API_MODEL || $MODE == context ]] \
    && [[ ( -n $API_MODEL && -n $KEY && -n $CAP ) || -z $API_MODEL$KEY$CAP$PRICE_IN ]] || usage
[[ -z $REASONING_EFFORT || ( -n $THINKING && -n $API_MODEL ) ]] \
    || { echo "--reasoning-effort requires --thinking on the API route (--api-model)" >&2; exit 2; }
[[ $REASONING_EFFORT != none ]] || { echo "--thinking requires reasoning: --reasoning-effort none is refused" >&2; exit 2; }
[[ -z $GENBENCH || ( $MODE == baseline && -z $WORDING$TEMPERATURE$SAMPLE_SEED$GGUF$SPLIT$ONLY$URL$API_MODEL$THINKING ) ]] \
    || { echo "--genbench uses the local vLLM route, greedy and thinking off, without ContextBench options" >&2; exit 2; }
[[ -z $GENBENCH_IDS || -n $GENBENCH ]] || { echo "--genbench-ids requires --genbench" >&2; exit 2; }
[[ -z $GENBENCH ]] || env -i "PATH=$PATH" PYTHONDONTWRITEBYTECODE=1 python3 -S "$ROOT/genbench.py" validate --data "$GENBENCH"
[[ -z $THINKING || ( -z $GGUF && ( -z $URL || -n $API_MODEL ) ) ]] || { echo "--thinking goes with a vLLM server this run starts or" \
    "--api-model: the llama.cpp route renders thinking off, and a server at a URL renders with its own switch" >&2; exit 2; }
# --url takes a vLLM server that is already up, as it is, or with --api-model a provider's model at its base URL. The refusals never
# print the URL (it may hold a user and a password), and the key is only ever asked for by name (HF_TOKEN, or the --key a provider's
# run names): it is in this script's environment, set for this one command, and its value is expanded nowhere.
[[ -z $URL || -z $GGUF ]] || { echo "--url is a vLLM server already up; it cannot go with --gguf or --n-cpu-moe (which needs it)" >&2; exit 2; }
[[ -z $API_MODEL || ( -n $URL && -z $ADAPTER ) ]] \
    || { echo "--api-model is a provider's model at --url; it cannot go without one, or with --adapter" >&2; exit 2; }
if [[ -n $API_MODEL ]]; then
    [[ $URL =~ ^https://[A-Za-z0-9.-]+(:[0-9]{1,5})?(/[A-Za-z0-9._~-]+)*/?$ ]] \
        || { echo "--url is https://HOST[:PORT][/PATH], with no user, password, query or fragment" >&2; exit 2; }
else
    [[ -z $URL || $URL =~ ^https://[A-Za-z0-9.-]+(:[0-9]{1,5})?$ ]] \
        || { echo "--url is https://HOST[:PORT], with no user, password, path, query or fragment" >&2; exit 2; }
fi
KEY=${KEY:-HF_TOKEN}
[[ -z $URL || -n ${!KEY:+set} ]] || { echo "--url needs $KEY set for this one command" >&2; exit 1; }
ENDPOINT=${URL:-http://127.0.0.1:8000}
N_CPU_MOE=${N_CPU_MOE:-0}
OUT=${1:-"$ROOT/.runs/base-$(date -u +%Y%m%dT%H%M%SZ)"}
if [[ -e "$OUT" ]]; then echo "Output folder already exists: $OUT" >&2; exit 1; fi
[[ -z $WORDING || -f $WORDING ]] || { echo "The wording is not a regular file: $WORDING" >&2; exit 1; }
[[ -z $GENBENCH_IDS || -f $GENBENCH_IDS ]] || { echo "The ids list is not a regular file: $GENBENCH_IDS" >&2; exit 1; }

# --install is a folder an earlier run built: the Python that scores (tiktoken for ContextBench's budget count, transformers
# for the model's own tokenizer) and tiktoken's vocabulary. It is used offline and read-only, where it is (uv wrote absolute
# paths into it), and the new run folder must not sit inside it. The servers are containers: nothing of it is served.
VOCAB=$(sed -n 's/^ *"url": "\(.*\)",$/\1/p' "$ROOT/contextbench.json" | tr -d '\n' | sha1sum | cut -d' ' -f1)  # tiktoken's cache name for the vocabulary's URL, which contextbench.json pins once
INSTALL=$(realpath -m -- "$INSTALL")
[[ $(realpath -m -- "$OUT")/ != "$INSTALL"/* ]] \
    || { echo "Output folder is inside the installed folder: $OUT" >&2; exit 1; }
for file in tools/vllm/bin/python "tiktoken/$VOCAB"; do
    [[ -e "$INSTALL/$file" ]] || { echo "The installed folder lacks $file: $INSTALL" >&2; exit 1; }
done

# --adapter serves the same base with a LoRA adapter. Its folder is used where it is, read-only: adapter.py reads its config
# and weights and refuses, before anything is made, a folder the server cannot serve. vLLM serves it through its own LoRA
# support, which takes a LoRA of the served revision at or below adapter.py's MAX_RANK, read by vllm_settings.py.
# The name below is adapter.py's NAME. With --gguf, llama.cpp's own converter makes it a
# GGUF LoRA in the run folder over the config of the base it names, which must be under HALO_MODEL_ROOT, and llama-server
# loads it with --lora (see "The llama.cpp adapter route" in the README). One root for every reader, whatever directory
# the caller is in: the absolute one.
ADAPTER_NAME=halo-adapter
[[ -z ${HALO_MODEL_ROOT:-} ]] || HALO_MODEL_ROOT=$(realpath -m -- "$HALO_MODEL_ROOT")
if [[ -n $ADAPTER ]]; then
    ADAPTER=$(env -i "PATH=$PATH" PYTHONDONTWRITEBYTECODE=1 ${GGUF:+${HALO_MODEL_ROOT:+"HALO_MODEL_ROOT=$HALO_MODEL_ROOT"}} \
        python3 -S "$ROOT/adapter.py" "$ADAPTER" ${GGUF:+llama.cpp})
    [[ $(realpath -m -- "$OUT")/ != "$ADAPTER"/* ]] \
        || { echo "Output folder is inside the adapter folder: $OUT" >&2; exit 1; }
    [[ -z $GGUF || $(realpath -m -- "$OUT") != *[:,]* ]] \
        || { echo "Output folder has a : or a , in its path, which docker's mount of the GGUF LoRA cannot take: $OUT" >&2; exit 1; }
fi

# The server is a container, and one `docker run` starts either kind, pinned by digest.
# vllm_settings.py owns the shared vLLM command and recorded settings.
# The default is vLLM v0.35.0 (CUDA 13.2.1, sm_120, Dec 8) serving Qwen3.5-4B: it serves a LoRA as an adapter of the
# base from v0.33 (before it, a LoRA trained on the text-only class was served as the base with no error), and adapter.py
# checks that it applies. The model folder, `$HALO_MODEL_ROOT/<model>/<revision>/`, is mounted read-only; token_count.py
# refuses, before anything is made, one the container cannot load or whose chat template does not read the thinking
# switch. DTYPE, KV_TYPE, TOOL_PARSER and CHAT_KWARGS are what the server is started with and what every row records
# (`auto` is the model's own dtype). Qwen3.5 writes its tool calls as XML, which `qwen3_coder` reads (see the README).
VLLM_IMAGE=vllm/vllm-openai@sha256:d1fdd7c61c747b95f00d537e5209733025e207e32b6af81ab3028ccf424cbef0
# This emits shell-quoted values and arrays from the one definition used by Modal too.
VLLM_SETTINGS=$(env -i "PATH=$PATH" PYTHONDONTWRITEBYTECODE=1 python3 -S "$ROOT/vllm_settings.py" \
    --image "$VLLM_IMAGE" ${THINKING:+--thinking} ${ADAPTER:+--adapter /adapter})
eval "$VLLM_SETTINGS"
# --gguf serves a GGUF model with llama.cpp's own server instead, in the CUDA 13 image (tag server-cuda13-b13043, Dec 7). The
# model's folder is mounted read-only; gguf_files.py refuses, before anything is made, a model the container cannot load
# or whose chat template does not read the thinking switch (see "A llama.cpp server" in the README). KV_TYPE is the
# cache's type for keys and values, and what every row records.
LLAMA_IMAGE=ghcr.io/ggml-org/llama.cpp@sha256:9f64fc941b0ab89ce3e9a81c18b6ebcf868e08bc476f9a33561ec2dffe00dc0f
if [[ -n $GGUF ]]; then
    KV_TYPE=f16
    GGUF=$(env -i "PATH=$PATH" PYTHONDONTWRITEBYTECODE=1 python3 -S "$ROOT/gguf_files.py" "$GGUF")
    [[ $(realpath -m -- "$OUT")/ != "$(dirname -- "$GGUF")"/* ]] \
        || { echo "Output folder is inside the model's folder: $OUT" >&2; exit 1; }
else
    KV_TYPE=$VLLM_KV_TYPE
    MODEL_DIR=$(env -i "PATH=$PATH" PYTHONDONTWRITEBYTECODE=1 ${HALO_MODEL_ROOT:+"HALO_MODEL_ROOT=$HALO_MODEL_ROOT"} \
        python3 -S "$ROOT/token_count.py")
    [[ $(realpath -m -- "$OUT")/ != "$MODEL_DIR"/* ]] \
        || { echo "Output folder is inside the model's folder: $OUT" >&2; exit 1; }
fi

mkdir -- "$OUT"
OUT=$(cd -- "$OUT" && pwd)
LORA=${GGUF:+${ADAPTER:+$OUT/adapter/adapter.gguf}}  # The GGUF LoRA adapter.py makes, which llama-server loads.
exec > "$OUT/run.log" 2>&1
echo "Run directory: $OUT"
echo "Installed folder: $INSTALL (offline); score mode: $MODE"
[[ -z $SPLIT ]] || echo "Split: $SPLIT (held_out is scored for evaluation only, never trained on)"
[[ -z $SEED ]] || echo "Evaluation seed: $SEED; tasks per family: ${PER_FAMILY:-1}"
[[ -z $ADAPTER || -n $LORA ]] || echo "Adapter: $ADAPTER (LoRA, served as $ADAPTER_NAME, read-only)"
[[ -z $LORA ]] || echo "Adapter: $ADAPTER (LoRA, converted to $LORA, which llama-server loads with --lora, read-only)"
[[ -z $GGUF ]] || echo "Model: $GGUF (llama.cpp $LLAMA_IMAGE, read-only; $N_CPU_MOE layers' experts on the CPU, $KV_TYPE KV cache)"
[[ -z $URL || -n $API_MODEL ]] || echo "Server: $URL (vLLM, already up and not started here: its image, dtype, KV cache and tool parser are not read). Tokenizer and chat template: $MODEL_DIR (read-only)"
[[ -z $API_MODEL ]] || echo "Server: $URL (a provider's OpenAI-compatible API: model $API_MODEL, its key in $KEY; spend cap USD $CAP${PRICE_IN:+, USD $PRICE_IN and $PRICE_OUT per 1M input and output tokens}). The window is counted in the tokens of the tokenizer and chat template at $MODEL_DIR (read-only)"
[[ -z $THINKING ]] || echo "Thinking: on (the chat template's switch; the reply cap and the reserve are halo.THINKING_RESERVE)"
[[ -z $API_MODEL || -z $THINKING ]] || echo "Reasoning effort: ${REASONING_EFFORT:-high} (asked on every API chat request)"
[[ -n $GGUF || -n $URL ]] || echo "Model: $MODEL_DIR (vLLM $VLLM_IMAGE, read-only; $DTYPE, $KV_TYPE KV cache, tool parser $TOOL_PARSER, chat template kwargs $CHAT_KWARGS)"
if [[ -n $WORDING ]]; then  # The run folder keeps the wording it ran; score.py reads this copy.
    cp -- "$WORDING" "$OUT/wording.json"
    sha=$(sha256sum "$OUT/wording.json")
    echo "Wording: $WORDING, copied to $OUT/wording.json; sha256 ${sha%% *}"
fi

# Every network/model process gets a fresh HOME and no inherited credentials,
# proxy, endpoint, package-index or token settings. All caches stay in this run. Every one reads offline:
# the vocabulary is copied in, so tiktoken never has a reason to write the install.
mkdir -- "$OUT/home" "$OUT/tmp" "$OUT/tiktoken"
cp -- "$INSTALL/tiktoken/$VOCAB" "$OUT/tiktoken/"
clean=(env -i "PATH=$PATH" "HOME=$OUT/home" "LANG=C.UTF-8"
    PYTHONDONTWRITEBYTECODE=1 "TMPDIR=$OUT/tmp" "TIKTOKEN_CACHE_DIR=$OUT/tiktoken"
    "HF_HOME=$OUT/huggingface" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
    HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 "XDG_CACHE_HOME=$OUT/cache" CUDA_VISIBLE_DEVICES=0)
# score.py loads the model's tokenizer from the same folder; with a GGUF LoRA, adapter.py and score.py read the base's config there.
[[ -n $GGUF && -z $ADAPTER ]] || clean+=("HALO_MODEL_ROOT=$HALO_MODEL_ROOT")

# Cooperate with the card's existing lock; keep it only for this job. Its holder is this script alone: `run` closes fd 9
# for every process the script starts, so the server's children, which can outlive the server, never hold it. A run at a
# --url uses no card of ours, so it holds no lock, reads no GPU and starts no server.
if [[ -z $URL ]]; then
    exec 9>/tmp/trn-5090.lock
    flock -n 9 || { echo "The 5090 lock is held; refusing to start."; exit 1; }
fi
run() { "${clean[@]}" "$@" 9>&-; }
# `run_keyed` is `run` with the key: under --url, the variable KEY names (HF_TOKEN, or a provider's --key) from this script's own
# environment, under that name, and only to the calls that ask the server (the readiness wait, the adapter check and the score;
# a provider's run has only the score). Without --url it is `run`, and the clean environment has no key. Its environment is built by unsetting, so the key is inherited and never expanded: it is
# on no command line (`env`'s included) and in no `bash -x` trace. Every exported name and every function (an imported one is
# exported too) but the key goes, then `clean`'s own words (`env -i` and NAME=VALUE, none secret) are exported; a readonly name
# (an inherited SHELLOPTS) cannot be unset, and stays.
run_keyed() (
    if [[ -n $URL ]]; then
        for name in $(compgen -e); do [[ $name == "$KEY" ]] || unset -v "$name" 2>/dev/null || :; done
        for name in $(compgen -A function); do unset -f "$name"; done
        export "${clean[@]:2}"
        exec "$@" 9>&-
    fi
    run "$@"
)
check_gpu() {
run nvidia-smi -q -x > "$1"
run python3 -S - "$1" <<'PY'
import sys
import xml.etree.ElementTree as ET
gpus = ET.parse(sys.argv[1]).getroot().findall('gpu')
if len(gpus) != 1 or 'RTX 5090' not in gpus[0].findtext('product_name', ''):
    raise SystemExit('Expected exactly one RTX 5090')
gpu = gpus[0]
for process in gpu.findall('processes/process_info'):
    memory = process.findtext('used_memory')
    if (process.findtext('type') in ('C', 'C+G')
            and memory != 'N/A' and int(memory.split()[0]) >= 256):
        raise SystemExit('Compute process uses at least 256 MiB; refusing to start')
if int(gpu.findtext('fb_memory_usage/total').split()[0]) < 31000:
    raise SystemExit('Expected the 32 GB card')
PY
}
[[ -n $URL ]] || check_gpu "$OUT/gpu-before.xml"

cd -- "$ROOT"
run python3 -S fetch_contextbench.py --verify-only
# A wording that does not apply refuses here, before the server's minutes of start-up.
[[ -z $WORDING ]] || run python3 -S -c 'import sys, context_env; context_env.use_wording(sys.argv[1])' "$OUT/wording.json"
[[ -z $ONLY ]] || run python3 -S -c 'import score, sys; score.split_task(*sys.argv[1:])' "$ONLY" ${SPLIT:+"$SPLIT"}
PYTHON="$INSTALL/tools/vllm/bin/python"
run "$PYTHON" - <<'PY'
from importlib.metadata import version
from score import encoder_name
assert version('tiktoken') == '0.12.0'
assert version('transformers') == '4.55.2'
assert version('tokenizers') == '0.21.1'
assert encoder_name() == 'tiktoken:o200k_base', 'Official budget tokenizer unavailable'
PY
# With --adapter and --gguf, the GGUF LoRA: llama.cpp's pinned converter (verified first) run by the install's Python, offline,
# and the run refused unless every target of the adapter lands on a tensor of the model (see "The llama.cpp adapter route").
[[ -z $LORA ]] || run python3 -S "$ROOT/adapter.py" --convert "$PYTHON" "$ADAPTER" "$GGUF" "$OUT/adapter"

# Refuse an existing listener, so readiness cannot accept somebody else's server. It asks what that means: does anything
# listen there? (A bind fails on the TIME_WAIT connections docker's proxy leaves at the port for up to a minute after a run.)
[[ -n $URL ]] || run python3 -S - <<'PY'
import socket
with socket.socket() as sock:
    sock.settimeout(5)
    if sock.connect_ex(('127.0.0.1', 8000)) == 0:
        raise SystemExit('Something already listens at the server port; refusing to start')
PY

server_pid= CONTAINER=
cleanup() {
    status=$?
    trap - EXIT
    if [[ -n "$server_pid" ]]; then
        # The container by its exact name (it is removed when it stops, --rm). Then the process started, by its recorded
        # pid: the `docker run` client, which forwards the stop even when this TERM came before the container existed
        # and `docker stop` found nothing.
        run docker stop "$CONTAINER" || true
        kill -TERM "$server_pid" 2>/dev/null || true
        wait "$server_pid" || true
    fi
    echo "Run exit status: $status"
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

[[ -n $URL ]] || check_gpu "$OUT/gpu-launch.xml"
WINDOW=$(run python3 -S -c 'from halo import WINDOW; print(WINDOW)')
# Published to loopback only; inside the container the server listens on all its interfaces (8080, both kinds). One slot,
# so the whole window is the one request's. `--pull never`: an image that is not here is an error, not a download.
# llama-server, unless told `--no-prefill-assistant`, takes a trailing assistant message out of the list as a prefill before
# the template runs: the 27B's template then got an empty list from a count of one reply row (HTTP 500), and a count of a list
# ending in a reply counted its text alone, a few tokens under vLLM's. With the flag the reply is a full message, as in vLLM.
# At a --url there is no server to start and nothing to say of how it was started: the score is told none of it, and its rows say None.
if [[ -n $URL ]]; then
    served=()
elif [[ -n $GGUF ]]; then
    CONTAINER=halo-llama-${OUT##*/}-$$
    server=(-v "$(dirname -- "$GGUF"):/models:ro" ${LORA:+-v "${LORA%/*}:/lora:ro"} "$LLAMA_IMAGE"
        -m "/models/$(basename -- "$GGUF")" --host 0.0.0.0 --port 8080 -c "$WINDOW" -np 1 --jinja --no-prefill-assistant
        -ngl 99 --flash-attn on --cache-type-k "$KV_TYPE" --cache-type-v "$KV_TYPE" --seed "${SAMPLE_SEED:-0}"
        ${LORA:+--lora "/lora/${LORA##*/}"})
    (( N_CPU_MOE == 0 )) || server+=(--n-cpu-moe "$N_CPU_MOE")
    served=(--gguf "$GGUF" --llama-image "$LLAMA_IMAGE" --n-cpu-moe "$N_CPU_MOE" --kv-type "$KV_TYPE")
else
    # Our uid, no capability, no new privilege; the model and the adapter read-only; Hugging Face offline; every cache
    # under the container's /tmp, which goes with the container. The vLLM flags: the vision tower is not built; thinking is
    # off in every chat template render, the server's count included; Qwen3.5's XML tool calls are parsed; the rest is
    # the launcher's own (one sequence, the whole window, no CUDA graphs). Shared memory is the container's own, 8 GB, as
    # vLLM's container notes advise; `--ipc=host` would share the host's, and the isolation stays.
    CONTAINER=halo-vllm-${OUT##*/}-$$
    server=(--user "$(id -u):$(id -g)" --cap-drop ALL --security-opt no-new-privileges --shm-size 8g
        -v "$MODEL_DIR:/model:ro" ${ADAPTER:+-v "$ADAPTER:/adapter:ro"}
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1
        -e HOME=/tmp/home -e XDG_CACHE_HOME=/tmp/cache -e XDG_CONFIG_HOME=/tmp/config -e HF_HOME=/tmp/hf
        -e VLLM_CACHE_ROOT=/tmp/vllm-cache -e VLLM_CONFIG_ROOT=/tmp/vllm-config
        -e TRITON_CACHE_DIR=/tmp/triton -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor
        --entrypoint vllm "$VLLM_IMAGE" "${VLLM_COMMAND[@]:1}")
    served=("${VLLM_RECORDED[@]}")
fi
CONTAINER=${CONTAINER//[^A-Za-z0-9_.-]/_}  # A run folder's name can hold characters docker's names refuse.
if [[ -z $URL ]]; then
    # In the background by `env`, not the function `run`, so the recorded pid is the `docker run` client's own.
    "${clean[@]}" docker run --rm --gpus all --pull never --name "$CONTAINER" -p 127.0.0.1:8000:8080 "${server[@]}" \
        9>&- > "$OUT/server.log" 2>&1 &
    server_pid=$!
    echo "Server PID: $server_pid"
    echo "Container: $CONTAINER"  # So a run killed hard can be stopped by hand: docker stop NAME.
fi

# The wait asks `LocalModel` (which sends the key to an https URL) for /health; a server this run started that is gone ends it,
# and a server that refuses the key, or whose certificate fails verification, ends it at once, for no wait makes either right.
# A provider's API has no /health to ask: its first request is the score's.
[[ -n $API_MODEL ]] || run_keyed python3 -S - "$ENDPOINT" ${server_pid:+"$server_pid"} <<'PY'
import os
import ssl
import sys
import time
from local_model import LocalModel
server = LocalModel(sys.argv[1], model=None)
deadline = time.monotonic() + 1800
while time.monotonic() < deadline:
    if sys.argv[2:]:
        try:
            os.kill(int(sys.argv[2]), 0)
        except ProcessLookupError:
            raise SystemExit('server exited before ready; inspect server.log; no retry')
    try:
        status = server.fetch('/health', timeout=2)[0]
    except ssl.SSLCertVerificationError as error:
        raise SystemExit(f"The server's certificate failed verification ({error}); no retry")
    except OSError:
        status = None
    if status == 200:
        break
    if status in (401, 403):
        raise SystemExit(f'The server refused the key (HTTP {status}); no retry')
    time.sleep(1)
else:
    raise SystemExit('Server startup timed out' + ('; inspect server.log' if sys.argv[2:] else '') + '; no retry')
PY
# An adapter the server serves as the base would score the base under the adapter's name, and the server says nothing:
# the launcher asks it before any task, and refuses unless a token's log-probability differs (see "Scoring a LoRA adapter").
if [[ -n $ADAPTER ]]; then
    ADAPTER_CHECK=$(run_keyed python3 -S "$ROOT/adapter.py" --check "$ENDPOINT" ${GGUF:+llama.cpp})
    echo "Adapter check: $ADAPTER_CHECK"
fi
if [[ -n $GENBENCH ]]; then
    run "$PYTHON" genbench.py run --data "$GENBENCH" "${served[@]}" \
        ${ADAPTER:+--adapter "$ADAPTER" --adapter-check "$ADAPTER_CHECK"} ${GENBENCH_IDS:+--ids "$GENBENCH_IDS"} --out "$OUT/score"
else
run_keyed "$PYTHON" score.py --mode "$MODE" ${WORDING:+--wording "$OUT/wording.json"} \
    ${ADAPTER:+--adapter "$ADAPTER" --adapter-check "$ADAPTER_CHECK"} ${LORA:+--adapter-gguf "$LORA"} ${TEMPERATURE:+--temperature "$TEMPERATURE"} \
    ${SAMPLE_SEED:+--sample-seed "$SAMPLE_SEED"} "${served[@]}" ${URL:+--endpoint "$URL"} ${SPLIT:+--split "$SPLIT"} \
    ${ONLY:+--only "$ONLY"} ${THINKING:+--thinking} ${API_MODEL:+--api-model "$API_MODEL" --key "$KEY" --cap "$CAP"} \
    ${SEED:+--seed "$SEED"} ${PER_FAMILY:+--per-family "$PER_FAMILY"} \
    ${REASONING_EFFORT:+--reasoning-effort "$REASONING_EFFORT"} \
    ${PRICE_IN:+--prices "$PRICE_IN" "$PRICE_OUT"} --out "$OUT/score"
fi
