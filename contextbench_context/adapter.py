"""A LoRA adapter folder, read and never written: the launcher checks it before it makes anything and
`score.py` records it on every row. vLLM serves the folder as it is; for llama.cpp, `convert` makes it a GGUF LoRA with
llama.cpp's own converter, fuses it where the base GGUF fuses its weights, and checks that every target lands on a tensor of
the base. `read` accepts the served model's pin; `applies` accepts its served adapter name, both defaulting to the shell
launcher's single arm. Once the server is up, `applies` asks it whether the adapter changes a reply at all. Stdlib only, so the
launcher's own `python3 -S` runs it, but for `fuse`, which the install's Python runs."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

import fetch_converter
import gguf_files
from local_model import LLAMA, read_server, LocalModel
from token_count import MODEL, REVISION, ROOT_VARIABLE

NAME = "halo-adapter"  # What vLLM serves it as, and the `model` of every request that wants it.
MAX_RANK = 64  # What vLLM is started with (`--max-lora-rank`).
WEIGHTS = "adapter_model.safetensors"
LORA = "adapter.gguf"  # The GGUF LoRA `convert` writes, which llama.cpp is started with (`--lora`).
# What every row records without one: the adapter's path, its weights' sha256, the GGUF LoRA's and what `applies` measured.
NO_ADAPTER = {"adapter": None, "adapter_sha256": None, "adapter_gguf_sha256": None, "adapter_check": None}
CHECK_PROMPT = "Name the capital of France, then the capital of Italy."  # The one fixed prompt `applies` sends.
CHECK_TOKENS = 12  # Its greedy reply's length.
CHECK_MARGIN = 1e-4  # How far one token's log-probability must differ between the base and the adapter.


def base_folder(config):
    """Where the base an adapter was trained on is kept, `$HALO_MODEL_ROOT/<base_model_name_or_path>/<revision>/` as every
    model is: llama.cpp's converter reads the shape of the base from its config.json, and nothing else of it."""
    name, revision, root = config.get("base_model_name_or_path"), config.get("revision"), os.environ.get(ROOT_VARIABLE)
    if not (isinstance(name, str) and re.fullmatch(r"\w[\w.-]*/\w[\w.-]*", name)  # never a .. that leaves the root
            and isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision)):
        raise ValueError(f"The adapter names its base {name!r} at revision {revision!r}: llama.cpp's converter needs a hub id "
                         "and a revision, to find the base's config")
    if not root:
        raise ValueError(f"Set {ROOT_VARIABLE} to the folder that holds {name}/{revision}/, the base's config")
    folder = Path(os.path.abspath(root)) / name / revision
    if not (folder / "config.json").is_file():
        raise ValueError(f"{folder} has no config.json: llama.cpp's converter reads the shape of the adapter's base from it")
    return folder


def read(folder, check=None, *, engine="vllm", converted=None, model=MODEL, revision=REVISION):
    """The row fields of `folder`: its resolved path, the sha256 of its weights, that of the GGUF LoRA `converted` (llama.cpp's,
    None for vLLM) and `check`, what `applies` measured when the launcher ran it (None if nothing did). Refuses an adapter
    `engine`'s server cannot serve as one of its base: for vLLM, a LoRA of the pinned base at most MAX_RANK; for llama.cpp,
    a LoRA whose base's config is under the model root, scaled as llama.cpp scales it. Reads nothing but the config and
    the weights."""
    folder = Path(folder).resolve()
    try:
        config = json.loads((folder / "adapter_config.json").read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f"{folder} has no readable adapter_config.json: {error}") from error
    rank = config.get("r") if isinstance(config, dict) and config.get("peft_type") == "LORA" else None
    if type(rank) is not int or rank < 1:
        raise ValueError(f"{folder}'s adapter_config.json is not a LoRA (peft_type LORA with a whole-number r)")
    if engine == "vllm":
        base = config.get("base_model_name_or_path")
        if not isinstance(base, str) or not (base.rstrip("/").rsplit("/", 1)[-1] == revision
                                           or base == model and config.get("revision") == revision):
            raise ValueError(f"{folder} was trained on {base!r}, not on the served revision {revision}")
        if rank > MAX_RANK:
            raise ValueError(f"{folder}'s LoRA rank {rank} is above the {MAX_RANK} the server is started with")
        if ":" in str(folder) or "," in str(folder):  # Docker's `-v folder:/adapter:ro` splits on the first.
            raise ValueError(f"{folder} has a : or a , in its path, which docker's mount cannot take")
    else:
        if config.get("use_rslora") or config.get("alpha_pattern"):  # The converter writes one alpha; llama.cpp scales by it / r.
            raise ValueError(f"{folder} is scaled by rsLoRA or a per-module alpha, which llama.cpp's alpha / r is not")
        base_folder(config)
    if not (folder / WEIGHTS).is_file():
        raise ValueError(f"{folder} has no {WEIGHTS}")
    with (folder / WEIGHTS).open("rb") as weights:  # Hashed, never loaded.
        return {"adapter": str(folder), "adapter_sha256": hashlib.file_digest(weights, "sha256").hexdigest(),
                "adapter_gguf_sha256": None if converted is None else gguf_files.sha256(converted), "adapter_check": check}


def convert(python, folder, model, out):
    """`folder` as a GGUF LoRA, `out/adapter.gguf`, made by llama.cpp's own converter (the pinned one, verified first) run by
    `python` (the install's, which has torch), offline, over the base's config.json alone, copied to `out/base/` (beside
    it, the base's weights index would send the converter after weights it does not need), then fused where the base GGUF
    `model` holds two of its tensors as one (`fuse`, by the same `python`). Then `placed` checks it against `model`; what it
    counted is returned."""
    folder, out = Path(folder), Path(out)
    base = base_folder(json.loads((folder / "adapter_config.json").read_text()))
    fetch_converter.fetch(verify_only=True)
    (out / "base").mkdir(parents=True)
    shutil.copyfile(base / "config.json", out / "base" / "config.json")
    converter = fetch_converter.ROOT / fetch_converter.FOLDER / "convert_lora_to_gguf.py"
    if subprocess.run([python, str(converter), "--base", str(out / "base"), "--outfile", str(out / LORA), str(folder)]).returncode:
        raise ValueError("llama.cpp's converter stopped; its reason is above")
    fusion = subprocess.run([python, __file__, "--fuse", str(out / LORA), str(model), str(out / "base")],
                            stdout=subprocess.PIPE, text=True)
    if fusion.returncode:
        raise ValueError("The fusion of the GGUF LoRA stopped; its reason is above")
    return {"base": str(base), **placed(folder / WEIGHTS, out / LORA, model, json.loads(fusion.stdout))}


def fuse(lora, model, base):
    """The GGUF LoRA `lora` fused where the base GGUF `model` holds two tensors as one. llama.cpp's converter writes a model's
    two matmuls that read the same input as one tensor, [a; b] by rows (its table `_SHARED_INPUT_MERGES`), and a LoRA's as
    the two halves, which such a base does not have. Each such pair of halves becomes one pair on the merged tensor: A′ =
    [A_a; A_b] and B′ = blockdiag(c_a·B_a, c_b·B_b) with c_i = (r_a + r_b) / r_i (2 at one rank). llama.cpp scales a pair by
    the file's one alpha over that pair's rank (B's), so alpha/(r_a + r_b)·B′A′ = [alpha/r_a·B_a A_a; alpha/r_b·B_b A_b], the
    halves' own deltas, and the file's other pairs keep their scale. A lone half is its own A and its B with zero rows for
    the other half, at its rank. The halves are the converter's (after its own reorders) and f32, its default.
    Run by the install's Python: the table is the pinned converter's own class's for the architecture in `base` (the copied
    config), and the GGUFs are read and written by its gguf-py. `lora` is rewritten only if a pair fused. Returns {merged
    tensor: {half: its output width}}, what `placed` counts the fused pairs by."""
    converter = fetch_converter.ROOT / fetch_converter.FOLDER
    sys.path[:0] = [str(converter), str(converter / "gguf-py")]  # the pinned gguf-py before the install's own
    import gguf
    import numpy
    from conversion import ModelType, get_model_architecture, get_model_class
    hparams = json.loads((Path(base) / "config.json").read_text())  # what the converter reads, transformers not knowing it
    merges = getattr(get_model_class(get_model_architecture(hparams, ModelType.TEXT)), "_SHARED_INPUT_MERGES", ())
    held = {}
    for file in gguf_files.read(model, digest=False)["gguf"]:
        gguf_files.metadata(Path(model).parent / file["name"], held)
    reader = gguf.GGUFReader(lora)
    tensors = {tensor.name: tensor.data for tensor in reader.tensors}  # numpy's order: lora_a is rank × in, lora_b out × rank
    weight = lambda kind, block: gguf.TENSOR_NAMES[kind].format(bid=block) + ".weight"
    halves = {}  # {merged tensor: each part's half in the table's order, None where the LoRA has no pair}
    for stem in sorted({name.rpartition(".lora_")[0] for name in tensors}):
        block = re.match(r"blk\.(\d+)\.", stem)
        for merged, parts, _ in merges if block else ():
            names = [weight(part, block[1]) for part in parts]
            if stem in names and weight(merged, block[1]) in held:
                halves.setdefault(weight(merged, block[1]), [None] * len(parts))[names.index(stem)] = stem
    fused = {}
    for merged, parts in halves.items():
        a, b = ([tensors[f"{half}.lora_{kind}"] for half in parts if half] for kind in "ab")
        rank, column, blocks = sum(map(len, a)), 0, []
        for half in parts:  # each half's B times rank / its own rank, in its own columns; a half with no pair, zero rows
            block = numpy.zeros((len(tensors[f"{half}.lora_b"]) if half else held[merged][1] - sum(map(len, b)), rank),
                                numpy.float32)
            if half:
                own = tensors[f"{half}.lora_b"].shape[1]
                block[:, column:column + own] = tensors[f"{half}.lora_b"] * (rank / own)
                column += own
            blocks.append(block)
        fused[merged] = {"a": numpy.concatenate(a), "b": numpy.concatenate(blocks)}
    if fused:
        writer = gguf.GGUFWriter(f"{lora}.fused", reader.get_field(gguf.Keys.General.ARCHITECTURE).contents())
        for field in reader.fields.values():  # as gguf-py's own gguf_new_metadata copies them
            if field.name != gguf.Keys.General.ARCHITECTURE and not field.name.startswith("GGUF."):
                writer.add_key_value(field.name, field.contents(), field.types[0],
                                     field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None)
        first = {next(h for h in parts if h): merged for merged, parts in halves.items()}  # the merged pair goes where it was
        for tensor in reader.tensors:
            stem, _, kind = tensor.name.rpartition(".lora_")
            if stem in first:
                writer.add_tensor(f"{first[stem]}.lora_{kind}", fused[first[stem]][kind])
            elif not any(stem in parts for parts in halves.values()):
                writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        os.replace(f"{lora}.fused", lora)
    return {merged: {h: len(tensors[f"{h}.lora_b"]) for h in parts if h} for merged, parts in halves.items()}


def placed(weights, lora, model, fused=None):
    """Whether every target of the PEFT weights `weights` landed in the GGUF LoRA `lora` on a tensor of the base GGUF `model`
    (each read from its header; no tensor is loaded). Every pair of `lora` must be a tensor of the base by name, with the
    shape llama.cpp's load checks (the base's first dimension is lora_a's, its second lora_b's), and the pairs must be the
    targets one for one: in each layer (`layers.N` in a PEFT name, `blk.N` in a GGUF one) as many pairs of each input and
    output width. A pair `fused` names ({merged tensor: {half: its output width}}, what `fuse` returned) stands for its
    halves' targets. A target the converter dropped, split, fused or put on a tensor the base does not have is a ValueError
    that names it, by its PEFT name; otherwise the counts are returned."""
    fused = fused or {}
    with open(weights, "rb") as file:
        header = json.loads(file.read(struct.unpack("<Q", file.read(8))[0]))
    targets = {}
    for name, tensor in header.items():
        module, _, kind = name.rpartition(".lora_")
        if name != "__metadata__":
            targets.setdefault(module if kind in ("A.weight", "B.weight") else name, {})[kind[:1]] = tensor["shape"]
    shapes, pairs, base = {}, {}, {}
    gguf_files.metadata(lora, shapes)
    for file in gguf_files.read(model, digest=False)["gguf"]:
        gguf_files.metadata(Path(model).parent / file["name"], base)
    for name, shape in shapes.items():
        stem, _, kind = name.rpartition(".lora_")
        pairs.setdefault(stem if kind in ("a", "b") else name, {})[kind] = shape
    layer = lambda name: (found := re.search(r"(?:^|\.)(?:layers|blk)\.(\d+)\.", name)) and int(found[1])
    widths = {m: (layer(m), s["A"][1], s["B"][0]) for m, s in targets.items() if {"A", "B"} == s.keys()}
    sources = lambda keys: sorted(m for m, w in widths.items() if w in keys) or "no target"
    stands = {n: [(layer(n), p["a"][0], width) for width in (fused[n].values() if n in fused else [p["b"][1]])]
              for n, p in pairs.items() if {"a", "b"} == p.keys()}  # each pair's targets, (layer, in, out) each
    problems = [f"{m} is not a LoRA pair of an A and a B weight" for m in sorted(targets.keys() - widths.keys())]
    for name, pair in sorted(pairs.items()):
        a, b = pair.get("a"), pair.get("b")
        if pair.keys() != {"a", "b"} or len(a) != 2 or len(b) != 2 or a[1] != b[0]:
            problems.append(f"{name} in the GGUF LoRA is not a pair of a lora_a and a lora_b of one rank")
        elif base.get(name) != [a[0], b[1]]:
            problems.append(f"{sources(stands[name])} ({a[0]}→{b[1]}) became {name}, which the base "
                            + (f"holds as {base[name]}" if name in base else "does not have"))
    landed, converted = Counter(widths.values()), Counter(key for keys in stands.values() for key in keys)
    for key in sorted(landed.keys() | converted.keys(), key=str):
        if landed[key] != converted[key]:
            problems.append(f"layer {key[0]}, {key[1]}→{key[2]}: {landed[key]} target(s) ({sources([key])}), "
                            f"{converted[key]} converted pair(s)")
    if problems:
        raise ValueError(f"{len(problems)} of the adapter's targets did not land on the base, so it would be served in part: "
                         + "; ".join(problems))
    return {"targets": len(targets), "tensors": len(shapes), "placed": sum(map(len, stands.values())), "fused": len(fused),
            "base_tensors": len(base)}


def applies(endpoint, engine="vllm", *, name=NAME):
    """Whether the server's adapter changes what the model says, which vLLM before v0.33 did not always do (a LoRA
    trained on the text-only class was served as the base with no error): the fixed prompt, greedy, with
    log-probabilities, sent to the base and to the adapter. vLLM: to the base's name and to the adapter's, which the
    server must list as the base's. llama.cpp: with the request's `lora` field setting the one adapter the server holds
    (`--lora`, at scale 1) to scale 0, and as every scored request is sent, without the field, at that scale 1. The first
    token that differs between the two, or whose log-probability differs by more than `CHECK_MARGIN`, is returned as
    {"token", "base", "adapter", "base_text", "adapter_text"} (its place, each side's log-probability and each side's token
    text). No such token, an adapter the server does not hold as said, or a reply that does not hold its tokens'
    log-probabilities is a ValueError."""
    if engine == "llama.cpp":
        server = LocalModel(endpoint, model=None, engine=engine)
        held = server.get("/lora-adapters")
        if not isinstance(held, list) or [(e.get("id"), e.get("scale")) if isinstance(e, dict) else e for e in held] != [(0, 1)]:
            raise ValueError(f"The server does not hold one adapter at scale 1: {held}")
        sides = [("the base (lora scale 0)", {"lora": [{"id": 0, "scale": 0}], **LLAMA}), (NAME, LLAMA)]
    else:
        facts = read_server(endpoint, "vllm")
        if facts["adapters"].get(name) != facts["model"]:
            raise ValueError(f"The server does not list {name} as an adapter of {facts['model']}: {facts['adapters']}")
        server = LocalModel(endpoint, model=facts["model"])
        sides = [(facts["model"], {"model": facts["model"]}), (name, {"model": name})]

    def reply(label, side):
        answer = server.post("/v1/chat/completions", {
            **side, "messages": [{"role": "user", "content": CHECK_PROMPT}], "temperature": 0,
            "max_tokens": CHECK_TOKENS, "logprobs": True})
        try:  # Whatever it is that is not there, it is a refusal of one line, not a traceback.
            return [(each["token"], float(each["logprob"])) for each in answer["choices"][0]["logprobs"]["content"]]
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ValueError(f"The reply of {label} has no readable log-probabilities for its tokens "
                             f"({type(error).__name__}: {error})") from error

    base, tuned = (reply(*side) for side in sides)
    for n, ((a_text, a), (b_text, b)) in enumerate(zip(base, tuned)):
        if a_text != b_text or abs(a - b) > CHECK_MARGIN:
            return {"token": n, "base": a, "adapter": b, "base_text": a_text, "adapter_text": b_text}
    raise ValueError(f"The adapter does not apply: {len(base)} tokens of the base's reply and of {name}'s have the same "
                     f"log-probabilities to within {CHECK_MARGIN}, so the server is serving the base model as the adapter")


if __name__ == "__main__":
    # The launcher's checks, each a refusal of one line on stderr and exit 1. `FOLDER [ENGINE]`: the resolved folder on
    # stdout. `--convert PYTHON FOLDER MODEL OUT` (llama.cpp): the converter's own lines, then what `convert` counted;
    # `--fuse LORA MODEL BASE`, which `convert` runs: what `fuse` fused, as one JSON line on stdout.
    # `--check ENDPOINT [ENGINE]`, once the server is up: what `applies` measured as one JSON line on stdout.
    try:
        if sys.argv[1] == "--check":
            print(json.dumps(applies(*sys.argv[2:4])))
        elif sys.argv[1] == "--convert":
            print("Adapter conversion: " + json.dumps(convert(*sys.argv[2:6])), flush=True)
        elif sys.argv[1] == "--fuse":
            print(json.dumps(fuse(*sys.argv[2:5])))
        else:
            print(read(sys.argv[1], engine=sys.argv[2] if sys.argv[2:] else "vllm")["adapter"])
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
