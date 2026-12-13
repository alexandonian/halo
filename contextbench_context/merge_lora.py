"""Merge a PEFT LoRA into its base model's own safetensors files, so the eval's `--model FOLDER` loads the trained model with
no adapter code: each adapted weight W becomes W + (alpha / r) * B @ A, computed in float32 and stored in W's dtype.

  merge_lora.py check BASE ADAPTER       reads only the files' headers: every LoRA pair maps by name and shape
  merge_lora.py merge BASE ADAPTER OUT   writes OUT: the base's files, with the shards holding adapted weights rewritten

The adapter was trained on the text-only class, whose weights are `model.layers.N...`; the base checkpoint is the multimodal
class, whose text weights are `model.language_model.layers.N...`. So a name is mapped, never guessed: a LoRA key that is
not `base_model.model.model.layers.N.PATH.lora_{A,B}.weight`, a pair whose weight the base doesn't hold, a shape that
disagrees, or any setting this merge doesn't do (rsLoRA, DoRA, per-module rank or alpha, bias, modules_to_save) is refused
by name. After the merge every adapted weight must differ from the base's, or it stops: no silent partial merge."""
import hashlib
import json
import os
import re
import shutil
import struct
import sys

KEY = re.compile(r"base_model\.model\.model\.layers\.(\d+)\.(.+)\.lora_([AB])\.weight")


def header(path):
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        return {k: v for k, v in json.loads(f.read(size)).items() if k != "__metadata__"}


def plan(base, adapter):
    """{base weight name: (A key, B key)}, the scale, and the base's weight map, after every check that needs no tensor data."""
    config = json.load(open(os.path.join(adapter, "adapter_config.json")))
    for key, allowed in (("use_rslora", (False, None)), ("use_dora", (False, None)), ("fan_in_fan_out", (False, None)),
                         ("rank_pattern", ({}, None)), ("alpha_pattern", ({}, None)), ("bias", ("none",)),
                         ("modules_to_save", (None, [])), ("layers_to_transform", (None,))):
        if config.get(key) not in allowed:
            sys.exit(f"STOP: adapter_config.json {key}={config.get(key)!r}, which this merge doesn't do")
    r, alpha = config["r"], config["lora_alpha"]
    lora = header(os.path.join(adapter, "adapter_model.safetensors"))
    pairs = {}
    for key, meta in lora.items():
        match = KEY.fullmatch(key)
        if not match:
            sys.exit(f"STOP: LoRA tensor {key} is not base_model.model.model.layers.N.PATH.lora_A|B.weight")
        layer, path, ab = match.groups()
        pairs.setdefault(f"model.language_model.layers.{layer}.{path}.weight", {})[ab] = (key, meta["shape"])
    weights = json.load(open(os.path.join(base, "model.safetensors.index.json")))["weight_map"]
    shapes = {}
    for shard in sorted(set(weights.values())):
        shapes.update({k: v["shape"] for k, v in header(os.path.join(base, shard)).items()})
    out = {}
    for name, ab in sorted(pairs.items()):
        if set(ab) != {"A", "B"}:
            sys.exit(f"STOP: {name} has only lora_{''.join(ab)}")
        (a_key, a_shape), (b_key, b_shape) = ab["A"], ab["B"]
        if name not in weights:
            sys.exit(f"STOP: the base holds no {name}, where {a_key} would go")
        if a_shape[0] != r or b_shape[1] != r or shapes[name] != [b_shape[0], a_shape[1]]:
            sys.exit(f"STOP: {name} is {shapes[name]}, but its LoRA is B {b_shape} @ A {a_shape} at r {r}")
        out[name] = (a_key, b_key)
    return out, alpha / r, weights


def main():
    mode, base, adapter = sys.argv[1:4]
    pairs, scale, weights = plan(base, adapter)
    kinds = sorted({re.sub(r"layers\.\d+\.", "layers.N.", n) for n in pairs})
    print(f"plan: {len(pairs)} LoRA pairs onto {len(pairs)} base weights, scale {scale:g}, {len(kinds)} kinds; "
          f"base {len(weights)} weights in {len(set(weights.values()))} shards", flush=True)
    if mode == "check":
        return
    out = sys.argv[4]
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    os.makedirs(out)
    shards = set(weights.values())
    for name in sorted(os.listdir(base)):
        if name not in shards and os.path.isfile(os.path.join(base, name)):
            shutil.copyfile(os.path.join(base, name), os.path.join(out, name))
    lora = load_file(os.path.join(adapter, "adapter_model.safetensors"))
    changed = []
    for shard in sorted(shards):
        if not any(weights[n] == shard for n in pairs):
            shutil.copyfile(os.path.join(base, shard), os.path.join(out, shard))  # Holds no adapted weight: the base's bytes.
            print(f"copied {shard}", flush=True)
            continue
        with safe_open(os.path.join(base, shard), "pt") as f:
            metadata = f.metadata() or {"format": "pt"}
        tensors = load_file(os.path.join(base, shard))
        for name in [n for n in pairs if weights[n] == shard]:
            a_key, b_key = pairs[name]
            w = tensors[name]
            merged = (w.float() + scale * (lora[b_key].float() @ lora[a_key].float())).to(w.dtype)
            if not torch.equal(merged, w):
                changed.append(name)
            tensors[name] = merged.contiguous()
        save_file(tensors, os.path.join(out, shard), metadata=metadata)
        with open(os.path.join(out, shard), "rb") as f:
            print(f"merged {shard} sha256 {hashlib.file_digest(f, 'sha256').hexdigest()}", flush=True)
    if len(changed) != len(pairs):
        sys.exit(f"STOP: {len(pairs) - len(changed)} of {len(pairs)} adapted weights are unchanged after the merge: "
                 + ", ".join(sorted(set(pairs) - set(changed))[:8]))
    print(f"merge: {len(changed)} of {len(pairs)} adapted weights changed; every other weight is the base's", flush=True)


if __name__ == "__main__":
    main()
