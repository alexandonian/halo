"""A GGUF model's files, read and never written: the launcher checks them before it makes anything and
`score.py` records them on every row. Stdlib only, so the launcher's own `python3 -S` runs it."""

import hashlib
import os
from pathlib import Path
import re
import struct
import sys

SWITCH = "enable_thinking"  # The chat-template variable that turns a Qwen model's thinking off.
SPLIT = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$")  # llama.cpp's names for the shards of one model.
# llama.cpp's LLAMA_FTYPE by number, what `general.file_type` holds; "-" is a number it no longer writes.
FILE_TYPES = dict(enumerate(
    "F32 F16 Q4_0 Q4_1 - - - Q8_0 Q5_0 Q5_1 Q2_K Q3_K_S Q3_K_M Q3_K_L Q4_K_S Q4_K_M Q5_K_S Q5_K_M Q6_K IQ2_XXS IQ2_XS "
    "Q2_K_S IQ3_XS IQ3_XXS IQ1_S IQ4_NL IQ3_S IQ3_M IQ2_S IQ2_M IQ4_XS IQ1_M BF16".split()))
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def metadata(path, shapes=None):
    """The key-value header of one GGUF file; its tensors' data is never read. A dict `shapes` is filled with each
    tensor's shape, {name: [ne0, ne1, …]} in ggml's order (`adapter.placed` reads a LoRA's and its base's)."""
    with open(path, "rb") as file:
        def number(fmt):
            return struct.unpack(fmt, file.read(struct.calcsize(fmt)))[0]

        def text():
            return file.read(number("<Q")).decode("utf-8")

        def value(kind):
            if kind in SCALARS:
                return number(SCALARS[kind])
            if kind == 8:
                return text()
            if kind == 9:
                kind, length = number("<I"), number("<Q")
                return [value(kind) for _ in range(length)]
            raise ValueError(f"{path} has a value of type {kind}, which GGUF does not have")

        if file.read(4) != b"GGUF" or number("<I") not in (2, 3):
            raise ValueError(f"{path} is not a GGUF file of version 2 or 3")
        count = number("<Q")  # the tensors'
        keys = {text(): value(number("<I")) for _ in range(number("<Q"))}
        for _ in range(count if shapes is not None else 0):
            name = text()
            shapes[name] = [number("<Q") for _ in range(number("<I"))]
            number("<IQ")  # its type and its data's offset
        return keys


def sha256(path):
    with open(path, "rb") as file:  # Hashed in chunks, never loaded.
        return hashlib.file_digest(file, "sha256").hexdigest()


def read(path, *, digest=True):
    """The model `path` names, a GGUF file or the first shard of a split one: its files in order with their sha256
    (`digest=False` leaves them out), and its name and quantisation as the first file's header says. Refuses
    a model llama.cpp inside the container cannot load, or whose template does not read `SWITCH`."""
    first = Path(os.path.abspath(path))  # Links are not followed: a link is refused below.
    if not first.is_file():
        raise ValueError(f"{first} is not a file")
    shard = SPLIT.match(first.name)
    if shard and shard[2] != "00001":
        raise ValueError(f"{first} is not the first shard; name the file ending -00001-of-{shard[3]}.gguf")
    files = [first] if not shard else [first.with_name(f"{shard[1]}-{n:05d}-of-{shard[3]}.gguf")
                                       for n in range(1, int(shard[3]) + 1)]
    for file in files:
        if file.is_symlink() or not file.is_file():  # The container sees the folder only: a link out of it dangles.
            raise ValueError(f"{file} is not a regular file in the model's folder (the container cannot follow "
                             "a link out of the folder it is given)")
    if ":" in str(first.parent) or "," in str(first.parent):
        raise ValueError(f"{first.parent} has a : or a , in its path, which docker's mount cannot take")
    header = metadata(first)
    template = header.get("tokenizer.chat_template")
    if not isinstance(template, str) or SWITCH not in template:
        raise ValueError(f"{first}'s chat template does not read {SWITCH}, so thinking cannot be turned off through it")
    kind = header.get("general.file_type")
    return {"path": str(first), "model": header.get("general.name"),
            "quantisation": None if kind is None else FILE_TYPES.get(kind, f"file_type {kind}"),
            "gguf": [{"name": file.name, "sha256": sha256(file) if digest else None} for file in files]}


if __name__ == "__main__":  # The launcher's check: the first file on stdout, or the refusal on stderr and exit 1.
    try:
        print(read(sys.argv[1], digest=False)["path"])
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
