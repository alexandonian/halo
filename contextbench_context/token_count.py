"""The harness's model, one place: Qwen3.5-4B's folder, its offline tokenizer and chat template, thinking off or on.

Stdlib only until a tokenizer is loaded, so the launcher's own `python3 -S token_count.py` checks the folder.
No downloads or silent approximations: the model is read from `$HALO_MODEL_ROOT/<MODEL>/<REVISION>/`.
"""

import json
import os
from pathlib import Path
import sys

MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
ROOT_VARIABLE = "HALO_MODEL_ROOT"  # Where the models are kept: the folder that holds `Qwen/`.
SWITCH = "enable_thinking"  # The chat-template variable that turns a Qwen model's thinking off, or on.
FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "model.safetensors.index.json")


def model_folder(root=None):
    """The folder the model's files are in, as the launcher mounts it and every reader loads it."""
    root = os.environ.get(ROOT_VARIABLE) if root is None else root
    if not root:
        raise ValueError(f"Set {ROOT_VARIABLE} to the folder that holds {MODEL}/{REVISION}/")
    return Path(os.path.abspath(root)) / MODEL / REVISION


def read_folder(folder=None):
    """The model folder if it is one the container can serve and the tokenizer can load, else a ValueError: every
    file below is a regular file in it (a link out of it dangles in the container), its weights are the index's, and
    its chat template reads the thinking switch."""
    folder = model_folder() if folder is None else Path(folder)
    if ":" in str(folder) or "," in str(folder):
        raise ValueError(f"{folder} has a : or a , in its path, which docker's mount cannot take")
    try:
        names = [*FILES, *sorted(set(json.loads((folder / FILES[-1]).read_text())["weight_map"].values()))]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{folder} has no readable {FILES[-1]} with a weight_map: {error}") from error
    for name in names:
        if (folder / name).is_symlink() or not (folder / name).is_file():
            raise ValueError(f"{folder} lacks {name} as a regular file")
    if SWITCH not in (folder / "chat_template.jinja").read_text():
        raise ValueError(f"{folder}'s chat template does not read {SWITCH}, so thinking cannot be turned off through it")
    return folder


def served_model(folder):
    """What the folder is, read from its path as `model_folder` lays it out: the model's id and its revision."""
    folder = Path(folder)
    return f"{folder.parent.parent.name}/{folder.parent.name}", folder.name


def qwen_tokenizer(folder=None):
    """The tokenizer in the model's folder. Loaded from the folder, never by id: no hub lookup is possible."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(read_folder(folder), trust_remote_code=False)


def template_form(messages):
    """`messages` as the model's chat template takes them: each tool call's arguments a mapping. The server takes
    the OpenAI form, a JSON string, and parses it before it renders; the template raises on a string, and a
    training row is rendered as given. The mapping and the string render the same text."""
    def mapping(call):
        arguments = call["function"]["arguments"]
        return {**call, "function": {**call["function"],
                                     "arguments": json.loads(arguments) if isinstance(arguments, str) else arguments}}

    return [{**m, "tool_calls": [mapping(c) for c in m["tool_calls"]]} if m.get("tool_calls") else m for m in messages]


def render(tokenizer, messages, *, prompt, thinking=False):
    """Token ids of `messages` in Qwen's chat template with the run_code tool and `thinking` (off by default), as the server
    renders it. The switch decides the generation prompt (an empty think block, or an open one); an assistant message's
    `reasoning_content` is rendered in its think block when it comes after the last user message, either way.

    `prompt` appends the generation prompt. return_dict=False: transformers 5 otherwise returns a
    BatchEncoding, and len() of that is 2.
    """
    from context_env import TOOL
    return tokenizer.apply_chat_template(template_form(messages), tools=[{"type": "function", "function": TOOL}],
                                         tokenize=True, add_generation_prompt=prompt, return_dict=False,
                                         **{SWITCH: thinking})


NO_QUERY = "No user query found"  # What the chat template says of messages with no user turn.
PROBE = {"role": "user", "content": "."}


def counted(tokenizer, messages, thinking=False):
    """Tokens of `messages` in the template with the generation prompt. The template raises on messages with no user
    turn (for example a pin-budget subset), so such a list is counted between
    two one-token user turns, which are taken off: what the rows add to a conversation that has a user turn before
    and after them. An empty list adds none."""
    if not messages:
        return 0
    try:
        return len(render(tokenizer, messages, prompt=True, thinking=thinking))
    except Exception as error:
        if NO_QUERY not in str(error):
            raise
        return len(render(tokenizer, [PROBE, *messages, PROBE], prompt=True, thinking=thinking)) - len(
            render(tokenizer, [PROBE, PROBE], prompt=True, thinking=thinking))


def qwen_counter(tokenizer=None, label=None, thinking=False):
    """A message counter over `tokenizer` with the template's `thinking`, labelled `label` or with the folder and revision
    it was loaded from and the switch."""
    tokenizer = qwen_tokenizer() if tokenizer is None else tokenizer
    count = lambda messages: counted(tokenizer, messages, thinking)
    count.label = label or "{} at {} offline tokenizer and chat template, thinking {}".format(
        *served_model(tokenizer.name_or_path), "on" if thinking else "off")
    return count


# tiktoken's split pattern for o200k_base, the encoding ContextBench counts a context's tokens with.
O200K_PATTERN = "|".join([
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""\p{N}{1,3}""", r""" ?[^\s\p{L}\p{N}]+[\r\n/]*""", r"""\s*[\r\n]+""", r"""\s+(?!\S)""", r"""\s+"""])


def o200k(vocabulary):
    """tiktoken's `o200k_base` encoder (an object with its `encode`), built through `tokenizers` from the public vocabulary
    file `vocabulary` for an image that has no tiktoken: the same split pattern and ranks, so the same counts."""
    import base64
    from types import SimpleNamespace
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    ranks = {}
    for line in Path(vocabulary).read_bytes().splitlines():
        token, rank = line.split()
        ranks[base64.b64decode(token)] = int(rank)
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]  # The byte-level alphabet: each byte as one character.
    alphabet = dict(zip(printable, map(chr, printable)))
    alphabet.update((byte, chr(256 + n)) for n, byte in enumerate(b for b in range(256) if b not in alphabet))
    spell = lambda token: "".join(alphabet[byte] for byte in token)

    def split(token, rank):  # The two pieces whose merge makes `token`: what merging by rank leaves below its own.
        parts = [bytes([byte]) for byte in token]
        while True:
            best = min(((ranks.get(a + b, rank), i) for i, (a, b) in enumerate(zip(parts, parts[1:]))), default=(rank, 0))
            if best[0] >= rank:
                return parts
            parts[best[1]:best[1] + 2] = [parts[best[1]] + parts[best[1] + 1]]
    merges = [tuple(map(spell, split(token, rank))) for token, rank in sorted(ranks.items(), key=lambda item: item[1])
              if len(token) > 1]
    tokenizer = Tokenizer(models.BPE({spell(token): rank for token, rank in ranks.items()}, merges))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(O200K_PATTERN), behavior="isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    return SimpleNamespace(encode=lambda text, disallowed_special=(): tokenizer.encode(text, add_special_tokens=False).ids)


def loss_span(tokenizer, messages, thinking=False):
    """The token where the last message's loss starts, or None if the template can't separate it.

    The prompt (the messages before it, with the generation prompt) must be a token prefix of the
    whole row; the trained span is the remainder. With `thinking` the generation prompt opens the think block, so the
    span holds the reply's reasoning, its close and the reply.
    """
    prompt = render(tokenizer, messages[:-1], prompt=True, thinking=thinking)
    return len(prompt) if render(tokenizer, messages, prompt=False, thinking=thinking)[:len(prompt)] == prompt else None


if __name__ == "__main__":  # The launcher's check: the model's folder on stdout, or the refusal on stderr and exit 1.
    try:
        print(read_folder())
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
