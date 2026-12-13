"""The model answered in this process, for Halo's public image: it has transformers and no vLLM, llama.cpp or Docker.

`TransformersModel` is a `LocalModel` whose server is this object. `LocalModel` builds the same requests it sends vLLM
(`/tokenize`, `/v1/chat/completions`) and reads the same replies, so the messages, the tool, the reply cap and the reading of a
reply are the one path that serves the vLLM and llama.cpp runs. What this file adds is the steps vLLM takes between a request
and the model: the chat template (the thinking switch, the tool, the generation prompt), the tokenizer, greedy decoding, the
reasoning parser's split of a thinking reply and `qwen3_coder`'s reading of a tool call. Standard library until a model is loaded."""

import json
import re

from local_model import LocalModel
from token_count import SWITCH, template_form

# vLLM's `qwen3_coder` reader of Qwen3.5's tool calls, as it reads a finished reply: `<tool_call>` holds `<function=NAME>` holds
# `<parameter=NAME>` and a value. An open call runs to the end of the text, a reply cut at the cap included; a parameter still
# open there is not read: vLLM 0.35 handed over `arguments: {}` for a call cut inside its first parameter.
CALL = re.compile(r"<tool_call>(.*?)</tool_call>|<tool_call>(.*?)$", re.DOTALL)
FUNCTION = re.compile(r"<function=(.*?)</function>|<function=(.*)$", re.DOTALL)
PARAMETER = re.compile(r"<parameter=(.*?)(?:</parameter>|(?=<parameter=)|(?=</function>))", re.DOTALL)


def tool_calls(text, tools):
    """The reply's text before its first call (None if it has none) and its calls in the OpenAI form, arguments a JSON string,
    or the whole text and no call. A parameter's value loses one newline at each end, is `null` as None, and is a number if the
    tool's schema says an integer and the text reads as one: otherwise it stays a string. A parameter that never closed is
    left out."""
    if "<function=" not in text:
        return text, []
    schemas = {t["function"]["name"]: t["function"].get("parameters", {}).get("properties", {}) for t in tools}
    calls = []
    try:
        for block in [one or two for one, two in CALL.findall(text)] or [text]:
            for closed, open_ in FUNCTION.findall(block):
                function = closed or open_
                name, body = function[:function.index(">")], function[function.index(">") + 1:]
                arguments = {}
                for found in PARAMETER.findall(body):
                    key, value = found[:found.index(">")], found[found.index(">") + 1:].removeprefix("\n").removesuffix("\n")
                    kind = str(schemas.get(name, {}).get(key, {}).get("type", "string")).strip().lower()
                    try:
                        arguments[key] = (None if value.lower() == "null" else
                                          int(value) if kind.startswith("int") else value)
                    except ValueError:
                        arguments[key] = value
                calls.append({"id": f"call-{len(calls)}", "type": "function",
                              "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}})
    except ValueError:  # A call with no `>` after its name, or a parameter with none: the reply is text.
        return text, []
    cut = text.find("<tool_call>")
    cut = text.find("<function=") if cut < 0 else cut
    return (text[:cut] or None, calls) if calls else (text, [])


class TransformersModel(LocalModel):
    def __init__(self, lm, tokenizer, name, *, version, **kwargs):
        """`lm` and `tokenizer`, loaded from `name` (what the model is called in a request); `version` is transformers'."""
        super().__init__("http://127.0.0.1", model=name, engine="transformers", version=version, **kwargs)  # Never dialled.
        self.lm, self.tokenizer = lm, tokenizer

    def fetch(self, path, payload=None, timeout=300):
        """What a vLLM server answers `payload` at `path` with, as this process gives it: the status and the body."""
        if path == "/tokenize":
            return 200, json.dumps({"count": len(self.encode(payload))}).encode()
        if path == "/v1/chat/completions":
            return 200, json.dumps(self.chat(payload)).encode()
        return 404, b""

    def encode(self, payload):
        """The token ids vLLM makes of a request's messages and tools: the template's text with the run's thinking switch
        and the generation prompt, tokenized with no special token added (the template writes its own)."""
        text = self.tokenizer.apply_chat_template(
            template_form(payload["messages"]), tools=payload.get("tools"), tokenize=False,
            add_generation_prompt=payload.get("add_generation_prompt", True), **{SWITCH: self.thinking})
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def stops(self):
        """The ids that end a reply: the tokenizer's end of turn and the model config's end of text, as vLLM stops at both."""
        return sorted({self.tokenizer.eos_token_id, self.lm.config.get_text_config().eos_token_id})

    def generate(self, ids, cap, stops):
        """The ids greedy decoding adds to `ids`, up to `cap` of them, ending at one of `stops` if it comes."""
        import torch
        prompt = torch.tensor([ids], device=self.lm.device)
        with torch.inference_mode():
            made = self.lm.generate(prompt, attention_mask=torch.ones_like(prompt), do_sample=False, temperature=None,
                                    top_p=None, top_k=None, max_new_tokens=cap, eos_token_id=stops, pad_token_id=stops[0])
        return made[0, len(ids):].tolist()

    def chat(self, payload):
        if payload.get("temperature") or payload.get("seed"):
            raise ValueError("This route decodes greedily: a request with a temperature or a seed is refused")
        ids = self.encode(payload)
        stops = self.stops()
        made = self.generate(ids, payload["max_tokens"], stops)
        ended = bool(made) and made[-1] in stops
        text = self.tokenizer.decode(made, skip_special_tokens=True, clean_up_tokenization_spaces=False)  # Both stops are special.
        thought = {}
        if self.thinking:  # The prompt opened the think block: up to its close is the reasoning, all of it if it never closed.
            reasoning, closed, rest = text.partition("</think>")
            thought, text = {"reasoning_content": reasoning.strip("\n")}, rest.lstrip("\n") if closed else ""
        content, calls = tool_calls(text, payload.get("tools") or [])
        return {"choices": [{"finish_reason": "length" if not ended else "tool_calls" if calls else "stop",
                             "message": {"role": "assistant", "content": content, "tool_calls": calls or None, **thought}}],
                "usage": {"prompt_tokens": len(ids), "completion_tokens": len(made)}}


def load(source, revision):
    """`source`'s model and tokenizer at `revision`, in bfloat16 as the vLLM runs serve it, on the GPU if there is one. The
    model's class is the one its config names, so a checkpoint saved from either Qwen3.5 class loads as it was saved."""
    import torch
    import transformers
    config = transformers.AutoConfig.from_pretrained(source, revision=revision)
    lm = getattr(transformers, config.architectures[0]).from_pretrained(
        source, revision=revision, dtype=torch.bfloat16, device_map="cuda" if torch.cuda.is_available() else "cpu")
    return lm.eval(), transformers.AutoTokenizer.from_pretrained(source, revision=revision)
