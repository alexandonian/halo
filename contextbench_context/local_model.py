"""Stdlib client for a vLLM or llama.cpp chat server, counting tokens with the server's own: at loopback over plain HTTP with
no credential, or at an https URL (the launcher's `--url`) with a key from the environment as a bearer (`HF_TOKEN`, or the
variable the run names). `ApiModel` is the same client for a provider's OpenAI-compatible endpoint, counting with the 4B's.

`read_server` asks a server what it is (its version, the model it serves, its window) so a row says what answered.
An optional template override goes to both count and chat requests, so concurrent rows can select their own thinking mode."""

import http.client
import json
import math
import os
import re
from urllib.parse import urlsplit

from gguf_files import SWITCH
from halo import WINDOW, reserve_for

# `transformers` answers in this process (`transformers_model.py`): vLLM's endpoints, no HTTP. `api` is a provider (`ApiModel`).
ENGINES = ("vllm", "llama.cpp", "transformers", "api")
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
DEFAULT_REASONING_EFFORT = "high"
KEY = "HF_TOKEN"  # The variable a server at an https URL is asked with unless the run names another: a bearer on every request, never an argument or a file.
VLLM_VERSION = "0.35.0"  # The release the launcher's image is, and the one a server at a URL must report (`+local` build tags aside).
# What a llama.cpp request adds to a vLLM one. Thinking is off through the template's own switch. A sampled run asks
# for temperature alone, as vLLM's `--generation-config vllm` serves it: llama.cpp's own defaults (top_k 40, top_p
# 0.95, min_p 0.05) and a GGUF's general.sampling.* keys would narrow the draw.
LLAMA = {"chat_template_kwargs": {SWITCH: False}, "top_k": 0, "top_p": 1, "min_p": 0}


class LocalModel:
    CHAT = "/v1/chat/completions"  # Where a chat request goes, under the endpoint's base path.

    def __init__(self, endpoint="http://127.0.0.1:8000", *, model,
                 window=WINDOW, tools=None, temperature=0, seed=0, engine="vllm", version=None, key=KEY, thinking=False,
                 template_kwargs=None):
        url = urlsplit(endpoint)
        # The one check of every endpoint: plain HTTP to loopback (the launcher's own server) or https to a host (a server
        # already up), and no user, password, query or fragment in either; a path only for a provider's base URL.
        if (url.scheme not in ("http", "https") or not url.hostname
                or (url.scheme == "http" and url.hostname not in {"127.0.0.1", "localhost", "::1"})
                or url.username or url.password or (url.path not in {"", "/"} and engine != "api")
                or url.query or url.fragment):
            raise ValueError("Use https, or plain HTTP to loopback, without credentials")
        self.https, self.base = url.scheme == "https", url.path.rstrip("/")
        self.token = os.environ.get(key) if self.https else None
        # A CR or LF in it would be echoed by an HTTP error, and a " or \ escaped in an error's JSON would slip past `said`.
        if self.https and not re.fullmatch(r'[!#-\[\]-~]+', self.token or ""):
            raise ValueError(f'A server at an https URL is asked with {key}, which is not set or is not made of visible ASCII '
                             'other than " and \\')
        self.host, self.port = url.hostname, url.port or (443 if self.https else 80)
        if engine not in ENGINES:
            raise ValueError(f"Unknown engine {engine!r}")
        self.model, self.window, self.llama = model, window, engine == "llama.cpp"
        self.engine, self.version = engine, version  # What the server said it is (`read_server`); None if not asked.
        self.prompt_tokens = self.completion_tokens = self.calls = 0
        # Calls whose own count differed from the server's `usage.prompt_tokens`, and replies that carried thinking.
        self.truncated_calls = self.count_mismatches = self.thinking_replies = 0
        self.tools = tools
        self.temperature, self.seed = temperature, seed  # Sent on every request; 0 is greedy.
        # With the chat template's thinking on, a reply may be up to `THINKING_RESERVE` tokens and carries its reasoning to the context.
        self.thinking, self.reserve = thinking, reserve_for(thinking)
        self.template_kwargs = {} if template_kwargs is None else {"chat_template_kwargs": template_kwargs}

    def fetch(self, path, payload=None, timeout=300):
        """The HTTP status and body the server answers `payload` with, or a plain GET when there is none. A request to an
        https URL carries the key as a bearer."""
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        connection = (http.client.HTTPSConnection if self.https else http.client.HTTPConnection)(
            self.host, self.port, timeout=timeout)
        try:
            if payload is None:
                connection.request("GET", self.base + path, headers=headers)
            else:
                connection.request("POST", self.base + path, json.dumps(payload), {"Content-Type": "application/json", **headers})
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def post(self, path, payload=None):
        """The server's JSON answer to `payload`, or to a plain GET when there is none."""
        status, data = self.fetch(path, payload)
        if status != 200:
            raise RuntimeError(f"Server returned HTTP {status} at {path}")
        return json.loads(data)

    def get(self, path):
        return self.post(path)

    def tool_payload(self):
        """The tools in the form the server takes, for the chat call and the count alike."""
        return {} if self.tools is None else {
            "tools": [{"type": "function", "function": t} for t in self.tools]}

    def count(self, messages):
        if not self.llama:
            return self.post("/tokenize", {"model": self.model, "messages": messages,
                                          "add_generation_prompt": True, **self.tool_payload(), **self.template_kwargs})["count"]
        # llama.cpp's /tokenize takes text, not messages: its own template renders them first (/apply-template, with
        # the tools and the thinking switch the chat call sends, and the generation prompt, which it adds), and its
        # own tokenizer counts the prompt with the flags the chat call tokenizes it with.
        if not messages:  # Its templates refuse none, and no request has none.
            return 0
        body = {"messages": messages, **self.tool_payload(), **LLAMA}
        if self.tools is not None:
            body["parallel_tool_calls"] = False
        prompt = self.post("/apply-template", body)["prompt"]
        return len(self.post("/tokenize", {"content": prompt, "add_special": True, "parse_special": True})["tokens"])

    def counter(self):
        """`count` as the Environment's message counter; its label, what a row's `context_counter` says, names the
        engine and the version the server reported."""
        count = lambda messages: self.count(messages)
        count.label = f"{self.engine} {self.version or '(version not read)'} server's own template and tokenizer"
        return count

    def __call__(self, messages):
        counted = self.count(messages)
        remaining = self.window - counted
        if remaining <= 0:
            raise ValueError("Prompt leaves no room for a reply")
        payload = {
            "model": self.model, "messages": messages, "temperature": self.temperature,
            "seed": self.seed, "max_tokens": min(self.reserve, remaining), **self.tool_payload(),
            **self.template_kwargs,
        }
        if self.tools is not None:
            payload["parallel_tool_calls"] = False
        if self.llama:
            payload.update(LLAMA)
        result = self.post(self.CHAT, payload)
        choice = result["choices"][0]
        if choice["finish_reason"] not in ({"stop", "length", "tool_calls"} if self.tools else {"stop", "length"}):
            raise RuntimeError(f"Incomplete local reply: {choice['finish_reason']}")
        self.truncated_calls += choice["finish_reason"] == "length"
        usage = result["usage"]  # Counted before the reply is read: the server served a call that turns out bad.
        self.prompt_tokens += usage["prompt_tokens"]
        self.completion_tokens += usage["completion_tokens"]
        self.count_mismatches += counted != usage["prompt_tokens"]
        self.calls += 1
        message = choice["message"]
        reply = message.get("content")
        # A reply that thought: the server parsed a think block out of it (`reasoning_content`, or `reasoning` as some servers
        # and providers name it; set only where a reasoning parser runs), or one is still in what it said.
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        self.thinking_replies += bool(reasoning) or (isinstance(reply, str) and "<think>" in reply)
        if self.thinking and reasoning and reply is None and not message.get("tool_calls"):
            reply = ""  # It thought and said nothing more (cut at the cap, say): an empty reply, with its reasoning.
        if message.get("tool_calls") and self.tools:
            from context_env import say
            calls = message["tool_calls"]
            fn = calls[0]["function"]
            reply = {"name": fn["name"], "arguments": fn["arguments"], "text": reply or ""}
            if len(calls) != 1:
                reply.update(arguments={"calls": calls}, error=say("one_call", names=", ".join(c["function"]["name"] for c in calls)))
            else:
                try:
                    reply["arguments"] = json.loads(fn["arguments"])
                except ValueError as error:
                    reply["error"] = say("arguments_json", error=error)
        if not isinstance(reply, (str, dict)):
            raise ValueError("Server returned no text")
        cut = choice["finish_reason"] == "length" and self.tools  # Text cut at the cap says so too, as a call does.
        if isinstance(reply, str) and (cut or self.thinking and reasoning):
            reply = {"text": reply}
        if cut:
            reply["reply_cap"] = payload["max_tokens"]
        if self.thinking and reasoning:  # The context keeps it, as the chat template renders it (`Environment.step`).
            reply["reasoning"] = reasoning
        return reply


class SpendCap(Exception):
    """The run's recorded spend has reached its cap: the next request is not sent."""


class Spend:
    """A run's spend at a provider, request by request. `check` refuses the next request once the recorded total has reached
    `cap` (USD). `add` prices a reply's usage: the cost the provider reports in it, or, where the run gives `prices` (USD per
    1M input and output tokens), its token counts at those prices. A reply it cannot price ends the run."""

    def __init__(self, cap, prices=None):
        self.cap, self.prices, self.stopped = cap, prices, False
        self.totals = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "cost_usd": 0.0}

    def check(self):
        if self.totals["cost_usd"] >= self.cap:
            self.stopped = True
            raise SpendCap(f"The run has spent USD {self.totals['cost_usd']:.6f}, at or over its cap of USD {self.cap}: "
                           "no further request is sent")

    def add(self, usage):
        """The request's record: its prompt, completion and reasoning tokens as the provider counts them, and its cost."""
        try:
            prompt, completion = int(usage["prompt_tokens"]), int(usage["completion_tokens"])
            cost = float(usage["cost"]) if self.prices is None else (prompt * self.prices[0] + completion * self.prices[1]) / 1e6
            if not 0 <= cost < math.inf:  # A cost that is not a number would never reach the cap.
                raise ValueError(f"cost {cost}")
            reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            reasoning = None if reasoning is None else int(reasoning)
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise RuntimeError("The provider's reply has no usage the run can price (the cost it reports, or the token counts "
                               f"for the run's prices): {type(error).__name__}: {error}") from error
        record = {"prompt_tokens": prompt, "completion_tokens": completion, "reasoning_tokens": reasoning, "cost_usd": cost}
        for name, value in record.items():
            self.totals[name] += value or 0
        self.totals["requests"] += 1
        return record

    def summary(self):
        """What a run's summary rows say of its spend."""
        return {**self.totals, "cap_usd": self.cap, "prices_per_1m_usd": self.prices, "stopped_at_cap": self.stopped}


class ApiModel(LocalModel):
    """A provider's model at an OpenAI-compatible base URL (`https://HOST/PATH`, its `/v1` included): `LocalModel`'s request,
    sent to `PATH/chat/completions` with the key the variable `key` names as the bearer. The window is the 4B's: `count` is
    the harness's own counter (`token_count.qwen_counter`), never the provider's usage. A request is sent only while `spend`
    is under its cap; each one's usage, cost and reply (its text, tool calls and reasoning) are kept in `requests`. An error
    ends the run with its status and the provider's own message, never the key. Thinking-on chat requests ask for `reasoning_effort`."""

    CHAT = "/chat/completions"

    def __init__(self, endpoint, *, model, key, counter, spend, reasoning_effort=DEFAULT_REASONING_EFFORT, **kwargs):
        super().__init__(endpoint, model=model, engine="api", key=key, **kwargs)
        self.counter, self.spend, self.requests = counter, spend, []
        self.reasoning_effort = reasoning_effort

    def count(self, messages):
        return self.counter(messages)

    def post(self, path, payload=None):
        self.spend.check()
        if self.thinking:
            payload = {**payload, "reasoning_effort": self.reasoning_effort}
        # The cost is asked for (OpenRouter's `usage.include`) where the run gives no prices to work it out from.
        status, data = self.fetch(path, payload if self.spend.prices else {**payload, "usage": {"include": True}})
        if status != 200:
            raise RuntimeError(f"The provider answered HTTP {status}: {self.said(data)}")
        result = json.loads(data)
        choice = result["choices"][0]
        message = choice["message"]
        self.requests.append({"request": len(self.requests), **self.spend.add(result.get("usage")),
                              "finish_reason": choice.get("finish_reason"), "content": message.get("content"),
                              "tool_calls": message.get("tool_calls"),
                              "reasoning": message.get("reasoning_content") or message.get("reasoning")})
        return result

    def said(self, data):
        """The provider's own words for an error, its `error.message` or else the body, with the key taken out should they
        echo it, and at most 2,000 characters."""
        text = data.decode("utf-8", "replace")
        try:
            text = str(json.loads(text)["error"]["message"])
        except (ValueError, KeyError, TypeError):
            pass
        return (text.replace(self.token, "[key]") if self.token else text)[:2000]


def read_server(endpoint, engine):
    """What the server says of itself, asked once before any task: its engine's version and, for vLLM, the id of the
    model it serves, its window (`max_model_len`) and the adapters it lists with the model each one belongs to.
    llama.cpp's `/props` gives its build; it names no model or window we read. A server that is not `engine`'s
    raises (a missing key) rather than being recorded as it."""
    server = LocalModel(endpoint, model=None, engine=engine)
    if server.llama:
        return {"engine_version": server.get("/props")["build_info"], "model": None, "window": None, "adapters": {}}
    models = server.get("/v1/models")["data"]
    base, = [m for m in models if m.get("parent") is None]
    return {"engine_version": server.get("/version")["version"], "model": base["id"], "window": base["max_model_len"],
            "adapters": {m["id"]: m["parent"] for m in models if m.get("parent") is not None}}
