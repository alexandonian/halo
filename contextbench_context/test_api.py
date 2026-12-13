"""The API route offline: a stand-in for a provider's OpenAI-compatible endpoint at loopback, asked with a made-up key the
tests plant, as `score.py --api-model` asks a provider. The https URL connects as plain HTTP to the stand-in, the one change
(as `test_local_model.KeyTests` does): every other step is the run's own. No request leaves the host."""

import contextlib
import hashlib
import http.client
import http.server
import io
import json
import os
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

import score
import sft_rows
import token_count
from context_env import Environment, TOOL
from halo import RESERVE, THINKING_RESERVE, WINDOW
from local_model import ApiModel, LocalModel, Spend, SpendCap
from policies import POLICIES
from contextbench.stream import ADVANCE_MARKER
from test_plumbing import scratch

NAME = "TEST_PROVIDER_KEY"  # The variable the run names with --key.
PLANTED = "sk-made-up-provider-key-for-the-tests"  # Not a key: a string that must be where the key is and nowhere else.
TEACHER = "example-org/teacher-model"
SMALL = {"kv_store": dict(records=2, queries=1)}  # A short task, the policy's to score 1.0 on.


def count(messages):
    """The stand-in for the 4B's counter: a third of the characters, as the scorer's tests count."""
    return sum(len(m["content"] or "") // 3 for m in messages)


count.label = "the tests' stand-in for the 4B's counter"


def openai(action, n):
    """A reply in the provider's form: a `run_code` call (its arguments the JSON string) or text."""
    if isinstance(action, str):
        return "stop", {"role": "assistant", "content": action}
    return "tool_calls", {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"call_{n}", "type": "function", "function": {"name": "run_code", "arguments": json.dumps(action["arguments"])}}]}


class Provider(http.server.BaseHTTPRequestHandler):
    """Keeps each request (its path, Authorization header and body) in `seen`; answers 401 to one without the planted key
    as a bearer, and each other with `answer(body, n)`: a status and a body (bytes, or JSON)."""

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        body = json.loads(raw)
        bearer = self.headers.get("Authorization")
        self.server.seen.append({"path": self.path, "bearer": bearer, "body": body, "raw": raw})
        status, answer = ((401, {"error": {"message": "No auth credentials found"}}) if bearer != f"Bearer {PLANTED}"
                          else self.server.answer(body, len(self.server.seen)))
        data = answer if isinstance(answer, bytes) else json.dumps(answer).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def teacher(reasoning="reasoning", cost=0.001, play=None):
    """An `answer` that plays the ideal kv_store policy (or `play`), its reasoning under the field name `reasoning`, at `cost`
    a request."""
    def answer(body, n):
        finish, message = openai((play or POLICIES["kv_store"]())(body["messages"]), n)
        if reasoning:
            message[reasoning] = f"Thought {n}: read the newest chunk first."
        usage = {"prompt_tokens": 100 + n, "completion_tokens": 20, "completion_tokens_details": {"reasoning_tokens": 7}}
        return 200, {"id": f"gen-{n}", "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                     "usage": usage if cost is None else {**usage, "cost": cost}}
    return answer


class Served(unittest.TestCase):
    def provider(self, answer=None):
        """The stand-in at a port of its own and its base URL (a path, as a provider's has), with the key planted in the
        environment under NAME and https made plain HTTP to it."""
        server = http.server.HTTPServer(("127.0.0.1", 0), Provider)
        server.seen, server.answer = [], answer or teacher()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        for each in (patch.object(http.client, "HTTPSConnection", http.client.HTTPConnection),
                     patch.dict(os.environ, {NAME: PLANTED})):
            each.start()
            self.addCleanup(each.stop)
        return server, f"https://127.0.0.1:{server.server_port}/api/v1"

    def model(self, url, spend=None, **kwargs):
        return ApiModel(url, model=TEACHER, key=NAME, counter=count, spend=spend or Spend(5.0), tools=[TOOL], **kwargs)


MESSAGES = [{"role": "system", "content": "You answer with code."}, {"role": "user", "content": "=== chunk 1 ===\nSET a = 1"}]


class RequestTests(Served):
    def test_the_first_api_body_is_the_base_s_with_only_reasoning_effort_added_when_thinking_is_on(self):
        # SHA256 of the HTTP bodies at b475edf, in JSON key order, with and without given prices.
        pins = {(False, False): "5ab8cf50039bd36da6e411d7a320753700c37ad6476cecad810aedfd5326f6b3",
                (False, True): "512538ecb761a74e9dce15b70b2222f453f8da187d27191a4af3800124f5e548",
                (True, False): "1a7c454a89579d0f52b17472296780d79d20c0c9b8b126828bd3fa049504a8c9",
                (True, True): "5cd261e9f4ceaffe825cea6fa10c80c3413d5f7f6769e04a4409eadda3a41ada"}
        for (thinking, priced), expected in pins.items():
            with self.subTest(thinking=thinking, priced=priced):
                server, url = self.provider()
                self.model(url, Spend(5, (0.3, 1.2) if priced else None), thinking=thinking)(MESSAGES)
                seen, = server.seen
                if thinking:
                    self.assertEqual(seen["body"].pop("reasoning_effort"), "high")
                    raw = json.dumps(seen["body"]).encode()
                else:
                    self.assertNotIn("reasoning_effort", seen["body"])
                    raw = seen["raw"]
                self.assertEqual(hashlib.sha256(raw).hexdigest(), expected)

    def test_other_routes_first_bodies_are_byte_identical_to_the_base_with_either_thinking_switch(self):
        from test_eval import TransformersModelTests
        from test_local_model import Server

        # b475edf's first count and chat bodies for MESSAGES. The image reuses the vLLM builder.
        count_sha = "42bf82dc4182201ac2069e896b9626b7d4b13b1383d87f781342ab80eeaeea3a"
        chat_sha = {False: "4311e5f868909c5be11451adc74044d7d20ec62685a59e287d2a8e98100678f2",
                    True: "6d657eded43adc17df257197e0742eb8773971c8abdf8f73ed70b9c7d6be257d"}
        for engine, thinking in (("vllm", False), ("vllm", True), ("llama.cpp", False),
                                 ("transformers", False), ("transformers", True)):
            with self.subTest(engine=engine, thinking=thinking):
                if engine == "transformers":
                    model, _ = TransformersModelTests().model("ok", [5, 9], thinking=thinking)
                    answer = model.post
                else:
                    model = LocalModel(model="stand-in", tools=[TOOL], engine=engine, thinking=thinking)
                    answer = Server(llama=engine == "llama.cpp")
                with patch.object(model, "post", wraps=answer) as post:
                    model(MESSAGES)
                sent = [(call.args[0], hashlib.sha256(json.dumps(call.args[1]).encode()).hexdigest())
                        for call in post.call_args_list]
                self.assertEqual(sent, [
                    ("/apply-template", "ce2f9b93aab9e7451b851f4b50bdcd8df068abbed03cd0ca98b7f95acf1c77b9"),
                    ("/tokenize", "9b1aa5cdce5d8d7b4a40d1df3ab0300521b460ec255fc19c8c0a804843365291"),
                    ("/v1/chat/completions", "089c8b9dea4044a60b5ab79d1faa1bf032488936422431a9463a8184c5b3f23d")]
                    if engine == "llama.cpp" else [("/tokenize", count_sha), ("/v1/chat/completions", chat_sha[thinking])])

    def test_the_request_is_the_vllm_route_s_at_the_provider_s_path_with_the_key_as_its_bearer(self):
        server, url = self.provider()
        model = self.model(url)
        action = model(MESSAGES)
        self.assertEqual(action["name"], "run_code")
        seen, = server.seen
        self.assertEqual((seen["path"], seen["bearer"]), ("/api/v1/chat/completions", f"Bearer {PLANTED}"))
        # What `LocalModel` sends a vLLM server for the same messages, key for key, and the one thing added: the cost asked for.
        vllm = LocalModel(model=TEACHER, tools=[TOOL])
        reply = {"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        with patch.object(vllm, "post", side_effect=[{"count": count(MESSAGES)}, reply]) as post:
            vllm(MESSAGES)
        sent = post.call_args_list[1].args[1]
        self.assertEqual(json.dumps(seen["body"]), json.dumps({**sent, "usage": {"include": True}}))
        self.assertEqual((seen["body"]["parallel_tool_calls"], seen["body"]["max_tokens"]), (False, RESERVE))
        self.assertEqual(seen["body"]["tools"], [{"type": "function", "function": TOOL}])
        # Nothing asks the provider for anything else, its /tokenize or /version included: the count is the 4B's.
        self.assertEqual(len(server.seen), 1)

    def test_a_tool_call_and_its_reasoning_under_either_name_are_recorded_and_with_thinking_on_kept_in_the_context(self):
        for name in ("reasoning", "reasoning_content"):
            for thinking in (False, True):
                with self.subTest(name=name, thinking=thinking):
                    # A call to a chunk, and text to the call's result.
                    play = lambda messages: "READY" if messages[-1]["role"] == "tool" else {"arguments": {"code": "print(1)"}}
                    server, url = self.provider(teacher(reasoning=name, play=play))
                    model = self.model(url, thinking=thinking)
                    environment = Environment(count=count, sandbox=scratch(), reserve=model.reserve)
                    environment.reset("You answer with code.", "=== chunk 1 ===")
                    action = model(environment.context())
                    record, = model.requests
                    self.assertEqual(record["reasoning"], "Thought 1: read the newest chunk first.")
                    self.assertEqual(record["tool_calls"][0]["function"]["name"], "run_code")
                    self.assertEqual(server.seen[0]["body"]["max_tokens"], THINKING_RESERVE if thinking else RESERVE)
                    environment.step(action)
                    call = environment.context()[-2]
                    self.assertTrue(call["tool_calls"])
                    if thinking:  # The chat template's name for it, whichever name the provider used.
                        self.assertEqual(call["reasoning_content"], "Thought 1: read the newest chunk first.")
                    else:  # Off, the context is as it was: the reasoning is in the record alone.
                        self.assertNotIn("reasoning_content", call)
                    text = model(environment.context())
                    self.assertEqual(model.requests[1]["content"], text if isinstance(text, str) else text["text"])
                    self.assertEqual(text, {"text": model.requests[1]["content"], "reasoning": "Thought 2: read the newest chunk first."}
                                     if thinking else model.requests[1]["content"])
                    self.assertEqual(model.thinking_replies, 2)
                    environment.close()

    def test_cost_is_the_one_the_reply_reports_or_the_given_prices_and_each_request_s_usage_is_recorded(self):
        server, url = self.provider(teacher(cost=0.0123))
        model = self.model(url)
        model(MESSAGES)
        self.assertEqual(model.requests[0] | {"content": None}, {
            "request": 0, "prompt_tokens": 101, "completion_tokens": 20, "reasoning_tokens": 7, "cost_usd": 0.0123,
            "finish_reason": "tool_calls", "content": None, "tool_calls": model.requests[0]["tool_calls"],
            "reasoning": "Thought 1: read the newest chunk first."})
        # A provider whose reply reports no cost: the run's prices, USD per 1M input and output tokens; the cost is not asked for.
        server, url = self.provider(teacher(cost=None))
        spend = Spend(5.0, prices=(0.5, 2.0))
        model = self.model(url, spend)
        model(MESSAGES)
        model(MESSAGES)
        self.assertNotIn("usage", server.seen[0]["body"])
        self.assertEqual([r["cost_usd"] for r in model.requests], [(101 * 0.5 + 20 * 2.0) / 1e6, (102 * 0.5 + 20 * 2.0) / 1e6])
        self.assertEqual(spend.summary(), {"requests": 2, "prompt_tokens": 203, "completion_tokens": 40, "reasoning_tokens": 14,
                                           "cost_usd": sum(r["cost_usd"] for r in model.requests), "cap_usd": 5.0,
                                           "prices_per_1m_usd": (0.5, 2.0), "stopped_at_cap": False})
        # A reply the run cannot price ends the episode: no cost and no prices, or a cost that is not a number of at least 0.
        for cost in (None, "NaN", "inf", -1, "free"):
            with self.subTest(cost=cost):
                server, url = self.provider(teacher(cost=cost))
                with self.assertRaisesRegex(RuntimeError, "no usage the run can price"):
                    self.model(url)(MESSAGES)

    def test_the_cap_stops_the_run_before_its_next_request(self):
        server, url = self.provider(teacher(cost=0.004))
        spend = Spend(0.01)
        model = self.model(url, spend)
        for _ in range(3):  # 0.004, 0.008: under the cap, so the third is sent, and the total reaches 0.012.
            model(MESSAGES)
        with self.assertRaisesRegex(SpendCap, r"spent USD 0\.012000, at or over its cap of USD 0\.01: no further request is sent"):
            model(MESSAGES)
        self.assertEqual(len(server.seen), 3)
        self.assertTrue(spend.summary()["stopped_at_cap"])
        with self.assertRaises(SpendCap):  # A model the run makes for its next episode shares the spend: it sends nothing either.
            self.model(url, spend)(MESSAGES)
        self.assertEqual(len(server.seen), 3)

    def test_a_provider_error_ends_the_episode_with_its_status_and_its_own_words_and_never_the_key(self):
        for status, answer, said in (
                (429, {"error": {"message": f"Rate limit reached for key {PLANTED}", "code": 429}},
                 f"The provider answered HTTP 429: Rate limit reached for key [key]"),
                (400, {"error": {"message": "reasoning_content is not a field of a message"}},
                 "The provider answered HTTP 400: reasoning_content is not a field of a message"),
                (502, b"<html>Bad gateway</html>", "The provider answered HTTP 502: <html>Bad gateway</html>"),
                (500, b"x" * 5000, "The provider answered HTTP 500: " + "x" * 2000)):
            with self.subTest(status=status):
                server, url = self.provider(lambda body, n: (status, answer))
                model = self.model(url)
                with self.assertRaises(RuntimeError) as ended:
                    model(MESSAGES)
                self.assertEqual(str(ended.exception), said)
                self.assertEqual((len(server.seen), model.requests), (1, []))  # Asked once: no retry.
        server, url = self.provider()
        with patch.dict(os.environ, {NAME: "another-made-up-key"}), self.assertRaisesRegex(RuntimeError, "^The provider answered HTTP 401: No auth"):
            self.model(url)(MESSAGES)

    def test_the_key_is_read_from_the_variable_the_run_names_and_refused_unset_not_visible_ascii_or_holding_a_quote(self):
        server, url = self.provider()
        self.assertEqual(self.model(url).token, PLANTED)
        for value in (None, "", PLANTED + "\n", PLANTED + " x", PLANTED + "é", PLANTED + '"', PLANTED + "\\"):
            environment = {k: v for k, v in os.environ.items() if k != NAME} | ({} if value is None else {NAME: value})
            with self.subTest(value=value), patch.dict(os.environ, environment, clear=True):
                with self.assertRaises(ValueError) as refused:
                    self.model(url)
                self.assertEqual(str(refused.exception),
                                 f'A server at an https URL is asked with {NAME}, which is not set or is not made of visible ASCII '
                                 'other than " and \\')
        self.assertEqual(server.seen, [])
        for endpoint in ("http://example.com/api/v1", "https://u:p@example.com/v1", "https://example.com/v1?key=x", "https://example.com/v1#x"):
            with self.subTest(endpoint=endpoint), self.assertRaises(ValueError):
                self.model(endpoint)


class WindowTests(Served):
    """The window is the 4B's: the harness's own count decides what is sent and the reply cap, never the provider's usage."""

    def test_a_request_that_fits_the_provider_s_count_but_not_the_4b_s_is_not_sent(self):
        server, url = self.provider()  # Its usage says 101 prompt tokens, whatever it is sent.
        for counted, thinking, sent in ((WINDOW, False, None), (WINDOW - 1, False, 1), (WINDOW - 100, False, 100),
                                        (WINDOW - RESERVE, False, RESERVE), (WINDOW - RESERVE, True, RESERVE)):
            with self.subTest(counted=counted, thinking=thinking):
                before = len(server.seen)
                model = ApiModel(url, model=TEACHER, key=NAME, counter=lambda messages: counted, spend=Spend(5.0),
                                 tools=[TOOL], thinking=thinking)
                if sent is None:
                    with self.assertRaisesRegex(ValueError, "Prompt leaves no room for a reply"):
                        model(MESSAGES)
                    self.assertEqual(len(server.seen), before)
                else:
                    model(MESSAGES)
                    self.assertEqual(server.seen[-1]["body"]["max_tokens"], sent)
                    self.assertEqual((model.prompt_tokens, model.count_mismatches), (101 + before, 1))  # recorded, not used

    def test_an_episode_whose_context_the_4b_counts_over_the_window_sends_nothing_though_the_provider_would_take_it(self):
        # The Environment keeps the reserve free in the 4B's tokens: here the first context, counted over, ends the episode
        # as an overflow before any request, with thinking on at a count that thinking off sends.
        for thinking, over in ((False, WINDOW - RESERVE + 1), (True, WINDOW - THINKING_RESERVE + 1)):
            with self.subTest(thinking=thinking):
                server, url = self.provider()
                out = scratch() / "run"
                rows = run(url, out, *(["--thinking"] if thinking else []), counter=lambda messages: over)
                self.assertEqual((rows[0]["overflow"]["tokens"], server.seen), (over, []))
        server, url = self.provider()
        run(url, scratch() / "run", counter=lambda messages: WINDOW - THINKING_RESERVE + 1)  # Off, the same count is sent.
        self.assertTrue(server.seen)


def run(url, out, *flags, counter=count, cap="5", only="kv_store:1000"):
    """`score.main` as the launcher runs it for a provider (`--split train --only` a task), with the 4B's counter replaced
    by `counter` and the task made short. Its task rows."""
    with patch.object(token_count, "qwen_counter", lambda thinking: counter), patch.dict(score.PARAMETERS, SMALL):
        score.main(["--mode", "context", "--endpoint", url, "--api-model", TEACHER, "--key", NAME, "--cap", cap,
                    "--split", "train", "--only", only, *flags, "--out", str(out)])
    return [row for row in map(json.loads, (out / "results.jsonl").read_text().splitlines()) if row["kind"] == "task"]


class RunTests(Served):
    """The whole run: `score.main --api-model` against the stand-in, playing the ideal policy as the teacher."""

    def everything(self, out, printed):
        """Every file the run wrote and what it printed, which must not hold the key."""
        files = [p for p in out.rglob("*") if p.is_file()]
        self.assertTrue(files)
        self.assertEqual([str(p) for p in files if PLANTED.encode() in p.read_bytes() or PLANTED in str(p)], [])
        self.assertNotIn(PLANTED, printed)

    def test_thinking_on_asks_for_the_default_or_given_effort_on_every_request_and_records_it_in_every_condition(self):
        for level in (None, "minimal", "low", "medium", "high", "xhigh", "max"):
            with self.subTest(level=level):
                server, url = self.provider()
                out, printed = scratch() / "run", io.StringIO()
                flags = [] if level is None else ["--reasoning-effort", level, "--prices", "0.3", "1.2"]
                with contextlib.redirect_stdout(printed):
                    run(url, out, "--thinking", *flags)
                self.assertGreater(len(server.seen), 1)
                self.assertEqual({s["body"].get("reasoning_effort") for s in server.seen}, {level or "high"})
                rows = list(map(json.loads, (out / "results.jsonl").read_text().splitlines()))
                self.assertEqual([r["kind"] for r in rows], ["task", "summary", "summary"])
                self.assertEqual({(r["thinking"], r["reasoning_effort"]) for r in rows},
                                 {('{"enable_thinking": true}', level or "high")})
                self.everything(out, printed.getvalue())

    def test_reasoning_effort_is_refused_up_front_without_thinking_off_the_api_route_or_at_an_invalid_level(self):
        server, url = self.provider()
        never = scratch() / "never"
        api = ["--endpoint", url, "--api-model", TEACHER, "--key", NAME, "--cap", "1"]
        cases = [([*api, "--reasoning-effort", "high"], "requires --thinking on the API route"),
                 ([*api, "--thinking", "--reasoning-effort", "none"], "none is refused")]
        cases += [([*api, "--thinking", "--reasoning-effort", level], "invalid choice")
                  for level in ("off", "null", "HIGH", "", "unknown")]
        cases += [([*route, *switch, "--reasoning-effort", "high"], "requires --thinking on the API route")
                  for route in ([], ["--endpoint", url], ["--gguf", "absent.gguf"], ["--stub"])
                  for switch in ([], ["--thinking"])]
        for flags, message in cases:
            with self.subTest(flags=flags), self.assertRaises(SystemExit) as stopped, \
                    contextlib.redirect_stderr(io.StringIO()) as said, patch.object(score, "read_server") as read:
                try:
                    score.main(["--mode", "context", *flags, "--out", str(never)])
                finally:
                    read.assert_not_called()
                    self.assertIn(message, said.getvalue())
                    self.assertFalse(never.exists())
                    self.assertNotIn(PLANTED, said.getvalue())
            self.assertEqual(stopped.exception.code, 2)
        self.assertEqual(server.seen, [])
        from test_eval import run_eval
        with patch("transformers_model.load") as load:
            _, error, status = run_eval("--model", "stand-in", "--seed", "7", "--thinking", "--reasoning-effort", "high",
                                        "--out", str(never))
        self.assertEqual(status, 2)  # The image command has no API route and takes no effort option.
        self.assertIn("unrecognized arguments: --reasoning-effort high", error)
        load.assert_not_called()
        self.assertFalse(never.exists())

    def test_a_run_records_each_request_and_its_cost_its_summary_says_what_it_spent_and_the_key_is_in_nothing_it_made(self):
        server, url = self.provider()
        out, printed = scratch() / "run", io.StringIO()
        argv = ["--cap", "5"]
        with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            row, = run(url, out, *argv)
        n = len(server.seen)
        self.assertEqual(row["reward"], 1.0)
        self.assertEqual({(s["path"], s["bearer"]) for s in server.seen}, {("/api/v1/chat/completions", f"Bearer {PLANTED}")})
        self.assertEqual({k: row[k] for k in ("model", "engine", "thinking", "endpoint_host", "split", "context_counter", "reply_cap")},
                         {"model": TEACHER, "engine": "api", "thinking": "off", "endpoint_host": "127.0.0.1", "split": "train",
                          "context_counter": count.label, "reply_cap": RESERVE})
        self.assertEqual(row["tokens"]["calls"], n)
        self.assertTrue(all("reasoning_effort" not in s["body"] for s in server.seen))
        self.assertTrue(all("reasoning_effort" not in r for r in
                            map(json.loads, (out / "results.jsonl").read_text().splitlines())))
        self.assertEqual(row["tokens"]["count_mismatches"], n)  # The provider's count is its own tokenizer's: recorded, never used.
        requests = [json.loads(line) for line in (out / "kv_store-1000" / "requests.jsonl").read_text().splitlines()]
        self.assertEqual([r["request"] for r in requests], list(range(n)))
        self.assertEqual({r["cost_usd"] for r in requests}, {0.001})
        self.assertTrue(all(r["reasoning"].startswith("Thought ") for r in requests))
        summary = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()][-1]
        self.assertEqual(summary["spend"], {"requests": n, "prompt_tokens": sum(100 + k for k in range(1, n + 1)),
                                            "completion_tokens": 20 * n, "reasoning_tokens": 7 * n,
                                            "cost_usd": summary["spend"]["cost_usd"], "cap_usd": 5.0,
                                            "prices_per_1m_usd": None, "stopped_at_cap": False})
        self.assertAlmostEqual(summary["spend"]["cost_usd"], 0.001 * n)
        self.assertIn('Spend: {"requests": %d' % n, printed.getvalue())
        self.everything(out, printed.getvalue())
        self.assertNotIn(PLANTED, " ".join(argv))

    def test_the_cap_ends_the_run_before_its_next_request_and_no_later_episode_starts(self):
        server, url = self.provider(teacher(cost=0.004))
        out, printed = scratch() / "run", io.StringIO()
        split = json.loads((score.ROOT / "split.json").read_text())
        root = scratch()  # Two tasks of the training split, kv_store at two training seeds.
        split["train"]["families"], split["train"]["seeds"] = ["kv_store"], split["train"]["seeds"][:2]
        (root / "split.json").write_text(json.dumps(split))
        with patch.object(score, "ROOT", root), patch.object(token_count, "qwen_counter", lambda thinking: count), \
                patch.dict(score.PARAMETERS, SMALL), contextlib.redirect_stdout(printed), \
                self.assertRaises(SystemExit) as stopped:
            score.main(["--mode", "context", "--endpoint", url, "--api-model", TEACHER, "--key", NAME, "--cap", "0.01",
                        "--split", "train", "--out", str(out)])
        self.assertEqual(stopped.exception.code, "The run stopped at its spend cap before its next request; its summary rows say what it spent")
        self.assertEqual(len(server.seen), 3)  # 0.004, 0.008, 0.012: the fourth was never sent
        rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
        self.assertEqual([r["kind"] for r in rows], ["summary"])  # The stopped episode is ungraded, and the second never began.
        self.assertEqual((rows[0]["tasks"], rows[0]["reward"]), (0, None))
        self.assertEqual({k: rows[0]["spend"][k] for k in ("requests", "cap_usd", "stopped_at_cap")}, {"requests": 3, "cap_usd": 0.01, "stopped_at_cap": True})
        self.assertEqual(len((out / f"kv_store-{split['train']['seeds'][0]}" / "requests.jsonl").read_text().splitlines()), 3)
        self.assertFalse((out / f"kv_store-{split['train']['seeds'][1]}").exists())
        self.assertIn("stopped. The run has spent USD 0.012000", printed.getvalue())
        self.everything(out, printed.getvalue())

    def test_a_provider_error_or_a_reply_it_cannot_price_ends_the_run_loudly_and_the_run_says_what_it_spent(self):
        for failure, said in ((lambda body, n: (500, {"error": {"message": f"upstream failed for {PLANTED}"}}),
                               "The provider answered HTTP 500: upstream failed for [key]"),
                              (teacher(cost=None), "The provider's reply has no usage the run can price (the cost it reports, "
                                                   "or the token counts for the run's prices): KeyError: 'cost'")):
            with self.subTest(said=said):
                server, url = self.provider(lambda body, n: failure(body, n) if n == 3 else teacher()(body, n))
                out = scratch() / "run"
                with self.assertRaises(RuntimeError) as ended, contextlib.redirect_stdout(io.StringIO()) as printed:
                    run(url, out)
                self.assertEqual(str(ended.exception), said)
                self.assertEqual(len(server.seen), 3)
                self.assertEqual(len((out / "kv_store-1000" / "requests.jsonl").read_text().splitlines()), 2)
                rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
                self.assertEqual([(r["kind"], r["tasks"], r["spend"]["requests"]) for r in rows], [("summary", 0, 2)])
                self.assertIn('Spend: {"requests": 2, ', printed.getvalue())
                self.everything(out, printed.getvalue())

    def test_a_run_is_refused_before_anything_is_made_without_its_key_cap_or_a_provider_s_url(self):
        server, url = self.provider()
        never = scratch() / "never"
        base = ["--mode", "context", "--endpoint", url, "--out", str(never)]
        for args in ([*base, "--api-model", TEACHER, "--key", NAME], [*base, "--api-model", TEACHER, "--cap", "1"],
                     [*base, "--key", NAME, "--cap", "1"], [*base, "--prices", "1", "2"],
                     [*base, "--api-model", TEACHER, "--key", "NOT-A-NAME", "--cap", "1"],
                     [*base, "--api-model", TEACHER, "--key", NAME, "--cap", "0"],
                     [*base, "--api-model", TEACHER, "--key", NAME, "--cap", "nan"],
                     [*base, "--api-model", TEACHER, "--key", NAME, "--cap", "1", "--prices", "-1", "2"],
                     [*base, "--api-model", TEACHER, "--key", NAME, "--cap", "1", "--prices", "0", "0"],
                     ["--mode", "baseline", "--endpoint", url, "--api-model", TEACHER, "--key", NAME, "--cap", "1", "--out", str(never)],
                     ["--stub", "--mode", "context", "--api-model", TEACHER, "--key", NAME, "--cap", "1", "--out", str(never)],
                     ["--mode", "context", "--endpoint", "http://127.0.0.1:9", "--api-model", TEACHER, "--key", NAME, "--cap", "1",
                      "--out", str(never)],
                     [*base, "--api-model", TEACHER, "--key", NAME, "--cap", "1", "--kv-type", "auto"],
                     [*base, "--api-model", TEACHER, "--key", "UNSET_TEST_PROVIDER_KEY", "--cap", "1"]):
            with self.subTest(args=args):
                with self.assertRaises(SystemExit) as stopped, contextlib.redirect_stderr(io.StringIO()) as said:
                    score.main(args)
                self.assertEqual(stopped.exception.code, 2)
                self.assertFalse(never.exists())
                self.assertNotIn(PLANTED, said.getvalue())
        self.assertIn("UNSET_TEST_PROVIDER_KEY, which is not set", said.getvalue())
        self.assertEqual(server.seen, [])


class RecordedRowsTests(Served):
    """A teacher's run at the API route is a row builder's source (`sft_rows.py --episodes`)."""

    def test_a_full_score_episode_at_the_api_route_gives_a_row_per_request_its_reply_the_target(self):
        for thinking in (False, True):
            with self.subTest(thinking=thinking):
                server, url = self.provider()
                out = scratch() / "run"
                row, = run(url, out, *(["--thinking", "--reasoning-effort", "low"] if thinking else []))
                self.assertEqual(row["reward"], 1.0)
                with patch.dict(score.PARAMETERS, SMALL):
                    built = sft_rows.write_rows(scratch() / "rows", scripted=True, thinking=thinking, runs=[out])
                rows = [json.loads(line) for line in Path(built["path"]).read_text().splitlines()]
                self.assertEqual((built["rows"], len(rows)), (len(server.seen), len(server.seen)))  # one a request
                self.assertEqual({r["kind"] for r in rows}, {"recorded"})
                requests = [json.loads(line) for line in (out / "kv_store-1000" / "requests.jsonl").read_text().splitlines()]
                for request, recorded in zip(requests, rows):
                    target = recorded["messages"][-1]
                    if request["tool_calls"]:  # The call, its arguments a mapping as the policies' rows have them.
                        self.assertEqual(target["tool_calls"][0]["function"]["arguments"],
                                         json.loads(request["tool_calls"][0]["function"]["arguments"]))
                    else:
                        self.assertEqual(target["content"], request["content"])
                    self.assertEqual(target.get("reasoning_content"), request["reasoning"] if thinking else None)
                    self.assertEqual(recorded["loss_mask"], [0] * (len(recorded["messages"]) - 1) + [1])
                    self.assertEqual(recorded["tools"], [{"type": "function", "function": TOOL}])
                meta = [json.loads(line) for line in Path(built["meta"]).read_text().splitlines()]
                self.assertEqual({tuple(m) for m in meta}, {("row", "family", "seed", "turn", "kind", "model")})  # No run path
                self.assertEqual({m["model"] for m in meta}, {TEACHER})

    def test_a_reply_the_harness_refused_or_one_cut_at_its_cap_gives_no_row_though_its_episode_scored_full_marks(self):
        call = lambda name, arguments: {"id": "call_0", "type": "function", "function": {"name": name, "arguments": arguments}}
        code = json.dumps({"code": "print(1)"})
        refused_or_cut = [("tool_calls", {"tool_calls": [call("run_code", code)] * 2}), ("tool_calls", {"tool_calls": [call("run_code", "{")]}),
                          ("tool_calls", {"tool_calls": [call("python", code)]}), ("tool_calls", {"tool_calls": [call("run_code", "{}")]}),
                          ("length", {"tool_calls": [call("run_code", code)]})]  # It ran: it was cut all the same.
        for thinking in (False, True):
            with self.subTest(thinking=thinking):  # Then text cut at the cap: after the marker, or inside its reasoning, and
                cut = [("length", {"content": None, "reasoning": "Fold the"}), ("stop", {"content": ADVANCE_MARKER})] if thinking \
                    else [("length", {"content": ADVANCE_MARKER})]  # the marker answers ContextBench's "no marker" text.
                answers = [*refused_or_cut, *cut]

                def answer(body, n):  # The first chunk's turn, then the ideal policy.
                    if n > len(answers):
                        return teacher()(body, n)
                    finish, message = answers[n - 1]
                    return 200, {"choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": None, **message}}],
                                 "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.001}}
                server, url = self.provider(answer)
                out = scratch() / "run"
                row, = run(url, out, *(["--thinking"] if thinking else []))
                self.assertEqual((row["reward"], row["bad_call"]), (1.0, 4))
                transitions = (out / "kv_store-1000" / "transitions.jsonl").read_text().splitlines()
                self.assertEqual(len(transitions), len(server.seen))
                with patch.dict(score.PARAMETERS, SMALL):
                    built = sft_rows.write_rows(scratch() / "rows", scripted=True, thinking=thinking, runs=[out])
                meta = [json.loads(line) for line in Path(built["meta"]).read_text().splitlines()]
                self.assertEqual([m["turn"] for m in meta], list(range(len(refused_or_cut) + 1, len(transitions))))


if __name__ == "__main__":
    unittest.main()
