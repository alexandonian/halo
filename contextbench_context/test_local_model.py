"""Exercise the actual HTTP client with a local transport, without a model."""

import http.client
import http.server
import json
import os
import threading
import unittest
from unittest.mock import patch

from halo import RESERVE, WINDOW
from local_model import KEY, LLAMA, LocalModel, read_server

TOOL = {"name": "run_code", "parameters": {"type": "object"}}


class Server:
    """A stand-in for either server's endpoints, as `LocalModel.post` is called: every request is kept in `sent`.
    The prompt is a word for each part, tools first as a template puts them, and a closed think block (two words)
    when the request turns thinking off, which an open one (one word) is not. vLLM's /tokenize takes the messages
    and llama.cpp's takes the prompt's text, as the real ones do. `short` makes the chat call report that many
    prompt tokens fewer than the prompt has; `reply` is the chat reply's message."""

    def __init__(self, llama, short=0, reply=None):
        self.llama, self.short, self.sent = llama, short, []
        self.reply = {"content": "ready"} if reply is None else reply

    def prompt(self, payload):
        off = payload.get("chat_template_kwargs") == {"enable_thinking": False}
        words = [json.dumps(payload["tools"])] if "tools" in payload else []
        words += [f"<{m['role']}> {m['content']}" for m in payload["messages"]]
        return " ".join(words + ["<assistant>", "<think> </think>" if off else "<think>"])

    def __call__(self, path, payload):
        self.sent.append((path, json.loads(json.dumps(payload))))
        if path == "/apply-template":
            return {"prompt": self.prompt(payload)}
        if path == "/tokenize" and self.llama:
            return {"tokens": list(range(len(payload["content"].split())))}
        if path == "/tokenize":
            return {"count": len(self.prompt(payload).split())}
        finished = "tool_calls" if self.reply.get("tool_calls") else "stop"
        return {"choices": [{"finish_reason": finished, "message": self.reply}],
                "usage": {"prompt_tokens": len(self.prompt(payload).split()) - self.short, "completion_tokens": 2}}


class ModelTests(unittest.TestCase):
    def test_chat_token_count_usage_and_limit(self):
        with patch("local_model.http.client.HTTPConnection") as transport:
            connection = transport.return_value
            response = connection.getresponse.return_value
            response.status = 200
            response.read.side_effect = [b'{"count": 20}', json.dumps({
                "choices": [{"finish_reason": "stop", "message": {"content": "ready"}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 2},
            }).encode()]
            model = LocalModel(model="test", window=25)
            self.assertEqual(model([{"role": "user", "content": "hi"}]), "ready")
            requests = connection.request.call_args_list
            self.assertEqual(requests[0].args[1], "/tokenize")
            self.assertEqual(requests[1].args[1], "/v1/chat/completions")
            payload = json.loads(requests[1].args[2])
            self.assertEqual(payload["max_tokens"], 5)
            self.assertEqual(payload["temperature"], 0)
            self.assertEqual((model.prompt_tokens, model.completion_tokens, model.calls),
                             (20, 2, 1))
            self.assertEqual(connection.close.call_count, 2)

    def test_temperature_and_seed_default_to_greedy_and_are_sent_as_given(self):
        reply = {"choices": [{"finish_reason": "stop", "message": {"content": "ready"}}],
                 "usage": {"prompt_tokens": 20, "completion_tokens": 2}}
        for kwargs, sampling in (({}, (0, 0)), ({"temperature": 0.7, "seed": 3}, (0.7, 3))):
            model = LocalModel(model="test", window=25, **kwargs)
            with patch.object(model, "post", side_effect=[{"count": 20}, reply]) as post:
                model([{"role": "user", "content": "hi"}])
            payload = post.call_args_list[1].args[1]
            # The request the first version sent, key for key: nothing else is added (no top_p), and 0 stays an int.
            self.assertEqual(list(payload), ["model", "messages", "temperature", "seed", "max_tokens"])
            self.assertEqual((payload["temperature"], payload["seed"]), sampling)
            self.assertEqual([type(payload["temperature"]), type(payload["seed"])], [type(v) for v in sampling])
            self.assertIn(f'"temperature": {sampling[0]}, "seed": {sampling[1]}, "max_tokens": 5',
                          json.dumps(payload))

    def test_a_request_asks_for_the_reserve_or_what_the_window_has_left(self):
        # Every run before this asked for 1,024, so a reply the model needed 2,048 for was cut and its fence never closed.
        # 2,048 is `halo.RESERVE`, ContextBench's own reserve (test_context_env checks that); there is no other number.
        reply = {"choices": [{"finish_reason": "stop", "message": {"content": "ready"}}],
                 "usage": {"prompt_tokens": 20, "completion_tokens": 2}}
        self.assertEqual(RESERVE, 2048)
        for window, asked in ((WINDOW, 2048), (20 + 2049, 2048), (20 + 2048, 2048), (20 + 2047, 2047),
                              (20 + 1024, 1024), (20 + 1, 1)):
            model = LocalModel(model="test", window=window)
            with patch.object(model, "post", side_effect=[{"count": 20}, reply]) as post:
                model([{"role": "user", "content": "hi"}])
            self.assertEqual(post.call_args_list[1].args[1]["max_tokens"], asked, window)
        with patch.object(LocalModel, "post", side_effect=[{"count": 20}, reply]) as post:
            LocalModel(model="test", tools=[{"name": "run_code"}])([{"role": "user", "content": "hi"}])
        self.assertEqual(post.call_args_list[1].args[1]["max_tokens"], 2048)  # The same with the tool.
        with self.assertRaises(TypeError):  # No second number can be passed.
            LocalModel(model="test", max_tokens=1024)

    def test_count_sends_the_tools_the_chat_call_sends(self):
        tool = {"name": "run_code", "parameters": {"type": "object"}}
        for tools, expected in ((None, {}), ([tool], {"tools": [{"type": "function", "function": tool}]})):
            model = LocalModel(model="test", tools=tools)
            with patch.object(model, "post", return_value={"count": 7}) as post:
                self.assertEqual(model.count([{"role": "user", "content": "hi"}]), 7)
            self.assertEqual(post.call_args.args[1], {
                "model": "test", "messages": [{"role": "user", "content": "hi"},],
                "add_generation_prompt": True, **expected})

    def test_refuse_remote_credentials_http_errors_and_unsupported_replies(self):
        with patch.dict(os.environ, {KEY: SENTINEL}):
            for endpoint in ("http://example.com", "http://u:p@localhost", "https://u:p@example.com", "https://u@example.com",
                             "https://example.com/v1", "https://example.com?x=1", "https://example.com#x", "https://",
                             "ftp://127.0.0.1", "127.0.0.1:8000", "http://127.0.0.1:8000/v1", "http://127.0.0.1?x=1"):
                with self.subTest(endpoint=endpoint), self.assertRaises(ValueError):
                    LocalModel(endpoint, model="test")
            # What it takes: loopback over plain HTTP, and a host over https (with or without a port, and a slash).
            self.assertEqual([(m.https, m.host, m.port) for m in map(lambda e: LocalModel(e, model="t"), (
                "http://127.0.0.1:8000", "http://localhost", "http://[::1]:9", "https://example.com", "https://example.com:8443/"))],
                [(False, "127.0.0.1", 8000), (False, "localhost", 80), (False, "::1", 9),
                 (True, "example.com", 443), (True, "example.com", 8443)])
        model = LocalModel(model="test")
        with patch.object(model, "post", return_value={"choices": [{"finish_reason": "tool_calls"}]}), \
                patch.object(model, "count", return_value=10):
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                model([])
        with patch("local_model.http.client.HTTPConnection") as transport:
            transport.return_value.getresponse.return_value.status = 503
            with self.assertRaisesRegex(RuntimeError, "503"):
                model.count([])

    def test_length_capped_text_is_kept_and_reported(self):
        model = LocalModel(model="test")
        response = {"choices": [{"finish_reason": "length", "message": {"content": "partial"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 1024}}
        with patch.object(model, "count", return_value=10), \
                patch.object(model, "post", return_value=response):
            self.assertEqual(model([]), "partial")
            self.assertEqual(model.truncated_calls, 1)

    def test_cutoff_error_reports_the_actual_request_cap(self):
        from context_env import Environment
        from test_plumbing import scratch
        raw = '{"code": "print(1)'
        response = {"choices": [{"finish_reason": "length", "message": {"content": None,
                    "tool_calls": [{"function": {"name": "run_code", "arguments": raw}}]}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 15}}
        for window, cap in ((WINDOW, 2048), (25, 15)):
            with self.subTest(window=window):
                model = LocalModel(model="test", window=window, tools=[TOOL])
                with patch.object(model, "count", return_value=10), patch.object(model, "post", return_value=response):
                    action = model([])
                e = Environment(count=lambda messages: 0, sandbox=scratch())
                e.reset()
                result = e.step(action)
                self.assertTrue(result["output"].endswith(f"Call cut off at reply cap ({cap} tokens)"))
                self.assertEqual(json.loads(e.context()[-2]["tool_calls"][0]["function"]["arguments"]), {"arguments": raw})
                self.assertEqual((model.truncated_calls, e.bad_calls), (1, 1))
                self.assertIsNone(e.executor)

    def test_multiple_calls_and_unreadable_arguments_return_rejected_actions(self):
        tool = {"name": "run_code", "parameters": {"type": "object"}}
        run = lambda arguments, name="run_code": {"function": {"name": name, "arguments": arguments}}
        for calls, said in (([run('{"code": "1"}'), run('{"code": "2"}')], "^Expected one run_code call, got run_code, run_code$"),
                            ([run('{"code": "1"}', "other")], None),
                            ([run('{"code": "1"}'), run("{}", "other")], "^Expected one run_code call, got run_code, other$"),
                            ([run('{"code": "print(1)')], "^run_code arguments are not JSON: ")):
            model = LocalModel(model="test", tools=[tool])
            response = {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": calls}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 20}}
            with patch.object(model, "count", return_value=10), patch.object(model, "post", return_value=response):
                action = model([])
                if said is None:  # The environment rejects the unavailable name through the same result path.
                    self.assertEqual(action, {"name": "other", "arguments": {"code": "1"}, "text": ""})
                else:
                    self.assertRegex(action["error"], said)
                    self.assertEqual(action["name"], "run_code")
            # The server answered, so its usage and the call are counted: the row's tokens match the server's log.
            self.assertEqual((model.prompt_tokens, model.completion_tokens, model.calls), (10, 20, 1))
        # A reply with neither text nor a call is still not a bad call: the run stops on it.
        model = LocalModel(model="test", tools=[tool])
        response = {"choices": [{"finish_reason": "stop", "message": {"content": None}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        with patch.object(model, "count", return_value=10), patch.object(model, "post", return_value=response):
            with self.assertRaisesRegex(ValueError, "Server returned no text"):
                model([])
        # Its usage and the call are counted too.
        self.assertEqual((model.prompt_tokens, model.completion_tokens, model.calls), (1, 1, 1))


class ServerFactsTests(unittest.TestCase):
    """`read_server`: what a server says of itself, which is what a row records of it."""

    MODELS = {"data": [{"id": "/model", "parent": None, "max_model_len": 32768},
                       {"id": "halo-adapter", "parent": "/model", "root": "/adapter", "max_model_len": 32768}]}

    def test_a_get_sends_no_body_and_a_post_sends_its_json(self):
        with patch("local_model.http.client.HTTPConnection") as transport:
            connection = transport.return_value
            connection.getresponse.return_value.status = 200
            connection.getresponse.return_value.read.return_value = b"{}"
            model = LocalModel(model="test")
            model.get("/version")
            model.post("/tokenize", {"a": 1})
        self.assertEqual([call.args for call in connection.request.call_args_list],
                         [("GET", "/version"), ("POST", "/tokenize", '{"a": 1}', {"Content-Type": "application/json"})])

    def test_vllm_says_its_version_the_model_it_serves_its_window_and_its_adapters(self):
        answers = {"/version": {"version": "0.35.0"}, "/v1/models": self.MODELS}
        with patch.object(LocalModel, "post", lambda self, path, payload=None: answers[path]):
            self.assertEqual(read_server("http://127.0.0.1:8000", "vllm"), {
                "engine_version": "0.35.0", "model": "/model", "window": 32768, "adapters": {"halo-adapter": "/model"}})
            answers["/v1/models"] = {"data": self.MODELS["data"][:1]}
            self.assertEqual(read_server("http://127.0.0.1:8000", "vllm")["adapters"], {})  # None listed: none claimed.
            answers["/v1/models"] = {"data": [{"id": "a", "parent": None}, {"id": "b", "parent": None}]}
            with self.assertRaises(ValueError):  # Two base models: which one answers is not said.
                read_server("http://127.0.0.1:8000", "vllm")

    def test_llama_cpp_says_its_build_and_a_server_that_is_not_the_engine_s_raises(self):
        with patch.object(LocalModel, "post", lambda self, path, payload=None: {"/props": {"build_info": "b13043-abc"}}[path]):
            self.assertEqual(read_server("http://127.0.0.1:8000", "llama.cpp"),
                             {"engine_version": "b13043-abc", "model": None, "window": None, "adapters": {}})
            with self.assertRaises(KeyError):  # vLLM's /version is not llama.cpp's /props.
                read_server("http://127.0.0.1:8000", "vllm")
        with patch.object(LocalModel, "post", lambda self, path, payload=None: {"/version": {"version": "0.35.0"}}[path]):
            with self.assertRaises(KeyError):
                read_server("http://127.0.0.1:8000", "llama.cpp")

    def test_the_counter_s_label_names_the_engine_and_the_version_the_server_reported(self):
        for engine, version in (("vllm", "0.35.0"), ("llama.cpp", "b13043-abc")):
            model = LocalModel(model="test", engine=engine, version=version)
            with patch.object(model, "count", return_value=7):
                counter = model.counter()
                self.assertEqual((counter([]), counter.label), (7, f"{engine} {version} server's own template and tokenizer"))
        self.assertEqual(LocalModel(model="test").counter().label, "vllm (version not read) server's own template and tokenizer")


class LlamaTests(unittest.TestCase):
    """The client against a llama.cpp server: its own template and tokenizer count, thinking is off, nothing else differs."""

    MESSAGES = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi there"}]

    def test_the_count_is_the_prompt_the_server_renders_tokenized_and_equals_what_the_server_reports(self):
        for tools in (None, [TOOL]):
            server = Server(llama=True)
            model = LocalModel(model="test", engine="llama.cpp", tools=tools)
            with patch.object(model, "post", server):
                counted = model.count(self.MESSAGES)
                model(self.MESSAGES)
            self.assertEqual(counted, len(server.prompt(server.sent[2][1]).split()))
            self.assertEqual((model.prompt_tokens, model.count_mismatches), (counted, 0))
            template = {"messages": self.MESSAGES, **model.tool_payload(), **LLAMA,
                        **({} if tools is None else {"parallel_tool_calls": False})}
            # The count: the server's template renders the messages, then its tokenizer counts the prompt, with the
            # flags it tokenizes a chat prompt with. Then the chat call counts again: the same two requests.
            self.assertEqual([(path, payload) for path, payload in server.sent[:2]],
                             [("/apply-template", template),
                              ("/tokenize", {"content": server.prompt(template), "add_special": True, "parse_special": True})])
            self.assertEqual([path for path, _ in server.sent], ["/apply-template", "/tokenize"] * 2 + ["/v1/chat/completions"])
            self.assertEqual(server.sent[2:4], server.sent[:2])

    def test_a_count_that_is_not_the_servers_is_counted_on_every_call(self):
        for short, mismatches in ((0, 0), (1, 2), (-3, 2)):
            model = LocalModel(model="test", engine="llama.cpp")
            with patch.object(model, "post", Server(llama=True, short=short)):
                model(self.MESSAGES)
                model(self.MESSAGES)
            self.assertEqual(model.count_mismatches, mismatches)
        # A count that left the thinking switch or the tools out would not be the server's either.
        model = LocalModel(model="test", engine="llama.cpp", tools=[TOOL])
        server = Server(llama=True)
        with patch.object(model, "post", server):
            self.assertEqual(model.count(self.MESSAGES), len(server.prompt({**model.tool_payload(), **LLAMA, "messages": self.MESSAGES}).split()))
            self.assertNotEqual(model.count(self.MESSAGES), len(server.prompt({"messages": self.MESSAGES}).split()))

    def test_every_llama_request_that_renders_the_template_turns_thinking_off_and_no_vllm_request_does(self):
        for llama in (True, False):
            server = Server(llama=llama)
            model = LocalModel(model="test", engine="llama.cpp" if llama else "vllm", tools=[TOOL])
            with patch.object(model, "post", server):
                model(self.MESSAGES)
            self.assertEqual(sorted({path for path, _ in server.sent}),
                             ["/apply-template", "/tokenize", "/v1/chat/completions"] if llama
                             else ["/tokenize", "/v1/chat/completions"])
            for path, payload in server.sent:
                if path == "/tokenize" and llama:  # Text goes in: there is no template to switch.
                    continue
                self.assertEqual(payload.get("chat_template_kwargs"), {"enable_thinking": False} if llama else None, path)
                self.assertEqual({"top_k", "top_p", "min_p"} <= set(payload), llama and path != "/tokenize", path)
        # The key is the one the templates read, spelled as the GGUF check looks for it.
        self.assertEqual(LLAMA["chat_template_kwargs"], {"enable_thinking": False})

    def test_the_chat_request_is_the_vllm_one_with_the_thinking_switch_and_temperature_alone_added(self):
        reply = {"choices": [{"finish_reason": "stop", "message": {"content": "ready"}}],
                 "usage": {"prompt_tokens": 20, "completion_tokens": 2}}
        for tools, extra in ((None, []), ([TOOL], ["tools", "parallel_tool_calls"])):
            for engine, added in (("vllm", []), ("llama.cpp", ["chat_template_kwargs", "top_k", "top_p", "min_p"])):
                model = LocalModel(model="test", engine=engine, tools=tools, temperature=0.7, seed=3)
                with patch.object(model, "count", return_value=20), patch.object(model, "post", return_value=reply) as post:
                    model(self.MESSAGES)
                payload = post.call_args.args[1]
                self.assertEqual(list(payload), ["model", "messages", "temperature", "seed", "max_tokens", *extra, *added])
                self.assertEqual((payload["temperature"], payload["seed"]), (0.7, 3))
        self.assertEqual({key: value for key, value in LLAMA.items() if key != "chat_template_kwargs"},
                         {"top_k": 0, "top_p": 1, "min_p": 0})  # llama.cpp's own defaults would narrow a sampled draw.

    def test_an_empty_prompt_has_no_count_to_ask_for_and_an_unknown_engine_is_refused(self):
        model = LocalModel(model="test", engine="llama.cpp")
        with patch.object(model, "post") as post:
            self.assertEqual(model.count([]), 0)
        post.assert_not_called()
        with self.assertRaises(ValueError):
            LocalModel(model="test", engine="ollama")

    def test_a_llama_cpp_tool_call_and_a_reply_that_thinks_are_read_as_vllm_s_are(self):
        call = {"id": "x1", "type": "function", "function": {"name": "run_code", "arguments": '{"code": "print(1)"}'}}
        server = Server(llama=True, reply={"role": "assistant", "content": "", "tool_calls": [call]})
        model = LocalModel(model="test", engine="llama.cpp", tools=[TOOL])
        with patch.object(model, "post", server):
            self.assertEqual(model(self.MESSAGES), {"name": "run_code", "arguments": {"code": "print(1)"}, "text": ""})
            self.assertEqual(model.thinking_replies, 0)
        server.reply = {"content": "done", "reasoning_content": "let me think"}
        with patch.object(model, "post", server):
            self.assertEqual(model(self.MESSAGES), "done")
            server.reply = {"content": "done", "reasoning_content": ""}
            model(self.MESSAGES)
        self.assertEqual((model.calls, model.thinking_replies), (3, 1))  # Only a reply that carried thinking is counted.


class ThinkingRepliesTests(unittest.TestCase):
    def test_a_reply_that_thought_is_counted_whether_the_server_parsed_it_out_or_left_it_in_the_content(self):
        call = {"id": "x1", "type": "function", "function": {"name": "run_code", "arguments": '{"code": "print(1)"}'}}
        for engine in ("vllm", "llama.cpp"):
            with self.subTest(engine=engine):
                server = Server(llama=engine == "llama.cpp", reply={"content": "done"})
                model = LocalModel(model="test", engine=engine, tools=[TOOL])
                counted = []
                with patch.object(model, "post", server):
                    for reply in ({"content": "done"}, {"content": "<think>\nhm\n</think>\ndone"},
                                  {"content": "done", "reasoning_content": "hm"}, {"content": "", "reasoning_content": ""},
                                  {"content": None, "tool_calls": [call]},
                                  {"content": "I will look <think>", "tool_calls": [call]}, {"content": "</think> done"}):
                        server.reply = reply
                        model([{"role": "user", "content": "x"}])
                        counted.append(model.thinking_replies)
                # Only the 2nd, 3rd and 6th thought: `<think>` in what was said, beside a call too, or a `reasoning_content`.
                self.assertEqual(counted, [0, 1, 2, 2, 2, 3, 3])


class BesideACallTests(unittest.TestCase):
    def test_the_text_a_model_writes_beside_its_call_comes_back_with_the_call(self):
        tool = {"name": "run_code", "parameters": {"type": "object"}}
        call = {"function": {"name": "run_code", "arguments": '{"code": "print(1)"}'}}
        for beside, kept in (("<<<ANSWER key=K1>>>\nv\n<<<ANSWER END>>>\nREADY_FOR_NEXT_OP", "<<<ANSWER key=K1>>>\nv\n<<<ANSWER END>>>\nREADY_FOR_NEXT_OP"),
                             ("", ""), (None, "")):  # a server that sends no text sends null
            model = LocalModel(model="test", tools=[tool])
            response = {"choices": [{"finish_reason": "tool_calls", "message": {"content": beside, "tool_calls": [call]}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 20}}
            with patch.object(model, "count", return_value=10), patch.object(model, "post", return_value=response):
                self.assertEqual(model([]), {"name": "run_code", "arguments": {"code": "print(1)"}, "text": kept})


SENTINEL = "hf_made-up-key-for-the-tests"  # Not a key: a string the tests look for, which must be where the key is and nowhere else.


class Stub(http.server.BaseHTTPRequestHandler):
    """A stand-in for a vLLM server at a URL, listening at loopback: it keeps each request's method, path and Authorization
    header in `seen`, and answers 401 to a request that does not carry `Bearer` and the key it wants."""
    want = None

    def reply(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def handle_request(self):
        length = int(self.headers.get("Content-Length") or 0)
        request = json.loads(self.rfile.read(length)) if length else None
        self.server.seen.append((self.command, self.path, self.headers.get("Authorization")))
        if self.headers.get("Authorization") != f"Bearer {self.server.want}":
            return self.reply(401, {})
        models = [{"id": "/model", "parent": None, "max_model_len": 32768}]
        answers = {"/version": {"version": "0.35.0"}, "/v1/models": {"data": models}, "/health": {},
                   "/tokenize": {"count": 5},
                   "/v1/chat/completions": {"choices": [{"finish_reason": "stop", "message": {"content": "ready"}}],
                                            "usage": {"prompt_tokens": 5, "completion_tokens": 2}}}
        self.reply(200 if self.path in answers else 404, answers.get(self.path, {}))

    do_GET = do_POST = handle_request

    def log_message(self, *args):
        pass


def stub_server(test, want):
    """The stub, listening at a port of its own in a thread that the test ends: the server, with what it saw in `seen`."""
    server = http.server.HTTPServer(("127.0.0.1", 0), Stub)
    server.want, server.seen = want, []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    test.addCleanup(thread.join, 5)
    test.addCleanup(server.server_close)
    test.addCleanup(server.shutdown)
    return server


class KeyTests(unittest.TestCase):
    """A server at an https URL is asked with the key from the environment, as a bearer, on every request, and a server at
    loopback over plain HTTP is asked with none. The test reaches the stub over plain HTTP at 127.0.0.1: the https URL is
    made to connect through `http.client.HTTPConnection`, which is the only part of the https path it replaces."""

    def served(self, want=SENTINEL, key=SENTINEL):
        """The stub, and the https URL at its port; `key` is the environment's HF_TOKEN (None: unset)."""
        server = stub_server(self, want)
        environment = {name: value for name, value in os.environ.items() if name != KEY}
        for each in (patch.object(http.client, "HTTPSConnection", http.client.HTTPConnection),
                     patch.dict(os.environ, environment if key is None else {**environment, KEY: key}, clear=True)):
            each.start()
            self.addCleanup(each.stop)
        return server, f"https://127.0.0.1:{server.server_port}"

    def test_every_request_to_an_https_url_carries_the_key_as_a_bearer_a_get_and_a_post_alike(self):
        server, url = self.served()
        model = LocalModel(url, model="/model")
        self.assertEqual(read_server(url, "vllm")["engine_version"], "0.35.0")  # GETs: /version and /v1/models
        self.assertEqual(model.count([{"role": "user", "content": "hi"}]), 5)  # a POST
        self.assertEqual(model([{"role": "user", "content": "hi"}]), "ready")  # two more
        self.assertEqual(model.fetch("/health", timeout=2)[0], 200)
        self.assertEqual({method for method, _, _ in server.seen}, {"GET", "POST"})
        self.assertEqual(len(server.seen), 6)
        self.assertEqual({bearer for _, _, bearer in server.seen}, {f"Bearer {SENTINEL}"})

    def test_a_server_that_wants_another_key_refuses_and_the_error_never_says_either(self):
        server, url = self.served(want="another")
        with self.assertRaises(RuntimeError) as refused:
            LocalModel(url, model="/model").get("/version")
        self.assertEqual(str(refused.exception), "Server returned HTTP 401 at /version")
        self.assertEqual(LocalModel(url, model="/model").fetch("/health")[0], 401)

    def test_a_loopback_http_server_is_asked_with_no_key_though_the_environment_has_one(self):
        server = stub_server(self, "anything")
        with patch.dict(os.environ, {KEY: SENTINEL}):
            model = LocalModel(f"http://127.0.0.1:{server.server_port}", model="/model")
            self.assertEqual(model.fetch("/health")[0], 401)  # it wanted one, and was not sent it
            model.fetch("/v1/models", {"a": 1})
        self.assertEqual(server.seen, [("GET", "/health", None), ("POST", "/v1/models", None)])

    def test_an_https_url_without_the_key_is_refused_before_any_request(self):
        for key in (None, ""):
            server, url = self.served(key=key)
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, f"{KEY}, which is not set"):
                    LocalModel(url, model="t")
                with self.assertRaises(ValueError):
                    read_server(url, "vllm")
            self.assertEqual(server.seen, [])

    def test_a_key_that_is_not_visible_ascii_or_holds_a_quote_or_backslash_is_refused_and_the_message_names_only_the_variable(self):
        # A CR or LF would end the header line, and an HTTP error can echo what it was sent: a " or \ in JSON, escaped.
        for key in (SENTINEL + "\n", SENTINEL + "\r\nX-Other: 1", SENTINEL + " x", " " + SENTINEL, SENTINEL[:6] + "\n" + SENTINEL[6:],
                    SENTINEL + "\t", SENTINEL + "\u00e9", SENTINEL + "\x7f", SENTINEL + "\u2028", SENTINEL + '"', SENTINEL + "\\"):
            server, url = self.served(key=key)
            with self.subTest(key=key):
                with self.assertRaises(ValueError) as refused:
                    LocalModel(url, model="t")
                self.assertEqual(str(refused.exception), f"A server at an https URL is asked with {KEY}, which is not set or is not "
                                                         'made of visible ASCII other than " and \\')
                with self.assertRaises(ValueError):
                    read_server(url, "vllm")
            self.assertEqual(server.seen, [])
        for key in ("!~", "!#[]~"):  # both ends of the visible range, and the neighbours of " and \
            self.assertEqual(LocalModel(self.served(key=key)[1], model="t").token, key)

    def test_the_connection_to_an_https_url_is_made_from_the_host_and_the_port_and_a_timeout_and_nothing_else(self):
        # No `context=`, no `check_hostname`, no `cert_reqs`: what is verified is what the library verifies by default.
        server, url = self.served()
        made = []

        def connection(*args, **kwargs):
            made.append((args, kwargs))
            return http.client.HTTPConnection(*args[:2], timeout=kwargs.get("timeout"))  # the stub is plain HTTP

        model = LocalModel(url, model="/model")
        with patch.object(http.client, "HTTPSConnection", connection):
            model.get("/version")
            model([{"role": "user", "content": "hi"}])
            model.fetch("/health", timeout=2)
        where = ("127.0.0.1", server.server_port)
        self.assertEqual(made, [(where, {"timeout": 300})] * 3 + [(where, {"timeout": 2})])  # a GET, the call's two POSTs, the wait's
