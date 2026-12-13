"""The model's folder, its tokenizer and chat template, thinking off and on.

The folder checks and the rendering of tool calls run offline with the standard library. The real tokenizer's tests are
skipped without transformers and a real model folder: run them with the install's Python (never writing into the
install) and `HALO_MODEL_ROOT` at the folder that holds `Qwen/Qwen3.5-4B/<revision>/`:

    HALO_MODEL_ROOT=... HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 INSTALL/tools/vllm/bin/python -I -B -m unittest discover -s . -p test_token_count.py

The ids' hash below was taken with transformers 4.55.2; the same test under 5.24.1 (Halo's image) shows the two agree.
"""

import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import context_env
from context_env import TOOL as RUN_CODE
import eval as command
import fetch_contextbench
import score
import test_context_env
from halo import RESERVE, THINKING_RESERVE, WINDOW, reserve_for
from local_model import LocalModel
import token_count
from test_eval import FIRST_REQUESTS, PROMPTS, FAMILIES, first_requests
from test_plumbing import ROOT, model_root, scratch
from token_count import MODEL, REVISION, loss_span, model_folder, qwen_counter, qwen_tokenizer, read_folder, render
from token_count import served_model, template_form
from transformers_model import TransformersModel
from contextbench import tokens

USER = {"role": "user", "content": "hello world"}
ARGUMENTS = {"code": "print(1)\nx = {'a': 1}"}
CALL = {"id": "c1", "type": "function", "function": {"name": "run_code", "arguments": json.dumps(ARGUMENTS)}}
ROW = [{"role": "system", "content": "S"}, USER, {"role": "assistant", "content": "", "tool_calls": [CALL]},
       {"role": "tool", "tool_call_id": "c1", "content": "1"}, {"role": "user", "content": "next"},
       {"role": "assistant", "content": "", "tool_calls": [CALL]}]
# A small tool, so what is counted below does not move with the description the harness gives `run_code`.
TOOL = {"name": "run_code", "description": "Runs Python.",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}
FOLDER = os.environ.get(token_count.ROOT_VARIABLE)
REAL = importlib.util.find_spec("transformers") is not None and FOLDER and model_folder().is_dir()
VOCABULARY = ROOT / ".contextbench" / fetch_contextbench.VOCABULARY
O200K = importlib.util.find_spec("tokenizers") is not None and VOCABULARY.is_file()


class Falsy:
    """A tokenizer with no length, so truthiness says it is absent. Renders two ids, never a prefix."""

    name_or_path = f"/anywhere/{MODEL}/{REVISION}"

    def __len__(self):
        return 0

    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        return [len(messages), add_generation_prompt]


class NeedsAQuery:
    """A tokenizer whose template refuses messages with no user turn, as Qwen3.5's does: an id a message, one more for
    the generation prompt."""

    name_or_path = f"/anywhere/{MODEL}/{REVISION}"

    def __init__(self, error="No user query found in messages."):
        self.error = error

    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        if not any(m["role"] == "user" for m in messages):
            raise Exception(self.error)
        return list(range(len(messages) + add_generation_prompt))


def vllm_tokenize(tokenizer, served=None):
    """A stand-in for vLLM's `/tokenize` over `tokenizer`, as `LocalModel.post`: it parses a tool call's JSON-string
    arguments before it renders, renders the chat with the server's default thinking switch, the tools and the
    generation prompt, and tokenizes the text with no special tokens added. `served` collects the texts."""
    def tokenize(path, payload):
        parsed = [{**m, "tool_calls": [{**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"])}}
                                       for c in m["tool_calls"]]} if m.get("tool_calls") else m for m in payload["messages"]]
        text = tokenizer.apply_chat_template(parsed, tools=payload["tools"], tokenize=False, enable_thinking=False,
                                             add_generation_prompt=payload["add_generation_prompt"])
        if served is not None:
            served.append(text)
        return {"count": len(tokenizer(text, add_special_tokens=False)["input_ids"])}
    return tokenize


def openai_form(messages):
    """`messages` as `LocalModel` sends them: each tool call's arguments a JSON string."""
    return [{**m, "tool_calls": [{**c, "function": {**c["function"], "arguments": json.dumps(c["function"]["arguments"])
                                                    if not isinstance(c["function"]["arguments"], str) else c["function"]["arguments"]}}
                                 for c in m["tool_calls"]]} if m.get("tool_calls") else m for m in messages]


class TokenizerGivenTests(unittest.TestCase):
    def test_a_tokenizer_with_no_length_is_used_not_replaced(self):
        with patch("token_count.qwen_tokenizer", side_effect=AssertionError("loaded another")):
            self.assertEqual(qwen_counter(Falsy())([USER]), 2)

    def test_messages_with_no_user_turn_are_counted_between_two_and_an_empty_list_adds_none(self):
        # The template raises on lists with no user turn, including an assistant/tool-only pin-budget subset.
        count = qwen_counter(NeedsAQuery())
        self.assertEqual([count(m) for m in ([], [USER], [USER, USER], ROW[2:4], ROW[2:3], ROW[3:4])], [0, 2, 3, 2, 1, 1])
        with self.assertRaisesRegex(Exception, "template is broken"):  # Another refusal is not this one: it is not hidden.
            qwen_counter(NeedsAQuery("template is broken"))(ROW[2:3])

    def test_the_label_names_the_folder_the_tokenizer_was_loaded_from_and_changes_with_it(self):
        label = qwen_counter(Falsy()).label
        self.assertEqual(label, f"{MODEL} at {REVISION} offline tokenizer and chat template, thinking off")
        other = Falsy()
        other.name_or_path = "/elsewhere/Qwen/Other-Model/" + "0" * 40
        self.assertEqual(qwen_counter(other).label,
                         f"Qwen/Other-Model at {'0' * 40} offline tokenizer and chat template, thinking off")


class FolderTests(unittest.TestCase):
    def test_the_folder_is_the_roots_model_and_revision_and_the_root_is_named_not_assumed(self):
        root = model_root()
        self.assertEqual(model_folder(str(root)), root / MODEL / REVISION)
        self.assertEqual(served_model(model_folder(str(root))), (MODEL, REVISION))
        with patch.dict(os.environ, {token_count.ROOT_VARIABLE: str(root)}):
            self.assertEqual(read_folder(), root / MODEL / REVISION)
        with patch.dict(os.environ), self.assertRaisesRegex(ValueError, f"Set {token_count.ROOT_VARIABLE}"):
            os.environ.pop(token_count.ROOT_VARIABLE, None)
            model_folder()

    def test_a_folder_the_container_cannot_serve_or_the_template_cannot_switch_is_refused(self):
        shard = "model.safetensors-00002-of-00002.safetensors"
        for what, root, said in (
                *((f"no {name}", model_root(without=[name]), name) for name in (*token_count.FILES, shard)),
                ("a template without the switch", model_root(template="{{ messages }}"), "does not read enable_thinking")):
            with self.subTest(what=what):
                with self.assertRaisesRegex(ValueError, said):
                    read_folder(model_folder(str(root)))
        root = model_root()
        (model_folder(str(root)) / shard).unlink()
        (model_folder(str(root)) / shard).symlink_to(model_folder(str(model_root())) / shard)  # A link out of the folder.
        with self.assertRaisesRegex(ValueError, f"lacks {shard} as a regular file"):
            read_folder(model_folder(str(root)))
        for odd in (":", ","):
            with self.assertRaisesRegex(ValueError, "has a : or a , in its path"):
                read_folder(Path(f"/a{odd}b"))

    def test_the_launcher_s_check_prints_the_folder_or_the_refusal_and_reads_nothing_else(self):
        run = lambda root: subprocess.run([sys.executable, "-S", str(ROOT / "token_count.py")], capture_output=True, text=True,
                                          env={"PYTHONDONTWRITEBYTECODE": "1", **({} if root is None else {token_count.ROOT_VARIABLE: str(root)})})
        root = model_root()
        ok, unset, bad = run(root), run(None), run(model_root(without=["config.json"]))
        self.assertEqual((ok.returncode, ok.stdout, ok.stderr), (0, f"{root / MODEL / REVISION}\n", ""))
        self.assertEqual((unset.returncode, unset.stdout), (1, ""))
        self.assertIn(f"Set {token_count.ROOT_VARIABLE}", unset.stderr)
        self.assertEqual((bad.returncode, bad.stdout), (1, ""))
        self.assertIn("lacks config.json as a regular file", bad.stderr)


class TemplateFormTests(unittest.TestCase):
    def test_a_tool_calls_arguments_are_a_mapping_whichever_form_they_came_in(self):
        mapped = template_form(ROW)
        self.assertEqual([m["tool_calls"][0]["function"]["arguments"] for m in mapped if m.get("tool_calls")],
                         [ARGUMENTS, ARGUMENTS])
        self.assertEqual(template_form(mapped), mapped)  # Already mappings: unchanged.
        self.assertEqual(ROW[2]["tool_calls"][0]["function"]["arguments"], json.dumps(ARGUMENTS))  # The input is not touched.
        for kept in (0, 1, 3, 4):
            self.assertIs(mapped[kept], ROW[kept])  # Messages with no call are the same objects.
        self.assertEqual({k: v for k, v in mapped[2]["tool_calls"][0].items() if k != "function"},
                         {"id": "c1", "type": "function"})

    def test_a_row_takes_every_render_the_template_does_and_none_that_raises_on_a_string(self):
        seen = []

        class Template:
            def apply_chat_template(self, messages, **kwargs):
                seen.append((messages, kwargs))
                return []

        render(Template(), ROW, prompt=True)
        messages, kwargs = seen[0]
        self.assertIsInstance(messages[2]["tool_calls"][0]["function"]["arguments"], dict)
        self.assertEqual({k: kwargs[k] for k in ("add_generation_prompt", "enable_thinking", "return_dict", "tokenize")},
                         {"add_generation_prompt": True, "enable_thinking": False, "return_dict": False, "tokenize": True})
        self.assertEqual(kwargs["tools"], [{"type": "function", "function": context_env.TOOL}])


@unittest.skipUnless(REAL, "needs transformers and HALO_MODEL_ROOT at the real model folder")
class QwenRowCountTests(test_context_env.RowCountChecks, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = qwen_tokenizer()

    def counters(self):
        yield "Qwen3.5-4B", qwen_counter(self.tokenizer)


@unittest.skipUnless(REAL, "needs transformers and HALO_MODEL_ROOT at the real model folder")
class QwenCounterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = qwen_tokenizer()
        patcher = patch.object(context_env, "TOOL", TOOL)
        patcher.start()
        cls.addClassCleanup(patcher.stop)

    def text(self, messages, **kwargs):
        return self.tokenizer.apply_chat_template(template_form(messages), tools=[{"type": "function", "function": TOOL}],
                                                  tokenize=False, enable_thinking=False, **kwargs)

    def test_loads_the_pinned_models_folder_and_labels_its_counter_with_it(self):
        self.assertEqual(Path(self.tokenizer.name_or_path), model_folder())
        self.assertEqual(Path(self.tokenizer.name_or_path).name, REVISION)
        self.assertEqual(qwen_counter(self.tokenizer).label,
                         f"{MODEL} at {REVISION} offline tokenizer and chat template, thinking off")
        self.assertEqual(self.tokenizer.name_or_path, str(read_folder()))

    def test_a_string_argument_raises_in_the_template_and_a_mapping_renders_what_the_server_renders(self):
        with self.assertRaises(TypeError):  # The template reads `arguments|items`: this is why rows hold mappings.
            self.tokenizer.apply_chat_template(ROW, tools=[{"type": "function", "function": TOOL}], tokenize=False)
        self.assertIn('<tool_call>\n<function=run_code>\n<parameter=code>\nprint(1)\nx = {\'a\': 1}\n</parameter>\n</function>\n'
                      '</tool_call><|im_end|>\n', self.text(ROW))
        # What `render` counts is what the template makes of the mapping, whichever form the messages came in.
        self.assertEqual(render(self.tokenizer, ROW, prompt=False),
                         self.tokenizer(self.text(ROW), add_special_tokens=False)["input_ids"])

    def test_thinking_is_off_in_the_prompt_and_the_prompt_is_a_token_prefix_of_the_row(self):
        prompt = self.text(ROW[:-1], add_generation_prompt=True)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        self.assertEqual(self.text(ROW, add_generation_prompt=False)[:len(prompt)], prompt)
        # An assistant turn before the last user message renders with no think block; one after it, with the closed one.
        text = self.text(ROW)
        before, after = text.split("next", 1)
        self.assertIn("<|im_start|>assistant\n<tool_call>", before)
        self.assertEqual(after.count("<think>\n\n</think>\n\n"), 1)
        count = qwen_counter(self.tokenizer)
        self.assertEqual(count(ROW[:-1]), len(render(self.tokenizer, ROW[:-1], prompt=True)))
        self.assertEqual(loss_span(self.tokenizer, ROW), count(ROW[:-1]))

    def test_the_counts_and_the_ids_of_a_row_are_the_pinned_ones_that_transformers_5_24_1_must_also_give(self):
        ids = render(self.tokenizer, ROW, prompt=False)
        self.assertEqual((len(ids), len(render(self.tokenizer, ROW[:-1], prompt=True)), qwen_counter(self.tokenizer)([USER])),
                         (EXPECTED["row"], EXPECTED["prompt"], EXPECTED["user"]))
        self.assertEqual(hashlib.sha256(json.dumps(ids).encode()).hexdigest(), EXPECTED["sha256"])

    def test_a_row_alone_counts_what_it_adds_to_a_conversation_that_has_a_user_turn_before_and_after(self):
        count = qwen_counter(self.tokenizer)
        self.assertEqual(count([]), 0)
        for rows in (ROW[2:3], ROW[3:4], ROW[2:4], ROW[2:4] + ROW[5:]):  # No user turn in any of them.
            with self.subTest(rows=[m["role"] for m in rows]):
                self.assertGreater(count(rows), 0)
        # An assistant row before a later user turn renders with no think block: its count alone is its count there.
        self.assertEqual(count(ROW[2:4]), count([USER, *ROW[2:4], USER]) - count([USER, USER]))
        self.assertEqual(count(ROW[2:4]), count(ROW[:5]) - count([ROW[0], USER, ROW[4]]))

    def test_loss_starts_where_the_prompt_ends_and_covers_the_whole_reply(self):
        call = {"role": "assistant", "content": "", "tool_calls": [CALL]}
        for reply, shown in ((call, "<tool_call>\n<function=run_code>\n<parameter=code>\nprint(1)\nx = {'a': 1}\n</parameter>\n"
                                    "</function>\n</tool_call><|im_end|>\n"),
                             ({"role": "assistant", "content": "done"}, "done<|im_end|>\n")):
            row = render(self.tokenizer, [USER, reply], prompt=False)
            start = loss_span(self.tokenizer, [USER, reply])
            self.assertEqual(start, len(render(self.tokenizer, [USER], prompt=True)))  # After the closed think block.
            self.assertEqual(self.tokenizer.decode(row[start:]), shown)

    def test_a_row_whose_prompt_is_not_a_prefix_has_no_span(self):
        # An assistant turn before a later user message renders with no think block; as part of the prompt, it has one.
        self.assertIsNone(loss_span(self.tokenizer, [USER, {"role": "assistant", "content": "done"}, USER]))

    def test_cutoff_call_renders_and_counts_offline_and_through_both_server_paths(self):
        raw = '{"code": "print(1)'
        count = qwen_counter(self.tokenizer)
        for engine in ("vllm", "llama.cpp"):
            with self.subTest(engine=engine):
                e = context_env.Environment(count=count, sandbox=test_context_env.scratch() / "python")
                e.reset("S", "I")
                e.deliver("first operation")
                self.addCleanup(e.close)
                rendered = []
                chats = []
                def post(path, payload):
                    if path == "/apply-template":
                        prompt = self.text(payload["messages"], add_generation_prompt=True)
                        rendered.append(prompt)
                        self.assertEqual(payload["parallel_tool_calls"], False)
                        return {"prompt": prompt}
                    if path == "/tokenize":
                        if engine == "vllm":
                            return vllm_tokenize(self.tokenizer, rendered)(path, payload)
                        self.assertEqual((payload["add_special"], payload["parse_special"]), (True, True))
                        return {"tokens": self.tokenizer(payload["content"], add_special_tokens=True)["input_ids"]}
                    self.assertEqual(path, "/v1/chat/completions")
                    # Chat rendering must accept the same stored call as the counters do.
                    chats.append(self.text(payload["messages"], add_generation_prompt=True))
                    message = ({"content": None, "tool_calls": [{"function": {"name": "run_code", "arguments": raw}}]}
                               if len(chats) == 1 else {"content": "ready"})
                    return {"choices": [{"finish_reason": "length" if len(chats) == 1 else "stop", "message": message}],
                            "usage": {"prompt_tokens": count(payload["messages"]), "completion_tokens": 2048}}
                model = LocalModel(model="offline-test", tools=[TOOL], engine=engine)
                model.post = post
                e.step(model(e.context()))
                messages = e.context()
                stored = json.loads(messages[-2]["tool_calls"][0]["function"]["arguments"])
                self.assertEqual(stored, {"arguments": raw})
                self.assertTrue(messages[-1]["is_error"])
                self.assertTrue(messages[-1]["content"].endswith("Call cut off at reply cap (2048 tokens)"))
                self.assertEqual((e.bad_calls, model.truncated_calls), (1, 1))
                self.assertGreater(count(messages), count(messages[:-2]))
                self.assertEqual(model.count(messages), count(messages))
                expected = self.text(messages, add_generation_prompt=True)
                self.assertIn(raw, expected)
                self.assertEqual(rendered[-1], expected)
                self.assertEqual(model(messages), "ready")
                self.assertEqual(chats[-1], expected)
                self.assertIsNone(e.executor)  # The partial source never ran.

    def test_the_servers_tokenize_renders_the_text_the_rows_count_and_counts_the_same(self):
        """vLLM parses a tool call's JSON-string arguments before it renders, and `/tokenize` renders the chat with the
        server's default thinking switch, the tools and the generation prompt, then tokenizes it with no special tokens
        added. The stand-in takes those steps with the same template, so its text and its count are the server's;
        `LocalModel.count` sends it the OpenAI form."""
        tokenizer, served = self.tokenizer, []
        tokenize = vllm_tokenize(tokenizer, served)

        model = LocalModel(model="stand-in", tools=[TOOL])
        for messages in (ROW[:-1], ROW[:2], ROW[:4], ROW[:5]):
            with patch.object(model, "post", tokenize):
                count = model.count(messages)
            self.assertEqual(count, qwen_counter(tokenizer)(messages))  # The server's form, counted offline.
            self.assertEqual(count, qwen_counter(tokenizer)(template_form(messages)))  # The row's form.
            self.assertEqual(served[-1], self.text(messages, add_generation_prompt=True))  # The same text, not only the same count.
        # What went to the server is the string form, and a row holds the mapping the same call parses to.
        self.assertTrue(all(isinstance(c["function"]["arguments"], str) for m in ROW[:-1] for c in m.get("tool_calls", [])))
        self.assertEqual(json.loads(CALL["function"]["arguments"]), template_form(ROW)[2]["tool_calls"][0]["function"]["arguments"])


class Asked(Exception):
    """Raised by a stand-in once it has the first chat request: the episode need go no further."""


@unittest.skipUnless(REAL, "needs transformers and HALO_MODEL_ROOT at the real model folder")
class ImageRouteTests(unittest.TestCase):
    """What `eval.py` has the model read in Halo's image is what the vLLM runs sent it."""

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = qwen_tokenizer()
        end_of_text = json.loads((model_folder() / "config.json").read_text())["text_config"]["eos_token_id"]
        cls.model = SimpleNamespace(config=SimpleNamespace(get_text_config=lambda: SimpleNamespace(eos_token_id=end_of_text)))

    def first_request(self, family, model, thinking=False):
        """`family`'s task of seed 7 in context mode, run until the stand-in `model` stops it at its first request."""
        task = next(task for task in score.fresh_tasks(7) if task["family"] == family)
        with contextlib.suppress(Asked):
            score.run_episode(family, task["seed"], model, scratch() / "first", mode="context", reserve=reserve_for(thinking),
                              counter=qwen_counter(self.tokenizer, thinking=thinking), evaluation=True)

    def image_request(self, family, thinking):
        """The ids, the cap and the stops the image route's first request gives the model."""
        image, sent = TransformersModel(self.model, self.tokenizer, "stand-in", version="0", tools=[RUN_CODE], thinking=thinking), []

        def generate(ids, cap, stops):
            sent.append((ids, cap, stops))
            raise Asked
        image.generate = generate
        self.first_request(family, image, thinking)
        return sent[0]

    def test_thinking_off_the_first_request_is_the_tokens_28a1ebc_gave_and_on_it_opens_the_think_block_at_the_thinking_reserve(self):
        ids, cap, stops = self.image_request("kv_store", False)
        self.assertEqual((len(ids), hashlib.sha256(json.dumps(ids).encode()).hexdigest(), cap),
                         (3146, "23c3769125f169cf8b0697b4621c8dcba5b04400abb6eeb13d7b0a75717f3f92", RESERVE))
        thought, cap, stops = self.image_request("kv_store", True)
        closed, opened = "<think>\n\n</think>\n\n", "<think>\n"
        self.assertEqual(self.tokenizer.decode(thought), self.tokenizer.decode(ids)[:-len(closed)] + opened)
        self.assertEqual(cap, THINKING_RESERVE)

    def test_the_first_request_of_every_family_is_the_same_tokens_on_both_routes(self):
        for family in ("kv_store", "log_triage", "needle_retention", "sudoku_sketchpad"):
            with self.subTest(family=family):
                # The vLLM route: `LocalModel` builds the request, and the server renders its messages and tools with its
                # default thinking switch and tokenizes the text (`vllm_tokenize`), as the launcher's runs did.
                host, chats, served = LocalModel(model="stand-in", tools=[RUN_CODE]), [], []
                tokenize = vllm_tokenize(self.tokenizer, served)

                def post(path, payload=None):
                    if path == "/tokenize":
                        return tokenize(path, payload)
                    chats.append(payload)
                    raise Asked
                with patch.object(host, "post", post):
                    self.first_request(family, host)
                expected = self.tokenizer(served[-1], add_special_tokens=False)["input_ids"]  # The text of that request's count.
                # The image route: the same `LocalModel`, answered in this process; what reaches `generate` is the model's input.
                image, sent = TransformersModel(self.model, self.tokenizer, "stand-in", version="0", tools=[RUN_CODE]), []

                def generate(ids, cap, stops):
                    sent.append((ids, cap, stops))
                    raise Asked
                image.generate = generate
                self.first_request(family, image)
                self.assertGreater(len(expected), 1000)
                self.assertEqual(sent[0][0], expected)
                # It stops at the end of turn and at the config's end of text, `<|endoftext|>`: both ids.
                self.assertEqual(sent[0][1:], (chats[0]["max_tokens"], sorted(self.tokenizer.convert_tokens_to_ids(
                    ["<|im_end|>", "<|endoftext|>"]))))
                self.assertEqual(self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|im_end|>"))
                self.assertEqual(chats[0]["max_tokens"], min(RESERVE, WINDOW - len(expected)))
                self.assertEqual(len(expected), qwen_counter(self.tokenizer)(chats[0]["messages"]))  # The Environment's own count.
                self.assertTrue(self.tokenizer.decode(expected).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))

    def test_each_prompts_first_request_is_the_same_tokens_as_the_single_prompt_run_sent_at_28a1ebc(self):
        """`eval.py` runs the plain guide and then the general recipe: each family's first request, under each, is the
        tokens (the count and the ids' sha256) the one-prompt command sent at the head before, which `FIRST_REQUESTS` holds."""
        image = TransformersModel(None, self.tokenizer, "stand-in", version="0", tools=[RUN_CODE])

        def tokens(messages):
            ids = image.encode({"messages": messages, "tools": [{"type": "function", "function": RUN_CODE}]})
            return {"tokens": len(ids), "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
        asked = first_requests(tokens)
        self.assertEqual(len(asked), len(PROMPTS) * len(FAMILIES))
        self.assertEqual([found for _, found in asked], [
            {key: FIRST_REQUESTS[prompt][family][key] for key in ("tokens", "ids_sha256")} for prompt in PROMPTS for family in FAMILIES])

    def test_a_request_after_a_tool_call_is_the_same_tokens_on_both_routes(self):
        """The first request holds no tool call: this one does, its arguments the JSON string the server is sent and parses."""
        messages = [{"role": "system", "content": "You answer with code."}, {"role": "user", "content": "Count the é."},
                    {"role": "assistant", "content": "On it.", "tool_calls": [
                        {"id": "call-0", "type": "function", "function": {
                            "name": "run_code", "arguments": json.dumps({"code": "print('é')\nx = {\"a\": 1}"})}}]},
                    {"role": "tool", "tool_call_id": "call-0", "content": "[Stdout]\né\n"}]
        host = LocalModel(model="stand-in", tools=[RUN_CODE])
        with patch.object(host, "post", vllm_tokenize(self.tokenizer)):
            expected = host.count(messages)
        image = TransformersModel(None, self.tokenizer, "stand-in", version="0", tools=[RUN_CODE])
        self.assertGreater(expected, 100)
        self.assertEqual(image.count(messages), expected)


@unittest.skipUnless(REAL, "needs transformers and HALO_MODEL_ROOT at the real model folder")
class ThinkingTests(unittest.TestCase):
    """With the template's thinking on: the generation prompt opens the think block, a reply's reasoning is counted where the
    template keeps it (after the last user message; before it, it drops), and on a row it is under the loss."""

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = qwen_tokenizer()

    def test_the_generation_prompt_opens_the_think_block_where_off_closes_an_empty_one_and_the_label_says_which(self):
        on, off = (self.tokenizer.decode(render(self.tokenizer, [USER], prompt=True, thinking=t)) for t in (True, False))
        self.assertTrue(on.endswith("<|im_start|>assistant\n<think>\n"))
        self.assertEqual(on.removesuffix("<think>\n"), off.removesuffix("<think>\n\n</think>\n\n"))
        self.assertEqual(qwen_counter(self.tokenizer, thinking=True).label,
                         f"{MODEL} at {REVISION} offline tokenizer and chat template, thinking on")

    def test_reasoning_after_the_last_user_message_is_counted_and_reasoning_before_it_drops(self):
        call = {"role": "assistant", "content": "", "tool_calls": [CALL], "reasoning_content": "I will print one."}
        bare = {key: value for key, value in call.items() if key != "reasoning_content"}
        result = {"role": "tool", "tool_call_id": "c1", "content": "1"}
        count = qwen_counter(self.tokenizer, thinking=True)
        text = self.tokenizer.decode(render(self.tokenizer, [USER, call, result], prompt=True, thinking=True))
        self.assertIn("<|im_start|>assistant\n<think>\nI will print one.\n</think>\n\n<tool_call>", text)
        self.assertGreater(count([USER, call, result]) - count([USER, bare, result]), 4)
        self.assertEqual(count([USER, call, result, USER]), count([USER, bare, result, USER]))  # a user turn after it: dropped
        self.assertNotIn("I will print one.", self.tokenizer.decode(render(self.tokenizer, [USER, call, result, USER], prompt=True,
                                                                           thinking=True)))

    def test_a_row_s_loss_holds_the_reply_s_reasoning_its_close_and_the_reply_after_a_prompt_that_is_a_token_prefix(self):
        for reply, shown in (({"role": "assistant", "content": "", "tool_calls": [CALL], "reasoning_content": "I will print one."},
                              "I will print one.\n</think>\n\n<tool_call>\n<function=run_code>\n<parameter=code>\nprint(1)\n"
                              "x = {'a': 1}\n</parameter>\n</function>\n</tool_call><|im_end|>\n"),
                             ({"role": "assistant", "content": "done", "reasoning_content": "Nothing to do."},
                              "Nothing to do.\n</think>\n\ndone<|im_end|>\n")):
            with self.subTest(reply=reply["content"]):
                row = render(self.tokenizer, [USER, reply], prompt=False, thinking=True)
                start = loss_span(self.tokenizer, [USER, reply], thinking=True)
                self.assertEqual(start, len(render(self.tokenizer, [USER], prompt=True, thinking=True)))
                self.assertEqual(self.tokenizer.decode(row[start:]), shown)

    def test_rows_from_a_full_score_recorded_episode_pass_the_guards_in_the_4b_s_tokens(self):
        import sft_rows
        from policies import POLICIES
        for thinking in (False, True):
            with self.subTest(thinking=thinking):
                def teacher(messages):  # The ideal policy, with its reasoning when thinking is on.
                    action = POLICIES["kv_store"]()(messages)
                    if not thinking:
                        return action
                    return {**({"text": action} if isinstance(action, str) else action), "reasoning": f"Turn {len(messages)}."}
                run, count = scratch() / "run", qwen_counter(self.tokenizer, thinking=thinking)
                condition = {**score.STUB, "engine": "api", "thinking": score.thinking({token_count.SWITCH: thinking})}
                # ContextBench counts the snapshots without tiktoken, as in the image: this Python's tiktoken would fetch its
                # vocabulary where it has none cached.
                with patch.dict(score.PARAMETERS, {"kv_store": dict(records=2, queries=1)}), \
                        patch.object(tokens, "_ENCODER", None), patch.object(tokens, "_ENCODER_NAME", "_failed"):
                    row, = score.score_slice(run, lambda: teacher, model_name="example-org/teacher-model", revision=None,
                                             mode="context", counter=count, reserve=reserve_for(thinking), condition=condition,
                                             split="train", tasks=[{"family": "kv_store", "seed": 1000}])
                self.assertEqual(row["reward"], 1.0)
                summary = sft_rows.write_rows(scratch() / "rows", thinking=thinking, runs=[run])
                rows = [json.loads(line) for line in Path(summary["path"]).read_text().splitlines()]
                self.assertEqual(summary["rows"], len(rows))
                self.assertGreater(len(rows), 2)
                self.assertEqual(summary["loss_span"], {"checked": len(rows), "passed": len(rows), "failures": []})
                self.assertEqual(summary["counter"], count.label)
                self.assertLessEqual(summary["largest_row"]["tokens"], sft_rows.MAX_LENGTH)
                for each in rows:
                    self.assertEqual(each["tools"], [{"type": "function", "function": RUN_CODE}])
                    span = loss_span(self.tokenizer, each["messages"], thinking)
                    said = self.tokenizer.decode(render(self.tokenizer, each["messages"], prompt=False, thinking=thinking)[span:])
                    if thinking:
                        self.assertTrue(said.startswith(f"Turn {len(each['messages']) - 1}.\n</think>\n\n"), said)
                    else:
                        self.assertNotIn("</think>", said)

# What tiktoken (0.12.0) counts of these, in order: `token_count.o200k` must count the same.
O200K_SAMPLES = ["hello world", "Hello, World! 123456789 and 1,234.5%", "  leading spaces\n\n\ttabs\r\n  and a trailing   ",
                 "héllo wörld — ünïcode ✓ 日本語のテキスト 😀🙂", "<|endoftext|> and <|im_end|> are plain text here",
                 "x = {'a': [1, 2, 3]}\nprint(x)  # it's DON'T we're I'LL", "SET K00042 = glacier willow spruce orbit #fe0c3935",
                 "a" * 300, "ΑΒΓ αβγ ДОМ дом ñ Ǆǅǆ ﬃ", "\n\n\n   \n"]
O200K_COUNTS = [2, 16, 12, 18, 18, 24, 15, 38, 19, 2]


@unittest.skipUnless(O200K, "needs tokenizers and the pinned o200k vocabulary in .contextbench/")
class O200kTests(unittest.TestCase):
    """ContextBench counts a context's tokens with tiktoken's o200k_base. Halo's image has none: `eval.py` builds the count
    through `tokenizers` from the public vocabulary file `contextbench.json` pins, and gets the same numbers."""

    @classmethod
    def setUpClass(cls):
        cls.encoder = token_count.o200k(VOCABULARY)

    def test_the_vocabulary_is_the_one_contextbench_json_pins_for_the_launcher_and_the_fetcher(self):
        pin = json.loads((ROOT / "contextbench.json").read_text())["vocabulary"]
        self.assertEqual(hashlib.sha256(VOCABULARY.read_bytes()).hexdigest(), pin["sha256"])
        self.assertEqual(pin["url"].rpartition("/")[2], fetch_contextbench.VOCABULARY)

    def test_it_counts_what_tiktoken_counts(self):
        self.assertEqual([len(self.encoder.encode(text, disallowed_special=())) for text in O200K_SAMPLES], O200K_COUNTS)
        try:  # Where tiktoken is installed and holds the vocabulary (`TIKTOKEN_CACHE_DIR`), against it as well.
            import tiktoken
            reference = tiktoken.get_encoding("o200k_base")
        except Exception:
            return
        for text in O200K_SAMPLES:
            self.assertEqual(self.encoder.encode(text, disallowed_special=()), reference.encode(text, disallowed_special=()))

    def test_contextbench_counts_with_it_once_eval_hands_it_over_and_graders_then_report_the_count_exact(self):
        from contextbench.graders.base import EXACT_TOKEN_METHOD
        with patch.object(tokens, "_ENCODER", None), patch.object(tokens, "_ENCODER_NAME", "_failed"):  # No tiktoken, as in the image.
            self.assertEqual(tokens.encoder_name(), "approx_chars3")
            command.use_o200k()
            self.assertEqual(tokens.encoder_name(), EXACT_TOKEN_METHOD)
            messages = [{"role": "user", "content": O200K_SAMPLES[1]}, {"role": "assistant", "content": O200K_SAMPLES[3], "tool_calls": [
                {"function": {"name": "run_code", "arguments": O200K_SAMPLES[5]}}]}]
            self.assertEqual(tokens.count_tokens(messages), (16 + 18 + 2 + 24, EXACT_TOKEN_METHOD))  # The turn, the reply, the tool's name, its arguments


# What the real tokenizer gave for ROW with the small TOOL above, under transformers 4.55.2 in the install: the row's ids
# and their hash, the prompt before its last message, and one message. Taken again under 5.24.1, they must be the same.
EXPECTED = {"row": 369, "prompt": 329, "user": 268,
            "sha256": "180c2798d673695a47badb7aa2b6b52dc972bd6fd3d7f6681b63455070670fa3"}


if __name__ == "__main__":
    unittest.main()
