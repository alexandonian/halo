"""Offline transition tests; no model, release task or held-out data is read."""

from copy import deepcopy
import contextlib
import io
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import unittest
from unittest.mock import patch

from code_runner import CodeRunner, DISK_LIMIT, folder_bytes
from context_env import (Context, ContextError, Environment, FIXED, TEXT, TOOL, offload_action, offload_text,
                         render_notice, DryRun, Receipt, fenced_code)
from halo import Agent, CELL_SECONDS, WINDOW, RESERVE
from local_model import LocalModel
from score import ContextStub, run_episode
from contextbench import stream as proto
from contextbench.graders import grader_for
from contextbench.runner import DEFAULT_SYSTEM_PROMPT
import context_env
from test_plumbing import ROOT, scratch
from test_local_model import Server


def count(messages):
    return sum(len(m["content"]) // 3 for m in messages)


class RowCountChecks:
    """The same public notice/receipt checks for each real or server-backed counter."""

    def added(self, c, row):
        messages = [c.render(m) for m in c.rows]
        index = c.rows.index(row)
        return c.count(messages) - c.count(messages[:index] + messages[index + 1:])

    def test_each_role_is_priced_by_what_it_adds_to_a_context(self):
        for label, counter in self.counters():
            for role in ("user", "assistant", "tool"):
                for body in ("", "hi", "The scan found two modules. " * 4):
                    with self.subTest(counter=label, role=role, body=body):
                        c = Context(counter, 32768)
                        c.append("system", "System instructions.")
                        c.append("user", "Before the row.")
                        if role == "tool":
                            c.append("assistant", "", tool_calls=[context_env.tool_call("c1", {"code": "print(1)"})])
                        row = c.append(role, body, **({"tool_call_id": "c1"} if role == "tool" else {}))
                        c.append("user", "After the row.")
                        expected = self.added(c, row)
                        v = c.read()
                        v.by_id(row.id).text = "Shorter wording."
                        change = c.write(v, dry_run=True).changes[0]
                        self.assertAlmostEqual(change["tokens_before"], expected, delta=3)

    def test_notice_rows_and_kind_totals_exclude_request_overhead(self):
        for label, counter in self.counters():
            with self.subTest(counter=label):
                e = Environment(count=counter, window=1024, sandbox=scratch())
                e.reset(system="System instructions.", instruction="Task instructions.")
                e.ctx.append("assistant", "The scan found two modules. " * 4,
                             tool_calls=[context_env.tool_call("c1", {"code": "print(1)"})])
                e.ctx.append("tool", "The modules are alpha and beta. " * 4, tool_call_id="c1")
                e.deliver("Keep alpha and beta for the next step. " * 4)
                lines = re.findall(r"^(reply text|tool result|user message) (m\d+): about (\d+) tokens;", e.notice, re.M)
                self.assertEqual(len(lines), 3)
                for kind, ident, tokens in lines:
                    row = next(m for m in e.ctx.rows if m.id == ident)
                    # Removing the last user turn changes an earlier assistant's thinking wrapper by four tokens.
                    self.assertAlmostEqual(int(tokens), self.added(e.ctx, row), delta=4)
                    self.assertIn(f"{kind}: 1 in all, about {tokens} tokens", e.notice)

    def test_small_change_receipt_and_dry_run_price_rows_without_request_overhead(self):
        for label, counter in self.counters():
            with self.subTest(counter=label):
                c = Context(counter, 32768)
                c.append("user", "Before the row.")
                row = c.append("user", "hi")
                c.append("user", "After the row.")
                before = self.added(c, row)
                v = c.read()
                v.by_id(row.id).text = "hello there"
                dry = c.write(v, dry_run=True)
                receipt = c.write(v)
                self.assertEqual(receipt.changes, dry.changes)
                self.assertEqual(dry.tokens_before, counter([c.render(m) for m in c.rows]))
                c.apply()
                after = self.added(c, c.rows[1])
                self.assertEqual(dry.tokens_after, counter([c.render(m) for m in c.rows]))
                self.assertAlmostEqual(receipt.changes[0]["tokens_before"], before, delta=3)
                self.assertAlmostEqual(receipt.changes[0]["tokens_after"], after, delta=3)


class ServerRowCountTests(RowCountChecks, unittest.TestCase):
    def counters(self):
        class Overhead(Server):
            def prompt(self, payload):
                return "overhead " * 500 + super().prompt(payload)

        for engine in ("llama.cpp", "vllm"):
            model = LocalModel(model="offline-test", engine=engine, tools=[TOOL])
            model.post = Overhead(model.llama)
            yield engine, model.count

    def test_threshold_notice_counts_neighbours_once_per_counter(self):
        for engine, counter in self.counters():
            server = counter.__self__.post
            for cold in (True, False):
                with self.subTest(engine=engine, cold=cold):
                    server.sent.clear()
                    # A fresh Context with the same server counter, including a newly bound method.
                    e = Environment(count=counter.__self__.count, window=16384, sandbox=scratch())
                    e.reset()
                    for _ in range(199):
                        e.ctx.append("user", "payload " * 20)
                    e.deliver("payload " * 20)
                    self.assertEqual(len(e.ctx.rows), 203)
                    self.assertIn("user message: 200 in all", e.notice)
                    counts = {path: sum(p == path for p, _ in server.sent) for path in ("/apply-template", "/tokenize")}
                    expected = 202 + cold  # Two whole-context counts, 200 rows, one cold baseline.
                    self.assertEqual(counts, {"/apply-template": expected if engine == "llama.cpp" else 0,
                                              "/tokenize": expected})
                    baseline = [{"role": "user", "content": "."}] * 2
                    self.assertEqual(sum(payload.get("messages") == baseline for _, payload in server.sent), int(cold))


class ContextTests(unittest.TestCase):
    def test_readme_context_primitive_example(self):
        _, found, section = (ROOT / "README.md").read_text().partition("## The context primitive\n")
        self.assertTrue(found, "README needs the context primitive section")
        section = section.split("\n## ", 1)[0]
        blocks = re.findall(r"^```python\n(.*?)^```$", section, re.M | re.S)
        self.assertEqual(len(blocks), 1)
        namespace, output = {}, io.StringIO()
        with patch("code_runner.ISOLATION", "bwrap"), contextlib.redirect_stdout(output):
            exec(compile(blocks[0], "<README context primitive>", "exec"), namespace)
        e = namespace["env"]
        self.assertIn("Receipt(changes=[", output.getvalue())
        self.assertIn("'to': 'offloaded'", output.getvalue())
        self.assertEqual(e.ctx.edits, 1)
        row = e.ctx.rows[FIXED]
        self.assertEqual(row.state, "offloaded")
        original = e.ctx.read().original(row.id).text
        self.assertEqual((e.sandbox / "original.txt").read_text(), original)
        self.assertNotIn(original, str(e.context()))
        self.assertEqual(e.context()[-1]["content"], "The scan is saved.")
        self.assertIsNone(e.executor)

    def context(self):
        c = Context(count, 32768)
        for role in ["user", "assistant", "user", "assistant"]:
            c.append(role, "Keep all important facts. " * 100)
        return c

    def test_the_tool_is_run_code_with_two_parameters_and_the_three_offload_frames_fill_in(self):
        self.assertEqual((TOOL["name"], list(TOOL["parameters"]["properties"]), TOOL["parameters"]["required"]),
                         ("run_code", ["code", "timeout_seconds"], ["code"]))
        for role, frame in (("user", "[Input m000001 offloaded: p]"), ("assistant", "[Reply m000001 offloaded: p]"),
                            ("tool", "[Output m000001 offloaded: p]")):
            self.assertEqual(offload_text(role, "p", "m000001"), frame)

    def test_the_notice_says_how_full_the_window_is_and_what_can_be_edited_and_repeats_nothing_said_before(self):
        data = {"tokens": 8245, "window": 32768, "totals": [{"kind": "user_message", "count": 2, "tokens": 23},
                                                          {"kind": "tool_result", "count": 1, "tokens": 90}],
                "candidates": [{"kind": "tool_result", "id": "m000009", "tokens": 90, "action": "A"}]}
        self.assertEqual(render_notice(data), "\n".join([
            "<system-reminder>", "<context>", "Notice: context is 25% full (about 8245 of 32768 tokens).",
            "What you can edit, in all:", "user message: 2 in all, about 23 tokens",
            "tool result: 1 in all, about 90 tokens", "The largest of each kind, in step order:",
            "tool result m000009: about 90 tokens; A", "</context>", "</system-reminder>"]))
        self.assertNotIn(TEXT["policy"][:40], render_notice(data))

    def test_repeated_collapse_has_unique_ordered_coverage_without_tombstones(self):
        c = self.context(); saved = c.read(); ids = [m.id for m in c.rows]
        sizes = []
        for _ in range(30):
            v = c.read(); v.collapse([m.id for m in v.messages], summary="Keep the facts.")
            c.write(v, allow_loss=True); c.apply()
            self.assertEqual(len(c.rows), 1)
            self.assertEqual([r["id"] for r in c.rows[0].replaces], ids)
            self.assertEqual(c.rows[0].role, "user")
            self.assertEqual(len(c.rows[0].content), 2)
            self.assertEqual(c.rows[0].content[0]["text"], "Keep the facts.")
            self.assertEqual(c.rows[0].provider()["content"][1]["text"], '\n[Summary covers: ' + ', '.join(ids) + ']')
            sizes.append(len(json.dumps(c.dump())))
        self.assertLess(sizes[-1], sizes[0] * 10)
        self.assertEqual(c.read().original(ids[0]).text, saved.messages[0].text)

    def test_overlapping_or_reversed_coverage_is_refused(self):
        c = self.context(); v = c.read()
        v.collapse([m.id for m in v.messages], summary="facts")
        v.messages[0].replaces.append(deepcopy(v.messages[0].replaces[0]))
        with self.assertRaises(ContextError): c.write(v, allow_loss=True)
        v = c.read(); v.collapse([m.id for m in v.messages], summary="facts")
        v.messages[0].replaces.reverse()
        with self.assertRaises(ContextError): c.write(v, allow_loss=True)
        v = c.read(); v.collapse([m.id for m in v.messages], summary="facts")
        v.messages.append(deepcopy(c.archive[c.rows[0].id]))
        with self.assertRaisesRegex(ContextError, "Overlapping"):
            c.write(v, allow_loss=True)
        v = c.read(); v.collapse([m.id for m in v.messages], summary="facts")
        c.write(v, allow_loss=True); c.apply()
        v = c.read(); v.collapse([v.messages[0].id], summary="partial")
        v.messages[0].replaces = v.messages[0].replaces[:1]
        with self.assertRaisesRegex(ContextError, "Overlapping"):
            c.write(v, allow_loss=True)

    def test_summary_over_ten_keeps_separate_contract_coverage_block(self):
        c = self.context()
        for _ in range(7): c.append("user", "more facts")
        v = c.read(); ids = [m.id for m in v.messages]
        v.collapse(ids, summary="A model-authored summary")
        c.write(v, allow_loss=True); c.apply()
        self.assertEqual(c.rows[0].provider()["content"], [
            {"type": "text", "text": "A model-authored summary"},
            {"type": "text", "text": f"\n[Summary covers 11 messages, {ids[0]} to {ids[-1]}]"}])

    def test_receipt_and_dry_run_use_documented_shapes(self):
        from dataclasses import fields
        c = self.context(); v = c.read(); v.messages[0].offload("facts")
        dry = c.write(v, dry_run=True)
        self.assertIsInstance(dry, DryRun)
        self.assertEqual({f.name for f in fields(dry)}, {"tokens_before", "tokens_after", "warnings", "changes", "lost"})
        receipt = c.write(v)
        self.assertIsInstance(receipt, Receipt)
        self.assertEqual([f.name for f in fields(receipt)], ["changes"])  # all the guide says a receipt lists
        self.assertEqual(receipt.changes, dry.changes)
        self.assertEqual(set(receipt.changes[0]), {"id", "from", "to", "tokens_before", "tokens_after"})
        self.assertNotIn("namespace(", repr(receipt))
        self.assertNotIn("namespace(", repr(dry))
        c.apply()
        self.assertEqual(c.write(c.read()).changes, [])

    def test_text_edit_of_an_offloaded_row_is_edited_and_keeps_the_original(self):
        c = self.context()
        row = c.rows[0]
        original = row.text
        v = c.read(); v.by_id(row.id).offload("facts")
        c.write(v); c.apply()
        v = c.read(); v.by_id(row.id).text = "Shorter wording."
        receipt = c.write(v); c.apply()
        written = c.read().by_id(row.id)
        self.assertEqual((written.state, written.text), ("edited", "Shorter wording."))
        self.assertEqual(receipt.changes[0]["to"], "edited")
        self.assertEqual(c.read().original(row.id).text, original)

    def test_unknown_visible_message_names_the_requested_id(self):
        with self.assertRaises(ContextError) as refused:
            self.context().read().by_id("missing-row")
        self.assertEqual(str(refused.exception), "Unknown visible message: missing-row")
        self.assertEqual(refused.exception.ids, ["missing-row"])

    def test_split_tool_pairs_name_both_visible_message_ids(self):
        c = self.context()
        call = c.append("assistant", "", tool_calls=[context_env.tool_call("c1", {"code": "print(1)"})])
        result = c.append("tool", "1", tool_call_id="c1")
        for row in (call, result):
            for collapse in (False, True):
                with self.subTest(row=row.id, collapse=collapse):
                    v = c.read()
                    if collapse:
                        v.collapse([row.id], summary="A summary.")
                    else:
                        v.messages.remove(v.by_id(row.id))
                    with self.assertRaises(ContextError) as refused:
                        c.write(v, allow_loss=True)
                    self.assertEqual(str(refused.exception),
                                     f"Keep tool calls and results together: {call.id}, {result.id}")
                    self.assertEqual(refused.exception.ids, [call.id, result.id])

    def test_traceback_shows_the_cell_source_line_and_its_line_number(self):
        e = Environment(count=count, sandbox=scratch())
        e.reset()
        self.addCleanup(e.close)
        def run(code):
            output = e.step({"name": "run_code", "arguments": {"code": code}})["output"]
            for hidden in ("code_runner.py", "context_env.py", "exec(compile(", "raise ContextError(",
                           "/tmp/worker", "/home/"):
                self.assertNotIn(hidden, output)
            return output
        output = run("x = 7\nraise ValueError('cell source marker')")
        self.assertIn('File "<run_code>", line 2, in <module>\n    raise ValueError(\'cell source marker\')', output)
        # A function defined in an earlier cell still shows that cell's source, with the same displayed filename.
        run("def fail():\n    return 1 / 0")
        output = run("fail()")
        self.assertIn('File "<run_code>", line 1, in <module>\n    fail()', output)
        self.assertIn('File "<run_code>", line 2, in fail\n    return 1 / 0', output)
        output = run("ctx = context_tools.self_context()\nctx.read().by_id('missing-row')")
        self.assertIn("Message: Unknown visible message: missing-row", output)
        self.assertIn('File "<run_code>", line 2, in <module>\n    ctx.read().by_id(\'missing-row\')', output)
        self.assertIn("Message: invalid syntax (<run_code>, line 1)", run("x ="))

    def test_syntax_error_shows_its_cell_source_without_harness_frames(self):
        e = Environment(count=count, sandbox=scratch())
        e.reset()
        self.addCleanup(e.close)
        output = e.step({"name": "run_code", "arguments": {"code": "x ="}})["output"]
        self.assertEqual(output, 'Error: SyntaxError\nMessage: invalid syntax (<run_code>, line 1)\nTraceback:\n'
                                 '  File "<run_code>", line 1, in <module>\n    x =')

    def test_streams_empty_error_and_printed_objects_reach_tool_messages(self):
        e = Environment(count=count, window=32768, reserve=2048,
                        sandbox=scratch() / "python")
        e.reset(); e.deliver("facts " * 100); e.step("ack"); e.deliver("next")
        try:
            def run(code):
                row = e.step({"name": "run_code", "arguments": {"code": code}})
                self.assertEqual(row["output"], row["context"][-1]["content"])
                return row["output"]
            self.assertEqual(run("pass"), "Code executed successfully (no output)")
            self.assertEqual(run("import sys\nprint('one')\nprint('two', file=sys.stderr)\nprint('three')"),
                "[Stdout]\none\n\n[Stderr]\ntwo\n\n[Stdout]\nthree\n")
            output = run("1/0")
            self.assertTrue(output.startswith("Error: ZeroDivisionError\nMessage: division by zero\nTraceback:\n"))
            self.assertTrue(e.context()[-1]["is_error"])
            output = run(f"ctx=context_tools.self_context(); v=ctx.read(); v.messages[{FIXED}].offload('facts'); "
                         "print(ctx.write(v, dry_run=True)); print(ctx.write(v))")
            self.assertIn("DryRun(", output)
            self.assertIn("Receipt(", output)
            self.assertNotIn("namespace(", output)
        finally: e.close()

    def test_output_cap_is_16384_bytes_with_the_same_notice_and_unicode(self):
        from code_runner import render_output
        import code_runner
        for n in (1, 16374, 16375):
            self.assertEqual(render_output({"streams": [("stdout", "x" * n)]}), "[Stdout]\n" + "x" * n)
        for value in ["x" * 16376, "界" * 10000]:
            rendered = render_output({"streams": [("stdout", value)]})
            self.assertLessEqual(len(rendered.encode()), 16384)
            removed = re.search(r"\n\n\.\.\. \((\d+) bytes truncated from middle\)\n\n", rendered)
            self.assertIsNotNone(removed)
            kept = rendered[:removed.start()] + rendered[removed.end():]
            self.assertEqual(int(removed[1]), len(("[Stdout]\n" + value).encode()) - len(kept.encode()))
        self.assertEqual(code_runner.OUTPUT_BYTES, 16384)

    def test_a_cell_printing_over_the_cap_is_cut_and_validation_keeps_its_worker(self):
        e = Environment(count=count, sandbox=scratch() / "python")
        e.reset()
        self.addCleanup(e.close)
        e.step({"name": "run_code", "arguments": {"code": "x = 7"}})
        worker = e.executor
        self.assertEqual(e.step({"name": "run_code", "arguments": {}})["output"], "run_code requires code")
        self.assertIs(e.executor, worker)
        output = e.step({"name": "run_code", "arguments": {"code": "print('a' * 20000); print(x)"}})["output"]
        self.assertEqual(len(output.encode()), 16384)
        self.assertTrue(output.startswith("[Stdout]\naaaa"))
        self.assertTrue(output.endswith("aaaa\n7\n"))
        removed = int(re.search(r"\((\d+) bytes truncated from middle\)", output)[1])
        self.assertEqual(removed, len(("[Stdout]\n" + "a" * 20000 + "\n7\n").encode()) -
                         len(re.sub(r"\n\n\.\.\. \(\d+ bytes truncated from middle\)\n\n", "", output).encode()))

    def test_bubblewrap_boundary_hides_host_and_blocks_outside_io(self):
        directory = scratch() / "python"
        repository_file = Path(__file__).with_name("README.md").resolve()
        self.assertTrue(repository_file.is_file())
        e = Environment(count=count, sandbox=directory)
        e.reset()
        self.addCleanup(e.close)
        listener = socket.socket()
        self.addCleanup(listener.close)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        code = f'''
import errno, os, socket
from pathlib import Path
assert socket.if_nameindex() == [(1, 'lo')]
try:
    socket.create_connection(('127.0.0.1', {listener.getsockname()[1]}), timeout=1)
except OSError:
    print('network blocked')
else:
    raise AssertionError('network connection escaped')
assert sorted(os.listdir('/')) == ['bin', 'dev', 'lib', 'lib64', 'proc', 'sbin', 'tmp', 'usr']
assert sorted(os.listdir('/tmp')) == ['episode', 'worker']
assert not os.path.exists({str(repository_file)!r})
print('host hidden')
try:
    Path('/usr/halo-boundary-probe').write_text('outside')
except OSError as error:
    assert error.errno == errno.EROFS, error
    print('system read-only')
else:
    raise AssertionError('system write escaped')
try:
    Path({str(directory.parent / 'outside.txt')!r}).write_text('outside')
except OSError:
    print('outside write blocked')
else:
    raise AssertionError('outside write escaped')
Path('inside.txt').write_text('episode write allowed')
print(Path('inside.txt').read_text())
'''
        row = e.step({"name": "run_code", "arguments": {"code": code}})
        self.assertFalse(e.context()[-1].get("is_error"), row["output"])
        self.assertEqual(row["output"], "[Stdout]\nnetwork blocked\nhost hidden\nsystem read-only\n"
                         "outside write blocked\nepisode write allowed\n")
        self.assertEqual((directory / "inside.txt").read_text(), "episode write allowed")
        self.assertFalse((directory.parent / "outside.txt").exists())

    def test_subprocess_output_does_not_corrupt_channel_and_next_step_works(self):
        e = Environment(count=count, sandbox=scratch() / "python")
        e.reset()
        self.addCleanup(e.close)
        row = e.step({"name": "run_code", "arguments": {"code":
            "import subprocess; print(subprocess.run(['echo', 'hi']).returncode)"}})
        self.assertEqual(row["output"], "[Stdout]\n0\n")
        self.assertFalse(e.context()[-1].get("is_error"))
        row = e.step({"name": "run_code", "arguments": {"code": "print(2)"}})
        self.assertEqual(row["output"], "[Stdout]\n2\n")

    def test_bad_worker_replies_refuse_and_next_step_restarts(self):
        malformed_pending = {"streams": [], "pending": [{"bad": True}],
                             "allow_loss": True, "is_error": False}
        cases = ["channel.write('not json\\n')", "channel.write('{}\\n')",
                 f"channel.write({json.dumps(malformed_pending) + chr(10)!r})",
                 "rows = [m.dict() for m in context_tools.self_context().read().messages]; "
                 "rows[0]['role'] = 'assistant'; "
                 "channel.write(json.dumps(dict(streams=[], pending=rows, allow_loss=True, is_error=False)) + '\\n')",
                 "channel.write('x' * 8_000_001)"]
        for code in cases:
            with self.subTest(code=code):
                e = Environment(count=count, sandbox=scratch() / "python")
                e.reset()
                self.addCleanup(e.close)
                prefix = "import sys, json; channel = sys._getframe(1).f_locals['channel_out']; "
                row = e.step({"name": "run_code", "arguments": {"code": prefix + code + "; channel.flush()"}})
                self.assertIn("run_code refused", row["output"])
                self.assertTrue(e.context()[-1]["is_error"])
                self.assertIsNone(e.ctx.pending)
                self.assertIsNone(e.executor)
                row = e.step({"name": "run_code", "arguments": {"code": "print('restarted')"}})
                self.assertEqual(row["output"], "[Stdout]\nrestarted\n")

    def test_worker_process_and_file_size_limits_are_set(self):
        e = Environment(count=count, sandbox=scratch() / "python")
        e.reset()
        self.addCleanup(e.close)
        row = e.step({"name": "run_code", "arguments": {"code":
            "import resource; print(resource.getrlimit(resource.RLIMIT_NPROC)); "
            "print(resource.getrlimit(resource.RLIMIT_FSIZE))"}})
        self.assertEqual(row["output"], "[Stdout]\n(16, 16)\n(16777216, 16777216)\n")

    def test_private_tmp_and_episode_folder_are_size_capped(self):
        e = Environment(count=count, sandbox=scratch() / "python")
        e.reset()
        self.addCleanup(e.close)
        def run(code): return e.step({"name": "run_code", "arguments": {"code": code}})["output"]
        self.assertEqual(run("import os; s = os.statvfs('/tmp'); print(s.f_blocks * s.f_frsize)"),
                         f"[Stdout]\n{DISK_LIMIT}\n")
        with patch("code_runner.DISK_LIMIT", 2**20):  # The folder is checked after the step, on the host.
            self.assertIn("run_code refused: The episode folder exceeds its size limit",
                          run("open('big', 'wb').write(b'x' * 2**21)"))
            self.assertIsNone(e.executor)
            self.assertEqual(run("import os; os.remove('big'); print('freed')"), "[Stdout]\nfreed\n")

    def test_a_cell_reading_stdin_gets_end_of_file_and_the_worker_keeps_its_variables(self):
        e = Environment(count=count, sandbox=scratch() / "python")
        e.reset()
        self.addCleanup(e.close)
        def run(code):  # Read as the channel, input() would wait out this timeout and lose x.
            return e.step({"name": "run_code", "arguments": {"code": code, "timeout_seconds": 2}})["output"]
        run("x = 41")
        self.assertIn("EOFError", run("input()"))
        self.assertEqual(run("import subprocess; print(subprocess.run(['cat'], capture_output=True).stdout)"),
                         "[Stdout]\nb''\n")
        self.assertEqual(run("print(x + 1)"), "[Stdout]\n42\n")

    def test_a_failed_bubblewrap_start_says_why(self):
        popen = subprocess.Popen
        with patch("code_runner.subprocess.Popen", side_effect=lambda command, **kwargs: popen(
                ["/usr/bin/bwrap", "--invalid-option"], **kwargs)), patch("code_runner.START_PAUSE", 0):
            with self.assertRaisesRegex(RuntimeError, "could not start: .*Unknown option --invalid-option"):
                CodeRunner(scratch() / "python")

    def test_a_start_that_hangs_says_how_long_it_waited_for_the_ready_line(self):
        popen = subprocess.Popen
        hang = [sys.executable, "-S", "-c", "import time; time.sleep(30)"]  # Writes no stderr and no ready line.
        with patch("code_runner.subprocess.Popen", side_effect=lambda command, **kwargs: popen(hang, **kwargs)), \
                patch("code_runner.READY_SECONDS", .1), patch("code_runner.START_PAUSE", 0):
            with self.assertRaisesRegex(RuntimeError, r"^bubblewrap worker could not start: no ready line within 0\.1 s "
                                                      r"\(after 3 attempts\)$"):
                CodeRunner(scratch() / "python")

    def test_a_bubblewrap_start_that_fails_is_tried_again_up_to_three_starts_and_local_is_not(self):
        popen = subprocess.Popen
        flake = [sys.executable, "-S", "-c", "import sys; sys.exit('bwrap: loopback: Failed RTM_NEWADDR: No such file or directory')"]
        starts = []

        def fails_once(command, **kwargs):  # gVisor's netlink flake, then the real start.
            starts.append(command)
            return popen(flake if len(starts) == 1 else command, **kwargs)
        with patch("code_runner.subprocess.Popen", side_effect=fails_once), patch("code_runner.time.sleep") as pause:
            e = Environment(count=count, sandbox=scratch() / "python")  # The path a cell takes mid-episode.
            e.reset()
            self.addCleanup(e.close)
            self.assertEqual(e.step({"name": "run_code", "arguments": {"code": "print(6 * 7)"}})["output"], "[Stdout]\n42\n")
        self.assertEqual((len(starts), pause.call_count, starts[1][0]), (2, 1, "/usr/bin/bwrap"))
        with patch("code_runner.subprocess.Popen", side_effect=lambda command, **kwargs: popen(flake, **kwargs)) as child, \
                patch("code_runner.time.sleep") as pause:
            with self.assertRaisesRegex(RuntimeError, r"^bubblewrap worker could not start: bwrap: loopback: Failed RTM_NEWADDR"
                                                      r".* \(after 3 attempts\)$"):
                CodeRunner(scratch() / "python")
            self.assertEqual((child.call_count, pause.call_count), (3, 2))
            child.reset_mock()
            with self.assertRaisesRegex(RuntimeError, r"^local worker could not start: bwrap: loopback.*directory$"):
                CodeRunner(scratch() / "python", "local")
            child.assert_called_once()

    def test_code_runner_run_by_hand_refuses_outside_the_worker_folder(self):
        done = subprocess.run([sys.executable, "-S", "code_runner.py"], cwd=ROOT, input="",
                              env={"PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stdout), (1, ""))
        self.assertIn("runs only from /tmp/worker", done.stderr)

    def test_model_made_symlinks_are_never_followed_by_the_size_check(self):
        outside = scratch() / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_bytes(b"x" * 2**21)
        directory = scratch() / "python"
        e = Environment(count=count, sandbox=directory)
        e.reset()
        self.addCleanup(e.close)
        # Dangling inside the sandbox, but a link to a host folder outside the episode.
        row = e.step({"name": "run_code", "arguments": {"code": f"import os; os.symlink({str(outside)!r}, 'folder')"}})
        self.assertFalse(e.context()[-1].get("is_error"), row["output"])
        self.assertLess(folder_bytes(directory), 2**20)  # Following the folder would add the file's 2 MiB.

    def test_a_folder_the_check_cannot_read_refuses_the_step_without_naming_a_path(self):
        directory = scratch() / "python"
        e = Environment(count=count, sandbox=directory)
        e.reset()
        self.addCleanup(e.close)
        hidden = directory / "hidden"
        self.addCleanup(lambda: hidden.exists() and hidden.chmod(0o755))  # Restore the mode; nothing is deleted.
        with patch("code_runner.DISK_LIMIT", 2**20):  # os.walk alone skips it: the 2 MiB would count as 4 KiB.
            output = e.step({"name": "run_code", "arguments": {"code":
                "import os; os.mkdir('hidden'); open('hidden/data', 'wb').write(b'x' * 2**21); os.chmod('hidden', 0)"}})["output"]
        self.assertIn("run_code refused: The episode folder holds a folder that cannot be read", output)
        self.assertNotIn(str(directory), output)
        self.assertIsNone(e.executor)

    def test_disk_allocated_past_the_file_size_counts(self):
        directory = scratch() / "python"
        e = Environment(count=count, sandbox=directory)
        e.reset()
        self.addCleanup(e.close)
        with patch("code_runner.DISK_LIMIT", 2**20):  # fallocate with KEEP_SIZE: 2 MiB on disk, st_size 0.
            output = e.step({"name": "run_code", "arguments": {"code":
                "import ctypes, os; fd = os.open('blob', os.O_WRONLY | os.O_CREAT); "
                "assert ctypes.CDLL(None).fallocate(fd, 1, ctypes.c_long(0), ctypes.c_long(2**21)) == 0"}})["output"]
        self.assertIn("run_code refused: The episode folder exceeds its size limit", output)
        self.assertEqual((directory / "blob").stat().st_size, 0)

    def test_missing_or_failed_bubblewrap_refuses_without_running_code(self):
        import subprocess
        popen = subprocess.Popen
        def failed_start(command, **kwargs):
            return popen(["/usr/bin/bwrap", "--invalid-option"], **kwargs)
        for failure, starts in [(FileNotFoundError("bwrap missing"), 1), (failed_start, 3)]:  # A missing program is not retried.
            e = Environment(count=count, sandbox=scratch() / "python")
            e.reset()
            with patch("code_runner.subprocess.Popen", side_effect=failure) as child, patch("code_runner.time.sleep"):
                row = e.step({"name": "run_code", "arguments": {
                    "code": "open('must-not-run', 'w').write('unsafe')"}})
            self.assertIn("run_code refused", row["output"])
            self.assertTrue(e.context()[-1]["is_error"])
            self.assertEqual(child.call_count, starts)
            self.assertEqual(child.call_args.args[0][0], "/usr/bin/bwrap")
            self.assertIsNone(e.executor)
            self.assertFalse((e.sandbox / "must-not-run").exists())

    def test_local_model_runs_its_own_python_under_bubblewrap(self):
        from halo import Agent
        e = Environment(count=count, window=32768, reserve=2048,
                        sandbox=scratch() / "python")
        model = LocalModel(model="offline-test", tools=[TOOL])
        agent = Agent(model, count=count, window=32768, reserve=2048,
                      environment=e)
        with patch.object(LocalModel, "__call__", side_effect=[
                {"name": "run_code", "arguments": {"code": "print(1)"}}, "READY_FOR_NEXT_OP"]):
            self.addCleanup(e.close)
            self.assertEqual(agent.on_user_turn("next"), "READY_FOR_NEXT_OP")
        self.assertEqual(e.context()[-2]["content"], "[Stdout]\n1\n")
        self.assertEqual(e.executor.process.args[0], "/usr/bin/bwrap")

    def test_live_notice_names_each_candidate_by_its_message_id_and_leaves_the_policy_to_the_first_message(self):
        e = Environment(count=count, window=32768, reserve=2048, sandbox=scratch() / "python")
        e.reset(); e.deliver("new input " * 3000)  # past the first mark: the guide alone is under it
        row = e.ctx.rows[-1]
        tokens = count([row.provider()])
        self.assertIn(f'user message {row.id}: about {tokens} tokens; v.by_id("{row.id}").offload()', e.notice)
        self.assertIn(TEXT["notice"]["edit"], e.notice)
        self.assertIn(TEXT["notice"]["largest"], e.notice)
        self.assertNotIn(TEXT["policy"][:40], e.notice)
        self.assertIn(TEXT["policy"][:40], e.ctx.rows[1].text)

    def test_a_tool_result_is_offered_by_its_message_id_like_any_other_message(self):
        e = Environment(count=count, window=32768, reserve=2048, sandbox=scratch() / "python")
        self.addCleanup(e.close)
        e.reset(); e.deliver("op")
        e.step({"name": "run_code", "arguments": {"code": "print('x' * 12000)"}})
        e.deliver("next " * 3000)
        result = next(m for m in e.ctx.rows if m.role == "tool")
        self.assertIn(f'tool result {result.id}: about ', e.notice)
        self.assertIn(f'v.by_id("{result.id}").offload()', e.notice)
        self.assertNotIn(".pair(", e.notice)
        self.assertNotIn(result.tool_call_id, e.notice)
        code = f"v = context_tools.self_context().read(); v.by_id({result.id!r}).offload('big'); context_tools.self_context().write(v)"
        self.assertEqual(e.step({"name": "run_code", "arguments": {"code": code}})["output"], "Code executed successfully (no output)")
        self.assertEqual(e.ctx.rows[[m.id for m in e.ctx.rows].index(result.id)].state, "offloaded")

    def test_context_window_defaults_match_runner(self):
        from contextbench import runner
        import inspect
        self.assertEqual(WINDOW, 32768)
        self.assertEqual(WINDOW, inspect.signature(runner.run).parameters["budget"].default)
        self.assertEqual(RESERVE, inspect.signature(runner.run).parameters["reserve"].default)
        e = Environment(count=count, sandbox=scratch() / "python")
        self.assertEqual((e.window, e.reserve), (WINDOW, RESERVE))
        self.assertEqual(LocalModel(model="stub").window, WINDOW)

    def test_context_fences_stay_before_import(self):
        for mode in ["baseline", "context"]:
            refused = [(family, seed) for family in ["kv_store", "log_triage", "needle_retention", "sudoku_sketchpad"]
                       for seed in [*range(42, 50), *range(2000, 2004)]] + [("sudoku_sketchpad", 3000)]
            for family, seed in refused:
                with patch("score.importlib.import_module") as generator:
                    out = scratch() / "refused"
                    with self.assertRaises(ValueError):
                        run_episode(family, seed, ContextStub(), out, mode=mode)
                    generator.assert_not_called()
                    self.assertFalse(out.exists())

    def test_offload_pin_original_and_pending_boundary(self):
        c = self.context(); ident = c.rows[0].id
        v = c.read(); v.by_id(ident).pinned = True
        c.write(v); c.apply()
        v = c.read()
        with self.assertRaises(ContextError):
            v.by_id(ident).offload("Facts")
        v.by_id(ident).offload("Facts", unpin=True)
        receipt = c.write(v)
        self.assertEqual(len(receipt.changes), 1)
        self.assertEqual(c.rows[0].state, "verbatim")
        c.apply()
        self.assertEqual(c.rows[0].text, f"[Input {ident} offloaded: Facts]")
        v = c.read(); original = v.original(ident)
        original.text = "detached"
        self.assertNotEqual(v.original(ident).text, "detached")

    def test_collapse_dry_run_and_loss(self):
        c = self.context(); earlier = c.read(); ids = [m.id for m in c.rows[:2]]
        v = c.read()
        v.collapse(ids, summary="Focus: facts. Done: read. Next: continue.")
        dry = c.write(v, dry_run=True)
        self.assertEqual(dry.lost, ids)
        self.assertTrue(dry.warnings)
        self.assertEqual(c.read().messages, earlier.messages)
        with self.assertRaises(ContextError) as refused:
            c.write(v)
        self.assertEqual(refused.exception.ids, ids)
        c.write(v, allow_loss=True); c.apply()
        self.assertEqual(c.rows[0].state, "summary")
        self.assertEqual(c.read().original(ids[1]).text, earlier.by_id(ids[1]).text)

    def test_delete_tombstone_and_edit(self):
        c = self.context()
        v = c.read(); del v.messages[1]
        self.assertEqual(c.write(v, dry_run=True).lost, [c.rows[1].id])
        c.write(v, allow_loss=True); c.apply()
        self.assertEqual((c.rows[1].state, c.rows[1].text), ("removed", "[1 message removed]"))
        v = c.read(); v.messages[2].text = "Corrected fact"
        c.write(v); c.apply()
        self.assertEqual(c.rows[2].state, "edited")
        with self.assertRaises(ContextError):
            c.read().messages[2].offload("Fact")

    def test_a_tool_result_offloads_by_its_id_and_half_a_step_is_refused(self):
        c = self.context()
        call = {"id": "call-1", "type": "function", "function": {"name": "run_code", "arguments": "{}"}}
        c.append("assistant", "", tool_calls=[call])
        output = c.append("tool", "large result " * 100, tool_call_id="call-1")
        v = c.read(); v.by_id(output.id).offload("Done"); c.write(v); c.apply()
        self.assertEqual(c.read().by_id(output.id).state, "offloaded")
        self.assertEqual(c.read().by_id(output.id).text, f"[Output {output.id} offloaded: Done]")
        v = c.read(); del v.messages[-1]
        with self.assertRaises(ContextError): c.write(v, allow_loss=True)

    def test_stale_noop_single_writer_pin_budget_and_invalid_changes(self):
        c = self.context(); stale = c.read()
        self.assertEqual(c.write(stale).changes, [])
        self.assertIsNone(c.pending)
        c.append("user", "next")
        with self.assertRaises(ContextError): c.write(stale)
        v = c.read(); v.messages.reverse()
        with self.assertRaises(ContextError): c.write(v)
        v = c.read(); v.messages[0].role = "system"
        with self.assertRaises(ContextError): c.write(v)
        v = c.read(); v.messages[0].pinned = True
        c.write(v)
        with self.assertRaises(ContextError): c.write(v)
        c.apply()
        c.window = 100
        v = c.read(); v.messages[1].pinned = True
        self.assertTrue(c.write(v, dry_run=True).warnings)
        with self.assertRaises(ContextError): c.write(v)

    def test_live_worker_persistence_deferred_edits_errors_and_episode_io(self):
        e = Environment(count=count, window=32768, reserve=2048, sandbox=scratch() / "python")
        e.reset(); e.deliver("facts " * 100); e.step("ack"); e.deliver("continue")
        try:
            def run(code): return e.step({"name": "run_code", "arguments": {"code": code}})["output"]
            output = run("import context_tools\nx = 41\nctx = context_tools.self_context()\nv = ctx.read()\n"
                         f"v.messages[{FIXED}].offload('facts')\nprint(len(ctx.write(v).changes))\n"
                         f"print(ctx.read().messages[{FIXED}].state)")
            self.assertEqual(output, "[Stdout]\n1\nverbatim\n")
            self.assertEqual(e.ctx.rows[FIXED].state, "offloaded")
            self.assertEqual(run("print(x + 1)"), "[Stdout]\n42\n")
            self.assertEqual(run("import os; print(os.getcwd())"), "[Stdout]\n/tmp/episode\n")
            self.assertIn("FileNotFoundError", run("open('gold.json').read()"))
            self.assertIn("ZeroDivisionError", run(f"v = ctx.read(); v.messages[{FIXED}].pinned = True; ctx.write(v); 1/0"))
            self.assertFalse(e.ctx.rows[FIXED].pinned)
        finally: e.close()

    def test_overflow_refuses_before_model_and_never_folds(self):
        from halo import Agent
        e = Environment(count=count, window=32768, reserve=2048, sandbox=scratch() / "python")
        model = unittest.mock.Mock()
        a = Agent(model, count=count, window=32768, reserve=2048, environment=e)
        with self.assertRaisesRegex(ContextError, "overflow"):
            a.on_user_turn("x" * 100000)
        model.assert_not_called()

    def test_contextbench_transition_path_and_tool_transport(self):
        c = count
        result = run_episode("kv_store", 3000, ContextStub(), scratch() / "context",
            mode="context", counter=c, window=32768,
            parameters=dict(records=2, queries=1))
        self.assertEqual(result["grader_valid"], 1)
        self.assertEqual(result["n_turns"], 2)
        model = LocalModel(model="stub", tools=[TOOL])
        response = {"choices": [{"finish_reason": "tool_calls", "message": {"content": None,
            "tool_calls": [{"function": {"name": "run_code", "arguments": '{"code":"print(1)"}'}}]}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4}}
        with patch.object(model, "count", return_value=3), patch.object(model, "post", return_value=response) as post:
            self.assertEqual(model([]), {"name": "run_code", "arguments": {"code": "print(1)"}, "text": ""})
            self.assertEqual(post.call_args.args[1]["tools"][0]["function"], TOOL)


class FenceTests(unittest.TestCase):
    """Code in a reply runs as the turn's call, through the one cell path a native call takes."""

    def environment(self):
        e = Environment(count=count, window=32768, reserve=2048, sandbox=scratch() / "python")
        self.addCleanup(e.close)
        e.reset()
        e.deliver("op")
        return e

    def test_a_fenced_python_block_runs_and_the_context_holds_the_text_the_call_and_the_result(self):
        e = self.environment()
        before = len(e.context())
        reply = "Let me check.\n```python\nprint(40 + 2)\n```\nREADY_FOR_NEXT_OP"
        row = e.step(reply)
        self.assertEqual(row["output"], "[Stdout]\n42\n")
        self.assertEqual(row["action"], reply)  # the transition's action is what the model wrote
        self.assertEqual(len(e.context()), before + 3)
        said, call, result = e.context()[-3:]
        self.assertEqual(said, {"role": "assistant", "content": reply})
        self.assertEqual((call["role"], call["content"], len(call["tool_calls"])), ("assistant", "", 1))
        self.assertEqual(call["tool_calls"][0]["function"]["name"], "run_code")
        self.assertEqual(json.loads(call["tool_calls"][0]["function"]["arguments"]), {"code": "print(40 + 2)\n"})
        self.assertEqual(result, {"role": "tool", "content": "[Stdout]\n42\n",
                                  "tool_call_id": call["tool_calls"][0]["id"]})

    def test_the_cell_is_the_one_a_native_call_runs(self):
        fenced, native = self.environment(), self.environment()
        fenced.step("```python\nx = 6\nprint(x * 7)\n```")
        native.step({"name": "run_code", "arguments": {"code": "x = 6\nprint(x * 7)\n"}})
        for e in (fenced, native):
            self.assertEqual(e.context()[-1]["content"], "[Stdout]\n42\n")
            self.assertEqual([m["role"] for m in e.context()[-2:]], ["assistant", "tool"])
        self.assertEqual(len(native.context()) + 1, len(fenced.context()))  # a native call has no text before it
        self.assertEqual(native.context()[-2]["tool_calls"][0]["function"]["arguments"],
                         fenced.context()[-2]["tool_calls"][0]["function"]["arguments"])
        # The same worker keeps its variables between a fence's cell and a native call's.
        self.assertEqual(fenced.step({"name": "run_code", "arguments": {"code": "print(x)"}})["output"], "[Stdout]\n6\n")

    def test_blocks_run_in_order_as_one_cell_and_a_failed_cell_reports_like_any_other(self):
        e = self.environment()
        row = e.step("First.\n```python\nx = 20\n```\nThen:\n```py\nprint(x + 1)\n```\nREADY_FOR_NEXT_OP")
        self.assertEqual(row["output"], "[Stdout]\n21\n")
        calls = [m for m in e.context() if m.get("tool_calls")]
        self.assertEqual(len(calls), 1)  # one cell, one call
        self.assertEqual(json.loads(calls[0]["tool_calls"][0]["function"]["arguments"]),
                         {"code": "x = 20\n\nprint(x + 1)\n"})
        failed = e.step("```python\nprint(undefined)\n```")
        self.assertIn("NameError", failed["output"])
        self.assertTrue(e.ctx.rows[-1].is_error)
        self.assertEqual(e.context()[-1]["is_error"], True)

    def test_only_closed_python_blocks_run_and_everything_else_stays_text(self):
        stays = {
            "an unclosed fence, a reply cut at its cap": "Here:\n```python\nprint(1)\nprint(2",
            "an unclosed fence after a closed block of text": "```text\nhello\n```\n```python\nprint(1)\n",
            "another language": "```bash\necho hi\n```\n```json\n{}\n```\nREADY_FOR_NEXT_OP",
            "no language": "```\nprint(1)\n```\nREADY_FOR_NEXT_OP",
            "a tag that only starts with python": "```python3\nprint(1)\n```\n```Python\nprint(1)\n```",
            "a block inside another language's block": "````markdown\n```python\nprint(1)\n```\n````",
            "an empty block": "```python\n```\n```py\n  \n```",
            "a fence that is not at the start of a line": "see ```python\nprint(1)\n```",
            "no code at all": "I have stored it. READY_FOR_NEXT_OP",
        }
        for name, reply in stays.items():
            with self.subTest(name):
                self.assertIsNone(fenced_code(reply))
                e = self.environment()
                before = e.context()
                row = e.step(reply)
                self.assertIsNone(row["output"])
                self.assertEqual(e.context(), before + [{"role": "assistant", "content": reply}])
                self.assertIsNone(e.executor)  # no sandbox was started for it
        # A closed block runs even when a later one was never closed; the unclosed one stays text.
        e = self.environment()
        self.assertEqual(e.step("```python\nprint(1)\n```\n```python\nprint(2")["output"], "[Stdout]\n1\n")

    def test_a_turn_goes_on_after_code_in_a_reply_until_a_reply_with_no_code(self):
        e = Environment(count=count, window=32768, reserve=2048, sandbox=scratch() / "python")
        self.addCleanup(e.close)
        replies = iter(["```python\nprint(1)\n```\nI will say READY_FOR_NEXT_OP when done.",  # a mention is no marker line
                        {"name": "run_code", "arguments": {"code": "print(2)"}},
                        "```py\nprint(3)\n```",
                        "All done.\nREADY_FOR_NEXT_OP"])
        seen = []

        def model(messages):
            seen.append(messages[-1]["content"])
            return next(replies)

        agent = Agent(model, count=count, window=32768, reserve=2048, environment=e)
        agent.reset("S", "I")
        self.assertEqual(agent.on_user_turn("op"), "All done.\nREADY_FOR_NEXT_OP")
        self.assertEqual(seen, ["op", "[Stdout]\n1\n", "[Stdout]\n2\n", "[Stdout]\n3\n"])
        self.assertEqual(len(e.turns), 4)

    def test_the_eighth_round_goes_to_the_runner_as_it_stands_and_is_no_bad_call(self):
        for name, reply in (("fenced code", "```python\nprint(1)\n```"),
                            ("native calls", {"name": "run_code", "arguments": {"code": "print(1)"}}),
                            ("native calls with text but no marker", {"name": "run_code", "arguments": {"code": "print(1)"},
                                                                       "text": "Working on it."})):
            with self.subTest(name):
                e = Environment(count=count, window=32768, reserve=2048, sandbox=scratch() / "python")
                self.addCleanup(e.close)
                asked = []
                agent = Agent(lambda messages: asked.append(1) or reply, count=count, window=32768, reserve=2048,
                              environment=e)
                agent.reset("S", "I")
                said = agent.on_user_turn("op")  # what the runner reads: the eighth reply's text, here with no marker
                self.assertEqual((len(asked), said), (8, reply if isinstance(reply, str) else reply.get("text", "")))
                self.assertEqual(sum(m["role"] == "tool" for m in e.context()), 8)
        e = Environment(count=count, window=32768, reserve=2048, sandbox=scratch() / "python")
        self.addCleanup(e.close)
        rounds = iter([{"name": "run_code", "arguments": {"code": "print(1)"}}] * 7 + ["done"])
        agent = Agent(lambda messages: next(rounds), count=count, window=32768, reserve=2048,
                      environment=e)
        agent.reset("S", "I")
        self.assertEqual(agent.on_user_turn("op"), "done")

    def test_a_call_that_cannot_run_joins_its_error_in_the_context(self):
        for name, action, said in (("code is not text", {"name": "run_code", "arguments": {"code": 5}}, "run_code requires code"),
                                   ("no code", {"name": "run_code", "arguments": {}}, "run_code requires code"),
                                   ("arguments are not an object", {"name": "run_code", "arguments": "print(1)"}, "run_code requires code"),
                                   ("no arguments", {"name": "run_code"}, "run_code requires code"),
                                   ("another name", {"name": "other", "arguments": {"code": "1"}}, "Only run_code is available")):
            with self.subTest(name):
                e = self.environment()
                before = e.context()
                row = e.step(action)
                self.assertEqual(row["output"], said)
                self.assertEqual(e.context()[:-2], before)
                call, result = e.context()[-2:]
                self.assertIsInstance(json.loads(call["tool_calls"][0]["function"]["arguments"]), dict)
                self.assertEqual(result["content"], said)
                self.assertTrue(result["is_error"])
                self.assertEqual(result["tool_call_id"], call["tool_calls"][0]["id"])
                self.assertEqual((len(e.turns), e.bad_calls), (1, 1))
                self.assertIsNone(e.executor)
                e.reset()
                self.assertEqual(e.bad_calls, 0)
        e = self.environment()
        with self.assertRaisesRegex(ContextError, "Action must be text or a run_code call"):
            e.step(5)


PRELUDE = "import context_tools\nctx = context_tools.self_context()\n"
OPEN = PRELUDE + "v = ctx.read()\n"


class HarnessFixTests(unittest.TestCase):
    """What was wrong in the first version of the harness (README: "The text the model sees")."""

    def environment(self, deliveries=1):
        e = Environment(count=count, window=32768, reserve=2048, sandbox=scratch() / "python")
        self.addCleanup(e.close)
        e.reset(DEFAULT_SYSTEM_PROMPT, "INSTRUCTION")
        for n in range(deliveries):
            e.deliver(f"operation {n}")
        return e

    def cell(self, e, code, **extra):
        return e.step({"name": "run_code", "arguments": {"code": code, **extra}})["output"]

    def agent(self, model):
        e = Environment(count=count, window=32768, reserve=2048, sandbox=scratch() / "python")
        self.addCleanup(e.close)
        agent = Agent(model, count=count, window=32768, reserve=2048, environment=e)
        agent.reset(DEFAULT_SYSTEM_PROMPT, "I")
        return agent, e

    # --- ContextBench's own system prompt, then the harness's text
    def test_the_rows_before_the_first_input_are_the_runner_s_system_prompt_the_harness_text_and_the_instruction(self):
        e = self.environment()
        self.assertEqual(FIXED, 3)
        rows = e.ctx.rows
        self.assertEqual([(m.role, m.text, m.pinned) for m in rows[:FIXED]],
                         [("system", DEFAULT_SYSTEM_PROMPT, False),
                          ("user", TEXT["policy"] + "\n\n" + TEXT["guide"], False),
                          ("user", "INSTRUCTION", True)])
        self.assertEqual(e.ctx.fixed, {m.id for m in rows[:FIXED]})
        self.assertEqual(rows[FIXED].text, "operation 0")
        # The system message is ContextBench's prompt and nothing else, and no system text is in the table a wording edits.
        self.assertEqual([m["content"] for m in e.context() if m["role"] == "system"], [DEFAULT_SYSTEM_PROMPT])
        self.assertTrue({"system", "opening"}.isdisjoint(TEXT))

    # --- an unwritten edit no longer fails silently
    def test_a_cell_that_edits_a_view_and_never_writes_it_says_so_and_the_edit_stays_unwritten(self):
        e = self.environment()
        op = e.ctx.rows[-1].id
        note = ("Harness: this cell changed a View and never wrote it, so your context is unchanged. "
                "Unwritten (1): offload {}. ctx.write(v) applies a View's edits at the next step.")
        self.assertEqual(self.cell(e, OPEN + f"v.by_id({op!r}).offload('kept')\nprint('done')"),
                         "[Stdout]\ndone\n\n" + note.format(op))
        self.assertEqual(self.cell(e, OPEN + f"v.by_id({op!r}).offload('kept')"),
                         "Code executed successfully (no output)\n" + note.format(op))
        self.assertEqual((e.ctx.rows[FIXED].state, e.ctx.edits), ("verbatim", 0))  # nothing is written for the model
        self.assertEqual(self.cell(e, OPEN + f"v.by_id({op!r}).offload('kept')\nprint(ctx.write(v, dry_run=True).changes[0]['to'])"),
                         "[Stdout]\noffloaded\n\n" + note.format(op))  # a dry run writes nothing either
        self.assertEqual((e.ctx.rows[FIXED].state, e.ctx.edits), ("verbatim", 0))
        # `ctx.write()` is what applies it, and then there is nothing to say.
        self.assertEqual(self.cell(e, OPEN + f"v.by_id({op!r}).offload('kept')\nprint(len(ctx.write(v).changes))"), "[Stdout]\n1\n")
        self.assertEqual((e.ctx.rows[FIXED].state, e.ctx.edits), ("offloaded", 1))

    def test_the_note_counts_each_row_a_view_changes_names_the_call_and_lists_three_then_how_many_more(self):
        e = self.environment(deliveries=6)
        ids = [m.id for m in e.ctx.rows[FIXED:]]
        out = self.cell(e, OPEN + "".join(f"v.by_id({i!r}).offload('p')\n" for i in ids[:5]))
        self.assertRegex(out, rf"Unwritten \(5\): offload {ids[0]}, offload {ids[1]}, offload {ids[2]} and 2 more\. ctx\.write")
        out = self.cell(e, OPEN + f"v.collapse({ids[:3]!r}, summary='s')\nv.by_id({ids[4]!r}).pinned = True\n")
        self.assertRegex(out, rf"Unwritten \(2\): collapse summary-\d+-{FIXED}, edit {ids[4]}\. ctx\.write")
        out = self.cell(e, OPEN + f"del v.messages[{FIXED}]\n")  # a row deleted outright
        self.assertRegex(out, rf"Unwritten \(1\): remove {ids[0]}\. ctx\.write")
        # Two Views, the second written: only the first's edit is unwritten.
        out = self.cell(e, OPEN + f"v.by_id({ids[0]!r}).offload('p')\nw = ctx.read()\nw.by_id({ids[1]!r}).offload('q')\n"
                        "print(len(ctx.write(w).changes))")
        self.assertRegex(out, rf"^\[Stdout\]\n1\n\n.*Unwritten \(1\): offload {ids[0]}\. ctx\.write")

    def test_a_cell_with_nothing_pending_reads_as_it_always_did(self):
        e = self.environment()
        op = e.ctx.rows[-1].id
        self.assertEqual(self.cell(e, "print('x')"), "[Stdout]\nx\n")
        self.assertEqual(self.cell(e, "pass"), "Code executed successfully (no output)")
        rows = len(e.ctx.rows)
        self.assertEqual(self.cell(e, OPEN + "print(len(v.messages))"), f"[Stdout]\n{rows}\n")  # a View read, not changed
        # A View read again and not changed says nothing; one changed and then dropped (`v = ctx.read()` again) did change.
        self.assertEqual(self.cell(e, OPEN + "v = ctx.read()\nprint(v.by_id(%r).state)" % op), "[Stdout]\nverbatim\n")
        self.assertRegex(self.cell(e, OPEN + f"v.by_id({op!r}).offload('p')\nv = ctx.read()"), rf"Unwritten \(1\): offload {op}\.")
        # A cell that fails says only what failed: no edit it made before the error could be written now.
        out = self.cell(e, OPEN + f"v.by_id({op!r}).offload('p')\n1 / 0")
        self.assertIn("ZeroDivisionError", out)
        self.assertNotIn("Harness:", out)
        # The cell after one with a note starts clean.
        self.cell(e, OPEN + f"v.by_id({op!r}).offload('p')")
        self.assertEqual(self.cell(e, "print(1)"), "[Stdout]\n1\n")

    # --- the offload of the input in the step it arrives
    def test_the_input_that_has_just_arrived_offloads_in_its_own_step_as_the_task_text_asks(self):
        e = self.environment()
        op = e.ctx.rows[-1]
        self.assertEqual(self.cell(e, OPEN + f"v.by_id({op.id!r}).offload('kept')\nprint(len(ctx.write(v).changes))"),
                         "[Stdout]\n1\n")
        self.assertEqual((e.ctx.rows[FIXED].state, e.ctx.edits), ("offloaded", 1))
        self.assertIn("kept", e.context()[FIXED]["content"])
        self.assertEqual(e.ctx.archive[op.id].text, "operation 0")  # lossless: the original is still there
        self.assertNotIn("settled", context_env.MESSAGES)

    def test_contextbench_has_no_rule_against_it_and_its_task_text_asks_for_the_offload_in_the_turn_the_block_arrives(self):
        upstream = ROOT / ".contextbench/contextbench"
        for path in upstream.rglob("*.py"):
            for word in ("settled",):
                self.assertNotIn(word, path.read_text(), f"{path.name}: {word}")
        for family in ("kv_store", "log_triage"):
            self.assertIn("BEGIN -- offload this whole block this turn>>>",
                          (upstream / "tasks" / family / "generate.py").read_text())

    # --- text beside a native call
    def test_the_text_beside_a_native_call_stays_on_the_call_s_row_and_is_graded(self):
        e = self.environment()
        said = "<<<ANSWER key=K1>>>\nvalue one\n<<<ANSWER END>>>\nREADY_FOR_NEXT_OP"
        row = e.step({"name": "run_code", "arguments": {"code": "print(1)"}, "text": said})
        self.assertEqual(row["action"]["text"], said)  # the transition records it
        call, result = e.context()[-2:]
        self.assertEqual((call["role"], call["content"], len(call["tool_calls"])), ("assistant", said, 1))
        self.assertEqual(result["content"], "[Stdout]\n1\n")
        reward = lambda e: e.grade(grader_for("kv_store"), {"queries": [{"key": "K1", "value": "value one"}]})["reward"]
        self.assertEqual(reward(e), 1.0)  # ContextBench's grader reads that row's text
        # No text: the row is empty, as it was.
        e = self.environment()
        e.step({"name": "run_code", "arguments": {"code": "print(1)"}})
        self.assertEqual(e.context()[-2]["content"], "")
        self.assertEqual(reward(e), 0.0)

    # --- the run_code tool says what is true
    def test_the_run_code_description_gives_the_real_limit_and_nothing_false(self):
        said = " ".join([TOOL["description"], *(p["description"] for p in TOOL["parameters"]["properties"].values())])
        self.assertEqual(CELL_SECONDS, 30)
        self.assertIn(f"1 to {CELL_SECONDS}, default {CELL_SECONDS}", TOOL["parameters"]["properties"]["timeout_seconds"]["description"])
        self.assertEqual(said.count("30"), 3)  # the limit once, in the parameter: "1 to 30, default 30 (… cut to 30)"
        for false in ("300", "3600", "kernel", "background", "client", "session"):
            self.assertNotIn(false, said)
        self.assertIn("context_tools.self_context()", TOOL["description"])
        # The one number is the code's: a larger timeout is cut to it, a smaller one stops the cell.
        import inspect
        self.assertIn("CELL_SECONDS", inspect.getsource(CodeRunner.run))

    def test_a_cell_that_is_stopped_says_the_worker_restarted_and_its_variables_are_gone(self):
        e = self.environment()
        self.assertEqual(self.cell(e, "x = 5\nprint(x)"), "[Stdout]\n5\n")
        self.assertEqual(self.cell(e, "while True: pass", timeout_seconds=1),
                         "Harness: run_code refused: run_code exceeded its execution limit. "
                         "The Python worker was restarted: its variables are gone.")
        self.assertIn("NameError", self.cell(e, "print(x)"))  # The fresh worker's own error: not a restart.
        self.assertEqual((e.worker_restarts, e.worker_start_failures), (1, 0))  # The stopped cell, not a start that failed.

    # --- the guide and the tool description, run as written
    def test_the_guide_s_python_runs_as_written_and_what_it_and_the_tool_description_say_is_true(self):
        e = self.environment(deliveries=0)
        for n in range(6):  # six rounds of an input, a call (no text) and its result: m000003 on, three rows each
            e.deliver(f"operation {n} " + "payload " * 40)
            self.cell(e, f"print({n})")
        rounds = [e.ctx.rows[FIXED + 3 * n:FIXED + 3 * n + 3] for n in range(6)]
        ids = [[m.id for m in r] for r in rounds]
        said = {m.id: m.text for r in rounds for m in r}
        guide = e.context()[1]["content"]
        blocks = [body for _, tag, body in context_env.FENCE.findall(guide) if tag == "python"]
        self.assertEqual(len(blocks), 2)  # the offload and the collapse
        # Each block as the guide shows it, with the three names it leaves to the reader filled in.
        names = PRELUDE + f"message_id = {ids[0][0]!r}\nstart, stop = {FIXED + 3}, {FIXED + 6}\n"
        for block in blocks:
            self.assertEqual(self.cell(e, names + block), "Code executed successfully (no output)")
        state = {m.id: m for m in e.ctx.rows}
        self.assertEqual((state[ids[0][0]].state, state[ids[0][0]].text),
                         ("offloaded", f"[Input {ids[0][0]} offloaded: The scan found two modules]"))
        summary = e.ctx.rows[FIXED + 3]
        self.assertEqual((summary.state, summary.text.split("\n")[0], [r["id"] for r in summary.replaces]),
                         ("summary", "A concise recap of that run.", ids[1]))
        self.assertEqual([set(r) for r in summary.replaces], [{"id", "seq", "original"}] * 3)  # `.replaces`, as the guide says
        # `v.original(id).text` reads an offloaded and a collapsed message back in full, by the id the stand-in carries.
        self.assertEqual(self.cell(e, OPEN + f"print(v.original({ids[0][0]!r}).text == {said[ids[0][0]]!r}, "
                                           f"v.original({ids[1][0]!r}).text == {said[ids[1][0]]!r})"), "[Stdout]\nTrue True\n")

        def refused(code, name, **fields):
            self.assertIn(TEXT["messages"][name].format(**fields), self.cell(e, OPEN + code))

        # Offload: no preview is the first 60 characters; a blank or no shorter preview, a row with no text and an
        # edited row are refused.
        row = ids[2][0]
        self.assertEqual(self.cell(e, OPEN + f"v.by_id({row!r}).offload()\nprint(v.by_id({row!r}).text)\nctx.write(v)"),
                         f"[Stdout]\n[Input {row} offloaded: {said[row][:60]}]\n")
        row = ids[3][0]
        refused(f"v.by_id({row!r}).offload('  ')", "preview")
        refused(f"v.by_id({row!r}).offload({said[row]!r})", "preview")
        refused(f"v.by_id({ids[3][1]!r}).offload('p')", "not_offloadable")  # the call, which has no text
        self.assertEqual(self.cell(e, OPEN + f"v.by_id({row!r}).text = 'Shorter wording.'\nctx.write(v)"),
                         "Code executed successfully (no output)")
        self.assertEqual(self.cell(e, OPEN + f"print(v.by_id({row!r}).state)"), "[Stdout]\nedited\n")
        refused(f"v.by_id({row!r}).offload('p')", "not_offloadable")
        # A pinned message is offloaded only with `unpin=True`, which unpins it.
        row = ids[4][0]
        self.assertEqual(self.cell(e, OPEN + f"v.by_id({row!r}).pinned = True\nctx.write(v)"), "Code executed successfully (no output)")
        refused(f"v.by_id({row!r}).offload('p')", "pinned_offload")
        self.assertEqual(self.cell(e, OPEN + f"v.by_id({row!r}).offload('p', unpin=True)\nctx.write(v)\nprint(v.by_id({row!r}).pinned)"),
                         "[Stdout]\nFalse\n")
        # Collapse: a call goes with its result; a loss needs `allow_loss`, which a dry run does not; a receipt lists
        # the changes a dry run does.
        refused(f"v.collapse({ids[5][:2]!r}, summary='s')\nctx.write(v, allow_loss=True)", "call_pair",
                messages=", ".join(ids[5][1:]))
        run = ids[5]
        self.assertIn(f"[Stdout]\n['changes', 'lost', 'tokens_after', 'tokens_before', 'warnings'] {run!r}\n",
                      self.cell(e, OPEN + f"v.collapse({run!r}, summary='s')\nd = ctx.write(v, dry_run=True)\n"
                                          "print(sorted(vars(d)), d.lost)"))  # a dry run writes nothing: the note says so
        self.assertIn("the write needs allow_loss", self.cell(e, OPEN + f"v.collapse({run!r}, summary='s')\nctx.write(v)"))
        self.assertEqual(self.cell(e, OPEN + f"v.by_id({ids[2][2]!r}).offload('p')\nr = ctx.write(v)\n"
                                             "print(sorted(vars(r)), sorted(r.changes[0]))"),
                         "[Stdout]\n['changes'] ['from', 'id', 'to', 'tokens_after', 'tokens_before']\n")
        # A cell writes once, and a refused second write stops nothing: the worker keeps its variables.
        self.cell(e, "x = 7")
        refused(f"v.by_id({ids[3][2]!r}).offload('p')\nctx.write(v)\nw = ctx.read()\nw.by_id({ids[4][2]!r}).offload('p')\n"
                "ctx.write(w)", "one_writer")
        self.assertEqual(self.cell(e, "print(x)"), "[Stdout]\n7\n")
        # The tool description: variables persist, the working folder is writable, and the result is the `[Stdout]`.
        self.assertEqual(self.cell(e, "open('f.txt', 'w').write('kept')\nprint(open('f.txt').read(), x + 1)"), "[Stdout]\nkept 8\n")

    def test_a_call_and_its_result_are_deleted_together_and_never_apart(self):
        e = self.environment(deliveries=0)
        for n in range(3):
            e.deliver(f"operation {n} " + "x " * 200)
            e.step({"name": "run_code", "arguments": {"code": f"print({n})"}, "text": f"reply {n}"})
        i = FIXED + 4  # the second round's call, then its result
        pair = e.ctx.rows[i:i + 2]
        self.assertEqual([(m.role, bool(m.tool_calls), m.tool_call_id is not None) for m in pair],
                         [("assistant", True, False), ("tool", False, True)])
        # Half a pair is refused, whichever half goes, and nothing changes.
        for half in (i, i + 1):
            out = self.cell(e, OPEN + f"del v.messages[{half}]\nctx.write(v, allow_loss=True)")
            self.assertIn(TEXT["messages"]["call_pair"].format(messages=", ".join(m.id for m in pair)), out)
        self.assertEqual([m.state for m in e.ctx.rows[i:i + 2]], ["verbatim"] * 2)
        # Both rows at once go, each leaving its tombstone, and the request stays well formed.
        self.assertEqual(self.cell(e, OPEN + f"del v.messages[{i}:{i + 2}]\nctx.write(v, allow_loss=True)"),
                         "Code executed successfully (no output)")
        self.assertEqual([(m.id, m.state, m.text) for m in e.ctx.rows[i:i + 2]], [(m.id, "removed", TEXT["removed"]) for m in pair])
        self.assertEqual(e.ctx.archive[pair[0].id].tool_calls, pair[0].tool_calls)  # lossless: the original is kept
        self.assertEqual([m["content"] for m in e.context()[i:i + 2]], [TEXT["removed"]] * 2)
        call, result = e.context()[i:i + 2]  # the tombstones still pair: the call's id is the result's
        self.assertEqual(call["tool_calls"][0]["id"], result["tool_call_id"])
        self.assertEqual(self.cell(e, "print(1)"), "[Stdout]\n1\n")

    def test_every_line_of_a_real_notice_runs_as_written_and_lists_no_row_offload_refuses(self):
        e = self.environment(deliveries=0)
        n = 0
        while not e.notice:  # a run that offloads nothing, with short and blank-led rows among the long ones
            e.deliver(["tiny", " " * 70 + "tail"][n] if n < 2 else f"operation {n} " + "payload " * 600)
            if not e.notice:
                e.step({"name": "run_code", "arguments": {"code": "print('x' * 300)"}, "text": "reply " * 20 if n % 2 else "ok"})
            n += 1
        rows = [m for m in e.ctx.rows[FIXED:] if m.state == "verbatim" and len(m.text) > 60 and m.text[:60].strip()]
        self.assertLess(len(rows), len(e.ctx.rows) - FIXED)  # short and blank-led rows are in the context, not in the notice
        totals = [int(c) for c in re.findall(r"^[\w ]+: (\d+) in all", e.notice, re.M)]
        self.assertEqual(sum(totals), len(rows))  # the totals count what the lines can offload, no more
        lines = re.findall(r"^(\w+ \w+) (m\d+): about (\d+) tokens; (.*)$", e.notice, re.M)
        self.assertEqual({kind for kind, *_ in lines}, {"user message", "reply text", "tool result"})
        self.assertTrue({i for _, i, *_ in lines} <= {m.id for m in rows})
        for kind, ident, _, action in lines:  # each line, as written: the cell that does what it says
            self.assertEqual(self.cell(e, OPEN + action + "\nctx.write(v)\n"), "Code executed successfully (no output)")
            self.assertEqual(next(m for m in e.ctx.rows if m.id == ident).state, "offloaded")

    # --- the marker ends the turn as ContextBench's runner reads it
    FENCED = {
        "a fence, then the marker line": "```python\nprint(1)\n```\nREADY_FOR_NEXT_OP",
        "the marker alone inside the Python": "```python\nprint(1)\nREADY_FOR_NEXT_OP\n```",
        "the marker line first": "READY_FOR_NEXT_OP\n```python\nprint(1)\n```",
        "backticks, spaces and a full stop, as the runner allows": "```python\nprint(1)\n```\n  `READY_FOR_NEXT_OP`. ",
        "the echo form": "```python\nprint(1)\n```\necho READY_FOR_NEXT_OP",
        "a cell that fails, then the marker": "```python\nraise ValueError('x')\n```\nREADY_FOR_NEXT_OP",
        "a cell that fails with the marker inside it": "```python\nREADY_FOR_NEXT_OP\n```",
        "the submit line, which the runner refuses": "```python\nprint(1)\n```\nCOMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
    }
    NATIVE = {
        "a native call, the marker beside it": ({"name": "run_code", "arguments": {"code": "print(1)"},
                                                  "text": "Done.\nREADY_FOR_NEXT_OP"}, "Done.\nREADY_FOR_NEXT_OP"),
        "a native call that fails, the marker beside it": ({"name": "run_code", "arguments": {"code": "1/0"},
                                                             "text": "READY_FOR_NEXT_OP"}, "READY_FOR_NEXT_OP"),
    }
    NOT_READ = {
        "the marker in a sentence": "```python\nprint(1)\n```\nI will say READY_FOR_NEXT_OP later",
        "the marker printed by the Python": "```python\nprint('READY_FOR_NEXT_OP')\n```",
        "an echo with an argument": "```python\nprint(1)\n```\necho READY_FOR_NEXT_OP now",
        "no marker": "```python\nprint(1)\n```",
        "a marker in a call's code, not in the reply": {"name": "run_code", "arguments": {"code": "READY_FOR_NEXT_OP"}},
    }

    def reads(self, text):
        """What `runner.run` does with a reply (runner.py:181-197): the four functions it calls."""
        return any(read(text) for read in (proto.is_ready_line, proto.is_ready_command,
                                           proto.is_submit_line, proto.is_submit_command))

    def test_a_reply_the_runner_reads_as_the_marker_ends_the_turn_inside_a_fence_and_out_after_a_clean_cell_and_a_failed_one(self):
        replies = {**self.FENCED, **{name: (reply, said) for name, (reply, said) in self.NATIVE.items()}}
        for name, reply in self.FENCED.items():
            replies[name] = (reply, reply)
        for name, (reply, said) in replies.items():
            with self.subTest(name):
                self.assertTrue(self.reads(said))  # the runner's own functions, on what the Agent hands it
                asked = []
                agent, e = self.agent(lambda messages: asked.append(1) or reply)
                self.assertEqual(agent.on_user_turn("op"), said)
                self.assertEqual(len(asked), 1)
                self.assertEqual(sum(m["role"] == "tool" for m in e.context()), 1)  # the cell ran, clean or failed

    def test_a_reply_the_runner_does_not_read_as_the_marker_does_not_end_the_turn(self):
        for name, reply in self.NOT_READ.items():
            with self.subTest(name):
                self.assertFalse(self.reads(reply if isinstance(reply, str) else reply.get("text", "")))
                replies = iter([reply, "done READY_FOR_NEXT_OP"])
                agent, e = self.agent(lambda messages: next(replies))
                self.assertEqual(agent.on_user_turn("op"), "done READY_FOR_NEXT_OP")  # asked again, after the cell's result
                self.assertEqual(sum(m["role"] == "tool" for m in e.context()), 1)

    def test_the_five_replies_that_ended_episodes_at_turn_1_no_longer_do(self):
        # The first recorded reply of kv_store 3007-3010 and log_triage 3019 in one live run: each carried the marker
        # on its own line and each ran a cell, which ended its episode as max_steps after eight such replies.
        recorded = json.loads((ROOT / "test_turn1_replies.json").read_text())
        self.assertEqual(sorted(recorded), ["kv_store-3007", "kv_store-3008", "kv_store-3009", "kv_store-3010", "log_triage-3019"])
        inside = {"kv_store-3007": False, "kv_store-3008": False, "kv_store-3009": True, "kv_store-3010": True, "log_triage-3019": True}
        for episode, reply in recorded.items():
            with self.subTest(episode):
                self.assertTrue(proto.is_ready_line(reply))
                self.assertEqual(proto.is_ready_line(fenced_code(reply)), inside[episode])  # the marker in the Python, or after it
                asked = []
                agent, e = self.agent(lambda messages: asked.append(1) or reply)
                self.assertEqual(agent.on_user_turn("op"), reply)
                self.assertEqual(len(asked), 1)


if __name__ == "__main__":
    unittest.main()
