"""A wording file is data: exact text edits to everything the harness sends the model."""

from copy import deepcopy
import hashlib
import json
import re
import subprocess
import sys
import unittest
from unittest.mock import patch

import context_env
import score
from context_env import (Context, ContextError, DryRun, Environment, FIXED, ID_ERRORS, MESSAGES, Receipt,
                         TEXT, TOOL, WORDING, _TODAY, listed, offload_text, use_wording)
from contextbench.runner import DEFAULT_SYSTEM_PROMPT
from contextbench.stream import ADVANCE_MARKER
from local_model import LocalModel
from score import run_episode, score_slice, stub_model
from test_plumbing import ROOT, scratch

# Text a wording can still edit: the reminder's first sentence, the guide's heading, and the notice's tail.
POLICY = "You manage your window."
GUIDE = "# Context editing"
NOTICE = "</context>\n</system-reminder>"
# A wording that puts the id a message takes before each input.
IDS = ("{input}", "[message id: {id}]\n{input}")
sha256 = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
# The general recipe, the wording file `eval.py` scores its second prompt with: the text it had before one line was added to its
# example (the sha256 of the one edit's replacement without that line), and the line, written after seeing the held-out sudoku failure.
GENERAL = ROOT / "wording" / "general-recipe.json"
BEFORE_THE_LINE = "54263adb7047d9fbf450b2347af18d48a3ef73f23328cc86b4d4395a1cc6044e"
LINE = "The task statement only describes the format; the data is in the newest message that holds the whole block."


def count(messages):
    return sum(len(m["content"]) // 3 for m in messages)


def interface_of(line):
    """The interface a stub row says it faced: read off what was sent, so needle_retention's instruction, which carries
    no disk sentence, is `run_code+fence`, and the summary over both kinds says both."""
    return {"needle_retention": "run_code+fence", "overall": "run_code+fence | run_code+fence+disk"}.get(
        line["family"], "run_code+fence+disk")


class WordingTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(use_wording, None)  # Every test leaves today's text behind it.

    def wording(self, *edits, name="t", why="a test", **extra):
        path = scratch() / "wording.json"
        path.write_text(json.dumps({"name": name, "why": why, "edits": [
            {"find": find, "replace": replace} for find, replace in edits], **extra}))
        return path

    def first_request(self, which=0, **parameters):
        seen = []

        def model(messages):
            seen.append(json.loads(json.dumps(messages)))
            return ADVANCE_MARKER

        run_episode("kv_store", 3000, model, scratch() / "first", mode="context", counter=count,
                    parameters={**dict(records=1, queries=1), **parameters})
        return seen[which]

    def test_without_a_file_the_first_request_is_contextbench_s_prompt_the_policy_and_guide_and_the_instruction(self):
        # The sha256 of whole first requests is pinned in test_score (InterfaceTests); this is its shape.
        request = self.first_request()
        self.assertEqual([m["role"] for m in request[:FIXED]], ["system", "user", "user"])
        self.assertEqual(request[0]["content"], DEFAULT_SYSTEM_PROMPT)
        self.assertEqual(request[1]["content"], _TODAY["policy"] + "\n\n" + _TODAY["guide"])
        self.assertEqual(WORDING, {"wording": None, "wording_sha256": None})

    def test_edits_reach_the_policy_the_guide_and_a_notice_in_the_request_a_model_gets(self):
        big = dict(records=300, records_per_chunk=20)
        before = self.first_request(-1, **big)  # the last request of a long episode: a notice is in it
        use_wording(self.wording((POLICY, "You look after your window."), (GUIDE, "# The guide, edited"),
                                 (NOTICE, "an edited notice\n</system-reminder>")))
        after = self.first_request(-1, **big)
        self.assertEqual(len(after), len(before))
        # The policy and the guide are one message; the edits are the only difference in it.
        self.assertEqual(after[1]["content"], before[1]["content"].replace(
            POLICY, "You look after your window.").replace(GUIDE, "# The guide, edited"))
        # The notice says how full the window is, and the edits changed that.
        figures = lambda notice: re.sub(r"\d+% full \(about \d+ of", "N% full (about N of", notice)
        notice = lambda request: [m["content"] for m in request if "<system-reminder>" in m["content"]]
        self.assertGreater(len(notice(before)), 0)
        self.assertEqual([figures(n) for n in notice(after)], [figures(n).replace(
            NOTICE, "an edited notice\n</system-reminder>") for n in notice(before)])
        changed = {1, *(i for i, m in enumerate(before) if "<system-reminder>" in m["content"])}
        self.assertEqual([m for i, m in enumerate(after) if i not in changed],
                         [m for i, m in enumerate(before) if i not in changed])
        self.assertEqual(after[0]["content"], DEFAULT_SYSTEM_PROMPT)  # ContextBench's prompt is no wording's to edit
        use_wording(None)
        self.assertEqual(self.first_request(-1, **big), before)

    def test_a_row_says_the_sha256_of_the_text_it_was_sent_which_an_edit_to_the_guide_or_the_tool_changes(self):
        def sent(seed=3000, mode="context"):
            row = run_episode("kv_store", seed, lambda messages: ADVANCE_MARKER, scratch() / "sent", mode=mode,
                              counter=count, parameters=dict(records=1, queries=1))
            return row["sent_sha256"]

        today, baseline = sent(), sent(mode="baseline")
        self.assertRegex(today, "^[0-9a-f]{64}$")
        self.assertEqual((sent(3001), sent(3001, "baseline")), (today, baseline))  # one head, one mode: one value
        self.assertNotEqual(today, baseline)
        for what, edit in (("the guide", (GUIDE, "# The guide, edited")), ("the reminder", (POLICY, "You look after your window.")),
                           ("the tool", ("Run Python code and return its output.", "Run Python."))):
            with self.subTest(edit=what):
                use_wording(self.wording(edit))
                self.assertNotEqual(sent(), today)
                self.assertEqual(sent(mode="baseline"), baseline)  # a baseline is sent none of the three
                use_wording(None)
                self.assertEqual(sent(), today)

    def test_edits_reach_every_other_string_the_harness_reads(self):
        use_wording(self.wording(
            ("Run Python code and return its output.", "Run Python."),
            ("A request that would not fit", "A request that does not fit"),  # the policy
            ("What you can edit, in all:", "You can edit, in all:"),       # a notice template
            ("[1 message removed]", "[removed]"),
            ("would lose {rows}", "loses {rows}"),
            ("Code executed successfully (no output)", "Nothing printed")))
        self.assertTrue(TOOL["description"].startswith("Run Python. "))
        self.assertIs(score.TOOL, TOOL)  # what other modules imported sees the edit
        self.assertEqual(LocalModel(model="m", tools=[TOOL]).tool_payload()["tools"][0]["function"], TOOL)
        e = Environment(count=count, sandbox=scratch() / "python")
        e.reset(); e.deliver("facts " * 4000)  # a quarter of the window, so the notice is sent
        self.addCleanup(e.close)
        self.assertIn("A request that does not fit", e.ctx.rows[1].text)
        self.assertNotIn("A request that does not fit", e.notice)  # the notice does not repeat the policy
        self.assertIn("\nYou can edit, in all:", e.notice)
        self.assertNotIn("What you can edit, in all:", e.notice)
        self.assertEqual(TEXT["removed"], "[removed]")

    def test_the_worker_builds_its_text_from_the_same_edits(self):
        use_wording(self.wording(
            ("[Input {id} offloaded: {preview}]", "[Input {id} set aside: {preview}]"),
            ("\n[Summary covers: {ids}]", "\n[Covers: {ids}]"),
            ("Code executed successfully (no output)", "Nothing printed")))
        e = Environment(count=count, sandbox=scratch() / "python")
        e.reset(); e.deliver("facts " * 100); e.step("ack"); e.deliver("more")
        self.addCleanup(e.close)

        def run(code):
            return e.step({"name": "run_code", "arguments": {"code": code}})["output"]

        self.assertEqual(run("pass"), "Nothing printed")
        self.assertRegex(run(f"ctx = context_tools.self_context(); v = ctx.read(); v.messages[{FIXED}].offload('facts')\n"
                             f"print(v.messages[{FIXED}].text)"), r"^\[Stdout\]\n\[Input m\d+ set aside: facts\]\n")
        self.assertRegex(run(f"v = ctx.read(); v.collapse([m.id for m in v.messages[{FIXED}:{FIXED + 2}]], summary='s')\n"
                             f"print(v.messages[{FIXED}].content[1]['text'])"), r"^\[Stdout\]\n\n\[Covers: m0000")
        self.assertEqual(offload_text("user", "p", "i"), "[Input i set aside: p]")  # the host reads it too

    def test_an_edit_matching_twice_or_never_refuses_naming_the_edit_and_changes_nothing(self):
        before = json.dumps(TEXT, sort_keys=True)
        cases = [("the", r"edit 1 \('the'\) matches \d\d+ times, not once"),
                 ("no such text anywhere, xyz", "edit 1 .* matches 0 times, not once"),
                 # In the harness's own source, but in no string it sends: the name of a table.
                 ("summary_coverage_many", "matches 0 times, not once"),
                 # ContextBench's own system prompt is sent as it is, and no wording reaches it.
                 (DEFAULT_SYSTEM_PROMPT[:60], "matches 0 times, not once"),
                 ("[Summary covers", "matches 2 times, not once"),
                 ("", "edit 1 .* matches")]
        for find, message in cases:
            with self.subTest(find=find):
                with self.assertRaisesRegex(ValueError, message):
                    use_wording(self.wording((find, "x")))
                self.assertEqual(json.dumps(TEXT, sort_keys=True), before)
        with self.assertRaisesRegex(ValueError, r"edit 2 \('no such text anywhere'\) matches 0 times"):
            use_wording(self.wording((POLICY, "You look after your window."), ("no such text anywhere", "x")))
        self.assertEqual(json.dumps(TEXT, sort_keys=True), before)
        self.assertEqual(WORDING, {"wording": None, "wording_sha256": None})
        self.assertEqual(context_env.EDITS, [])

    def test_a_later_edit_sees_the_text_the_earlier_ones_left(self):
        use_wording(self.wording((POLICY, "You **Edited** your window."), ("**Edited**", "**Twice**")))
        self.assertTrue(TEXT["policy"].startswith("You **Twice** your window."))
        with self.assertRaisesRegex(ValueError, "edit 2"):  # the first made `find` one that no longer matches
            use_wording(self.wording((POLICY, "You look after your window."), (POLICY, "x")))

    def test_a_file_that_is_not_a_wording_refuses(self):
        path = scratch() / "bad.json"
        for body in ["not json", "[]", '{"name": "n"}', '{"name": "n", "edits": [], "edit": []}',
                     '{"name": 1, "edits": []}', '{"name": "", "edits": []}', '{"name": "n", "edits": {}}',
                     '{"name": "n", "edits": [{"find": "a"}]}',
                     '{"name": "n", "edits": [{"find": "a", "replace": "b", "x": "c"}]}',
                     '{"name": "n", "edits": [{"find": "a", "replace": 1}]}',
                     '{"name": "n", "why": 1, "edits": []}']:
            with self.subTest(body=body):
                path.write_text(body)
                with self.assertRaises(ValueError):
                    use_wording(path)
        with self.assertRaises(OSError):
            use_wording(scratch() / "missing.json")

    def test_an_empty_edit_list_is_today_s_text_recorded(self):
        path = self.wording()
        use_wording(path)
        self.assertEqual(WORDING, {"wording": "t", "wording_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        self.assertEqual(TEXT, _TODAY)

    def live(self, extra_rows=0):
        """An Environment with its sandbox: the three fixed rows, then a few rows the model could edit."""
        e = Environment(count=count, sandbox=scratch() / "python")
        e.reset(); e.deliver("facts " * 100); e.step("ack"); e.deliver("more")
        for _ in range(extra_rows):
            e.step("ack"); e.deliver("x " * 50)
        self.addCleanup(e.close)
        return e

    def cell(self, e, code, **extra):
        return e.step({"name": "run_code", "arguments": {"code": code, **extra}})["output"]

    def rows(self, n=6):
        c = Context(count, 32768)
        for i in range(n):
            c.append(["user", "assistant"][i % 2], "Keep all important facts. " * 100)
        return c

    def test_with_no_file_the_sdk_says_its_own_text(self):
        c = self.rows()
        for lost, said in ((1, "would lose 1 row (m000000) from the model's view; the write needs allow_loss"),
                           (2, "would lose 2 rows (m000000, m000001) from the model's view; the write needs allow_loss"),
                           (4, "would lose 4 rows (m000000, m000001, m000002 and 1 more) from the model's view; "
                               "the write needs allow_loss")):
            v = c.read(); v.messages = v.messages[lost:]
            with self.assertRaises(ContextError) as refused:
                c.write(v)
            self.assertEqual((str(refused.exception), refused.exception.ids),
                             (said, [f"m00000{i}" for i in range(lost)]))
            self.assertEqual(c.write(v, dry_run=True).warnings, [said])
        for trigger, said in ((lambda v: v.by_id("nope"), "Unknown visible message: nope"),
                              (lambda v: v.messages[0].offload("  "), "Offload preview must be nonblank and shorter"),
                              (lambda v: v.collapse([v.messages[0].id, v.messages[2].id], summary="s"),
                               "Collapse requires a contiguous ordered run"),
                              (lambda v: c.append("user", "x") and c.write(v), "Stale view; read again")):
            with self.assertRaisesRegex(ContextError, f"^{said}$"):
                trigger(c.read())
        v = c.read(); v.collapse([m.id for m in v.messages[:2]], summary="s")
        with self.assertRaisesRegex(ContextError, r"^Covered by summary summary-\d+-0; use v.original\(id\)$"):
            v.by_id("m000000")
        c = self.rows(); c.rows[0].pinned = True
        v = c.read(); v.messages[0].text = "changed"
        with self.assertRaisesRegex(ContextError, "^Unpin m000000 before changing it$"):
            c.write(v)
        self.assertEqual(c.write(v, dry_run=True).warnings, ["Unpin m000000 before changing it"])
        self.assertEqual(repr(DryRun(3, 4, ["w"], [{"id": "a"}], ["y"])),
                         "DryRun(tokens_before=3, tokens_after=4, warnings=['w'], changes=[{'id': 'a'}], lost=['y'])")
        self.assertEqual(repr(Receipt([{"id": "a"}])), "Receipt(changes=[{'id': 'a'}])")
        self.assertEqual(TEXT["messages"], MESSAGES)

    def test_every_message_in_the_source_is_in_the_table_and_every_table_entry_is_used(self):
        used = set()
        for name in ("context_env.py", "code_runner.py", "local_model.py"):
            used |= set(re.findall(r'(?:ContextError|say|__init__)\(\s*"((?:[^"\\]|\\.)*)"', (ROOT / name).read_text()))
        self.assertEqual(used, set(MESSAGES))
        self.assertEqual(len(MESSAGES), len(set(MESSAGES)))

    def test_a_wording_edits_the_error_a_failed_cell_shows_and_the_next_tool_result_has_it(self):
        use_wording(self.wording(
            ("Unknown visible message: {id}", "No row has that id; the ids are in [m.id for m in v.messages]"),
            ("Covered by summary {id}; use v.original(id)", "{id} is inside a summary; v.original(id) reads it")))
        e = self.live()
        out = self.cell(e, "ctx = context_tools.self_context()\nv = ctx.read()\nv.by_id('zzz')")
        self.assertIn("Message: No row has that id; the ids are in [m.id for m in v.messages]\n", out)
        self.assertNotIn("Unknown visible message", out)
        self.assertEqual((e.context()[-2]["role"], e.context()[-1]["role"], e.context()[-1]["content"]),
                         ("assistant", "tool", out))  # the model's next tool result is what it reads
        out = self.cell(e, "v = ctx.read(); ids = [m.id for m in v.messages]\n"
                           f"v.collapse(ids[{FIXED}:{FIXED + 2}], summary='s'); v.by_id(ids[{FIXED}])")
        self.assertRegex(out, rf"Message: summary-\d+-{FIXED} is inside a summary; v.original\(id\) reads it\n")

    def test_a_wording_edits_the_harness_lines_the_host_and_the_worker_write(self):
        use_wording(self.wording(
            ("Harness: run_code refused: {error}", "The cell was refused: {error}"),
            ("run_code exceeded its execution limit", "The cell ran too long"),
            ("Harness: captured stream exceeds its development bound", "Too much printed")))
        e = self.live()
        self.assertEqual(self.cell(e, "while True: pass", timeout_seconds=1),
                         "The cell was refused: The cell ran too long. The Python worker was restarted: its variables are gone.")
        # The worker the timeout restarted got the same edits.
        self.assertIn("Message: Too much printed\n", self.cell(e, "print('x' * 600000)"))

    def test_a_wording_edits_how_the_sdk_prints_its_values_and_the_loss_warning_s_glue(self):
        use_wording(self.wording(
            ("DryRun(tokens_before=", "Dry run (tokens_before="), ("Receipt(changes=", "Receipt for changes="),
            (" and {n} more", " and {n} others"), ("{n} rows", "{n} of your rows")))
        e = self.live(extra_rows=3)
        out = self.cell(e, "ctx = context_tools.self_context()\nv = ctx.read()\n"
                           f"del v.messages[{FIXED}:{FIXED + 5}]\nprint(ctx.write(v, dry_run=True))\n"
                           f"v = ctx.read(); v.messages[{FIXED}].offload('facts'); print(ctx.write(v))")
        self.assertIn("Dry run (tokens_before=", out)
        self.assertIn(f"would lose 5 of your rows (m00000{FIXED}, m00000{FIXED + 1}, m00000{FIXED + 2} and 2 others) "
                      "from the model's view", out)
        self.assertIn("Receipt for changes=", out)
        for old in ("DryRun(", "Receipt(changes=", "5 rows", "and 2 more"):
            self.assertNotIn(old, out)

    def test_a_wording_cannot_unguard_a_pinned_row(self):
        # The refusal rested on a warning's first words once; now it rests on the pin, whatever it says.
        use_wording(self.wording(("Unpin {id} before changing it", "Release {id} first"),
                                 ("Pin budget exceeded", "Too many pins")))
        c = self.rows(); c.rows[0].pinned = True
        v = c.read(); v.messages[0].text = "changed"
        with self.assertRaisesRegex(ContextError, "^Release m000000 first$"):
            c.write(v)
        c = Context(count, 100); c.append("user", "x" * 3000)
        v = c.read(); v.messages[0].pinned = True
        with self.assertRaisesRegex(ContextError, "^Too many pins$"):
            c.write(v)

    def test_the_tombstone_the_loss_warning_and_the_notice_come_from_the_edited_text(self):
        use_wording(self.wording(
            ("[1 message removed]", "[gone]"), ("would lose {rows}", "loses {rows}"),
            ("Notice: context is ", "Heads-up: context is "),
            ("What you can edit, in all:", "Editable:")))
        c = self.rows(); v = c.read(); del v.messages[0]
        self.assertRegex(c.write(v, dry_run=True).warnings[-1], r"^loses 1 row \(m000000\) from the model's view")
        c.write(v, allow_loss=True); c.apply()
        self.assertEqual(c.rows[0].provider()["content"], "[gone]")
        e = Environment(count=count, sandbox=scratch() / "python")
        e.reset(); e.deliver("facts " * 4000)
        self.addCleanup(e.close)
        self.assertIn("\nEditable:\n", e.notice)
        self.assertRegex(e.notice, r"\nHeads-up: context is \d+% full \(about \d+ of \d+ tokens\)\.\n")

    # The id error `unknown_row` (v.by_id), and the fields its text may use.
    def episode_rows(self, inputs):
        """A Context shaped as an episode leaves it, with a fixture's own five fixed rows (the harness has FIXED, three):
        then each input with its reply, call and result. Input k is m{5 + 4k}, labelled `label-0k`."""
        c = Context(count, 32768)
        for n in range(5):
            c.append("system" if n == 0 else "user", f"fixed {n}")
        c.fixed = {m.id for m in c.rows}
        for k in range(inputs):
            c.append("user", f"INPUT {k} label-{k:02d}")
            c.append("assistant", f"reply {k} label-{k:02d}")
            call = {"id": f"call-{len(c.archive)}", "type": "function", "function": {"name": "run_code", "arguments": "{}"}}
            c.append("assistant", "", tool_calls=[call])
            c.append("tool", "out", tool_call_id=call["id"])
        return c

    def unknown(self, v, ident):
        """What the id error says for `ident`: (message, ids)."""
        with self.assertRaises(ContextError) as refused:
            v.by_id(ident)
        return str(refused.exception), refused.exception.ids

    FIELDS = "id={id}|messages={messages}|match={match}"

    def fields_wording(self):
        return self.wording(("Unknown visible message: {id}", self.FIELDS))

    def test_with_no_file_the_id_error_names_the_id(self):
        v = self.episode_rows(3).read()
        self.assertEqual(self.unknown(v, "label-01"), ("Unknown visible message: label-01", ["label-01"]))
        self.assertEqual(self.unknown(v, 5), ("Unknown visible message: 5", [5]))

    def test_the_fields_name_the_id_given_the_inputs_newest_first_and_the_one_input_that_holds_it(self):
        use_wording(self.fields_wording())
        v = self.episode_rows(3).read()
        want = "id=label-01|messages=m000013, m000009, m000005|match=m000009"
        self.assertEqual(self.unknown(v, "label-01"), (want, ["label-01"]))
        # More than one input, or none, holds it: no id. A reply, a fixed row or a summary is never the match.
        for given in ("INPUT", "label-99", "reply 1", "fixed 2"):
            with self.subTest(given=given):
                self.assertEqual(self.unknown(v, given)[0].rsplit("|", 1)[1], "match=(none)")
        c = self.episode_rows(3)
        w = c.read(); w.collapse(["m000005", "m000006", "m000007", "m000008"], summary="note label-00 in the summary")
        c.write(w, allow_loss=True); c.apply()
        self.assertEqual(self.unknown(c.read(), "label-00")[0], "id=label-00|messages=m000013, m000009|match=(none)")
        self.assertEqual(self.unknown(c.read(), "summary")[0].rsplit("|", 1)[1], "match=(none)")
        self.assertEqual(self.unknown(self.episode_rows(0).read(), "x")[0], "id=x|messages=(none)|match=(none)")

    def test_a_list_names_eight_ids_newest_first_then_how_many_more_and_the_id_is_cut_at_forty_characters(self):
        use_wording(self.fields_wording())
        newest = lambda first, n: ", ".join(f"m{first + 4 * k:06d}" for k in range(n - 1, -1, -1))
        v = self.episode_rows(12).read()
        self.assertEqual(self.unknown(v, "label-03")[0], f"id=label-03|messages={newest(5 + 16, 8)} and 4 more|match=m000017")
        self.assertEqual(listed([f"i{k}" for k in range(8)], 8), "i0, i1, i2, i3, i4, i5, i6, i7")  # eight: no "more"
        self.assertEqual(listed([f"i{k}" for k in range(9)], 8), "i0, i1, i2, i3, i4, i5, i6, i7 and 1 more")
        self.assertEqual(listed([], 8), "(none)")
        said = self.unknown(v, "x" * 1000)[0]
        self.assertTrue(said.startswith("id=" + "x" * 40 + "|"))
        self.assertNotIn("x" * 41, said)

    def test_the_two_id_errors_may_use_their_fields_and_no_other_entry_may(self):
        refused = lambda *edit: self.assertRaisesRegex(
            ValueError, r"^Wording 't' breaks text the harness fills in: .*messages '%s'" % edit[0])
        for name, find in (("unknown_row", "Unknown visible message: {id}"),):
            for replace in ("Unknown", "{id} {messages} {match}", "{id!r} {id} {id}", "{match:>12}"):
                with self.subTest(find=find, replace=replace):
                    use_wording(self.wording((find, replace)))
            for replace in ("{calls}", "{ids}", "{}", "{0}", "{id.x}", "{ { id }", "{id[0]}", "}"):
                with self.subTest(find=find, replace=replace), refused(name):
                    use_wording(self.wording((find, replace)))
        use_wording(None)
        for name, find in (("stale_view", "Stale view; read again"),):
            with self.subTest(find=find), refused(name):
                use_wording(self.wording((find, find + " {id}")))
        with refused("covered"):  # an entry that has fields keeps exactly them
            use_wording(self.wording(("Covered by summary {id}; use v.original(id)", "Covered; use v.original(id)")))
        self.assertEqual(TEXT, _TODAY)

    # Each input shows the id `v.by_id()` takes. `show["input"]` is the template every input is shown through (today
    # `{input}`, the input as it came); IDS puts `[message id: {id}]` and a line break before it.
    def test_a_wording_of_the_input_template_edits_only_that_template(self):
        use_wording(self.wording(IDS))
        without = lambda text: {**text, "show": {k: v for k, v in text["show"].items() if k != "input"}}
        self.assertEqual(_TODAY["show"]["input"], "{input}")
        self.assertEqual(without(TEXT), without(_TODAY))  # only the template differs from today's
        self.assertEqual(TEXT["show"]["input"], "[message id: {id}]\n{input}")

    def label(self, row):
        """The id a request row's label names; None for a row with none."""
        found = isinstance(row["content"], str) and re.match(r"\[message id: (m\d{6})\]\n", row["content"])  # a summary's is blocks
        return found and found[1]

    def test_with_the_id_template_each_input_shows_the_id_v_by_id_takes_and_keeps_it_every_turn(self):
        for path in (self.wording(IDS),):
            with self.subTest(wording=path.name):
                use_wording(path)
                e = Environment(count=count, sandbox=scratch() / "python")
                self.addCleanup(e.close)
                e.reset("", "TASK")
                inputs, requests = [f"=== batch {k} ===\nline a\nline b" for k in range(4)], []
                for text in inputs:  # one input a turn, each answered, as the stream goes
                    requests.append(e.deliver(text))
                    e.step("ack")
                ids = [f"m{FIXED + 2 * k:06d}" for k in range(4)]  # an input, its reply, the next input
                for k, request in enumerate(requests):
                    # Every input so far carries its id, and nothing else does: not the instructions, the task or a reply.
                    self.assertEqual([self.label(row) for row in request if self.label(row)], ids[:k + 1])
                    self.assertEqual([row["content"] for row in request if row["role"] == "user" and self.label(row)],
                                     [f"[message id: {ids[j]}]\n{inputs[j]}" for j in range(k + 1)])
                    self.assertFalse(any(self.label(row) for row in request[:FIXED]))
                    if k:  # The context grows at its end: every earlier byte, every label, is as the turn before sent it.
                        self.assertEqual(request[:len(requests[k - 1])], requests[k - 1])
                # The id a label shows is the one v.by_id takes, and it holds the input as it came.
                shown = [self.label(row) for row in requests[-1] if self.label(row)]
                read = lambda code: self.cell(e, "import context_tools\nctx = context_tools.self_context()\nv = ctx.read()\n" + code)
                self.assertEqual(read(f"print([v.by_id(i).text for i in {shown!r}])"), f"[Stdout]\n{inputs!r}\n")
                # The worker counts what the model reads: its own dry run's token count includes the labels.
                with_labels = count([e.ctx.render(m) for m in e.ctx.rows])
                self.assertGreater(with_labels, count([m.provider() for m in e.ctx.rows]))
                self.assertEqual(read("print(ctx.write(v, dry_run=True).tokens_before)"), f"[Stdout]\n{with_labels}\n")
                # A real cell offloads the first by the id it shows, and its frame names that id.
                self.assertEqual(read(f"v.by_id({shown[0]!r}).offload('p')\nctx.write(v)"),
                                 "Code executed successfully (no output)")
                now = e.context()
                self.assertEqual(now[FIXED]["content"],
                                 f"[Input {shown[0]} offloaded: p]")
                self.assertIsNone(self.label(now[FIXED]))  # the frame is not labelled twice
                self.assertEqual([self.label(row) for row in now if self.label(row)], shown[1:])
                # A summary names the ids it covers (its own text) and takes no label.
                read(f"ids = [m.id for m in v.messages]\nv.collapse(ids[ids.index({shown[1]!r}):ids.index({shown[2]!r}) + 1], "
                     "summary='s')\nctx.write(v, allow_loss=True)")
                rows = e.context()
                self.assertEqual([m.state for m in e.ctx.rows[FIXED:FIXED + 3]], ["offloaded", "verbatim", "summary"])
                self.assertEqual([self.label(row) for row in rows if self.label(row)], shown[3:])
                # What the model's cells read is never the label: the stored text and the archive are the input.
                self.assertEqual(e.ctx.archive[shown[3]].text, inputs[3])

    def test_the_label_is_not_in_the_stored_text_so_an_early_end_still_counts_the_inputs_delivered(self):
        # score.end_early counts delivered inputs as the stored texts that are stream ops.
        for wording in (None, self.wording(IDS)):
            with self.subTest(wording=wording):
                use_wording(wording)
                row = run_episode("kv_store", 3000, lambda messages: ADVANCE_MARKER, scratch() / "episode",
                                  mode="context", counter=count)
                self.assertEqual((row["terminated_by"], row["n_ops"]), ("budget_wall", row["n_turns"]))
                self.assertGreater(row["n_ops"], 5)

    def test_a_template_that_drops_input_or_adds_a_field_refuses_and_a_bad_spec_is_refused_at_load(self):
        refused = lambda: self.assertRaisesRegex(ValueError, r"^Wording 't' breaks text the harness fills in: ")
        template = lambda replace: self.wording(("{input}", replace))
        for replace in ("no input", "{input} {input}", "{input!r}", "{input:>3}", "{text}", "{ {input}", "[{id}]"):
            with self.subTest(replace=replace), refused():
                use_wording(template(replace))
        use_wording(template("{id!r}|{id:>10}|{id}\n{input}"))  # the id may come any number of times, with a spec
        self.assertEqual(TEXT["show"]["input"], "{id!r}|{id:>10}|{id}\n{input}")
        c = self.episode_rows(1)  # a wording rewords the label like any text: the id, its conversion and spec, the input
        self.assertEqual(c.render(c.rows[5])["content"], "'m000005'|   m000005|m000005\nINPUT 0 label-00")
        use_wording(None)
        # A spec or a conversion the fields allow can still fail when the text is filled in: refused at load, not in a run.
        bad = ("{id:d}", "{id!x}", "{match:{nope}}", "{id:>{messages}}", "{id:{match}}")
        for find in ("Unknown visible message: {id}",):
            for replace in bad:
                with self.subTest(find=find, replace=replace), refused():
                    use_wording(self.wording((find, replace)))
        for replace in bad:
            with self.subTest(find="{input}", replace=replace), refused():
                use_wording(template(replace + "\n{input}"))
        self.assertEqual(TEXT, _TODAY)
        self.assertEqual((WORDING, context_env.EDITS), ({"wording": None, "wording_sha256": None}, []))

    def test_messages_lists_only_the_inputs_that_can_be_offloaded(self):
        use_wording(self.fields_wording())
        c = self.episode_rows(3)
        v = c.read()
        v.by_id("m000005").offload("p")
        v.by_id("m000013").text = "INPUT 2 label-02 edited"
        v.messages = [m for m in v.messages if m.id != "m000009"]
        c.write(v, allow_loss=True); c.apply()
        self.assertEqual({m.id: m.state for m in c.rows if m.id in ("m000005", "m000009", "m000013")},
                         {"m000005": "offloaded", "m000009": "removed", "m000013": "edited"})
        # The offloaded input is still listed, the tombstone and the edited one are not, nor can they match.
        self.assertEqual(self.unknown(c.read(), "label-02")[0], "id=label-02|messages=m000005|match=(none)")
        self.assertEqual(self.unknown(c.read(), "label-01")[0].rsplit("|", 2)[1:], ["messages=m000005", "match=(none)"])

    def test_a_wording_file_completes_the_stub_run_and_every_row_names_its_file(self):
        path = self.wording(IDS, name="ids")
        result, out = self.score_cli("--mode", "context", "--wording", str(path))
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
        self.assertEqual([line["kind"] for line in lines], ["task"] * 32 + ["summary"] * 4)
        for line in lines:
            self.assertEqual((line["wording"], line["wording_sha256"]), ("ids", sha256(path)))
            self.assertEqual((line["interface"], line["reply_cap"]), (interface_of(line), 2048))
        self.assertEqual((lines[-1]["reward"], lines[-1]["context_edits"]), (0.009765625, 2152))  # as with no file

    def test_the_general_recipe_is_its_earlier_text_plus_one_line_in_its_example_and_score_runs_it_as_it_is(self):
        data = json.loads(GENERAL.read_text())
        self.assertEqual((sorted(data), data["name"]), (["edits", "name", "why"], "general-recipe"))
        (edit,) = data["edits"]
        self.assertEqual(edit["find"], "and only the real write is refused.")
        self.assertEqual(edit["replace"].count(LINE), 1)
        self.assertIn("The task holds the first copy. " + LINE + " Every turn's cell is:", edit["replace"])
        self.assertEqual(hashlib.sha256(edit["replace"].replace(" " + LINE, "").encode()).hexdigest(), BEFORE_THE_LINE)
        self.assertIsNone(re.search(r"d-[a-z]+-\d{4}|/home/|/Users/", GENERAL.read_text(), re.I))  # Public copy.
        before = self.first_request()[1]["content"]
        use_wording(GENERAL)
        after = self.first_request()[1]["content"]
        self.assertEqual((before.count(LINE), after.count(LINE)), (0, 1))
        self.assertEqual(after, before.replace(edit["find"], edit["replace"]))  # The guide, and nothing else, is what it edits.
        result, out = self.score_cli("--mode", "context", "--split", "held_out", "--wording", str(GENERAL))
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
        self.assertEqual({(line["wording"], line["wording_sha256"]) for line in lines}, {("general-recipe", sha256(GENERAL))})

    def test_an_edit_with_a_key_too_many_or_a_non_text_part_refuses_when_its_find_would_match(self):
        path = scratch() / "bad.json"
        for edit in ({"find": POLICY, "replace": "x", "x": "c"}, {"find": POLICY, "replace": 1},
                     {"find": POLICY, "replace": None}, {"find": 1, "replace": "x"}, {"replace": "x"}):
            with self.subTest(edit=edit):
                path.write_text(json.dumps({"name": "n", "edits": [edit]}))
                with self.assertRaises(ValueError):
                    use_wording(path)
                self.assertEqual(TEXT, _TODAY)

    def test_a_wording_that_breaks_a_template_refuses_at_load_and_changes_nothing(self):
        before = json.dumps(TEXT, sort_keys=True)
        cases = [  # (find, replace, what the refusal names)
            ("{kind} {id}: about {tokens} tokens; {action}", "{kind} {id}: about {tokens} tokens; {action} {x}", "notice"),
            ("{kind}: {count} in all, about {tokens} tokens", "{kind}: {count} in all", "notice"),  # one dropped, silently
            ("[Stdout]\n{text}", "[Stdout]", "observation"),
            ("Stale view; read again", "Stale { view", "messages"),  # a stray brace
            ("about {tokens} tokens; {action}", "about {tokens:,} tokens; {action}", "notice"),  # a format spec
            ("tokens_before={tokens_before!r}", "tokens_before={tokens_before!s}", "show"),  # a conversion
            ("would lose {rows} ({ids})", "would lose {rows}", "show"),  # a field dropped
            # A frame without its id or its preview.
            ("[Input {id} offloaded: {preview}]", "[Input offloaded: {preview}]", "frames"),
            ("[Reply {id} offloaded: {preview}]", "[Reply {id} offloaded: ]", "frames")]
        for find, replace, named in cases:
            with self.subTest(find=find):
                with self.assertRaisesRegex(ValueError, f"^Wording 't' breaks text the harness fills in: .*{named}"):
                    use_wording(self.wording((find, replace)))
                self.assertEqual(json.dumps(TEXT, sort_keys=True), before)
        self.assertEqual((WORDING, context_env.EDITS), ({"wording": None, "wording_sha256": None}, []))
        # Rewording around the fields, and moving them, is fine.
        use_wording(self.wording(("[Summary covers: {ids}]", "[{ids} are covered]"),
                                 ("{n} messages, {first} to {last}]", "{first} to {last}, {n} messages]")))
        self.assertEqual(TEXT["observation"]["summary_coverage"], "\n[{ids} are covered]")
        self.assertEqual(TEXT["observation"]["summary_coverage_many"], "\n[Summary covers {first} to {last}, {n} messages]")

    def run_slice(self, mode, *, wording=None):
        """Two small development tasks through score_slice; the parsed results.jsonl."""
        root = scratch()
        split = json.loads((ROOT / "split.json").read_text())
        split["development"]["tasks"] = [{"family": "kv_store", "seed": 3000},
                                         {"family": "log_triage", "seed": 3012}]
        (root / "split.json").write_text(json.dumps(split))
        families = {"kv_store": dict(records=2, queries=1), "log_triage": dict(lines=40, lines_per_batch=20, queries=2)}
        use_wording(wording)
        with patch.object(score, "ROOT", root), patch.object(score, "PARAMETERS", families):
            score_slice(root / "slice", (lambda: lambda messages: ADVANCE_MARKER) if mode == "context"
                        else (lambda: stub_model), model_name="stub", revision=None, mode=mode,
                        counter=count if mode == "context" else None)
        return [json.loads(line) for line in (root / "slice/results.jsonl").read_text().splitlines()]

    def test_every_row_and_summary_names_its_wording_and_the_hash_of_its_file(self):
        path = self.wording((POLICY, "You look after your window."), name="rows")
        lines = self.run_slice("context", wording=path)
        self.assertEqual([line["kind"] for line in lines], ["task"] * 2 + ["summary"] * 3)
        for line in lines:
            self.assertEqual((line["wording"], line["wording_sha256"]),
                             ("rows", hashlib.sha256(path.read_bytes()).hexdigest()))
        for mode in ("context", "baseline"):
            with self.subTest(mode=mode):
                lines = self.run_slice(mode)
                self.assertEqual(len(lines), 5)
                for line in lines:
                    self.assertIn("wording", line)
                    self.assertEqual((line["wording"], line["wording_sha256"]), (None, None))

    def score_cli(self, *args):
        out = scratch() / "out"
        result = subprocess.run([sys.executable, "-S", "score.py", "--stub", *args, "--out", str(out)],
                                cwd=ROOT, env={"PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True)
        return result, out

    def test_the_command_refuses_a_wording_in_baseline_mode_and_a_bad_one_before_any_episode(self):
        good, bad = self.wording((POLICY, "You look after your window.")), self.wording(("no such text", "x"))
        result, out = self.score_cli("--mode", "baseline", "--wording", str(good))
        self.assertEqual(result.returncode, 2)
        self.assertIn("--wording applies to --mode context only", result.stderr)
        self.assertFalse(out.exists())
        result, out = self.score_cli("--mode", "context", "--wording", str(bad))
        self.assertEqual(result.returncode, 2)
        self.assertRegex(result.stderr, r"edit 1 \('no such text'\) matches 0 times, not once")
        self.assertFalse(out.exists())
        result, out = self.score_cli("--mode", "context", "--wording", str(scratch() / "missing.json"))
        self.assertEqual(result.returncode, 2)
        self.assertFalse(out.exists())

    def test_the_command_refuses_a_wording_that_breaks_a_template_before_any_episode(self):
        result, out = self.score_cli("--mode", "context", "--wording",
                                     str(self.wording(("[Stdout]\n{text}", "[Stdout]"))))
        self.assertEqual(result.returncode, 2)
        self.assertIn("breaks text the harness fills in: ValueError: an edit changed the {} fields of "
                      "observation 'stdout'", result.stderr)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
