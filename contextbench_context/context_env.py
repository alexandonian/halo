"""Text context editing and the live reset/step/grade environment.

All training surfaces call Environment; ContextBench still owns stream delivery
and grading. The rest of what the model reads is plain strings in this file (`TEXT`); no code from
another system is imported.
"""

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import string

from halo import CELL_SECONDS, WINDOW, RESERVE


def text(message):
    value = message.get("content", "")
    return value if isinstance(value, str) else "\n".join(b["text"] for b in value)


# A closed fenced block: an opening line of three or more backticks and its tag, then the first line of only
# backticks, at least as many. A fence the reply never closed (cut at the reply cap) matches nothing.
FENCE = re.compile(r"^(`{3,})[ \t]*([^`\n]*?)[ \t]*\n(.*?)^\1`*[ \t]*$", re.MULTILINE | re.DOTALL)


def fenced_code(reply):
    """The code of a reply's closed `python` or `py` blocks, in order, as one cell; None if it has none."""
    blocks = [body for _, tag, body in FENCE.findall(reply) if tag in ("python", "py") and body.strip()]
    return "\n".join(blocks) or None


def tool_call(call_id, args, name="run_code"):
    """JSON-string object arguments for every template; rejected non-objects retain their original value."""
    args = args if isinstance(args, dict) else {"arguments": args}
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def refusal(name, args, error=None):
    """What the harness answers a call it refuses, `error` (the client's: two calls, arguments that are not JSON), another
    tool's name or no code; None for a call it runs."""
    if error is None:
        if name != "run_code":
            error = say("only_run_code")
        elif not isinstance(args, dict) or not isinstance(args.get("code"), str) or not args["code"].strip():
            error = say("needs_code")
    return error


def admit_tool(instruction, family):
    """ContextBench's reply delivery tells an agent it has no tools; this harness gives it `run_code`.

    The family's own disk sentence, as the scaffold of record its `bash` delivery returns has it, takes the
    place of that delivery's no-tools sentence. Both come from ContextBench's module and files, so nothing
    here is typed by hand and a family whose record has no such sentence (needle_retention) is left as it is."""
    from contextbench.tasks import scaffold
    record = scaffold._DISK_SCRATCH_RE.search(scaffold.instruction(family, delivery="bash"))
    return instruction if record is None else instruction.replace(scaffold._REPLY_NO_DISK, record[0])


# The characters of a message an offload keeps when it is given no preview.
PREVIEW = 60

# What the harness sends the model besides ContextBench's own text: four parts. `POLICY` and `GUIDE` are the first
# user message, the tool is `TOOL`, and the notice is the threshold reminder.
POLICY = (
    "You manage your window. A reminder comes when the context passes 25%, 50% or 75% of the window, and after an "
    "edit, at the next mark above its new size. A request that would not fit in the window is refused and ends "
    "the episode.")

GUIDE = '''# Context editing

`v = ctx.read()` is a View of your context: `v.messages` are its messages, in order. Each has a stable `id`, a
`role`, its `text`, a `state` (`verbatim`, `edited`, `offloaded`, `removed` or `summary`) and `pinned`. Edit the
View with ordinary Python, then `ctx.write(v)`. A write takes effect when the cell ends, and a cell writes once.
A View is the context as you read it: read a new one in each cell. The first three messages (the system prompt,
this text and the task) are fixed.

```python
v = ctx.read()
v.by_id(message_id).offload(preview="The scan found two modules")
ctx.write(v)
```

Offload is lossless: it keeps a message's place and replaces its text with a stand-in that holds the message's `id`
and the preview. Only an unedited user message, tool result or reply with text can be offloaded; anything else is
refused as `not_offloadable`. The preview must be nonblank and shorter than the message; omit it and the first 60
characters are used. `v.original(id)` is a copy of a message as it first arrived, so `v.original(id).text` reads an
offloaded or collapsed message back in full, by the `id` its stand-in carries.

Edit a message's text with `v.by_id(message_id).text = "Shorter wording."`; once written, its `state` is `edited`.

`v.by_id(message_id).pinned = True` pins a message. A pinned message cannot be offloaded (unless
`offload(unpin=True)`), collapsed or edited until it is unpinned, and pinned messages together may use at most
25,000 tokens or 12.5% of the window.

Collapse replaces a run of messages with one summary:

```python
v = ctx.read()
ids = [m.id for m in v.messages[start:stop]]
v.collapse(ids, summary="A concise recap of that run.")
ctx.write(v, allow_loss=True)
```

The ids must be a contiguous run in order, and a tool call goes with its result: take both or neither. A collapse
loses messages from your view, so the write needs `allow_loss=True`. The summary's `.replaces` lists the messages
it covers (`{id, seq, original}`).

`ctx.write(v, dry_run=True)` writes nothing and returns what the write would do: `tokens_before`, `tokens_after`,
`warnings`, `lost`, and `changes` (each message's `id`, `from`, `to` and token counts; the receipt that
`ctx.write(v)` returns lists the same `changes`). It does not refuse a loss: it succeeds and reports the lost ids
in `lost`, and only the real write is refused.
'''

# The run_code tool as this harness serves it (what `code_runner.py` does).
RUN_CODE = (
    "Run Python code and return its output. Calls run one after another in one Python 3 worker with no network: "
    "variables, imports and definitions persist from call to call, the working directory is a writable episode "
    "folder, and the result is what the cell printed (`[Stdout]`, `[Stderr]`) or the error it raised. "
    "`import context_tools` and `ctx = context_tools.self_context()` give you your context. "
    "A call that is stopped restarts the worker: its variables are gone.")
RUN_CODE_TIMEOUT = (
    f"Seconds to wait for this call: 1 to {CELL_SECONDS}, default {CELL_SECONDS} (a larger number is cut to "
    f"{CELL_SECONDS}). A call still running at this point is stopped.")
TOOL_SCHEMA = {
    "description": RUN_CODE, "name": "run_code",
    "parameters": {"properties": {"code": {"description": "Python code to execute", "type": "string"},
                                  "timeout_seconds": {"description": RUN_CODE_TIMEOUT, "type": "integer"}},
                   "required": ["code"], "type": "object"}}

# What the SDK's own code says to the model: the errors a failed cell shows, the pin warnings and the
# `Harness:` lines. `say(name)` reads the table, so a wording edits them like any other text.
MESSAGES = {
    "not_offloadable": "not_offloadable",
    "pinned_offload": "Unpin with .pinned = False or offload(unpin=True)",
    "preview": "Offload preview must be nonblank and shorter",
    "covered": "Covered by summary {id}; use v.original(id)",
    "unknown_row": "Unknown visible message: {id}",
    "unknown_original": "Unknown original",
    "collapse_run": "Collapse requires a contiguous ordered run",
    "collapse_pinned": "Unpin the run and supply a nonblank summary",
    "stale_view": "Stale view; read again",
    "coverage_order": "Summary coverage must be unique and ordered",
    "duplicate_ids": "Duplicate message ids",
    "text_only": "Only text blocks are supported",
    "originals": "Summary originals must match the archive",
    "reorder": "Reordering messages is refused",
    "arbitrary": "Arbitrary new messages are refused",
    "fixed": "Fixed instructions cannot be edited",
    "call_identity": "Tool call identity cannot change",
    "unpin_before": "Unpin {id} before changing it",
    "roles": "Message roles cannot change",
    "overlap": "Overlapping coverage is refused",
    "call_pair": "Keep tool calls and results together: {messages}",
    "pin_budget": "Pin budget exceeded",
    "pin_refused": "{warnings}",
    "loss_refused": "{warning}",
    "one_writer": "One writer per step; return from this cell first",
    "only_run_code": "Only run_code is available",
    "needs_code": "run_code requires code",
    "one_call": "Expected one run_code call, got {names}",
    "arguments_json": "run_code arguments are not JSON: {error}",
    "call_cutoff": "Call cut off at reply cap ({cap} tokens)",
    "bad_action": "Action must be text or a run_code call",
    "overflow": "Context overflow: edit before the next request; no automatic fold",
    "cell_refused": "Harness: run_code refused: {error}. The Python worker was restarted: its variables are gone.",
    "unwritten": "Harness: this cell changed a View and never wrote it, so your context is unchanged. "
                 "Unwritten ({n}): {calls}. ctx.write(v) applies a View's edits at the next step.",
    "stream_bound": "Harness: captured stream exceeds its development bound",
    "timeout": "run_code exceeded its execution limit",
    "worker_exited": "Python worker exited",
    "too_large": "Python response too large",
    "folder_full": "The episode folder exceeds its size limit",
    "folder_unreadable": "The episode folder holds a folder that cannot be read"}
# Groups whose strings are filled in by .format: an edit keeps each one's {fields}.
FORMATTED = ("observation", "messages", "show", "notice", "frames")
# The id error may use these fields, any of them (`View.hint`).
ID_ERRORS, ID_FIELDS = ("unknown_row",), ("id", "messages", "match")
# The texts that may use {fields} besides the ones today's text has, by (group, key): the id error, and the
# template every input is shown through, which may add `{id}` to today's `{input}` (`Context.render`).
EXTRA = {("messages", key): ID_FIELDS for key in ID_ERRORS} | {("show", "input"): ("id",)}
# At most this many ids in a list, then "and N more"; at most this many characters of the id given.
LISTED, ECHOED = 8, 40
# The rows `Environment.reset` puts before the first input, which no edit can change: ContextBench's system prompt,
# the harness's policy and guide, and the family's instruction.
FIXED = 3
# What a row's new state says was done to it, as the unwritten-edit note names the call.
OPERATIONS = {"offloaded": "offload", "removed": "remove", "summary": "collapse"}

# Every string the harness sends the model, by name. Its readers read this, never a source of their own.
TEXT = {
    "tool": TOOL_SCHEMA,
    "guide": GUIDE,
    "policy": POLICY,
    # The threshold reminder, filled with live figures (`render_notice`), one row per kind and per candidate.
    "notice": {
        "head": "<system-reminder>\n<context>",
        "line": "Notice: context is {percent}% full (about {tokens} of {window} tokens).",
        "edit": "What you can edit, in all:",
        "total": "{kind}: {count} in all, about {tokens} tokens",
        "largest": "The largest of each kind, in step order:",
        "item": "{kind} {id}: about {tokens} tokens; {action}",
        "tail": "</context>\n</system-reminder>"},
    # What stands where an offloaded user message, reply or tool result was.
    "frames": {
        "user": "[Input {id} offloaded: {preview}]",
        "assistant": "[Reply {id} offloaded: {preview}]",
        "tool": "[Output {id} offloaded: {preview}]"},
    "removed": "[1 message removed]",
    "observation": {
        "summary_coverage": "\n[Summary covers: {ids}]",
        "summary_coverage_many": "\n[Summary covers {n} messages, {first} to {last}]",
        "stdout": "[Stdout]\n{text}",
        "stderr": "[Stderr]\n{text}",
        "empty": "Code executed successfully (no output)",
        "error": "Error: {name}\nMessage: {value}\nTraceback:\n{traceback lines joined by newline}",
        "cut": "\n\n... ({removed} bytes truncated from middle)\n\n"},
    "messages": dict(MESSAGES),
    # What printing a DryRun or a Receipt shows (the dataclasses' own reprs, today), and the
    # loss warning: how many rows, which, and "and N more" past three.
    "show": {
        "dry_run": "DryRun(tokens_before={tokens_before!r}, tokens_after={tokens_after!r}, "
                   "warnings={warnings!r}, changes={changes!r}, lost={lost!r})",
        "receipt": "Receipt(changes={changes!r})",
        "loss": "would lose {rows} ({ids}) from the model's view; the write needs allow_loss",
        "row": "{n} row", "rows": "{n} rows", "more": " and {n} more", "none": "(none)",
        # What every input the stream delivers is shown as: today the input as it came. A wording may put
        # its id before it: the id `v.by_id()` takes.
        "input": "{input}"},
}
_TODAY = deepcopy(TEXT)  # What a wording's edits start from, every time.
TOOL = TEXT["tool"]
OBSERVATION_TEXT = TEXT["observation"]
EDITS = []  # The wording applied in this process: the sandbox's worker applies the same.
WORDING = {"wording": None, "wording_sha256": None}  # What every result row records.


def say(name, **fields):
    """What the SDK says under `name`, as the wording leaves it."""
    return TEXT["messages"][name].format(**fields)


def listed(ids, limit):
    """The first `limit` ids, then how many more as the loss warning words it; `show["none"]` for no ids."""
    show = TEXT["show"]
    return (", ".join(ids[:limit]) + (show["more"].format(n=len(ids) - limit) if len(ids) > limit else "")) or show["none"]


def _leaves(node):
    """Each (container, key) that holds a string, in order."""
    for key, value in (node.items() if isinstance(node, dict) else enumerate(node)):
        if isinstance(value, str):
            yield node, key
        else:
            yield from _leaves(value)


def apply_edits(edits):
    """The one place a wording's edits apply: to today's text, in order, to every string the harness sends.

    Each edit's `find` must match exactly once across all of them as the edits before it left them;
    otherwise it refuses, naming the edit and its match count, before anything changes. Edits
    are made in place, so what other modules imported (TOOL, OBSERVATION_TEXT) sees them."""
    global EDITS
    values = [container[key] for container, key in _leaves(_TODAY)]
    for n, edit in enumerate(edits, 1):
        matches = sum(value.count(edit["find"]) for value in values)
        if matches != 1:  # An empty `find` matches everywhere, so it is refused here too.
            raise ValueError(f"Wording edit {n} ({edit['find'][:40]!r}) matches {matches} times, not once")
        values = [value.replace(edit["find"], edit["replace"]) for value in values]
    for (container, key), value in zip(_leaves(TEXT), values):
        container[key] = value
    EDITS = list(edits)


def use_wording(path):
    """Read a wording file ({name, why, edits}, as data), apply it, and record which one rows name.

    None is today's text. A file that is not that shape refuses, so a typo is not a quiet no-op."""
    data = None if path is None else Path(path).read_bytes()
    wording = None if data is None else json.loads(data)
    if wording is not None and not (
            isinstance(wording, dict) and {"name", "edits"} <= set(wording) <= {"name", "why", "edits"}
            and isinstance(wording["name"], str) and wording["name"] and isinstance(wording.get("why", ""), str)
            and isinstance(wording["edits"], list)
            and all(isinstance(e, dict) and set(e) == {"find", "replace"}
                    and all(isinstance(v, str) for v in e.values()) for e in wording["edits"])):
        raise ValueError("A wording file is JSON {name, why, edits}, each edit {find, replace} text")
    apply_edits([] if wording is None else wording["edits"])
    if wording is not None:
        try:
            check_wording()
        except Exception as error:  # Whatever it breaks, the load refuses and today's text is back.
            apply_edits([])
            raise ValueError(f"Wording {wording['name']!r} breaks text the harness fills in: "
                             f"{type(error).__name__}: {error}") from error
    WORDING.update(wording=None if wording is None else wording["name"],
                   wording_sha256=None if data is None else hashlib.sha256(data).hexdigest())


def _fields(template):
    """A format string's placeholders, sorted; None for one with a stray brace."""
    try:
        return sorted((name, conv or "", spec) for _, name, spec, conv in string.Formatter().parse(template)
                      if name is not None)
    except ValueError:
        return None


def check_wording():
    """Refuse a wording that breaks what the code reads back, at load and not in the middle of a run.

    Every string filled in with .format or .replace keeps today's {fields}. The two readers that take text
    apart by its shape then run once on sample input: the offload frames and the notice."""
    for group in FORMATTED:
        for (new, key), (old, _) in zip(_leaves(TEXT[group]), _leaves(_TODAY[group])):
            fields, today = _fields(new[key]), _fields(old[key])
            extra = EXTRA.get((group, key), ())  # any use of these is free; the rest stay today's
            today = [f for f in today if f[0] not in extra]
            if fields is None or [f for f in fields if f[0] not in extra] != today:
                raise ValueError(f"an edit changed the {{}} fields of {group} {key!r}, which stay {today}"
                                 f"{f' besides any of {extra}' if extra else ''} (a literal brace is {{{{ or }}}})")
    for group, key in EXTRA:  # A spec or conversion the fields allow can still fail when it is filled in.
        TEXT[group][key].format(**dict.fromkeys((*ID_FIELDS, "input"), "x"))
    for role in TEXT["frames"]:
        offload_text(role, "preview", "id")
    render_notice({"tokens": 1, "window": 4, "totals": [], "candidates": []})


def render_notice(data):
    """The threshold reminder with live figures: how full the window is, what can be edited by kind, and the
    largest of each kind with the call that offloads it. The policy is said once, in the first message."""
    notice = TEXT["notice"]
    percent = round(100 * data["tokens"] / data["window"])
    return "\n".join([
        notice["head"],
        notice["line"].format(percent=percent, tokens=data["tokens"], window=data["window"]), notice["edit"],
        *(notice["total"].format(kind=total["kind"].replace("_", " "), count=total["count"], tokens=total["tokens"])
          for total in data["totals"]),
        notice["largest"],
        *(notice["item"].format(kind=row["kind"].replace("_", " "), id=row["id"], tokens=row["tokens"],
                                action=row["action"]) for row in data["candidates"]),
        notice["tail"]])


def offload_action(row):
    """The call that offloads `row`, as the notice shows it: by the message's id, with `unpin=True` if it is pinned."""
    return f"v.by_id({json.dumps(row.id)}).offload({'unpin=True' if row.pinned else ''})"


def offload_text(role, preview, ident):
    return TEXT["frames"][role].format(preview=preview, id=ident)


class ContextError(ValueError):
    def __init__(self, name, ids=(), **fields):
        super().__init__(say(name, **fields))
        self.ids = list(ids)


class ContextOverflow(ContextError):
    """The context plus the reserve passes the window, so the model is not asked.

    `tokens` is the active counter's count. The one ContextError that score.run_episode records."""

    def __init__(self, tokens):
        super().__init__("overflow")
        self.tokens = tokens


@dataclass
class Message:
    id: str
    role: str
    content: list
    state: str = "verbatim"
    pinned: bool = False
    seq: int | None = None
    tool_calls: list = field(default_factory=list)
    tool_call_id: str | None = None
    replaces: list = field(default_factory=list)
    original: dict | None = None
    is_error: bool = False
    reasoning: str | None = field(default=None, repr=False)  # A reply's thinking, kept only with the template's thinking on.

    @property
    def text(self):
        return "\n".join(b["text"] for b in self.content)

    @text.setter
    def text(self, value):
        self.content = [{"type": "text", "text": value}]
        if self.state == "offloaded":
            self.state = "edited"

    def offload(self, preview=None, *, unpin=False):
        if self.state not in {"verbatim", "offloaded"} or self.replaces or not self.text:
            raise ContextError("not_offloadable", [self.id])
        if self.pinned and not unpin:
            raise ContextError("pinned_offload", [self.id])
        original = self.original or {"role": self.role, "content": deepcopy(self.content)}
        if preview is None and self.state == "offloaded":
            return
        preview = preview if preview is not None else text(original)[:PREVIEW]
        if not preview.strip() or len(preview) >= len(text(original)):
            raise ContextError("preview", [self.id])
        self.original = original
        self.text = offload_text(self.role, preview, self.id)
        self.state = "offloaded"
        if unpin:
            self.pinned = False

    def provider(self):
        value = {"role": self.role, "content": deepcopy(self.content) if self.state == "summary" else self.text}
        if self.reasoning:  # The chat template's name for it; `Environment.context()` keeps it only after the last user message.
            value["reasoning_content"] = self.reasoning
        if self.tool_calls:
            value["tool_calls"] = deepcopy(self.tool_calls)
        if self.tool_call_id:
            value["tool_call_id"] = self.tool_call_id
            if self.is_error:
                value["is_error"] = True
        return value

    def dict(self):
        return deepcopy(vars(self))


class View:
    def __init__(self, ctx):
        self._ctx = ctx
        self.revision = ctx.revision
        self.written = False  # Set by the write that takes this View's edits.
        self.messages = deepcopy(ctx.rows)

    def by_id(self, ident):
        for m in self.messages:
            if m.id == ident:
                return m
            if any(r["id"] == ident for r in m.replaces):
                raise ContextError("covered", [ident], id=m.id)
        raise ContextError("unknown_row", [ident], **self.hint(ident))

    def hint(self, ident):
        """What the two id errors can say of the ids in view, as the fields `ID_FIELDS` of their text.

        An input is a user message the stream delivered (`Context.is_input`). `id` is the id given,
        cut at ECHOED characters. `messages` is the inputs' ids, newest first, at most LISTED. `match` is the one
        input whose text holds the id given, else `show["none"]`."""
        inputs = [m for m in reversed(self.messages) if self._ctx.is_input(m)]
        held = [m.id for m in inputs if str(ident) in m.text]
        return {"id": str(ident)[:ECHOED],
                "messages": listed([m.id for m in inputs], LISTED),
                "match": held[0] if len(held) == 1 else TEXT["show"]["none"]}

    def unwritten(self):
        """What a write would take from this View, as `<call> <id>` for each row it changes: the call named by the
        state it leaves the row in, and the id of a summary for a collapse (the rows it covers are not listed)."""
        rows = {m.id: m for m in self._ctx.rows}
        made = [m for m in self.messages if m.id not in rows or m.dict() != rows[m.id].dict()]
        gone = set(rows) - {m.id for m in self.messages} - {r["id"] for m in made for r in m.replaces}
        return [f"{OPERATIONS.get(m.state, 'edit')} {m.id}" for m in made] + [f"remove {i}" for i in sorted(gone)]

    def original(self, ident):
        if ident not in self._ctx.archive:
            raise ContextError("unknown_original", [ident])
        return deepcopy(self._ctx.archive[ident])

    def collapse(self, ids, *, summary):
        chosen = [self.by_id(i) for i in ids]
        positions = [self.messages.index(m) for m in chosen]
        if not chosen or positions != list(range(min(positions), max(positions) + 1)):
            raise ContextError("collapse_run")
        if any(m.pinned for m in chosen) or not summary.strip():
            raise ContextError("collapse_pinned", ids)
        covered = []
        for m in chosen:
            covered.extend(m.replaces or [{"id": m.id, "seq": m.seq,
                                           "original": self.original(m.id).dict()}])
        validate_coverage(covered)
        template = OBSERVATION_TEXT["summary_coverage" if len(covered) <= 10 else "summary_coverage_many"]
        suffix = template.format(ids=", ".join(r["id"] for r in covered), n=len(covered),
                                 first=covered[0]["id"], last=covered[-1]["id"])
        row = Message(f"summary-{self.revision}-{positions[0]}", "user",
                      [{"type": "text", "text": summary}, {"type": "text", "text": suffix}],
                      "summary", replaces=covered)
        self.messages[positions[0]:positions[-1] + 1] = [row]


def validate_coverage(covered):
    ids = [r["id"] for r in covered]
    seqs = [r["seq"] for r in covered if r.get("seq") is not None]
    if len(ids) != len(set(ids)) or seqs != sorted(seqs):
        raise ContextError("coverage_order", ids)


@dataclass
class DryRun:
    tokens_before: int
    tokens_after: int
    warnings: list
    changes: list
    lost: list

    def __repr__(self):
        return TEXT["show"]["dry_run"].format(**vars(self))


@dataclass
class Receipt:
    changes: list

    def __repr__(self):
        return TEXT["show"]["receipt"].format(**vars(self))


class Context:
    _row_baselines = {}  # Shared by Contexts that use the same counter, including worker reloads.

    def __init__(self, count, window):
        self.count, self.window = count, window
        self.rows, self.archive = [], {}
        self.revision = 0
        self.pending = None
        self.edits = 0
        self.fixed = set()
        self.views = []  # The Views read since this Context was made: in the worker, those of the cell that ran.

    def append(self, role, body, **kwargs):
        ident = f"m{len(self.archive):06d}"
        m = Message(ident, role, [{"type": "text", "text": body}],
                    seq=len(self.archive), **kwargs)
        self.rows.append(m)
        self.archive[ident] = deepcopy(m)
        self.revision += 1
        return m

    def read(self):
        self.views.append(View(self))
        return self.views[-1]

    def unwritten(self):
        """`<call> <id>` for each edit a View read here holds that no write took."""
        return [edit for view in self.views if not view.written for edit in view.unwritten()]

    def is_input(self, m):
        """A user message the stream delivered, which can still be offloaded: not a fixed row (the instructions
        and the task), a summary, a tombstone or an edited one."""
        return m.role == "user" and m.id not in self.fixed and m.state in ("verbatim", "offloaded")

    def render(self, m):
        """What the model reads of a row: its provider message, an input still verbatim shown through
        `show["input"]`. An offloaded input is its frame, which names the id; the stored text is never changed."""
        value = m.provider()
        if m.state == "verbatim" and self.is_input(m):
            value["content"] = TEXT["show"]["input"].format(id=m.id, input=value["content"])
        return value

    def tokens(self, rows):
        return self.count([self.render(m) for m in rows])

    def row_tokens(self, row):
        """What a row adds between fixed user turns, taking off the counter's request overhead for every role."""
        neighbours = [{"role": "user", "content": "."}]
        if self.count not in self._row_baselines:
            self._row_baselines[self.count] = self.count(neighbours * 2)
        return self.count(neighbours + [self.render(row)] + neighbours) - self._row_baselines[self.count]

    def write(self, view, *, allow_loss=False, dry_run=False):
        if view.revision != self.revision:
            raise ContextError("stale_view")
        before = {m.id: m for m in self.rows}
        proposed = deepcopy(view.messages)
        ids = [m.id for m in proposed]
        if len(ids) != len(set(ids)):
            raise ContextError("duplicate_ids")
        known = set(before)
        covered = {r["id"] for m in proposed for r in m.replaces}
        for m in proposed:
            validate_coverage(m.replaces)
            if any(b.get("type") != "text" or not isinstance(b.get("text"), str) for b in m.content):
                raise ContextError("text_only")
            if m.replaces and any(r["id"] not in self.archive or
                                  r["original"] != self.archive[r["id"]].dict() or
                                  r.get("seq") != self.archive[r["id"]].seq for r in m.replaces):
                raise ContextError("originals")
        ordered = [m.id for m in proposed if m.id in before]
        if ordered != [m.id for m in self.rows if m.id in ordered]:
            raise ContextError("reorder")
        if any(m.id not in known and not m.replaces for m in proposed):
            raise ContextError("arbitrary")
        lost, changes, warnings = [], [], []
        for old in self.rows:
            new = next((m for m in proposed if m.id == old.id), None)
            absorbed = old.id in covered or bool(old.replaces) and all(r["id"] in covered for r in old.replaces)
            if new is None and not absorbed:
                new = deepcopy(old)
                new.text, new.state = TEXT["removed"], "removed"
                new.original = old.original or {"role": old.role, "content": deepcopy(old.content)}
                proposed.insert(min(self.rows.index(old), len(proposed)), new)
            if new is None or new.dict() != old.dict():
                if old.id in self.fixed:
                    raise ContextError("fixed", [old.id])
                if new is not None and (new.tool_calls != old.tool_calls or new.tool_call_id != old.tool_call_id):
                    raise ContextError("call_identity", [old.id])
                if old.pinned and (new is None or new.pinned and new.content != old.content):
                    warnings.append(say("unpin_before", id=old.id))
                if new is None or new.state == "removed" or new.replaces and new.replaces != old.replaces:
                    lost.append(old.id)
                if new is not None and new.role != old.role:
                    raise ContextError("roles", [old.id])
                if new is not None and new.state == "verbatim" and new.content != old.content:
                    new.state = "verbatim" if new.content == self.archive[old.id].content else "edited"
                change = {"id": old.id, "from": old.state, "to": new.state if new else "summary",
                          "tokens_before": self.row_tokens(old),
                          "tokens_after": self.row_tokens(new) if new else 0}
                changes.append(change)
        ownership = [r for m in proposed for r in (m.replaces or [{"id": m.id}])]
        if len(ownership) != len({r["id"] for r in ownership}):
            raise ContextError("overlap")
        # Keep each assistant tool call and all of its results together.
        calls = {c["id"] for m in proposed if m.state != "removed" for c in m.tool_calls}
        results = [m.tool_call_id for m in proposed if m.state != "removed" and m.tool_call_id]
        if calls != set(results) or len(results) != len(set(results)):
            broken = calls.symmetric_difference(results) | {r for r in results if results.count(r) > 1}
            ids = [m.id for m in self.rows if m.tool_call_id in broken or any(c["id"] in broken for c in m.tool_calls)]
            raise ContextError("call_pair", ids, messages=", ".join(ids))
        if self.tokens([m for m in proposed if m.pinned]) > min(25000, self.window * .125):
            warnings.append(say("pin_budget"))
        blocked = bool(warnings)  # The pin warnings so far refuse the write; the loss warning needs consent.
        if lost:
            show = TEXT["show"]
            warnings.append(show["loss"].format(rows=show["row" if len(lost) == 1 else "rows"].format(n=len(lost)),
                                                ids=listed(lost, 3)))
        if dry_run:
            return DryRun(self.tokens(self.rows), self.tokens(proposed), warnings, changes, lost)
        if blocked:
            raise ContextError("pin_refused", [m.id for m in self.rows if m.pinned], warnings="; ".join(warnings))
        if lost and not allow_loss:
            raise ContextError("loss_refused", lost, warning=warnings[-1])
        if self.pending is not None:
            raise ContextError("one_writer")
        if changes:
            self.pending = proposed
            view.written = True
        return Receipt(changes)

    def apply(self):
        if self.pending is not None:
            self.rows = self.pending
            for m in self.rows:
                if m.id not in self.archive:
                    archived = deepcopy(m)
                    # Covered logged originals already live in archive. Keeping
                    # them again on every historical summary grows quadratically.
                    archived.replaces = []
                    self.archive[m.id] = archived
            self.pending = None
            self.revision += 1
            self.edits += 1

    def dump(self):
        return {"rows": [m.dict() for m in self.rows],
                "archive": {k: m.dict() for k, m in self.archive.items()},
                "revision": self.revision, "window": self.window,
                "fixed": sorted(self.fixed)}

    @classmethod
    def load(cls, data, count):
        ctx = cls(count, data["window"])
        ctx.rows = [Message(**m) for m in data["rows"]]
        ctx.archive = {k: Message(**m) for k, m in data["archive"].items()}
        ctx.revision = data["revision"]
        ctx.fixed = set(data["fixed"])
        return ctx


class Environment:
    """One transition function for SFT, offline GRPO and live actions.

    reset -> observation; step(text or structured run_code) -> observation;
    grade(grader, reference, frames) delegates to ContextBench's own grader.
    The runner and Agent are adapters; neither implements context edits.
    """

    def __init__(self, *, count, window=WINDOW, reserve=RESERVE, sandbox, family=None):
        self.count, self.window, self.reserve, self.family = count, window, reserve, family
        self.sandbox = Path(sandbox)
        self.executor = None
        self.turns = []
        self.bad_calls = 0
        self.worker_restarts = self.worker_start_failures = 0
        self.notice = None
        self.notice_level = 0

    def reset(self, system="", instruction=""):
        """ContextBench's runner hands over its system prompt and the family's instruction, and `system` is the
        system message as the runner passes it. Between it and the instruction come the harness's own reminder
        section and the context guide: what the tool needs, the one text ContextBench does not send."""
        self.close()
        self.ctx = Context(self.count, self.window)
        self.ctx.append("system", system)
        self.ctx.append("user", TEXT["policy"] + "\n\n" + TEXT["guide"])
        if self.family is not None:
            instruction = admit_tool(instruction, self.family)
        self.ctx.append("user", instruction, pinned=True)
        self.ctx.fixed = {m.id for m in self.ctx.rows[:FIXED]}
        self.turns = []
        self.bad_calls = 0
        self.worker_restarts = self.worker_start_failures = 0
        self.notice = None
        self.notice_level = 0
        return self.context()

    def context(self):
        rows = [self.ctx.render(m) for m in self.ctx.rows]
        if self.notice:
            rows.insert(FIXED, {"role": "user", "content": self.notice})
        last = max(i for i, row in enumerate(rows) if row["role"] == "user")
        for row in rows[:last]:  # The template drops a reply's reasoning once a user message follows it; so does the context.
            row.pop("reasoning_content", None)
        return rows

    def deliver(self, incoming):
        m = self.ctx.append("user", incoming)
        self.latest = m.id
        level = int(self.count(self.context()) / self.window / .25)
        if level > self.notice_level:
            candidates, totals = [], {}
            for row in self.ctx.rows[FIXED:]:
                # Only a row `offload()` takes with its default preview: the first PREVIEW characters, nonblank, shorter than it.
                if row.state != "verbatim" or len(row.text) <= PREVIEW or not row.text[:PREVIEW].strip():
                    continue
                kind = {"user": "user_message", "assistant": "reply_text", "tool": "tool_result"}[row.role]
                tokens = self.ctx.row_tokens(row)
                total = totals.setdefault(kind, {"kind": kind, "count": 0, "tokens": 0})
                total["count"] += 1; total["tokens"] += tokens
                action = offload_action(row)
                candidates.append({"kind": kind, "id": row.id,
                                   "tokens": tokens, "action": action})
            largest = set()
            for kind in totals:
                largest.update(r["id"] for r in sorted((r for r in candidates if r["kind"] == kind),
                                                     key=lambda r: -r["tokens"])[:3])
            self.notice = render_notice({"tokens": self.count(self.context()), "window": self.window,
                "totals": list(totals.values()), "candidates": [r for r in candidates if r["id"] in largest]})
            self.notice_level = level
        return self.context()

    def check_window(self):
        tokens = self.count(self.context())
        if tokens + self.reserve > self.window:
            raise ContextOverflow(tokens)
        return tokens

    def run_code(self, args, text="", *, name="run_code", error=None, reply_cap=None, reasoning=None):
        """One cell, a native call's or a reply's code alike. Its call and result join the context, and `text`,
        what the model wrote beside a native call, is the call row's own text (a reply's fence has its own row), as
        `reasoning` is its thinking. Rejected calls append the same pair without starting or restarting the worker."""
        error = refusal(name, args, error)
        call_id = f"call-{len(self.ctx.archive)}"
        call = tool_call(call_id, args, name)
        if error is not None:
            self.bad_calls += 1
            if reply_cap is not None:
                error += "\n" + say("call_cutoff", cap=reply_cap)
            output, pending, is_error = error, None, True
        else:
            try:
                from code_runner import CodeRunner
                if self.executor is None:
                    self.executor = CodeRunner(self.sandbox)
                result = self.executor.run(args, self.ctx)
                output, pending, allow_loss = result["output"], result["pending"], result["allow_loss"]
                is_error = result["is_error"]
                if pending is not None:
                    v = View(self.ctx)
                    v.messages = [Message(**m) for m in pending]
                    self.ctx.write(v, allow_loss=allow_loss)
                    self.ctx.apply()
            except Exception as error:
                self.worker_restarts += 1  # Whatever the cause, the model reads `cell_refused` below.
                self.worker_start_failures += self.executor is None  # No executor: the worker's start failed, not its cell.
                self.close()
                self.ctx.pending = None
                output, pending, is_error = say("cell_refused", error=error), None, True
        self.ctx.append("assistant", text, tool_calls=[call], reasoning=reasoning)
        self.ctx.append("tool", output, tool_call_id=call_id, is_error=is_error)
        if pending is not None:
            self.notice = None
            self.notice_level = int(self.count(self.context()) / self.window / .25)
        return output

    def step(self, action):
        """`action` is a reply: text, a `run_code` call ({"name", "arguments", "text"}), or, with thinking on, either with
        its `reasoning` (text then comes as {"text", "reasoning"})."""
        before = self.context()
        output = None
        reasoning = action.get("reasoning") if isinstance(action, dict) else None
        if isinstance(action, dict) and "name" in action:
            output = self.run_code(action.get("arguments"), action.get("text") or "", name=action.get("name"),
                                   error=action.get("error"), reply_cap=action.get("reply_cap"), reasoning=reasoning)
        elif isinstance(action, (str, dict)):
            said = action if isinstance(action, str) else action.get("text") or ""
            self.ctx.append("assistant", said, reasoning=reasoning)
            code = fenced_code(said)
            if code is not None:  # Code in the reply is the turn's call: the text, then the call and its result.
                output = self.run_code({"code": code})
        else:
            raise ContextError("bad_action")
        tokens = {"continuation": self.check_window(), "request": self.count(before)}
        row = {"observation": before, "action": deepcopy(action), "output": output,
               "context": self.context(), "tokens": tokens}
        self.turns.append(row)
        return row

    def grade(self, grader, reference, frames=None, records=None):
        from contextbench.graders import ContextSource
        frames = frames if frames is not None else [self.context()]
        return grader.score(ContextSource("snapshots", frames=frames, records=records or []), reference)

    def close(self):
        if self.executor is not None:
            self.executor.close()
            self.executor = None
