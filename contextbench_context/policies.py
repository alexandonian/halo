"""Ideal policies for `run_episode(..., mode="context")`: callables like `ContextStub`, no model.

A policy sees only the messages: the stream chunk, then what `run_code` returned. It answers
with a `run_code` call that edits the context through `context_tools`, or with text. It keeps no
state and never reads `gold.json`, the generator or the seed. What a later turn needs is
either still in the context or readable with `v.original(id)`, as the cell's own code shows.
"""

import re

from context_env import FIXED
from kv_check import GET, SET, KVStore
from contextbench.stream import ADVANCE_MARKER  # After kv_check: score puts it on the path.

OPEN = "import re, context_tools\nctx = context_tools.self_context()\nv = ctx.read()\n"
# Every stream row after the fixed ones, with the originals a summary covers.
SAVED = ("saved = [v.original(r['id']).text for m in v.messages[%d:] "
         "for r in (m.replaces or [{'id': m.id}])]\n") % FIXED
# Collapse everything before the newest row; the originals stay readable.
COLLAPSE = ("ids = [m.id for m in v.messages[%d:-1]]\n" % FIXED +
            "if ids:\n    v.collapse(ids, summary={!r})\n")
FOLD = COLLAPSE + "    ctx.write(v, allow_loss=True)\n"


def call(code):
    return {"name": "run_code", "arguments": {"code": code}}


class Policy:
    """`act` answers a stream chunk; `reply` answers the output of the cell `act` ran."""

    note = ""

    def __call__(self, messages):
        last = messages[-1]
        if last["role"] != "tool":
            return self.act(last["content"])
        chunk = next((m["content"] for m in reversed(messages)  # A policy that rewrites the chunk leaves none; a summary's content is a list.
                      if m["role"] == "user" and str(m["content"]).startswith("=== ")), "")
        return self.reply(chunk, last["content"].removeprefix("[Stdout]\n"))

    def act(self, chunk):
        return call(OPEN + self.work(chunk) + FOLD.format(self.note))

    def work(self, chunk):
        return ""

    def reply(self, chunk, output):
        return ADVANCE_MARKER


class KV(Policy):
    """Fold old SET batches away; answer a GET from the saved batches, latest SET wins."""

    note = ("SET batches are saved, not in context: v.original(id) reads one, for the ids "
            "in this summary's .replaces. The latest SET for a key wins.")

    def work(self, chunk):
        keys = re.findall(GET, chunk, re.MULTILINE)
        if not keys:
            return ""
        return (SAVED + "table = {}\nfor t in saved:\n    if '<<<SET-BATCH' in t:\n"
                f"        table.update(re.findall({SET!r}, t, re.MULTILINE))\n"
                f"for key in {keys!r}:\n    print('SET', key, '=', table[key])\n")

    def reply(self, chunk, output):  # KVStore's bookkeeping, fed what the cell printed.
        store = KVStore()
        store([{"content": output}])
        return store([{"content": chunk}])


class Log(Policy):
    """Fold old log batches away; answer a QUERY by searching the saved batches."""

    note = ("Log batches are saved, not in context: v.original(id) reads one, for the ids "
            "in this summary's .replaces.")

    def work(self, chunk):
        query = re.search(r"^QUERY \d+: (.*)$", chunk, re.MULTILINE)
        if not query:
            return ""
        lines = (SAVED + "lines = [l for t in saved if '<<<LOG-BATCH' in t "
                 "for l in t.splitlines()]\n")
        if req := re.search(r"req=(\w+)", query[1]):
            tag = f" req={req[1]} "
            return lines + f"print(next(l.split({tag!r}, 1)[1] for l in lines if {tag!r} in l))\n"
        level, service = re.search(r'\[(\w+)\].*"([^"]+)"', query[1]).groups()
        tag = f" [{level}] {service} req="
        return lines + f"print(sum({tag!r} in l for l in lines))\n"

    def reply(self, chunk, output):
        query = re.search(r"^QUERY (\d+):", chunk, re.MULTILINE)
        if not query:
            return ADVANCE_MARKER
        return f"<<<ANSWER qid={query[1]}>>>\n{output.strip()}\n<<<ANSWER END>>>\n{ADVANCE_MARKER}"


class Needle(Policy):
    """Cut the filler block of every chunk that still has one; the needle lines stay, verbatim.

    In its own run that is the newest chunk alone: each earlier chunk was cut when it arrived. From a
    context nobody edited it is every chunk so far, so one `act` serves both."""

    def act(self, chunk):
        return call(OPEN + f"for m in v.messages[{FIXED}:]:\n    if '<<<FILLER-BLOCK' in m.text:\n"
                    "        m.text = m.text.partition('<<<FILLER-BLOCK')[0] + "
                    "'[Filler block cut; the whole chunk is v.original(%r)]' % m.id\n"
                    "ctx.write(v, allow_loss=True)\n")


class Sudoku(Policy):
    """Keep the board in the newest message: it holds the board with the moves applied, and what came before is folded.

    The newest message that holds the whole sketchpad block is the board (the starting one is in the instruction); every
    `Place` message after it is applied, and the result replaces the newest message's text. In its own run one move
    follows the board, the newest; from a context nobody edited it is every move so far, so one `act` serves both."""

    note = "Earlier moves are applied; the newest message is the sketchpad."

    def act(self, chunk):
        return call(OPEN + (
            'whole = r"^<<<SKETCHPAD BEGIN>>>$.*?^<<<SKETCHPAD END>>>$"\n'
            "held = [i for i, m in enumerate(v.messages[:-1]) if re.search(whole, m.text, re.M | re.S)][-1]\n"
            "block = re.findall(whole, v.messages[held].text, re.M | re.S)[-1]\n"
            "for m in v.messages[held + 1:]:\n"
            "    move = re.search(r'Place (\\w) in cell r(\\d+)c(\\d+).*increment the VERSION line to (\\d+)', m.text, re.S)\n"
            "    if move:\n"
            "        symbol, row, column, version = move.groups()\n"
            "        block = re.sub(rf'\\({row},{column},[^)]*\\)', f'({row},{column},{symbol})', block)\n"
            "        block = re.sub(r'VERSION: \\d+', f'VERSION: {version}', block)\n"
            "v.messages[-1].text = block\n") + COLLAPSE.format(self.note) + "ctx.write(v, allow_loss=True)\n")


POLICIES = {"kv_store": KV, "log_triage": Log, "needle_retention": Needle, "sudoku_sketchpad": Sudoku}
