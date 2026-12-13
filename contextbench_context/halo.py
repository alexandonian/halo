"""One callable-based agent loop: retain text history or apply the context tool's edits."""

WINDOW = 32768
RESERVE = 2048  # The reply cap and the room the window keeps for it, thinking off.
THINKING_RESERVE = 8192  # The same with thinking on: the reply holds its reasoning.
CELL_SECONDS = 30  # The longest a cell runs (`code_runner.CodeRunner.run`); the tool's text says it.


def reserve_for(thinking):
    """The reply cap and the reserve: `RESERVE`, or `THINKING_RESERVE` with the chat template's thinking on."""
    return THINKING_RESERVE if thinking else RESERVE


ROUNDS = 8  # Call attempts per stream turn, rejected ones included; the last reply goes to the runner as it stands.


class Agent:
    """The model maps messages to text; count measures messages in token units."""

    def __init__(self, model, *, count, window, reserve, environment=None):
        if not 0 <= reserve < window:
            raise ValueError("Require 0 <= reserve < window")
        self.model = model
        self.count = count
        self.usable = window - reserve
        self.environment = environment
        self.reset("", "")

    def reset(self, system, instruction):
        if self.environment is not None:
            self.environment.reset(system, instruction)
        self.messages = [{"role": "system", "content": system},
                         {"role": "user", "content": instruction}]

    def context(self):
        if self.environment is not None:
            return self.environment.context()
        return [dict(message) for message in self.messages]

    def on_user_turn(self, text):
        if self.environment is not None:
            self.environment.deliver(text)
            # ContextBench's runner reads a reply as text (runner.py:181-197) with its own functions: a standalone
            # marker line anywhere in the reply, inside a fence too, ends the turn, and they know no cell, so a
            # failed cell ends it as a clean one does. The worker imports this file without ContextBench.
            from contextbench.stream import is_ready_command, is_ready_line, is_submit_command, is_submit_line
            # A round is a native call attempt (rejected ones too), or a reply whose fenced Python ran. A turn is the
            # rounds up to a reply with no call or runnable fence, one carrying a marker, or the eighth, which goes to the
            # runner as it stands (with no marker it answers with its "no marker" text, and the next turn follows).
            for n in range(1, ROUNDS + 1):
                self.environment.check_window()
                reply = self.model(self.context())
                ran = self.environment.step(reply)["output"] is not None  # refuses a reply of no kind
                said = reply if isinstance(reply, str) else reply.get("text") or ""  # beside a native call
                if n == ROUNDS or not ran or any(
                        read(said) for read in (is_ready_line, is_ready_command, is_submit_line, is_submit_command)):
                    return said
        from context_env import ContextOverflow
        self.messages.append({"role": "user", "content": text})
        tokens = self.count(self.messages)
        if tokens > self.usable:
            raise ContextOverflow(tokens)
        reply = self.model(self.context())
        self.messages.append({"role": "assistant", "content": reply})
        tokens = self.count(self.messages)
        if tokens > self.usable:
            raise ContextOverflow(tokens)
        return reply
