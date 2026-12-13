"""Persistent worker for Python cells, in bubblewrap's namespaces or, where the host allows none, confined by Landlock;
JSON only across its pipe."""

import functools
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import time

WORKER = Path("/tmp/worker")  # Where the sandbox binds this file and the ones it needs.
WORKER_FILES = ("code_runner.py", "context_env.py", "halo.py")  # The files the worker is made of.
PYTHON = "/usr/bin/python3"  # The system interpreter the worker runs under.
# How a cell is confined: "bwrap" (namespaces: the host path) or "local" (Landlock, for a container that allows no namespace).
MODES = ("bwrap", "local")
ISOLATION = "bwrap"  # What the next CodeRunner uses; `settle` finds what a host allows.
DISK_LIMIT = 64 * 1024**2  # Bytes: the private /tmp, and the episode folder after each step.
START_ATTEMPTS = 3  # Tries to start a bubblewrap worker: under gVisor its loopback setup fails now and then, and a start made again goes through.
START_PAUSE = 1  # Seconds between those tries.
READY_SECONDS = 5  # How long a start waits for the worker's ready line.
BWRAP = "/usr/bin/bwrap"
OUTPUT_BYTES = 16384  # A cell's rendered output, including the cut notice, in bytes.


def folder_bytes(directory):
    """What the folder takes on disk: each entry's size or allocated blocks, at least 4 KiB. A symlink counts
    as itself, never followed. A folder it can't read raises, naming no path, since a hidden folder could hold anything."""
    def unreadable(error):
        from context_env import say
        raise ValueError(say("folder_unreadable"))
    entries = (os.lstat(os.path.join(root, name))
               for root, dirs, files in os.walk(directory, onerror=unreadable) for name in dirs + files)
    return sum(max(entry.st_size, 512 * entry.st_blocks, 4096) for entry in entries)


def render_output(result):
    from context_env import OBSERVATION_TEXT, listed, say
    chunks = [OBSERVATION_TEXT[stream].format(text=value) for stream, value in result["streams"]]
    if result.get("error"):
        chunks.append(OBSERVATION_TEXT["error"].format(**result["error"]))
    rendered = "\n".join(chunks) if chunks else OBSERVATION_TEXT["empty"]
    if result.get("unwritten"):  # A clean cell's edits that no write took: the cell says so.
        rendered += "\n" + say("unwritten", n=len(result["unwritten"]), calls=listed(result["unwritten"], 3))
    raw = rendered.encode()
    if len(raw) > OUTPUT_BYTES:
        keep = OUTPUT_BYTES // 2
        head, tail = raw[:keep].decode(errors="ignore"), raw[-keep:].decode(errors="ignore")
        marker = OBSERVATION_TEXT["cut"].format(removed=len(raw) - len((head + tail).encode()))
        head = head.encode()[:keep-len(marker.encode())].decode(errors="ignore")
        marker = OBSERVATION_TEXT["cut"].format(removed=len(raw) - len((head + tail).encode()))
        rendered = head + marker + tail
        while len(rendered.encode()) > OUTPUT_BYTES:
            head = head[:-1]
            marker = OBSERVATION_TEXT["cut"].format(removed=len(raw) - len((head + tail).encode()))
            rendered = head + marker + tail
    return rendered


def bubblewrap(directory, command, readonly=()):
    """The cells' namespace boundary, also used by one-shot code evaluators. Extra inputs are read-only mounts;
    only `directory` and the bounded private /tmp are writable. There is no network namespace shared with the host."""
    args = [BWRAP, "--unshare-all", "--die-with-parent", "--new-session",
            "--ro-bind", "/usr", "/usr",
            "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/sbin", "/sbin",
            "--proc", "/proc", "--remount-ro", "/proc",
            "--dev", "/dev", "--remount-ro", "/dev", "--size", str(DISK_LIMIT), "--tmpfs", "/tmp",
            "--clearenv", "--setenv", "LANG", "C.UTF-8"]
    for source, target in readonly:
        args += ["--ro-bind", str(source), str(target)]
    return args + ["--bind", str(Path(directory).resolve()), "/tmp/episode", "--remount-ro", "/",
                   "--chdir", "/tmp/episode", *command]


@functools.cache
def bwrap_version():
    """`bwrap --version`, read once per process: bubblewrap comes unpinned from the archive, so a row says which it ran with.
    None where it cannot be run."""
    try:
        return subprocess.run([BWRAP, "--version"], capture_output=True, text=True, timeout=10).stdout.strip() or None
    except (OSError, ValueError, subprocess.SubprocessError):  # A ValueError: output that does not decode.
        return None


def sandbox():
    """What a row says its cells ran in: the mode they settled on and, for bubblewrap, the installed version."""
    return {"mode": ISOLATION, "bwrap_version": bwrap_version() if ISOLATION == "bwrap" else None}


class CodeRunner:
    start_retries = 0  # The extra bubblewrap starts made in this process, settle's too, since `take_start_retries` last ran.

    @classmethod
    def take_start_retries(cls):
        taken, cls.start_retries = cls.start_retries, 0
        return taken

    def __init__(self, directory, isolation=None):
        directory = Path(directory).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory
        self.local = (isolation or ISOLATION) == "local"
        if self.local:  # The worker confines itself (`confine`) before it reads a cell; its group is the cell's.
            command = [PYTHON, "-I", "-S", "-B", str(Path(__file__).resolve()), "local"]
        else:
            python = os.path.realpath(PYTHON)  # Only /usr is bound: a link through /etc (update-alternatives) would dangle in it.
            if Path("/usr") not in Path(python).parents:
                raise RuntimeError(f"bubblewrap worker could not start: {PYTHON} is {python}, outside the /usr the sandbox binds")
            command = bubblewrap(directory, [python, "-I", "-S", "-B", str(WORKER / "code_runner.py")],
                                 [(Path(__file__).with_name(name).resolve(), WORKER / name) for name in WORKER_FILES])
        attempts = 1 if self.local else START_ATTEMPTS  # A bubblewrap start can fail transiently (gVisor's netlink); try again.
        for attempt in range(1, attempts + 1):
            # The start's stderr goes to a file read only if the start fails; the worker points its own fd 2 at /dev/null.
            with tempfile.TemporaryFile() as stderr:
                self.process = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                    cwd=directory, env={"LANG": "C.UTF-8"} if self.local else {}, start_new_session=self.local,
                    bufsize=0)
                if (select.select([self.process.stdout], [], [], READY_SECONDS)[0]
                        and self.process.stdout.readline() == b'{"ready": true}\n'):
                    break
                self.close()
                stderr.seek(0)
                reason = stderr.read(2000).decode(errors="replace").strip() or f"no ready line within {READY_SECONDS} s"
            if attempt < attempts:
                CodeRunner.start_retries += 1
                time.sleep(START_PAUSE)
        else:
            raise RuntimeError(f"{'local' if self.local else 'bubblewrap'} worker could not start: {reason}"
                               + (f" (after {attempts} attempts)" if attempts > 1 else ""))
        import context_env
        self.send(context_env.EDITS)  # The worker builds edit text too (offload frames, summaries).

    def send(self, value):
        self.process.stdin.write(json.dumps(value).encode() + b"\n")
        self.process.stdin.flush()

    def run(self, args, ctx):
        from context_env import say
        from halo import CELL_SECONDS
        timeout = max(1, min(CELL_SECONDS, args.get("timeout_seconds", CELL_SECONDS)))
        self.send({"code": args["code"], "context": ctx.dump()})
        deadline = time.monotonic() + timeout
        buffer = bytearray()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.process.stdout], [], [], remaining)[0]:
                self.close()
                raise TimeoutError(say("timeout"))
            chunk = self.process.stdout.read(65536)
            if not chunk:
                raise RuntimeError(say("worker_exited"))
            buffer.extend(chunk)
            if len(buffer) > 8_000_000:
                self.close()
                raise ValueError(say("too_large"))
            while b"\n" in buffer:
                line, _, rest = buffer.partition(b"\n")
                buffer = bytearray(rest)
                value = json.loads(line)
                if value.get("op") == "count":
                    self.send({"count": ctx.count(value["messages"])})
                else:
                    value["output"] = render_output(value)
                    if folder_bytes(self.directory) > DISK_LIMIT:
                        self.close()
                        raise ValueError(say("folder_full"))
                    return value

    def close(self):
        if self.process.poll() is None and self.local:
            os.killpg(self.process.pid, signal.SIGKILL)  # No namespace ends with the worker: what a cell started shares its group.
            self.process.wait()
        elif self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()


def settle(setting, directory):
    """The mode cells run in on this host: `setting` if it names one, else ("auto") the first of `MODES` whose worker
    starts in `directory`. A RuntimeError, naming why each mode failed, if none does."""
    reasons = []
    for mode in (setting,) if setting in MODES else MODES:
        try:
            CodeRunner(directory, mode).close()
            return mode
        except (RuntimeError, OSError) as error:  # An OSError: no such program, as when bubblewrap is not installed.
            reasons.append(str(error))
    raise RuntimeError("; ".join(reasons))


def confine(folder):
    """Landlock, for a host that allows no namespace. From here this process and every child of it read `/usr` (the
    system Python and its commands), the worker's own files, `/dev/null` and two random sources, and read and write
    `folder` (no device node): not the repository, the instance's answer, any other folder, or `/proc`, where the
    parent's environment is. A path walk is not restricted, so a `stat` still shows that a file is there. Where the kernel's
    ABI has them, TCP bind and connect are refused outright (ABI 4) and signals and abstract unix sockets stay inside the
    worker's own domain (ABI 6). It keeps the host's process ids. Raises where the kernel does not enforce Landlock."""
    import ctypes
    import struct
    libc = ctypes.CDLL(None, use_errno=True)

    def checked(result):
        if result < 0:
            raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
        return result
    # Access rights: execute 1, write 2, read 4, list 8, remove, make and link up to 0x1fff, then refer 0x2000
    # (kernel ABI 2) and truncate 0x4000 (ABI 3). ABI 5's ioctl on a device (0x8000) is not handled. The rest are, so only
    # what is granted is allowed.
    abi = checked(libc.syscall(444, None, 0, 1))  # landlock_create_ruleset: its version
    handled = 0x1fff | 0x2000 * (abi >= 2) | 0x4000 * (abi >= 3)
    attributes = struct.pack("QQQ", handled, 3 * (abi >= 4), 3 * (abi >= 6))  # Then TCP bind and connect; sockets and signals.
    ruleset = checked(libc.syscall(444, attributes, len(attributes), 0))
    files = [str(Path(__file__).with_name(name).resolve()) for name in WORKER_FILES]
    nodes = 0x40 | 0x800  # Making a character or a block device: a folder of a cell is no place for one.
    for path, rights in (("/usr", 0x1 | 0x4 | 0x8), (folder, handled & ~nodes), ("/dev/null", 0x2 | 0x4 | 0x4000),
                         ("/dev/zero", 0x4), ("/dev/urandom", 0x4), *((name, 0x4) for name in files)):
        try:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except FileNotFoundError:
            continue
        checked(libc.syscall(445, ruleset, 1, struct.pack("=Qi", rights & handled, fd), 0))  # landlock_add_rule: beneath `path`
        os.close(fd)
    checked(libc.prctl(38, 1, 0, 0, 0))  # No new privileges, which landlock_restrict_self requires
    checked(libc.syscall(446, ruleset, 0))
    os.close(ruleset)


def worker(local):
    import contextlib
    import io
    import linecache
    import resource
    import traceback
    from types import ModuleType
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from context_env import Context, apply_edits, say
    if local:  # After every import: nothing but the folder is a path it can open again.
        confine(os.getcwd())
    channel_in, channel_out = os.fdopen(os.dup(0), encoding="utf-8"), os.fdopen(os.dup(1), "w", encoding="utf-8")
    with open("/dev/null", "r+") as sink:  # Cells and their children read EOF, not the channel.
        for fd in (0, 1, 2):
            os.dup2(sink.fileno(), fd)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024**2, 512 * 1024**2))
    if not local:  # Outside a namespace the limit counts every process of the user, the parent's too.
        resource.setrlimit(resource.RLIMIT_NPROC, (16, 16))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))

    def send(value):
        channel_out.write(json.dumps(value) + "\n")
        channel_out.flush()

    def count(messages):
        send({"op": "count", "messages": messages})
        return json.loads(channel_in.readline())["count"]

    module = ModuleType("context_tools")
    holder = [None]
    module.self_context = lambda: holder[0]
    sys.modules["context_tools"] = module
    namespace = {"context_tools": module, "__name__": "__run_code__"}

    class Output(io.StringIO):
        def __init__(self, stream, events):
            super().__init__()
            self.stream, self.events = stream, events

        def write(self, value):
            if self.tell() + len(value) > 524288:
                raise ValueError(say("stream_bound"))
            if self.events and self.events[-1][0] == self.stream:
                self.events[-1][1] += value
            else:
                self.events.append([self.stream, value])
            return super().write(value)

    send({"ready": True})
    apply_edits(json.loads(channel_in.readline()))
    for cell_number, line in enumerate(channel_in, 1):
        request = json.loads(line)
        filename = f"<run_code:{cell_number}>"
        linecache.cache[filename] = (len(request["code"]), None, request["code"].splitlines(keepends=True), filename)
        loaded = Context.load(request["context"], count)
        if holder[0] is None:
            holder[0] = loaded
        else:
            holder[0].__dict__.update(loaded.__dict__)
        ctx = holder[0]
        events = []
        stdout, stderr = Output("stdout", events), Output("stderr", events)
        failure = None
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                exec(compile(request["code"], filename, "exec"), namespace)
            except BaseException as error:
                frames = traceback.extract_tb(error.__traceback__)
                frames[:] = [frame for frame in frames if frame.filename.startswith("<run_code:")]
                if isinstance(error, SyntaxError) and error.filename == filename:
                    error.filename = "<run_code>"
                    frames.append(traceback.FrameSummary(filename, error.lineno, "<module>", line=error.text))
                for frame in frames:
                    frame.filename = "<run_code>"
                failure = {"name": type(error).__name__, "value": str(error),
                    "traceback lines joined by newline": "".join(frames.format()).rstrip()}
                ctx.pending = None  # failed cells never apply half an edit
        send({"streams": events, "stdout": stdout.getvalue(), "stderr": stderr.getvalue(),
              "error": failure, "is_error": failure is not None,
              "unwritten": ctx.unwritten() if failure is None else [],
              "pending": None if ctx.pending is None else [m.dict() for m in ctx.pending],
              "allow_loss": True})  # the worker's write already checked consent


if __name__ == "__main__":
    if Path(__file__).resolve() != WORKER / "code_runner.py" and sys.argv[1:] != ["local"]:
        sys.exit(f"code_runner.py is the sandbox's worker and runs only from {WORKER}, or confined, as `local`")
    worker(sys.argv[1:] == ["local"])
