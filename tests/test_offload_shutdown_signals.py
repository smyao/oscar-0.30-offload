"""Archive #185/#37--49/#140: real host signals, never SDK/NPU evidence.

Every owner below gets a new session before any group signal is sent. The
SDK-shaped store records cleanup only; no device, network store or buffers are
accessed. Production queue, transport and watchdog processes execute unchanged.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

import pytest


ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX process-group signals")

OWNER = r'''
import ctypes, json, os, signal, sys, threading, time
from oscar_ascend.offload.async_load import AsyncLoadQueue
from oscar_ascend.offload.transport import StrictMemcacheTransport, _DeadlineWatchdog

mode = sys.argv[1]
events, seen = [], []
stopping = threading.Event()
released = threading.Event()
entered = threading.Event()

def stop(signum, frame):
    seen.append(signum)
    # Native WorkerProc's one-shot rule: only the first stop interrupts main.
    if not stopping.is_set():
        stopping.set()
        raise SystemExit(0)

signal.signal(signal.SIGINT, stop)
signal.signal(signal.SIGTERM, stop)
watchdog = _DeadlineWatchdog(1.0 if mode == 'hung_close' else 5.0)

def report(kind, **data):
    print(json.dumps(dict(kind=kind, **data)), flush=True)

if mode == 'owner_exit':
    report('ready', owner=os.getpid(), group=os.getpgrp(),
           watchdog=watchdog.process.pid, watchdog_group=os.getpgid(watchdog.process.pid))
    if sys.stdin.readline().strip() != 'exit':
        raise RuntimeError('expected explicit owner exit command')
    os._exit(23)  # No Python destructors or explicit watchdog.close().

class Store:
    def register_buffer(self, address, size):
        events.append('register')
        return 0
    def unregister_buffer(self, address, size):
        assert queue.drained and (mode != 'drain' or 'read_done' in events)
        assert len(transport._owners) == 1
        events.append('unregister')
        return 0
    def close(self):
        events.append('store.close')
        if mode == 'hung_close':
            report('sdk_close')
            # PyDLL retains the GIL, as a native blocking SDK close may do.
            # Only the separate watchdog process can enforce its deadline.
            native_sleep = ctypes.PyDLL(None).sleep
            native_sleep.argtypes = [ctypes.c_uint]
            native_sleep.restype = ctypes.c_uint
            native_sleep(10)

transport = StrictMemcacheTransport(Store(), _watchdog=watchdog)
transport.register_buffers([(0x200000, 32)], owners=[object()])
queue = AsyncLoadQueue()

def read():
    entered.set()
    if not released.wait(8):
        raise RuntimeError('test failed to release its fake read')
    events.append('read_done')

def receive_release():
    if sys.stdin.readline().strip() == 'release':
        released.set()

if mode == 'drain':
    queue.submit(('request', 1), read)
    if not entered.wait(2):
        raise RuntimeError('fake read did not enter')
    threading.Thread(target=receive_release, daemon=True).start()

try:
    report('ready', owner=os.getpid(), group=os.getpgrp(),
           watchdog=watchdog.process.pid, watchdog_group=os.getpgid(watchdog.process.pid))
    while True:
        signal.pause()
finally:
    report('draining')
    queue.shutdown()
    transport.close()
    # Native teardown may be requested more than once; SDK cleanup stays once.
    queue.shutdown()
    transport.close()
    report('done', events=events, seen=seen, drained=queue.drained,
           closed=transport._closed, owners_retained=bool(transport._owners),
           watchdog_exit=watchdog.process.returncode)
'''


def _running(pid: int) -> bool:
    """A reparented zombie has exited; it is no longer executing a watchdog."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # Linux container PID 1 may not immediately reap an orphan. Read only this
    # known test child's entry; macOS has no /proc and normally reaps promptly.
    stat = Path(f"/proc/{pid}/stat")
    try:
        return stat.read_text().rsplit(")", 1)[1].strip().split()[0] != "Z"
    except FileNotFoundError:
        return True


def _wait_stopped(pid: int, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _running(pid):
            return True
        time.sleep(0.02)
    return not _running(pid)


class Owner:
    def __init__(self, mode: str):
        self.process = subprocess.Popen(
            [sys.executable, "-u", "-c", OWNER, mode], cwd=ROOT,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True, bufsize=0,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.pending = b""
        self.watchdog_pid = None
        self.watchdog_group = None

    def event(self, expected: str, timeout: float = 4.0):
        deadline = time.monotonic() + timeout
        while b"\n" not in self.pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(f"owner did not report {expected!r} before deadline")
            readable, _, _ = select.select([self.process.stdout], [], [], remaining)
            if not readable:
                continue
            chunk = os.read(self.process.stdout.fileno(), 65536)
            if not chunk:
                raise AssertionError(f"owner exited before reporting {expected!r}")
            self.pending += chunk
        line, self.pending = self.pending.split(b"\n", 1)
        value = json.loads(line)
        if value.get("kind") == "ready":
            self.watchdog_pid = value["watchdog"]
            self.watchdog_group = value["watchdog_group"]
        assert value["kind"] == expected, value
        return value

    def signal_group(self, signum: int):
        assert self.process.poll() is None
        # Never signal pytest's process group or an inherited interactive shell.
        assert os.getpgid(self.process.pid) == self.process.pid != os.getpgrp()
        os.killpg(self.process.pid, signum)

    def send(self, text: str):
        self.process.stdin.write(text.encode() + b"\n")

    def finish(self, timeout: float = 4.0):
        stdout, stderr = self.process.communicate(timeout=timeout)
        return self.process.returncode, self.pending + stdout, stderr

    def cleanup(self):
        if self.process.poll() is None:
            assert os.getpgid(self.process.pid) == self.process.pid != os.getpgrp()
            os.killpg(self.process.pid, signal.SIGKILL)
        try:
            self.process.communicate(timeout=3)
        except subprocess.TimeoutExpired:
            # A failed test must also reap its isolated guard, never another job.
            self._kill_owned_guard()
            self.process.communicate(timeout=3)
        if self.watchdog_pid is not None and not _wait_stopped(self.watchdog_pid):
            self._kill_owned_guard()
            assert _wait_stopped(self.watchdog_pid)

    def _kill_owned_guard(self):
        if self.watchdog_pid is None or not _running(self.watchdog_pid):
            return
        # The PID and its session/group were reported directly by our owner,
        # never discovered by a process-name search or a machine-wide scan.
        assert os.getpgid(self.watchdog_pid) == self.watchdog_group
        os.kill(self.watchdog_pid, signal.SIGKILL)


@pytest.mark.parametrize("stop_signal", [signal.SIGINT, signal.SIGTERM])
def test_group_stop_drains_then_closes_once_despite_repeated_stop(stop_signal):
    owner = Owner("drain")
    try:
        ready = owner.event("ready")
        owner.signal_group(stop_signal)
        owner.event("draining")
        owner.signal_group(stop_signal)
        owner.send("release")
        done = owner.event("done")
        code, stdout, stderr = owner.finish()
        assert code == 0, (code, stdout, stderr)
        assert done["events"] == ["register", "read_done", "unregister", "store.close"]
        assert done["seen"] == [stop_signal, stop_signal]
        assert done["drained"] and done["closed"] and not done["owners_retained"]
        assert done["watchdog_exit"] == 0
        assert ready["watchdog_group"] != ready["group"]
        assert _wait_stopped(ready["watchdog"])
    finally:
        owner.cleanup()


@pytest.mark.parametrize("stop_signal", [signal.SIGINT, signal.SIGTERM])
def test_group_stop_retains_fatal_deadline_for_hung_sdk_close(stop_signal):
    owner = Owner("hung_close")
    try:
        ready = owner.event("ready")
        owner.signal_group(stop_signal)
        owner.event("draining")
        owner.event("sdk_close")
        code, stdout, stderr = owner.finish()
        assert code == -signal.SIGKILL, (code, stdout, stderr)
        assert b"OSCAR memcache store.close exceeded its SDK deadline" in stderr
        assert b'"kind": "done"' not in stdout
        assert _wait_stopped(ready["watchdog"])
    finally:
        owner.cleanup()


def test_abnormal_owner_exit_closes_pipe_and_detached_watchdog_exits_naturally():
    owner = Owner("owner_exit")
    try:
        ready = owner.event("ready")
        owner.send("exit")
        code, stdout, stderr = owner.finish()
        assert code == 23, (code, stdout, stderr)
        assert ready["watchdog_group"] != ready["group"]
        assert _wait_stopped(ready["watchdog"])
        assert b"FATAL" not in stderr
    finally:
        owner.cleanup()
