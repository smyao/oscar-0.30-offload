"""Archive #185/#140: SDK C-signal ownership at real process boundaries.

These host subprocesses reproduce a C disposition replacing Python's handler
without updating getsignal(). They are neither MemCache/NPU tests nor evidence
that a device shutdown completed. The native backend is an import-bound stub;
the production transport factory and signal restoration context are real.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import textwrap

import pytest


ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX C signal dispositions required")


PREAMBLE = r'''
import atexit, ctypes, importlib.abc, importlib.util, json, os, signal, sys
from types import ModuleType, SimpleNamespace
from oscar_ascend.offload import transport as module

libc = ctypes.CDLL(None, use_errno=True)
libc.signal.argtypes = (ctypes.c_int, ctypes.c_void_p)
libc.signal.restype = ctypes.c_void_p
exit_signals = (signal.SIGINT, signal.SIGTERM)
if hasattr(signal, "SIGHUP"):
    exit_signals += (signal.SIGHUP,)
seen = []
handlers = {}
for signum in exit_signals:
    def handler(received, frame):
        seen.append(received)
    handlers[signum] = handler
    signal.signal(signum, handler)
other_seen = []
def other_handler(received, frame):
    other_seen.append(received)
signal.signal(signal.SIGUSR1, other_handler)

def native_ignore():
    # Like SDK sigaction, this changes the kernel's disposition behind
    # Python's handler cache. No Python signal.signal calls in this function.
    for signum in exit_signals:
        previous = libc.signal(signum, ctypes.c_void_p(int(signal.SIG_IGN)))
        assert previous != ctypes.c_void_p(-1).value
        assert signal.getsignal(signum) is handlers[signum]
        before = len(seen)
        os.kill(os.getpid(), signum)
        assert len(seen) == before, "native ignore did not replace actual handler"

def assert_restored():
    for signum in exit_signals:
        assert signal.getsignal(signum) is handlers[signum]
        before = len(seen)
        os.kill(os.getpid(), signum)
        assert seen[before:] == [signum], "cached handler was not restored in the kernel"
    assert signal.getsignal(signal.SIGUSR1) is other_handler
    os.kill(os.getpid(), signal.SIGUSR1)
    assert other_seen == [signal.SIGUSR1]
'''


FACTORY_CASE = r'''
mode, stage, outcome = sys.argv[1:]
effects = []
native_overwrites = []
closes = []

def effect(name):
    effects.append(name)
    if name != stage:
        return
    native_ignore()
    native_overwrites.append(name)
    # A real SDK may register resource cleanup even if initialization fails.
    # The preservation context must leave this independently registered exit
    # callback intact; its output is checked after interpreter shutdown.
    atexit.register(lambda: print("SDK_ATEXIT_PRESERVED", flush=True))
    if outcome == "runtime":
        raise RuntimeError("sdk injected failure")
    if outcome == "system_exit":
        raise SystemExit(37)

class Store:
    def close(self):
        closes.append("store")

class Backend:
    def __init__(self, parallel, local_rank=None, lazy_init=False):
        assert parallel == "parallel"
        assert local_rank == 3 and lazy_init is False
        effect("construct")
        self.store = Store()
    @classmethod
    def create_scheduler_client(cls, parallel):
        assert parallel == "parallel"
        effect("construct")
        backend = cls.__new__(cls)
        backend.store = Store()
        return backend
    def ensure_initialized(self):
        effect("ensure")
    def set_device(self):
        effects.append("set_device")

name = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend"
parts = name.split(".")
for length in range(1, len(parts)):
    package_name = ".".join(parts[:length])
    package = ModuleType(package_name)
    package.__path__ = []
    sys.modules[package_name] = package

class NativeBackendLoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname == name:
            return importlib.util.spec_from_loader(fullname, self)
    def create_module(self, spec):
        return None
    def exec_module(self, imported):
        effect("import")
        imported.MemcacheBackend = Backend
sys.meta_path.insert(0, NativeBackendLoader())

class Watchdog:
    def __init__(self, timeout):
        pass
    def run(self, operation, callback):
        return callback()
    def close(self):
        closes.append("watchdog")
# Group-stop watchdog behavior has a separate real-subprocess test. This stub
# isolates only initialization's C handler side effects, without SDK/NPU state.
module._DeadlineWatchdog = Watchdog

result = None
caught = None
try:
    if mode == "backend":
        backend = Backend.__new__(Backend)
        backend.store = Store()
        result = module.StrictMemcacheTransport.from_backend(backend)
    else:
        result = module.StrictMemcacheTransport.from_vllm_config(
            SimpleNamespace(parallel_config="parallel"),
            scheduler=mode == "scheduler", local_rank=3)
except BaseException as error:
    caught = error
if outcome == "success":
    assert caught is None, repr(caught)
    assert result.scheduler == (mode == "scheduler")
else:
    assert isinstance(caught, RuntimeError if outcome == "runtime" else SystemExit), repr(caught)
    if outcome == "system_exit":
        assert caught.code == 37
    else:
        assert str(caught) == "sdk injected failure"
assert native_overwrites == [stage], (effects, native_overwrites)
assert_restored()
if result is not None:
    result.close()
    result.close()
    assert closes == ["store", "watchdog"], closes
print(json.dumps({"mode": mode, "stage": stage, "outcome": outcome,
                  "delivered": seen, "restored": True, "effects": effects}), flush=True)
'''


def run_child(program: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(program), *args],
        cwd=ROOT, capture_output=True, text=True, timeout=15,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
    )


@pytest.mark.parametrize("mode,stage", [
    (mode, stage) for mode in ("worker", "scheduler")
    for stage in ("import", "construct", "ensure")
] + [("backend", "ensure")])
@pytest.mark.parametrize("outcome", ("success", "runtime", "system_exit"))
def test_factory_restores_real_c_dispositions_and_preserves_sdk_atexit(mode, stage, outcome):
    child = run_child(PREAMBLE + FACTORY_CASE, mode, stage, outcome)
    assert child.returncode == 0, child.stdout + child.stderr
    lines = child.stdout.splitlines()
    assert lines[-1] == "SDK_ATEXIT_PRESERVED"
    assert lines.count("SDK_ATEXIT_PRESERVED") == 1
    report = json.loads(lines[0])
    assert report["restored"] is True
    assert report["delivered"] == [signal.SIGINT, signal.SIGTERM, signal.SIGHUP]


@pytest.mark.parametrize("initial", ("default", "ignore"))
def test_original_default_and_ignore_are_restored_as_kernel_dispositions(initial):
    child = run_child(PREAMBLE + r'''
initial = signal.SIG_DFL if sys.argv[1] == "default" else signal.SIG_IGN
signal.signal(signal.SIGTERM, initial)
with module._preserve_exit_signal_handlers():
    replacement = signal.SIG_IGN if initial == signal.SIG_DFL else signal.SIG_DFL
    libc.signal(signal.SIGTERM, ctypes.c_void_p(int(replacement)))
    assert signal.getsignal(signal.SIGTERM) == initial
os.kill(os.getpid(), signal.SIGTERM)
print("IGNORED_AFTER_RESTORE", flush=True)
''', initial)
    if initial == "default":
        assert child.returncode == -signal.SIGTERM, child.stdout + child.stderr
        assert "IGNORED_AFTER_RESTORE" not in child.stdout
    else:
        assert child.returncode == 0, child.stdout + child.stderr
        assert child.stdout.strip() == "IGNORED_AFTER_RESTORE"


def test_factories_reject_nonmain_thread_before_import_or_sdk_initialization():
    child = run_child(PREAMBLE + r'''
from threading import Thread
calls, errors = [], []
class Backend:
    store = object()
    def ensure_initialized(self):
        calls.append("initialized")
def create(mode):
    try:
        if mode == "backend":
            module.StrictMemcacheTransport.from_backend(Backend())
        else:
            module.StrictMemcacheTransport.from_vllm_config(SimpleNamespace(parallel_config=None))
    except BaseException as error:
        errors.append(error)
for mode in ("backend", "worker"):
    thread = Thread(target=create, args=(mode,))
    thread.start()
    thread.join(timeout=2)
    assert not thread.is_alive()
assert calls == []
assert len(errors) == 2
assert all(isinstance(error, module.TransferError) and "main thread" in str(error) for error in errors), errors
assert_restored()
print("THREAD_GUARD_PASSED", flush=True)
''')
    assert child.returncode == 0, child.stdout + child.stderr
    assert child.stdout.strip() == "THREAD_GUARD_PASSED"


def test_unknown_native_handler_is_rejected_before_the_protected_body():
    child = run_child(PREAMBLE + r'''
original = signal.getsignal
signal.getsignal = lambda signum: None if signum == signal.SIGTERM else original(signum)
entered = False
try:
    try:
        with module._preserve_exit_signal_handlers():
            entered = True
    except module.TransferError as error:
        assert "unknown native exit signal handler" in str(error)
    else:
        raise AssertionError("unknown native handler was accepted")
finally:
    signal.getsignal = original
assert not entered
assert_restored()
print("UNKNOWN_HANDLER_REJECTED", flush=True)
''')
    assert child.returncode == 0, child.stdout + child.stderr
    assert child.stdout.strip() == "UNKNOWN_HANDLER_REJECTED"
