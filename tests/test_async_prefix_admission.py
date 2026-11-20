"""Archive #37-49/#127/#128/#163/#183/#184: preserve the native receive boundary.

These tests compile the real Ascend schedule source on the host. They verify
the sole guard edit and reversible plugin registration, not device execution.
Native Scheduler.schedule:720 supplies the receive-only admission contract.
"""
import ast
import builtins
import copy
import inspect
import linecache
from pathlib import Path
from types import SimpleNamespace as NS
import uuid

import pytest

from oscar_ascend import plugin
from oscar_ascend.integration import async_prefix_admission as repair_module
from oscar_ascend.integration.async_prefix_admission import (
    AsyncPrefixAdmissionError, repair_async_prefix_admission)


NATIVE = Path(__file__).resolve().parents[1] / (
    "references/vllm-ascend/vllm_ascend/patch/platform/patch_balance_schedule.py")
MODULE = "vllm_ascend.patch.platform.patch_balance_schedule"


def _waiting_guard(function):
    return next(node for node in ast.walk(function) if isinstance(node, ast.If)
                and node.body and isinstance(node.body[0], ast.Assign)
                and isinstance(node.body[0].value, ast.Call)
                and isinstance(node.body[0].value.func, ast.Attribute)
                and node.body[0].value.func.attr == "_mamba_block_aligned_split"
                and len(node.body[0].value.args) == 4)


def _native_class(monkeypatch, mutate=None):
    source = ast.parse(NATIVE.read_text())
    cls = next(node for node in source.body if isinstance(node, ast.ClassDef)
               and node.name == "BalanceScheduler")
    function = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                    and node.name == "schedule")
    if mutate is not None:
        mutate(function)
    cls.body = [function]
    cls.bases = [ast.Name(id="Parent", ctx=ast.Load())]
    module = ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")], level=0), cls], type_ignores=[])
    filename = str(NATIVE)
    if mutate is not None:
        text = ast.unparse(ast.fix_missing_locations(module)) + "\n"
        filename = f"<oscar-scheduler-shape-{uuid.uuid4().hex}>"
        monkeypatch.setitem(linecache.cache, filename,
                            (len(text), None, text.splitlines(keepends=True), filename))
        module = ast.parse(text)
    class Parent:
        def schedule(self, *args, **kwargs):
            return "native-parent", args, kwargs
    default_calls = []
    def make_default():
        result = object()
        default_calls.append(result)
        return result
    namespace = {"Parent": Parent, "vllm_version_is": lambda version: True,
                 "make_default": make_default, "default_calls": default_calls,
                 "__name__": "host_ascend_schedule"}
    exec(compile(ast.fix_missing_locations(module), filename, "exec"), namespace)
    return namespace["BalanceScheduler"]


@pytest.fixture(autouse=True)
def clean_registry():
    plugin.unregister()
    yield
    plugin.unregister()


def test_actual_native_method_only_changes_waiting_guard(monkeypatch):
    cls = _native_class(monkeypatch)
    original = cls.schedule
    before = ast.parse(NATIVE.read_text())
    function = next(node for node in ast.walk(before)
                    if isinstance(node, ast.ClassDef) and node.name == "BalanceScheduler")
    function = next(node for node in function.body
                    if isinstance(node, ast.FunctionDef) and node.name == "schedule")
    compiled = []
    def capture(tree, *args, **kwargs):
        if isinstance(tree, ast.Module) and any(isinstance(node, ast.ClassDef)
                and node.name == "_OscarScheduleRepair" for node in tree.body):
            compiled.append(copy.deepcopy(tree.body[0].body[0]))
        return builtins.compile(tree, *args, **kwargs)
    monkeypatch.setattr(repair_module, "compile", capture, raising=False)
    fixed = repair_async_prefix_admission(original)
    assert len(compiled) == 1
    guard = _waiting_guard(compiled[0])
    assert ast.unparse(guard.test) == "self.need_mamba_block_aligned_split and (not load_kv_async)"
    # Every statement, including RUNNING alignment, zero-token break, source
    # page allocation and P no-preemption policy, is otherwise the native AST.
    guard.test = copy.deepcopy(_waiting_guard(function).test)
    assert ast.dump(compiled[0]) == ast.dump(function)
    assert original is cls.__dict__["schedule"]
    assert fixed is not original
    assert repair_async_prefix_admission(fixed) is fixed


def test_real_super_closure_globals_and_signature_are_preserved(monkeypatch):
    cls = _native_class(monkeypatch)
    original = cls.schedule
    original.custom_marker = object()
    fixed = repair_async_prefix_admission(original)
    assert fixed.__globals__ is original.__globals__
    assert fixed.__closure__ is original.__closure__
    assert fixed.__defaults__ is original.__defaults__
    assert fixed.__annotations__ == original.__annotations__
    assert fixed.custom_marker is original.custom_marker
    assert inspect.signature(fixed) == inspect.signature(original)
    assert fixed.__code__.co_freevars == original.__code__.co_freevars == ("__class__",)
    child = type("Child", (cls,), {})()
    child._balance_enabled = child._disable_preemption = False
    assert fixed(child) == original(child) == ("native-parent", (), {})
    original.__globals__["vllm_version_is"] = lambda version: False
    assert fixed(child, True) == original(child, True) == ("native-parent", (True,), {})


def test_default_and_annotation_expressions_are_not_executed_again(monkeypatch):
    def mutate(function):
        function.args.defaults = [ast.Call(func=ast.Name(id="make_default", ctx=ast.Load()), args=[], keywords=[])]
    cls = _native_class(monkeypatch, mutate)
    original = cls.schedule
    # Native annotations include SchedulerOutput, absent from the synthetic
    # globals. Compiling the repair must not evaluate that annotation.
    fixed = repair_async_prefix_admission(original)
    assert fixed.__defaults__ is original.__defaults__
    assert fixed.__kwdefaults__ is original.__kwdefaults__
    assert original.__globals__["default_calls"] == list(original.__defaults__)
    assert "SchedulerOutput" not in original.__globals__


def _already_fixed(function):
    guard = _waiting_guard(function)
    guard.test = ast.parse("self.need_mamba_block_aligned_split and not load_kv_async", mode="eval").body


def test_upstream_fixed_method_keeps_identity_and_no_plugin_patch(monkeypatch, capsys):
    cls = _native_class(monkeypatch, _already_fixed)
    original = cls.schedule
    assert repair_async_prefix_admission(original) is original
    monkeypatch.setattr(plugin, "_offload_configured", lambda: True)
    plugin._callbacks[MODULE](NS(BalanceScheduler=cls))
    assert cls.schedule is original
    assert not plugin._patches
    assert not capsys.readouterr().out


@pytest.mark.parametrize("mutation", ["duplicate", "different_call", "zero_body", "predicate", "async_count"])
def test_unknown_or_ambiguous_source_fails_explicitly(monkeypatch, mutation):
    def mutate(function):
        guard = _waiting_guard(function)
        if mutation == "duplicate":
            function.body.append(ast.While(test=ast.Constant(value=False),
                body=[copy.deepcopy(guard)], orelse=[]))
        elif mutation == "different_call":
            guard.body[0].value.args[-1] = ast.Name(id="other_count", ctx=ast.Load())
        elif mutation == "zero_body":
            guard.body[1].body = [ast.Pass()]
        elif mutation == "predicate":
            guard.test = ast.parse("self.need_mamba_block_aligned_split or load_kv_async", mode="eval").body
        else:
            receive = next(node for node in ast.walk(function) if isinstance(node, ast.If)
                           and isinstance(node.test, ast.Name) and node.test.id == "load_kv_async"
                           and isinstance(node.body[0], ast.Assert))
            receive.body[1].value = ast.Constant(value=1)
    cls = _native_class(monkeypatch, mutate)
    original = cls.schedule
    with pytest.raises(AsyncPrefixAdmissionError):
        repair_async_prefix_admission(original)
    assert cls.schedule is original


def test_callback_repairs_once_and_unregister_restores_descriptor(monkeypatch, capsys):
    cls = _native_class(monkeypatch)
    original = cls.__dict__["schedule"]
    monkeypatch.setattr(plugin, "_offload_configured", lambda: True)
    callback = plugin._callbacks[MODULE]
    module = NS(BalanceScheduler=cls)
    callback(module)
    fixed = cls.__dict__["schedule"]
    callback(module)
    assert cls.__dict__["schedule"] is fixed and fixed is not original
    assert len(plugin._patches) == 1
    assert capsys.readouterr().out.count("ASYNC_PREFIX_ADMISSION_FIX") == 1
    plugin.unregister()
    assert cls.__dict__["schedule"] is original


def test_callback_with_offload_disabled_leaves_original_untouched(monkeypatch):
    cls = _native_class(monkeypatch)
    original = cls.schedule
    monkeypatch.setattr(plugin, "_offload_configured", lambda: False)
    plugin._callbacks[MODULE](NS(BalanceScheduler=cls))
    assert cls.schedule is original and not plugin._patches


def test_callback_does_not_overwrite_another_patch(monkeypatch):
    cls = _native_class(monkeypatch)
    monkeypatch.setattr(plugin, "_offload_configured", lambda: True)
    callback = plugin._callbacks[MODULE]
    module = NS(BalanceScheduler=cls)
    callback(module)
    owned = cls.schedule
    try:
        cls.schedule = lambda self: None
        with pytest.raises(plugin.OscarHookConflictError, match="changed after OSCAR"):
            callback(module)
    finally:
        cls.schedule = owned


@pytest.mark.parametrize("repair_first", [False, True])
def test_request_window_hook_conflict_is_explicit_in_either_order(monkeypatch, repair_first):
    cls = _native_class(monkeypatch)
    cls._preempt_request = lambda self, request, timestamp: None
    monkeypatch.setattr(plugin, "_offload_configured", lambda: True)
    monkeypatch.setattr(plugin, "_request_windows_configured", lambda: True)
    repair = lambda: plugin._callbacks[MODULE](NS(BalanceScheduler=cls))
    windows = lambda: plugin._patch_request_window_scheduler(NS(Scheduler=cls))
    first, second = (repair, windows) if repair_first else (windows, repair)
    first()
    installed = cls.schedule
    with pytest.raises(plugin.OscarHookConflictError, match="conflicts with"):
        second()
    assert cls.schedule is installed
