"""Repair Ascend's copied WAITING admission guard without replacing its policy.

Archive #37-49/#127/#128: asynchronous restores retain native page ownership;
#163: zero scheduled tokens mean receive-only, never a fabricated GDN forward;
#183: external prefix hits remain real restores, not silent recomputation.
#184: the reported P stall is distinct from the host reproduction below.
Reference: vLLM Scheduler.schedule skips Mamba splitting for load_kv_async
(references/vllm/vllm/v1/core/sched/scheduler.py:720). Ascend's BalanceScheduler
copy lacks that guard even when selected solely by the P-node no-preemption
policy. Transform only that condition; never edit the installed native files.
"""
from __future__ import annotations

import ast
import __future__
import functools
import inspect
import textwrap
from types import CodeType, FunctionType
from weakref import WeakSet


class AsyncPrefixAdmissionError(RuntimeError):
    """The installed scheduler does not expose the verified repair seam."""


_repaired = WeakSet()


def is_async_prefix_admission_repaired(function):
    """Identify our exact function for reversible hook conflict detection."""
    return isinstance(function, FunctionType) and function in _repaired


def _same(node, expression):
    return ast.dump(node, include_attributes=False) == ast.dump(
        ast.parse(expression, mode="eval").body, include_attributes=False)


def _statement_lists(node):
    for _, value in ast.iter_fields(node):
        if isinstance(value, list):
            if value and all(isinstance(item, ast.stmt) for item in value):
                yield value
            for item in value:
                if isinstance(item, ast.AST):
                    yield from _statement_lists(item)
        elif isinstance(value, ast.AST):
            yield from _statement_lists(value)


def _waiting_guard(function):
    calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute)
             and node.func.attr == "_mamba_block_aligned_split"]
    expected_calls = (
        "self._mamba_block_aligned_split(request, num_new_tokens)",
        "self._mamba_block_aligned_split(request, num_new_tokens, "
        "num_new_local_computed_tokens, num_external_computed_tokens)",
    )
    if len(calls) != 2 or any(sum(_same(call, expected) for call in calls) != 1
                              for expected in expected_calls):
        raise AsyncPrefixAdmissionError("expected exactly the RUNNING and WAITING Mamba split calls")
    candidates = []
    for statements in _statement_lists(function):
        for index, node in enumerate(statements):
            if not isinstance(node, ast.If) or not node.body:
                continue
            assignment = node.body[0]
            if (not isinstance(assignment, ast.Assign)
                    or len(assignment.targets) != 1
                    or not isinstance(assignment.targets[0], ast.Name)
                    or assignment.targets[0].id != "num_new_tokens"
                    or not _same(assignment.value, expected_calls[1])):
                continue
            candidates.append((statements, index, node))
    if len(candidates) != 1:
        raise AsyncPrefixAdmissionError("expected one unambiguous WAITING Mamba split guard")
    statements, index, guard = candidates[0]
    if (len(guard.body) != 2 or guard.orelse
            or not isinstance(guard.body[1], ast.If)):
        raise AsyncPrefixAdmissionError("unexpected WAITING Mamba split body")
    zero = guard.body[1]
    if (not _same(zero.test, "num_new_tokens == 0") or zero.orelse
            or len(zero.body) != 1 or not isinstance(zero.body[0], ast.Break)):
        raise AsyncPrefixAdmissionError("unexpected WAITING zero-token boundary")
    previous = statements[index - 1] if index else None
    if (not isinstance(previous, ast.If) or not _same(previous.test, "load_kv_async")
            or not previous.orelse or len(previous.body) != 2
            or not isinstance(previous.body[0], ast.Assert)
            or not _same(previous.body[0].test, "num_external_computed_tokens > 0")
            or ast.dump(previous.body[1], include_attributes=False)
            != ast.dump(ast.parse("num_new_tokens = 0").body[0], include_attributes=False)):
        raise AsyncPrefixAdmissionError("WAITING guard lost its receive-only async branch")
    if not (_same(guard.test, "self.need_mamba_block_aligned_split")
            or _same(guard.test, "self.need_mamba_block_aligned_split and not load_kv_async")):
        raise AsyncPrefixAdmissionError("unrecognized WAITING Mamba split condition")
    return guard


def repair_async_prefix_admission(original):
    """Return the minimally repaired function, or the already-correct original.

    Compile, but do not execute, a synthetic class containing the native method.
    This recreates its zero-argument ``super`` code cell; FunctionType then uses
    the ORIGINAL globals and closure, including the actual BalanceScheduler
    class. Native policies, defaults, annotations and descriptors are preserved.
    Unsupported source shapes fail explicitly instead of installing a guess.
    """
    if not isinstance(original, FunctionType):
        raise AsyncPrefixAdmissionError("scheduler schedule must be a Python function")
    if original in _repaired:
        return original
    try:
        lines, start = inspect.getsourcelines(original)
        parsed = ast.parse(textwrap.dedent("".join(lines)))
    except (OSError, TypeError, SyntaxError) as exc:
        raise AsyncPrefixAdmissionError("cannot inspect the native scheduler admission seam") from exc
    if (len(parsed.body) != 1 or not isinstance(parsed.body[0], ast.FunctionDef)
            or parsed.body[0].name != "schedule"):
        raise AsyncPrefixAdmissionError("expected the native schedule method source")
    function = parsed.body[0]
    guard = _waiting_guard(function)
    if _same(guard.test, "self.need_mamba_block_aligned_split and not load_kv_async"):
        return original
    guard.test = ast.copy_location(ast.BoolOp(op=ast.And(), values=[guard.test,
        ast.UnaryOp(op=ast.Not(), operand=ast.Name(id="load_kv_async", ctx=ast.Load()))]), guard.test)
    # Defaults/decorators/annotations must not execute a second time.
    function.decorator_list = []
    ast.increment_lineno(function, start - 1)
    container = ast.ClassDef(name="_OscarScheduleRepair", bases=[], keywords=[],
                             body=[function], decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[container], type_ignores=[]))
    future_flags = 0
    for name in __future__.all_feature_names:
        future_flags |= getattr(__future__, name).compiler_flag
    try:
        compiled = compile(module, original.__code__.co_filename, "exec",
                           flags=original.__code__.co_flags & future_flags, dont_inherit=True)
        class_code, = (item for item in compiled.co_consts if isinstance(item, CodeType))
        code, = (item for item in class_code.co_consts
                 if isinstance(item, CodeType) and item.co_name == original.__name__)
        if code.co_freevars != original.__code__.co_freevars:
            raise AsyncPrefixAdmissionError("native scheduler closure does not match the repair")
        repaired = FunctionType(code, original.__globals__, original.__name__,
                                original.__defaults__, original.__closure__)
    except (SyntaxError, TypeError, ValueError) as exc:
        raise AsyncPrefixAdmissionError("cannot compile the bounded scheduler repair") from exc
    repaired.__kwdefaults__ = original.__kwdefaults__
    functools.update_wrapper(repaired, original)
    _repaired.add(repaired)
    return repaired
