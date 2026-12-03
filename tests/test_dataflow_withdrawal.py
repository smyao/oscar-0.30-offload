"""Archive #148/#164/#172/#187: withdraw the regressed default dataflow bundle.

Real entrypoint plans and CPU operator doubles only. The frozen pre-dataflow
Python control and operation traces do not execute AscendC, NPU or graphs and
do not certify performance. No SDK, model or installer runs in these tests.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from test_later_attention_rows import _forward_case
from test_memcache_launch import launch_tree, run_wrapper, sdk_calls, SDK_NAMES
from tools import install_serve, observe_serve
from tools.later_attention_impl_transform import MOTHER_SHA256, before_dataflow_impl
from tools.phase import PhaseResult
from tools.serving_variants import variant_config, variant_features
from tools.target_cli import serve_argv


ROOT = Path(__file__).resolve().parents[1]
WITHDRAWN = ("experimental_compact_later_attention", "experimental_merge_prefetch")
FEATURES = ("compact_later_attention", "merge_prefetch")
FROZEN_PLAN = ROOT / "reports/decode_task_efficiency_20261202/launch_plan.json"


def _target():
    target = json.loads((ROOT / "configs/target.json").read_text())
    target["enable_prefix_caching"] = True
    target.update(dict.fromkeys(WITHDRAWN, True))
    return target


@pytest.mark.parametrize("variant", ["candidate", "baseline", "native"])
def test_named_variants_clear_stale_true_without_mutating_input(variant):
    stale = _target()
    original = json.dumps(stale, sort_keys=True)
    selected = variant_config(stale, variant)
    assert all(selected[flag] is False for flag in WITHDRAWN)
    assert all(variant_features(selected)[name] is False for name in FEATURES)
    assert variant_config(selected, variant) == selected
    assert json.dumps(stale, sort_keys=True) == original


def test_explicit_research_none_retains_flags_and_requires_official_math():
    research = variant_config(_target(), "candidate")
    research.update(dict.fromkeys(WITHDRAWN, True))
    selected = variant_config(research, None)
    assert all(selected[flag] is True for flag in WITHDRAWN)
    assert all(variant_features(selected)[name] is True for name in FEATURES)
    for flag in WITHDRAWN:
        with pytest.raises(ValueError, match="requires official"):
            variant_config({flag: True}, None)


@pytest.mark.parametrize("variant", [None, "candidate", "baseline", "native"])
@pytest.mark.parametrize("flag", WITHDRAWN)
@pytest.mark.parametrize("invalid", [None, 0, 1, "true"])
def test_withdrawal_does_not_silently_accept_invalid_flag_types(variant, flag, invalid):
    with pytest.raises(ValueError, match="explicit boolean"):
        variant_config({flag: invalid}, variant)


@pytest.mark.parametrize("entry", [install_serve.main, observe_serve.main])
@pytest.mark.parametrize("named", [False, True])
def test_real_default_and_named_plans_restore_pre_dataflow_argv(tmp_path, capsys, entry, named):
    path = tmp_path / "stale-effective-target.json"
    path.write_text(json.dumps(_target()))
    before = path.read_bytes()
    logs = tmp_path / "not-created"
    args = ["--config", str(path), "--log-dir", str(logs), "--plan"]
    if named:
        args += ["--variant", "candidate"]
    assert entry(args) == 0
    plan = json.loads(capsys.readouterr().out)
    assert all(plan["optimizations"][name] is False for name in FEATURES)
    assert all(plan["runtime_selection"]["optimizations"][name] is False for name in FEATURES)
    # Independent saved 1150086 launch, including model, PC, MTP3, graph,
    # batch budget, offload backend, load_async and front-four-card placement.
    control = json.loads(FROZEN_PLAN.read_text())
    assert plan["vllm_argv"] == control["vllm_argv"]
    assert plan["runtime_selection"]["devices"] == [0, 1, 2, 3]
    assert plan["runtime_selection"]["port"] == 7878
    assert not logs.exists() and path.read_bytes() == before


def test_node93_shell_uses_real_install_policy_after_sdk_stubs(launch_tree, tmp_path):
    tree = launch_tree
    # The real node93 + SDK helper scripts already live in the isolated
    # launch_tree. Replace its capture-only installer with the real shell;
    # --plan runs the actual Python policy without installing anything.
    (tree.project / "scripts/install_serve.sh").write_text(
        (ROOT / "scripts/install_serve.sh").read_text())
    tree.env["OSCAR_PYTHON"] = sys.executable
    tree.env["PYTHONPATH"] = str(ROOT)
    path = tmp_path / "stale-effective-target.json"
    path.write_text(json.dumps(_target()))
    before = path.read_bytes()
    logs = tmp_path / "not-created"
    result = run_wrapper(tree, "--config", str(path), "--log-dir", str(logs), "--plan")
    assert result.returncode == 0, result.stderr
    json_start = result.stdout.index("\n{") + 1
    plan = json.loads(result.stdout[json_start:])
    assert plan["vllm_argv"] == json.loads(FROZEN_PLAN.read_text())["vllm_argv"]
    assert all(plan["optimizations"][name] is False for name in FEATURES)
    assert [call[0] for call in sdk_calls(tree)] == list(SDK_NAMES)
    assert not logs.exists() and path.read_bytes() == before


def test_effective_config_passed_to_every_phase_and_exec_clears_stale_flags(monkeypatch, tmp_path):
    target = _target()
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"architectures": ["Qwen3_5ForConditionalGeneration"]}))
    target["model"] = str(model)
    path = tmp_path / "stale-effective-target.json"
    path.write_text(json.dumps(target))
    before = path.read_bytes()
    logs = tmp_path / "run"
    calls = []

    def selected(env):
        effective = Path(env["OSCAR_TARGET_CONFIG"])
        assert effective == logs / "effective-target.json"
        config = json.loads(effective.read_text())
        assert all(config[flag] is False for flag in WITHDRAWN)
        assert config["enable_prefix_caching"] is True
        assert config["kv_offload"]["load_async"] is True
        assert config["devices"] == [0, 1, 2, 3] and config["port"] == 7878
        return config

    def phase(name, command, *, env, **kwargs):
        selected(env)
        if "--config" in command:
            assert command[command.index("--config") + 1] == env["OSCAR_TARGET_CONFIG"]
        calls.append(name)
        return PhaseResult(name, command, 0, 0.0, False, False, str(logs / name), True)

    class Served(Exception):
        pass

    def serve(executable, command, env):
        config = selected(env)
        assert calls == list(install_serve.BUILD_PHASES)
        assert command[-1] == env["OSCAR_TARGET_CONFIG"]
        expected = json.loads(FROZEN_PLAN.read_text())["vllm_argv"]
        expected[1] = str(model)
        assert serve_argv(config) == expected
        raise Served

    monkeypatch.setattr(install_serve, "run_phase", phase)
    monkeypatch.setattr(install_serve.os, "execvpe", serve)
    with pytest.raises(Served):
        install_serve.main(["--config", str(path), "--log-dir", str(logs)])
    assert path.read_bytes() == before


class _Operations(TorchDispatchMode):
    """Record actual CPU tensor computation calls, excluding storage views."""
    VIEWS = {"aten.slice.Tensor", "aten.select.int", "aten.view.default",
             "aten._unsafe_view.default", "aten.transpose.int", "aten.permute.default",
             "aten.expand.default", "aten.as_strided.default", "aten.detach.default",
             "aten.squeeze.dim", "aten.unsqueeze.default", "aten.alias.default"}

    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if str(func) not in self.VIEWS:
            tensors = [(tuple(x.shape), str(x.dtype)) for x in args if torch.is_tensor(x)]
            self.calls.append((str(func), tensors))
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("n,b", [(12, 3), (32, 8)])
def test_withdrawn_default_matches_frozen_115_forward_operations_and_fixed_arenas(monkeypatch, n, b):
    f = _forward_case(monkeypatch, n=n, b=b)
    source = before_dataflow_impl((ROOT / "oscar_ascend/integration/impl.py").read_text())
    assert hashlib.sha256(source.encode()).hexdigest() == MOTHER_SHA256
    # Restore the complete frozen 1150086 forward, rather than a second copy
    # of today's conditionals. Only native/AscendC ops are the existing doubles.
    control = ModuleType("oscar_ascend.integration._withdrawn_control")
    control.__package__ = "oscar_ascend.integration"
    exec(compile(source, "1150086:oscar_ascend/integration/impl.py", "exec"), control.__dict__)
    for name in ("phase", "run_status_guard", "guard_current_slots"):
        setattr(control, name, getattr(f.module, name))
    old_forward = control.OscarAttentionImpl.forward.__get__(f.impl)
    current_forward = f.impl.forward
    config = variant_config({**f.impl.provider.config, **dict.fromkeys(WITHDRAWN, True)}, "candidate")
    flags = tuple(config[flag] for flag in WITHDRAWN)
    assert flags == (False, False)
    pointers = {name: tensor.data_ptr() for name, tensor in vars(f.workspace).items() if torch.is_tensor(tensor)}

    def forbidden(*args, **kwargs):
        pytest.fail("withdrawn default executed the new merge or padding guard")

    from oscar_ascend.integration import compact_later_attention
    monkeypatch.setattr(compact_later_attention, "guard_tail_slots", forbidden)
    monkeypatch.setattr(f.impl.provider.ops, "merge_lse_prefetch_bf16_out", forbidden)
    native_matmul = torch.matmul
    gemms = []

    def matmul(a, z, **kwargs):
        gemms.append((tuple(a.shape), tuple(z.shape), kwargs["out"].data_ptr()))
        return native_matmul(a, z, **kwargs)

    monkeypatch.setattr(torch, "matmul", matmul)
    for iteration in range(2):
        f.q[:b].add_(.125)
        f.v[:b].sub_(.0625)
        f.q[b:].fill_(torch.nan)
        f.k[b:].fill_(torch.inf)
        f.v[b:].fill_(-torch.inf)
        traces = []
        for forward in (old_forward, current_forward):
            monkeypatch.setattr(f.impl, "forward", forward)
            gemms.clear()
            with _Operations() as operations:
                output, stores, seen = f.run(*flags)
            traces.append((output, stores, seen, operations.calls, list(gemms)))
        expected, actual = traces
        assert actual[2:] == expected[2:]
        assert len(actual[4]) == 4 and all(shape[0] == n for shape, _, _ in actual[4])
        assert torch.equal(actual[0].view(torch.int16), expected[0].view(torch.int16))
        assert [x[0] for x in actual[1]] == [x[0] for x in expected[1]]
        for (_, k, v), (_, ek, ev) in zip(actual[1], expected[1]):
            assert torch.equal(k.view(torch.int16), ek.view(torch.int16))
            assert torch.equal(v.view(torch.int16), ev.view(torch.int16))
        assert [row[1] for row in actual[2] if row[0] in {"cv", "merge", "store"}] == [n, n, n]
        assert {name: getattr(f.workspace, name).data_ptr() for name in pointers} == pointers
