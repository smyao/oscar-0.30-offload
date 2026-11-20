"""#94/#125/#128/#148/#172/#184: PD roles reach candidate service/probe argv.

User 2026-11-20 permits a larger token budget only for the prefill role.
The explicit role default must reach both launch paths and worker config;
decode/fused policy and unrelated model/math arguments remain unchanged.

Read-only plans; no SDK, target model, build, NPU or performance experiment.
"""
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


ENTRIES = ("tools.install_serve", "tools.deploy")


def run_plan(module, *args):
    return subprocess.run([sys.executable, "-m", module, "--variant", "candidate", "--plan", *args],
                          cwd=ROOT, capture_output=True, text=True)


def plan(module, *args):
    completed = run_plan(module, *args)
    completed.check_returncode()
    return json.loads(completed.stdout)


def budget(argv):
    return int(argv[argv.index("--max-num-batched-tokens") + 1])


def write_target(tmp_path, **updates):
    config = json.loads((ROOT / "configs/target.json").read_text())
    config.update(updates)
    path = tmp_path / "target.json"
    path.write_text(json.dumps(config))
    return path, config


@pytest.mark.parametrize("module", ENTRIES)
@pytest.mark.parametrize("role,wire,expected", [
    (None, "kv_both", 16384), ("prefill", "kv_producer", 24576), ("decode", "kv_consumer", 16384),
])
def test_plans_apply_only_authorized_prefill_budget_and_keep_other_argv(module, role, wire, expected):
    baseline = plan(module)
    pd = plan(module, "--pd-role", role) if role else baseline
    actual, previous = list(pd["vllm_argv"]), list(baseline["vllm_argv"])
    assert budget(previous) == 16384
    assert budget(actual) == expected
    # The P-only budget is the one newly authorized service-argument delta.
    previous[previous.index("--max-num-batched-tokens") + 1] = str(expected)
    offset = actual.index("--kv-transfer-config")
    transfer = json.loads(actual[offset + 1])
    assert transfer["kv_role"] == wire
    assert transfer["kv_connector_extra_config"].get("pd_role") == role
    assert transfer["kv_connector_extra_config"]["load_async"] is True
    del actual[offset:offset + 2]
    if "--kv-transfer-config" in previous:
        offset = previous.index("--kv-transfer-config")
        del previous[offset:offset + 2]
    assert actual == previous
    if "runtime_selection" in pd:
        assert pd["runtime_selection"]["pd_role"] == role
        assert pd["runtime_selection"]["max_num_batched_tokens"] == expected
        assert pd["runtime_selection"]["optimizations"] == baseline["runtime_selection"]["optimizations"]


@pytest.mark.parametrize("module", ENTRIES)
def test_explicit_prefill_budget_can_keep_previous_16k(module):
    selected = plan(module, "--pd-role", "prefill", "--prefill-token-budget", "16384")
    assert budget(selected["vllm_argv"]) == 16384
    if "runtime_selection" in selected:
        assert selected["runtime_selection"]["max_num_batched_tokens"] == 16384


@pytest.mark.parametrize("module", ENTRIES)
def test_custom_config_without_prefill_default_keeps_its_explicit_budget(tmp_path, module):
    path, config = write_target(tmp_path, max_num_batched_tokens=8192)
    config.pop("pd_prefill_max_num_batched_tokens", None)
    path.write_text(json.dumps(config))
    before = path.read_bytes()
    selected = plan(module, "--config", str(path), "--pd-role", "prefill")
    assert budget(selected["vllm_argv"]) == 8192
    assert path.read_bytes() == before


@pytest.mark.parametrize("module", ENTRIES)
def test_explicit_native_budget_omits_argument_even_with_prefill_default(tmp_path, module):
    path, _ = write_target(tmp_path, use_native_token_budget=True,
                           pd_prefill_max_num_batched_tokens=24576)
    selected = plan(module, "--config", str(path), "--pd-role", "prefill")
    assert "--max-num-batched-tokens" not in selected["vllm_argv"]
    if "runtime_selection" in selected:
        assert selected["runtime_selection"]["max_num_batched_tokens"] is None


def test_direct_native_budget_switch_preserves_omission():
    selected = plan("tools.install_serve", "--pd-role", "prefill", "--native-token-budget")
    assert "--max-num-batched-tokens" not in selected["vllm_argv"]


@pytest.mark.parametrize("module", ENTRIES)
@pytest.mark.parametrize("role", [None, "decode"])
def test_prefill_override_rejects_other_roles(module, role):
    args = ("--pd-role", role) if role else ()
    completed = run_plan(module, *args, "--prefill-token-budget", "16384")
    assert completed.returncode != 0


def test_explicit_prefill_and_native_budget_switches_conflict():
    completed = run_plan("tools.install_serve", "--pd-role", "prefill",
                         "--prefill-token-budget", "16384", "--native-token-budget")
    assert completed.returncode != 0


@pytest.mark.parametrize("module", ENTRIES)
@pytest.mark.parametrize("role", [None, "prefill", "decode"])
@pytest.mark.parametrize("invalid", [0, -1, True, 24576.5, "24576", None])
def test_bad_prefill_default_rejected_even_outside_prefill(tmp_path, module, role, invalid):
    path, _ = write_target(tmp_path, pd_prefill_max_num_batched_tokens=invalid)
    args = ("--pd-role", role) if role else ()
    completed = run_plan(module, "--config", str(path), *args)
    assert completed.returncode != 0


def test_rear_cards_explicit_port_and_probe_entry_accept_role():
    d = plan("tools.install_serve", "--pd-role", "decode", "--rear-cards", "--port", "7880")
    assert d["port"] == 7880 and d["target_devices"] == [4, 5, 6, 7]
    probe = plan("tools.deploy", "--pd-role", "prefill")
    assert probe  # Parses and validates the same effective config without NPU.


@pytest.mark.parametrize("args", [("--pd-role", "decode", "--no-kv-offload"),
                                  ("--pd-role", "decode", "--variant", "baseline"),
                                  ("--port", "0")])
def test_conflicting_launch_cannot_silently_drop_pd(args):
    completed = subprocess.run([sys.executable, "-m", "tools.install_serve", "--plan", *args],
                               cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode != 0
