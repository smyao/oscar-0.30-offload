"""Host checks for the C4 paired harness, never a substitute for SDK execution.

Archive #145/#148/#164: independent errors, poisoned ownership and source
provenance are mandatory even when an SDK executor is unavailable locally.
"""
import shutil
import subprocess

import pytest
import torch

from tools import validate_cluster4_l1 as validation


def test_control_is_frozen_and_not_current_candidate(monkeypatch):
    assert validation.sha256(validation.baseline_source().encode()) == validation.BASELINE_SHA256
    original = validation.cluster
    monkeypatch.setattr(validation, "cluster", lambda size, **kwargs: original(size, **kwargs) + "\n")
    with pytest.raises(ValueError, match="control identity changed"):
        validation.baseline_source()


def test_staging_binds_both_sources_and_preserves_evidence(tmp_path):
    output = tmp_path / "sources"
    manifest = validation.stage(output)
    assert manifest["control_sha256"] == validation.BASELINE_SHA256
    assert manifest["cpu_debug"] == manifest["NPU"] == manifest["graph"] == manifest["performance"] == "not_run"
    assert validation.CONTROL in (output / "control.cpp").read_text()
    assert validation.CANDIDATE in (output / "candidate.cpp").read_text()
    validation.verify_sources(output, manifest)
    with pytest.raises(FileExistsError):
        validation.stage(output)
    (output / "candidate.cpp").write_text("changed after staging")
    with pytest.raises(ValueError, match="staged validation source changed"):
        validation.verify_sources(output, manifest)


def test_missing_sdk_cannot_be_reported_as_cpu_success(tmp_path):
    output = tmp_path / "evidence"
    with pytest.raises(ValueError, match="SDK is unavailable"):
        validation.run(output, tmp_path / "missing-sdk", [0])
    assert not output.exists()


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    root = tmp_path_factory.mktemp("c4-fixtures")
    try:
        yield {case.name: (case, validation.make_case(root / case.name, case), root / case.name)
               for case in validation.CASES}
    finally:
        torch.set_num_threads(old_threads)


def test_cases_exercise_real_c4_with_cross_tile_tail_and_physical_pages(fixtures):
    from tools.probe_history_reuse import BLOCK_TOKENS
    from tools.official_reference import CACHE_FORMAT
    assert BLOCK_TOKENS == 512
    case, fixture, folder = fixtures["mature_cross_page_two_heads"]
    assert case.queries == 85 and case.kv_heads == 2
    assert fixture["cache_format"] == CACHE_FORMAT
    assert len(range(64, case.context, 256)) == 3
    assert fixture["cached_quant_ends"] == [562]
    assert len(fixture["page_assignments"][0]) == 2
    assert (folder / "expected_counts.txt").read_text().strip() == "2"
    assert (folder / "cluster_flags.txt").read_text().split()[:2] == ["0", "2"]
    data = fixture["cpu"]
    for index in (0, 20, 21, 63, 83, 84):
        position = case.context + index
        page = fixture["page_assignments"][0][position // BLOCK_TOKENS]
        assert int(data["slots"][index]) == page * BLOCK_TOKENS + position % BLOCK_TOKENS
    for name in ("q", "qr", "ck", "cv"):
        assert torch.isnan(data[name][-1]).all()
    assert data["slots"][-1] == data["expected_positions"][-1] == -1
    assert torch.equal(data["q"][:-1], data["qr"][:-1])


def test_metadata_fault_is_in_second_live_tile_and_declares_exact_lane(fixtures):
    from tools.probe_history_reuse import BLOCK_TOKENS, PREFIX
    case, fixture, folder = fixtures["metadata_second_tile"]
    assert 64 + 256 <= case.metadata_fault < fixture["cached_quant_ends"][0]
    page = fixture["page_assignments"][0][case.metadata_fault // BLOCK_TOKENS]
    slots = fixture["cpu"]["raw"][PREFIX:].view(fixture["blocks"], BLOCK_TOKENS, case.kv_heads, 144)
    assert slots[page, case.metadata_fault % BLOCK_TOKENS, -1, 128:132].eq(0).all()
    checks = fixture["cpu"]["required_status_checks"].tolist()
    assert checks == [[qb * 3, 1, 3] for qb in (0, 21, 42, 63, 84)]
    assert (folder / "case_flags.txt").read_text().strip() == "1"


def test_late_query_fault_does_not_corrupt_other_query_sources(fixtures):
    case, fixture, _ = fixtures["late_member_query_fault"]
    data = fixture["cpu"]
    assert case.qr_fault == 63  # Fourth member of the mature C4 cluster.
    assert torch.isfinite(data["q"][:case.queries]).all()
    invalid = torch.nonzero(~torch.isfinite(data["qr"][:case.queries]), as_tuple=False).tolist()
    assert invalid == [[63, 0, 0]]
    assert data["required_status_checks"].tolist() == [[63 * 3, 0, 2]]


def test_empty_history_retains_cluster_and_fallback_has_two_c1_leaders(fixtures):
    case, fixture, folder = fixtures["all_masked_history"]
    assert fixture["cached_quant_ends"] == [64]
    assert case.context > 64  # Wide history task still exercises C4 protocol.
    assert (folder / "cluster_flags.txt").read_text().split()[1] == "1"
    case, fixture, folder = fixtures["independent_tail_only"]
    assert case.queries == 22
    assert (folder / "cluster_flags.txt").read_text().split()[1] == "0"
    assert (folder / "expected_counts.txt").read_text().strip() == "2"


def test_paired_probe_keeps_oracle_checks_even_without_an_sdk():
    source = validation.paired_probe()
    assert source.index("CV_CALL(" + validation.CONTROL + ");") < source.index("CV_CALL(" + validation.CANDIDATE + ");")
    assert "controlOutputs" in source and "std::memcmp" in source
    assert "CheckFloat(partial" in source and "complete status/lane oracle" in source
    assert "GM allocation boundary changed" in source and "readonly input changed" in source


def test_paired_probe_builds_as_host_cpp(tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable; SDK validation remains not_run")
    available = subprocess.run([compiler, "--version"], capture_output=True, text=True, timeout=30)
    if available.returncode:
        pytest.skip("host compiler cannot start: " + available.stderr.strip())
    source = validation.paired_probe()
    # Only syntax-check this generated *host harness*. This fake header never
    # executes a kernel and provides no AscendC compilation/numerical evidence.
    (tmp_path / "tikicpulib.h").write_text('''#include <cstdlib>
enum class KernelMode { AIV_MODE, MIX_MODE };
namespace AscendC {
inline void* GmAlloc(size_t n) { return std::malloc(n); }
inline void GmFree(void* p) { std::free(p); }
inline void SetKernelMode(KernelMode) {}
}
#define ICPU_RUN_KF(kernel, cores, ...) kernel(__VA_ARGS__)
''')
    probe = tmp_path / "probe.cpp"
    probe.write_text(source)
    result = subprocess.run([compiler, "-std=c++17", "-fsyntax-only", str(probe)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
