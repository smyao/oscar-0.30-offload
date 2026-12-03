"""Archive #126/#145/#148/#164/#172: independent transport/fixture checks.

D.4 bounded precise transport only; host proofs are not CANN execution,
asynchronous ownership certification, NPU graph or performance evidence.
"""
import re
import shutil
import subprocess

import pytest
import torch

from tools import validate_decode_precise as validation
from tools.generate_official_attention import decode
from tools.official_decode_precise_transform import inverse, transform, MARKER


def function(source, name):
    match = re.search(r"  __aicore__ (?:void|bool|int32_t|int64_t) " + name + r"\(", source)
    assert match, name
    begin = match.start(); brace = source.index("{", match.end()); depth = 1
    end = brace + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[begin:end]


def test_candidate_is_exact_reversible_delta_of_frozen_control():
    control = validation.baseline_source()
    candidate = decode(precise=True)
    assert validation.sha256(control.encode()) == validation.BASELINE_SHA256
    assert candidate == transform(control)
    assert inverse(candidate) == control
    from tools.official_decode_tasks_transform import inverse as tasks_inverse
    from tools.official_dataflow_source import before_dataflow
    assert tasks_inverse(before_dataflow((validation.ROOT / validation.SOURCE_PATH).read_text())) == candidate
    with pytest.raises(ValueError):
        decode(optimize=True, precise=True)
    with pytest.raises(ValueError):
        transform(control + "\n")
    with pytest.raises(ValueError):
        inverse(candidate.replace(MARKER, ""))
    with pytest.raises(ValueError):
        inverse(candidate.replace("g.scale", "g.scale+1", 1))


def test_math_cube_and_int2_pipeline_remain_byte_identical():
    control, candidate = validation.baseline_source(), decode(precise=True)
    for name in ("Process", "TaskValid", "Matmul", "TailColumns", "ClearPaddedScores",
                 "CubeTask", "LogicalPosition", "Physical", "LoadPackedInto", "Unpack",
                 "Softmax", "HistoryCubeTask", "HistoryVectorTask", "PublishRows",
                 "PublishEmpty", "PipelineUnpack", "PipelinePublishKv", "PublishKv"):
        assert function(control, name) == function(candidate, name), name
    # Cross-core event order belongs to the numerical pipeline, not this copy.
    for name in ("VectorTask", "LoadQueries", "LoadPrecise", "LoadWindowRuns"):
        flags = lambda s: re.findall(r"CrossCore(?:WaitFlag|SetFlag).*?;", s)
        assert flags(function(control, name)) == flags(function(candidate, name))
    prefix = "    // Pad the inactive query rows"
    assert function(control, "LoadQueries").split(prefix)[0] == function(candidate, "LoadQueries").split(prefix)[0]


def test_nonfinite_guard_survives_later_tag_error_and_resets_per_load():
    candidate = decode(precise=True)
    window, precise = function(candidate, "LoadWindowRuns"), function(candidate, "LoadPrecise")
    publish = function(candidate, "PublishPreciseKv")
    assert "if(preciseNeedsRne)" in publish
    assert "CastRne(precise,dequantBuf.Get<float>(),count)" in publish
    assert "if(error" not in publish  # A later bad tag can replace error=2.
    assert "{error=2;preciseNeedsRne=true;}" in window
    assert "{error=2;preciseNeedsRne=true;}" in precise
    assert precise.index("preciseNeedsRne=false;") < precise.index("if(kind==2)")
    # Invalid physical/tag rows and rounding padding are initialized before
    # any early return; no stale history tile is allowed into a precise read.
    assert precise.index("Duplicate(batch.ReinterpretCast<uint16_t>()") < precise.index("if(rows==0)return;")
    assert "batch[(j+begin)*D]" in window and "batch[j*D]" in window


def test_finite_bf16_transport_proof_includes_signed_zero_and_subnormals():
    report = validation.finite_bf16_roundtrip_proof()
    assert report["finite_encodings"] == 65280
    assert report["subnormal_encodings"] == 254
    assert report["nonfinite_encodings_require_original_error_path"] == 256
    assert report["CANN_cast_semantics"] == "not_run"


def test_precise_publication_exactly_covers_cube_tail_without_poison():
    # Independent consumer-domain proof: Cube consumes [0,round16(L)),
    # publisher partitions that interval among two 128-row subtiles/two AIVs.
    # Exercise every possible KV256 tail, including an entirely empty split.
    for length in range(257):
        consumer = set(range(((length+15)//16)*16))
        published = []
        for subtile in (0, 1):
            for lane in (0, 1):
                begin = subtile*128 + lane*64
                live = max(0, min(64, length-begin))
                published.extend(range(begin, begin+((live+15)//16)*16))
        assert len(published) == len(set(published))
        assert set(published) == consumer
    source = function(decode(precise=True), "PublishPreciseKv")
    assert "const int32_t count=(live+15)/16*16*D;" in source
    assert "if(count==0)return;" in source
    assert "Fence<HardEvent::MTE3_V>();" in source


def test_query_padding_direct_positive_zero_keeps_prior_owner_fence():
    source = function(decode(precise=True), "LoadQueries")
    tail = source[source.index("// Pad the inactive query rows"):]
    assert "CastRne" not in tail
    assert tail.index("Fence<HardEvent::MTE3_V>();") < tail.index("Duplicate(")
    assert "ReinterpretCast<uint16_t>(),static_cast<uint16_t>(0),count*D" in tail
    assert "DataCopy(operands[2*qOffset+row*D],rounded,count*D);Fence<HardEvent::MTE3_V>();" in tail
    for qcount in range(1, 5):
        for group in range(1, 9):
            live = qcount*group
            active, padding = set(range(live)), set()
            for lane in (0, 1):
                padding.update(range(min((lane+1)*16, max(lane*16, live)), (lane+1)*16))
            assert not active & padding
            assert active | padding == set(range(32))


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory):
    old_threads = torch.get_num_threads(); torch.set_num_threads(1)
    root = tmp_path_factory.mktemp("decode-precise-fixtures")
    try:
        yield {case.name: (case, [validation.make_case(root / case.name / str(r), case, r)
                                  for r in (0, 1)], root / case.name)
               for case in validation.CASES}
    finally:
        torch.set_num_threads(old_threads)


def test_two_replays_have_changed_values_positions_and_same_allocation_sizes(fixtures):
    for case, rounds, folder in fixtures.values():
        first, second = (f["cpu"] for f in rounds)
        files0 = {p.name: p.stat().st_size for p in (folder / "0").glob("*.bin")}
        files1 = {p.name: p.stat().st_size for p in (folder / "1").glob("*.bin")}
        assert files0 == files1
        assert not torch.equal(first["expected_positions"], second["expected_positions"])
        assert not torch.equal(first["q"].view(torch.int16), second["q"].view(torch.int16))
        for data in (first, second):
            active = sum(rounds[0]["spec"].qlens)
            assert data["slots"][active:].eq(-1).all()
            for name in ("q", "qr", "ck", "cv"):
                assert torch.isnan(data[name][active:]).all()
            assert set(data["cv"][0, 0, :8].view(torch.int16).tolist()) == {0, -32768, 1, -32767, 127, -32641, 128, -32640}


def test_window_fixture_crosses_page_and_ring_runs_with_valid_tags(fixtures):
    for family in ("q4", "q1"):
        case, rounds, _ = fixtures[family+"_page_ring_tail"]
        for fixture in rounds:
            data = fixture["cpu"]; context = fixture["spec"].contexts[0]
            positions = torch.cat((torch.arange(64), torch.arange(context+1-case.recent, context)))
            pages = data["table"][0, positions//128].long()
            physical, within = pages//4, pages%4*128+positions%128
            rows = torch.where(positions<64, positions, 64+within%(case.recent+3))
            assert torch.equal(data["tags"][physical, rows], within)
            assert len(set(physical[-15:].tolist())) == 2  # physical512 boundary
            assert len(set((positions[-15:]//128).tolist())) == 2
            # Source1 consumes finite BF16 despite poisoned unused ring slots.
            assert torch.isfinite(data["wk"][physical, rows]).all()
            assert torch.isfinite(data["wv"][physical, rows]).all()


def test_healthy_fixture_payloads_satisfy_independent_full_v4_oracle(fixtures):
    from tools.official_reference import fixture_tasks_reference
    # These are declarative whole-request owners, not a replacement for the
    # actual prepare kernel used by the SDK harness. They validate that our
    # inputs/tier maps are coherent before an unavailable SDK is invoked.
    for case, rounds, _ in fixtures.values():
        if case.fault:
            continue
        for fixture in rounds:
            spec = fixture["spec"]; data = fixture["cpu"]
            n, hq, _ = data["q"].shape
            hk, s = spec.kv_heads, spec.splits
            tasks = torch.zeros((n*hk*3*s, 16), dtype=torch.int64)
            start = 0
            for request, (qlen, context) in enumerate(zip(spec.qlens, spec.contexts)):
                cut = fixture["cached_quant_ends"][request]
                domains = ((64, context), (0, 64+context-cut), (context, context+qlen))
                for head in range(hk):
                    for kind, (begin, end) in enumerate(domains):
                        width = (end-begin+s-1)//s
                        for split in range(s):
                            segment = kind*s+split
                            index = (start*hk+head)*3*s+segment
                            tasks[index, :10] = torch.tensor((start, qlen, head,
                                min(end, begin+split*width), min(end, begin+(split+1)*width),
                                request, segment, kind, context, start))
                start += qlen
            for mode in (0, 1):
                result = fixture_tasks_reference(fixture, tasks, mode)
                assert result["partial"].shape == (n, hq, 3*s, 256)
                assert torch.isfinite(result["final_output"]).all()
                assert result["live_output_rows"] == start*hq*3*s
                assert result["partial"][start:].eq(0).all()
                assert torch.isneginf(result["lse"][start:]).all()


def test_error_fixtures_assert_order_not_just_any_error(fixtures):
    for family in ("q4", "q1"):
        for name, code in (("finite_then_bad_tag", 4), ("bad_tag_then_finite", 2),
                           ("current_nan", 2), ("current_reduce_overflow", 2),
                           ("window_inf", 2), ("query_nan", 2)):
            _, rounds, folder = fixtures[family+"_"+name]
            for replay, fixture in enumerate(rounds):
                checks = fixture["cpu"]["required_status_checks"]
                assert checks.shape == (1, 3) and checks[0, 1:].tolist() == [0, code]
                assert (folder / str(replay) / "case_flags.txt").read_text().strip() == "1"
        _, overflow, _ = fixtures[family+"_current_reduce_overflow"]
        for fixture in overflow:
            row = fixture["cpu"]["cv"][0, -1]
            assert torch.isfinite(row).all() and torch.isinf(row.float().sum())


def test_staging_binds_control_candidate_and_rejects_source_drift(tmp_path):
    output = tmp_path / "stage"
    with pytest.raises(ValueError, match="current decode differs"):
        validation.stage(output)
    manifest = validation.stage(output, historical_precise_only=True)
    assert manifest["scope"] == "historical_precise_only"
    assert manifest["current_production_validated"] is False
    assert manifest["control_sha256"] == validation.BASELINE_SHA256
    assert all(manifest[k] == "not_run" for k in ("cpu_debug", "NPU", "graph", "performance"))
    validation.verify_sources(output, manifest)
    with pytest.raises(FileExistsError):
        validation.stage(output, historical_precise_only=True)
    (output / "candidate.cpp").write_text("modified")
    with pytest.raises(ValueError, match="staged validation source changed"):
        validation.verify_sources(output, manifest)


def test_missing_sdk_is_failure_not_fake_cpu_success(tmp_path):
    with pytest.raises(ValueError, match="SDK is unavailable"):
        validation.run(tmp_path / "out", tmp_path / "missing", [0, 1])
    assert not (tmp_path / "out").exists()


def test_pair_harness_has_real_checks_and_both_fixed_address_replays():
    source = validation.paired_probe()
    assert "for(int replay=0;replay<2;++replay)" in source
    assert "controlOutputs" in source and "bitwise mismatch" in source
    assert "CheckFloat(partial" in source and "CheckFloat(merged" in source
    assert "CheckStatuses(status,dir,fault!=0)" in source
    assert "readonly input changed" in source and "GM allocation boundary changed" in source
    assert "std::memset(work.ptr,0xFF,work.size)" in source
    assert "writer_bytes_exact" not in source
    assert "prepared_only" in source and "continue;" in source
    assert "partial/LSE slot lacks one complete output owner" in source
    assert source.index("for(int value:owners)") < source.index("CV_CALL(oscar_attention_cv_precise_control_kernel)")


def test_generated_host_harness_cpp_syntax(tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable; CANN remains not_run")
    available = subprocess.run([compiler, "--version"], capture_output=True, text=True, timeout=30)
    if available.returncode:
        pytest.skip("host compiler cannot start: " + available.stderr.strip())
    # Only the generated host harness is syntax checked; no kernel executes.
    (tmp_path / "tikicpulib.h").write_text('''#include <cstdlib>
enum class KernelMode { AIV_MODE, MIX_MODE };
namespace AscendC {
inline void* GmAlloc(size_t n) { return std::malloc(n); }
inline void GmFree(void* p) { std::free(p); }
inline void SetKernelMode(KernelMode) {}
}
#define ICPU_RUN_KF(kernel, cores, ...) kernel(__VA_ARGS__)
''')
    probe = tmp_path / "probe.cpp"; probe.write_text(validation.paired_probe())
    result = subprocess.run([compiler, "-std=c++17", "-fsyntax-only", str(probe)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
