"""Archive #126/#145/#148/#164/#172; D.4 bounded task transport checks.

Host proofs qualify fixture/identity/ownership only. No CPU fixture result is
CANN kernel execution, NPU DMA race qualification, graph or speed evidence.
"""
import re
import shutil
import subprocess

import pytest
import torch

from tools import validate_decode_tasks as validation
from tools.generate_official_attention import decode
from tools.official_decode_tasks_transform import inverse, transform, MARKER


def function(source, name):
    match = re.search(r"  __aicore__ (?:void|bool|int32_t|int64_t) "+name+r"\(", source)
    assert match, name
    brace = source.index("{", match.end()); depth, end = 1, brace+1
    while depth:
        depth += (source[end] == "{")-(source[end] == "}"); end += 1
    return source[match.start():end]


def test_frozen_precise_control_reversible_candidate_and_rejected_drift():
    control, candidate = validation.baseline_source(), decode(precise=True, tasks=True)
    assert validation.sha256(control.encode()) == validation.BASELINE_SHA256
    assert candidate == transform(control) and inverse(candidate) == control
    from tools.official_dataflow_source import before_dataflow
    assert before_dataflow((validation.ROOT / validation.SOURCE_PATH).read_text()) == candidate
    for kwargs in ({"tasks": True}, {"tasks": True, "precise": True, "optimize": True}):
        with pytest.raises(ValueError):
            decode(**kwargs)
    with pytest.raises(ValueError):
        transform(control+"\n")
    for changed in (candidate.replace(MARKER, ""), candidate.replace("g.scale", "g.scale+1", 1)):
        with pytest.raises(ValueError):
            inverse(changed)


def test_nonempty_math_and_cross_core_protocol_are_unmodified():
    old, new = validation.baseline_source(), decode(precise=True, tasks=True)
    for name in ("TaskValid", "Matmul", "TailColumns", "CubeTask", "VectorTask", "LoadQueries",
                 "LogicalPosition", "Physical", "LoadPackedInto", "Unpack", "Softmax",
                 "HistoryCubeTask", "HistoryVectorTask", "PublishRows", "PublishStatus",
                 "PipelineUnpack", "PipelinePublishKv", "PublishKv", "LoadPrecise", "LoadWindowRuns"):
        assert function(old, name) == function(new, name), name
    flags = lambda s: re.findall(r"CrossCore(?:WaitFlag|SetFlag).*?;", s)
    assert flags(old) == flags(new)
    process = function(new, "Process")
    assert process.index("if(qcount==0)") < process.index("if(kvbegin==kvend)")
    assert process.index("!TaskValid()") < process.index("if(kvbegin==kvend)")


def test_empty_query_validation_preserves_per_lane_reduction_and_dma_fences():
    new = decode(precise=True, tasks=True)
    check = function(new, "ValidateEmptyQueries")
    assert "(kind==0?qr:q)[off]" in check
    assert "qcount*group" in check and "lane*kLaneRows" in check
    assert "ReduceSum(check,dst,check[16],D)" in check
    assert "if(!Finite(check.GetValue(0)))error=2;" in check
    assert check.index("Fence<HardEvent::V_MTE2>();") < check.index("DataCopy(src,")
    assert "operands[" not in check and "Duplicate(" not in check
    publish = function(new, "PublishConstantRows")
    assert publish.index("Fence<HardEvent::MTE3_V>();") < publish.index("Duplicate(acc,")
    assert "D);" in publish and "kLaneRows*D" not in publish
    assert "Fence<HardEvent::MTE3_V>();Fence<HardEvent::MTE3_S>();" in publish
    assert "PublishStatus(id,code);" in publish
    empty = function(new, "PublishEmpty")
    assert "qcount=1;error=code;" in empty
    assert "PublishConstantRows(id,code)" in empty


def test_metadata_gather_equivalence_over_tails_and_nonzero_request_leaders():
    # Independent logical metadata addresses, not a kernel execution. Each
    # DMA record is 16 int64s; source stride is per-token, destination packed.
    # Compare the concatenated records to the scalar control's task IDs.
    for tokens in range(1, 34):
        for heads in (1, 2, 4):
            for splits in (1, 3, 5):
                per_token = heads*3*splits
                for begin in range(0, tokens, 4):
                    for segment in (0, per_token-1):
                        old = [(t*per_token+segment)*128 for t in range(begin, min(begin+4, tokens))]
                        dma = [old[0]+i*(128+(per_token-1)*128) for i in range(len(old))]
                        assert dma == old
                        assert all(0 <= offset <= (tokens*per_token-1)*128 for offset in dma)
    new = decode(precise=True, tasks=True)
    assert "if constexpr(OwnerTile>1)" in function(new, "Process")
    assert "if constexpr(OwnerTile==1)" in function(new, "LoadTask")
    assert "OwnerTile*128" in new


def test_metadata_stride_u32_boundary_preserves_int64_fallback_addresses():
    limit = (2**32-1)//128+1
    for stride in (1, limit-1, limit, limit+1, limit+2, 2**40):
        for count in range(1, 5):
            first = 17
            scalar = [(first+row*stride)*16 for row in range(count)]
            if (stride-1)*128 <= 2**32-1:
                gap = (stride-1)*128
                selected = [(first*128+row*(128+gap))//8 for row in range(count)]
            else:
                selected = [(first+row*stride)*16 for row in range(count)]
            assert scalar == selected
            assert all(address < 2**63 for address in selected)
    # The first unrepresentable gap must not silently wrap to zero, which
    # would read consecutive task IDs instead of consecutive token records.
    assert (limit*128) == 2**32
    assert (((limit*128) & 0xFFFFFFFF)+128) != (limit+1)*128
    source = function(decode(precise=True, tasks=True), "PrefetchTaskRows")
    assert "if(stride-1<=0xffffffffLL/128)" in source
    assert "taskGm[(first+row*stride)*16]" in source
    assert source.index("if(stride-1<=0xffffffffLL/128)") < source.index("static_cast<uint32_t>")


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory):
    old_threads = torch.get_num_threads(); torch.set_num_threads(1)
    root = tmp_path_factory.mktemp("decode-task-fixtures")
    try:
        yield {c.name: (c, [validation.make_case(root/c.name/str(r), c, r) for r in (0, 1)], root/c.name)
               for c in validation.CASES}
    finally:
        torch.set_num_threads(old_threads)


def declarative_tasks(fixture):
    """Host owner declarations to qualify fixtures; SDK still runs real prepare."""
    data, spec = fixture["cpu"], fixture["spec"]
    n, hq, _ = data["q"].shape; hk, s = spec.kv_heads, spec.splits
    tasks = torch.zeros((n*hk*3*s, 16), dtype=torch.int64)
    begin = 0
    for request, (length, context) in enumerate(zip(spec.qlens, spec.contexts)):
        token = begin
        while token < begin+length:
            if data["slots"][token] < 0:
                token += 1; continue
            count = 1
            while token+count < begin+length and data["slots"][token+count] >= 0:
                count += 1
            cut = fixture["cached_quant_ends"][request]; sink = min(64, context)
            domains = ((sink, context), (0, sink+context-cut), (context, context+token-begin+count))
            for head in range(hk):
                for kind, (first, end) in enumerate(domains):
                    width = (end-first+s-1)//s
                    for split in range(s):
                        segment = kind*s+split; index = (token*hk+head)*3*s+segment
                        tasks[index, :10] = torch.tensor((token, count, head,
                            min(end, first+split*width), min(end, first+(split+1)*width),
                            request, segment, kind, context, begin))
            token += count
        begin += length
    return tasks


def test_replays_change_values_keep_sizes_and_separate_corruption_provenance(fixtures):
    for case, rounds, folder in fixtures.values():
        first, second = (f["cpu"] for f in rounds)
        assert {p.name:p.stat().st_size for p in (folder/"0").glob("*.bin")} == {
            p.name:p.stat().st_size for p in (folder/"1").glob("*.bin")}
        # All-padding intentionally poisons every query; cache values still
        # change so fixed-address replay cannot silently reuse prior input.
        assert not torch.equal(first["wv"].view(torch.int16), second["wv"].view(torch.int16))
        for fixture in rounds:
            corrupted = case.variant in ("task_error", "bad_qbegin", "zero_count")
            assert bool(fixture["cpu"]["task_patches"].numel()) == corrupted
            assert fixture["task_provenance"] == ("actual_prepare_plus_explicit_corruption" if corrupted else "actual_prepare")


def test_healthy_fixture_inputs_pass_full_independent_oracle(fixtures):
    from tools.official_reference import fixture_tasks_reference
    for case, rounds, _ in fixtures.values():
        if case.variant not in ("cross_tile", "empty_intervals", "holes", "all_padding"):
            continue
        for fixture in rounds:
            tasks = declarative_tasks(fixture)
            for mode in (0, 1):
                answer = fixture_tasks_reference(fixture, tasks, mode)
                assert torch.isfinite(answer["final_output"]).all()
                live = int((fixture["cpu"]["slots"] >= 0).sum())
                assert answer["live_output_rows"] == live*12*3*case.splits
                dead = fixture["cpu"]["slots"] < 0
                assert answer["partial"][dead].eq(0).all()
                assert torch.isneginf(answer["lse"][dead]).all()


def test_cases_cover_cross_tile_leaders_empty_sources_and_error_lanes(fixtures):
    _, rounds, _ = fixtures["q4_cross_tile"]
    tasks = declarative_tasks(rounds[0]); leaders = tasks[tasks[:, 1]>0, :2].unique(dim=0).tolist()
    assert [1, 3] in leaders and [6, 4] in leaders  # leader6 spans global tiles4/8
    _, rounds, _ = fixtures["q4_holes"]
    assert rounds[0]["cpu"]["slots"][[2, 7]].eq(-1).all()
    assert torch.isfinite(rounds[0]["cpu"]["cv"][[2, 7]]).all()
    for family in ("q4", "q1"):
        for variant in ("empty_q_nan", "empty_qr_nan", "empty_q_inf", "empty_q_overflow"):
            _, rounds, _ = fixtures[family+"_"+variant]
            for fixture in rounds:
                task, lane, code = fixture["cpu"]["required_status_checks"][0].tolist()
                metadata = declarative_tasks(fixture)[task]
                assert metadata[3] == metadata[4] and lane == 0 and code == 2
        _, rounds, _ = fixtures[family+"_empty_q_overflow"]
        assert torch.isfinite(rounds[0]["cpu"]["q"][0, 0]).all()
        assert torch.isinf(rounds[0]["cpu"]["q"][0, 0].float().sum())
    _, rounds, _ = fixtures["q4_empty_q_lane1_nan"]
    for fixture in rounds:
        checks = fixture["cpu"]["required_status_checks"]
        assert checks[:, 1:].tolist() == [[0, 0], [1, 2]]
        task = declarative_tasks(fixture)[checks[0, 0]]
        assert task[1] == 4 and task[3] == task[4]


def test_staging_strict_identity_hashes_and_missing_sdk_failure(tmp_path):
    target = tmp_path/"stage"; manifest = validation.stage(target)
    assert manifest["control_sha256"] == validation.BASELINE_SHA256
    assert all(manifest[k] == "not_run" for k in ("cpu_debug", "NPU", "graph", "performance"))
    validation.verify_sources(target, manifest)
    (target/"candidate.cpp").write_text("drift")
    with pytest.raises(ValueError, match="staged validation source changed"):
        validation.verify_sources(target, manifest)
    with pytest.raises(ValueError, match="SDK is unavailable"):
        validation.run(tmp_path/"run", tmp_path/"missing", [0, 1])
    assert not (tmp_path/"run").exists()


def test_generated_harness_checks_full_bits_write_masks_guards_and_real_prepare():
    source = validation.paired_probe()
    assert "ICPU_RUN_KF(oscar_prepare_official_attention_tasks_kernel" in source
    assert source.index("prepare positions differ") < source.index("task_patches.bin")
    assert "for(int replay=0;replay<2;++replay)" in source
    assert "unowned output changed" in source and "owned output was not written" in source
    assert "checkWriteDomain(0xA6)" in source and "checkWriteDomain(0xC6)" in source
    assert "if(!fault && patchBytes==0)" in source
    assert '((fault || patchBytes)?"false":"true")' in source
    assert "CheckFloat(partial" in source and "CheckFloat(merged" in source
    assert "CheckStatuses(status,dir,fault!=0)" in source
    assert "readonly input changed" in source and "GM allocation boundary changed" in source
    assert "bitwise mismatch" in source and "std::memcmp(gm->ptr,controlOutputs[i].data(),gm->size)" in source


def test_host_harness_syntax_only_when_compiler_available(tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        pytest.skip("host C++ compiler unavailable; CANN remains not_run")
    available = subprocess.run([compiler, "--version"], capture_output=True, text=True, timeout=30)
    if available.returncode:
        pytest.skip("host compiler unavailable: "+available.stderr.strip())
    (tmp_path/"tikicpulib.h").write_text('''#include <cstdlib>
enum class KernelMode { AIV_MODE, MIX_MODE };
namespace AscendC {
inline void* GmAlloc(size_t n) { return std::malloc(n); }
inline void GmFree(void* p) { std::free(p); }
inline void SetKernelMode(KernelMode) {}
}
#define ICPU_RUN_KF(kernel, cores, ...) kernel(__VA_ARGS__)
''')
    probe = tmp_path/"probe.cpp"; probe.write_text(validation.paired_probe())
    result = subprocess.run([compiler, "-std=c++17", "-fsyntax-only", str(probe)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout+result.stderr
