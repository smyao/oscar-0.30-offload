"""Archive #126/#145/#148/#164/#172: paired C4 functional validation.

D.4(1) checks the bounded fused INT2 reader; (2) the failed full-history
restore is never recreated; (3) the original 232b C4 and current candidate
consume identical inputs, with bytewise outputs and the frozen v4 oracle;
(4) this produces no timing, target-NPU, graph, or model-quality evidence.

Host-only source preparation (no SDK, network, Git, or NPU required)::

    python3 -m tools.validate_cluster4_l1 stage --output /tmp/oscar-c4-l1

In an existing local AArch64 CANN CPU-debug environment, run the actual
two-arm kernels; the report directory must be fresh::

    python3 -m tools.validate_cluster4_l1 run --output /tmp/oscar-c4-cpu \
        --sdk /usr/local/Ascend/cann-9.1.0 --mode 0 --mode 1

CPU-debug cannot prove asynchronous DMA ownership (#145). Real graph/device
checks remain in tools.probe_official_attention and are not run here.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

from .generate_official_attention import cluster, replace
from .phase import atomic_json, run_phase

ROOT = Path(__file__).resolve().parents[1]
BASELINE_SHA256 = "5069fa48b89a72d78b269b42c50be833007dd24e3bd05eceda0a62ceec722858"
CANDIDATE = "oscar_attention_cv_official_cluster4_kernel"
CONTROL = "oscar_attention_cv_official_cluster4_l1_control_kernel"
SOURCE_PATH = Path("csrc/kernels/attention_cv_official_cluster4.cpp")


@dataclass(frozen=True)
class Case:
    name: str
    context: int
    kv_heads: int = 1
    recent: int = 16
    queries: int = 85
    metadata_fault: int = -1
    qr_fault: int = -1


CASES = (
    Case("mature_kv256_tail", 337),
    Case("mature_cross_page_two_heads", 577, kv_heads=2),
    Case("metadata_second_tile", 577, metadata_fault=336),
    Case("late_member_query_fault", 337, qr_fault=63),
    Case("all_masked_history", 96, recent=256),
    Case("independent_tail_only", 577, queries=22),
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def baseline_source() -> str:
    """The control remains the pinned 232b generator result after HEAD moves."""
    source = cluster(4, optimize=False)
    if sha256(source.encode()) != BASELINE_SHA256:
        raise ValueError("232b C4 control identity changed; refuse a moving baseline")
    return source


def paired_probe() -> str:
    source = (ROOT / "csrc/experiments/official_math_20261021/cluster_probe.cpp").read_text()
    source = replace(source,
        'extern "C" void oscar_attention_cv_official_cluster16_kernel(CV_ARGS);',
        f'extern "C" void {CONTROL}(CV_ARGS);')
    source = replace(source,
        '(std::string(argv[1])!="c4" && std::string(argv[1])!="c16")',
        '(std::string(argv[1])!="c4")')
    source = replace(source,
        '    if(mode=="c4"){CV_CALL(oscar_attention_cv_official_cluster4_kernel);}else{CV_CALL(oscar_attention_cv_official_cluster16_kernel);}',
        f'''    // #145: CPU numerics do not certify asynchronous DMA ordering.
    // Both arms consume the same GM addresses, unchanged prepared tasks and
    // separately poisoned scratch/output storage. Never accept a stale output.
    std::memset(work.ptr,0xFF,work.size);
    CV_CALL({CONTROL});
    guards();immutable();CheckStatuses(status,dir,fault!=0);
    if(std::memcmp(tasks.ptr,oldTasks.data(),tasks.size))throw std::runtime_error("control modified tasks");
    std::vector<std::vector<uint8_t>> controlOutputs;
    for(const auto* gm:{{&partial,&lse,&status,&stats}})
      controlOutputs.emplace_back(gm->ptr,gm->ptr+gm->size);
    for(auto* gm:{{&partial,&lse,&status,&stats}})std::memset(gm->ptr,0xC6,gm->size);
    std::memset(work.ptr,0xFF,work.size);
    CV_CALL({CANDIDATE});
    guards();immutable();
    {{size_t i=0;for(const auto* gm:{{&partial,&lse,&status,&stats}}) {{
      if(std::memcmp(gm->ptr,controlOutputs[i].data(),gm->size))
        throw std::runtime_error("C4 candidate/control bitwise mismatch output="+std::to_string(i));
      ++i;
    }}}}''')
    source = replace(source,
        '    if(independent!=hk*splits)throw std::runtime_error("tail C1 leader missing");',
        '''    int64_t expectedIndependent=-1;
    std::ifstream expectedCounts(dir+"/expected_counts.txt");
    if(!(expectedCounts>>expectedIndependent) || independent!=expectedIndependent)
      throw std::runtime_error("independent C1 leader count differs");''')
    source = replace(source,
        '<<",\\"includes_bf16_rv\\":false,',
        '<<",\\"paired_bitwise\\":true,\\"same_input_addresses\\":true,\\"includes_bf16_rv\\":false,')
    return source


def stage(output: Path) -> dict:
    control = baseline_source()
    candidate = (ROOT / SOURCE_PATH).read_text()
    if candidate != cluster(4, lut=False):
        raise ValueError("current C4 file differs from its audited generator")
    probe = paired_probe()
    output.mkdir(parents=True, exist_ok=False)
    (output / "control.cpp").write_text(control.replace(
        "attention_cv_official_cluster4", "attention_cv_official_cluster4_l1_control"))
    (output / "candidate.cpp").write_text(candidate)
    (output / "probe.cpp").write_text(probe)
    # Includes stay read-only in this project; no native tree or SDK is copied.
    cmake = '''cmake_minimum_required(VERSION 3.18)
project(oscar_c4_l1_paired_cpu LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(tikicpulib REQUIRED PATHS "${ASCEND_HOME_PATH}/tools/tikicpulib/lib/cmake" NO_DEFAULT_PATH)
add_executable(oscar_c4_l1_paired_cpu probe.cpp candidate.cpp control.cpp
 "@ROOT@/csrc/kernels/attention_official_tasks.cpp" "@ROOT@/csrc/kernels/merge_lse.cpp")
target_link_libraries(oscar_c4_l1_paired_cpu PRIVATE tikicpulib::Ascend910B4)
target_include_directories(oscar_c4_l1_paired_cpu PRIVATE "@ROOT@/csrc/kernels")
target_include_directories(oscar_c4_l1_paired_cpu SYSTEM AFTER PRIVATE "${ASCEND_HOME_PATH}/aarch64-linux/asc/include")
target_compile_options(oscar_c4_l1_paired_cpu PRIVATE -O0 -g)
'''.replace("@ROOT@", str(ROOT))
    (output / "CMakeLists.txt").write_text(cmake)
    # Freeze every repository file that this isolated build/oracle may read.
    paths = set()
    for directory in ("csrc/kernels", "csrc/include", "tools", "oscar_ascend", "configs"):
        paths.update(path for path in (ROOT / directory).rglob("*")
                     if path.is_file() and path.suffix in (".cpp", ".h", ".py", ".json"))
    paths.add(ROOT / "csrc/experiments/official_math_20261021/fixture.py")
    manifest = {"status": "staged", "control_sha256": BASELINE_SHA256,
                "candidate_sha256": sha256(candidate.encode()),
                "cpu_debug": "not_run", "NPU": "not_run", "graph": "not_run", "performance": "not_run",
                "repository_sources": {str(path.relative_to(ROOT)): sha256(path.read_bytes()) for path in sorted(paths)},
                "staged_sources": {path.name: sha256(path.read_bytes()) for path in sorted(output.iterdir())}}
    atomic_json(output / "source_manifest.json", manifest)
    return manifest


def verify_sources(output: Path, manifest: dict) -> None:
    for relative, digest in manifest["repository_sources"].items():
        if sha256((ROOT / relative).read_bytes()) != digest:
            raise ValueError("validation source changed: " + relative)
    for relative, digest in manifest["staged_sources"].items():
        if sha256((output / relative).read_bytes()) != digest:
            raise ValueError("staged validation source changed: " + relative)


def make_case(folder: Path, case: Case) -> dict:
    """Independent original BF16 inputs; packed cache follows the v4 oracle."""
    import torch
    from . import probe_history_reuse as reuse
    from .official_fixture import make_fixture
    from csrc.experiments.official_math_20261021.fixture import dump

    folder.mkdir(parents=True, exist_ok=False)
    hk, active = case.kv_heads, case.queries
    clusters = active // 84
    fault = case.metadata_fault >= 0 or case.qr_fault >= 0
    shape = reuse.Shape(case.name, (active,), (case.context,), 256, hk, 1, bool(clusters),
                        speed_gate=False, recent_tokens=case.recent, padded_tokens=active+1,
                        corrupt_metadata=case.metadata_fault >= 0,
                        corrupt_position=max(0, case.metadata_fault),
                        corrupt_qr=case.qr_fault >= 0, corrupt_qr_token=max(0, case.qr_fault))
    fixture = make_fixture(torch, shape)
    data = fixture["cpu"]
    # The padded input row is invalid on purpose; neither arm may read it.
    for name in ("q", "qr", "ck", "cv"):
        data[name][active:] = float("nan")
    positions = torch.full((active+1,), -1, dtype=torch.int64)
    positions[:active] = torch.arange(case.context, case.context+active)
    data["expected_positions"] = positions
    checks = []
    if case.metadata_fault >= 0:
        lane = ((case.metadata_fault - 64) % 32) // 16
        checks.extend(((qb*hk+hk-1)*3, lane, 3) for qb in range(0, active, 21))
    if case.qr_fault >= 0:
        qb = case.qr_fault // 21 * 21
        checks.append((qb*hk*3, (case.qr_fault-qb)*6//64, 2))
    data["required_status_checks"] = torch.tensor(checks, dtype=torch.int64).reshape(-1, 3)
    torch.save(fixture, folder / "fixture.pt")
    for name, value in data.items():
        dump(folder / (name + ".bin"), value)
    dump(folder / "raw_striped.bin", data["raw"])
    dims = (active+1, 6*hk, hk, 256, case.context, 64, case.recent, 3, reuse.BLOCK_TOKENS,
            fixture["blocks"], reuse.PREFIX, fixture["stride"], 2, 1, 1, data["table"].shape[1])
    (folder / "shape.txt").write_text(" ".join(map(str, dims)) + "\n")
    (folder / "case_flags.txt").write_text(str(int(fault)) + "\n")
    (folder / "cluster_flags.txt").write_text(f"0 {hk*clusters} {case.metadata_fault} {case.qr_fault}\n")
    (folder / "expected_counts.txt").write_text(str(((active+20)//21-4*clusters)*hk) + "\n")
    return fixture


def run(output: Path, sdk: Path, modes: list[int], selected: list[str] | None = None) -> dict:
    # Detect missing tools before creating output or calling any SDK executable.
    if not (sdk / "tools/tikicpulib/lib/cmake").is_dir():
        raise ValueError("official local CANN CPU-debug SDK is unavailable: " + str(sdk))
    if shutil.which("cmake") is None:
        raise ValueError("cmake is unavailable")
    names = {case.name for case in CASES}
    if selected and set(selected) - names:
        raise ValueError("unknown C4 case: " + ", ".join(sorted(set(selected)-names)))
    if not modes or any(mode not in (0, 1) for mode in modes):
        raise ValueError("dequant modes must be 0 or 1")
    output.mkdir(parents=True, exist_ok=False)
    sources = output / "sources"
    manifest = stage(sources)
    report = {"status": "running", "scope": "official_CANN_CPU_debug_paired_C4",
              "NPU": "not_run", "graph": "not_run", "performance": "not_run", "cases": [], "phases": []}
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(str(sdk / path) for path in
        ("lib64", "tools/tikicpulib/lib", "tools/tikicpulib/lib/Ascend910B4")) + ":" + env.get("LD_LIBRARY_PATH", "")
    env.update(OSCAR_ENABLED="0", TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    # SDK traces are owned by this fresh directory; do not touch other runs.
    work = output / "sdk-work"
    work.mkdir()
    def phase(name: str, command: list[str], timeout: int = 180):
        verify_sources(sources, manifest)
        result = run_phase(name, command, cwd=work, log_dir=output / "logs", env=env,
                           timeout=timeout, grace=5, heartbeat=60)
        report["phases"].append(asdict(result))
        atomic_json(output / "summary.json", report)
        verify_sources(sources, manifest)
        if result.returncode or result.timed_out or not result.cleanup_complete:
            raise RuntimeError(f"{name} failed rc={result.returncode}; log={result.log}")
        return Path(result.log).read_text(errors="replace")
    try:
        phase("configure", ["cmake", "-S", str(sources), "-B", str(output / "build"),
                            "-DASCEND_HOME_PATH=" + str(sdk)])
        phase("build", ["cmake", "--build", str(output / "build"), "--parallel", "2"], 900)
        from csrc.experiments.official_math_20261021.fixture import golden
        import torch
        torch.set_num_threads(1)
        for case in CASES:
            if selected and case.name not in selected:
                continue
            folder = output / "fixtures" / case.name
            make_case(folder, case)
            for mode in dict.fromkeys(modes):
                label = case.name + "_mode" + str(mode)
                dest = output / "outputs" / label
                dest.mkdir(parents=True)
                command = [str(output / "build/oscar_c4_l1_paired_cpu"), "c4", str(folder), str(dest), str(mode)]
                phase(label + "-prepare", command + ["prepare-only"])
                golden(folder, dest, mode)
                log = phase(label + "-paired", command)
                markers = [json.loads(line) for line in log.splitlines()
                           if line.startswith('{"backend":"ascendc_cpu_debug"')]
                if (len(markers) != 1 or markers[0].get("status") != "passed"
                        or markers[0].get("paired_bitwise") is not True
                        or "[ERROR]" in log or "error happened!" in log):
                    raise RuntimeError(label + " missing successful full paired CPU evidence")
                report["cases"].append({"case": asdict(case), "mode": mode, "result": markers[0],
                                        "outputs": {p.name: sha256(p.read_bytes()) for p in sorted(dest.glob("*.bin"))}})
                atomic_json(output / "summary.json", report)
        report["status"] = "passed"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        atomic_json(output / "summary.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("stage")
    prepare.add_argument("--output", type=Path, required=True)
    execute = sub.add_parser("run")
    execute.add_argument("--output", type=Path, required=True)
    execute.add_argument("--sdk", type=Path, default=Path("/usr/local/Ascend/cann-9.1.0"))
    execute.add_argument("--mode", type=int, choices=(0, 1), action="append")
    execute.add_argument("--case", choices=tuple(case.name for case in CASES), action="append")
    args = parser.parse_args()
    if args.command == "stage":
        result = stage(args.output.resolve())
        print(json.dumps({key: result[key] for key in ("status", "control_sha256", "candidate_sha256", "cpu_debug", "NPU", "graph", "performance")}))
    else:
        result = run(args.output.resolve(), args.sdk.resolve(), args.mode or [0], args.case)
        print(json.dumps({"status": result["status"], "cases": len(result["cases"]), "NPU": "not_run", "graph": "not_run", "performance": "not_run"}))


if __name__ == "__main__":
    main()
