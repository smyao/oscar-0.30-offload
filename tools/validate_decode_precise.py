"""Archive #126/#145/#148/#164/#172: paired precise-BF16 decode checks.

D.4: exercise the existing bounded fused reader, never full-history restore;
fixed-address control/candidate runs preserve its arithmetic and error domain.
No timing is collected. Host bit proofs, SDK CPU execution, target completion,
graph and model quality are separate; #145 races cannot be certified by CPU.

Stage without an SDK: python3 -m tools.validate_decode_precise stage --output DIR
Run only in a local CANN CPU-debug environment: use ``run --output DIR --sdk SDK``.
The output directory must be new. Neither command connects to an NPU.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shutil

from .generate_official_attention import decode, replace
from .phase import atomic_json, run_phase
from .validate_cluster4_l1 import sha256, verify_sources

ROOT = Path(__file__).resolve().parents[1]
BASELINE_SHA256 = "817a5cbb7738e9ad572e39796838cd915a902c98301c452e21caefe6ceaebc22"
SOURCE_PATH = Path("csrc/kernels/attention_cv_official_decode.cpp")


@dataclass(frozen=True)
class Case:
    name: str
    family: str
    fault: str = ""
    splits: int = 3
    recent: int = 16


CASES = tuple(Case(f"{family}_{label}", family, fault, splits, recent)
              for family in ("q4", "q1")
              for label, fault, splits, recent in (
                  ("page_ring_tail", "", 3, 16),
                  ("window_long", "", 1, 256),
                  ("empty_current_splits", "", 5, 16),
                  ("current_nan", "current_nan", 3, 16),
                  ("current_reduce_overflow", "current_reduce_overflow", 3, 16),
                  ("window_inf", "window_inf", 3, 16),
                  ("finite_then_bad_tag", "finite_then_bad_tag", 3, 16),
                  ("bad_tag_then_finite", "bad_tag_then_finite", 3, 16),
                  ("query_nan", "query_nan", 3, 16)))


def baseline_source() -> str:
    source = decode(optimize=False, precise=False)
    if sha256(source.encode()) != BASELINE_SHA256:
        raise ValueError("232b decode control identity changed; refuse moving baseline")
    return source


def finite_bf16_roundtrip_proof() -> dict:
    """All finite encodings, independent Torch conversion (not device evidence)."""
    import torch
    bits = torch.arange(65536, dtype=torch.int32)
    finite = (bits & 0x7F80) != 0x7F80
    values = bits.to(torch.int16).view(torch.bfloat16)
    returned = values.float().bfloat16().view(torch.int16).to(torch.int32) & 0xFFFF
    if not torch.equal(returned[finite], bits[finite]):
        raise AssertionError("host finite BF16 -> FP32 -> BF16 is not bit-exact")
    return {"scope": "host_Torch_conversion_only", "finite_encodings": int(finite.sum()),
            "signed_zeros": 2, "subnormal_encodings": 254,
            "nonfinite_encodings_require_original_error_path": int((~finite).sum()),
            "CANN_cast_semantics": "not_run"}


def paired_probe() -> str:
    source = (ROOT / "csrc/experiments/official_math_20261021/probe.cpp").read_text()
    source = replace(source, '#undef CV_ARGS', '''extern "C" void oscar_attention_cv_precise_control_kernel(CV_ARGS);
extern "C" void oscar_attention_cv_precise_control_q1_kernel(CV_ARGS);
#undef CV_ARGS''')
    source = replace(source,
        '    const std::string mode=argv[1],dir=argv[2],output=argv[3];',
        '''    const std::string mode=argv[1],fixtureRoot=argv[2],outputRoot=argv[3];
    std::string dir=fixtureRoot+"/0",output=outputRoot+"/0";''')
    # This validates reader transport, not the unchanged writer. Inputs are
    # produced by the independent v4 physical-page fixture, never by either arm.
    begin = source.index('    // Independent writer input/expected bytes;')
    end = source.index('    std::vector<const Gm*> inputs=', begin)
    source = source[:begin] + '''    // Two changed-input runs reuse every GM allocation. This is a CPU
    // fixed-address check; it is not an NPU graph-capture/replay certificate.
    for(int replay=0;replay<2;++replay) {
      dir=fixtureRoot+"/"+std::to_string(replay);
      output=outputRoot+"/"+std::to_string(replay);
      for(const auto& item:std::vector<std::pair<Gm*,std::string>>{
          {&q,"q"},{&qr,"qr"},{&k,"ck"},{&v,"cv"},{&raw,"raw_striped"},
          {&table,"table"},{&wk,"wk"},{&wv,"wv"},{&tags,"tags"},
          {&starts,"starts"},{&lens,"lens"},{&slots,"slots"}}) {
        const auto bytes=Read(dir+"/"+item.second+".bin",item.first->size);
        std::memcpy(item.first->ptr,bytes.data(),bytes.size());
      }
      if(argc!=6){const auto bytes=Read(output+"/rv_bf16.bin",rv.size);std::memcpy(rv.ptr,bytes.data(),rv.size);}
''' + source[end:]
    source = replace(source,
        '<<taskCount<<"}"<<std::endl;return 0;',
        '<<taskCount<<"}"<<std::endl;continue;')
    source = replace(source,
        '    const float scale=1.0F/std::sqrt(float(d));',
        '''    // qcount==0 is a follower, not an uninitialized output row: its
    // leader publishes every grouped query. Explicitly prove full output
    // coverage before comparing differently poisoned arms (#126/#145).
    std::vector<int> owners(static_cast<size_t>(n*hq*segments),0);
    for(int64_t id=0;id<taskCount;++id) {
      const int64_t qb=At<int64_t>(tasks.ptr,id*16),count=At<int64_t>(tasks.ptr,id*16+1);
      if(count==0)continue;
      const int64_t head=At<int64_t>(tasks.ptr,id*16+2),segment=At<int64_t>(tasks.ptr,id*16+6);
      if(At<int64_t>(tasks.ptr,id*16+10)!=0 || qb<0 || head<0 || head>=hk || segment<0 || segment>=segments)
        throw std::runtime_error("fixture has unsupported malformed task");
      const int64_t rows=count<0?1:count;
      if(qb+rows>n || rows>(mode=="q1"?1:4))throw std::runtime_error("fixture output owner range differs");
      for(int64_t token=qb;token<qb+rows;++token)for(int64_t h=head*(hq/hk);h<(head+1)*(hq/hk);++h)
        ++owners[(token*hq+h)*segments+segment];
    }
    for(int value:owners)if(value!=1)throw std::runtime_error("partial/LSE slot lacks one complete output owner");
    const float scale=1.0F/std::sqrt(float(d));''')
    source = replace(source,
        '    if(mode=="q4"){CV_CALL(oscar_attention_cv_official_decode_kernel);}else{CV_CALL(oscar_attention_cv_official_decode_q1_kernel);}',
        '''    std::memset(work.ptr,0xFF,work.size);
    for(auto* gm:{&partial,&lse,&status})std::memset(gm->ptr,0xA6,gm->size);
    if(mode=="q4"){CV_CALL(oscar_attention_cv_precise_control_kernel);}else{CV_CALL(oscar_attention_cv_precise_control_q1_kernel);}
    guards();immutable();CheckStatuses(status,dir,fault!=0);
    if(std::memcmp(tasks.ptr,oldTasks.data(),tasks.size))throw std::runtime_error("control modified tasks");
    std::vector<std::vector<uint8_t>> controlOutputs;
    for(const auto* gm:{&partial,&lse,&status})controlOutputs.emplace_back(gm->ptr,gm->ptr+gm->size);
    std::memset(work.ptr,0xFF,work.size);
    for(auto* gm:{&partial,&lse,&status})std::memset(gm->ptr,0xC6,gm->size);
    if(mode=="q4"){CV_CALL(oscar_attention_cv_official_decode_kernel);}else{CV_CALL(oscar_attention_cv_official_decode_q1_kernel);}
    {size_t i=0;for(const auto* gm:{&partial,&lse,&status}) {
      if(std::memcmp(gm->ptr,controlOutputs[i].data(),gm->size))
        throw std::runtime_error("precise candidate/control bitwise mismatch output="+std::to_string(i));
      ++i;
    }}''')
    source = replace(source,
        '<<",\\"writer_bytes_exact\\":true,\\"query_copy_exact\\":true,\\"dequant_mode\\":"',
        '<<",\\"paired_bitwise\\":true,\\"same_input_addresses\\":true,\\"replay\\":"<<replay<<",\\"dequant_mode\\":"')
    source = replace(source, '    return 0;\n  }catch', '    }\n    return 0;\n  }catch')
    return source


def stage(output: Path, *, historical_precise_only: bool = False) -> dict:
    control = baseline_source()
    current = (ROOT / SOURCE_PATH).read_text()
    candidate = decode(optimize=False, precise=True)
    if current != candidate:
        if not historical_precise_only:
            raise ValueError("current decode differs from precise generator; use validate_decode_tasks for current production")
        # The old suite remains reproducible without mislabeling its control
        # as the currently deployed task candidate. Only a strict reversible
        # authorized delta is accepted; arbitrary production drift still fails.
        from tools.official_decode_tasks_transform import inverse as tasks_inverse
        from tools.official_dataflow_source import before_dataflow
        if tasks_inverse(before_dataflow(current)) != candidate:
            raise ValueError("current decode differs from task generator")
    output.mkdir(parents=True, exist_ok=False)
    (output / "control.cpp").write_text(control.replace("attention_cv_official_decode", "attention_cv_precise_control"))
    (output / "candidate.cpp").write_text(candidate)
    (output / "probe.cpp").write_text(paired_probe())
    (output / "CMakeLists.txt").write_text('''cmake_minimum_required(VERSION 3.18)
project(oscar_decode_precise_cpu LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(tikicpulib REQUIRED PATHS "${ASCEND_HOME_PATH}/tools/tikicpulib/lib/cmake" NO_DEFAULT_PATH)
add_executable(oscar_decode_precise_cpu probe.cpp candidate.cpp control.cpp
 "@ROOT@/csrc/kernels/attention_official_tasks.cpp" "@ROOT@/csrc/kernels/merge_lse.cpp")
target_link_libraries(oscar_decode_precise_cpu PRIVATE tikicpulib::Ascend910B4)
target_include_directories(oscar_decode_precise_cpu PRIVATE "@ROOT@/csrc/kernels")
target_include_directories(oscar_decode_precise_cpu SYSTEM AFTER PRIVATE "${ASCEND_HOME_PATH}/aarch64-linux/asc/include")
target_compile_options(oscar_decode_precise_cpu PRIVATE -O0 -g)
'''.replace("@ROOT@", str(ROOT)))
    paths = {p for directory in ("csrc/kernels", "csrc/include", "tools", "oscar_ascend", "configs")
             for p in (ROOT / directory).rglob("*") if p.is_file() and p.suffix in (".py", ".cpp", ".h", ".json")}
    paths.add(ROOT / "csrc/experiments/official_math_20261021/fixture.py")
    manifest = {"status": "staged", "control_sha256": BASELINE_SHA256,
                "scope": "historical_precise_only" if historical_precise_only else "production_precise",
                "current_production_validated": current == candidate,
                "candidate_sha256": sha256(candidate.encode()),
                "cpu_debug": "not_run", "NPU": "not_run", "graph": "not_run", "performance": "not_run",
                "repository_sources": {str(p.relative_to(ROOT)): sha256(p.read_bytes()) for p in sorted(paths)},
                "staged_sources": {p.name: sha256(p.read_bytes()) for p in sorted(output.iterdir())}}
    atomic_json(output / "source_manifest.json", manifest)
    return manifest


def make_case(folder: Path, case: Case, replay: int) -> dict:
    import torch
    from . import probe_history_reuse as reuse
    from .official_fixture import make_fixture
    from csrc.experiments.official_math_20261021.fixture import dump

    folder.mkdir(parents=True, exist_ok=False)
    qlens = (4, 3, 1) if case.family == "q4" else (1, 1, 1)
    # Recent rows cross the virtual128 and physical512 boundaries; request
    # pages are independently permuted by the existing fixture constructor.
    contexts = tuple(c + replay for c in (517, 641, 389))
    hk, active, n = 2, sum(qlens), 12
    shape = reuse.Shape(case.name, qlens, contexts, 256, hk, case.splits, False,
                        speed_gate=False, recent_tokens=case.recent, padded_tokens=n,
                        slot_context=case.family == "q1")
    fixture = make_fixture(torch, shape)
    data = fixture["cpu"]
    # Changed values and changed positions on replay, without reallocating.
    if replay:
        for name in ("q", "qr", "ck", "cv", "wk", "wv"):
            data[name].neg_()
    # Small special finite encodings are valid precise payload, not generated
    # via quantization; subnormals and signed zero must survive transport.
    special = torch.tensor([0, -32768, 1, -32767, 127, -32641, 128, -32640], dtype=torch.int16).view(torch.bfloat16)
    for name in ("ck", "cv"):
        data[name][0, 0, :8] = special.flip(0) if replay else special
    for name in ("q", "qr", "ck", "cv"):
        data[name][active:] = float("nan")
    # Poison unused exact slots as well; valid tags remain the only authority.
    dead = data["tags"] < 0
    for name in ("wk", "wv"):
        data[name][dead] = float("nan")
    positions = torch.full((n,), -1, dtype=torch.int64)
    positions[:active] = torch.cat([torch.arange(c, c+q) for c, q in zip(contexts, qlens)])
    data["expected_positions"] = positions
    checks = []
    def window_at(position):
        page = fixture["page_assignments"][0][position // reuse.BLOCK_TOKENS]
        within = position % reuse.BLOCK_TOKENS
        row = position if position < 64 else 64 + within % (case.recent + 3)
        return page, row
    page, row = window_at(3)
    for name in ("wk", "wv"):
        data[name][page, row, 0, :8] = special.flip(0) if replay else special
    # The first source1 split includes sink rows1/2, so lane0/head1 has a
    # known exact error; pair comparison checks every other task and lane.
    window_task = (hk-1)*3*case.splits + case.splits
    current_task = (hk-1)*3*case.splits + 2*case.splits
    if case.fault == "current_nan":
        data["cv"][0, hk-1, 0] = float("nan")
        checks.append((current_task, 0, 2))
    elif case.fault == "current_reduce_overflow":
        # Finite BF16 payload can still overflow the original FP32 reduction.
        # The candidate must retain its slow conversion/error path in this case.
        data["cv"][0, hk-1].fill_(torch.finfo(torch.bfloat16).max)
        checks.append((current_task, 0, 2))
    elif case.fault == "window_inf":
        page, row = window_at(1)
        data["wv"][page, row, hk-1, 0] = float("-inf") if replay else float("inf")
        checks.append((window_task, 0, 2))
    elif case.fault in ("finite_then_bad_tag", "bad_tag_then_finite"):
        bad, nonfinite = ((2, 1) if case.fault == "finite_then_bad_tag" else (1, 2))
        page, row = window_at(bad)
        data["tags"][page, row] = -1
        # A missing tag must prevent both reads, even if its storage is NaN.
        data["wk"][page, row] = float("nan")
        data["wv"][page, row] = float("nan")
        page, row = window_at(nonfinite)
        data["wv"][page, row, hk-1, 0] = float("nan")
        checks.append((window_task, 0, 4 if bad > nonfinite else 2))
    elif case.fault == "query_nan":
        data["qr"][0, 0, 0] = float("nan")
        checks.append((0, 0, 2))
    elif case.fault:
        raise ValueError("unknown fixture fault")
    data["required_status_checks"] = torch.tensor(checks, dtype=torch.int64).reshape(-1, 3)
    torch.save(fixture, folder / "fixture.pt")
    for name, value in data.items():
        dump(folder / (name + ".bin"), value)
    dump(folder / "raw_striped.bin", data["raw"])
    dims = (n, 6*hk, hk, 256, contexts[0], 64, case.recent, 3, reuse.BLOCK_TOKENS,
            fixture["blocks"], reuse.PREFIX, fixture["stride"], 2, len(qlens), case.splits, data["table"].shape[1])
    (folder / "shape.txt").write_text(" ".join(map(str, dims)) + "\n")
    (folder / "case_flags.txt").write_text(str(int(bool(case.fault))) + "\n")
    return fixture


def run(output: Path, sdk: Path, modes: list[int], selected: list[str] | None = None) -> dict:
    if not (sdk / "tools/tikicpulib/lib/cmake").is_dir():
        raise ValueError("official local CANN CPU-debug SDK is unavailable: " + str(sdk))
    if shutil.which("cmake") is None:
        raise ValueError("cmake is unavailable")
    if not modes or any(m not in (0, 1) for m in modes):
        raise ValueError("dequant modes must be 0 or 1")
    if selected and set(selected) - {c.name for c in CASES}:
        raise ValueError("unknown decode case")
    output.mkdir(parents=True, exist_ok=False)
    sources = output / "sources"
    manifest = stage(sources)
    report = {"status": "running", "scope": "official_CANN_CPU_debug_paired_decode",
              "NPU": "not_run", "graph": "not_run", "performance": "not_run", "cases": [], "phases": []}
    env = dict(os.environ, OSCAR_ENABLED="0", TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    env["LD_LIBRARY_PATH"] = ":".join(str(sdk / p) for p in
        ("lib64", "tools/tikicpulib/lib", "tools/tikicpulib/lib/Ascend910B4")) + ":" + env.get("LD_LIBRARY_PATH", "")
    work = output / "sdk-work"
    work.mkdir()
    def phase(name, command, timeout=180):
        verify_sources(sources, manifest)
        result = run_phase(name, command, cwd=work, log_dir=output / "logs", env=env,
                           timeout=timeout, grace=5, heartbeat=60)
        report["phases"].append(asdict(result)); atomic_json(output / "summary.json", report)
        verify_sources(sources, manifest)
        if result.returncode or result.timed_out or not result.cleanup_complete:
            raise RuntimeError(f"{name} failed rc={result.returncode}; log={result.log}")
        return Path(result.log).read_text(errors="replace")
    try:
        phase("configure", ["cmake", "-S", str(sources), "-B", str(output / "build"), "-DASCEND_HOME_PATH="+str(sdk)])
        phase("build", ["cmake", "--build", str(output / "build"), "--parallel", "2"], 900)
        import torch
        from csrc.experiments.official_math_20261021.fixture import golden
        torch.set_num_threads(1)
        for case in CASES:
            if selected and case.name not in selected:
                continue
            folder = output / "fixtures" / case.name
            for replay in (0, 1):
                make_case(folder / str(replay), case, replay)
            for mode in dict.fromkeys(modes):
                label = case.name + "_mode" + str(mode)
                dest = output / "outputs" / label
                for replay in (0, 1):
                    (dest / str(replay)).mkdir(parents=True)
                command = [str(output / "build/oscar_decode_precise_cpu"), case.family, str(folder), str(dest), str(mode)]
                phase(label+"-prepare", command+["prepare-only"])
                for replay in (0, 1):
                    golden(folder / str(replay), dest / str(replay), mode)
                log = phase(label+"-paired", command)
                markers = [json.loads(line) for line in log.splitlines() if line.startswith('{"backend":"ascendc_cpu_debug"')]
                if (len(markers) != 2 or [m.get("replay") for m in markers] != [0, 1]
                        or any(m.get("status") != "passed" or m.get("paired_bitwise") is not True for m in markers)
                        or "[ERROR]" in log or "error happened!" in log):
                    raise RuntimeError(label+" missing successful full paired CPU evidence")
                report["cases"].append({"case": asdict(case), "mode": mode, "results": markers,
                    "outputs": {str(p.relative_to(dest)): sha256(p.read_bytes()) for p in sorted(dest.rglob("*.bin"))}})
                atomic_json(output / "summary.json", report)
        report["status"] = "passed"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        atomic_json(output / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("stage", "run", "host-proof"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sdk", type=Path, default=Path("/usr/local/Ascend/cann-9.1.0"))
    parser.add_argument("--mode", type=int, choices=(0, 1), action="append")
    parser.add_argument("--case", choices=tuple(c.name for c in CASES), action="append")
    args = parser.parse_args()
    if args.command == "host-proof":
        print(json.dumps(finite_bf16_roundtrip_proof())); return
    if args.output is None:
        parser.error("--output is required")
    if args.command == "stage":
        result = stage(args.output.resolve())
        print(json.dumps({k: result[k] for k in ("status", "control_sha256", "candidate_sha256", "cpu_debug", "NPU", "graph", "performance")}))
    else:
        result = run(args.output.resolve(), args.sdk.resolve(), args.mode or [0], args.case)
        print(json.dumps({"status": result["status"], "cases": len(result["cases"]), "NPU": "not_run", "graph": "not_run", "performance": "not_run"}))


if __name__ == "__main__":
    main()
