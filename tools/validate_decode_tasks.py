"""Archive #126/#145/#148/#164/#172: paired decode task-efficiency checks.

D.4 four questions: no full-history materialization; bounded metadata only;
no changed arithmetic/ownership; elapsed time is not measured or a speed claim.
The SDK harness uses real prepare, frozen c1f5d5e control, guards and changed
inputs at fixed addresses. Host fixture tests cannot certify CANN, NPU races,
graph replay, model accuracy or performance. Malformed tasks are explicitly
labelled post-prepare mutations and never accepted as oracle-valid inputs.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shutil

from . import validate_decode_precise as prior
from .generate_official_attention import decode, replace
from .phase import atomic_json, run_phase
from .validate_cluster4_l1 import sha256, verify_sources

ROOT = Path(__file__).resolve().parents[1]
BASELINE_SHA256 = "5a067267a8cc0cb9ab9de976bb12db2b8671fc0e74738928002ca82dd60e00b8"
SOURCE_PATH = prior.SOURCE_PATH


@dataclass(frozen=True)
class Case:
    name: str
    family: str
    variant: str
    splits: int = 5
    recent: int = 16


CASES = tuple(Case(f"{family}_{variant}", family, variant)
              for family in ("q4", "q1")
              for variant in ("cross_tile", "empty_intervals", "holes", "all_padding",
                              "empty_q_nan", "empty_qr_nan", "empty_q_inf", "empty_q_overflow",
                              "task_error", "bad_qbegin", "zero_count")) + (
                                  Case("q4_empty_q_lane1_nan", "q4", "empty_q_lane1_nan"),)


def baseline_source() -> str:
    source = decode(optimize=False, precise=True, tasks=False)
    if sha256(source.encode()) != BASELINE_SHA256:
        raise ValueError("c1f5d5e task control changed; refuse moving baseline")
    return source


def paired_probe() -> str:
    source = prior.paired_probe().replace("precise_control", "tasks_control")
    # Corruption is applied only after real prepare. The saved task bytes and
    # the second prepare pass must agree including these explicit mutations.
    anchor = "    if(argc==6) {\n      Write(output+\"/tasks.bin\",tasks.ptr,tasks.size);"
    source = replace(source, anchor, '''    std::ifstream patchFile(dir+"/task_patches.bin",std::ios::binary|std::ios::ate);
    const std::streamoff patchBytes=patchFile.tellg();
    if(patchBytes<0 || patchBytes%24)throw std::runtime_error("task patch manifest missing");
    const auto patches=Read(dir+"/task_patches.bin",static_cast<size_t>(patchBytes));
    for(int64_t p=0;p<patchBytes/8;p+=3) {
      const int64_t id=At<int64_t>(patches.data(),p),column=At<int64_t>(patches.data(),p+1),value=At<int64_t>(patches.data(),p+2);
      if(id<0 || id>=taskCount || (column!=0 && column!=1 && column!=10))throw std::runtime_error("unsupported explicit task mutation");
      std::memcpy(tasks.ptr+(id*16+column)*8,&value,8);
    }
    if(argc==6) {
      Write(output+"/tasks.bin",tasks.ptr,tasks.size);''')
    begin = source.index("    // qcount==0 is a follower,")
    end = source.index("    const float scale=", begin)
    source = source[:begin] + '''    // Output-domain contract is independent of the optimization. A malformed
    // taskError publishes ONE token; qcount==0 publishes only status. Bounds
    // failure leaves partial/LSE untouched. Valid tasks own their whole group.
    std::vector<int> owners(static_cast<size_t>(n*hq*segments),0);
    for(int64_t id=0;id<taskCount;++id) {
      const int64_t qb=At<int64_t>(tasks.ptr,id*16),count=At<int64_t>(tasks.ptr,id*16+1);
      if(count==0)continue;
      const int64_t head=At<int64_t>(tasks.ptr,id*16+2),segment=At<int64_t>(tasks.ptr,id*16+6);
      if(qb<0 || qb>=n || head<0 || head>=hk || segment<0 || segment>=segments)continue;
      const int64_t rows=(count<0 || At<int64_t>(tasks.ptr,id*16+10)!=0)?1:count;
      if(rows<1 || qb+rows>n || rows>(mode=="q1"?1:4))throw std::runtime_error("fixture output owner range differs");
      for(int64_t token=qb;token<qb+rows;++token)for(int64_t h=head*(hq/hk);h<(head+1)*(hq/hk);++h)
        ++owners[(token*hq+h)*segments+segment];
    }
    for(int value:owners)if(value>1)throw std::runtime_error("partial/LSE duplicate output owner");
    auto poisonOutputs=[&](uint8_t value) {
      std::memset(partial.ptr,0xA6,partial.size);std::memset(lse.ptr,0xA6,lse.size);
      for(size_t row=0;row<owners.size();++row)if(owners[row]) {
        std::memset(partial.ptr+row*d*4,value,d*4);std::memset(lse.ptr+row*4,value,4);
      }
      std::memset(status.ptr,value,status.size);
    };
    auto checkWriteDomain=[&](uint8_t value) {
      for(size_t row=0;row<owners.size();++row)for(const auto& item:std::vector<std::pair<const uint8_t*,size_t>>{
          {partial.ptr+row*d*4,static_cast<size_t>(d*4)},{lse.ptr+row*4,4}}) {
        for(size_t word=0;word<item.second;word+=4) {
          const uint32_t actual=At<uint32_t>(item.first,word/4);
          if(!owners[row] && actual!=0xA6A6A6A6U)throw std::runtime_error("unowned output changed");
          if(owners[row] && actual==uint32_t(value)*0x01010101U)throw std::runtime_error("owned output was not written");
        }
      }
    };
''' + source[end:]
    source = replace(source, "    for(auto* gm:{&partial,&lse,&status})std::memset(gm->ptr,0xA6,gm->size);", "    poisonOutputs(0xA6);")
    source = replace(source, "    for(auto* gm:{&partial,&lse,&status})std::memset(gm->ptr,0xC6,gm->size);", "    poisonOutputs(0xC6);")
    source = replace(source, "    guards();immutable();CheckStatuses(status,dir,fault!=0);\n    if(std::memcmp(tasks.ptr,oldTasks.data(),tasks.size))throw std::runtime_error(\"control modified tasks\");",
                     "    guards();immutable();CheckStatuses(status,dir,fault!=0);checkWriteDomain(0xA6);\n    if(std::memcmp(tasks.ptr,oldTasks.data(),tasks.size))throw std::runtime_error(\"control modified tasks\");")
    source = replace(source, "    {size_t i=0;for(const auto* gm:{&partial,&lse,&status}) {", "    checkWriteDomain(0xC6);\n    {size_t i=0;for(const auto* gm:{&partial,&lse,&status}) {")
    # A zero-count fault can be semantically healthy (status==0), yet contains
    # deliberate unowned partials and must not enter the legitimate oracle.
    source = replace(source, "    if(!fault) {\n      partialError=", "    if(!fault && patchBytes==0) {\n      partialError=")
    source = replace(source, '(fault?"false":"true")', '((fault || patchBytes)?"false":"true")')
    return source.replace("precise candidate/control", "tasks candidate/control")


def make_case(folder: Path, case: Case, replay: int) -> dict:
    import torch
    from . import probe_history_reuse as reuse
    from .official_fixture import make_fixture
    from csrc.experiments.official_math_20261021.fixture import dump
    folder.mkdir(parents=True, exist_ok=False)
    qlens = (1, 3, 2, 4) if case.family == "q4" else (1, 1, 1, 1)
    empty = case.variant.startswith("empty")
    contexts = ((0, 1+replay, 17+replay, 62+replay) if empty
                else tuple(c+replay for c in (517, 641, 389, 777)))
    hk, active, n = 2, sum(qlens), 13
    shape = reuse.Shape(case.name, qlens, contexts, 256, hk, case.splits, False,
                        speed_gate=False, recent_tokens=case.recent, padded_tokens=n,
                        slot_context=case.family == "q1")
    fixture = make_fixture(torch, shape); data = fixture["cpu"]
    if replay:
        for name in ("q", "qr", "ck", "cv", "wk", "wv"):
            data[name].neg_()
    special = torch.tensor([0, -32768, 1, -32767, 127, -32641, 128, -32640], dtype=torch.int16).view(torch.bfloat16)
    for name in ("q", "qr", "ck", "cv"):
        data[name][0, 0, :8] = special.flip(0) if replay else special
        data[name][active:] = float("nan")
    for name in ("wk", "wv"):
        data[name][data["tags"] < 0] = float("nan")
    positions = torch.full((n,), -1, dtype=torch.int64)
    positions[:active] = torch.cat([torch.arange(c, c+q) for c, q in zip(contexts, qlens)])
    if case.variant == "holes":
        holes = (2, 7) if case.family == "q4" else (1,)
        for token in holes:
            data["slots"][token] = -1; positions[token] = -1
            # Current K/V are dense query-source buffers even across holes.
            # Only an ignored query is poisoned, not a potentially live KV.
            data["q"][token] = float("nan"); data["qr"][token] = float("nan")
    if case.variant == "all_padding":
        data["slots"].fill_(-1); positions.fill_(-1)
        for name in ("q", "qr", "ck", "cv"):
            data[name].fill_(float("nan"))
    checks, patches = [], []
    if case.variant in ("empty_q_nan", "empty_q_inf"):
        data["q"][0, 0, 0] = float("inf") if case.variant.endswith("inf") else float("nan")
        checks.append((case.splits, 0, 2))  # source1 is empty at context0
    elif case.variant == "empty_q_overflow":
        data["q"][0, 0].fill_(torch.finfo(torch.bfloat16).max)
        checks.append((case.splits, 0, 2))
    elif case.variant == "empty_q_lane1_nan":
        data["q"][9, 0, 0] = float("nan")
        task = 6*hk*3*case.splits+3*case.splits-1  # fifth current split is empty
        checks.extend(((task, 0, 0), (task, 1, 2)))
    elif case.variant == "empty_qr_nan":
        data["qr"][0, 0, 0] = float("nan"); checks.append((0, 0, 2))
    elif case.variant in ("task_error", "bad_qbegin", "zero_count"):
        token = 6 if case.family == "q4" else 2
        task = token*hk*3*case.splits
        if case.variant == "task_error":
            patches.append((task, 10, 7)); checks.extend(((task, 0, 7), (task, 1, 7)))
        elif case.variant == "bad_qbegin":
            patches.append((task, 0, n)); checks.extend(((task, 0, 1), (task, 1, 1)))
        else:
            patches.extend(((task, 1, 0), (task, 10, 7)))
            checks.extend(((task, 0, 0), (task, 1, 0)))
    data["expected_positions"] = positions
    data["required_status_checks"] = torch.tensor(checks, dtype=torch.int64).reshape(-1, 3)
    data["task_patches"] = torch.tensor(patches, dtype=torch.int64).reshape(-1, 3)
    fixture["task_provenance"] = "actual_prepare_plus_explicit_corruption" if patches else "actual_prepare"
    torch.save(fixture, folder / "fixture.pt")
    for name, value in data.items():
        dump(folder / (name+".bin"), value)
    dump(folder / "raw_striped.bin", data["raw"])
    dims = (n, 6*hk, hk, 256, contexts[0], 64, case.recent, 3, reuse.BLOCK_TOKENS,
            fixture["blocks"], reuse.PREFIX, fixture["stride"], 2, len(qlens), case.splits, data["table"].shape[1])
    (folder / "shape.txt").write_text(" ".join(map(str, dims))+"\n")
    fault = any(code != 0 for _, _, code in checks)
    (folder / "case_flags.txt").write_text(str(int(fault))+"\n")
    atomic_json(folder / "provenance.json", {"task_provenance": fixture["task_provenance"], "case": asdict(case), "replay": replay})
    return fixture


def stage(output: Path) -> dict:
    control = baseline_source()
    candidate = (ROOT / SOURCE_PATH).read_text()
    if candidate != decode(optimize=False, precise=True, tasks=True, lut=False, score=False):
        raise ValueError("current decode differs from tasks generator")
    output.mkdir(parents=True, exist_ok=False)
    (output / "control.cpp").write_text(control.replace("attention_cv_official_decode", "attention_cv_tasks_control"))
    (output / "candidate.cpp").write_text(candidate)
    (output / "probe.cpp").write_text(paired_probe())
    (output / "CMakeLists.txt").write_text('''cmake_minimum_required(VERSION 3.18)
project(oscar_decode_tasks_cpu LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(tikicpulib REQUIRED PATHS "${ASCEND_HOME_PATH}/tools/tikicpulib/lib/cmake" NO_DEFAULT_PATH)
add_executable(oscar_decode_tasks_cpu probe.cpp candidate.cpp control.cpp
 "@ROOT@/csrc/kernels/attention_official_tasks.cpp" "@ROOT@/csrc/kernels/merge_lse.cpp")
target_link_libraries(oscar_decode_tasks_cpu PRIVATE tikicpulib::Ascend910B4)
target_include_directories(oscar_decode_tasks_cpu PRIVATE "@ROOT@/csrc/kernels")
target_include_directories(oscar_decode_tasks_cpu SYSTEM AFTER PRIVATE "${ASCEND_HOME_PATH}/aarch64-linux/asc/include")
target_compile_options(oscar_decode_tasks_cpu PRIVATE -O0 -g)
'''.replace("@ROOT@", str(ROOT)))
    paths = {p for directory in ("csrc/kernels", "csrc/include", "tools", "oscar_ascend", "configs")
             for p in (ROOT / directory).rglob("*") if p.is_file() and p.suffix in (".py", ".cpp", ".h", ".json")}
    paths.add(ROOT / "csrc/experiments/official_math_20261021/fixture.py")
    manifest = {"status": "staged", "control_sha256": BASELINE_SHA256,
                "candidate_sha256": sha256(candidate.encode()),
                "cpu_debug": "not_run", "NPU": "not_run", "graph": "not_run", "performance": "not_run",
                "repository_sources": {str(p.relative_to(ROOT)): sha256(p.read_bytes()) for p in sorted(paths)},
                "staged_sources": {p.name: sha256(p.read_bytes()) for p in sorted(output.iterdir())}}
    atomic_json(output / "source_manifest.json", manifest)
    return manifest


def golden(folder, output, mode):
    # Explicitly corrupted task tables are never passed as legitimate numeric
    # oracle inputs, including qcount==0 whose original status remains zero.
    import torch
    from csrc.experiments.official_math_20261021.fixture import dump, golden as original
    fixture = torch.load(folder / "fixture.pt", weights_only=False)
    if fixture["cpu"]["task_patches"].numel():
        dump(output / "rv_bf16.bin", fixture["cpu"]["rv"])
    else:
        original(folder, output, mode)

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
    report = {"status": "running", "scope": "official_CANN_CPU_debug_paired_decode_tasks",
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
        from tools.validate_decode_tasks import golden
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
                command = [str(output / "build/oscar_decode_tasks_cpu"), case.family, str(folder), str(dest), str(mode)]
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
    parser.add_argument("command", choices=("stage", "run"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sdk", type=Path, default=Path("/usr/local/Ascend/cann-9.1.0"))
    parser.add_argument("--mode", type=int, choices=(0, 1), action="append")
    parser.add_argument("--case", choices=tuple(c.name for c in CASES), action="append")
    args = parser.parse_args()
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
