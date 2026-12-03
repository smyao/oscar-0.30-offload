"""Host-only gates for default 4acc7e6 withdrawal after archive #186/#187.

Archive #126/#145/#164/#172 and complete startup D.4 were reviewed.
D.4(1): bounded attention readers return to the 1150086 source identity.
D.4(2): no full-history BF16 restore or old timing claim is introduced.
D.4(3): pin the complete old reader and its CastRne/DMA ownership together.
D.4(4): retain pre-existing precise/task work; no device/speed claim.

Pins below were obtained from git show 1150086 and f3d20ba when authoring
this test. Running the tests neither invokes Git nor requires that history.
These are source regression gates, not an AscendC execution or UB proof.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from tools import generate_official_attention as generated

ROOT = Path(__file__).resolve().parents[1]
RESTORED_1150086 = {
    "decode": "6ac2f91af043214a0ea0477b933a58124e7f16b428e1fd75d558c240879a585b",
    "cluster4": "f1deff3e6824feb9cb610eea3be868bb6a0377b5a44658a9a1a2f8288f75e9e5",
    "cluster16": "1bcf9ccfe0181f3103b255f67589845a9d83b4e232baa9aa11561b61326d8264",
}
PUBLISHERS_1150086 = {
    ("decode", "PublishKv"): "03ba4f862a0f46d89cec0e2f5b901831077c505805e3ce554e32847a54fba6ef",
    ("decode", "PipelinePublishKv"): "d49c907963947ffea27ca0ee6a7b1b405f9ff5740781e22b6fc86e236c538ecd",
    ("decode", "PublishPreciseKv"): "f14c21f77bb4312df2c7d1806934930b41a6a4ff021d36c535d413344e06437d",
    ("cluster4", "PublishHistoryKv"): "f2cbc53584046897fbf5b6016bea7c79ba67e5916f6814f8e5dacd5c29f95186",
    ("cluster16", "PublishHistoryKv"): "f2cbc53584046897fbf5b6016bea7c79ba67e5916f6814f8e5dacd5c29f95186",
}
# Unchanged in both 1150086 and f3d20ba: original reader/RNE remain frozen.
ORIGINAL_HELPERS = {
    "csrc/kernels/attention_aligned_unpack.h": "ad8e7aee0a6521a71e9346fa12eac81f4b4356c01507a4257e5c72c866376e07",
    "csrc/kernels/attention_bf16_cast.h": "a83070f6737096c864a6be9f603a45dfbc8cfeb06dd1a0bb3e306b238fc5740f",
}
# Preserve original helpers and pre-existing precise/task work, the bca8799
# shutdown ownership fix and retired research implementations. Default
# compact/merge configuration is checked separately instead of pinning it.
RETAINED_F3D20BA = {
    "csrc/kernels/merge_lse_prefetch.cpp": "1b8ef807bb022a8859dc9fc0236e7d6421516bfdf0fe832c5f0136f75ccf76f5",
    "csrc/merge_prefetch_bindings.cpp": "e33985d9bf6a817412837e80fc883207c40e46ec5a53b165360bec23a51e88c1",
    "csrc/kernels/attention_official_tasks.cpp": "bfcc571b3917fd7f8ee187fe46aac64b5246acfcba0bb6118e5f71ef723cf06c",
    "csrc/kernels/status_guard.cpp": "01cbbcfdf99d41daf0ac1372e2ebaa8549380d543bc7c29b426814c96eb593ab",
    "oscar_ascend/integration/impl.py": "8acf26d477754bb7ee74d971f21a7506e73868c4294dda54309c79be03985191",
    "oscar_ascend/ops/cv_dispatch.py": "40a27b068cf051a8dee562340c3ea9c2133311de48c422fde9243267c7cbf5b6",
    "oscar_ascend/runtime.py": "029beb7bfe82104549819f3237cce26aefb004e88611345d50924b838dc82f62",
    "oscar_ascend/offload/transport.py": "3280369b0ce8ea14abccc2d9c22f0c81c56abde5abf7c00b26cafdf10906a59b",
    "tools/official_decode_precise_transform.py": "5ddc0202e5af8a7b42442e2ab361cbc4afe4623882f3d30700829add394127ab",
    "tools/official_decode_tasks_transform.py": "02403c5b85b1fd3b565ba873e0e7787920fffae0b442455fcd5332ce8f84ce2d",
    "tools/official_decode_score_transform.py": "fef4ef49ca0757eb90032acd65da3d6f4537bdfd4b5f3670a77561291e3a2eec",
    "tools/timer32k.py": "36a72ec8ab2f8883fda632307f6200919dbf493805b6679c878f41eec3ac336a",
    "tools/build_c16_timer.py": "42f25b534121236782286786ceecb14aa4af12346760a110b2553029cc932024",
    "tools/summarize_timer.py": "253a5853ae5fafe8915cd6cb2a40789f4178ed9d8dc3d5807f9bc196102421c2",
}


def digest(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def source_path(family: str) -> Path:
    return ROOT / f"csrc/kernels/attention_cv_official_{family}.cpp"


@pytest.mark.parametrize("family,expected", RESTORED_1150086.items())
def test_host_complete_readers_match_pre_4acc_source_identity(family, expected):
    source = source_path(family).read_text()
    assert digest(source) == expected
    assert '#include "attention_aligned_unpack.h"' in source
    assert "oscar_ascend_aligned::Unpack<" in source


@pytest.mark.parametrize("family", RESTORED_1150086)
def test_host_default_packaged_generation_actually_uses_restored_readers(family):
    path = source_path(family)
    source = generated.outputs()[path]
    assert source == path.read_text()
    expected = (generated.decode(precise=True, tasks=True, lut=False, score=False)
                if family == "decode" else generated.cluster(int(family[7:]), lut=False))
    assert source == expected


@pytest.mark.parametrize("identity,expected", PUBLISHERS_1150086.items())
def test_host_original_publication_rne_and_dma_ownership_are_paired(identity, expected):
    family, name = identity
    source = source_path(family).read_text()
    begin, end = generated.function_bounds(source, name)
    body = source[begin:end]
    # Exact function identity covers output addresses, casts and all fences.
    assert digest(body) == expected
    assert "oscar_bf16::CastRne(" in body
    assert "Fence<HardEvent::V_MTE3>();" in body
    assert "Fence<HardEvent::MTE3_V>();" in body
    assert "g.dequantMode" not in body
    if name != "PublishPreciseKv":
        assert "if(" not in body  # History conversion may not be skipped.


def test_host_lut_helper_has_no_production_include_or_call():
    for path in (ROOT / "csrc").rglob("*"):
        if path.suffix not in {".h", ".hpp", ".cpp", ".cce"}:
            continue
        source = path.read_text()
        assert '"attention_official_lut_unpack.h"' not in source, path
        assert "oscar_official_lut::" not in source, path


@pytest.mark.parametrize("path,expected", {**ORIGINAL_HELPERS, **RETAINED_F3D20BA}.items())
def test_host_frozen_helpers_and_independent_changes_are_byte_identical(path, expected):
    assert digest((ROOT / path).read_bytes()) == expected
