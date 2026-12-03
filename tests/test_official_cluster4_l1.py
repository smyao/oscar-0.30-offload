"""C4 transport-only source gates; these do not execute an AscendC kernel.

Archive #126/#145/#148/#164/#172 and full D.4: preserve numerical code,
error domains, score-slot ownership, and bounded storage while reusing B1.
The paired SDK execution is provided by tools.validate_cluster4_l1.
"""
import hashlib
from pathlib import Path
import re

import pytest

from tools import generate_official_attention as generated
from tools import official_cluster4_l1_transform as resident

ROOT = Path(__file__).resolve().parents[1]


def function(source, name):
    begin, end = generated.function_bounds(source, name)
    return source[begin:end]


def sources():
    return generated.cluster(4, optimize=False), generated.cluster(4)


def test_exact_transport_inverse_keeps_the_accepted_c4_source():
    old, new = sources()
    assert hashlib.sha256(old.encode()).hexdigest() == resident.MOTHER_SHA256
    assert resident.inverse(new) == old
    assert resident.transform(old) == new
    from tools.official_dataflow_source import before_dataflow
    assert before_dataflow((ROOT / 'csrc/kernels/attention_cv_official_cluster4.cpp').read_text()) == new


def test_all_unmodified_functions_and_every_cross_core_handshake_are_pinned():
    old, new = sources()
    changed = {'Init', 'Matmul', 'MatmulAtomic', 'CubeCluster'}
    names = re.findall(r'^  __aicore__ void (\w+)\(', old, re.MULTILINE)
    for name in names:
        if name not in changed:
            assert function(old, name) == function(new, name), name
    for name in ('CubeTask', 'CubeCluster', 'VectorTask', 'VectorCluster'):
        pattern = r'CrossCore(?:Wait|Set)Flag[^;]+;'
        assert re.findall(pattern, function(old, name)) == re.findall(pattern, function(new, name)), name
    # ABI, workspace sizing, source eligibility, masks and all Vector code
    # are also protected by the exact inverse + original whole-file SHA.


def test_matmul_keeps_original_tiling_and_c16_external_b_layout():
    old, new = sources()
    c16 = (ROOT / 'csrc/kernels/attention_cv_official_cluster16.cpp').read_text()
    begin = '  auto cfg=GetNormalConfig();'
    end = '  return cfg;'
    def config(source):
        return source[source.index(begin):source.index(end) + len(end)]
    assert config(new) == config(old) == config(c16)
    def nd2nz(source):
        body = function(source, 'LoadResidentB')
        return re.findall(r'copy\.\w+=[^;]+;', body)
    assert nd2nz(new) == nd2nz(c16)
    load = function(new, 'LoadResidentB')
    assert load.index('Fence<HardEvent::MTE1_MTE2>();') < load.index('DataCopy(local,')
    assert load.index('DataCopy(local,') < load.index('Fence<HardEvent::MTE2_MTE1>();')
    mm = function(new, 'MatmulResidentB')
    assert 'SetHF32Mode(false);' in mm
    assert 'mm.SetOrgShape(m,n,k);mm.SetSingleShape(m,n,k);' in mm
    assert 'mm.template IterateAll<true>(work[c],atomic);\n    mm.End();' in mm


def test_two_disjoint_b_tiles_share_only_one_sdk_matmul_instance():
    _, new = sources()
    init = function(new, 'Init')
    aic = init[init.index('if ASCEND_IS_AIC'):init.index('} else {')]
    assert 'pipe.InitBuffer(residentK,128*1024);' in aic
    assert 'pipe.InitBuffer(residentV,128*1024);' in aic
    assert new.count('mm.Init(') == 1
    assert 'kCubeConfig.shareL1Size+256*1024<=512*1024' in new
    assert 'TBuf<TPosition::B1>' in new
    # Use complete, independently allocated tensors just as C16 does;
    # do not depend on an unverified large-buffer slice-size convention.
    for name in ('LoadResidentB', 'MatmulResidentB'):
        body = function(new, name)
        assert 'residentK.Get<bfloat16_t>()' in body
        assert 'residentV.Get<bfloat16_t>()' in body


def test_cluster_loads_once_each_without_reordering_qk_or_atomic_pv():
    _, new = sources()
    cube = function(new, 'CubeCluster')
    assert cube.count('LoadResidentB(') == 2
    assert cube.index('CrossCoreWaitFlag(kClusterKvReady)') < cube.index('LoadResidentB(')
    first_qk = 'MatmulResidentB(member*kQueryRows*D,scoreOffset,rows,kKvRows,D);'
    vload = 'if(member==0)LoadResidentB(vOffset,false,1);'
    pv = 'rows,D,kKvRows,1,false,static_cast<uint8_t>(1));'
    next_qk = 'MatmulResidentB((member+2)*kQueryRows*D,scoreOffset,rows,kKvRows,D);'
    assert cube.index(first_qk) < cube.index('CrossCoreWaitFlag(kClusterP0+slot)')
    assert cube.index('CrossCoreWaitFlag(kClusterP0+slot)') < cube.index(vload)
    assert cube.index(vload) < cube.index(pv) < cube.index(next_qk)
    assert 'member<2' in cube and 'member<4' in cube and 'member+2<4' in cube
    assert cube.index(next_qk) < cube.index('CrossCoreSetFlag<2,PIPE_FIX>(kClusterRoundDone)')
    assert 'MatmulAtomic(' not in cube and 'Matmul(' not in cube


@pytest.mark.parametrize('before,after', [
    ('shareL1Size+256*1024', 'shareL1Size+128*1024'),
    ('LoadResidentB(vOffset,false,1)', 'LoadResidentB(vOffset,false,0)'),
    ('static_cast<uint8_t>(1));', 'static_cast<uint8_t>(0));'),
    ('CrossCoreWaitFlag(kClusterP0+slot);', '/* wait removed */'),
    ('const int32_t rows=static_cast<int32_t>(qcount*(g.hq/g.hk));',
     'const int32_t rows=1;'),
])
def test_inverse_rejects_resource_numeric_and_protocol_drift(before, after):
    _, new = sources()
    assert before in new
    with pytest.raises(ValueError):
        resident.inverse(new.replace(before, after, 1))


def test_generator_rejects_double_transform_and_wrong_mother():
    old, new = sources()
    with pytest.raises(ValueError):
        resident.transform(new)
    with pytest.raises(ValueError):
        resident.transform(old + '\n')
    with pytest.raises(ValueError):
        resident.inverse(old)
