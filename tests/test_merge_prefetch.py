"""Archive #126/#145/#148/#164/#172: merge transport and final-round contracts.

Host proofs cover ordering, poison exclusion, byte identity of untouched math,
and real Python routing. They are not substitutes for the paired NPU gate in
probe_official_attention or for CANN compilation/device pipeline validation.
"""
import hashlib
import itertools
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from tools import generate_merge_prefetch as generated
from oscar_ascend.integration.official_math import merge_and_finalize, finalize_output

ROOT = Path(__file__).resolve().parents[1]


def test_candidate_strictly_recovers_the_entire_frozen_merge():
    old = (ROOT / 'csrc/kernels/merge_lse.cpp').read_text()
    new = (ROOT / 'csrc/kernels/merge_lse_prefetch.cpp').read_text()
    assert hashlib.sha256(old.encode()).hexdigest() == generated.MOTHER_SHA256
    assert generated.transform(old) == new
    assert generated.inverse(new) == old
    # Inversion cannot hide a change outside the authorized data transport.
    for bad in (new.replace('sum+=weights.GetValue(s)', 'sum=weights.GetValue(s)'),
                new.replace('weight==0.0F', 'weight<=0.0F'), new + '\n'):
        with pytest.raises(ValueError):
            generated.inverse(bad)


def test_generation_check_is_read_only_and_rejects_a_stale_candidate(tmp_path,monkeypatch):
    kernel = tmp_path / 'csrc/kernels'
    kernel.mkdir(parents=True)
    old = (ROOT / 'csrc/kernels/merge_lse.cpp').read_text()
    (kernel / 'merge_lse.cpp').write_text(old)
    output = kernel / 'merge_lse_prefetch.cpp'
    output.write_text(generated.transform(old))
    monkeypatch.setattr(generated,'ROOT',tmp_path)
    before = output.stat().st_mtime_ns
    generated.main(['--check'])
    assert output.stat().st_mtime_ns == before
    output.write_text('stale')
    with pytest.raises(ValueError,match='stale'):
        generated.main(['--check'])
    assert output.read_text() == 'stale'


def _runs(weights):
    """Exhaustive logical proof of the bounded run planner, not NPU arithmetic."""
    s = 0
    result = []
    divisions = []
    while s < len(weights):
        first, count = s, 0
        run = []
        while s < len(weights) and count < 8:
            weight = weights[s]
            divisions.append(s)
            s += 1
            if weight == 0:
                if count:
                    break
                first = s
                continue
            run.append(weight)
            count += 1
        if count:
            result.append((first, tuple(run)))
    return result, divisions


def test_every_short_sparse_pattern_and_max_split_pattern_preserve_exact_order():
    patterns = itertools.chain(itertools.product((0, 1), repeat=12),
        ([1] * 128, [0] * 128, [0, 1] * 64, [1] * 127 + [0], [0] + [1] * 127))
    for pattern in patterns:
        weights = tuple((i + 1) * int(live) for i, live in enumerate(pattern))
        runs, reads = _runs(weights)
        consumed = [first + i for first, run in runs for i in range(len(run))]
        assert reads == list(range(len(weights)))  # exactly one normalized weight per split
        assert consumed == [i for i, value in enumerate(weights) if value]
        assert all(1 <= len(run) <= 8 for _, run in runs)
        assert sum(len(run) for _, run in runs) == len(consumed)
        for first, run in runs:
            assert run == weights[first:first + len(run)]


def test_source_owns_dma_and_preserves_scalar_reduction_and_final_round():
    new = (ROOT / 'csrc/kernels/merge_lse_prefetch.cpp').read_text()
    assert generated.NEW_LOOP in new
    assert 'Muls(value,value,weight,dim_); PipeBarrier<PIPE_V>();' in new
    assert 'Add(acc,acc,value,dim_); PipeBarrier<PIPE_V>();' in new
    load = new.index('DataCopy(values,partial_[(row*splits_+first)*dim_],count*dim_);')
    consume = new.index('Muls(value,value,weight,dim_);', load)
    release = new.index('Fence<HardEvent::V_MTE2>();', consume)
    assert load < new.index('Fence<HardEvent::MTE2_V>();', load) < consume < release
    write = new[new.index('  __aicore__ inline void WriteOutput'):new.index('  __aicore__ inline void Publish')]
    assert write.index('PipeBarrier<PIPE_V>();') < write.index('oscar_bf16::CastRne(')
    assert write.index('oscar_bf16::CastRne(') < write.index('Fence<HardEvent::V_MTE3>();')
    assert write.index('Fence<HardEvent::V_MTE3>();') < write.index('DataCopy(roundedOutput_')
    assert new.count('WriteOutput(row,acc);') == 3
    assert new.count('Fence<HardEvent::MTE3_V>();') == 3
    assert 128*4 + 8*256*4 + 256*2 + 2*256*4 + 2*32 + 64 == 11392


@pytest.mark.parametrize('prefetch', [False, True])
@pytest.mark.parametrize('full_n', [2, 8])
def test_actual_merge_route_keeps_final_round_once_and_original_inverse_shape(monkeypatch,prefetch,full_n):
    n, h, d = 2, 2, 64
    w = NS(output=torch.full((full_n,h,d),float('nan')),
           lse=torch.full((full_n,h),float('nan')),
           merge_status=torch.full((full_n,h),-99,dtype=torch.int32),
           query_input=torch.full((full_n,h,d),float('nan'),dtype=torch.bfloat16),
           query_rot_bf16=torch.empty((full_n,h,d),dtype=torch.bfloat16),
           final_status=torch.empty((full_n,h),dtype=torch.int32),
           final_lse=torch.empty((full_n,h)))
    state = NS(workspace=w,rotation_v_bf16=torch.eye(d,dtype=torch.bfloat16))
    # Half-way, signed zero and close cancellation outputs are not derived by
    # rounding the partial inputs: the merge must keep its original FP32 bits.
    merged = torch.linspace(-3,3,n*h*d).view(n,h,d)
    merged[0,0,:4] = torch.tensor([1.00390625,1.01171875,-0.0,-1.00390625])
    partial = torch.full((n,h,3,d),float('nan'))
    partial_lse = torch.zeros((n,h,3))
    output = torch.empty((full_n,h,d),dtype=torch.bfloat16)
    calls=[]
    class Ops:
        def merge_lse_out(self,po,pl,out,lse,status):
            calls.append('control');out.copy_(merged.view_as(out));lse.zero_();status.zero_()
        def merge_lse_prefetch_bf16_out(self,po,pl,out,rounded,lse,status):
            calls.append('prefetch');out.copy_(merged.view_as(out));rounded.copy_(out)
            lse.zero_();status.zero_()
        def copy_validate_current_out(self,value,lse,out,out_lse,status):
            calls.append('final_copy');out.copy_(value);out_lse.copy_(lse.squeeze(-1));status.zero_()
    original_matmul = torch.matmul
    def matmul(lhs,rhs,*,out):
        calls.append(('inverse',tuple(lhs.shape)))
        return original_matmul(lhs,rhs,out=out)
    monkeypatch.setattr(torch,'matmul',matmul)
    pointers = [x.data_ptr() for x in (w.query_input,w.output,w.lse,w.merge_status)]
    merge_and_finalize(Ops(),state,partial,partial_lse,output,prefetch=prefetch,finalize_tokens=full_n)
    assert calls == ['prefetch' if prefetch else 'control',('inverse',(full_n,h,d)),'final_copy']
    assert torch.equal(output[:n],merged.bfloat16())
    assert torch.equal(w.query_input[:n].view(torch.int16),merged.bfloat16().view(torch.int16))
    assert torch.equal(w.output[:n].view(torch.int32),merged.view(torch.int32))
    assert pointers == [x.data_ptr() for x in (w.query_input,w.output,w.lse,w.merge_status)]
    if full_n > n:
        assert bool(w.output[n:].isnan().all())  # uninitialized tail was never consumed
        assert not bool(output[n:].view(torch.int16).ne(0).any())
        assert bool(w.lse[n:].isneginf().all()) and not bool(w.merge_status[n:].ne(0).any())


def test_final_round_requires_the_owned_fixed_buffer():
    d=64
    w=NS(query_input=torch.empty(1,1,d,dtype=torch.bfloat16),
         query_rot_bf16=torch.empty(1,1,d,dtype=torch.bfloat16),final_status=torch.empty(1,1))
    state=NS(workspace=w)
    with pytest.raises(RuntimeError,match='fixed BF16 inverse input'):
        finalize_output(None,state,torch.zeros(1,1,d),torch.zeros(1,1),torch.empty(1,1,d),
                        rounded_input=torch.zeros(1,1,d,dtype=torch.bfloat16))


def test_paired_device_gate_has_real_boundaries_and_rejects_cpu():
    from tools import probe_merge_prefetch as probe
    with pytest.raises(RuntimeError,match='real NPU'):
        probe.run(torch,None,torch.device('cpu'))
    for dim,splits in probe.SHAPES:
        original,lse=probe.fixture(torch,dim,splits,0)
        changed,changed_lse=probe.fixture(torch,dim,splits,1)
        assert original.shape==changed.shape==(probe.ROWS,splits,dim)
        assert bool(lse[0].isneginf().all()) and bool(original[0].isnan().all())
        assert bool(lse[2,::2].isneginf().all()) and bool(original[2,::2].isnan().all())
        assert bool(lse[4,0].isnan()) and bool(lse[5,0].isposinf())
        assert bool(original[6,0,0].isnan()) and bool(lse[6].isfinite().all())
        assert not torch.equal(original[8],changed[8])
        assert lse.shape==changed_lse.shape==(probe.ROWS,splits)
        for iteration,(values,log_weights) in enumerate(((original,lse),(changed,changed_lse))):
            for row,(_,word,rounded_word) in enumerate(probe.BOUNDARY_CASES,start=9):
                assert int(values[row,0,iteration].view(torch.int32)) & 0xffffffff == word
                assert int(values[row,0,iteration].to(torch.bfloat16).view(torch.int16)) & 0xffff == rounded_word
                assert bool(log_weights[row,1:].isneginf().all()) and float(log_weights[row,0])==0
                assert bool(values[row,1:].isnan().all())
                assert int(torch.count_nonzero(values[row,0]))==1
            expected=[]
            for row in range(probe.ROWS):
                row_lse=log_weights[row]
                if bool((row_lse.isnan()|row_lse.isposinf()).any()):
                    expected.append(2)
                elif bool(row_lse.isneginf().all()):
                    expected.append(0)
                else:
                    # Independent vector expression; inspect only positive
                    # FP32 weights, preserving explicit underflow emptiness.
                    weights=torch.softmax(row_lse,0)
                    live=weights>0
                    result=(values[row,live]*weights[live,None]).sum(0)
                    expected.append(0 if bool(result.sum().isfinite()) else 2)
            assert expected == [0,0,0,0,2,2,2,2,0] + [0]*len(probe.BOUNDARY_CASES)
            assert tuple(expected)==probe.EXPECTED_STATUS


def test_merge_boundary_cases_cover_signed_subnormals_underflow_ties_and_maxima():
    from tools import probe_merge_prefetch as probe
    cases={name:(word,rounded) for name,word,rounded in probe.BOUNDARY_CASES}
    # Independent expected words ensure narrowing the fixture cannot silently
    # remove a signed edge, or silently replace an underflow tie by zero.
    expected=(
        ('fp32_min_subnormal',0x00000001,0x0000),
        ('bf16_min_subnormal',0x00010000,0x0001),
        ('bf16_underflow_below_tie',0x00007fff,0x0000),
        ('bf16_underflow_tie',0x00008000,0x0000),
        ('bf16_underflow_above_tie',0x00008001,0x0001),
        ('bf16_max_finite',0x7f7f0000,0x7f7f),
        ('fp32_max_finite',0x7f7fffff,0x7f80),
    )
    assert len(cases)==14 and probe.ROWS==23
    for name,word,rounded in expected:
        assert cases[name+'_positive']==(word,rounded)
        assert cases[name+'_negative']==(word|0x80000000,rounded|0x8000)


def test_official_probe_can_reject_a_candidate_whose_final_output_was_unchanged():
    # The new control comparison detects FP32/LSE drift even when BF16 rounding
    # would hide it; it cannot be replaced by final-output tolerance alone.
    import inspect
    from tools import probe_official_attention as probe
    source=inspect.getsource(probe.check_outputs)
    assert "buffers[new].view(torch.int32), buffers[old].view(torch.int32)" in source
    assert source.index('ordered merge differs bitwise') < source.index('independent official v4 oracle mismatch')
    assert 'tools/probe_merge_prefetch.py' in probe.SOURCE_PATHS
