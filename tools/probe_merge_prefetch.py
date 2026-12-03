"""Archive #12/#126/#145/#148/#164: real-NPU frozen/candidate merge pairs.

Called by the official attention gate, not an unconnected benchmark. No timing,
host operator replacement or tolerance changes. FP32 output/LSE/status are
bitwise against the frozen kernel; final BF16 is its native conversion.
"""
from __future__ import annotations

MERGE = 'merge_lse_prefetch_bf16_out'
SHAPES = tuple((dim,splits) for dim in (64,128,256) for splits in (1,3,8,9,17,128))
# Exact FP32 source words and independent round-to-nearest-even BF16 words.
# Boundary rows have one live partial and one nonzero coordinate: max finite
# FP32 must not acquire a ReduceSum overflow merely from repeating it D times.
BOUNDARY_CASES = (
    ('fp32_min_subnormal_positive', 0x00000001, 0x0000),
    ('fp32_min_subnormal_negative', 0x80000001, 0x8000),
    ('bf16_min_subnormal_positive', 0x00010000, 0x0001),
    ('bf16_min_subnormal_negative', 0x80010000, 0x8001),
    ('bf16_underflow_below_tie_positive', 0x00007fff, 0x0000),
    ('bf16_underflow_below_tie_negative', 0x80007fff, 0x8000),
    ('bf16_underflow_tie_positive', 0x00008000, 0x0000),
    ('bf16_underflow_tie_negative', 0x80008000, 0x8000),
    ('bf16_underflow_above_tie_positive', 0x00008001, 0x0001),
    ('bf16_underflow_above_tie_negative', 0x80008001, 0x8001),
    ('bf16_max_finite_positive', 0x7f7f0000, 0x7f7f),
    ('bf16_max_finite_negative', 0xff7f0000, 0xff7f),
    ('fp32_max_finite_positive', 0x7f7fffff, 0x7f80),
    ('fp32_max_finite_negative', 0xff7fffff, 0xff80),
)
ROWS = 9 + len(BOUNDARY_CASES)
EXPECTED_STATUS = (0,0,0,0,2,2,2,2,0) + (0,) * len(BOUNDARY_CASES)


def fixture(torch, dim, splits, iteration):
    """Small declared domain cases; poisoned empty rows must never be consumed."""
    generator=torch.Generator(device='cpu').manual_seed(4321+dim+splits+iteration)
    partial=torch.randn((ROWS,splits,dim),generator=generator)
    lse=torch.randn((ROWS,splits),generator=generator)*4
    partial[0].fill_(float('nan'));lse[0].fill_(float('-inf'))
    partial[2,::2].fill_(float('nan'));lse[2,::2].fill_(float('-inf'))
    lse[3].fill_(-200);lse[3,0]=0
    if splits>1:partial[3,1:].fill_(float('nan'))
    lse[4,0]=float('nan');lse[5,0]=float('inf')
    partial[6,0,0]=float('nan');lse[6].zero_()
    partial[7].fill_(float('inf'));lse[7].zero_()
    partial[8].fill_(1.00390625 if iteration==0 else -1.01171875);lse[8].zero_()
    for row,(_,word,_) in enumerate(BOUNDARY_CASES,start=9):
        partial[row].fill_(float('nan'));partial[row,0].zero_()
        signed_word=word if word<0x80000000 else word-0x100000000
        # Move the value in round two, preserving its exact boundary class and
        # making fixed-address replay detect stale rounded/output coordinates.
        partial[row,0,iteration]=torch.tensor(signed_word,dtype=torch.int32).view(torch.float32)
        lse[row].fill_(float('-inf'));lse[row,0]=0
    return partial,lse


def validate(report):
    if not isinstance(report,dict):return ['missing']
    required={'status':'passed','operator':MERGE,'fp32_output_lse_status':'bitwise',
              'rounded_bf16':'native_cast_bitwise','canaries':'exact',
              'same_addresses':True,'iterations':2,'device_completion':'passed',
              'fixture_rows':ROWS,'status_domain':'exact',
              'boundary_cases':[name for name,_,_ in BOUNDARY_CASES]}
    bad=[key for key,value in required.items() if report.get(key)!=value]
    if report.get('shapes') != [list(shape) for shape in SHAPES]:bad.append('shapes')
    return bad


def run(torch, ops, device):
    if device.type not in ('npu','privateuseone'):
        raise RuntimeError('paired merge requires real NPU; no CPU substitute')
    for dim,splits in SHAPES:
        partial=torch.empty((ROWS,splits,dim),device=device,dtype=torch.float32)
        partial_lse=torch.empty((ROWS,splits),device=device,dtype=torch.float32)
        expected_status=torch.tensor(EXPECTED_STATUS,device=device,dtype=torch.int32)
        # Every output has independent front/back canaries, including scalars.
        buffers=[]
        for dtype,width in ((torch.float32,dim),(torch.bfloat16,dim),
                            (torch.float32,1),(torch.int32,1),
                            (torch.float32,dim),(torch.float32,1),(torch.int32,1)):
            buffers.append(torch.full((ROWS+2,width),17,device=device,dtype=dtype))
        out,rounded,lse,status,control,control_lse,control_status=[x[1:-1] for x in buffers]
        lse,status,control_lse,control_status=[x.flatten() for x in (lse,status,control_lse,control_status)]
        addresses=[partial.data_ptr(),partial_lse.data_ptr(),*(x.data_ptr() for x in buffers)]
        for iteration in range(2):
            source,source_lse=fixture(torch,dim,splits,iteration)
            partial.copy_(source);partial_lse.copy_(source_lse)
            out.fill_(31);rounded.fill_(-19);lse.fill_(13);status.fill_(-23)
            control.fill_(-37);control_lse.fill_(-17);control_status.fill_(-29)
            ops.merge_lse_out(partial,partial_lse,control,control_lse,control_status)
            getattr(ops,MERGE)(partial,partial_lse,out,rounded,lse,status)
            torch.npu.synchronize()
            for new,old in ((out,control),(lse,control_lse),(status,control_status)):
                if not torch.equal(new.view(torch.int32),old.view(torch.int32)):
                    raise RuntimeError(f'prefetch merge differs bitwise: D{dim}/S{splits}/round{iteration}')
            native_rounded=control.to(torch.bfloat16)
            if not torch.equal(rounded.view(torch.int16),native_rounded.view(torch.int16)):
                raise RuntimeError(f'prefetch final BF16 differs from native cast: D{dim}/S{splits}')
            if int(status[0]) != 0 or not bool(out[0].eq(0).all()) or not bool(lse[0].isneginf()):
                raise RuntimeError('empty poisoned merge row changed semantics')
            # Status belongs to FP32 merge, before final BF16 conversion. A
            # sparse finite FP32 maximum stays healthy even when BF16 is inf.
            # Denormal arithmetic remains bitwise paired with the old device
            # kernel; no unsupported ideal-subnormal-preservation claim.
            if not torch.equal(status,expected_status):
                raise RuntimeError('merge healthy/nonfinite status domain changed')
            if any(not bool(x[[0,-1]].eq(17).all()) for x in buffers):
                raise RuntimeError('prefetch merge overwrote an output canary')
            if addresses != [partial.data_ptr(),partial_lse.data_ptr(),*(x.data_ptr() for x in buffers)]:
                raise RuntimeError('paired merge did not reuse fixed addresses')
    return {'status':'passed','operator':MERGE,'fp32_output_lse_status':'bitwise',
            'rounded_bf16':'native_cast_bitwise','canaries':'exact','same_addresses':True,
            'iterations':2,'shapes':[list(shape) for shape in SHAPES],'device_completion':'passed',
            'fixture_rows':ROWS,'status_domain':'exact',
            'boundary_cases':[name for name,_,_ in BOUNDARY_CASES]}
