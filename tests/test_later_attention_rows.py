"""Archive #34/#36/#140/#142/#148/#155/#163/#172: compact attention host gates.

Execute real integration and rotation/merge-finalize Python with CPU operator
doubles. These prove ownership, shapes, error propagation and fixed arenas;
they do not execute CANN, a graph replay, or claim NPU precision/performance.
"""
from dataclasses import replace
import hashlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch

from oscar_ascend.integration import compact_later_attention as compact
from oscar_ascend.integration.metadata import OscarMetadata
from oscar_ascend.runtime import WorkspaceGeometry
from test_current_attention import AscendAttentionState
from test_prepare_reuse import _fixture
from tools.later_attention_impl_transform import MOTHER_SHA256, before_dataflow_impl, transform

ROOT = Path(__file__).resolve().parents[1]


def metadata(n=32, b=8):
    slots = torch.full((n,), -1, dtype=torch.int32)
    slots[:b] = torch.arange(b, dtype=torch.int32) * 128 + 80
    return OscarMetadata(torch.arange(b+1, dtype=torch.int32),
        torch.full((b,), 81, dtype=torch.int32), torch.arange(b, dtype=torch.int32)[:, None],
        slots, b, b, 1, 81, num_input_tokens=n, is_draft=True, draft_index=1,
        attn_state=AscendAttentionState.SpecDecoding)


def context(row):
    return NS(attn_metadata={"full0": row}, num_tokens=row.num_input_tokens,
              num_accept_tokens=row.num_actual_tokens, is_draft_model=True,
              cudagraph_runtime_mode=NS(name="NONE"), capturing=False, in_profile_run=False)


def test_exact_reversible_implementation_seam():
    current = (ROOT / "oscar_ascend/integration/impl.py").read_text()
    control = before_dataflow_impl(current)
    assert hashlib.sha256(control.encode()).hexdigest() == MOTHER_SHA256
    assert transform(control) == current
    with pytest.raises(ValueError):
        before_dataflow_impl(current.replace("self.scale, *mode_args", "self.scale * 2, *mode_args"))


@pytest.mark.parametrize("n,b", [(32,8), (64,16), (112,28), (8,1), (16,16)])
def test_native_qualified_rows_keep_original_split_shape(n, b):
    row = metadata(n,b)
    assert compact._rows(row,n,"full0",context(row)) == (b if b < n else n)
    geometry = WorkspaceGeometry(16384,6,1,256,cube_cores=20)
    # The implementation calculates S from the original N before narrowing.
    source = (ROOT / "oscar_ascend/integration/impl.py").read_text()
    assert source.index("source_splits = g.splits_for_tokens(split_tokens)") < source.index("n = active_tokens")
    assert geometry.splits_for_tokens(n) in (4,5,10,20)


@pytest.mark.parametrize("change", ["target", "first", "prefill", "capture", "dummy", "foreign",
    "graph", "profile", "count", "input", "offsets", "cv_shape", "compile"])
def test_excluded_paths_preserve_full_rows(monkeypatch, change):
    row = metadata(); ctx = context(row)
    if change == "target": row = replace(row,is_draft=False)
    elif change == "first": row = replace(row,draft_index=0)
    elif change == "prefill": row = replace(row,attn_state=AscendAttentionState.ChunkedPrefill)
    elif change == "capture": row = replace(row,capture_origin=True)
    elif change == "dummy": row = replace(row,dummy_origin=True)
    elif change == "graph": ctx.cudagraph_runtime_mode.name = "FULL"
    elif change == "profile": ctx.in_profile_run = True
    elif change == "count": ctx.num_accept_tokens = 7
    elif change == "input": row = replace(row,num_input_tokens=64)
    elif change == "offsets": row = replace(row,query_start_loc=row.query_start_loc[:-1])
    elif change == "cv_shape": row = replace(row,cv_shape_tokens=64)
    elif change == "compile": monkeypatch.setattr(torch.compiler,"is_compiling",lambda:True)
    ctx.attn_metadata = {"full0": metadata() if change == "foreign" else row}
    module = ModuleType("vllm.forward_context"); module.get_forward_context = lambda:ctx
    monkeypatch.setitem(sys.modules,module.__name__,module)
    assert compact.attention_rows(row,32,"full0",enabled=True,official_math=True) == 32


def test_tail_guard_uses_fixed_scratch_and_preserves_existing_errors():
    slots = torch.tensor([80,-1,-1,999999,-2,-1],dtype=torch.int64)
    status = torch.tensor([[0,0],[0,0],[2,0],[0,2],[0,0],[0,0]],dtype=torch.int32)
    scratch = torch.full((9,2),-99,dtype=torch.int32)
    before = status.clone(); pointers = status.data_ptr(),scratch.data_ptr()
    compact.guard_tail_slots(slots,status,scratch,2,6)
    assert torch.equal(status[:2],before[:2])
    assert bool((status[before != 0] == before[before != 0]).all())
    assert status[2:].count_nonzero() == 3  # original two errors + bad tail slot
    assert (status.data_ptr(),scratch.data_ptr()) == pointers
    assert torch.equal(scratch.view(-1)[4:],torch.full((14,),-99,dtype=torch.int32))


def _forward_case(monkeypatch, *, n=32, b=8, dtype=torch.int32, dim=64):
    f = _fixture(monkeypatch, False, tokens=n, dim=dim)
    row = metadata(n,b); row = replace(row,slot_mapping=row.slot_mapping.to(dtype))
    vars(f.invocation).update(vars(context(row)))
    w=f.workspace; h,hk,d=6,1,dim
    w.geometry=WorkspaceGeometry(16384,h,hk,d,cube_cores=20,history_cluster_size=16,
                                 aligned_math=True,official_math=True)
    s=w.geometry.splits_for_tokens(n); count=n*hk*3*s
    w.tasks=torch.empty(count,16,dtype=torch.int64)
    w.attention_status=torch.empty(count,2,dtype=torch.int32)
    w.partial=torch.empty(n,h,3*s,d)
    w.partial_lse=torch.empty(n,h,3*s)
    w.query_rot=torch.empty(n,h,d,dtype=torch.bfloat16)
    w.query_rot_bf16=torch.empty_like(w.query_rot)
    w.key_rot_bf16=torch.empty_like(w.key_input);w.value_rot_bf16=torch.empty_like(w.key_input)
    w.centered_key_bf16=torch.empty_like(w.key_input)
    w.final_lse=torch.empty(n,h);w.final_status=torch.empty(n,h,dtype=torch.int32)
    state=f.states["full0"]; state.cache_format="striped_rotated_fp32_v3"
    rotation=torch.eye(d); rotation[:2,:2]=torch.tensor([[.6,-.8],[.8,.6]])
    state.rotation_k_bf16=rotation.bfloat16();state.rotation_v_bf16=rotation.T.contiguous().bfloat16()
    seen=[]; stores=[]
    class Ops:
        def prepare_official_attention_tasks_out(self,starts,lens,slots,tasks,positions,*attrs):
            seen.append(("prepare",slots.shape[0],starts.data_ptr(),attrs[4]))
            # Independent scalar request/physical-slot contract double. Full
            # N input is asserted; the real CANN prepare is not executed here.
            assert slots.shape[0] == n
            malformed = starts[0] != 0 or any(a<0 or z<a or z>n for a,z in zip(starts,starts[1:]))
            tasks.zero_(); positions.fill_(-1)
            t=tasks.view(n,hk,3*s,16)
            for i in range(n):
                error=1 if malformed else 0
                r=next((j for j in range(b) if int(starts[j+1])>i),b)
                live=slots[i]>=0
                if live:
                    if r>=b:error=1
                    elif starts[r+1]-starts[r]!=1 or slots[i]//128 != row.block_tables[r,0]:error=5
                    else:positions[i]=slots[i]%128
                t[i,...,0]=i;t[i,...,1]=1 if live and not error else -1;t[i,...,10]=error
        def copy_validate_bf16_query_out(self,x,slots,out,status,cores):
            live=slots>=0;out.copy_(x);out[~live]=0
            status.copy_((~torch.isfinite(x.float().sum(-1))).to(torch.int32)*2)
            status[~live]=0
        def attention_cv_official_decode_q1_out(self,*args):
            query,qr,key,value=args[:4];tasks,partial,lse,status=args[10:14]
            m=partial.shape[0];seen.append(("cv",m,partial.data_ptr(),s))
            assert all(x.shape[0]==m for x in (query,qr,key,value))
            tv=tasks.view(m,hk,3*s,16);status.zero_();partial.zero_();lse.fill_(-torch.inf)
            for i in range(m):
                if tv[i,0,0,10]:
                    status.view(m,-1,2)[i,:,0]=tv[i,0,0,10];continue
                if tv[i,0,0,1] < 0:continue
                if not torch.isfinite(qr[i]).all():status.view(m,-1,2)[i,:,0]=2;continue
                # Ordered, distinct FP32 split values exercise the real
                # merge/finalizer without pretending to emulate INT2 CV.
                for split in range(3*s):
                    partial[i,:,split]=qr[i].float()*.25+value[i].float()+split/512
                    lse[i,:,split]=split/16
        def merge_lse_out(self,partial,lse,out,out_lse,status):
            seen.append(("merge",partial.shape[0]//h,out.data_ptr(),s))
            maximum=lse.max(-1).values;live=torch.isfinite(maximum)
            weights=torch.exp(lse-maximum[:,None]);weights[~live]=0
            denominator=weights.sum(-1);out.zero_();out_lse.fill_(-torch.inf);status.zero_()
            out[live]=(partial[live]*weights[live,:,None]).sum(1)/denominator[live,None]
            out_lse[live]=maximum[live]+denominator[live].log()
        def merge_lse_prefetch_bf16_out(self,partial,lse,out,rounded,out_lse,status):
            self.merge_lse_out(partial,lse,out,out_lse,status);rounded.copy_(out)
        def copy_validate_current_out(self,x,lse,out,out_lse,status):
            seen.append(("final",x.shape[0],out.data_ptr(),s))
            live=torch.isfinite(lse[...,0]);out.copy_(x);out[~live]=0
            out_lse.copy_(lse[...,0]);status.copy_((live & ~torch.isfinite(x.float().sum(-1))).int()*2)
        def store_aligned_int2_out(self,rk,rv,wk,wv,slots,positions,raw,windowk,windowv,tags,status,*attrs):
            seen.append(("store",rk.shape[0],raw.data_ptr(),s));status.zero_()
            stores[:] = [(int(slot),rk[i].clone(),rv[i].clone()) for i,slot in enumerate(slots) if slot>=0 and positions[i]>=0]
        def status_guard(self,*statuses):
            if any(bool(x.ne(0).any()) for x in statuses):raise RuntimeError("original status failure")
    f.impl.provider.ops=Ops()
    f.impl.provider.config.update({"experimental_"+name:True for name in
        ("official_math","aligned_math","bf16_attention","striped_cache","decode_bundle","mixed_cv","fast_unpack")})
    f.impl.provider.config["oscar_dequant_policy"]="fp32_metadata"
    torch.manual_seed(712)
    q=torch.randn(n,h*d).bfloat16();k=torch.randn(n,d).bfloat16();v=torch.randn(n,d).bfloat16()
    output=torch.empty_like(q)
    def run(enabled,prefetch):
        f.impl.provider.config.update(experimental_compact_later_attention=enabled,
                                      experimental_merge_prefetch=prefetch)
        seen.clear();stores.clear()
        output.fill_(torch.nan);w.rotate_status.fill_(99);w.final_status.fill_(99)
        result=f.impl.forward(NS(layer_name="full0"),q,k,v,state.packed,row,output)
        assert result is output
        return output.clone(),[(slot,a.clone(),z.clone()) for slot,a,z in stores],list(seen)
    return NS(**{**vars(f), "row":row, "q":q, "k":k, "v":v, "output":output,
                 "run":run, "source_splits":s})


@pytest.mark.parametrize("prefetch",[False,True])
@pytest.mark.parametrize("dtype",[torch.int32,torch.int64])
def test_real_forward_keeps_all_gemm_shapes_and_live_bits_with_fixed_arena(monkeypatch,prefetch,dtype):
    f=_forward_case(monkeypatch,dtype=dtype);n,b=32,8
    pointers={name:t.data_ptr() for name,t in vars(f.workspace).items() if torch.is_tensor(t)}
    state_before=dict(vars(f.invocation));metadata_before=f.row
    native_matmul=torch.matmul; calls=[]
    def observed(a,z,**kwargs):
        calls.append((tuple(a.shape),tuple(z.shape),kwargs["out"].data_ptr()))
        return native_matmul(a,z,**kwargs)
    monkeypatch.setattr(torch,"matmul",observed)
    for iteration in range(2):
        f.q[:b].add_(.125);f.v[:b].sub_(.0625)
        f.q[b:].fill_(torch.nan);f.k[b:].fill_(torch.inf);f.v[b:].fill_(-torch.inf)
        calls.clear();expected,old_stores,old_seen=f.run(False,prefetch);old_calls=calls[:]
        calls.clear();actual,new_stores,new_seen=f.run(True,prefetch)
        assert torch.equal(expected.view(torch.int16),actual.view(torch.int16))
        assert calls==old_calls and len(calls)==4 and all(shape[0]==n for shape,_,_ in calls)
        assert actual[b:].view(torch.int16).count_nonzero()==0
        assert [x[1] for x in old_seen if x[0] in {"cv","merge","store"}]==[n,n,n]
        assert [x[1] for x in new_seen if x[0] in {"cv","merge","store"}]==[b,b,b]
        assert [x[1] for x in new_seen if x[0] in {"prepare","final"}]==[n,n]
        assert [x[0] for x in new_stores]==[x[0] for x in old_stores]
        assert all(torch.equal(a.view(torch.int16),c.view(torch.int16)) and torch.equal(z.view(torch.int16),d.view(torch.int16))
                   for (_,a,z),(_,c,d) in zip(old_stores,new_stores))
        assert {name:getattr(f.workspace,name).data_ptr() for name in pointers}==pointers
        assert vars(f.invocation)==state_before and f.row is metadata_before


@pytest.mark.parametrize("damage",["starts_zero","starts_end","starts_order","live_slot","tail_slot","tail_nan_slot","q_nan"])
def test_original_error_domains_are_not_hidden(monkeypatch,damage):
    f=_forward_case(monkeypatch)
    if damage=="starts_zero":f.row.query_start_loc[0]=1
    elif damage=="starts_end":f.row.query_start_loc[-1]=100
    elif damage=="starts_order":f.row.query_start_loc[2]=0
    elif damage=="live_slot":f.row.slot_mapping[1]=999999
    elif damage in {"tail_slot","tail_nan_slot"}:
        f.row.slot_mapping[10]=999999
        if damage=="tail_nan_slot":f.q[10]=torch.nan
    elif damage=="q_nan":f.q[1]=torch.nan
    for enabled in (False,True):
        with pytest.raises(RuntimeError,match="original status failure"):
            f.run(enabled,False)


def test_discarded_live_rows_and_all_padding_keep_empty_output(monkeypatch):
    f=_forward_case(monkeypatch)
    for slots in ([1,4,7],list(range(8))):
        f.row.slot_mapping[slots]=-1;f.q[slots]=torch.nan
        expected,old_stores,_=f.run(False,False)
        actual,new_stores,_=f.run(True,True)
        assert torch.equal(expected.view(torch.int16),actual.view(torch.int16))
        assert actual[slots].view(torch.int16).count_nonzero()==0
        assert [x[0] for x in old_stores]==[x[0] for x in new_stores]


def test_tp4_target_dimension_bs28_shape_and_capture_bypass(monkeypatch):
    f=_forward_case(monkeypatch,n=112,b=28,dim=256)
    expected,_,_=f.run(False,False)
    actual,_,seen=f.run(True,True)
    assert f.source_splits==4
    assert torch.equal(expected.view(torch.int16),actual.view(torch.int16))
    assert [r[1] for r in seen if r[0] in {"cv","merge","store"}]==[28,28,28]
    f.invocation.capturing=True
    actual,_,seen=f.run(True,True)
    assert [r[1] for r in seen if r[0] in {"cv","merge","store"}]==[112,112,112]
    assert torch.equal(expected.view(torch.int16),actual.view(torch.int16))
