"""Store-only gates: exact source recovery and actual Run control flow on host.

The compiled harness uses opaque BF16 words and a deterministic quantizer test
double. It executes the real old/new Run, Read, WriteRaw and WriteTag bodies;
it proves status/ownership/order, not CANN math, DMA timing or NPU completion.
The unchanged ClipQuantize body and independent codec tests protect arithmetic.
"""
import hashlib
import itertools
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from tools.generate_aligned_codec import writer
from tools import official_store_valid_rows_transform as valid

ROOT = Path(__file__).resolve().parents[1]


def _class(source, name, end):
    return source[source.index("class " + name):source.index(end, source.index("class " + name))]


def test_inverse_and_generation_freeze_the_complete_writer():
    old, new = writer(valid_rows=False), writer()
    assert hashlib.sha256(old.encode()).hexdigest() == valid.MOTHER_SHA256
    assert valid.inverse(new) == old
    assert valid.transform(old) == new
    assert new == (ROOT / "csrc/kernels/store_aligned_int2.cpp").read_text()
    with pytest.raises(ValueError):
        valid.transform(old + "\n")
    with pytest.raises(ValueError):
        valid.inverse(new.replace("if (position<0)", "if (position<=0)", 1))
    with pytest.raises(ValueError):
        valid.inverse(new + "\n")


def test_codec_raw_ownership_and_abi_stay_exact():
    old, new = writer(valid_rows=False), writer()
    assert _class(old, "ClipQuantize", "class AlignedStore") == _class(new, "ClipQuantize", "class AlignedStore")
    begin = "  __aicore__ inline int64_t Read("
    assert old[old.index(begin):] == new[new.index(begin):]
    begin = "        const int64_t page=slot/blockTokens,inPage=slot%blockTokens;"
    end = "\n private:"
    assert old[old.index(begin):old.index(end, old.index(begin))] == new[new.index(begin):new.index(end, new.index(begin))]
    assert re.findall(r"pipe_\.InitBuffer\([^;]+;", old) == re.findall(r"pipe_\.InitBuffer\([^;]+;", new)
    assert "else if (!errors[row]) errors[row]=error;" in new
    assert "for (int32_t side=0;haveValid && side<2;++side)" in new
    assert "Cast(values,input,RoundMode::CAST_NONE,count*dim);PipeBarrier<PIPE_V>();" in new
    # Moving metadata reads relies on launch-time nonaliasing, not a CPU copy.
    binding = (ROOT / "csrc/aligned_store_bindings.cpp").read_text()
    assert "for (const auto& source:{key,value,rk,rv,slots,positions})" in binding
    assert "NoOverlap(Bytes(source),packedActive);NoOverlap(source,status);" in binding
    assert "NoOverlap(source,rawKey);NoOverlap(source,rawValue);NoOverlap(source,tags);" in binding
    assert "std::isfinite(kClip) && std::isfinite(vClip)" in binding
    assert "&& vClip>=0 && vClip<=1" in binding


def test_metadata_override_proof_covers_every_pair_of_quantizer_errors():
    # Exhaustive scalar policy proof; numerical quantization is independently
    # tested elsewhere and its entire source body is frozen above.
    checked = 0
    for slot, position, k_error, v_error in itertools.product(
            (-2, -1, 0, 127, 255, 256, 1024), (-3, -1, 0, 3, 128), (0, 2, 3), (0, 2, 3)):
        old = k_error if k_error else v_error
        if slot < 0:
            old = 0
        elif slot >= 256:
            old = 1
        elif position < 0:
            old = 4
        metadata_valid = 0 <= slot < 256 and position >= 0
        if metadata_valid:
            new = k_error if k_error else v_error
        else:
            new = 0 if slot < 0 else 1 if slot >= 256 else 4
        assert new == old
        checked += 1
    assert checked == 315


@pytest.mark.parametrize("heads", [1, 2, 4])
def test_skipping_dead_rows_cannot_change_valid_independent_codec_bytes(heads):
    import torch
    from tools.official_reference import pack_kv

    gen = torch.Generator().manual_seed(371)
    k = torch.randn(25, heads, 256, generator=gen).bfloat16()
    v = torch.randn(25, heads, 256, generator=gen).bfloat16()
    slots = torch.arange(25); positions = slots.clone()
    slots[[0, 2, 17]] = -1; slots[3] = 256; positions[[1, 8]] = -1
    live = (slots >= 0) & (slots < 256) & (positions >= 0)
    dense = pack_kv(k, v, .96, .92)
    # On invalid metadata the old final status supersedes NaN/Inf. There is
    # no candidate numerical evaluation for these poison rows.
    k[~live] = float("nan"); v[~live] = float("inf")
    selected = pack_kv(k[live], v[live], .96, .92)
    assert torch.equal(selected, dense[live])
    assert int(live.sum()) == 19


STUB = r'''
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>
#define __aicore__
#define __gm__
using GM_ADDR=void*;
using bfloat16_t=uint16_t; // opaque input words: no claim about CANN BF16 math
constexpr int kRowTile=8,kMaxDim=256,PIPE_V=0;
int core=0,cores=1,inputCopies=0;
int GetBlockIdx(){return core;} int GetBlockNum(){return cores;}
enum class TPosition {VECCALC};
enum class HardEvent {S_V,MTE2_V,V_MTE2,S_MTE3,MTE3_S,MTE2_S,S_MTE2,V_MTE3,MTE3_MTE2};
enum class RoundMode {CAST_NONE};
template<HardEvent>void Fence(){} template<int>void PipeBarrier(){}
template<class T>struct LocalTensor {
  T* p;LocalTensor operator[](int64_t i)const{return {p+i};}
  T GetValue(int64_t i)const{return p[i];}void SetValue(int64_t i,T v){p[i]=v;}
  template<class U>LocalTensor<U> ReinterpretCast()const{return {reinterpret_cast<U*>(p)};}
};
template<class T>struct GlobalTensor {
  T* p;void SetGlobalBuffer(T* q){p=q;}GlobalTensor operator[](int64_t i)const{return {p+i};}
};
template<TPosition>struct TBuf {
  std::vector<uint64_t> bytes;
  template<class T>LocalTensor<T> Get(){return {reinterpret_cast<T*>(bytes.data())};}
};
struct TPipe {template<TPosition P>void InitBuffer(TBuf<P>& b,int n){b.bytes.resize((n+7)/8);}};
struct DataCopyExtParams {int n;uint32_t bytes;int a,b,c;};
template<class T>struct DataCopyPadExtParams {bool b;int a,c,d;};
template<class T>void DataCopy(LocalTensor<T> a,GlobalTensor<T> b,int64_t n){
  std::memcpy(a.p,b.p,n*sizeof(T));++inputCopies;
}
template<class T>void DataCopy(GlobalTensor<T> a,LocalTensor<T> b,int64_t n){std::memcpy(a.p,b.p,n*sizeof(T));}
template<class T>void DataCopyPad(LocalTensor<T> a,GlobalTensor<T> b,DataCopyExtParams c,DataCopyPadExtParams<T>){std::memcpy(a.p,b.p,c.bytes);}
template<class T>void DataCopyPad(GlobalTensor<T> a,LocalTensor<T> b,DataCopyExtParams c){std::memcpy(a.p,b.p,c.bytes);}
void Cast(LocalTensor<float> a,LocalTensor<bfloat16_t> b,RoundMode,int64_t n){for(int64_t i=0;i<n;++i)a.p[i]=b.p[i];}
std::vector<int> calls;
class ClipQuantize {
 public:
  void Init(TPipe*,int32_t d){dim=d;}
  int32_t Process(LocalTensor<float> x,float ratio,LocalTensor<uint8_t> out,int32_t off,int32_t meta){
    int tag=int(x.GetValue(0));calls.push_back(tag);
    // Distinct K/V errors test the unchanged K-first policy.
    if(tag==60001)return 2;if(tag==60002)return 3;
    for(int j=0;j<dim/4;++j)out.SetValue(off+j,uint8_t((tag*7+j)%256));
    for(int j=0;j<8;++j)out.SetValue(meta+j,uint8_t((tag*11+j)%256));
    return 0;
  }
 private:int dim;
};
'''

HARNESS = r'''
constexpr int N=25,H=2,D=256,B=128,NB=2,S=4,R=8,OFF=64;
constexpr int STRIDE=B*H*144,RAWSTRIDE=(S+R)*H*D,TAGSTRIDE=S+R;
struct Result {
  std::vector<uint8_t> packed=std::vector<uint8_t>(OFF+NB*STRIDE+64,0xA5);
  std::vector<uint16_t> wk=std::vector<uint16_t>(NB*RAWSTRIDE,0x7FA5),wv=wk;
  std::vector<int64_t> tags=std::vector<int64_t>(NB*TAGSTRIDE,-17);
  std::vector<int32_t> status=std::vector<int32_t>(N*H,-99);
  bool operator==(const Result& x)const{return packed==x.packed&&wk==x.wk&&wv==x.wv&&tags==x.tags&&status==x.status;}
};
void require(bool b,const char* s){if(!b)throw std::runtime_error(s);}
template<class Store>void run(Result& out,std::vector<uint16_t>& k,std::vector<uint16_t>& v,
    std::vector<uint16_t>& ok,std::vector<uint16_t>& ov,std::vector<int64_t>& slots,std::vector<int64_t>& pos){
  for(core=0;core<cores;++core){Store s;s.Run(k.data(),v.data(),ok.data(),ov.data(),slots.data(),pos.data(),
    out.packed.data(),out.wk.data(),out.wv.data(),out.tags.data(),out.status.data(),N,H,D,B,NB,OFF,STRIDE,
    RAWSTRIDE,RAWSTRIDE,TAGSTRIDE,S,R,.96F,.92F);}
}
int main(){
  std::vector<uint16_t> k(N*H*D),v(k.size()),ok(k.size()),ov(k.size());
  std::vector<int64_t> slots(N),pos(N);
  int checked=0;
  for(int nc:{1,3,8})for(int pattern=0;pattern<4;++pattern){
    cores=nc;Result before,after;
    const auto addrBefore=before.packed.data(),addrAfter=after.packed.data();
    // Same allocations, changed payload/slot/position for each replay.
    for(int replay=0;replay<2;++replay){
      for(int t=0;t<N;++t){
        slots[t]=(replay?128:0)+t;pos[t]=t+replay*128;
        for(int h=0;h<H;++h)for(int j=0;j<D;++j){
          int i=(t*H+h)*D+j;k[i]=uint16_t(1+t*H+h+replay*200);v[i]=k[i]+1000;
          ok[i]=k[i]+2000;ov[i]=k[i]+3000;
        }
      }
      if(pattern==0){ // mixed: valid, padding, slot/position errors and quant errors
        slots[0]=-1;pos[0]=-1;slots[1]=NB*B;pos[1]=-1;pos[2]=-1;
        slots[4]=-2;pos[5]=-3;
        for(int t:{0,1,2,4,5})for(int h=0;h<H;++h){k[(t*H+h)*D]=60001;v[(t*H+h)*D]=60002;}
        k[6*H*D]=60001;v[6*H*D]=60002;
        k[7*H*D]=60002;v[7*H*D]=60001;
        v[8*H*D]=60002;
      } else if(pattern==1){for(int t=0;t<N;++t){slots[t]=-1;pos[t]=-1;k[t*H*D]=60001;}}
      else if(pattern==2){for(int t=0;t<N;++t){slots[t]=NB*B;pos[t]=-1;}}
      else {for(int t=0;t<N;++t)pos[t]=-1;}
      const auto oldK=k,oldV=v,oldOk=ok,oldOv=ov;const auto oldSlots=slots,oldPos=pos;
      calls.clear();inputCopies=0;run<Control>(before,k,v,ok,ov,slots,pos);
      const auto baselineCalls=calls;const auto baselineCopies=inputCopies;
      calls.clear();inputCopies=0;run<Candidate>(after,k,v,ok,ov,slots,pos);
      require(before==after,"old/new output bytes or status differ");
      require(k==oldK&&v==oldV&&ok==oldOk&&ov==oldOv&&slots==oldSlots&&pos==oldPos,"input mutated");
      require(before.packed.data()==addrBefore&&after.packed.data()==addrAfter,"output address changed");
      std::vector<int> wantCalls;int live=0;
      for(int c=0;c<cores;++c)for(int base=c*8;base<N*H;base+=cores*8){
        const int count=std::min(8,N*H-base);
        for(int side=0;side<2;++side)for(int row=0;row<count;++row){
          int i=base+row,t=i/H;if(slots[t]>=0&&slots[t]<NB*B&&pos[t]>=0){wantCalls.push_back((side?v:k)[i*D]);if(side==0)++live;}
        }
      }
      require(calls==wantCalls,"valid-row K/V order changed or dead row quantized");
      require(int(baselineCalls.size())==2*N*H&&int(calls.size())==2*live,"quantizer count differs");
      for(int t=0;t<N;++t)for(int h=0;h<H;++h){
        int i=t*H+h,ek=k[i*D]==60001?2:k[i*D]==60002?3:0,ev=v[i*D]==60001?2:v[i*D]==60002?3:0;
        int want=slots[t]<0?0:slots[t]>=NB*B?1:pos[t]<0?4:ek?ek:ev;
        require(after.status[i]==want,"independent metadata/quantizer error priority differs");
      }
      if(pattern>0)require(inputCopies==0&&baselineCopies>0,"all-invalid tile read K/V input");
      ++checked;
    }
  }
  std::cout<<"paired_host_control_flow_passed cases="<<checked<<" (not SDK/NPU evidence)\n";
}
'''


def test_real_run_bodies_match_status_bytes_ownership_and_fixed_address_reuse(tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        pytest.skip("a C++ compiler is required for host control-flow execution")
    available = subprocess.run([compiler, "--version"], capture_output=True, text=True, timeout=10)
    if available.returncode:
        pytest.skip("host C++ compiler is unavailable: " + available.stderr.strip())
    control = _class(writer(valid_rows=False), "AlignedStore", "\n}\n#define OSCAR_ALIGNED_STORE_ARGS")
    candidate = _class(writer(), "AlignedStore", "\n}\n#define OSCAR_ALIGNED_STORE_ARGS")
    source = STUB + control.replace("class AlignedStore", "class Control", 1)
    source += candidate.replace("class AlignedStore", "class Candidate", 1) + HARNESS
    cpp, binary = tmp_path / "pair.cpp", tmp_path / "pair"
    cpp.write_text(source)
    build = subprocess.run([compiler, "-std=c++17", "-O0", str(cpp), "-o", str(binary)], capture_output=True, text=True, timeout=30)
    assert build.returncode == 0, build.stdout + build.stderr
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cases=24" in result.stdout
