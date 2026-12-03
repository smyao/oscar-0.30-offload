// SPDX-License-Identifier: Apache-2.0
// Archive #87/#108/#126/#153: checked independent merge ABI and full nonaliasing.
// Original merge remains unchanged; no allocations, host readbacks or fallback.
#include <algorithm>
#include <torch/extension.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include "include/oscar_merge_prefetch_launch.h"

namespace {
void Check(const at::Tensor& tensor,const at::Tensor& owner,at::ScalarType dtype,
           const char* name) {
  TORCH_CHECK(tensor.device().type()==c10::DeviceType::PrivateUse1 &&
              tensor.device()==owner.device(),name," must share the input NPU");
  TORCH_CHECK(tensor.scalar_type()==dtype,name," has incorrect dtype");
  TORCH_CHECK(tensor.is_contiguous(),name," must be contiguous");
}
void NoOverlap(const at::Tensor& first,const at::Tensor& second) {
  if (!first.numel() || !second.numel()) return;
  const uintptr_t a=reinterpret_cast<uintptr_t>(first.data_ptr());
  const uintptr_t b=reinterpret_cast<uintptr_t>(second.data_ptr());
  const uint64_t as=static_cast<uint64_t>(first.numel())*first.element_size();
  const uint64_t bs=static_cast<uint64_t>(second.numel())*second.element_size();
  TORCH_CHECK(a<=b ? b-a>=as : a-b>=bs,"merge tensors must not overlap");
}
void MergePrefetch(const at::Tensor& partial,const at::Tensor& partialLse,
    at::Tensor output,at::Tensor rounded,at::Tensor lse,at::Tensor status) {
  Check(partial,partial,at::kFloat,"partial_out");
  Check(partialLse,partial,at::kFloat,"partial_lse");
  Check(output,partial,at::kFloat,"output");
  Check(rounded,partial,at::kBFloat16,"rounded_output");
  Check(lse,partial,at::kFloat,"lse");Check(status,partial,at::kInt,"status");
  TORCH_CHECK(partial.dim()==3,"partial_out must be [R,S,D]");
  const int64_t rows=partial.size(0),splits=partial.size(1),dim=partial.size(2);
  TORCH_CHECK(dim==64 || dim==128 || dim==256,"head dimension must be 64/128/256");
  TORCH_CHECK(splits>0 && splits<=128,"split count must be in [1,128]");
  TORCH_CHECK(partialLse.dim()==2 && partialLse.size(0)==rows &&
              partialLse.size(1)==splits,"partial_lse must be [R,S]");
  TORCH_CHECK(output.dim()==2 && output.size(0)==rows && output.size(1)==dim &&
              rounded.sizes()==output.sizes(),"output/rounded_output must be [R,D]");
  TORCH_CHECK(lse.dim()==1 && lse.size(0)==rows && status.dim()==1 &&
              status.size(0)==rows,"lse/status must be [R]");
  for (const auto& written:{output,rounded,lse,status}) {
    NoOverlap(written,partial);NoOverlap(written,partialLse);
  }
  NoOverlap(output,rounded);NoOverlap(output,lse);NoOverlap(output,status);
  NoOverlap(rounded,lse);NoOverlap(rounded,status);NoOverlap(lse,status);
  if (!rows) return;
  const c10_npu::OptionalNPUGuard guard(partial.device());
  oscar_ascend::merge_lse_prefetch_bf16_launch(c10_npu::getCurrentNPUStream().stream(),
      partial.data_ptr(),partialLse.data_ptr(),output.data_ptr(),rounded.data_ptr(),
      lse.data_ptr(),status.data_ptr(),rows,splits,dim,
      static_cast<uint32_t>(std::min<int64_t>(32,rows)));
}
}
TORCH_LIBRARY_FRAGMENT(oscar_ascend_ops,m) {
  m.def("merge_lse_prefetch_bf16_out(Tensor partial_out, Tensor partial_lse, "
        "Tensor(a!) output, Tensor(b!) rounded_output, Tensor(c!) lse, Tensor(d!) status) -> ()");
}
TORCH_LIBRARY_IMPL(oscar_ascend_ops,PrivateUse1,m) {
  m.impl("merge_lse_prefetch_bf16_out",&MergePrefetch);
}
