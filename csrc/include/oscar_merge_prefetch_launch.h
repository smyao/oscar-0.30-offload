// SPDX-License-Identifier: Apache-2.0
// Archive #87/#108/#153: independent out-only launch; original merge ABI frozen.
#pragma once
#include <cstdint>

namespace oscar_ascend {
void merge_lse_prefetch_bf16_launch(void* stream,void* partial,void* partial_lse,
    void* output,void* rounded_output,void* lse,void* status,int64_t rows,
    int64_t splits,int64_t dim,uint32_t cores);
}
