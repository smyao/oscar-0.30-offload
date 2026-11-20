"""Archive #37-49/#127/#128/#163/#183/#184: independent host capacity case.

Run from the project development environment:
    .venv/bin/python reports/pd_prefill_stall_20261120/capacity_reproduction.py

This uses a deliberately synthetic 651-page pool, NOT the reported server's
unknown capacity. Native Python allocator/manager methods run on host metadata;
there is no NPU, model, SDK transfer, timing experiment or target connection.
The current zero-KV-use stall has a separate, reproduced alignment-guard cause.
This script records a remaining capacity risk; it does not change admission.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from typing import overload


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import pytest

from oscar_ascend import plugin
from test_prefix_checkpoint_lifecycle import LifecycleRequest
from test_prefix_checkpoint_retention import _setup
from test_runtime_native import definitions


POOL_PAGES = 651
REQUEST_COUNT = 26
PROMPT_TOKENS = 33945
EXTERNAL_TOKENS = 29952
NEXT_PREFILL_TOKENS = 3072
LOOKAHEAD_TOKENS = 3


def reproduce():
    with pytest.MonkeyPatch.context() as patch:
        cache, _, _, _, _ = _setup(patch, POOL_PAGES, "lease")
        try:
            methods = (
                "get_num_blocks_to_allocate", "allocate_new_computed_blocks",
                "allocate_new_blocks", "get_num_common_prefix_blocks",
                "remove_skipped_blocks", "get_blocks", "new_step_starts",
            )
            native = definitions(
                "references/vllm/vllm/v1/core/kv_cache_coordinator.py",
                "pd_capacity_native_coordinator", set(),
                {"CrossAttentionManager": type("NoCrossAttention", (), {})}, patch,
                methods=[("KVCacheCoordinator", name) for name in methods],
            )
            for name in methods:
                patch.setattr(type(cache), name, getattr(native, name), raising=False)
            kv_types = definitions(
                "references/vllm/vllm/v1/core/kv_cache_manager.py",
                "pd_capacity_native_kv", {"KVCacheBlocks", "KVCacheManager"},
                {
                    "dataclass": dataclass, "overload": overload,
                    "get_kv_cache_coordinator": lambda **kwargs: cache,
                    "get_kv_cache_spec_kind": lambda spec: NS(value="host_event_metadata"),
                    "get_kv_cache_spec_sliding_window": lambda spec: None,
                }, patch,
            )
            kv = kv_types.KVCacheManager(
                cache.kv_cache_config, 262144, 2304, 768,
                max_num_batched_tokens=16384, use_eagle=True,
            )
            free_initially = cache.block_pool.get_num_free_blocks()
            assert free_initially == POOL_PAGES - 1  # Native null block.
            requests = [
                LifecycleRequest(str(index), prompt=PROMPT_TOKENS,
                                 max_tokens=1, changed_after=0)
                for index in range(REQUEST_COUNT)
            ]
            admissions = []
            for request in requests:
                before = cache.block_pool.get_num_free_blocks()
                # These are the actual BalanceScheduler async allocation args:
                # no local work, external prefix, no full-ISL/reservation kwargs.
                allocated = kv.allocate_slots(
                    request, 0, num_external_computed_tokens=EXTERNAL_TOKENS,
                    delay_cache_blocks=True,
                )
                assert allocated is not None
                request.num_computed_tokens = EXTERNAL_TOKENS
                after = cache.block_pool.get_num_free_blocks()
                admissions.append({
                    "request_id": request.request_id,
                    "compute_tokens": 0,
                    "external_tokens": EXTERNAL_TOKENS,
                    "allocated_pages": before - after,
                    "free_pages_after": after,
                })
            assert all(entry["allocated_pages"] == 25 for entry in admissions)
            assert cache.block_pool.get_num_free_blocks() == 0

            # Model successful all-rank receive completion at the allocator
            # boundary. The native receive-promotion path caches the restored
            # prefix. Device byte copying is outside this host counterexample.
            for request in requests:
                kv.cache_blocks(request, EXTERNAL_TOKENS)

            retries = []
            for attempt in range(5):
                # Clear the native same-step Mamba cache-publication barrier;
                # allocation failure must be capacity, not that transient guard.
                kv.new_step_starts()
                admitted = []
                required = []
                for request in requests:
                    required.append(cache.get_num_blocks_to_allocate(
                        request_id=request.request_id,
                        num_tokens=EXTERNAL_TOKENS + NEXT_PREFILL_TOKENS + LOOKAHEAD_TOKENS,
                        new_computed_blocks=kv.empty_kv_cache_blocks.blocks,
                        num_encoder_tokens=0,
                        total_computed_tokens=request.num_computed_tokens,
                        num_tokens_main_model=EXTERNAL_TOKENS + NEXT_PREFILL_TOKENS,
                    ))
                    if kv.allocate_slots(request, NEXT_PREFILL_TOKENS,
                                         num_lookahead_tokens=LOOKAHEAD_TOKENS) is not None:
                        admitted.append(request.request_id)
                free = cache.block_pool.get_num_free_blocks()
                assert not admitted and free == 0 and min(required) > 0
                retries.append({
                    "attempt": attempt + 1,
                    "requests_checked": len(requests),
                    "admitted_request_ids": admitted,
                    "minimum_required_new_pages": min(required),
                    "maximum_required_new_pages": max(required),
                    "free_pages": free,
                })
            return {
                "schema": "oscar-pd-host-capacity-counterexample-v1",
                "status": "reproduced_independent_capacity_gap",
                "evidence": "actual native Python allocator and Ascend Mamba manager on host metadata",
                "synthetic_pool_not_target_capacity": True,
                "target_pool_capacity_known": False,
                "target_connected": False,
                "npu_or_sdk_executed": False,
                "benchmark_executed": False,
                "capacity_fix_implemented": False,
                "current_zero_kv_stall_explained_by_this_case": False,
                "current_fix_scope": "only the missing WAITING async-load Mamba alignment guard",
                "pool_pages": POOL_PAGES,
                "initial_free_pages": free_initially,
                "group_block_sizes": [manager.block_size for manager in cache.single_type_managers],
                "request_count": REQUEST_COUNT,
                "prompt_tokens_after_pd_truncation": PROMPT_TOKENS,
                "external_prefix_tokens": EXTERNAL_TOKENS,
                "next_prefill_tokens": NEXT_PREFILL_TOKENS,
                "lookahead_tokens": LOOKAHEAD_TOKENS,
                "admissions": admissions,
                "tail_retries": retries,
                "interpretation": (
                    "With this deliberately synthetic pool, all 26 zero-compute async restores "
                    "fit but leave no pages for any request's next prefill. The Ascend producer "
                    "scheduler preserves disabled preemption and lacks the main scheduler's "
                    "full-sequence/reservation admission checks. The guard fix makes this "
                    "existing independent capacity gap reachable; this is not proof that the "
                    "reported server has this capacity or will hit the same state."
                ),
            }
        finally:
            plugin.unregister()


def main():
    report = reproduce()
    sources = (
        "references/vllm-ascend/vllm_ascend/patch/platform/patch_balance_schedule.py",
        "references/vllm-ascend/vllm_ascend/patch/platform/patch_mamba_manager.py",
        "references/vllm/vllm/v1/core/kv_cache_manager.py",
        "references/vllm/vllm/v1/core/single_type_kv_cache_manager.py",
        "references/vllm/vllm/v1/core/kv_cache_coordinator.py",
        "references/vllm/vllm/v1/core/block_pool.py",
        "tests/test_prefix_checkpoint_lifecycle.py",
        "tests/test_prefix_checkpoint_retention.py",
        "tests/test_runtime_native.py",
        str(Path(__file__).resolve().relative_to(ROOT)),
    )
    report["source_sha256"] = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources
    }
    destination = Path(__file__).with_suffix(".json")
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": report["status"], "report": str(destination),
                      "pool_is_synthetic": True, "admitted": REQUEST_COUNT,
                      "free_pages": 0, "tail_retries_without_progress": 5}))


if __name__ == "__main__":
    main()
