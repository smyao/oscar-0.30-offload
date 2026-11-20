"""Archive #37-49/#127/#128/#163/#183/#184: async loads are not prefill work.

Execute the complete read-only Ascend BalanceScheduler.schedule AST, its
actual producer-role gate, and native waiting promotion/progress methods.
Allocator/connector spies isolate admission, without NPU, SDK or benchmark
claims. A prefix match alone is not allocation or completed restoration.
"""
from collections import deque
from contextlib import nullcontext
import logging
import time
from types import SimpleNamespace as NS

import pytest

from oscar_ascend.integration.async_prefix_admission import repair_async_prefix_admission
from oscar_ascend.integration.prefix_checkpoint import (
    PrefixCheckpointPolicy, split_prefix_checkpoint,
)
from test_runtime_native import definitions


ASCEND = "references/vllm-ascend/vllm_ascend/patch/platform/patch_balance_schedule.py"
NATIVE = "references/vllm/vllm/v1/core/sched/scheduler.py"
STATUS = NS(WAITING="waiting", RUNNING="running", PREEMPTED="preempted",
            WAITING_FOR_REMOTE_KVS="remote", WAITING_FOR_STREAMING_REQ="streaming",
            WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR="grammar")


class Queue(deque):
    def peek_request(self):
        return self[0]

    def pop_request(self):
        return self.popleft()

    def prepend_request(self, request):
        self.appendleft(request)

    def prepend_requests(self, requests):
        self.extendleft(reversed(requests))


class Request:
    def __init__(self, request_id, prompt):
        self.request_id = request_id
        self.status = STATUS.WAITING
        # P already applied the native-compatible N-1 handoff boundary.
        self.num_prompt_tokens = self.num_tokens = prompt
        self.num_computed_tokens = 0
        self.num_output_placeholders = 0
        self.num_preemptions = 0
        self.has_encoder_inputs = False
        self.use_structured_output = False
        self.prefill_stats = None


class CacheManager:
    def __init__(self):
        self.allocations = []
        self.cached = []
        self.deny_allocation = False
        self.empty_kv_cache_blocks = NS(blocks=(), get_block_ids=lambda: ())

    def new_step_starts(self):
        pass

    def get_computed_blocks(self, request):
        return self.empty_kv_cache_blocks, 0

    def allocate_slots(self, request, num_new_tokens, **kwargs):
        kwargs["new_computed_blocks"] = kwargs["new_computed_blocks"].get_block_ids()
        self.allocations.append((request.request_id, num_new_tokens, kwargs))
        return None if self.deny_allocation else self.empty_kv_cache_blocks

    def get_blocks(self, request_id):
        return self.empty_kv_cache_blocks

    def get_num_common_prefix_blocks(self, request_id):
        return []

    def cache_blocks(self, request, count):
        self.cached.append((request.request_id, count))


class Connector:
    def __init__(self, match):
        self.match = match
        self.queries = []
        self.allocated = []
        self.pending = []

    def get_num_new_matched_tokens(self, request, local_tokens):
        self.queries.append(request.request_id)
        return self.match

    def update_state_after_alloc(self, request, blocks, external_tokens):
        self.allocated.append((request.request_id, external_tokens))
        if external_tokens:
            self.pending.append(request.request_id)

    def build_connector_meta(self, scheduler_output):
        pending, self.pending = self.pending, []
        return NS(restores=pending)

    def update_connector_output(self, connector_output):
        pass


def scheduler_output(**kwargs):
    return NS(has_structured_output_requests=False, **kwargs)


@pytest.fixture
def native_balance(monkeypatch):
    methods = ("_mamba_block_aligned_split", "_update_after_schedule",
               "_is_blocked_waiting_status", "_try_promote_blocked_waiting_request",
               "_update_waiting_for_remote_kv", "_update_from_kv_xfer_finished")
    native = definitions(NATIVE, "pd_admission_native", set(),
        {"RequestStatus": STATUS, "logger": logging.getLogger(__name__)},
        monkeypatch, methods=[("Scheduler", name) for name in methods])

    class FixtureBase:
        def __init__(self, vllm_config, kv_cache_config, *args):
            self.vllm_config = vllm_config
            self.kv_cache_config = kv_cache_config
            self.running = []
            self.waiting = Queue()
            self.skipped_waiting = Queue()
            self.requests = {}
            self.max_num_scheduled_tokens = 16384
            self.max_num_encoder_input_tokens = 0
            self.max_num_running_reqs = 128
            self._pause_state = "unpaused"
            self.policy = "fcfs"
            self.lora_config = None
            self.need_mamba_block_aligned_split = True
            self.cache_config = NS(block_size=768)
            self.use_eagle = True
            self.num_lookahead_tokens = 3
            self.is_encoder_decoder = False
            self.scheduler_config = NS(long_prefill_token_threshold=0,
                                       enable_chunked_prefill=True)
            self.connector_prefix_cache_stats = None
            self.log_stats = False
            self.use_v2_model_runner = False
            self.prev_step_scheduled_req_ids = set()
            self.finished_req_ids = set()
            self.encoder_cache_manager = NS(get_freed_mm_hashes=lambda: [])
            self.ec_connector = None
            self._oscar_prefix_checkpoint_policy = PrefixCheckpointPolicy(
                2304, 768, ((2304, True),))
            self.kv_cache_manager = CacheManager()
            self.connector = Connector((0, False))
            self.finished_recving_kv_req_ids = set()
            self.failed_recving_kv_req_ids = set()
            self._inflight_prefills = set()
            self.enable_return_routed_experts = False
            self.delegated = 0

        def schedule(self):
            self.delegated += 1
            return "native-super-result"

        def _select_waiting_queue_for_scheduling(self):
            return self.skipped_waiting or self.waiting or None

        def _make_cached_request_data(self, *args):
            return None

        def _mamba_block_aligned_split(self, request, tokens, local=0, external=0):
            planned = split_prefix_checkpoint(self, request, tokens, local, external)
            if planned is not None:
                return planned
            return native._mamba_block_aligned_split(self, request, tokens, local, external)

    for name in methods[1:]:
        setattr(FixtureBase, name, getattr(native, name))
    FixtureBase._is_blocked_waiting_status = staticmethod(native._is_blocked_waiting_status)
    module = definitions(ASCEND, "pd_admission_ascend",
        {"BalanceScheduler", "_disable_preemption_on_prefill_node"},
        {"Scheduler": FixtureBase, "MULTIMODAL_REGISTRY": object(),
         "_balance_scheduling_enabled": lambda config: False,
         "vllm_version_is": lambda version: version == "0.23.0",
         "logger": logging.getLogger(__name__), "time": time,
         "PauseState": NS(UNPAUSED="unpaused", PAUSED_ALL="paused"),
         "RequestStatus": STATUS, "create_request_queue": lambda policy: Queue(),
         "record_function_or_nullcontext": lambda *args: nullcontext(),
         "SchedulerOutput": scheduler_output,
         "NewRequestData": NS(from_request=lambda request, blocks: NS(req_id=request.request_id)),
         "EngineCoreEventType": NS(SCHEDULED="scheduled")}, monkeypatch)
    return module.BalanceScheduler


def make_scheduler(cls, *, match=(29952, True), count=26, role="kv_producer", prompt=33945):
    config = NS(kv_transfer_config=NS(kv_role=role))
    scheduler = cls(config, NS(kv_cache_groups=[]), None, 768)
    scheduler.connector.match = match
    requests = [Request(str(i), prompt) for i in range(count)]
    scheduler.requests = {r.request_id: r for r in requests}
    scheduler.waiting.extend(requests)
    return scheduler


def test_original_producer_warm_hit_repeats_without_allocating(native_balance):
    scheduler = make_scheduler(native_balance)
    assert scheduler._disable_preemption and not scheduler._balance_enabled
    for _ in range(5):
        output = scheduler.schedule()
        assert output.total_num_scheduled_tokens == 0
        assert output.kv_connector_metadata.restores == []
    assert scheduler.connector.queries == ["0"] * 5
    assert len(scheduler.waiting) == 26 and not scheduler.running
    assert not scheduler.kv_cache_manager.allocations
    assert not scheduler.connector.allocated


@pytest.mark.parametrize("prompt", [32767, 33945, 65535])
def test_warm_producer_async_admission_waits_for_receive_then_advances(native_balance, prompt):
    native_balance.schedule = repair_async_prefix_admission(native_balance.schedule)
    scheduler = make_scheduler(native_balance, prompt=prompt)
    output = scheduler.schedule()
    assert output.total_num_scheduled_tokens == 0
    assert output.num_scheduled_tokens == {}
    assert output.kv_connector_metadata.restores == [str(i) for i in range(26)]
    assert not scheduler.running and not scheduler.waiting
    assert len(scheduler.skipped_waiting) == 26
    assert len(scheduler.kv_cache_manager.allocations) == 26
    for rid, compute, kwargs in scheduler.kv_cache_manager.allocations:
        assert compute == 0 and kwargs["num_external_computed_tokens"] == 29952
        assert kwargs["delay_cache_blocks"] is True
        assert scheduler.requests[rid].status == STATUS.WAITING_FOR_REMOTE_KVS
        assert scheduler.requests[rid].num_computed_tokens == 29952
    # Neither local optimistic count nor a dispatched restore is a completion.
    waiting = scheduler.schedule()
    assert waiting.num_scheduled_tokens == {} and not scheduler.running
    assert len(scheduler.kv_cache_manager.allocations) == 26
    assert waiting.kv_connector_metadata.restores == []
    # Only a native receive-completion signal makes this one row runnable.
    scheduler._update_from_kv_xfer_finished(NS(finished_recving={"0"}, finished_sending=None))
    resumed = scheduler.schedule()
    assert set(resumed.num_scheduled_tokens) == {"0"}
    assert resumed.num_scheduled_tokens["0"] > 0
    assert scheduler.requests["0"].num_computed_tokens > 29952
    assert scheduler.requests["0"].status == STATUS.RUNNING
    assert scheduler.kv_cache_manager.cached == [("0", 29952)]
    assert len(scheduler.skipped_waiting) == 25
    assert scheduler._disable_preemption and scheduler.need_mamba_block_aligned_split


@pytest.mark.parametrize("match", [(0, False), (29952, False)])
def test_cold_and_synchronous_paths_keep_original_alignment(native_balance, match):
    original = make_scheduler(native_balance, match=match)
    before = original.schedule()
    native_balance.schedule = repair_async_prefix_admission(native_balance.schedule)
    scheduler = make_scheduler(native_balance, match=match)
    after = scheduler.schedule()
    assert after.num_scheduled_tokens == before.num_scheduled_tokens
    assert after.total_num_scheduled_tokens > 0
    assert scheduler.kv_cache_manager.allocations == original.kv_cache_manager.allocations
    assert [r.request_id for r in scheduler.running] == [r.request_id for r in original.running]
    assert not scheduler.skipped_waiting
    assert all(r.status == STATUS.RUNNING for r in scheduler.running)
    assert scheduler.max_num_scheduled_tokens == 16384 and scheduler._disable_preemption


def test_async_allocation_failure_keeps_native_queue_ownership(native_balance):
    native_balance.schedule = repair_async_prefix_admission(native_balance.schedule)
    scheduler = make_scheduler(native_balance)
    scheduler.kv_cache_manager.deny_allocation = True
    output = scheduler.schedule()
    assert output.total_num_scheduled_tokens == 0
    assert len(scheduler.kv_cache_manager.allocations) == 1
    assert len(scheduler.waiting) == 26 and not scheduler.skipped_waiting
    assert not scheduler.connector.allocated
    assert scheduler.requests["0"].num_computed_tokens == 0
    assert scheduler.requests["0"].status == STATUS.WAITING


@pytest.mark.parametrize("role", ["kv_consumer", "kv_both"])
def test_decode_and_fused_roles_preserve_real_super_delegation(native_balance, role):
    native_balance.schedule = repair_async_prefix_admission(native_balance.schedule)
    scheduler = make_scheduler(native_balance, role=role)
    assert not scheduler._disable_preemption
    assert scheduler.schedule() == "native-super-result"
    assert scheduler.delegated == 1
    assert not scheduler.connector.queries and not scheduler.kv_cache_manager.allocations
