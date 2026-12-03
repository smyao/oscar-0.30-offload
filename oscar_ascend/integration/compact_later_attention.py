"""Archive #34/#36/#140/#142/#148/#155/#163/#172: later-MTP CV rows only.

Pinned native llm_base_proposer.py:1213-1320 retains N model rows but consumes
only the first B in later drafts; :1551-1665 emits one query/request and fills
the remaining slots with -1. Do not expand the whole-model compact policy.
All N metadata rows and all four original-shape rotation GEMMs still execute.
Only CV/partial/merge/store use B. This is not a hardware precision/speed gate.
"""

import torch

from .runtime_api import OscarReadinessError


def _rows(metadata, tokens, layer_name, context):
    """Qualify native ownership using host shape facts, never device values."""
    b = metadata.num_actual_tokens
    if (type(tokens) is not int or type(b) is not int or not 0 < b < tokens
            or type(metadata.num_reqs) is not int or metadata.num_reqs != b
            or metadata.num_input_tokens != tokens or metadata.max_query_len != 1
            or metadata.cv_shape_tokens is not None
            or metadata.query_start_loc.ndim != 1 or metadata.query_start_loc.shape[0] != b + 1
            or metadata.seq_lens.ndim != 1 or metadata.seq_lens.shape[0] < b
            or metadata.block_tables.ndim != 2 or metadata.block_tables.shape[0] < b
            or metadata.slot_mapping.ndim != 1 or metadata.slot_mapping.shape[0] < tokens
            or metadata.prepare_region is not None or metadata.mixed_split_segment is not None
            or metadata.current_only_plan is not None):
        return tokens
    state = metadata.attn_state
    if type(state).__name__ != "AscendAttentionState" or state.name != "SpecDecoding":
        return tokens
    if (not getattr(context, "is_draft_model", False)
            or getattr(context, "capturing", False) or getattr(context, "in_profile_run", False)
            or getattr(getattr(context, "cudagraph_runtime_mode", None), "name", None) != "NONE"
            or getattr(context, "num_tokens", None) != tokens
            or getattr(context, "num_accept_tokens", None) != b):
        return tokens
    registered = getattr(context, "attn_metadata", None)
    if not isinstance(registered, dict) or registered.get(layer_name) is not metadata:
        return tokens
    return b


def attention_rows(metadata, tokens, layer_name, *, enabled, official_math):
    """Return N unchanged outside a real eager later-draft attention call."""
    if type(enabled) is not bool:
        raise OscarReadinessError("experimental_compact_later_attention must be boolean")
    if (not enabled or not official_math or not metadata.is_draft
            or type(metadata.draft_index) is not int or metadata.draft_index <= 0
            or metadata.capture_origin or metadata.dummy_origin
            or metadata.num_actual_tokens == tokens):
        return tokens
    from .dummy_context import is_native_dummy_run
    if is_native_dummy_run() or torch.compiler.is_compiling():
        return tokens
    from vllm.forward_context import get_forward_context
    return _rows(metadata, tokens, layer_name, get_forward_context())


def guard_tail_slots(slots, rotate_status, tail_status, begin, end):
    """Preserve invalid tail-slot detection in the existing final guard.

    Rotation has already overwritten every N-row status, including padding.
    The omitted CV statuses provide fixed predicate scratch, not a new
    tensor/host readback. Any nonnegative omitted slot sets a nonzero code;
    an existing rotation error (code 2) is preserved rather than overwritten.
    Negative live rows remain
    with the original prepare/rotate/CV checks. The caller guards ALL N rows.
    """
    if (not 0 < begin < end <= slots.shape[0] or rotate_status.ndim != 2
            or rotate_status.shape[0] < end or rotate_status.shape[1] < 1
            or rotate_status.dtype != torch.int32
            or tail_status.dtype != torch.int32 or tail_status.numel() < end - begin
            or not tail_status.is_contiguous()
            or slots.dtype not in (torch.int32, torch.int64)
            or not rotate_status.is_contiguous()):
        raise OscarReadinessError("later attention tail guard exceeds fixed metadata/status storage")
    predicate = tail_status.view(-1)[:end - begin]
    scratch = rotate_status[begin:end].view(-1)[:end - begin]
    torch.ge(slots[begin:end], 0, out=predicate)
    torch.maximum(scratch, predicate, out=scratch)
