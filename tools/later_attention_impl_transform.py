"""Archive #34/#36/#142/#148/#172: exact host-dataflow seam over 1150086.

The inverse keeps the previous complete implementation SHA gate meaningful;
it cannot erase unrelated edits. No kernel source or numerical policy changes.
"""
import hashlib

MOTHER_SHA256 = "069ce6aa7038f1b9378efaf42eaaf4b9b8a400257b3304dd537442c7d49ebe3a"

CHANGES = (
    ('''        workspace.validate(n, h, hk, d)
        g = workspace.geometry
''', '''        workspace.validate(n, h, hk, d)
        # #34/#36/#142/#148/#172: keep N-row prepare and all four GEMMs;
        # only qualified later-MTP CV/merge/store omit native padding rows.
        from oscar_ascend.integration.compact_later_attention import attention_rows
        padded_tokens = n
        active_tokens = attention_rows(
            attn_metadata, n, layer.layer_name,
            enabled=self.provider.config.get("experimental_compact_later_attention", False),
            official_math=official_math)
        g = workspace.geometry
'''),
    ('''        task_count = n * hk * splits
        statuses = workspace.attention_status[:task_count]
        qr = workspace.query_rot[:n]
        partial, partial_lse = workspace.partial_views(n, source_splits)
''', '''        prepare_task_count = n * hk * splits
        task_count = active_tokens * hk * splits
        statuses = workspace.attention_status[:task_count]
        qr = workspace.query_rot[:n]
        partial, partial_lse = workspace.partial_views(active_tokens, source_splits)
'''),
    ('''            tasks, positions, slot_output = (workspace.tasks[:task_count],
                                            workspace.positions[:n],workspace.slots[:n])
''', '''            tasks, positions, slot_output = (workspace.tasks[:prepare_task_count],
                                            workspace.positions[:n],workspace.slots[:n])
'''),
    ('''        cluster_size = getattr(g, "history_cluster_size", 1)
''', '''        if active_tokens < padded_tokens:
            from oscar_ascend.integration.compact_later_attention import guard_tail_slots
            # Full prepare above keeps malformed offsets and slot-derived
            # context checks. Negative tail slots alone authorize omission.
            # This writes only fixed padding status; the final guard uses N.
            guard_tail_slots(slots, workspace.rotate_status,
                             workspace.attention_status[task_count:prepare_task_count],
                             active_tokens, padded_tokens)
            n = active_tokens
            q, k, v, qr = q[:n], k[:n], v[:n], qr[:n]
            attention_q, attention_k, attention_v = attention_q[:n], attention_k[:n], attention_v[:n]
            tasks, positions, slots = tasks[:task_count], positions[:n], slots[:n]
        cluster_size = getattr(g, "history_cluster_size", 1)
'''),
    ('''            ops.merge_lse_out(
                partial.view(n * h, splits, d), partial_lse.view(n * h, splits),
                workspace.output[:n].view(n * h, d), workspace.lse[:n].view(n * h),
                workspace.merge_status[:n].view(n * h))
            if official_math:
                from .official_math import finalize_output
                finalize_output(ops,state,workspace.output[:n],workspace.lse[:n],output)
            else:
                output.view(n, h, d).copy_(workspace.output[:n])
''', '''            if official_math:
                from .official_math import merge_and_finalize
                merge_and_finalize(
                    ops, state, partial, partial_lse, output,
                    prefetch=self.provider.config.get("experimental_merge_prefetch", False),
                    finalize_tokens=padded_tokens)
            else:
                ops.merge_lse_out(
                    partial.view(n * h, splits, d), partial_lse.view(n * h, splits),
                    workspace.output[:n].view(n * h, d), workspace.lse[:n].view(n * h),
                    workspace.merge_status[:n].view(n * h))
                output.view(n, h, d).copy_(workspace.output[:n])
'''),
    ('''                             [("attention", statuses), ("rotate", workspace.rotate_status[:n]),
''', '''                             [("attention", statuses), ("rotate", workspace.rotate_status[:padded_tokens]),
'''),
    ('''                guard_final_output(ops,state,n,
''', '''                guard_final_output(ops,state,padded_tokens,
'''),
)


def _replace(source, pairs):
    for old, new in pairs:
        if source.count(old) != 1:
            raise ValueError("later attention dataflow seam does not match exactly once")
        source = source.replace(old, new, 1)
    return source


def transform(source):
    if hashlib.sha256(source.encode()).hexdigest() != MOTHER_SHA256:
        raise ValueError("later attention control implementation changed")
    return _replace(source, CHANGES)


def before_dataflow_impl(source):
    restored = _replace(source, ((new, old) for old, new in reversed(CHANGES)))
    if hashlib.sha256(restored.encode()).hexdigest() != MOTHER_SHA256:
        raise ValueError("unrelated implementation drift outside dataflow seam")
    return restored
