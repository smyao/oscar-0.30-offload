"""Undo only the authorized 2026-12-03 source deltas for historical pin gates.

Archive #126/#145/#164/#172: old numerical kernels are not repinned. Each
underlying exact transform and historical whole-source digest still applies.
"""


def before_dataflow(source: str) -> str:
    from .official_decode_score_transform import MARKER, inverse
    if MARKER in source:
        source = inverse(source)
    from .official_lut_unpack_transform import MARKER as LUT_MARKER, inverse as lut_inverse
    if LUT_MARKER in source:
        source = lut_inverse(source)
    return source


def before_dataflow_host(path: str, source: str) -> str:
    if path == "oscar_ascend/integration/impl.py":
        from .later_attention_impl_transform import before_dataflow_impl
        return before_dataflow_impl(source)
    additions = {
        "oscar_ascend/runtime.py": ('''        for flag in ("experimental_compact_later_attention", "experimental_merge_prefetch"):
            if type(self.config.get(flag, False)) is not bool:
                raise OscarReadinessError(f"{flag} must be an explicit boolean")
''', '''        if self.config.get("experimental_merge_prefetch", False):
            require_capabilities({"merge_lse_prefetch_bf16_out"})
''',),
        "tools/serving_variants.py": ('''    # 2026-12-03: preserve rotation shapes and FP32 accumulation order.
    "compact_later_attention": "experimental_compact_later_attention",
    "merge_prefetch": "experimental_merge_prefetch",
''', '''    # Archive #172/#187: withdraw the regressed dataflow bundle from named presets,
    # including stale effective configs. Explicit variant=None is research.
    if variant is not None:
        selected["experimental_compact_later_attention"] = False
        selected["experimental_merge_prefetch"] = False
''', '''    for flag in ("experimental_compact_later_attention", "experimental_merge_prefetch"):
        if selected.get(flag, False) and not selected.get("experimental_official_math", False):
            raise ValueError(f"{flag} requires official rotated-source attention")
'''),
    }.get(path, ())
    for addition in additions:
        if source.count(addition) != 1:
            raise ValueError("dataflow host source drift: " + path)
        source = source.replace(addition, "", 1)
    return source
