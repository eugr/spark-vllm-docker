#!/usr/bin/env python3
"""Restore the unsupported-primary SWA block fallback changed by vLLM #53007."""

from __future__ import annotations

import ast
import sys
from pathlib import Path


TARGET_REL = Path("vllm/model_executor/layers/attention/attention.py")
MARKER = "spark-vllm-docker: preserve unsupported-primary SWA fallback"
ANCHOR = """            page_budget = shared_page or sw_per_token * block_size
            sw_block_size = _largest_kernel_block_within(
                self.attn_backend, sw_per_token, page_budget, block_size
            )
            return SlidingWindowSpec(
"""
# vLLM #53175 makes supported kernel sizes depend on the layer's KV spec.
SPEC_ANCHOR = """            sw_per_token = kv_cache_spec.real_page_size_bytes
            page_budget = shared_page or sw_per_token * block_size
            sw_block_size = _largest_kernel_block_within(
                self.attn_backend,
                sw_per_token,
                page_budget,
                block_size,
                kv_cache_spec,
            )
            return SlidingWindowSpec(
"""
FALLBACK = f"""            # {MARKER}.
            # Keep #53007's primary-size choice when the backend supports it.
            # Otherwise start small so page unification can scale the block
            # exactly, instead of padding a larger non-divisor (e.g. 64 vs
            # 1648 tokens for FlashInfer on Qwen3.8 + DFlash2).
            # Explicitly padded skip-quant pages still prefer the largest fit.
            if shared_page is None and sw_block_size != block_size:
                kernel_sizes = self.attn_backend.get_supported_kernel_block_sizes()
                sw_block_size = min(
                    (s if isinstance(s, int) else s.base for s in kernel_sizes),
                    default=block_size,
                )
"""
REPLACEMENT = ANCHOR.replace(
    "            return SlidingWindowSpec(\n",
    FALLBACK + "            return SlidingWindowSpec(\n",
)
SPEC_REPLACEMENT = SPEC_ANCHOR.replace(
    "            return SlidingWindowSpec(\n",
    FALLBACK.replace(
        "get_supported_kernel_block_sizes()",
        "get_supported_kernel_block_sizes(\n"
        "                    kv_cache_spec\n"
        "                )",
    )
    + "            return SlidingWindowSpec(\n",
)
LAYOUTS = ((ANCHOR, REPLACEMENT), (SPEC_ANCHOR, SPEC_REPLACEMENT))
LEGACY_CALL = """            sw_block_size = _largest_kernel_block_within(
                self.attn_backend, sw_per_token, shared_page, block_size
            )
"""
# #60252 supersedes the fallback with a divisor-aware selector. Validate both
# its implementation and its use by SWA before accepting it as already fixed.
DIVISOR_SELECTION = """    if divisor_of is not None:
        dividing = [b for b in fitting if divisor_of % b == 0]
        dividing.extend(
            b
            for s in sizes
            if isinstance(s, MultipleOf)
            for b in range(s.base, max_block_size + 1, s.base)
            if divisor_of % b == 0
        )
        if dividing:
            return max(dividing)
"""
DIVISOR_CALL = """            sw_block_size = _largest_kernel_block_within(
                self.attn_backend,
                sw_per_token,
                page_budget,
                block_size,
                kv_cache_spec,
                divisor_of=None if shared_page else block_size,
            )
            return SlidingWindowSpec(
"""
# The cache-manager API uses a plain AttentionSpec plus a layer configuration;
# backend constraints may now be resolved for the specific attention layer.
LAYER_CONFIG_DIVISOR_CALL = DIVISOR_CALL.replace(
    "                divisor_of=None if shared_page else block_size,\n",
    "                divisor_of=None if shared_page else block_size,\n"
    "                layer_name=self.layer_name,\n",
).replace("            return SlidingWindowSpec(\n", "            spec = AttentionSpec(\n")


# Hybrid draft pages retain the primary divisor before adjusting the page budget.
HYBRID_DIVISOR_ASSIGNMENT = "            divisor_of = None if shared_page else block_size\n"
HYBRID_DIVISOR_CALL = LAYER_CONFIG_DIVISOR_CALL.partition(
    "            spec = AttentionSpec("
)[0].replace("divisor_of=None if shared_page else block_size,", "divisor_of=divisor_of,")


class PatchError(RuntimeError):
    """The selection code has an unexpected or partially patched layout."""


def patch_source(source: str) -> tuple[str, str]:
    anchor_count = sum(source.count(anchor) for anchor, _ in LAYOUTS)
    if MARKER in source:
        if (
            source.count(MARKER) != 1
            or sum(source.count(replacement) for _, replacement in LAYOUTS) != 1
            or anchor_count
        ):
            raise PatchError("SWA block fallback patch is incomplete or duplicated")
        return source, "SWA block fallback fix is already present; skipping"
    if "def _largest_kernel_block_within(" not in source:
        return source, "Affected SWA block selector is absent; skipping"
    if "divisor_of" in source:
        assignment = source.find(HYBRID_DIVISOR_ASSIGNMENT)
        hybrid_call = (
            source.count(HYBRID_DIVISOR_ASSIGNMENT) == 1
            and 0 <= assignment < source.find(HYBRID_DIVISOR_CALL)
            and source.count(HYBRID_DIVISOR_CALL) == 1
        )
        if (
            source.count("    divisor_of: int | None = None,") != 1
            or source.count(DIVISOR_SELECTION) != 1
            or sum(source.count(call) for call in (
                DIVISOR_CALL, LAYER_CONFIG_DIVISOR_CALL
            )) + hybrid_call != 1
            or anchor_count
        ):
            raise PatchError("SWA divisor-aware selection is incomplete or changed")
        ast.parse(source)
        return source, "SWA divisor-aware fix from vLLM #60252 is present; skipping"
    if LEGACY_CALL in source and "page_budget = shared_page or" not in source:
        return source, "Pre-#53007 SWA block selection is present; skipping"
    if anchor_count != 1:
        raise PatchError(
            "expected exactly one #53007 SWA selection block; "
            "review the upstream implementation before updating this patch"
        )
    anchor, replacement = next(
        (anchor, replacement) for anchor, replacement in LAYOUTS if anchor in source
    )
    patched = source.replace(anchor, replacement, 1)
    ast.parse(patched)
    return patched, "Applied SWA block fallback fix for vLLM PR #53007"


def main() -> None:
    source_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    target = source_root / TARGET_REL
    if not target.exists():
        print(f"{TARGET_REL} is absent; SWA block fallback patch is not applicable")
        return
    source = target.read_text()
    try:
        patched, message = patch_source(source)
    except (PatchError, SyntaxError) as exc:
        raise SystemExit(f"SWA block fallback patch failed: {exc}") from exc
    if patched != source:
        target.write_text(patched)
    print(message)


if __name__ == "__main__":
    main()
