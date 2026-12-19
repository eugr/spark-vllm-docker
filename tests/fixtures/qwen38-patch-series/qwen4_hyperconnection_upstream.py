# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Excerpt from upstream db6f004d7f6b3438aae17f4b006af7d11aa0d8e3.

_AUX_HIDDEN_STATE_SOURCES = ("hc_mean", "hc_mix")


def resolve_aux_hidden_state_source(spec_config: object | None) -> str:
    """Validate and return the Qwen4Exp aux hidden-state tap ('hc_mean' or 'hc_mix')."""
    method = getattr(spec_config, "method", None)
    if method not in ("dflash", "dspark", "extract_hidden_states"):
        return "hc_mean"
    draft_model_config = getattr(spec_config, "draft_model_config", None)
    draft_hf_cfg = getattr(draft_model_config, "hf_config", None)
    aux_source = getattr(draft_hf_cfg, "aux_hidden_state", None)
    if aux_source is None or aux_source == "":
        if method == "extract_hidden_states":
            raise ValueError(
                "Qwen4Exp extraction requires draft_model_config.hf_config."
                "aux_hidden_state to be set to 'hc_mean' or 'hc_mix'."
            )
        raise ValueError(
            "Qwen4Exp speculative decoding with DFlash/DSpark requires the "
            "draft config to set `aux_hidden_state` ('hc_mean' or 'hc_mix'). "
            "For checkpoints that omit this field, pass "
            '`--hf-overrides \'{"aux_hidden_state": "hc_mean"}\'` or '
            '`--hf-overrides \'{"aux_hidden_state": "hc_mix"}\'`.'
        )
    if aux_source not in _AUX_HIDDEN_STATE_SOURCES:
        raise ValueError(
            f"Unsupported Qwen4Exp aux_hidden_state source: {aux_source!r}. "
            "Expected 'hc_mean' or 'hc_mix'."
        )
    return str(aux_source)


__all__ = [
    "GatedResidual",
    "GroupedGemmaRMSNorm",
    "HyperConnectionBase",
    "HyperConnectionConfig",
    "resolve_aux_hidden_state_source",
]
