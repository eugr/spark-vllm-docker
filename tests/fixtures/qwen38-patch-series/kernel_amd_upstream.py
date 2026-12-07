# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Excerpt from vLLM 4064369ebcca527d8a38bffc38090d50cd81561b.

class KernelConfig:
    monokernel: bool = False
    """If True, run decode steps on the model's specialized decode (RFC #60904),
    e.g. a persistent kernel covering most or all of a decoder layer. Equivalent
    to `--additional-config '{"decode_backend": "latency_specialized"}'`. Which
    models, hardware and parallel layouts support it is model-specific; an
    unsupported deployment is refused at startup."""

    amd_kernels: AmdKernelsConfig = Field(default_factory=AmdKernelsConfig)
    """Routes to `amd_kernels` FlyDSL kernels on ROCm gfx950; see
    `AmdKernelsConfig`."""

    moe_backend: MoEBackend = "auto"
    """Backend for MoE expert computation kernels. Out-of-tree platforms can
    add names to the in-tree options:

    """
