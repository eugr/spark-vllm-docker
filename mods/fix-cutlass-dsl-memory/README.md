# CuTe DSL memory-compat mod

Installs `nvidia-cutlass-dsl[cu13]==4.8.0` in the running container when the
image's DSL release does not provide the `cutlass.memory` module.

The image-wide CUTLASS DSL pin is 4.7.0 (Dockerfile `ARG CUTLASS_DSL_VERSION`,
mirrored by `build-and-copy.sh` and `mods/exp-b12x`). The vLLM ref these images
build from pins `nvidia-cutlass-dsl[cu13]==4.8.0`, and its newer CuTe DSL
kernels import `cutlass.memory.SmemAllocator` directly instead of going through
vLLM's own version switch in `vllm/vllm_flash_attn/cute/compat.py`. On 4.7.0
that module does not exist, so the kernel fails while it is being compiled:

```text
File ".../vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_up_gate_mix_small_m.py", line 81, in kernel
    allocator = cutlass.memory.SmemAllocator()
AttributeError: module 'cutlass' has no attribute 'memory'
```

Affected kernels seen in the installed package: `qwen4_exp` (HyperConnection
up/gate/mix), `kimi_k3`, `glm5next`, `ergo`, `flint` and `minimax_m3`. For
Qwen4 the crash surfaces during the MTP profile run, after the checkpoint is
already loaded, so the launch dies late with `EngineCore failed to start`.

The mod no-ops when `cutlass.memory` already imports, so it stays harmless on
images rebuilt with a newer pin, and fails closed when the import is still
missing after the install (no network, unsolvable pin).

The bump happens at launch rather than in the Dockerfile because the B12X
images are validated against the 4.7.0 pairing and `mods/exp-b12x` pins that
version back for the recipes that use it.

## Usage

[recipes/qwen4-35b-nvfp4-nomod.yaml](../../recipes/qwen4-35b-nvfp4-nomod.yaml)
applies it automatically. To apply it to another launch:

```bash
./launch-cluster.sh --apply-mod ./mods/fix-cutlass-dsl-memory ...
```

Set `CUTLASS_DSL_VERSION` to install a different release; 4.8.0 is the release
the current vLLM ref pins.
