# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Excerpt from upstream 81d0c4e40c4821867615da73379c7624d2ea66b6.

class HcUpGateMixSmallM:
    @cute.kernel
    def kernel(self, low: Tensor, inputs: Tensor, weight: Tensor, outputs: Tensor):
        hidden = self.hidden
        low_rank = self.low_rank
        row_groups_per_cta = self.row_groups_per_cta
        dtype = low.element_type
        rows = low.shape[0]
        rows_per_cta = GROUP_ROWS * row_groups_per_cta
        num_k_tiles = low_rank // 32
        # Shift alternating rows by 16 banks for the warp's vector loads.
        smem_row_stride = low_rank + (32 if low_rank % 64 == 0 else 0)
        allocator = cutlass.memory.SmemAllocator()
        shared_bytes = max(
            rows_per_cta * smem_row_stride * 2, STREAMS * rows_per_cta * COLUMNS * 4
        )
        shared = allocator.allocate_array(
            cutlass.Uint8, shared_bytes, byte_alignment=16
        )
