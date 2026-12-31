# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Excerpt from upstream 9d63e1a5c4216c4f4eddfacec29d8f6e174a3b89.

class GPUModelRunner:
    def _get_num_drafted_and_verified(
        self, input_batch: InputBatch, num_sampled: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Drafted and verified draft tokens per request.

        Must run before the drafter overwrites the draft tokens being verified.
        """
        if self.speculator is None or input_batch.num_draft_tokens_per_req is None:
            return None, None
        counts = self.model_state.take_draft_counts(input_batch)
        if counts is not None:
            return counts
        draft_tokens = self.req_states.draft_tokens[input_batch.idx_mapping]
        # -1 marks a draft slot without a draft token.
        num_drafted = (draft_tokens != -1).sum(dim=-1)
        num_bonus_tokens = self.model_state.num_new_sampled_tokens_per_step
        if self.speculator.num_drafted_per_req is not None:
            # A slot past the drafts still counts if verification accepted it.
            num_drafted = torch.minimum(
                num_drafted,
                torch.maximum(
                    self.speculator.num_drafted_per_req[input_batch.idx_mapping],
                    num_sampled - num_bonus_tokens,
                ),
            )
        num_in_forward = input_batch.cu_num_logits.diff() - num_bonus_tokens
        num_verified = torch.minimum(num_in_forward, num_drafted)
        return num_drafted, num_verified

    def next_method(self):
        pass
