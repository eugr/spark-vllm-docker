# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Load and budget excerpt refreshed from 22e5fa613420adebfbde19c79d87d19cf94d928f:
# vllm/v1/worker/gpu_worker.py

class Worker:
    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        with (
            self._maybe_get_memory_pool_context(tag="weights"),
            set_current_vllm_config(self.vllm_config),
            self._scoped_allocator_max_split(max_split_size_mb=_MAX_SPLIT_SIZE_MB),
            self._external_weight_charges.track(),
        ):
            self.model_runner.load_model(load_dummy_weights=load_dummy_weights)

        if (
            self.vllm_config.load_config.release_weight_page_cache
            and not load_dummy_weights
        ):
            # After the drafter too, which may read the same checkpoint files,
            # and after every rank, so that a rank still loading keeps the
            # pages it prefetched.
            get_world_group().barrier()
            release_checkpoint_page_cache()

        if self._external_weight_charges.fallback_bytes:
            self.requested_memory = self._resolve_requested_memory()
            logger.info(
                "Updated engine memory budget after disk fallback: %s GiB",
                format_gib(self.requested_memory),
            )

        if has_ec_transfer():
            get_ec_transfer().start_worker_services()

        if self.vllm_config.weight_transfer_config is not None:
            self.weight_transfer_engine = WeightTransferEngineFactory.create_engine(
                self.vllm_config.weight_transfer_config,
                self.vllm_config,
                self.device,
                self.model_runner.get_model(),
            )

        # Preserve parallel weight loading, then use serving's thread count
        # for profiling and compilation so Dynamo's global-state guards remain
        # valid when requests arrive.
        set_torch_threads_for_runtime()
