"""Compile before loading 95+ GiB of weights so nvcc has room on GB10."""

from time import monotonic

import spark_dense
import spark_pfx
import spark_sign_views
from check_scratch import main as check_scratch
from vllm.models.deepseek_v41.common.engram import _load_engram_disk_ext
from vllm_exl3_moe import kernels, l2pf, mrow, rdma, router, smoe, tf_experts

for build in (
    kernels.ext,
    _load_engram_disk_ext,
    mrow.ext,
    smoe.ext,
    rdma.ext,
    l2pf.ext,
    router.ext,
    tf_experts._ext,
    spark_sign_views.extension,
    spark_pfx.extension,
    spark_dense._recon_ext,
):
    start = monotonic()
    print(f"{build.__module__}.{build.__name__}", flush=True)
    module = build()
    print(f"{module.__name__}: {monotonic() - start:.2f}s", flush=True)

check_scratch()
