"""Image-build counterpart of prebuild.py: compile the DSV4.1-EXL3 JIT
extensions into TORCH_EXTENSIONS_DIR without a GPU or the mounted model.

prebuild.py (upstream, avifenesh/drinkme @ 81b9992) compiles the same
extensions and then runs check_scratch(); that check needs a GPU and the
checkpoint's exl3_moe_plan.json, so it cannot run during an image build.
The regular Dockerfile's runner stage (pinned-tree builds only) uses this
script at build time and leaves the runtime to load the baked cache (torch
reuses up-to-date Ninja builds).

Vendored under the same Apache-2.0 terms as the drinkme recipe tree; see
README.md and LICENSE.apache-2.0 in this directory.
"""

from time import monotonic

import spark_dense
import spark_pfx
import spark_sign_views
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
