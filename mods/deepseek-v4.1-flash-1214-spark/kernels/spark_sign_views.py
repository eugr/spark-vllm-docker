import hashlib
import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def extension():
    from torch.utils.cpp_extension import load

    root = Path(os.environ.get("SPARK_SIGN_SOURCE_DIR", "/spark-signs"))
    h = hashlib.sha256(
        (root / "binding.cpp").read_bytes() + (root / "sign_views.cu").read_bytes()
    ).hexdigest()[:12]
    return load(
        name="spark_sign_views_" + h,
        sources=[str(root / "binding.cpp"), str(root / "sign_views.cu")],
        extra_include_paths=["/usr/local/lib/python3.12/dist-packages/vllm_exl3_moe/csrc/tf_shim"],
        extra_cflags=["-O3", "-std=c++23", "-D_GLIBCXX_ASSERTIONS"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_121,code=sm_121", "-lineinfo"],
        verbose=False,
    )
