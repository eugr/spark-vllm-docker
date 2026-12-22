# syntax=docker/dockerfile:1.6

# Limit build parallelism to reduce OOM situations
ARG BUILD_JOBS=16
ARG CUDA_IMAGE=nvidia/cuda:13.0.2-devel-ubuntu24.04
ARG NCCL_NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"
ARG TORCH_VERSION=2.14.0
ARG TORCHVISION_VERSION=0.29.0
ARG TORCHAUDIO_VERSION=2.11.0
ARG CUTLASS_DSL_VERSION=4.8.0

# Empty fallback for ordinary remote-source builds. A caller may override this
# stage with --build-context vllm_source=/path/to/checkout.
FROM scratch AS vllm_source

# =========================================================
# STAGE 1: Base Build Image
# =========================================================
FROM ${CUDA_IMAGE} AS base

ARG TORCH_VERSION
ARG TORCHVISION_VERSION
ARG TORCHAUDIO_VERSION
ARG CUTLASS_DSL_VERSION

# Build parallemism
ARG BUILD_JOBS
ENV MAX_JOBS=${BUILD_JOBS}
ENV CMAKE_BUILD_PARALLEL_LEVEL=${BUILD_JOBS}
ENV NINJAFLAGS="-j${BUILD_JOBS}"
ENV MAKEFLAGS="-j${BUILD_JOBS}"
# disable for conflicts with DeepGEMM
ENV DG_JIT_USE_NVRTC=0
ENV USE_CUDNN=1

# Set non-interactive frontend to prevent apt prompts
ENV DEBIAN_FRONTEND=noninteractive

# Allow pip to install globally on Ubuntu 24.04 without a venv
ENV PIP_BREAK_SYSTEM_PACKAGES=1

# Set pip cache directory
ENV PIP_CACHE_DIR=/root/.cache/pip
ENV UV_CACHE_DIR=/root/.cache/uv
ENV UV_SYSTEM_PYTHON=1
ENV UV_BREAK_SYSTEM_PACKAGES=1
ENV UV_LINK_MODE=copy
# Set timeouts
ENV UV_HTTP_TIMEOUT=600
ENV UV_HTTP_RETRIES=10

# Set the base directory environment variable
ENV VLLM_BASE_DIR=/workspace/vllm

# 1. Install Build Dependencies & Ccache
# Added ccache to enable incremental compilation caching
RUN apt update && \
    apt install -y --no-install-recommends \
    curl vim cmake build-essential ninja-build \
    libcudnn9-cuda-13 libcudnn9-dev-cuda-13 \
    python3-dev python3-pip git wget \
    libibverbs1 libibverbs-dev rdma-core \
    ccache devscripts debhelper fakeroot \
    && rm -rf /var/lib/apt/lists/* \
    && pip install uv

# Additional deps
RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
     TORCHVISION_SPEC="torchvision" && \
     TORCHAUDIO_SPEC="torchaudio" && \
     if [ -n "$TORCHVISION_VERSION" ]; then TORCHVISION_SPEC="torchvision==$TORCHVISION_VERSION"; fi && \
     if [ "$TORCHAUDIO_VERSION" = "none" ]; then \
         TORCHAUDIO_SPEC=""; \
     elif [ -n "$TORCHAUDIO_VERSION" ]; then \
         TORCHAUDIO_SPEC="torchaudio==$TORCHAUDIO_VERSION"; \
     fi && \
     set -- "torch==$TORCH_VERSION" "$TORCHVISION_SPEC" && \
     if [ -n "$TORCHAUDIO_SPEC" ]; then set -- "$@" "$TORCHAUDIO_SPEC"; fi && \
     uv pip install "$@" triton --index-url https://download.pytorch.org/whl/cu130 && \
     uv pip install nvidia-nvshmem-cu13 \
        "nvidia-cutlass-dsl[cu13]==$CUTLASS_DSL_VERSION" \
        "apache-tvm-ffi==0.1.12" filelock pynvml requests tqdm

# Configure Ccache for CUDA/C++
ENV PATH=/usr/lib/ccache:$PATH
ENV CCACHE_DIR=/root/.ccache
# Limit ccache size to prevent unbounded growth (e.g. 50G)
ENV CCACHE_MAXSIZE=50G
# Enable compression to save space
ENV CCACHE_COMPRESS=1
# Tell CMake to use ccache for compilation
ENV CMAKE_CXX_COMPILER_LAUNCHER=ccache
ENV CMAKE_CUDA_COMPILER_LAUNCHER=ccache

# 2. Set Environment Variables
ARG TORCH_CUDA_ARCH_LIST="12.1a"
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}
ARG NCCL_NVCC_GENCODE
ENV TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas

# Setup Workspace
WORKDIR $VLLM_BASE_DIR

# Build NCCL with mesh support (TODO: only do it if arch is 12.1) - artifacts will be in /workspace/nccl/build/pkg/deb
# RUN git clone -b dgxspark-3node-ring https://github.com/zyang-dev/nccl.git && \
#     cd nccl && make -j ${BUILD_JOBS} src.build NVCC_GENCODE="${NCCL_NVCC_GENCODE}" && \
#     make pkg.debian.build && apt install -y --no-install-recommends --allow-downgrades ./build/pkg/deb/*.deb

RUN git clone https://github.com/NVIDIA/nccl.git && \
    cd nccl && make -j ${BUILD_JOBS} src.build NVCC_GENCODE="${NCCL_NVCC_GENCODE}" && \
    make pkg.debian.build && apt install -y --no-install-recommends --allow-downgrades --allow-change-held-packages ./build/pkg/deb/*.deb

# =========================================================
# STAGE 2: FlashInfer Builder
# =========================================================
FROM base AS flashinfer-builder

ARG FLASHINFER_CUDA_ARCH_LIST="12.1a"
ENV FLASHINFER_CUDA_ARCH_LIST=${FLASHINFER_CUDA_ARCH_LIST}
# The provider shim accepts the same space-separated dotted architectures.
ENV FLASHINFER_JIT_CACHE_PROVIDER_ARCHS=${FLASHINFER_CUDA_ARCH_LIST}
WORKDIR $VLLM_BASE_DIR
ARG FLASHINFER_REPO=https://github.com/flashinfer-ai/flashinfer.git
ARG FLASHINFER_REF=main
ARG FLASHINFER_BUILD_CUBIN=1
ARG FLASHINFER_BUILD_JIT_CACHE=1
ARG FLASHINFER_BUILD_PYTHON=/usr/bin/python3

# FlashInfer's source checkout may carry a .python-version. Keep no-isolation
# builds on the prepared system interpreter instead of letting upstream source
# select a separate uv-managed Python without the installed build dependencies.
ENV UV_PYTHON_DOWNLOADS=never

# --- CACHE BUSTER ---
# Change this argument to force a re-download of FlashInfer
ARG CACHEBUST_FLASHINFER=1

# Additional deps
RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
     uv pip install --python "$FLASHINFER_BUILD_PYTHON" packaging filelock

# Smart Git Clone (Fetch changes instead of full re-clone)
RUN --mount=type=cache,id=repo-cache,target=/repo-cache \
    echo "CACHEBUST_FLASHINFER=${CACHEBUST_FLASHINFER}" && \
    FLASHINFER_REPO_KEY="$(printf '%s' "$FLASHINFER_REPO" | sha256sum | cut -d' ' -f1)" && \
    mkdir -p "/repo-cache/flashinfer-$FLASHINFER_REPO_KEY" && \
    cd "/repo-cache/flashinfer-$FLASHINFER_REPO_KEY" && \
    if [ ! -d "flashinfer" ]; then \
        echo "Cache miss: Cloning FlashInfer from scratch..." && \
        git clone --recursive "$FLASHINFER_REPO" flashinfer && \
        cd flashinfer; \
    else \
        echo "Cache hit: Fetching flashinfer updates..." && \
        cd flashinfer && \
        git fetch origin && \
        git fetch origin --tags --force; \
    fi && \
    (git checkout --detach "origin/${FLASHINFER_REF}" 2>/dev/null || git checkout "$FLASHINFER_REF") && \
    git reset --hard HEAD && \
    git submodule update --init --recursive && \
    git clean -fdx && \
    git gc --auto && \
    cp -a "/repo-cache/flashinfer-$FLASHINFER_REPO_KEY/flashinfer" /workspace/flashinfer

WORKDIR /workspace/flashinfer

ARG FLASHINFER_APPLY_REGULAR_PATCHES=0
COPY docker/apply_patch_series.sh /tmp/apply_patch_series.sh
COPY docker/patches/qwen3.8/flashinfer/ /tmp/regular-flashinfer/
RUN bash /tmp/apply_patch_series.sh flashinfer "$FLASHINFER_REPO" \
    "$FLASHINFER_APPLY_REGULAR_PATCHES" /tmp/regular-flashinfer

ARG FLASHINFER_PRS=""

# PR refs include the branch history they were developed on. Use upstream main
# only to identify each PR's patch range, then apply that patch to FLASHINFER_REF.
RUN set -eux; \
    FLASHINFER_REQUESTED_HEAD="$(git rev-parse HEAD)"; \
    if [ -n "$FLASHINFER_PRS" ]; then \
        # cp -a preserves the source repository's index stat data, but the copied
        # files have different filesystem identities. Refresh before --index apply.
        git update-index --refresh; \
        git config --global user.email "builder@example.com"; \
        git config --global user.name "Docker Builder"; \
        \
        echo "Applying PR patches to FlashInfer ref $FLASHINFER_REF ($FLASHINFER_REQUESTED_HEAD): $FLASHINFER_PRS"; \
        echo "Fetching origin/main only to calculate PR patch ranges; current checkout remains $FLASHINFER_REF."; \
        git fetch origin +refs/heads/main:refs/remotes/origin/main; \
        for pr in $FLASHINFER_PRS; do \
            echo "Fetching PR #$pr and applying its patch onto current HEAD..."; \
            git fetch origin +pull/${pr}/head:pr-${pr}; \
            pr_base="$(git merge-base origin/main pr-${pr} || true)"; \
            if [ -z "$pr_base" ]; then \
                echo "Unable to find an origin/main merge-base for FlashInfer PR #$pr."; \
                exit 1; \
            fi; \
            patch_file="/tmp/flashinfer-pr-${pr}.patch"; \
            echo "FlashInfer PR #$pr patch range: $pr_base..pr-${pr}; apply target: $(git rev-parse HEAD)."; \
            git diff --binary "$pr_base" "pr-${pr}" > "$patch_file"; \
            if [ ! -s "$patch_file" ]; then \
                echo "FlashInfer PR #$pr has no patch relative to origin/main; skipping."; \
                rm -f "$patch_file"; \
                continue; \
            fi; \
            if git apply --reverse --check --binary "$patch_file" >/dev/null 2>&1; then \
                echo "FlashInfer PR #$pr patch is already applied to HEAD; skipping."; \
                rm -f "$patch_file"; \
                continue; \
            fi; \
            if git apply --3way --index --binary "$patch_file"; then \
                if git diff --cached --quiet; then \
                    echo "FlashInfer PR #$pr patch produced no staged changes; skipping."; \
                else \
                    git commit -m "Apply FlashInfer PR #${pr}"; \
                fi; \
                rm -f "$patch_file"; \
            else \
                conflict_files="$(git diff --name-only --diff-filter=U)"; \
                if [ -n "$conflict_files" ]; then \
                    echo "FlashInfer PR #$pr has patch conflicts: $conflict_files"; \
                else \
                    echo "FlashInfer PR #$pr patch failed without unmerged files."; \
                fi; \
                rm -f "$patch_file"; \
                git reset --hard HEAD; \
                exit 1; \
            fi; \
        done; \
        if ! git merge-base --is-ancestor "$FLASHINFER_REQUESTED_HEAD" HEAD; then \
            echo "Requested FlashInfer ref $FLASHINFER_REF ($FLASHINFER_REQUESTED_HEAD) is not an ancestor of final HEAD $(git rev-parse HEAD) after PR application."; \
            exit 1; \
        fi; \
        echo "Final FlashInfer source after PR application: requested $FLASHINFER_REF ($FLASHINFER_REQUESTED_HEAD), final $(git describe --tags --always --dirty)."; \
    fi



# Temporary workaround for FlashInfer's B12X loader include-order regression
# (601cb127). Apply after requested PRs, and skip refs where it is already fixed.
# Remove once supported refs include the upstream fix.
COPY docker/patch_flashinfer_b12x_loader_include_order.py /tmp/patch_flashinfer_b12x_loader_include_order.py
RUN "$FLASHINFER_BUILD_PYTHON" /tmp/patch_flashinfer_b12x_loader_include_order.py .

# FlashInfer #9765 accepts the extra graph output added in cuDNN FE 1.33.
# Backport for source refs predating the fix; fixed refs remain unchanged.
COPY docker/patch_vllm_cudnn_frontend.py /tmp/patch_vllm_cudnn_frontend.py
RUN "$FLASHINFER_BUILD_PYTHON" /tmp/patch_vllm_cudnn_frontend.py flashinfer .

# FlashInfer #5240 reuses checksum-verified cubins from the cache mount below.
COPY docker/build_flashinfer_jit_providers.sh /tmp/build_flashinfer_jit_providers.sh
RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    --mount=type=cache,id=ccache,target=/root/.ccache \
    --mount=type=cache,id=cubins-cache,target=/workspace/flashinfer/flashinfer-cubin/flashinfer_cubin/cubins \
    # flashinfer-python
    sed -i -e 's/license = "Apache-2.0"/license = { text = "Apache-2.0" }/' -e '/license-files/d' pyproject.toml && \
    "$FLASHINFER_BUILD_PYTHON" -c 'import filelock, packaging, requests, torch, tqdm' && \
    uv build --python "$FLASHINFER_BUILD_PYTHON" --no-build-isolation --wheel . --out-dir=/workspace/wheels -v && \
    # The B12X fork does not need the flashinfer-cubin wheel.
    if [ "$FLASHINFER_BUILD_CUBIN" = "1" ]; then \
        (cd flashinfer-cubin && uv build --python "$FLASHINFER_BUILD_PYTHON" --no-build-isolation --wheel . --out-dir=/workspace/wheels -v); \
    fi && \
    # B12X uses runtime JIT; skip AOT providers and their cubin downloads too.
    if [ "$FLASHINFER_BUILD_JIT_CACHE" = "1" ]; then \
        bash /tmp/build_flashinfer_jit_providers.sh "$FLASHINFER_BUILD_PYTHON" /workspace/wheels && \
        (cd flashinfer-jit-cache && uv build --python "$FLASHINFER_BUILD_PYTHON" --no-build-isolation --wheel . --out-dir=/workspace/wheels -v); \
    fi && \
    # dump git ref and target architecture in the wheels dir
    git rev-parse HEAD > /workspace/wheels/.flashinfer-commit && \
    printf '%s\n' "$FLASHINFER_CUDA_ARCH_LIST" > /workspace/wheels/.flashinfer-arch

# =========================================================
# STAGE 3: FlashInfer Wheel Export
# =========================================================
FROM scratch AS flashinfer-export
COPY --from=flashinfer-builder /workspace/wheels /

# =========================================================
# STAGE 4: vLLM Builder
# =========================================================
FROM base AS vllm-builder
ARG RUSTUP_TOOLCHAIN=stable
ARG CUTLASS_DSL_VERSION
ENV RUSTUP_HOME=/opt/rustup
ENV CARGO_HOME=/opt/cargo
ENV PATH=/opt/cargo/bin:$PATH
ENV PROTOC_INCLUDE=/usr/include

# DeepGEMM's DeepJIT headers include elfutils/libdwfl.h (provided by libdw-dev).
RUN apt update && \
    apt install -y --no-install-recommends \
        ca-certificates pkg-config protobuf-compiler libprotobuf-dev libdw-dev && \
    rm -rf /var/lib/apt/lists/* && \
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | \
      sh -s -- -y --profile minimal --default-toolchain ${RUSTUP_TOOLCHAIN} --no-modify-path && \
    rustc --version && \
    cargo --version

ARG TORCH_CUDA_ARCH_LIST="12.1a"
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}
WORKDIR $VLLM_BASE_DIR

# --- VLLM SOURCE CACHE BUSTER ---
ARG CACHEBUST_VLLM=1

# Git reference (branch, tag, or SHA) to checkout
ARG VLLM_UPSTREAM_REPO=https://github.com/vllm-project/vllm.git
ARG VLLM_REPO=https://github.com/vllm-project/vllm.git
ARG VLLM_REF=main
ARG VLLM_SOURCE_MODE=remote
ARG VLLM_SOURCE_COMMIT=""

# Empty overrides select DeepGEMM to match the patched vLLM source below.
ARG DEEPGEMM_REPO=""
ARG DEEPGEMM_REF=""
ENV DEEPGEMM_SRC_DIR=/workspace/DeepGEMM

# The upstream repository uses the shared checkout cache. Custom repositories
# are cloned outside it so a fork can never reuse or mutate the upstream clone.
RUN --mount=type=cache,id=repo-cache,target=/repo-cache \
    --mount=type=bind,from=vllm_source,target=/tmp/vllm-local-source \
    set -eux; \
    echo "CACHEBUST_VLLM=${CACHEBUST_VLLM}"; \
    if [ "$VLLM_SOURCE_MODE" = "local" ]; then \
        echo "Local vLLM source selected; using the staged build context."; \
        if [ -z "$VLLM_SOURCE_COMMIT" ]; then \
            echo "VLLM_SOURCE_COMMIT is required for a local vLLM source build." >&2; \
            exit 1; \
        fi; \
        if [ ! -d /tmp/vllm-local-source/.git ]; then \
            echo "Local vLLM source context does not contain a self-contained Git checkout." >&2; \
            exit 1; \
        fi; \
        cp -a /tmp/vllm-local-source /tmp/vllm-custom; \
        cd /tmp/vllm-custom; \
        if [ "$(git rev-parse HEAD)" != "$VLLM_SOURCE_COMMIT" ]; then \
            echo "Local vLLM source commit does not match VLLM_SOURCE_COMMIT." >&2; \
            exit 1; \
        fi; \
        git reset --hard "$VLLM_SOURCE_COMMIT"; \
        git clean -fdx; \
        git remote remove origin 2>/dev/null || true; \
        rm -f .git/FETCH_HEAD; \
        cp -a /tmp/vllm-custom "$VLLM_BASE_DIR/vllm"; \
    elif [ "$VLLM_REPO" != "$VLLM_UPSTREAM_REPO" ]; then \
        echo "Custom vLLM repository selected; bypassing shared checkout cache."; \
        git clone --recursive "$VLLM_REPO" /tmp/vllm-custom; \
        cd /tmp/vllm-custom; \
        if git rev-parse --verify --quiet "refs/remotes/origin/$VLLM_REF"; then \
            git checkout --detach "origin/$VLLM_REF"; \
        else \
            git checkout --detach "$VLLM_REF"; \
        fi; \
        git submodule update --init --recursive; \
        cp -a /tmp/vllm-custom "$VLLM_BASE_DIR/vllm"; \
    else \
        cd /repo-cache; \
        if [ ! -d "vllm" ]; then \
            echo "Cache miss: Cloning vLLM from scratch..."; \
            git clone --recursive "$VLLM_REPO" vllm; \
        else \
            echo "Cache hit: Fetching updates..."; \
            cd vllm; \
            git fetch origin; \
            git fetch origin --tags --force; \
            cd ..; \
        fi; \
        cd vllm; \
        if git rev-parse --verify --quiet "refs/remotes/origin/$VLLM_REF"; then \
            git checkout --detach "origin/$VLLM_REF"; \
        else \
            git checkout --detach "$VLLM_REF"; \
        fi; \
        git reset --hard HEAD; \
        git submodule update --init --recursive; \
        git clean -fdx; \
        git gc --auto; \
        cp -a /repo-cache/vllm "$VLLM_BASE_DIR/"; \
    fi

WORKDIR $VLLM_BASE_DIR/vllm

ARG VLLM_PRESET_PRS=""
ARG VLLM_APPLY_PRESET_PRS=""
ARG VLLM_PRS=""
ARG VLLM_PRESERVE_SM12X_TARGET=0
ARG VLLM_PATCH_B12X_C128A_ALIGNMENT=0
# The pinned vLLM tree the DeepSeek-V4.1-Flash EXL3 patchset is anchored to.
# The series applies only when the checked-out tree matches, so every other
# build is unaffected. Keep in sync with the runner stage's gate and
# recipes/deepseek-v4.1-flash-1214.yaml.
ARG DSV41_EXL3_VLLM_PIN=6e517b15c1833cf72a7f557ee32524d98682e617

COPY docker/apply_patch_series.sh /tmp/apply_patch_series.sh
COPY docker/patches/qwen3.8/vllm/ /tmp/regular-vllm/
COPY docker/patches/dsv41-exl3/vllm/ /tmp/dsv41-exl3-vllm/

# Numeric PR refs are resolved from vllm-project/vllm. Full GitHub PR URLs are
# downloaded from the named repository, preserving that PR's own base range.
# In both cases, apply only the resulting patch to VLLM_REF.
RUN set -eux; \
    VLLM_ALL_PRS=""; \
    VLLM_SELECTED_PRESET_PRS=""; \
    VLLM_APPLY_REGULAR_PATCHES=0; \
    VLLM_REQUESTED_HEAD="$(git rev-parse HEAD)"; \
    case "$VLLM_APPLY_PRESET_PRS" in \
        1|true|TRUE|yes|YES) VLLM_SELECTED_PRESET_PRS="$VLLM_PRESET_PRS"; VLLM_APPLY_REGULAR_PATCHES=1;; \
        0|false|FALSE|no|NO) VLLM_SELECTED_PRESET_PRS="";; \
        ""|auto|AUTO) \
            if [ -z "$VLLM_PRS" ]; then \
                if [ "$VLLM_REF" = "main" ]; then \
                    VLLM_SELECTED_PRESET_PRS="$VLLM_PRESET_PRS"; \
                    VLLM_APPLY_REGULAR_PATCHES=1; \
                else \
                    echo "Skipping preset vLLM PRs in auto mode because VLLM_REF=$VLLM_REF is not main."; \
                fi; \
            fi;; \
        *) echo "Invalid VLLM_APPLY_PRESET_PRS value: $VLLM_APPLY_PRESET_PRS"; exit 1;; \
    esac; \
    bash /tmp/apply_patch_series.sh vllm "$VLLM_REPO" \
        "$VLLM_APPLY_REGULAR_PATCHES" /tmp/regular-vllm; \
    # The DSV4.1-EXL3 series is self-gating: it applies only when the checked
    # out tree is the pinned commit from the upstream repository. The series
    # commits move HEAD, so record the requested commit here (before the
    # series runs) for the runner stage's EXL3 component gate; the dump-refs
    # step copies it into the wheel set.
    DSV41_EXL3_SERIES_ENABLED=0; \
    DSV41_REQUESTED_REPO="${VLLM_REPO%/}"; \
    DSV41_REQUESTED_REPO="${DSV41_REQUESTED_REPO%.git}"; \
    if [ "$(git rev-parse HEAD)" = "$DSV41_EXL3_VLLM_PIN" ] && \
       [ "$DSV41_REQUESTED_REPO" = "https://github.com/vllm-project/vllm" ]; then \
        DSV41_EXL3_SERIES_ENABLED=1; \
        git rev-parse HEAD > /workspace/.dsv41-exl3-commit; \
    fi; \
    bash /tmp/apply_patch_series.sh vllm "$VLLM_REPO" \
        "$DSV41_EXL3_SERIES_ENABLED" /tmp/dsv41-exl3-vllm; \
    for pr in $VLLM_SELECTED_PRESET_PRS $VLLM_PRS; do \
        case " $VLLM_ALL_PRS " in \
            *" $pr "*) ;; \
            *) VLLM_ALL_PRS="${VLLM_ALL_PRS:+$VLLM_ALL_PRS }$pr";; \
        esac; \
    done; \
    if [ -n "$VLLM_ALL_PRS" ]; then \
        # cp -a preserves the source repository's index stat data, but the copied
        # files have different filesystem identities. Refresh before --index apply.
        git update-index --refresh; \
        git config --global user.email "builder@example.com"; \
        git config --global user.name "Docker Builder"; \
        \
        echo "Applying PR patches to vLLM ref $VLLM_REF ($VLLM_REQUESTED_HEAD): $VLLM_ALL_PRS"; \
        VLLM_HAS_NUMERIC_PRS=""; \
        for pr in $VLLM_ALL_PRS; do \
            if printf '%s\n' "$pr" | grep -Eq '^[1-9][0-9]*$'; then \
                VLLM_HAS_NUMERIC_PRS=1; \
            fi; \
        done; \
        if [ -n "$VLLM_HAS_NUMERIC_PRS" ]; then \
            echo "Fetching upstream main to calculate numeric PR patch ranges; current checkout remains $VLLM_REF."; \
            git remote remove vllm-upstream >/dev/null 2>&1 || true; \
            git remote add vllm-upstream "$VLLM_UPSTREAM_REPO"; \
            git fetch vllm-upstream +refs/heads/main:refs/remotes/vllm-upstream/main; \
        fi; \
        pr_index=0; \
        for pr in $VLLM_ALL_PRS; do \
            pr_index=$((pr_index + 1)); \
            patch_file="/tmp/vllm-pr-${pr_index}.patch"; \
            if printf '%s\n' "$pr" | grep -Eq '^[1-9][0-9]*$'; then \
                pr_head="vllm-pr-${pr_index}"; \
                echo "Fetching upstream vLLM PR #$pr and applying its patch onto current HEAD..."; \
                git fetch vllm-upstream "+pull/${pr}/head:${pr_head}"; \
                pr_base="$(git merge-base vllm-upstream/main "$pr_head" || true)"; \
                if [ -z "$pr_base" ]; then \
                    echo "Unable to find an upstream main merge-base for PR #$pr."; \
                    exit 1; \
                fi; \
                echo "PR #$pr patch range: $pr_base..$pr_head; apply target: $(git rev-parse HEAD)."; \
                git diff --binary "$pr_base" "$pr_head" > "$patch_file"; \
            elif printf '%s\n' "$pr" | grep -Eq '^https://github\.com/[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*/pull/[1-9][0-9]*/?$'; then \
                pr_url="${pr%/}"; \
                echo "Fetching vLLM PR from ${pr_url}.diff and applying its patch onto current HEAD..."; \
                curl -fsSL --retry 3 --retry-delay 1 "${pr_url}.diff" -o "$patch_file"; \
            else \
                echo "Invalid vLLM PR reference: $pr" >&2; \
                exit 1; \
            fi; \
            if [ ! -s "$patch_file" ]; then \
                echo "vLLM PR $pr has no patch; skipping."; \
                rm -f "$patch_file"; \
                continue; \
            fi; \
            if git apply --reverse --check --binary "$patch_file" >/dev/null 2>&1; then \
                echo "vLLM PR $pr patch is already applied to HEAD; skipping."; \
                rm -f "$patch_file"; \
                continue; \
            fi; \
            if git apply --3way --index --binary "$patch_file"; then \
                if git diff --cached --quiet; then \
                    echo "vLLM PR $pr patch produced no staged changes; skipping."; \
                else \
                    git commit -m "Apply vLLM PR ${pr}"; \
                fi; \
                rm -f "$patch_file"; \
            else \
                conflict_files="$(git diff --name-only --diff-filter=U)"; \
                code_conflicts=""; \
                for conflict_file in $conflict_files; do \
                    case "$conflict_file" in \
                        tests/*|docs/*|*.md|*.rst) ;; \
                        *) code_conflicts="${code_conflicts:+$code_conflicts }$conflict_file";; \
                    esac; \
                done; \
                if [ -z "$conflict_files" ]; then \
                    echo "vLLM PR $pr patch failed without unmerged files."; \
                    rm -f "$patch_file"; \
                    git reset --hard HEAD; \
                    exit 1; \
                fi; \
                if [ -n "$code_conflicts" ]; then \
                    echo "vLLM PR $pr has code patch conflicts: $code_conflicts"; \
                    rm -f "$patch_file"; \
                    git reset --hard HEAD; \
                    exit 1; \
                fi; \
                echo "Skipping tests/docs conflicts for vLLM PR $pr: $conflict_files"; \
                for conflict_file in $conflict_files; do \
                    git checkout --ours -- "$conflict_file"; \
                    git add "$conflict_file"; \
                done; \
                if git diff --cached --quiet; then \
                    echo "vLLM PR $pr only changed conflicting tests/docs files; skipping."; \
                    git reset --hard HEAD; \
                else \
                    git commit -m "Apply vLLM PR ${pr}"; \
                fi; \
                rm -f "$patch_file"; \
            fi; \
        done; \
        if ! git merge-base --is-ancestor "$VLLM_REQUESTED_HEAD" HEAD; then \
            echo "Requested vLLM ref $VLLM_REF ($VLLM_REQUESTED_HEAD) is not an ancestor of final HEAD $(git rev-parse HEAD) after PR application."; \
            exit 1; \
        fi; \
        echo "Final vLLM source after PR application: requested $VLLM_REF ($VLLM_REQUESTED_HEAD), final $(git describe --tags --always --dirty)."; \
    fi

# Targeted production subset of vLLM PR #47392. This patches the upstream
# FlashInfer B12x backend without carrying the PR's conflicting tests/docs.
# It is also safe for older refs (backend absent) and refs that already contain
# the fix (idempotent); unknown partial source shapes fail the build.
COPY docker/patch_vllm_*.py docker/pin_cutlass_dsl.py /tmp/vllm-patches/

# TEMPORARY PATCH: production changes from vLLM PR #58028. With --api-key,
# require authentication outside the liveness allowlist and true CORS
# preflights. Match code separately from docstring formatting so this supports
# both upstream and B12X. Remove once supported refs include the upstream fix.
RUN python3 /tmp/vllm-patches/patch_vllm_api_key_auth.py .

# TEMPORARY PATCH: vLLM PR #53007 / d29c88f162a3 chooses a large SWA
# kernel block even when the backend cannot run the primary block unsplit.
# On FlashInfer SM12x, 64 does not divide Qwen3.8's 1648-token page, so
# DFlash2 pages become mostly padding. Preserve the PR's supported-primary
# path and restore the smallest-block fallback. Remove once supported refs
# contain an equivalent upstream fix; unexpected source layouts fail closed.
# Supports both the original selector and #53175's per-layer KV-spec API.
# Recognizes #60252's divisor-aware replacement from the regular patch series.
RUN python3 /tmp/vllm-patches/patch_vllm_swa_block_size.py .

# TEMPORARY PATCH: vLLM PR #53306 added a preliminary CUDA-graph memory
# profiling capture, but only redirects the main graph manager and existing
# wrappers to its throwaway pool. MTP and other autoregressive speculators own
# separate prefill/decode managers, so their discarded profiling graphs can
# invalidate the persistent global pool before the real FULL capture. Keep all
# speculator managers in the throwaway pool until the oldest supported ref has
# the equivalent upstream fix.
RUN python3 /tmp/vllm-patches/patch_vllm_mrv2_speculator_cudagraph_pool.py .

# TEMPORARY PATCH: local-inference-lab/vllm commit ad848fc41 added a dynamic
# DeepSeek V4 C128A top-k width but omitted the alignment constant import.
# Keep this B12X-only and source-aware so it skips refs where the bug is absent
# or already fixed. Remove after the oldest supported B12X ref contains a fix.
RUN VLLM_PATCH_B12X_C128A_ALIGNMENT="${VLLM_PATCH_B12X_C128A_ALIGNMENT}" \
    python3 /tmp/vllm-patches/patch_vllm_b12x_c128a_topk_alignment.py .

RUN python3 /tmp/vllm-patches/patch_vllm_flashinfer_b12x_swigluoai.py .

# TEMPORARY PATCH: vLLM PR #49408 / commit d6dbdb9 misplaced the XPU-only
# return in topk_hash_softplus_sqrt, making the CUDA/ROCm kernel call dead code.
# Remove after upstream fix PR #49452 is merged and present in the oldest
# supported VLLM_REF. Inspect source shape rather than commit ancestry so this
# also handles rebases, cherry-picks, and builds that already include the fix.
RUN python3 /tmp/vllm-patches/patch_vllm_topk_softplus_sqrt_control_flow.py .

# CUDA 13 vLLM builds normally collapse requested subarchitectures to generic
# family entries: 10.3a becomes 10.0 and 12.1a becomes 12.0. Add 10.3 and 12.1
# to the supported set so CMake preserves the selected target and its a/f
# suffix. Keep this opt-in so the standard upstream build retains its own
# architecture policy.
RUN VLLM_PRESERVE_SM12X_TARGET="${VLLM_PRESERVE_SM12X_TARGET}" \
    python3 /tmp/vllm-patches/patch_vllm_preserve_sm12x_target.py .

# TEMPORARY PATCH: vLLM PR #47914 added per-KV-group causal metadata by
# treating non-bool causal as Mapping[int, bool]. DiffusionGemma passes a
# per-request torch.Tensor causal mask and crashes on causal.get(...). Keep this
# until upstream build_attn_metadata accepts Tensor causal again.
RUN python3 /tmp/vllm-patches/patch_vllm_diffusion_tensor_causal.py .

# TEMPORARY PATCH: vLLM PR #43957 added a generic embedding-width guard for
# EAGLE3, but Gemma4 MTP intentionally replaces its draft embedding with the
# target backbone embedding before pre_projection. Without sharing, Gemma4 MTP
# concatenates 1024-wide draft embeddings with 2816-wide backbone hidden states
# and crashes in a 5632-wide pre_projection. Keep the guard scoped to EAGLE-style
# draft models until upstream fixes https://github.com/vllm-project/vllm/issues/47794.
RUN python3 /tmp/vllm-patches/patch_vllm_gemma4_mtp_embedding_share.py .

# TEMPORARY PATCH (source build only): vLLM PR #43008 selects cooperative_topk
# for all SM90+ devices. On DGX Spark / SM12.x this fails at launch with
# "cooperative_topk launch failed: invalid argument". Keep the cooperative
# path on SM90 and let newer architectures use the existing persistent_topk fallback.
RUN python3 /tmp/vllm-patches/patch_vllm_sm120_cooperative_topk.py .

# TEMPORARY PATCH: vLLM PR #43409 started passing AutoGPTQ MoE qzeros
# through even for symmetric GPTQ. On CUDA Marlin MoE this can select the
# wrong zero-point kernel path and crash Qwen3-Coder-Next AutoRound during
# startup. Apply only when the vulnerable upstream pattern is present.
RUN python3 /tmp/vllm-patches/patch_vllm_autogptq_symmetric_moe_qzeros.py .

# # TEMPORARY PATCH for broken FP8 kernels - https://github.com/vllm-project/vllm/pull/35568
# RUN curl -fsL https://patch-diff.githubusercontent.com/raw/vllm-project/vllm/pull/35568.diff -o pr35568.diff \
#     && if git apply --reverse --check pr35568.diff 2>/dev/null; then \
#          echo "PR 35568 already applied, skipping."; \
#        else \
#          echo "Applying PR 35568..."; \
#          git apply -v --exclude="tests/*" pr35568.diff; \
#        fi \
#     && rm pr35568.diff

# TEMPORARY PATCH: revert vLLM PR #41524 / commit c51df430,
# which disables FlashInfer autotune and regresses DGX Spark throughput.
# RUN set -eux; \
#     patch_commit="c51df43005726a09c6eb7348e8c1b00501c70a8e"; \
#     target="vllm/config/vllm.py"; \
#     marker="https://github.com/flashinfer-ai/flashinfer/issues/3197"; \
#     if grep -q "$marker" "$target"; then \
#         echo "PR #41524 regression found; reverting ${patch_commit}"; \
#         if ! git revert --no-commit "$patch_commit"; then \
#             git revert --abort 2>/dev/null || true; \
#             echo "ERROR: PR #41524 appears present but could not be reverted"; \
#             exit 1; \
#         fi; \
#         if grep -q "$marker" "$target"; then \
#             echo "ERROR: revert completed but PR #41524 marker is still present"; \
#             exit 1; \
#         fi; \
#     else \
#         echo "PR #41524 regression marker not present; skipping revert"; \
#     fi

# TEMPORARY PATCH: disable the MiniMax QK RMSNorm CUDA IPC fusion from vLLM
# PR #43410. A full git revert now conflicts with current upstream, and the
# runtime failure happens while allocating the Lamport workspace.
RUN python3 /tmp/vllm-patches/patch_vllm_disable_minimax_qk_rmsnorm_ipc.py .

# TEMPORARY PATCH: vLLM PR #43362 made RoutedExperts scalarize all
# _load_single_value() inputs. That is correct for scalar input scales, but
# compressed-tensors MoE checkpoints also load 2-element weight_shape metadata
# through this path. Preserve vector metadata when the destination slot matches.
RUN python3 /tmp/vllm-patches/patch_vllm_routed_experts_weight_shape.py .

# DGX Spark UMA cleanup for regular and B12X builds: release temporary CUDA
# reservations and unused glibc CPU heap pages before measuring the KV budget.
RUN python3 /tmp/vllm-patches/patch_vllm_spark_kv_cache_cleanup.py .

# Return unused glibc CPU heap pages after startup GC in API servers and
# workers. Keep this in the source build so exported wheels include it too.
RUN python3 /tmp/vllm-patches/patch_vllm_startup_heap_trim.py .

# TEMPORARY PATCH: local-inference-lab/vllm 3d5f2b04 exports temporary MoE
# tuning tensors as PreparedCall.owners, which b12x retains in serving plans.
# Keep the trial lifetime in call closures so KV profiling can reclaim them.
RUN python3 /tmp/vllm-patches/patch_vllm_b12x_moe_tuning_memory.py .

# B12X no longer bounds autotuning batches by resident bytes. Large vision
# candidates can each allocate GiB; retain one challenger plus the incumbent
# so image/video preparation fits Spark without disabling autotuning.
RUN python3 /tmp/vllm-patches/patch_vllm_b12x_tuning_batch.py .

# FlashInfer split B12X intrinsics into a package without re-exporting its
# scale-swizzle helper. Fix the shared NVFP4/MXFP4 accessor in exported wheels;
# retain support for custom FlashInfer refs with the original module layout.
RUN python3 /tmp/vllm-patches/patch_vllm_b12x_scale_swizzle.py .

# WSL guest RAM does not describe CUDA's allocation budget on UMA devices.
# Keep the fix in exported wheels as well as the runner below.
RUN python3 /tmp/vllm-patches/patch_vllm_wsl_cuda_uma.py .

# vLLM #68566 capped FE solely for FlashInfer's unpacking bug, fixed above.
# Correct exported wheel metadata too, without pinning either source project.
RUN python3 /tmp/vllm-patches/patch_vllm_cudnn_frontend.py vllm .

# Prepare build requirements. Upstream moved the Torch helper under tools/;
# keep supporting older refs and forks with the root-level helper.
# Lift the stale setuptools cap only in runtime wheel metadata. Keep the
# upstream build toolchain in requirements/build/cuda.txt unchanged.
RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    python3 /tmp/vllm-patches/pin_cutlass_dsl.py \
        "$CUTLASS_DSL_VERSION" --expected-count 1 requirements/cuda.txt && \
    if [ -f tools/use_existing_torch.py ]; then \
        python3 tools/use_existing_torch.py; \
    elif [ -f use_existing_torch.py ]; then \
        python3 use_existing_torch.py; \
    else \
        echo "ERROR: vLLM source is missing tools/use_existing_torch.py and use_existing_torch.py; cannot preserve the installed PyTorch." >&2; \
        exit 1; \
    fi && \
    sed -i "/flashinfer/d" requirements/cuda.txt && \
    sed -Ei "s/^setuptools>=(77\.0\.3|78\.1\.1),<81\.0\.0; python_version > '3\.11'.*$/setuptools>=84.1.0; python_version > '3.11'/" requirements/common.txt && \
    sed -i '/^triton\b/d' requirements/test/cuda.txt && \
    sed -i '/^fastsafetensors\b/d' requirements/test/cuda.txt && \
    uv pip install -r requirements/build/cuda.txt "setuptools-rust>=1.9.0"

# Apply Patches
# TEMPORARY PATCH for fastsafetensors loading in cluster setup - tracking https://github.com/vllm-project/vllm/issues/34180
# COPY fastsafetensors.patch .
# RUN if patch -p1 --dry-run --reverse < fastsafetensors.patch &>/dev/null; then \
#         echo "PR #34180 is already applied"; \
#     else \
#         patch -p1 < fastsafetensors.patch; \
#     fi
# TEMPORARY PATCH for broken vLLM build (unguarded Hopper code) - reverting PR #34758 and #34302
# RUN curl -L https://patch-diff.githubusercontent.com/raw/vllm-project/vllm/pull/34758.diff | patch -p1 -R || echo "Cannot revert PR #34758, skipping"
# RUN curl -L https://patch-diff.githubusercontent.com/raw/vllm-project/vllm/pull/34302.diff | patch -p1 -R || echo "Cannot revert PR #34302, skipping"

# Resolve after PRs and source patches: stable-ABI vLLM requires its declared
# DeepGEMM fork/pin; older refs retain the SM121 regression workaround.
# Check its build-time Torch header requirement before starting compilation.
COPY docker/prepare_deepgemm.py /tmp/prepare_deepgemm.py
RUN --mount=type=cache,id=repo-cache,target=/repo-cache,sharing=locked \
    python3 /tmp/prepare_deepgemm.py . /repo-cache "$DEEPGEMM_SRC_DIR" \
        --repo "$DEEPGEMM_REPO" --ref "$DEEPGEMM_REF" --torch-version "$TORCH_VERSION"

# Final Compilation
RUN --mount=type=cache,id=ccache,target=/root/.ccache \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    --mount=type=cache,id=cargo-registry,target=/opt/cargo/registry \
    --mount=type=cache,id=cargo-git,target=/opt/cargo/git \
    --mount=type=cache,id=vllm-rust-target,target=/workspace/vllm/vllm/target \
    VLLM_REQUIRE_RUST_FRONTEND=1 CARGO_BUILD_JOBS=${MAX_JOBS} \
    uv build --no-build-isolation --wheel . --out-dir=/workspace/wheels -v

# Keep this optional example with the selected source build for the runner.
# The .vllm- prefix also ties it to wheel-download backup and replacement.
RUN if [ -f examples/features/structured_diffusion/structured_server.py ]; then \
        cp examples/features/structured_diffusion/structured_server.py \
            /workspace/wheels/.vllm-structured-server.py; \
    fi

# Dump git refs in the wheels dir.
RUN \
    git rev-parse HEAD > /workspace/wheels/.vllm-commit && \
    git -C "$DEEPGEMM_SRC_DIR" rev-parse HEAD > /workspace/wheels/.deepgemm-commit && \
    printf '%s\n' "$TORCH_CUDA_ARCH_LIST" > /workspace/wheels/.vllm-arch && \
    if [ -f /workspace/.dsv41-exl3-commit ]; then \
        cp /workspace/.dsv41-exl3-commit /workspace/wheels/.dsv41-exl3-commit; \
    fi

# =========================================================
# STAGE 5: vLLM Wheel Export
# =========================================================
FROM scratch AS vllm-export
COPY --from=vllm-builder /workspace/wheels /

# OpenCV 5.1.0.95 still bundles FFmpeg 9.0.2. Build the same shared-library
# ABI with private SONAMEs so it can coexist with PyNvVideoCodec's FFmpeg.
FROM ${CUDA_IMAGE} AS opencv-ffmpeg
ARG BUILD_JOBS
WORKDIR /tmp/ffmpeg
RUN apt-get -o Acquire::Retries=3 -o APT::Update::Error-Mode=any update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential curl ca-certificates pkg-config xz-utils libvpx-dev libdav1d-dev libssl-dev zlib1g-dev && \
    curl -fsSL --retry 3 https://ffmpeg.org/releases/ffmpeg-9.1.tar.xz -o ffmpeg.tar.xz && \
    echo '1a4d394ae63d190a526cd052eb4415c156b5c5e2df37efab41a7de0b8fde2433  ffmpeg.tar.xz' | sha256sum -c - && \
    tar -xf ffmpeg.tar.xz --strip-components=1 && \
    ./configure --prefix=/opt/opencv-ffmpeg --build-suffix=-opencv --enable-rpath \
        --enable-shared --disable-static --enable-pic --disable-doc --disable-programs \
        --disable-avfilter --disable-avdevice --disable-debug --disable-autodetect \
        --enable-zlib --enable-openssl --enable-libvpx --enable-libdav1d && \
    make -j "${BUILD_JOBS}" && make install-libs && \
    cp COPYING.LGPLv2.1 /opt/opencv-ffmpeg/

# =========================================================
# STAGE 6: Runner (Installs wheels from selected named contexts)
# =========================================================
FROM ${CUDA_IMAGE} AS runner

ARG TORCH_VERSION
ARG TORCHVISION_VERSION
ARG TORCHAUDIO_VERSION
ARG CUTLASS_DSL_VERSION

# Transferring build settings from build image because of ptxas/jit compilation during vLLM startup
# Build parallemism
ARG BUILD_JOBS
ENV MAX_JOBS=${BUILD_JOBS}
ENV CMAKE_BUILD_PARALLEL_LEVEL=${BUILD_JOBS}
ENV NINJAFLAGS="-j${BUILD_JOBS}"
ENV MAKEFLAGS="-j${BUILD_JOBS}"
# For compatibility with DeepGEMM changes
ENV DG_JIT_USE_NVRTC=0
ENV USE_CUDNN=1

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_BREAK_SYSTEM_PACKAGES=1
ENV VLLM_BASE_DIR=/workspace/vllm

# Set pip cache directory
ENV PIP_CACHE_DIR=/root/.cache/pip
ENV UV_CACHE_DIR=/root/.cache/uv
ENV UV_SYSTEM_PYTHON=1
ENV UV_BREAK_SYSTEM_PACKAGES=1
ENV UV_LINK_MODE=copy

# Mount additional packages from base builder image
# Install runtime dependencies
# DeepJIT dynamically loads libdw.so.1 for source locations in C++ stack traces.
RUN --mount=type=bind,from=base,source=/workspace/vllm/nccl/build/pkg/deb,target=/workspace/nccl-pkg \
    --mount=type=bind,from=base,source=/usr/local/bin/uv,target=/tmp/uv \
    apt-get -o Acquire::Retries=3 -o APT::Update::Error-Mode=any update && \
    apt-get install -y --no-install-recommends \
    python3 python3-dev vim curl git wget \
    libcudnn9-cuda-13 \
    libibverbs1 libibverbs-dev rdma-core \
    libxcb1 earlyoom liburing-dev pkg-config libdw1t64 libvpx9 libdav1d7 \
    && cd /workspace/nccl-pkg && apt install -y --no-install-recommends --allow-downgrades --allow-change-held-packages ./*.deb \
    && rm -rf /var/lib/apt/lists/* \
    && /tmp/uv pip install uv 'pip>=26.3.1' 'wheel>=0.48.0' 'setuptools>=84.1.0'

# Set final working directory
WORKDIR $VLLM_BASE_DIR

# Download Tiktoken files
RUN mkdir -p tiktoken_encodings && \
    wget -O tiktoken_encodings/o200k_base.tiktoken "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken" && \
    wget -O tiktoken_encodings/cl100k_base.tiktoken "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"

ARG PRE_TRANSFORMERS=0

# Install deps
RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
     TORCHVISION_SPEC="torchvision" && \
     TORCHAUDIO_SPEC="torchaudio" && \
     if [ -n "$TORCHVISION_VERSION" ]; then TORCHVISION_SPEC="torchvision==$TORCHVISION_VERSION"; fi && \
     if [ "$TORCHAUDIO_VERSION" = "none" ]; then \
         TORCHAUDIO_SPEC=""; \
     elif [ -n "$TORCHAUDIO_VERSION" ]; then \
         TORCHAUDIO_SPEC="torchaudio==$TORCHAUDIO_VERSION"; \
     fi && \
     set -- "torch==$TORCH_VERSION" "$TORCHVISION_SPEC" && \
     if [ -n "$TORCHAUDIO_SPEC" ]; then set -- "$@" "$TORCHAUDIO_SPEC"; fi && \
     uv pip install "$@" triton --index-url https://download.pytorch.org/whl/cu130 && \
     uv pip install nvidia-nvshmem-cu13 \
        "nvidia-cutlass-dsl[cu13]==$CUTLASS_DSL_VERSION" \
        "apache-tvm-ffi==0.1.12"

# Install the selected FlashInfer and vLLM profiles from independent
# named contexts (bind-mounted without adding the wheel files to an image layer).
# PRE_TRANSFORMERS=1 is retained for manual legacy builds; build-and-copy.sh no longer sets it for --tf5.
# FastAPI 0.137.0 adds _IncludedRouter entries that currently break
# prometheus-fastapi-instrumentator route name lookup.
# Keep the runner on the same CUTLASS DSL as the build stages, including
# when installing prebuilt wheels that declare an older version.
RUN --mount=type=bind,from=flashinfer_wheels,target=/workspace/flashinfer-wheels \
    --mount=type=bind,from=vllm_wheels,target=/workspace/vllm-wheels \
    --mount=type=bind,from=opencv-ffmpeg,source=/opt/opencv-ffmpeg,target=/tmp/opencv-ffmpeg \
    --mount=type=bind,source=docker/update_opencv_ffmpeg.py,target=/tmp/update_opencv_ffmpeg.py \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    PINNED_TORCH=$(python3 -c "import torch; print(torch.__version__)") && \
    PINNED_TORCHVISION=$(python3 -c "import importlib.metadata as m; print(m.version('torchvision'))") && \
    PINNED_TORCHAUDIO=$(python3 -c "import importlib.metadata as m; print(m.version('torchaudio'))" 2>/dev/null || true) && \
    echo "torch==${PINNED_TORCH}" > /tmp/wheel-override.txt && \
    echo "torchvision==${PINNED_TORCHVISION}" >> /tmp/wheel-override.txt && \
    if [ -n "$PINNED_TORCHAUDIO" ]; then echo "torchaudio==${PINNED_TORCHAUDIO}" >> /tmp/wheel-override.txt; fi && \
    echo "nvidia-cutlass-dsl[cu13]==${CUTLASS_DSL_VERSION}" >> /tmp/wheel-override.txt && \
    echo "setuptools>=84.1.0" >> /tmp/wheel-override.txt && \
    echo "fastapi[standard]>=0.115.0,<0.137.0" >> /tmp/wheel-override.txt && \
    if [ "$PRE_TRANSFORMERS" = "1" ]; then \
        echo "transformers>=5.0.0" >> /tmp/wheel-override.txt; \
    fi && \
    uv pip install /workspace/flashinfer-wheels/*.whl /workspace/vllm-wheels/*.whl \
        'opencv-python-headless>=5.1.0.95' --override /tmp/wheel-override.txt && \
    python3 /tmp/update_opencv_ffmpeg.py

# Older source refs and downloaded wheel sets may not include this example.
RUN --mount=type=bind,from=vllm_wheels,target=/workspace/vllm-wheels \
    if [ -f /workspace/vllm-wheels/.vllm-structured-server.py ]; then \
        install -m 644 /workspace/vllm-wheels/.vllm-structured-server.py \
            "$VLLM_BASE_DIR/structured_server.py"; \
    fi

# Setup environment for runtime
ARG TORCH_CUDA_ARCH_LIST="12.1a"
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}
# FlashInfer selects its installed provider from the GPUs visible to the server.
# The build-stage architecture list also includes GPUs on other runners.
ENV TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
ENV TIKTOKEN_ENCODINGS_BASE=$VLLM_BASE_DIR/tiktoken_encodings
ENV PATH=$VLLM_BASE_DIR:$PATH
# Enable vLLM's WSL2 pinned-memory path; override with -e VLLM_WSL2_ENABLE_PIN_MEMORY=0.
ENV VLLM_WSL2_ENABLE_PIN_MEMORY=1
# Limit InstantTensor's in-flight I/O to reduce GPU and pinned host buffer usage.
# Override per launch with -e INSTANTTENSOR_IO_DEPTH=<depth>.
ENV INSTANTTENSOR_IO_DEPTH=16
# TODO: Make the B12X autotuning default architecture dependent.
# ENV B12X_AUTOTUNE=0


# Final extra deps
# Pin torch and CUTLASS DSL via --override so transitive dependencies cannot
# trigger an upgrade/downgrade or swap CUDA-built torch for PyPI's CPU wheel.
# The Python runner has no JVM. Omit Ray's bundled Java worker and its JARs.
RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    PINNED_TORCH=$(python3 -c "import torch; print(torch.__version__)") && \
    PINNED_TORCHVISION=$(python3 -c "import importlib.metadata as m; print(m.version('torchvision'))") && \
    PINNED_TORCHAUDIO=$(python3 -c "import importlib.metadata as m; print(m.version('torchaudio'))" 2>/dev/null || true) && \
    echo "torch==${PINNED_TORCH}" > /tmp/torch-override.txt && \
    echo "torchvision==${PINNED_TORCHVISION}" >> /tmp/torch-override.txt && \
    if [ -n "$PINNED_TORCHAUDIO" ]; then echo "torchaudio==${PINNED_TORCHAUDIO}" >> /tmp/torch-override.txt; fi && \
    echo "nvidia-cutlass-dsl[cu13]==${CUTLASS_DSL_VERSION}" >> /tmp/torch-override.txt && \
    echo "fastapi[standard]>=0.115.0,<0.137.0" >> /tmp/torch-override.txt && \
    uv pip install ray[default] fastsafetensors instanttensor \
        --override /tmp/torch-override.txt && \
    rm -rf /usr/local/lib/python3.12/dist-packages/ray/jars

# B12X is supplied by FlashInfer, including its CuTe cache-integrity fix.

# Cached or downloaded wheels can predate the CUDA-on-WSL reporting fix.
# This also accepts wheels that already contain the source-stage patch.
COPY docker/patch_vllm_wsl_cuda_uma.py /tmp/vllm-patches/patch_vllm_wsl_cuda_uma.py
RUN python3 /tmp/vllm-patches/patch_vllm_wsl_cuda_uma.py --installed

# Preserve InstantTensor's native resource budgeting and exclude CUDA-on-WSL
# from its UMA path. Apply after all installs for regular, B12X, and wheel runners.
COPY docker/patch_instanttensor_vllm_memory.py /tmp/instanttensor-patches/patch_instanttensor_vllm_memory.py
RUN python3 /tmp/instanttensor-patches/patch_instanttensor_vllm_memory.py --installed

# Enumerate Torch schema arguments once per fill_defaults call. Apply after all
# package installs so regular, B12X, and precompiled-wheel runners retain the fix.
COPY docker/patch_torch_schema_enumeration.py /tmp/torch-patches/patch_torch_schema_enumeration.py
RUN python3 /tmp/torch-patches/patch_torch_schema_enumeration.py --installed

# Fix NCCL
RUN rm /usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2 && \
    ln -s /usr/lib/aarch64-linux-gnu/libnccl.so.2 /usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2
    
# --- DeepSeek-V4.1-Flash EXL3 components (pinned vLLM tree only) ----------
# Mirrors the published sybil-solutions deepseek-v4.1-flash-exl3-spark image
# (ExLlamaV3 + vllm_exl3_moe plugin) and adds the avifenesh/drinkme 1214
# layer vendored in mods/deepseek-v4.1-flash-1214-spark. The block runs only
# when the wheel set carries the builder's .dsv41-exl3-commit marker for the
# pinned tree (written before the series' patch commits move HEAD); every
# other build skips it. See docker/patches/dsv41-exl3/README.md for
# provenance and the manifest exclusion rules. Keep in sync with the builder
# stage's gate and recipes/deepseek-v4.1-flash-1214.yaml.
ARG DSV41_EXL3_VLLM_PIN=6e517b15c1833cf72a7f557ee32524d98682e617
COPY docker/patches/dsv41-exl3/manifest-exclusions.txt /opt/dsv41-1214/manifest-exclusions.txt
COPY mods/deepseek-v4.1-flash-1214-spark/before.sha256 mods/deepseek-v4.1-flash-1214-spark/after.sha256 /opt/dsv41-1214/
COPY mods/deepseek-v4.1-flash-1214-spark/patches/ /opt/dsv41-1214/patches/
COPY mods/deepseek-v4.1-flash-1214-spark/kernels/ /opt/dsv41-1214/kernels-src/
COPY mods/deepseek-v4.1-flash-1214-spark/encoder/ /opt/dsv41-1214/encoder/
COPY mods/deepseek-v4.1-flash-1214-spark/prebuild_image.py /opt/dsv41-1214/prebuild_image.py
RUN --mount=type=bind,from=vllm_wheels,target=/workspace/vllm-wheels \
    if [ -f /workspace/vllm-wheels/.dsv41-exl3-commit ] && \
       [ "$(cat /workspace/vllm-wheels/.dsv41-exl3-commit)" = "$DSV41_EXL3_VLLM_PIN" ]; then set -eu; \
    SITE=$(python3 -c "import vllm, os; print(os.path.dirname(os.path.dirname(vllm.__file__)))"); \
    \
    # ExLlamaV3 v1.6.0 (MIT) with the EXL3 trellis extension for GB10.
    git clone https://github.com/turboderp-org/exllamav3.git /tmp/exllamav3; \
    git -C /tmp/exllamav3 checkout 151539c77abc7ab7425d30da7a4e8e3c5c154e7b; \
    python3 -m pip install --no-build-isolation --no-deps /tmp/exllamav3; \
    missing=$(python3 -c "import importlib.util as u; print(' '.join(m for m in ('marisa_trie', 'llguidance', 'pydantic', 'rich', 'yaml') if u.find_spec(m) is None))"); \
    if [ -n "$missing" ]; then python3 -m pip install $(echo $missing | sed 's/yaml/pyyaml/; s/marisa_trie/marisa-trie/'); fi; \
    python3 -c "import exllamav3, exllamav3_ext; assert hasattr(exllamav3_ext, 'exl3_moe'); print('exllamav3 ok')"; \
    rm -rf /tmp/exllamav3; \
    \
    # sudoingX recipe archive (Apache-2.0, includes TensorFold code): the
    # vllm_exl3_moe plugin and the sm_121 FlashInfer sparse-MLA decode table.
    git clone https://github.com/sudoingX/dgx-spark-deepseek-v41.git /tmp/dsv41-recipe; \
    git -C /tmp/dsv41-recipe checkout cc59c3609e8e671418f39eb92aa16b0e4f770b77; \
    cp -r /tmp/dsv41-recipe/patches/exl3_moe /tmp/plugin; \
    cd /tmp/plugin; \
    python3 -m pip wheel --no-deps --no-build-isolation -w /tmp/plugin-wheel . >/dev/null; \
    python3 -m pip install --no-deps /tmp/plugin-wheel/vllm_exl3_moe-*.whl; \
    python3 -c "import importlib.metadata as m; eps = [e.name for e in m.entry_points(group='vllm.general_plugins')]; assert 'exl3_moe' in eps, eps; print('plugin entry point ok', eps)"; \
    mkdir -p /opt/fi_dec16; \
    cp /tmp/dsv41-recipe/data/flashinfer/sparse_mla_sm120_cpb.gb10_dec16.json /opt/fi_dec16/sparse_mla_sm120_cpb.json; \
    mkdir -p /opt/dsv41-1214/data; \
    cp /tmp/dsv41-recipe/data/dspark/markov_top_tokens.json /opt/dsv41-1214/data/; \
    cd /; \
    rm -rf /tmp/plugin /tmp/plugin-wheel /tmp/dsv41-recipe; \
    \
    # drinkme 1214 layer (Apache-2.0), vendored in the mod directory. The
    # sha256 manifests describe the published Sybil tree; the regular lane's
    # own builder patches legitimately change three of its files (listed in
    # manifest-exclusions.txt), so those are excluded from the check and stay
    # fail-closed through GNU patch's own context matching.
    grep -v '^#' /opt/dsv41-1214/manifest-exclusions.txt > /tmp/manifest-exclusions.patterns; \
    grep -v -F -f /tmp/manifest-exclusions.patterns /opt/dsv41-1214/before.sha256 > /tmp/before.filtered.sha256; \
    cd "$SITE" && sha256sum --quiet -c /tmp/before.filtered.sha256; \
    cd /; \
    for p in /opt/dsv41-1214/patches/*.patch; do \
        patch --quiet --batch --forward --fuzz=0 -p1 -d "$SITE" < "$p"; \
    done; \
    grep -v -F -f /tmp/manifest-exclusions.patterns /opt/dsv41-1214/after.sha256 > /tmp/after.filtered.sha256; \
    cd "$SITE" && sha256sum --quiet -c /tmp/after.filtered.sha256; \
    cd /; \
    touch -d @1767225600 \
        "$SITE/vllm_exl3_moe/csrc/exl3_mrow.cu" \
        "$SITE/vllm_exl3_moe/csrc/exl3_rdma.cu" \
        "$SITE/vllm_exl3_moe/csrc/exl3_smoe.cu"; \
    cp /opt/dsv41-1214/kernels-src/spark_dense.py \
       /opt/dsv41-1214/kernels-src/spark_pfx.py \
       /opt/dsv41-1214/kernels-src/spark_sign_views.py "$SITE/"; \
    mkdir -p /opt/dsv41-1214-spark/kernels; \
    cp -R /opt/dsv41-1214/kernels-src/spark_pfx \
       /opt/dsv41-1214/kernels-src/spark_signs /opt/dsv41-1214-spark/kernels/; \
    cd /opt/dsv41-1214/encoder && sha256sum --quiet -c encoder.sha256; \
    cp /opt/dsv41-1214/encoder/encoding.py "$SITE/vllm/tokenizers/deepseek_v41_encoding.py"; \
    patch --quiet --batch --forward --fuzz=0 -p1 -d "$SITE" < /opt/dsv41-1214/encoder/sanitize-image-placeholder.patch; \
    cd /; \
    rm -f /tmp/manifest-exclusions.patterns /tmp/before.filtered.sha256 /tmp/after.filtered.sha256; \
    \
    # Precompile the JIT extensions into the image-baked cache (no GPU needed;
    # the runtime check_scratch verification stays with the drinkme flow).
    SPARK_SIGN_SOURCE_DIR=/opt/dsv41-1214-spark/kernels/spark_signs \
    SPARK_PFX_SOURCE=/opt/dsv41-1214-spark/kernels/spark_pfx \
    python3 /opt/dsv41-1214/prebuild_image.py; \
    fi

# Build metadata (generated by build-and-copy.sh)
COPY build-metadata.yaml /workspace/build-metadata.yaml

# The metadata includes this build's timestamp. Refresh the runner even when
# the CUDA image and all wheel layers are cached. Keep the locally built NCCL.
RUN apt-get -o Acquire::Retries=3 -o APT::Update::Error-Mode=any update && \
    apt-mark hold libnccl2 libnccl-dev && \
    apt-get -o Acquire::Retries=3 -o APT::Get::Always-Include-Phased-Updates=true \
        --with-new-pkgs --no-install-recommends -y upgrade && \
    apt-mark unhold libnccl2 libnccl-dev && \
    apt-get check && rm -rf /var/lib/apt/lists/*
