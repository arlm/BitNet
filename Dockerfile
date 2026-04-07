# =============================================================================
# Multi-stage build for BitNet.cpp
#
# Layer order (each stage only rebuilds when its inputs change):
#
#   deps        – OS packages + LLVM toolchain   (rarely changes)
#   python-deps – Python venv + pip packages     (changes with requirements.txt / 3rdparty)
#   builder     – cmake C++ compilation          (changes with source code, NOT with MODEL)
#   model-prep  – HuggingFace download + GGUF   (changes only when MODEL args change)
#   runtime     – minimal final image
#
# To use a different model without recompiling:
#   docker build --build-arg MODEL=<name> --build-arg MODEL_REPO=<org>/<name>-gguf .
# =============================================================================

# ── Stage 1: OS packages + LLVM toolchain ───────────────────────────────────
FROM ubuntu:24.04 AS deps

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    ccache \
    cmake \
    gnupg \
    python3 \
    python3-pip \
    python3-venv \
    software-properties-common \
    wget \
    && rm -rf /var/lib/apt/lists/*

RUN bash -c "$(wget -O - https://apt.llvm.org/llvm.sh)" -- 18
RUN apt-get update && apt-get install -y --no-install-recommends \
    clang-18 \
    lld-18 \
    lldb-18 \
    && ln -sf /usr/bin/clang-18 /usr/bin/clang \
    && ln -sf /usr/bin/clang++-18 /usr/bin/clang++ \
    && rm -rf /var/lib/apt/lists/*

# ── Stage 2: Python virtual environment ─────────────────────────────────────
# Copy only the dependency manifests before the rest of the source tree so
# that this expensive layer is cached until requirements or 3rdparty change.
FROM deps AS python-deps

ENV PIP_NO_CACHE_DIR=1

WORKDIR /app/BitNet

COPY requirements.txt .
COPY 3rdparty/ 3rdparty/

RUN python3 -m venv /opt/bitnet-venv

ENV PATH="/opt/bitnet-venv/bin:${PATH}"

RUN pip install --upgrade pip setuptools wheel
RUN pip install -r requirements.txt
RUN bash -c "$(curl -LsSf https://hf.co/cli/install.sh)" -- 18
RUN pip install 3rdparty/llama.cpp/gguf-py

# ── Stage 3: C++ compilation ─────────────────────────────────────────────────
# This stage is rebuilt only when the source code changes, never when MODEL
# changes.  For the default target (x86_64 + i2_s, BITNET_X86_TL2=OFF) the
# entire content of bitnet-lut-kernels.h is gated on
# `#if defined(GGML_BITNET_X86_TL2)`, so the header only needs to exist – its
# content is irrelevant and the resulting binary is model-agnostic.
FROM python-deps AS builder

WORKDIR /app/BitNet

COPY . .

ENV PATH="/opt/bitnet-venv/bin:${PATH}" \
    CC=/usr/bin/clang-18 \
    CXX=/usr/bin/clang++-18

# Patch the upstream source before compiling to avoid the known constness issue.
RUN sed -i 's/int8_t \* y_col = y + col \* by;/const int8_t * y_col = y + col * by;/' src/ggml-bitnet-mad.cpp

# Create a stub kernel header so the include in ggml-bitnet-lut.cpp resolves.
# All TL2/TL1 content inside the generated header is guarded by the disabled
# compile-time flag, so an empty file is sufficient for i2_s builds.
RUN touch include/bitnet-lut-kernels.h include/kernel_config.ini

RUN --mount=type=cache,target=/root/.ccache \
    cmake -B build \
        -DBITNET_X86_TL2=OFF \
        -DCMAKE_C_COMPILER=clang \
        -DCMAKE_CXX_COMPILER=clang++ \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
    && cmake --build build --config Release

# ── Stage 4: Model download + GGUF quantisation ──────────────────────────────
# Inherits from python-deps (NOT builder) so that changing MODEL only reruns
# this stage; the C++ compilation above stays cached.
FROM builder AS model-prep

WORKDIR /app/BitNet

ARG MODEL=BitNet-b1.58-2B-4T
ARG MODEL_REPO=microsoft/${MODEL}-gguf
ARG MODEL_DIR=models/${MODEL}
ARG QUANT_TYPE=i2_s

ENV PATH="/opt/bitnet-venv/bin:${PATH}"

# Download the GGUF model, convert to f32, then quantise to i2_s.
# This mirrors the prepare_model() logic in setup_env.py.
# --mount=type=cache persists ~/.cache/huggingface on the build host so that
# re-runs (e.g. after a source-code change that busts the builder layer) skip
# re-downloading files whose etag/hash hasn't changed.
RUN --mount=type=cache,target=/root/.cache/huggingface \
    hf download "${MODEL_REPO}" --local-dir "${MODEL_DIR}"
RUN python setup_env.py -md "${MODEL_DIR}" -q "${QUANT_TYPE}"

# ── Stage 5: Runtime ─────────────────────────────────────────────────────────
FROM ubuntu:24.04 AS runtime

ARG MODEL=BitNet-b1.58-2B-4T
LABEL org.opencontainers.image.title="${MODEL}"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    MODEL=${MODEL}

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libgomp1 \
    python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/BitNet

COPY --from=builder /app/BitNet/build ./build
COPY --from=builder /app/BitNet/run_inference.py ./run_inference.py
COPY --from=builder /app/BitNet/run_inference_server.py ./run_inference_server.py

COPY --from=model-prep /app/BitNet/models ./models

EXPOSE 8080

CMD ["sh", "-c", "python3 run_inference_server.py -m models/${MODEL}/ggml-model-i2_s.gguf --host 0.0.0.0 --port 8080"]
