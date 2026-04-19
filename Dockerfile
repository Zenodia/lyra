# Lyra-2 Docker Image
# Base: NGC PyTorch 25.04 — PyTorch, CUDA 12.8, flash-attn, transformer_engine all pre-installed
# Target GPU: A100 80GB (sm_80)

FROM nvcr.io/nvidia/pytorch:25.04-py3

ENV DEBIAN_FRONTEND=noninteractive
# Clear NGC pip constraint file — it can block package upgrades (e.g. scipy)
ENV PIP_CONSTRAINT=""

# ── Extra system packages ──────────────────────────────────────────────────────
# PyTorch, CUDA 12.8, cuDNN, flash-attn, transformer_engine are all pre-installed
# in the NGC base image. We only need additional system libs for Lyra-2.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        ffmpeg \
        libglib2.0-0 \
        libsm6 \
        libxrender1 \
        libxext6 \
        libeigen3-dev \
        libopenexr-dev \
        openexr \
        git \
        wget \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ── Build env ──────────────────────────────────────────────────────────────────
ENV CUDA_HOME=/usr/local/cuda
ENV TORCH_CUDA_ARCH_LIST="8.0"
# NGC 25.04 uses Python 3.12
ENV SITE=/usr/local/lib/python3.12/dist-packages

# ── Python requirements ────────────────────────────────────────────────────────
# NGC 25.04 PyTorch is compiled against numpy 1.26.4 (C ABI); keep numpy 1.x.
# Only upgrade scipy to match Lyra-2's exact pin.
RUN pip install --no-cache-dir "scipy==1.15.3"

COPY Lyra-2/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --no-deps -r /tmp/requirements.txt

# ── MoGe ──────────────────────────────────────────────────────────────────────
RUN pip install --no-cache-dir "git+https://github.com/microsoft/MoGe.git"

# ── Gradio + HF hub for the UI ─────────────────────────────────────────────────
RUN pip install --no-cache-dir "gradio>=4.0" huggingface_hub

# ── Copy Lyra-2 source ────────────────────────────────────────────────────────
WORKDIR /workspace/lyra
COPY Lyra-2 /workspace/lyra/Lyra-2
WORKDIR /workspace/lyra/Lyra-2

# Clone submodules if not present in build context
RUN if [ ! -f lyra_2/_src/inference/vipe/setup.py ] && \
       [ ! -f lyra_2/_src/inference/vipe/pyproject.toml ]; then \
        git clone https://github.com/nv-tlabs/vipe.git \
            lyra_2/_src/inference/vipe; \
    fi && \
    if [ ! -f lyra_2/_src/inference/depth_anything_3/setup.py ] && \
       [ ! -f lyra_2/_src/inference/depth_anything_3/pyproject.toml ]; then \
        git clone https://github.com/frankshen07/Depth-Anything-3.git \
            lyra_2/_src/inference/depth_anything_3; \
    fi

# ── Vendored CUDA extensions ──────────────────────────────────────────────────
# Install as regular (non-editable) packages so compiled .so files land in
# site-packages rather than the source tree, which is volume-mounted at runtime.
RUN USE_SYSTEM_EIGEN=1 pip install --no-cache-dir --no-build-isolation \
        'lyra_2/_src/inference/vipe'

# trove_classifiers is required by hatchling (depth_anything_3's build backend)
RUN pip install --no-cache-dir trove_classifiers

RUN pip install --no-cache-dir --no-build-isolation \
        'lyra_2/_src/inference/depth_anything_3[gs]'

# ── Entrypoint ─────────────────────────────────────────────────────────────────
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

ENV PYTHONPATH=/workspace/lyra/Lyra-2
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKDIR /workspace/lyra/Lyra-2
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["python3", "-c", \
     "import torch, flash_attn, transformer_engine.pytorch, vipe_ext, depth_anything_3.api, moge.model.v1; \
      print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available()); \
      print('Lyra-2 environment ready.')"]
