#!/bin/bash
# NGC PyTorch base already sets up most paths.
# This ensures site-packages libs are on LD_LIBRARY_PATH at runtime.

set -e

SITE=$(python3 -c "import site; print(site.getsitepackages()[0])" 2>/dev/null || echo "/usr/local/lib/python3.12/dist-packages")

export LD_LIBRARY_PATH="\
/usr/local/cuda/lib64:\
${SITE}/torch/lib:\
${SITE}/nvidia/cuda_runtime/lib:\
${SITE}/nvidia/cudnn/lib\
${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

exec "$@"
