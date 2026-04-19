#!/bin/bash
# Start the Lyra-2 Gradio app inside the Docker container.
# Lyra-2 is expected at /workspace/lyra/Lyra-2 with PYTHONPATH set accordingly.

set -e

export PYTHONPATH="/workspace/lyra/Lyra-2"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

cd /workspace/lyra/Lyra-2

exec python /workspace/lyra/app/app.py
