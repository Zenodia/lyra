#!/usr/bin/env bash
# docker-run.sh — Run a command (or an interactive shell) inside the Lyra-2
# container with GPU access and the repository mounted.
#
# Usage:
#   ./docker-run.sh                          # interactive bash shell
#   ./docker-run.sh python my_script.py      # run a specific command
#   ./docker-run.sh --gradio                 # launch Gradio UI on port 7860
#
# The host directory /home/ubuntu/lyra is mounted to /workspace/lyra so model
# checkpoints and outputs written inside the container are immediately visible
# on the host.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_NAME="lyra2:latest"
CONTAINER_NAME="lyra2_run"

# Default command: interactive bash
CMD=("bash")

# Parse convenience flags
if [[ "${1:-}" == "--gradio" ]]; then
    shift
    CMD=(python /workspace/lyra/app/app.py "$@")
elif [[ $# -gt 0 ]]; then
    CMD=("$@")
fi

echo "==> Starting container from ${IMAGE_NAME}"
echo "    GPU           : all available"
echo "    Mount         : ${SCRIPT_DIR} -> /workspace/lyra"
echo "    Command       : ${CMD[*]}"
echo ""

docker run \
    --rm \
    --interactive \
    --tty \
    --name "${CONTAINER_NAME}" \
    --gpus all \
    --runtime nvidia \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e NVIDIA_VISIBLE_DEVICES=all \
    -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    -v "${SCRIPT_DIR}:/workspace/lyra" \
    -p 7860:7860 \
    -p 7861:7861 \
    -w /workspace/lyra/Lyra-2 \
    "${IMAGE_NAME}" \
    "${CMD[@]}"
