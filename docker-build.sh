#!/usr/bin/env bash
# docker-build.sh — Build the Lyra-2 Docker image.
#
# Usage:
#   ./docker-build.sh [--no-cache] [extra docker build args...]
#
# The build context is the repository root (/home/ubuntu/lyra or wherever this
# script lives), so COPY Lyra-2/... in the Dockerfile resolves correctly.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_NAME="lyra2"
IMAGE_TAG="latest"

echo "==> Building ${IMAGE_NAME}:${IMAGE_TAG}"
echo "    Build context : ${SCRIPT_DIR}"
echo "    Dockerfile    : ${SCRIPT_DIR}/Dockerfile"
echo ""

docker build \
    --progress=plain \
    -t "${IMAGE_NAME}:${IMAGE_TAG}" \
    -f "${SCRIPT_DIR}/Dockerfile" \
    "$@" \
    "${SCRIPT_DIR}"

echo ""
echo "==> Build complete: ${IMAGE_NAME}:${IMAGE_TAG}"
