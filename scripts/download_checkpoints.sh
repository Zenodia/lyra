#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# download_checkpoints.sh
#
# Downloads the nvidia/Lyra-2.0 model checkpoints from HuggingFace into:
#   /workspace/lyra/Lyra-2/checkpoints/
#
# Usage:
#   ./scripts/download_checkpoints.sh
#
# Optional environment variables:
#   HF_TOKEN  – HuggingFace user-access token, required for gated repositories.
#               Set with:  export HF_TOKEN=hf_...
#
# Run this script from inside the Docker container.  It does NOT need to be
# run from any particular working directory.

set -euo pipefail

REPO_ID="nvidia/Lyra-2.0"
LOCAL_DIR="/workspace/lyra/Lyra-2"
INCLUDE_PATTERN="checkpoints/*"

echo "[download_checkpoints] =============================================="
echo "[download_checkpoints] Repo   : ${REPO_ID}"
echo "[download_checkpoints] Target : ${LOCAL_DIR}/checkpoints/"
echo "[download_checkpoints] =============================================="

# Pass HF_TOKEN to huggingface-cli if it is set in the environment.
HF_TOKEN_ARGS=()
if [[ -n "${HF_TOKEN:-}" ]]; then
    echo "[download_checkpoints] HF_TOKEN detected — using authenticated download."
    HF_TOKEN_ARGS=(--token "${HF_TOKEN}")
else
    echo "[download_checkpoints] HF_TOKEN not set — attempting unauthenticated download."
    echo "[download_checkpoints] If the repo is gated, set HF_TOKEN and re-run."
fi

# Ensure the destination directory exists so huggingface-cli can write into it.
mkdir -p "${LOCAL_DIR}"

echo "[download_checkpoints] Starting download..."
huggingface-cli download "${REPO_ID}" \
    --include "${INCLUDE_PATTERN}" \
    --local-dir "${LOCAL_DIR}" \
    "${HF_TOKEN_ARGS[@]}"

echo "[download_checkpoints] Done."
echo "[download_checkpoints] Checkpoints are in: ${LOCAL_DIR}/checkpoints/"
