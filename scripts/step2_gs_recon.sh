#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# step2_gs_recon.sh
#
# Wrapper for vipe_da3_gs_recon — lifts a generated video to a 3D Gaussian
# Splatting scene using VIPE pose estimation and DA3 depth.
#
# Must be run inside the Docker container with:
#   WORKDIR  = /workspace/lyra/Lyra-2
#   PYTHONPATH = .
#
# Usage:
#   ./scripts/step2_gs_recon.sh --input_video_path PATH [OPTIONS]
#   ./scripts/step2_gs_recon.sh PATH [OPTIONS]   # positional form
#
# Required:
#   --input_video_path PATH   Path to the .mp4 video produced by step 1.
#   (or pass PATH as the first positional argument)
#
# Optional:
#   -h, --help                Show this help message and exit.
#
# Output is written next to the input video as <stem>_gs_ours/:
#   reconstructed_scene.ply   Gaussian point cloud
#   gs_trajectory.mp4         Rendered flythrough video
#
# Runtime (1x H100 80GB): ~1 min (VIPE + DA3 depth + GS render).

set -euo pipefail

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
INPUT_VIDEO_PATH=""

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
usage() {
    sed -n '3,36p' "$0" | sed 's/^# \?//'
    exit 0
}

# Accept a bare positional argument as the video path (must come first).
if [[ $# -gt 0 && "$1" != --* && "$1" != -h && "$1" != --help ]]; then
    INPUT_VIDEO_PATH="$1"
    shift
fi

while [[ $# -gt 0 ]]; do
    case "$1" in
        --input_video_path) INPUT_VIDEO_PATH="$2"; shift 2 ;;
        -h|--help)          usage ;;
        *)
            echo "[step2_gs_recon] Unknown argument: $1" >&2
            echo "Run with --help for usage." >&2
            exit 1
            ;;
    esac
done

# ---------------------------------------------------------------------------
# Validate required arguments
# ---------------------------------------------------------------------------
if [[ -z "${INPUT_VIDEO_PATH}" ]]; then
    echo "[step2_gs_recon] ERROR: input video path is required." >&2
    echo "  Usage: $0 --input_video_path PATH" >&2
    echo "  Or:    $0 PATH" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# Derive where the output will land (mirrors Python logic in vipe_da3_gs_recon)
# ---------------------------------------------------------------------------
VIDEO_DIR="$(dirname "${INPUT_VIDEO_PATH}")"
VIDEO_STEM="$(basename "${INPUT_VIDEO_PATH}" .mp4)"
OUTPUT_DIR="${VIDEO_DIR}/${VIDEO_STEM}_gs_ours"

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
export PYTHONPATH="${PYTHONPATH:-.}"

WORKDIR="/workspace/lyra/Lyra-2"

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
echo "[step2_gs_recon] =============================================="
echo "[step2_gs_recon] input_video_path : ${INPUT_VIDEO_PATH}"
echo "[step2_gs_recon] output_dir       : ${OUTPUT_DIR}"
echo "[step2_gs_recon] workdir          : ${WORKDIR}"
echo "[step2_gs_recon] =============================================="

cd "${WORKDIR}"

CMD=(
    python -m lyra_2._src.inference.vipe_da3_gs_recon
    --input_video_path "${INPUT_VIDEO_PATH}"
)

echo "[step2_gs_recon] Running: ${CMD[*]}"
"${CMD[@]}"

echo "[step2_gs_recon] Done."
echo "[step2_gs_recon] Output written to: ${OUTPUT_DIR}/"
echo "[step2_gs_recon]   reconstructed_scene.ply — Gaussian point cloud"
echo "[step2_gs_recon]   gs_trajectory.mp4       — Rendered flythrough"
