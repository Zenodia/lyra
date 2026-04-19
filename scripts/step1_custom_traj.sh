#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# step1_custom_traj.sh
#
# Wrapper for lyra2_custom_traj_inference — generates a video from a single
# input image following a user-supplied camera trajectory (.npz).
#
# Must be run inside the Docker container with:
#   WORKDIR  = /workspace/lyra/Lyra-2
#   PYTHONPATH = .
#
# Usage:
#   ./scripts/step1_custom_traj.sh --input_image_path PATH --trajectory_path PATH [OPTIONS]
#
# Required:
#   --input_image_path PATH   Path to the starting image (or a folder of images).
#   --trajectory_path PATH    Path to .npz trajectory file (or folder of per-image .npz).
#                             Expected keys: w2c (N,4,4), intrinsics (N,3,3),
#                             image_height, image_width.
#
# Optional:
#   --captions_path PATH      Path to captions.json (or dir with per-image .json).
#                             Maps frame-index strings to caption text.
#                             If omitted, the script tries --prompt_dir relative
#                             to the input image, then falls back to requiring
#                             --captions_path or --prompt to be set in the Python module.
#   --num_frames N            Number of frames to generate (taken from trajectory start).
#                             Default: 481
#   --pose_scale F            Scale factor applied to w2c translation vectors.
#                             Adjust if the camera path looks too fast/slow. Default: 1.1
#   --use_dmd                 Enable DMD 4-step fast inference (~15x speedup).
#   --output_path PATH        Directory to write outputs. Default: /workspace/outputs/custom_traj
#   -h, --help                Show this help message and exit.
#
# Output:
#   <output_path>/<image_name>.mp4
#
# Runtime (1x H100 80GB): ~9 min per 80 frames; ~35 s with --use_dmd.

set -euo pipefail

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
INPUT_IMAGE_PATH=""
TRAJECTORY_PATH=""
CAPTIONS_PATH=""
NUM_FRAMES=481
POSE_SCALE=""        # empty = use Python module's default (1.1)
USE_DMD=0
OUTPUT_PATH="/workspace/outputs/custom_traj"

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
usage() {
    sed -n '3,45p' "$0" | sed 's/^# \?//'
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --input_image_path) INPUT_IMAGE_PATH="$2"; shift 2 ;;
        --trajectory_path)  TRAJECTORY_PATH="$2";  shift 2 ;;
        --captions_path)    CAPTIONS_PATH="$2";     shift 2 ;;
        --num_frames)       NUM_FRAMES="$2";         shift 2 ;;
        --pose_scale)       POSE_SCALE="$2";         shift 2 ;;
        --use_dmd)          USE_DMD=1;               shift   ;;
        --output_path)      OUTPUT_PATH="$2";        shift 2 ;;
        -h|--help)          usage ;;
        *)
            echo "[step1_custom_traj] Unknown argument: $1" >&2
            echo "Run with --help for usage." >&2
            exit 1
            ;;
    esac
done

# ---------------------------------------------------------------------------
# Validate required arguments
# ---------------------------------------------------------------------------
if [[ -z "${INPUT_IMAGE_PATH}" ]]; then
    echo "[step1_custom_traj] ERROR: --input_image_path is required." >&2
    echo "Run with --help for usage." >&2
    exit 1
fi

if [[ -z "${TRAJECTORY_PATH}" ]]; then
    echo "[step1_custom_traj] ERROR: --trajectory_path is required." >&2
    echo "Run with --help for usage." >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${PYTHONPATH:-.}"

WORKDIR="/workspace/lyra/Lyra-2"

# ---------------------------------------------------------------------------
# Build command
# ---------------------------------------------------------------------------
CMD=(
    python -m lyra_2._src.inference.lyra2_custom_traj_inference
    --input_image_path  "${INPUT_IMAGE_PATH}"
    --trajectory_path   "${TRAJECTORY_PATH}"
    --experiment        lyra2
    --checkpoint_dir    checkpoints/model
    --num_frames        "${NUM_FRAMES}"
    --output_path       "${OUTPUT_PATH}"
)

if [[ -n "${CAPTIONS_PATH}" ]]; then
    CMD+=(--captions_path "${CAPTIONS_PATH}")
fi

if [[ -n "${POSE_SCALE}" ]]; then
    CMD+=(--pose_scale "${POSE_SCALE}")
fi

if [[ "${USE_DMD}" -eq 1 ]]; then
    CMD+=(--use_dmd)
fi

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
echo "[step1_custom_traj] =============================================="
echo "[step1_custom_traj] input_image_path : ${INPUT_IMAGE_PATH}"
echo "[step1_custom_traj] trajectory_path  : ${TRAJECTORY_PATH}"
echo "[step1_custom_traj] captions_path    : ${CAPTIONS_PATH:-<not set>}"
echo "[step1_custom_traj] num_frames       : ${NUM_FRAMES}"
echo "[step1_custom_traj] pose_scale       : ${POSE_SCALE:-<default 1.1>}"
echo "[step1_custom_traj] use_dmd          : ${USE_DMD}"
echo "[step1_custom_traj] output_path      : ${OUTPUT_PATH}"
echo "[step1_custom_traj] workdir          : ${WORKDIR}"
echo "[step1_custom_traj] =============================================="

cd "${WORKDIR}"
echo "[step1_custom_traj] Running: ${CMD[*]}"
"${CMD[@]}"

echo "[step1_custom_traj] Done. Output video: ${OUTPUT_PATH}/<image_name>.mp4"
