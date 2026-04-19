#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# step1_zoomgs.sh
#
# Wrapper for lyra2_zoomgs_inference — generates a zoom-in / zoom-out exploration
# video from a single input image using a preset camera trajectory.
#
# Must be run inside the Docker container with:
#   WORKDIR  = /workspace/lyra/Lyra-2
#   PYTHONPATH = .
#
# Usage:
#   ./scripts/step1_zoomgs.sh [OPTIONS]
#
# Options:
#   --sample_id N           Index (0–14) of the sample in assets/samples/ to run.
#                           Default: 4
#   --num_frames_zoom_in N  Frame count for the zoom-in clip. Must satisfy 1+80k
#                           (e.g. 81, 161, 241). Default: 81
#   --num_frames_zoom_out N Frame count for the zoom-out clip (same constraint).
#                           Default: 241
#   --zoom_in_strength F    Camera translation magnitude for zoom-in. Default: 0.5
#   --zoom_out_strength F   Camera translation magnitude for zoom-out. Default: 1.5
#   --use_dmd               Enable DMD 4-step fast inference (~15x speedup).
#   --output_path PATH      Directory to write outputs. Default: /workspace/outputs/zoomgs
#   -h, --help              Show this help message and exit.
#
# Outputs written to <output_path>/<sample_id>/:
#   zoom_in.mp4             Zoom-in clip
#   zoom_out.mp4            Zoom-out clip
#   ../videos/<sample_id>.mp4  Combined video (zoom-in → zoom-out)
#
# Runtime (1x H100 80GB): ~9 min per 80 frames; ~35 s with --use_dmd.

set -euo pipefail

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
SAMPLE_ID=4
NUM_FRAMES_ZOOM_IN=81
NUM_FRAMES_ZOOM_OUT=241
ZOOM_IN_STRENGTH=0.5
ZOOM_OUT_STRENGTH=1.5
USE_DMD=0
OUTPUT_PATH="/workspace/outputs/zoomgs"

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
usage() {
    sed -n '3,39p' "$0" | sed 's/^# \?//'
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --sample_id)           SAMPLE_ID="$2";           shift 2 ;;
        --num_frames_zoom_in)  NUM_FRAMES_ZOOM_IN="$2";  shift 2 ;;
        --num_frames_zoom_out) NUM_FRAMES_ZOOM_OUT="$2"; shift 2 ;;
        --zoom_in_strength)    ZOOM_IN_STRENGTH="$2";    shift 2 ;;
        --zoom_out_strength)   ZOOM_OUT_STRENGTH="$2";   shift 2 ;;
        --use_dmd)             USE_DMD=1;                shift   ;;
        --output_path)         OUTPUT_PATH="$2";         shift 2 ;;
        -h|--help)             usage ;;
        *)
            echo "[step1_zoomgs] Unknown argument: $1" >&2
            echo "Run with --help for usage." >&2
            exit 1
            ;;
    esac
done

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
    python -m lyra_2._src.inference.lyra2_zoomgs_inference
    --input_image_path    assets/samples
    --sample_id           "${SAMPLE_ID}"
    --experiment          lyra2
    --checkpoint_dir      checkpoints/model
    --prompt_dir          assets/samples
    --output_path         "${OUTPUT_PATH}"
    --num_frames_zoom_in  "${NUM_FRAMES_ZOOM_IN}"
    --num_frames_zoom_out "${NUM_FRAMES_ZOOM_OUT}"
    --zoom_in_strength    "${ZOOM_IN_STRENGTH}"
    --zoom_out_strength   "${ZOOM_OUT_STRENGTH}"
)

if [[ "${USE_DMD}" -eq 1 ]]; then
    CMD+=(--use_dmd)
fi

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
echo "[step1_zoomgs] =============================================="
echo "[step1_zoomgs] sample_id          : ${SAMPLE_ID}"
echo "[step1_zoomgs] num_frames_zoom_in : ${NUM_FRAMES_ZOOM_IN}"
echo "[step1_zoomgs] num_frames_zoom_out: ${NUM_FRAMES_ZOOM_OUT}"
echo "[step1_zoomgs] zoom_in_strength   : ${ZOOM_IN_STRENGTH}"
echo "[step1_zoomgs] zoom_out_strength  : ${ZOOM_OUT_STRENGTH}"
echo "[step1_zoomgs] use_dmd            : ${USE_DMD}"
echo "[step1_zoomgs] output_path        : ${OUTPUT_PATH}"
echo "[step1_zoomgs] workdir            : ${WORKDIR}"
echo "[step1_zoomgs] =============================================="

cd "${WORKDIR}"
echo "[step1_zoomgs] Running: ${CMD[*]}"
"${CMD[@]}"

echo "[step1_zoomgs] Done. Combined video: ${OUTPUT_PATH}/videos/<sample_name>.mp4"
