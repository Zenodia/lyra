#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# run_pipeline.sh
#
# End-to-end Lyra-2 pipeline:
#   Step 1 — lyra2_zoomgs_inference  (zoom-in / zoom-out video generation)
#   Step 2 — vipe_da3_gs_recon       (3D Gaussian Splatting reconstruction)
#
# Must be run inside the Docker container with:
#   WORKDIR  = /workspace/lyra/Lyra-2
#   PYTHONPATH = .
#
# Usage:
#   ./scripts/run_pipeline.sh [OPTIONS]
#
# Options:
#   --sample_id N       Index (0–14) of the sample in assets/samples/ to run.
#                       Default: 4
#   --use_dmd           Enable DMD 4-step fast inference (~15x speedup in step 1).
#   --output_path PATH  Base directory for all outputs.
#                       Step 1 writes to <output_path>/zoomgs/
#                       Step 2 writes next to the combined video.
#                       Default: /workspace/outputs/pipeline
#   -h, --help          Show this help message and exit.
#
# After completion:
#   <output_path>/zoomgs/videos/<sample_name>.mp4   — combined step-1 video
#   <output_path>/zoomgs/videos/<sample_name>_gs_ours/
#     reconstructed_scene.ply                        — Gaussian point cloud
#     gs_trajectory.mp4                              — rendered flythrough

set -euo pipefail

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
SAMPLE_ID=4
USE_DMD=0
OUTPUT_PATH="/workspace/outputs/pipeline"

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
usage() {
    sed -n '3,39p' "$0" | sed 's/^# \?//'
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --sample_id)    SAMPLE_ID="$2"; shift 2 ;;
        --use_dmd)      USE_DMD=1;      shift   ;;
        --output_path)  OUTPUT_PATH="$2"; shift 2 ;;
        -h|--help)      usage ;;
        *)
            echo "[run_pipeline] Unknown argument: $1" >&2
            echo "Run with --help for usage." >&2
            exit 1
            ;;
    esac
done

# ---------------------------------------------------------------------------
# Derived paths
# ---------------------------------------------------------------------------
ZOOMGS_OUTPUT="${OUTPUT_PATH}/zoomgs"
WORKDIR="/workspace/lyra/Lyra-2"
SCRIPTS_DIR="$(cd "$(dirname "$0")" && pwd)"

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${PYTHONPATH:-.}"

# ---------------------------------------------------------------------------
# Announce plan
# ---------------------------------------------------------------------------
echo "[run_pipeline] =============================================="
echo "[run_pipeline] sample_id    : ${SAMPLE_ID}"
echo "[run_pipeline] use_dmd      : ${USE_DMD}"
echo "[run_pipeline] output_path  : ${OUTPUT_PATH}"
echo "[run_pipeline] step1 output : ${ZOOMGS_OUTPUT}"
echo "[run_pipeline] workdir      : ${WORKDIR}"
echo "[run_pipeline] =============================================="

# ---------------------------------------------------------------------------
# Step 1 — Video generation
# ---------------------------------------------------------------------------
echo ""
echo "[run_pipeline] ===== STEP 1: Video generation ================"
STEP1_ARGS=(
    --sample_id    "${SAMPLE_ID}"
    --output_path  "${ZOOMGS_OUTPUT}"
)
if [[ "${USE_DMD}" -eq 1 ]]; then
    STEP1_ARGS+=(--use_dmd)
fi

"${SCRIPTS_DIR}/step1_zoomgs.sh" "${STEP1_ARGS[@]}"

# ---------------------------------------------------------------------------
# Locate the combined video produced by step 1.
#
# lyra2_zoomgs_inference names each combined video after the image basename
# (e.g. assets/samples/04.png -> videos/04.mp4).
# We derive the sample filename by looking at what 0-padded index maps to.
# ---------------------------------------------------------------------------
# Zero-pad to two digits (matching the 00.png … 14.png naming in assets/samples).
SAMPLE_NAME="$(printf '%02d' "${SAMPLE_ID}")"
COMBINED_VIDEO="${ZOOMGS_OUTPUT}/videos/${SAMPLE_NAME}.mp4"

echo ""
echo "[run_pipeline] Expecting combined video at: ${COMBINED_VIDEO}"

if [[ ! -f "${COMBINED_VIDEO}" ]]; then
    echo "[run_pipeline] ERROR: Combined video not found at ${COMBINED_VIDEO}" >&2
    echo "[run_pipeline]        Step 1 may have failed or written to a different path." >&2
    exit 1
fi

echo "[run_pipeline] Combined video found: ${COMBINED_VIDEO}"

# ---------------------------------------------------------------------------
# Step 2 — 3D Gaussian Splatting reconstruction
# ---------------------------------------------------------------------------
echo ""
echo "[run_pipeline] ===== STEP 2: GS reconstruction ==============="
"${SCRIPTS_DIR}/step2_gs_recon.sh" --input_video_path "${COMBINED_VIDEO}"

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
GS_DIR="${ZOOMGS_OUTPUT}/videos/${SAMPLE_NAME}_gs_ours"
echo ""
echo "[run_pipeline] =============================================="
echo "[run_pipeline] Pipeline complete."
echo "[run_pipeline]"
echo "[run_pipeline] Step 1 output :"
echo "[run_pipeline]   ${ZOOMGS_OUTPUT}/videos/${SAMPLE_NAME}.mp4"
echo "[run_pipeline]"
echo "[run_pipeline] Step 2 output :"
echo "[run_pipeline]   ${GS_DIR}/reconstructed_scene.ply"
echo "[run_pipeline]   ${GS_DIR}/gs_trajectory.mp4"
echo "[run_pipeline] =============================================="
