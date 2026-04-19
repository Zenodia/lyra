# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Lyra-2 End-to-End Gradio App
Pipeline: text prompt -> FLUX.1-schnell image -> Lyra-2 Step 1 (zoom video) -> Step 2 (3D GS)
"""

from __future__ import annotations

import base64
import io
import os
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

import gradio as gr
import requests
from PIL import Image

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LYRA2_ROOT = Path("/workspace/lyra/Lyra-2")
OUTPUTS_ROOT = Path("/workspace/outputs/app")
FLUX_INVOKE_URL = "https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux.1-schnell"

# Frame count constraints: must be 1 + 80k  (81, 161, 241, 321, ...)
VALID_FRAME_COUNTS = [81, 161, 241, 321, 401]


# ---------------------------------------------------------------------------
# FLUX image generation
# ---------------------------------------------------------------------------

def call_flux_api(
    prompt: str,
    width: int,
    height: int,
    seed: int,
    steps: int,
    api_key: str,
) -> Image.Image:
    """Call NVIDIA FLUX.1-schnell API and return a PIL Image."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
    }
    payload = {
        "prompt": prompt,
        "width": width,
        "height": height,
        "seed": seed,
        "steps": steps,
    }
    response = requests.post(FLUX_INVOKE_URL, headers=headers, json=payload, timeout=120)
    response.raise_for_status()
    body = response.json()

    # Handle multiple possible response schemas from the NVIDIA API
    b64 = None
    if "artifacts" in body and body["artifacts"]:
        artifact = body["artifacts"][0]
        b64 = artifact.get("base64") or artifact.get("b64_json")
    if b64 is None:
        b64 = body.get("b64_json") or body.get("image")
    if b64 is None:
        raise ValueError(f"Unexpected FLUX API response structure: {list(body.keys())}")

    img_bytes = base64.b64decode(b64)
    return Image.open(io.BytesIO(img_bytes)).convert("RGB")


# ---------------------------------------------------------------------------
# Lyra-2 Step 1: zoom-in / zoom-out video generation
# ---------------------------------------------------------------------------

def run_lyra2_step1(
    image_path: str,
    prompt: str,
    output_dir: str,
    use_dmd: bool,
    zoom_in_frames: int,
    zoom_out_frames: int,
    zoom_in_strength: float,
    zoom_out_strength: float,
) -> str:
    """
    Run lyra2_zoomgs_inference for a single image.

    The inference script expects:
      --input_image_path <dir>  (folder containing the image)
      --prompt_dir <dir>        (folder containing <stem>.txt with the caption)
      --sample_id 0             (index of the image in that folder)

    We place both image and caption in the same output folder so that
    both --input_image_path and --prompt_dir point to it.

    Returns the path to the combined video (videos/<stem>.mp4).
    """
    image_path = Path(image_path)
    stem = image_path.stem
    image_dir = str(image_path.parent)

    # Write caption .txt alongside the image
    caption_path = image_path.with_suffix(".txt")
    caption_path.write_text(prompt)

    cmd = [
        sys.executable, "-m",
        "lyra_2._src.inference.lyra2_zoomgs_inference",
        "--input_image_path", image_dir,
        "--sample_id", "0",
        "--experiment", "lyra2",
        "--checkpoint_dir", str(LYRA2_ROOT / "checkpoints" / "model"),
        "--prompt_dir", image_dir,
        "--output_path", output_dir,
        "--num_frames_zoom_in", str(zoom_in_frames),
        "--num_frames_zoom_out", str(zoom_out_frames),
        "--zoom_in_strength", str(zoom_in_strength),
        "--zoom_out_strength", str(zoom_out_strength),
    ]
    if use_dmd:
        cmd.append("--use_dmd")

    env = {
        **os.environ,
        "PYTHONPATH": str(LYRA2_ROOT),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    subprocess.run(
        cmd,
        check=True,
        cwd=str(LYRA2_ROOT),
        env=env,
    )

    # The inference script saves combined video to <output_dir>/videos/<stem>.mp4
    combined_video = Path(output_dir) / "videos" / f"{stem}.mp4"
    if not combined_video.exists():
        raise FileNotFoundError(
            f"Step 1 completed but combined video not found at {combined_video}. "
            f"Check the output directory: {output_dir}"
        )
    return str(combined_video)


# ---------------------------------------------------------------------------
# Lyra-2 Step 2: 3D Gaussian Splatting reconstruction
# ---------------------------------------------------------------------------

def run_lyra2_step2(video_path: str) -> tuple[str, str]:
    """
    Run vipe_da3_gs_recon on the combined video.

    Returns (ply_path, gs_video_path).
    The script saves outputs to <video_stem>_gs_ours/ next to the video.
    """
    video_path = Path(video_path)

    cmd = [
        sys.executable, "-m",
        "lyra_2._src.inference.vipe_da3_gs_recon",
        "--input_video_path", str(video_path),
    ]
    env = {
        **os.environ,
        "PYTHONPATH": str(LYRA2_ROOT),
    }
    subprocess.run(
        cmd,
        check=True,
        cwd=str(LYRA2_ROOT),
        env=env,
    )

    gs_dir = video_path.parent / f"{video_path.stem}_gs_ours"
    ply_path = gs_dir / "reconstructed_scene.ply"
    gs_video = gs_dir / "gs_trajectory.mp4"

    if not ply_path.exists():
        raise FileNotFoundError(f"Step 2 completed but PLY not found at {ply_path}")
    if not gs_video.exists():
        raise FileNotFoundError(f"Step 2 completed but GS video not found at {gs_video}")

    return str(ply_path), str(gs_video)


# ---------------------------------------------------------------------------
# Main pipeline (generator function for streaming status updates)
# ---------------------------------------------------------------------------

def run_pipeline(
    prompt: str,
    width: int,
    height: int,
    flux_steps: int,
    seed: int,
    use_dmd: bool,
    zoom_in_frames: int,
    zoom_out_frames: int,
    zoom_in_strength: float,
    zoom_out_strength: float,
    api_key: str,
    progress: gr.Progress = gr.Progress(),
):
    """
    Generator function that yields (status, image, video, gs_video, ply_file)
    at each stage so Gradio updates the UI progressively.
    """

    # ---- Validate inputs ----
    effective_key = api_key.strip() if api_key.strip() else os.environ.get("NVIDIA_API_KEY", "")
    if not effective_key:
        yield (
            "ERROR: No NVIDIA API key provided. Set NVIDIA_API_KEY env var or enter it in Settings.",
            None, None, None, None,
        )
        return

    if not prompt.strip():
        yield ("ERROR: Please enter a scene description prompt.", None, None, None, None)
        return

    # Create timestamped output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUTS_ROOT / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    status_lines: list[str] = []

    def log(msg: str) -> str:
        status_lines.append(msg)
        return "\n".join(status_lines)

    # ---- Step 0: Generate image with FLUX ----
    progress(0.05, desc="Generating image with FLUX.1-schnell...")
    yield (log(f"[1/3] Calling FLUX.1-schnell API (steps={flux_steps}, seed={seed})..."),
           None, None, None, None)

    try:
        pil_img = call_flux_api(
            prompt=prompt,
            width=int(width),
            height=int(height),
            seed=int(seed),
            steps=int(flux_steps),
            api_key=effective_key,
        )
    except Exception as exc:
        err = f"ERROR in FLUX API call:\n{traceback.format_exc()}"
        yield (log(err), None, None, None, None)
        return

    # Save generated image
    image_path = run_dir / "input.png"
    pil_img.save(str(image_path))
    yield (log(f"[1/3] Image generated and saved to {image_path}"), str(image_path), None, None, None)

    # ---- Step 1: Lyra-2 video generation ----
    progress(0.15, desc="Running Lyra-2 Step 1: zoom-in/zoom-out video generation...")
    dmd_note = " (DMD fast mode)" if use_dmd else ""
    yield (log(
        f"[2/3] Running Lyra-2 Step 1{dmd_note}: "
        f"zoom_in={zoom_in_frames}fr/{zoom_in_strength}x, "
        f"zoom_out={zoom_out_frames}fr/{zoom_out_strength}x\n"
        f"       This may take several minutes..."
    ), str(image_path), None, None, None)

    try:
        combined_video = run_lyra2_step1(
            image_path=str(image_path),
            prompt=prompt,
            output_dir=str(run_dir / "step1"),
            use_dmd=use_dmd,
            zoom_in_frames=zoom_in_frames,
            zoom_out_frames=zoom_out_frames,
            zoom_in_strength=zoom_in_strength,
            zoom_out_strength=zoom_out_strength,
        )
    except subprocess.CalledProcessError as exc:
        err = f"ERROR in Lyra-2 Step 1 (exit code {exc.returncode}):\n{traceback.format_exc()}"
        yield (log(err), str(image_path), None, None, None)
        return
    except Exception as exc:
        err = f"ERROR in Lyra-2 Step 1:\n{traceback.format_exc()}"
        yield (log(err), str(image_path), None, None, None)
        return

    progress(0.55, desc="Step 1 complete. Starting 3D reconstruction...")
    yield (
        log(f"[2/3] Step 1 complete. Combined video: {combined_video}"),
        str(image_path), combined_video, None, None,
    )

    # ---- Step 2: 3D Gaussian Splatting reconstruction ----
    progress(0.60, desc="Running Lyra-2 Step 2: 3D Gaussian Splatting reconstruction...")
    yield (log(
        "[3/3] Running Lyra-2 Step 2: VIPE pose estimation + DA3 GS reconstruction...\n"
        "       This may take several minutes..."
    ), str(image_path), combined_video, None, None)

    try:
        ply_path, gs_video = run_lyra2_step2(combined_video)
    except subprocess.CalledProcessError as exc:
        err = f"ERROR in Lyra-2 Step 2 (exit code {exc.returncode}):\n{traceback.format_exc()}"
        yield (log(err), str(image_path), combined_video, None, None)
        return
    except Exception as exc:
        err = f"ERROR in Lyra-2 Step 2:\n{traceback.format_exc()}"
        yield (log(err), str(image_path), combined_video, None, None)
        return

    progress(1.0, desc="Pipeline complete!")
    yield (
        log(
            f"[3/3] Pipeline complete!\n"
            f"  Image:    {image_path}\n"
            f"  Video:    {combined_video}\n"
            f"  PLY:      {ply_path}\n"
            f"  GS video: {gs_video}"
        ),
        str(image_path),
        combined_video,
        gs_video,
        ply_path,
    )


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Lyra-2: Text to 3D World", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # Lyra-2: Text to Explorable 3D World
            Enter a scene description to generate an image with FLUX.1-schnell,
            then create an exploration video and a 3D Gaussian Splatting reconstruction with Lyra-2.
            """
        )

        with gr.Row():
            # ---- Left column: inputs ----
            with gr.Column(scale=1):
                prompt_input = gr.Textbox(
                    label="Scene Description",
                    placeholder="A cozy living room with warm lighting and wooden furniture...",
                    lines=3,
                )

                with gr.Accordion("Image Settings", open=True):
                    with gr.Row():
                        width_slider = gr.Slider(
                            minimum=512, maximum=1536, step=64,
                            value=1024, label="Width"
                        )
                        height_slider = gr.Slider(
                            minimum=512, maximum=1536, step=64,
                            value=1024, label="Height"
                        )
                    with gr.Row():
                        flux_steps_slider = gr.Slider(
                            minimum=1, maximum=8, step=1,
                            value=4, label="FLUX Steps"
                        )
                        seed_input = gr.Number(
                            value=42, label="Seed", precision=0
                        )

                with gr.Accordion("Video Generation Settings", open=True):
                    use_dmd_checkbox = gr.Checkbox(
                        value=False,
                        label="Use DMD fast inference (~15x speedup, slightly lower quality)"
                    )
                    with gr.Row():
                        zoom_in_frames = gr.Dropdown(
                            choices=VALID_FRAME_COUNTS,
                            value=81,
                            label="Zoom-In Frames",
                        )
                        zoom_out_frames = gr.Dropdown(
                            choices=VALID_FRAME_COUNTS,
                            value=241,
                            label="Zoom-Out Frames",
                        )
                    with gr.Row():
                        zoom_in_strength = gr.Slider(
                            minimum=0.1, maximum=3.0, step=0.05,
                            value=0.5, label="Zoom-In Strength"
                        )
                        zoom_out_strength = gr.Slider(
                            minimum=0.1, maximum=3.0, step=0.05,
                            value=1.5, label="Zoom-Out Strength"
                        )

                with gr.Accordion("Settings", open=False):
                    api_key_input = gr.Textbox(
                        label="NVIDIA API Key",
                        placeholder="nvapi-... (or set NVIDIA_API_KEY env var)",
                        type="password",
                        value=os.environ.get("NVIDIA_API_KEY", ""),
                    )

                generate_btn = gr.Button("Generate", variant="primary", size="lg")

            # ---- Right column: outputs ----
            with gr.Column(scale=2):
                status_box = gr.Textbox(
                    label="Pipeline Status",
                    lines=8,
                    interactive=False,
                    show_copy_button=True,
                )

                with gr.Tabs():
                    with gr.TabItem("Generated Image"):
                        image_output = gr.Image(
                            label="FLUX.1-schnell Output",
                            type="filepath",
                            height=480,
                        )

                    with gr.TabItem("Exploration Video"):
                        video_output = gr.Video(
                            label="Zoom-in / Zoom-out Exploration Video",
                            height=480,
                        )

                    with gr.TabItem("3D Reconstruction"):
                        gs_video_output = gr.Video(
                            label="Gaussian Splatting Trajectory Render",
                            height=400,
                        )
                        ply_output = gr.File(
                            label="Download reconstructed_scene.ply",
                            file_count="single",
                        )

        # ---- Wire up the pipeline ----
        generate_btn.click(
            fn=run_pipeline,
            inputs=[
                prompt_input,
                width_slider,
                height_slider,
                flux_steps_slider,
                seed_input,
                use_dmd_checkbox,
                zoom_in_frames,
                zoom_out_frames,
                zoom_in_strength,
                zoom_out_strength,
                api_key_input,
            ],
            outputs=[
                status_box,
                image_output,
                video_output,
                gs_video_output,
                ply_output,
            ],
        )

    return demo


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    OUTPUTS_ROOT.mkdir(parents=True, exist_ok=True)

    app = build_ui()
    app.queue()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )
