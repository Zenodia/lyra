                                                           
  1. Docker environment (/home/ubuntu/lyra/)                                                                                                                                                       
                                                                                                                                                                                                   
  ┌──────────────────────┬──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐  
  │         File         │                                                                               Purpose                                                                                │  
  ├──────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤  
  │ Dockerfile           │ Full build: nvcr.io/nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04 → Miniconda → Python 3.10 → PyTorch 2.7.1 → all deps → flash-attn 2.6.3 → transformer_engine →        │  
  │                      │ vendored CUDA extensions. TORCH_CUDA_ARCH_LIST="8.0" for A100.                                                                                                       │  
  ├──────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤  
  │ docker-entrypoint.sh │ Ensures LD_LIBRARY_PATH covers conda/torch/cudnn at runtime                                                                                                          │
  ├──────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤  
  │ docker-compose.yml   │ NVIDIA runtime, volume mount /home/ubuntu/lyra:/workspace/lyra, port 7860                                                                                            │
  ├──────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤  
  │ docker-build.sh      │ docker build -t lyra2:latest .                                                                                                                                       │
  ├──────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤  
  │ docker-run.sh        │ ./docker-run.sh (bash), ./docker-run.sh python ..., ./docker-run.sh --gradio                                                                                         │
  └──────────────────────┴──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘  
                                                                                                                                                                                                 
  2. Checkpoint download + inference scripts (/home/ubuntu/lyra/scripts/)                                                                                                                          
                                                                                                                                                                                                 
  ┌─────────────────────────┬──────────────────────────────────────────────────────────────────────────────────────────────────────┐                                                               
  │         Script          │                                             What it does                                             │                                                             
  ├─────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────┤                                                               
  │ download_checkpoints.sh │ huggingface-cli download nvidia/Lyra-2.0 --include "checkpoints/*", supports $HF_TOKEN               │
  ├─────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────┤                                                               
  │ step1_zoomgs.sh         │ Wraps lyra2_zoomgs_inference — zoom-in/out, supports --use_dmd, --sample_id, frame counts, strengths │                                                               
  ├─────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────┤                                                               
  │ step1_custom_traj.sh    │ Wraps lyra2_custom_traj_inference — custom .npz trajectory with per-chunk captions                   │                                                               
  ├─────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────┤                                                               
  │ step2_gs_recon.sh       │ Wraps vipe_da3_gs_recon — VIPE + DA3 → .ply + gs_trajectory.mp4                                      │                                                             
  ├─────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────┤                                                               
  │ run_pipeline.sh         │ End-to-end: step1 → step2 automatically                                                              │                                                             
  └─────────────────────────┴──────────────────────────────────────────────────────────────────────────────────────────────────────┘                                                               
                                                                                                                                                                                                 
  3. Gradio UI (/home/ubuntu/lyra/app/)                                                                                                                                                            
   
  app.py — Full pipeline UI at port 7860:                                                                                                                                                          
  - Text prompt → FLUX.1-schnell (NVIDIA API) → 1024×1024 image                                                                                                                                  
  - Image → Lyra-2 Step 1 (lyra2_zoomgs_inference) → exploration video                                                                                                                             
  - Video → Lyra-2 Step 2 (vipe_da3_gs_recon) → .ply + GS render video                                                                                                                           
  - Tabs: Generated Image / Exploration Video / 3D Reconstruction (GS video + PLY download)                                                                                                        
  - DMD toggle, zoom settings, API key in Settings accordion                                                                                                                                       
  - Progressive status updates via generator function                                                                                                                                              
                                                                                                                                                                                                   
  Usage                                                                                                                                                                                            
                                                                                                                                                                                                   
  # Build                                                                                                                                                                                          
  ./docker-build.sh                                         

  # Download checkpoints (inside container)
  ./docker-run.sh bash
  /workspace/lyra/scripts/download_checkpoints.sh
                                                                                                                                                                                                   
  # Run standard pipeline (sample 4, fast DMD)                                                                                                                                                     
  /workspace/lyra/scripts/run_pipeline.sh --sample_id 4 --use_dmd                                                                                                                                  
                                                                                                                                                                                                   
  # Launch Gradio UI                                        
  ./docker-run.sh --gradio
  # → http://localhost:7860