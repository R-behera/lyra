# Improvement: Interactive Web Demo for Lyra

## What was changed

Added an interactive **Gradio web demo** (`Lyra-1/app.py`) that makes the Lyra project accessible without requiring GPU hardware.

## Why this improvement

**Before:** Lyra is CLI-only and requires H100/A100 GPUs (60+ GB VRAM), Linux, CUDA, and multiple large checkpoint downloads just to see any results. The multi-step inference pipeline (video diffusion → 3D reconstruction) involves complex `torchrun` commands with many flags. There is no web interface of any kind — not even a simple result viewer.

**After:** The Gradio app provides:

1. **Pipeline Overview** — visual explanation of Lyra's two-stage architecture (video diffusion → 3DGS reconstruction), with links to the paper, project page, and model weights.
2. **Interactive Command Builder** (Static 3D & Dynamic 4D tabs) — users upload an image or video, configure parameters (GPU count, camera movement, memory offloading, etc.), and get the exact CLI commands to run. No more reading through docs to piece together the right flags.
3. **GPU Memory Estimator** — estimates peak VRAM for each configuration and warns when offloading is needed.
4. **Results Browser** — displays pre-generated demo results and inference outputs when available.
5. **Setup Guide** — shows real-time environment status (CUDA, checkpoints, conda env) and provides copy-paste installation instructions.

The app runs entirely without GPU — it generates commands and displays results, making the project explorable by anyone.

## Improvement category

**No usable demo** → Added a Gradio web UI.

## Files added/modified

- `Lyra-1/app.py` — Gradio web application (new)
- `IMPROVEMENTS.md` — This file (new)

## How to run

```bash
# From the Lyra-1/ directory:
pip install gradio
python app.py
# Open http://localhost:7860
```
