"""
Lyra Interactive Demo — explore 3D scene generation without a GPU.

Provides:
  • Pipeline overview with architecture explanation
  • Interactive command builder for static and dynamic inference
  • Pre-generated result gallery (when demo assets are downloaded)
  • GPU memory estimator and setup guide
"""

import glob
import json
import os
import pathlib
import subprocess
import textwrap

import gradio as gr

ROOT = pathlib.Path(__file__).resolve().parent
ASSETS = ROOT / "assets" / "demo"
CHECKPOINTS = ROOT / "checkpoints"

NVIDIA_GREEN = "#76B900"
DARK_BG = "#1a1a2e"
ACCENT = "#16213e"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_media(directory: pathlib.Path, exts=("*.png", "*.jpg", "*.jpeg", "*.mp4", "*.gif")):
    files = []
    if directory.exists():
        for ext in exts:
            files.extend(sorted(directory.glob(f"**/{ext}")))
    return files


def _check_setup():
    status = {}
    status["assets_downloaded"] = ASSETS.exists() and any(ASSETS.rglob("*"))
    status["checkpoints_ready"] = (CHECKPOINTS / "Lyra").exists() if CHECKPOINTS.exists() else False
    status["conda_env"] = os.environ.get("CONDA_DEFAULT_ENV", "") == "lyra"
    try:
        import torch
        status["cuda_available"] = torch.cuda.is_available()
        if status["cuda_available"]:
            status["gpu_name"] = torch.cuda.get_device_name(0)
            status["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_mem / 1e9, 1)
        else:
            status["gpu_name"] = "N/A"
            status["gpu_memory_gb"] = 0
    except ImportError:
        status["cuda_available"] = False
        status["gpu_name"] = "N/A (torch not installed)"
        status["gpu_memory_gb"] = 0
    return status


def _build_static_command(
    input_image: str,
    output_dir: str,
    num_gpus: int,
    movement_factor: float,
    foreground_mask: bool,
    multi_traj: bool,
    offload_all: bool,
):
    parts = [
        "CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd)",
        f"torchrun --nproc_per_node={num_gpus}",
        "cosmos_predict1/diffusion/inference/gen3c_single_image_sdg.py",
        "--checkpoint_dir checkpoints",
        f"--num_gpus {num_gpus}",
        f"--input_image_path {input_image}",
        f"--video_save_folder {output_dir}",
        f"--total_movement_distance_factor {movement_factor}",
    ]
    if foreground_mask:
        parts.append("--foreground_masking")
    if multi_traj:
        parts.append("--multi_trajectory")
    if offload_all:
        parts.extend([
            "--offload_diffusion_transformer",
            "--offload_tokenizer",
            "--offload_text_encoder_model",
            "--offload_prompt_upsampler",
            "--offload_guardrail_models",
            "--disable_guardrail",
            "--disable_prompt_encoder",
        ])
    cmd = " \\\n    ".join(parts)
    recon_cmd = "accelerate launch sample.py --config configs/demo/lyra_static.yaml"
    return f"# Step 1: Generate multi-view video latents\n{cmd}\n\n# Step 2: Reconstruct 3D Gaussians\n{recon_cmd}"


def _build_dynamic_command(
    input_video: str,
    output_dir: str,
    num_gpus: int,
    foreground_mask: bool,
    multi_traj: bool,
    flip_supervision: bool,
    offload_all: bool,
):
    parts = [
        "CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd)",
        f"torchrun --nproc_per_node={num_gpus}",
        "cosmos_predict1/diffusion/inference/gen3c_dynamic_sdg.py",
        "--checkpoint_dir checkpoints",
        f"--vipe_path {input_video}",
        f"--video_save_folder {output_dir}",
        "--disable_prompt_upsampler",
        f"--num_gpus {num_gpus}",
    ]
    if foreground_mask:
        parts.append("--foreground_masking")
    if multi_traj:
        parts.append("--multi_trajectory")
    if flip_supervision:
        parts.append("--flip_supervision")
    if offload_all:
        parts.extend([
            "--offload_diffusion_transformer",
            "--offload_tokenizer",
            "--offload_text_encoder_model",
            "--offload_prompt_upsampler",
            "--offload_guardrail_models",
            "--disable_guardrail",
            "--disable_prompt_encoder",
        ])
    cmd = " \\\n    ".join(parts)
    recon_cmd = "accelerate launch sample.py --config configs/demo/lyra_dynamic.yaml"
    return f"# Step 1: Generate multi-view video latents\n{cmd}\n\n# Step 2: Reconstruct dynamic 3D Gaussians\n{recon_cmd}"


def _estimate_memory(offload: bool, resolution: str):
    base = {"704x1280": 60, "352x640": 35, "176x320": 20}
    mem = base.get(resolution, 60)
    if offload:
        mem = min(mem, 43)
    return mem


# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
.main-header {
    text-align: center;
    padding: 1.5rem 0 0.5rem 0;
}
.main-header h1 {
    color: #76B900;
    font-size: 2.4rem;
    margin-bottom: 0.2rem;
}
.main-header p {
    color: #a0a0b0;
    font-size: 1.05rem;
}
.status-card {
    background: #16213e;
    border: 1px solid #76B900;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin: 0.5rem 0;
}
.pipeline-step {
    background: #0f3460;
    border-left: 4px solid #76B900;
    padding: 0.8rem 1rem;
    margin: 0.6rem 0;
    border-radius: 0 8px 8px 0;
}
.mem-bar {
    background: linear-gradient(90deg, #76B900 0%, #e94560 100%);
    border-radius: 4px;
    height: 18px;
}
footer { display: none !important; }
"""

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

def build_overview_tab():
    gr.HTML("""
    <div class="main-header">
        <h1>Lyra</h1>
        <p>Feed-Forward 3D &amp; 4D Scene Generation via Video Diffusion Self-Distillation</p>
    </div>
    """)

    gr.Markdown("""
### How Lyra Works

Lyra turns a **single image or video** into a full **3D Gaussian Splatting** scene
that can be rendered in real time. The pipeline has two stages:
""")

    gr.HTML("""
    <div class="pipeline-step">
        <strong>Stage 1 — Video Diffusion (GEN3C)</strong><br>
        A camera-controlled video diffusion model generates multi-view videos from
        the input, simulating walkthroughs of the scene from different angles.
    </div>
    <div class="pipeline-step">
        <strong>Stage 2 — 3DGS Reconstruction</strong><br>
        A feed-forward transformer decodes video latents into explicit 3D Gaussian
        Splatting representations — no per-scene optimization needed.
    </div>
    <div class="pipeline-step">
        <strong>Output — Real-Time 3D</strong><br>
        The result is a set of 3D Gaussians that can be rendered, explored, and
        dropped into simulation engines for robotics, gaming, or VR.
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("""
#### Key Contributions
- Self-distillation from video diffusion → 3DGS decoder
- No multi-view training data required
- Supports both **static** and **dynamic** (4D) scenes
- State-of-the-art quality on standard benchmarks
""")
        with gr.Column(scale=1):
            gr.Markdown("""
#### Resources
- [arXiv Paper](https://arxiv.org/abs/2509.19296)
- [Project Page](https://research.nvidia.com/labs/toronto-ai/lyra/)
- [Model Weights (HuggingFace)](https://huggingface.co/nvidia/Lyra)
- [Training Dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-SpatialIntelligence-Lyra-SDG)

**Lyra 2.0** extends this to long-horizon explorable worlds:
[Lyra 2.0 Paper](https://arxiv.org/abs/2604.13036) |
[Project Page](https://research.nvidia.com/labs/sil/projects/lyra2/)
""")


def build_static_tab():
    gr.Markdown("### Static Scene: Image → 3D Gaussians")
    gr.Markdown("Upload an image and configure parameters. The app generates the CLI commands to run inference.")

    with gr.Row():
        with gr.Column(scale=1):
            img_input = gr.Image(label="Input Image", type="filepath")
            output_dir = gr.Textbox(
                label="Output Directory",
                value="assets/demo/static/diffusion_output_generated",
            )
            num_gpus = gr.Slider(1, 8, value=1, step=1, label="Number of GPUs")
            movement = gr.Slider(0.5, 3.0, value=1.0, step=0.1,
                                 label="Camera Movement Factor",
                                 info="Higher = more camera motion (may cause artifacts)")
            fg_mask = gr.Checkbox(value=True, label="Foreground Masking")
            multi_traj = gr.Checkbox(value=True, label="Multi-Trajectory")
            offload = gr.Checkbox(value=False, label="Full Model Offloading (saves VRAM)")
            gen_btn = gr.Button("Generate Command", variant="primary")

        with gr.Column(scale=1):
            cmd_output = gr.Code(label="Inference Commands", language="shell", lines=18)
            mem_est = gr.Markdown()

    static_gallery_files = _find_media(ASSETS / "static")
    if static_gallery_files:
        gr.Markdown("### Pre-Generated Results")
        gr.Gallery(
            value=[str(f) for f in static_gallery_files[:12]],
            label="Example Static Outputs",
            columns=3,
            height="auto",
        )
    else:
        gr.Markdown("""
> **Demo assets not found.** Download them to see example results:
> ```bash
> huggingface-cli download nvidia/Lyra-Testing-Example --repo-type dataset --local-dir assets/demo
> ```
""")

    def on_generate(img, out, gpus, mov, fg, mt, off):
        path = img if img else "YOUR_IMAGE.png"
        cmd = _build_static_command(path, out, gpus, mov, fg, mt, off)
        est = _estimate_memory(off, "704x1280")
        mem_md = f"**Estimated peak VRAM:** ~{est} GB"
        if est > 43:
            mem_md += "  \n⚠ Consider enabling Full Model Offloading to reduce to ~43 GB."
        return cmd, mem_md

    gen_btn.click(on_generate,
                  inputs=[img_input, output_dir, num_gpus, movement, fg_mask, multi_traj, offload],
                  outputs=[cmd_output, mem_est])


def build_dynamic_tab():
    gr.Markdown("### Dynamic Scene: Video → 4D Gaussians")
    gr.Markdown("Upload a video processed with [ViPE](https://github.com/nv-tlabs/vipe) and configure parameters.")

    with gr.Row():
        with gr.Column(scale=1):
            vid_input = gr.Video(label="Input Video (ViPE processed)")
            output_dir = gr.Textbox(
                label="Output Directory",
                value="assets/demo/dynamic/diffusion_output_generated",
            )
            num_gpus = gr.Slider(1, 8, value=1, step=1, label="Number of GPUs")
            fg_mask = gr.Checkbox(value=True, label="Foreground Masking")
            multi_traj = gr.Checkbox(value=True, label="Multi-Trajectory")
            flip_sup = gr.Checkbox(value=False, label="Flip Supervision (for training data)")
            offload = gr.Checkbox(value=False, label="Full Model Offloading")
            gen_btn = gr.Button("Generate Command", variant="primary")

        with gr.Column(scale=1):
            cmd_output = gr.Code(label="Inference Commands", language="shell", lines=18)
            mem_est = gr.Markdown()

            gr.Markdown("""
#### ViPE Preprocessing

Dynamic scenes require depth, intrinsics, and camera poses from
[ViPE](https://github.com/nv-tlabs/vipe). Install ViPE in a
**separate** conda environment, then run:

```bash
vipe infer YOUR_VIDEO.mp4 -p lyra --output <vipe_results_dir>
```
""")

    dynamic_gallery_files = _find_media(ASSETS / "dynamic")
    if dynamic_gallery_files:
        gr.Markdown("### Pre-Generated Results")
        gr.Gallery(
            value=[str(f) for f in dynamic_gallery_files[:12]],
            label="Example Dynamic Outputs",
            columns=3,
            height="auto",
        )

    def on_generate(vid, out, gpus, fg, mt, flip, off):
        path = vid if vid else "YOUR_VIDEO.mp4"
        cmd = _build_dynamic_command(path, out, gpus, fg, mt, flip, off)
        est = _estimate_memory(off, "704x1280")
        mem_md = f"**Estimated peak VRAM:** ~{est} GB"
        if est > 43:
            mem_md += "  \n⚠ Consider enabling Full Model Offloading to reduce to ~43 GB."
        return cmd, mem_md

    gen_btn.click(on_generate,
                  inputs=[vid_input, output_dir, num_gpus, fg_mask, multi_traj, flip_sup, offload],
                  outputs=[cmd_output, mem_est])


def build_setup_tab():
    gr.Markdown("### Environment Setup & Status")

    status = _check_setup()

    def status_icon(ok):
        return "✅" if ok else "❌"

    gr.HTML(f"""
    <div class="status-card">
        <h3 style="color:#76B900;margin-top:0">System Status</h3>
        <table style="width:100%;color:#e0e0e0;font-size:1rem">
            <tr><td>{status_icon(status['conda_env'])} Conda env <code>lyra</code></td>
                <td>{status_icon(status['cuda_available'])} CUDA available</td></tr>
            <tr><td>{status_icon(status['assets_downloaded'])} Demo assets</td>
                <td>{status_icon(status['checkpoints_ready'])} Lyra checkpoints</td></tr>
            <tr><td colspan="2">GPU: <strong>{status['gpu_name']}</strong>
                ({status['gpu_memory_gb']} GB)</td></tr>
        </table>
    </div>
    """)

    gr.Markdown("""
#### Quick Setup

```bash
# 1. Create environment
conda env create --file lyra.yaml
conda activate lyra

# 2. Install dependencies
pip install -r requirements_gen3c.txt
pip install -r requirements_lyra.txt

# 3. Patch Transformer Engine
ln -sf $CONDA_PREFIX/lib/python3.10/site-packages/nvidia/*/include/* $CONDA_PREFIX/include/
ln -sf $CONDA_PREFIX/lib/python3.10/site-packages/nvidia/*/include/* $CONDA_PREFIX/include/python3.10
pip install transformer-engine[pytorch]==1.12.0

# 4. Install Apex
git clone https://github.com/NVIDIA/apex
CUDA_HOME=$CONDA_PREFIX pip install -v --disable-pip-version-check \\
    --no-cache-dir --no-build-isolation \\
    --config-settings "--build-option=--cpp_ext" \\
    --config-settings "--build-option=--cuda_ext" ./apex

# 5. Install MoGe & Mamba
pip install git+https://github.com/microsoft/MoGe.git
pip install --no-build-isolation "git+https://github.com/state-spaces/mamba@v2.2.4"

# 6. Download checkpoints
python3 -m scripts.download_tokenizer_checkpoints --checkpoint_dir checkpoints/cosmos_predict1 --tokenizer_types CV8x8x8-720p
CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python scripts/download_gen3c_checkpoints.py --checkpoint_dir checkpoints
CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python scripts/download_lyra_checkpoints.py --checkpoint_dir checkpoints

# 7. Download demo assets
huggingface-cli download nvidia/Lyra-Testing-Example --repo-type dataset --local-dir assets/demo

# 8. Test environment
CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python scripts/test_environment.py
```
""")

    gr.Markdown("""
#### GPU Memory Guide

| Configuration | Peak VRAM | Recommended GPU |
|---|---|---|
| Default (no offloading) | ~60 GB | H100 80GB |
| Full offloading | ~43 GB | A100 80GB / A6000 48GB |
| Lower resolution (352×640) | ~35 GB | A100 40GB |
| Minimum (176×320 + offload) | ~20 GB | RTX 4090 24GB* |

*RTX 4090 support is experimental — not officially tested by the authors.

**Known Issue:** Dynamic inference (`gen3c_dynamic_sdg.py`) may OOM on H100 80GB
even with full offloading on the first forward pass
([Issue #30](https://github.com/nv-tlabs/lyra/issues/30)).
""")


def build_results_tab():
    gr.Markdown("### Results Browser")

    output_root = ROOT / "outputs"
    if output_root.exists():
        experiments = sorted([d for d in output_root.iterdir() if d.is_dir()])
        if experiments:
            exp_names = [d.name for d in experiments]
            exp_select = gr.Dropdown(choices=exp_names, label="Experiment", value=exp_names[0])
            gallery = gr.Gallery(label="Rendered Outputs", columns=4, height="auto")

            def load_experiment(name):
                exp_dir = output_root / name
                files = _find_media(exp_dir)
                return [str(f) for f in files[:24]]

            exp_select.change(load_experiment, inputs=[exp_select], outputs=[gallery])
            return

    gr.Markdown("""
No inference outputs found yet. Run inference to populate the `outputs/` directory:

```bash
# Static scene
accelerate launch sample.py --config configs/demo/lyra_static.yaml

# Dynamic scene
accelerate launch sample.py --config configs/demo/lyra_dynamic.yaml
```

Results will appear here after inference completes.
""")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.green,
    secondary_hue=gr.themes.colors.blue,
    neutral_hue=gr.themes.colors.slate,
    font=gr.themes.GoogleFont("Inter"),
).set(
    body_background_fill="#0a0a1a",
    body_background_fill_dark="#0a0a1a",
    block_background_fill="#12122a",
    block_background_fill_dark="#12122a",
    block_border_color="#1e1e3e",
    block_border_color_dark="#1e1e3e",
    button_primary_background_fill="#76B900",
    button_primary_background_fill_dark="#76B900",
    button_primary_text_color="#000000",
    button_primary_text_color_dark="#000000",
    input_background_fill="#1a1a3a",
    input_background_fill_dark="#1a1a3a",
)


def create_app():
    with gr.Blocks(
        title="Lyra — Interactive 3D Scene Generation Demo",
    ) as app:
        with gr.Tabs():
            with gr.Tab("Overview", id="overview"):
                build_overview_tab()
            with gr.Tab("Static 3D", id="static"):
                build_static_tab()
            with gr.Tab("Dynamic 4D", id="dynamic"):
                build_dynamic_tab()
            with gr.Tab("Results", id="results"):
                build_results_tab()
            with gr.Tab("Setup", id="setup"):
                build_setup_tab()

    return app


if __name__ == "__main__":
    app = create_app()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False, theme=THEME, css=CUSTOM_CSS)
