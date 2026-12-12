# MoveDaRig

**Zero-shot rig-agnostic 3D skeletal motion recovery in pure Rust + CUDA.**

[![Architecture & Technical Report](https://img.shields.io/badge/Architecture_Report-GitHub_Pages-2563eb?style=for-the-badge)](https://azreal42.github.io/MoveDaRig/)
[![Zero-Shot Video Demos](https://img.shields.io/badge/Zero--Shot_Demos-7_Videos-7c3aed?style=for-the-badge)](https://azreal42.github.io/MoveDaRig/demos.html)
[![Model Weights](https://img.shields.io/badge/Weights-HuggingFace_safetensors-f59e0b?style=for-the-badge)](https://huggingface.co/Azreal42/MoveDaRig)
[![Runtime](https://img.shields.io/badge/Runtime-100%25_Rust_%2B_CUDA-15803d?style=for-the-badge)](#build-from-source)
[![License: DINOv3](https://img.shields.io/badge/License-DINOv3_License-475569?style=for-the-badge)](LICENSE.md)

![MoveDaRig — Stereo Video to Zero-Shot 3D Rigged Animation (Winged Griffin)](docs/assets/banner_griffin_stereo_to_3d.png)

**MoveDaRig** transfers calibrated **stereo (`V = 2`)** or **monocular (`V = 1`)** video motion onto **arbitrary rigged 3D characters** zero-shot — without per-asset training, fixed skeletal templates, bone-name heuristics, or Python at runtime.

- **Technical Architecture & Benchmarks**: **[azreal42.github.io/MoveDaRig](https://azreal42.github.io/MoveDaRig/)**
- **Dedicated Zero-Shot Video Demos Page**: **[azreal42.github.io/MoveDaRig/demos.html](https://azreal42.github.io/MoveDaRig/demos.html)**
- **Pretrained Weights (`safetensors`)**: **[huggingface.co/Azreal42/MoveDaRig](https://huggingface.co/Azreal42/MoveDaRig)**

---

## Zero-Shot Demo Showcase

All examples below are unseen characters recovered **zero-shot** by the single unified MoveDaRig model (`model_p4_mono.safetensors`) running this Rust + CUDA binary. Left: calibrated input views; right: recovered 3D skeletal animation rendered from an unseen 3/4 camera.

*(Dedicated interactive gallery page with inline HTML5 players: **[azreal42.github.io/MoveDaRig/demos.html](https://azreal42.github.io/MoveDaRig/demos.html)**.)*

### Studio PBR Characters (Stereo & Monocular)

| Example | Mode | Rig | Showcase Video |
| :--- | :--- | :--- | :--- |
| **Quadruped Wolf Galloping** | Stereo (`V = 2`) | 47 joints (CC0) | [Watch MP4 (`wolf_run_stereo.mp4`)](https://azreal42.github.io/MoveDaRig/demos/wolf_run_stereo.mp4) |
| **Biped Knight Walking & Sword Strike** | Stereo (`V = 2`) | 23 joints (CC0) | [Watch MP4 (`knight_walk_attack_stereo.mp4`)](https://azreal42.github.io/MoveDaRig/demos/knight_walk_attack_stereo.mp4) |
| **Quadruped Horse Rearing** | **Monocular (`V = 1`, Side)** | 46 joints (CC0) | [Watch MP4 (`horse_rear_mono.mp4`)](https://azreal42.github.io/MoveDaRig/demos/horse_rear_mono.mp4) |

https://github.com/Azreal42/MoveDaRig/raw/main/docs/demos/wolf_run_stereo.mp4

https://github.com/Azreal42/MoveDaRig/raw/main/docs/demos/knight_walk_attack_stereo.mp4

https://github.com/Azreal42/MoveDaRig/raw/main/docs/demos/horse_rear_mono.mp4

### Exotic Creatures on AI-Generated Stereo Video (AnyMove Benchmark Assets)

| Example | Mode | Rig | Showcase Video |
| :--- | :--- | :--- | :--- |
| **6-Limbed Centaur Rearing** | Stereo Cascade (`V = 2`) | 36 joints | [Watch MP4 (`centaur_rear_stereo.mp4`)](https://azreal42.github.io/MoveDaRig/demos/centaur_rear_stereo.mp4) |
| **Armored Ogre Swinging** | Stereo Cascade (`V = 2`) | 22 joints | [Watch MP4 (`ogre_swing_stereo.mp4`)](https://azreal42.github.io/MoveDaRig/demos/ogre_swing_stereo.mp4) |
| **Hard-Surface Mech Stomping** | Stereo Cascade (`V = 2`) | 18 joints | [Watch MP4 (`mech_stomp_stereo.mp4`)](https://azreal42.github.io/MoveDaRig/demos/mech_stomp_stereo.mp4) |

https://github.com/Azreal42/MoveDaRig/raw/main/docs/demos/centaur_rear_stereo.mp4

https://github.com/Azreal42/MoveDaRig/raw/main/docs/demos/ogre_swing_stereo.mp4

https://github.com/Azreal42/MoveDaRig/raw/main/docs/demos/mech_stomp_stereo.mp4

### Head-to-Head Long-Horizon Comparison vs. AnyMove (23.4 s · 561 Frames)

Direct side-by-side comparison on a 4-act chained MiniMax H3 sequence (*Rear & Strikes → Land & Crouch → Takeoff → Soaring & Touchdown*, 32-joint Winged Griffin, identical unpainted PBR mesh & 3/4 studio camera): **MoveDaRig v1 (0-shot, 0 min training)** reaches **`0.774`** unbiased RGB silhouette IoU (`p10 0.708`, `0/561` wing crossings, `< 0.005 mm` bone drift) vs. **`0.722`** (`p10 0.603`) for **AnyMove (24 min GPU per-asset specialist)**, winning all 4 acts (`2.36 cm` median 3D agreement across 32 joints).

| Example | Mode | Rig | Showcase Video |
| :--- | :--- | :--- | :--- |
| **Winged Griffin (4 Acts, 23.4 s): MoveDaRig vs. AnyMove** | Stereo Cascade (`V = 2`, 561f) | 32 joints | [Watch MP4 (`griffin_vs_anymove_stereo.mp4`)](https://azreal42.github.io/MoveDaRig/demos/griffin_vs_anymove_stereo.mp4) |

https://github.com/Azreal42/MoveDaRig/raw/main/docs/demos/griffin_vs_anymove_stereo.mp4

---

## Architecture Highlights

[![MoveDaRig End-to-End Architecture & Render-and-Refine Cascade](docs/assets/architecture_overview.png)](https://azreal42.github.io/MoveDaRig/)

1. **Dual Vision Backbone**: Progressively fine-tuned **DINOv3 ViT-S/16** (`21.6M`, embedded in checkpoint) + permanently frozen **V-JEPA 2.1 ViT-B/16** (`86.4M`, intermediate blocks `{2, 5, 8}`) for motion disambiguation and occlusions.
2. **Dense Canonical Surface Correspondence (NOCS)**: 6 alternating multi-view Transformer blocks (`d = 384`) + 2 factorized 1D-RoPE temporal layers + DPT/FPN residual decoder predicting dense `128 × 128` NOCS coordinates, relative depth, foreground mask, and heteroscedastic uncertainty.
3. **Analytical Batched GPU `so(3)` LM Solver**: Recovers exact rigid-bone FK/LBS trajectories (`≤ 0.002 mm` bone-length drift) with stereo in-budget small-joint stratification, 32-iter silhouette DT + joint centers, dynamic posed `near/far` bounds, Pass-2 crop-zoom, anchor-context 2-cluster Multi-ROI `2.0×` Stage-2 stereo cascade with bilateral chirality & outlier-ray merge guards, and FP64 constant-velocity + interior-gap `q90` `SO(3)` manifold RTS smoothing.
4. **Monocular Completion Prior (`P1–P4`) & Anisotropic Null-Space LM**: 4-layer `RigAgnosticJointPrior` (`12.33M`) co-trained end-to-end via 1-step Implicit Function Theorem (IFT) gradients through the converged LM solver, paired with lever-arm-proportional anisotropic null-space regularization (`τ = 0.40`) and telephoto/quasi-orthographic optical-axis guards.

### Blind Test Results (352 Unseen Rigs, 5,632 Poses — Frozen v1 Weights, Solver v3)

Evaluated on a sealed held-out split never touched during training or model selection (base frozen v1 `sha256=8c62c4b5...`, Solver v3 defaults):

| Setup | Mean J3D (norm) | Median J3D | Non-root Rot | Beat-Identity | Fg IoU | PCK@5% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stereo (`V = 2`)** | `0.0290` | `0.0215` | `21.11°` | `87.5%` | `0.9916` | `92.2%` |
| **Monocular (`V = 1`, P1+P3+P4 + Aniso LM)** | `0.0785` | `0.0620` | `22.70°` | `88.9%` | `0.9915` | `72.5%` |
| **Unseen Bipeds (23 rigs, Stereo / Mono)** | `0.0229 / 0.0725` | `0.0209 / 0.0659` | `20.30° / 22.32°` | `100% / 100%` | `0.9885 / 0.9883` | `94.4% / 72.5%` |

*(Held-out articulated video sequences, pure Rust+CUDA: **Quadruped 22j Stereo `2.26 cm` / Mono-Side `4.21 cm` / Mono-Front `7.33 cm` [`PCK@5cm +11.1%`]**; **Winged 32j Stereo Cascade `1.656 cm` [tail `-27.3%`] / Mono-Side `6.69 cm` / Mono-Front `7.10 cm`**. Default HuggingFace checkpoint `model_p4_mono.safetensors` [`sha256=bd9cda0f...`] includes cast floor-shadow suppression and fast-motion temporal refinement: held-out `val155[30:]` Stereo `0.02534 → 0.02514` / `PCK@5% 93.63% → 93.90%`, Mono `0.07320 → 0.07311`.)*

---

## Build From Source

### Prerequisites

- **Rust** `1.89+`
- **NVIDIA CUDA Toolkit** `12.8` (or `12.x`, with `CUDA_PATH` set and `nvcc` available)
- **LibTorch `2.8.0+cu128`** (C++ distribution from [pytorch.org](https://pytorch.org/get-started/locally/), pointed to by `LIBTORCH`)
- **C++17 toolchain** (MSVC 2022 on Windows, GCC/Clang on Linux)

### Compile

```bash
git clone https://github.com/Azreal42/MoveDaRig.git
cd MoveDaRig

# Point to LibTorch 2.8.0+cu128 and CUDA 12.x
export LIBTORCH=/path/to/libtorch-2.8.0-cu128
export CUDA_PATH=/usr/local/cuda
# Optional: target a specific SM arch (default: 75 PTX, JIT-compatible from Turing through Blackwell)
# export MOVEDARIG_CUDA_ARCH=89   # e.g. 86=RTX30xx, 89=RTX40xx, 90=H100, 120=RTX50xx

cargo build --release
```

On Windows PowerShell:

```powershell
$env:LIBTORCH = "C:\path\to\libtorch-2.8.0-cu128"
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
cargo build --release
# Add LibTorch & CUDA DLLs to PATH when running the binary:
$env:PATH = "$env:LIBTORCH\lib;$env:CUDA_PATH\bin;$env:PATH"
```

---

## Quick Start

### 1. Download Pretrained Weights

Pure-Rust HTTPS downloader with streaming progress and SHA-256 verification (fetches the pinned `v1.1` `model_p4_mono.safetensors` + frozen `vjepa21_vitb16.safetensors` into `models/`):

```bash
./target/release/movedarig download
```

Options: `--dir <path>` (default `models`), `--revision <rev>` (default: pinned `95924ff4a4750025d6d9e446fd06b2b80c184b3e` / tag `v1.1`), `--include-base` (also fetch core stereo-only `model.safetensors`), `--force`.

**Reproducible code ↔ weights pinning** (avoid relying on floating Hub `main` when reproducing an earlier checkout):

| Release | Code Commit | Hub Revision / Tag | `model_p4_mono.safetensors` SHA-256 |
| :--- | :--- | :--- | :--- |
| **`v1.1`** *(current default)* | `>= 7b0d328` | `v1.1` (`95924ff4a4750025d6d9e446fd06b2b80c184b3e`) | `bd9cda0fda275359…` |
| **`v1.0`** *(blind-test baseline)* | `<= accdfd7` | `v1.0` (`b5178a76908c91d8ce996775f864dc2458f84ea5`) | `8c62c4b54f8dee94…` |

To reproduce `v1.0` on an earlier checkout (`<= accdfd7`), pin the matching Hub revision:

```bash
./target/release/movedarig download --revision b5178a76908c91d8ce996775f864dc2458f84ea5
# or: --revision v1.0
```

### 2. Run Stereo Inference (`V = 2`)

```bash
./target/release/movedarig infer \
  --canonical path/to/canonical.json \
  --manifest path/to/observations.json \
  --output predictions.json \
  --img-size 512 --out-size 128 --fps 24 --save-arrays
```

### 3. Run Monocular Inference (`V = 1`, P1 + P3 + P4)

```bash
./target/release/movedarig infer \
  --canonical path/to/canonical.json \
  --manifest path/to/observations.json \
  --output predictions.json \
  --monocular --monocular-view side \
  --img-size 512 --out-size 128 --fps 24 --save-arrays
```

Useful optional flags:
- `--seamless-loop`: automatically locate and blend a clean cyclic loop window.
- `--extract-root-motion`: integrate grounded horizontal root travel from foot contacts.
- `--no-cascade` / `--no-multi-roi` / `--no-rts-smooth` / `--no-temporal`: ablation switches (`--distal-stratify-bonus <N>` tunes in-budget stereo small-joint protection, default `384`).
- `--fp32`: disable BF16 tensor-core acceleration (BF16 is enabled by default on CUDA).

---

## Input & Output Format

### Canonical Rig (`canonical.json` + `rig.npz`)

- **`canonical.json`**:
  - `rig`: `{ asset_id, joint_names, joint_nodes, node_parents }`
  - `cameras`: `{ front, side }` each with `world_to_camera_cv` (`4×4` OpenCV convention), `intrinsics` (`3×3`), `resolution` (`[W, H]`)
  - `arrays.path`: relative or absolute path to `rig.npz`
  - `rgb.front.path`, `rgb.side.path`: two canonical rest-pose PNG/JPEG renders
- **`rig.npz`**: NumPy archive containing `vertices [V, 3]`, `faces [F, 3]`, `rest_local [N, 4, 4]`, `inverse_bind [J, 4, 4]`, `skin_indices [V, K]`, `skin_weights [V, K]`.

### Observation Manifest (`observations.json`)

```json
{
  "frames": [
    {
      "id": "frame_0000",
      "timestamp": 0.0,
      "views": {
        "front": { "image": "frames/front_0000.png", "camera": { "world_to_camera_cv": [...], "intrinsics": [...], "resolution": [512, 512] } },
        "side":  { "image": "frames/side_0000.png",  "camera": { "world_to_camera_cv": [...], "intrinsics": [...], "resolution": [512, 512] } }
      }
    }
  ]
}
```
*(In `--monocular --monocular-view side` mode, only the selected view is required per frame.)*

### Output (`predictions.json`)

With `--save-arrays`, outputs summary metrics (`sil_iou_mean`, `max_bone_length_drift_mm`, `ms_per_frame`) plus flattened per-frame skeletal arrays:
- `joint_rot_flat`: `[T, J, 3, 3]` local `SO(3)` joint rotations (`R_local = R_rest @ joint_rot`)
- `global_rot_flat`: `[T, 3, 3]` root world rotation
- `global_trans_flat`: `[T, 3]` metric world translation
- `joints_3d_world_flat`: `[T, J, 3]` recovered 3D joint positions

---

## License & Attributions

- **MoveDaRig (Code & Weights — Built with DINOv3)**: Released under the **[DINOv3 License](LICENSE.md)** (Meta Platforms, Inc. / Meta Platforms Ireland Limited), because MoveDaRig embeds a fine-tuned **DINOv3 ViT-S/16** backbone initialized from [`facebook/dinov3-vits16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) (Siméoni et al., *DINOv3*, [arXiv:2508.10104](https://arxiv.org/abs/2508.10104)). By using, modifying, or redistributing this repository or its weights, you agree to the terms of [LICENSE.md](LICENSE.md).
- **V-JEPA 2.1 ViT-B/16**: Meta AI ([`facebookresearch/vjepa2`](https://github.com/facebookresearch/vjepa2)), released under the **[MIT License](LICENSE_VJEPA2.txt)** (`Copyright (c) Meta Platforms, Inc. and affiliates.`).
- **Studio Demo Characters**: Wolf & Horse by [Quaternius](https://quaternius.com/) (CC0); Knight by [KayKit](https://kaylousberg.com/) (CC0).
- **Exotic Creature Benchmark Demos**: Centaur, Ogre, and Mech assets & AI-generated stereo benchmark clips from [AnyMove](https://github.com/patch-gg/anymove).
