# RectGS: Ultra-Few-Step 3D Gaussian Splatting Generation via Cross-Framework SNR-Aligned Flow Matching Distillation

**Wuyang Luan**<sup>1</sup>, **Junhui Li**<sup>2,*</sup>  
<sup>1</sup>School of Artificial Intelligence, Jilin University, Changchun 130012, China  
<sup>2</sup>College of Computer Science, Chongqing University, Chongqing 400044, China  
<sup>*</sup>Corresponding author: `junhuili@stu.edu.cn`

![RectGS Pipeline Overview](assets/fig_overview.png)

## Overview

**RectGS** is an optimal-transport flow matching replacement for the 1,000-step Stage-2 latent DDPM of DiffGS that keeps the pretrained Stage-1 Gaussian VAE strictly frozen. Combining closed-form signal-to-noise ratio (SNR) matching with clean-latent ($x_0$) prediction, Min-SNR-$\gamma$ weighting, EMA trajectory consistency regularization, and brief single-step self-distillation (**RectGS-1Step**), RectGS generates high-fidelity 3DGS assets in **1–4 function evaluations (NFE)**.

### Key Contributions & Verified Results

- **DiffGS Codebase Audit & Bug Fixes (`models/diffusion.py`)**: Uncovers and repairs four compounding sampling bugs in released DiffGS fast samplers (`predict_noise_from_start` sign inversion, default `clip_denoised=True` clamping unbounded 3DGS latents to $[-1, 1]$, off-by-one `alphas_cumprod_prev` mismatch, and truncated `linspace` timestep grid).
- **Exact Cross-Framework SNR Alignment (Proposition 1)**: Equates continuous linear-FM and discrete cosine DDPM SNRs in closed form ($\bar{\alpha}_{\text{target}}(t) = (1-t)^2 / ((1-t)^2 + t^2)$), proving Bayes-optimal MMSE target equivalence to the frozen DDPM teacher.
- **Ultra-Few-Step Fidelity & Efficiency**:
  - **Up to $28.8\times$ lower 2-NFE latent FD** than corrected DDIM on ShapeNet Chair (4.94 vs. 142.45).
  - **Matches the 1,000-step DDPM teacher within $3.3\%$** in $512 \times 512$ multi-view rendered FID at 4 NFE (63.26 vs. 61.22), achieving optimal 3D point-cloud 1-NNA-CD = **0.500**.
  - **Up to $1{,}054\times$ Stage-2 batch speedup** on a single NVIDIA RTX 4090 GPU (0.06 ms/shape vs. 62.44 ms/shape).

---

## Environment Setup

```bash
conda env create -f environment.yaml
conda activate diffgs
```

---

## Repository Layout

```text
RectGS_GitHub/
├── assets/fig_overview.png               # Pipeline architecture diagram
├── config/
│   ├── flowgs_distill/specs.json         # RectGS training config (Chair)
│   ├── flowgs_distill_airplane/          # RectGS training config (Airplane)
│   ├── flowgs_distill_car/               # RectGS training config (Car)
│   ├── flowgs/                           # Pure FM ablation config
│   ├── stage1*/                          # Frozen Stage-1 Gaussian VAE configs
│   └── stage2*/                          # Stage-2 DDPM teacher configs
├── dataloader/                           # Latent, point-cloud, and 3DGS loaders
├── diff_utils/, utils/                   # Octree extraction, rendering, CD/MMD/COV/FD metrics
├── models/
│   ├── flow_matching_distill.py          # RectGS core: x0-pred + Min-SNR + SNR-aligned distill + consistency
│   ├── flow_matching.py                  # Pure FM baseline (no distillation)
│   ├── flowgs_distill_combined.py        # Training wrapper for RectGS
│   ├── diffusion.py                      # DDPM teacher & corrected DiffGS sampler audit
│   └── autoencoder.py, archs/            # Frozen Stage-1 Gaussian VAE & CausalTransformer backbone
├── tools/
│   ├── finetune_1step.py                 # Brief 400-epoch self-distillation (RectGS-1Step)
│   ├── train_ddpm_distill_baseline.py    # Controlled DDPMDistill+EMA baseline
│   ├── eval_dpm_solver.py                # DPM-Solver++ evaluation
│   ├── compute_seed_stats.py             # 3-seed mean/std aggregation
│   └── eval_render_fid_hi.py             # Multi-view rendered FID/KID evaluation
├── train.py, train_all.sh                # Stage-wise training entry points
├── extract_latents.py                    # Pre-extract frozen Stage-1 VAE latents
└── eval_latent.py, eval_flowgs.py, eval_full.py, eval_render_fid.py, eval_ddim_baseline.py
```

---

## Reproducing the Main Results

1. **Stage 1 (Gaussian VAE)** — train or load official frozen DiffGS Stage-1 checkpoints:
   ```bash
   python train.py -e config/stage1
   ```
2. **Pre-extract Stage-1 Latents**:
   ```bash
   python extract_latents.py -e config/stage1
   ```
3. **Stage-2 DDPM Teacher**:
   ```bash
   python train.py -e config/stage2
   ```
4. **RectGS Flow Matching Distillation** (Phase-2 EMA trajectory consistency activates automatically at $0.30 E$):
   ```bash
   python train.py -e config/flowgs_distill
   ```
5. **Single-Step Self-Distillation (`RectGS-1Step`, 400 epochs)**:
   ```bash
   python tools/finetune_1step.py
   ```
6. **Multi-Domain Evaluation (Latent, 512×512 Rendered Views, and 3D Point-Cloud Chamfer Metrics)**:
   ```bash
   python eval_flowgs.py -e config/flowgs_distill --sampler euler --steps 4 --seed 0
   python eval_render_fid.py
   python eval_full.py
   ```

---

## Citation

If you find this repository helpful in your research, please cite:

```bibtex
@article{luan2026rectgs,
  title   = {RectGS: Ultra-Few-Step 3D Gaussian Splatting Generation via Cross-Framework SNR-Aligned Flow Matching Distillation},
  author  = {Luan, Wuyang and Li, Junhui},
  journal = {Neurocomputing},
  year    = {2026},
  note    = {Submitted manuscript}
}
```

## Acknowledgements

This codebase builds upon [DiffGS](https://github.com/ZhouJiahui-bit/DiffGS), [ShapeNet](https://shapenet.org/), and [ShapeSplat](https://github.com/qimaqi/ShapeSplat-Gaussian_MAE). We thank the authors for releasing their codebases and datasets.
