#!/usr/bin/env python3
"""
Lightweight latent-space evaluation — no PLY, no decoding, seconds to run.

Compares the DISTRIBUTION of generated latents vs training latents.
Since both methods share the same VAE decoder, latent quality ≈ output quality.

Metrics:
  - L2-MMD   (latent-space MMD using L2 distance)    ↓
  - L2-COV   (latent-space coverage)                  ↑
  - FD       (Frechet Distance, like FID but on latents) ↓
  - Speed    (latent generation wall-clock)

Usage:
    python eval_latent.py --ckpt config/flowgs_distill/epoch=500.ckpt --n 500
    python eval_latent.py --ckpt config/flowgs_distill/epoch=500.ckpt --compare_ddpm
"""

import torch
import numpy as np
import json, os, time, warnings

# ============================================================
#  Frechet Distance (same math as FID, but on raw latents)
# ============================================================

def frechet_distance(mu1, sigma1, mu2, sigma2):
    """Frechet Distance between two Gaussians."""
    diff = mu1 - mu2
    from scipy.linalg import sqrtm
    covmean = sqrtm(sigma1 @ sigma2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(sigma1 + sigma2 - 2 * covmean))


def compute_fd(feats1, feats2):
    mu1, mu2 = feats1.mean(0), feats2.mean(0)
    s1 = np.cov(feats1, rowvar=False)
    s2 = np.cov(feats2, rowvar=False)
    return frechet_distance(mu1, s1, mu2, s2)


# ============================================================
#  L2-based COV / MMD (fast, no point cloud needed)
# ============================================================

def l2_matrix(a, b):
    """Pairwise L2 distance² matrix [N, M]."""
    # a: [N, D], b: [M, D]
    aa = (a ** 2).sum(1, keepdims=True)
    bb = (b ** 2).sum(1, keepdims=True)
    return aa + bb.T - 2 * a @ b.T


def compute_l2_cov_mmd(gen, ref):
    mat = l2_matrix(gen, ref)
    mmd = mat.min(axis=0).mean()
    nearest = mat.argmin(axis=1)
    cov = len(set(nearest.tolist())) / len(ref)
    return cov, mmd


# ============================================================
#  Generate latents
# ============================================================

def generate_latents(specs_path, ckpt_path, n, method='heun', n_steps=8):
    specs = json.load(open(specs_path))
    task = specs.get('training_task', 'flowgs')

    if task == 'flowgs_distill':
        from models.flowgs_distill_combined import FlowGSDistillCombinedModel
        model = FlowGSDistillCombinedModel(specs=specs)
    else:
        from models.flowgs_combined_model import FlowGSCombinedModel
        model = FlowGSCombinedModel(specs=specs)

    ckpt = torch.load(ckpt_path, map_location='cpu')
    sd = {k.replace('diffusion_model.', '', 1): v
          for k, v in ckpt['state_dict'].items()
          if k.startswith('diffusion_model.')}
    model.diffusion_model.load_state_dict(sd, strict=False)

    if 'ema_shadow' in ckpt:
        for name, param in model.diffusion_model.model.named_parameters():
            if name in ckpt['ema_shadow']:
                param.data.copy_(ckpt['ema_shadow'][name])
        print(f"  EMA applied")

    model = model.cuda().eval()

    t0 = time.time()
    with torch.no_grad():
        latents = model.diffusion_model.generate_unconditional(
            n, method=method, n_steps=n_steps)
    elapsed = time.time() - t0

    del model
    torch.cuda.empty_cache()
    return latents.cpu().numpy(), elapsed


def generate_ddpm_latents(specs_path, vae_ckpt, diff_ckpt, n):
    from models import CombinedModel
    specs = json.load(open(specs_path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CombinedModel.load_from_checkpoint(
            vae_ckpt, specs=specs, strict=False)
        ckpt = torch.load(diff_ckpt, map_location='cpu')
        sd = {k.replace('diffusion_model.', ''): v
              for k, v in ckpt['state_dict'].items()}
        model.diffusion_model.load_state_dict(sd, strict=False)
    model = model.cuda().eval()

    t0 = time.time()
    with torch.no_grad():
        latents = model.diffusion_model.generate_unconditional(n)
    elapsed = time.time() - t0

    del model
    torch.cuda.empty_cache()
    return latents.cpu().numpy(), elapsed


def load_training_latents(data_path, n):
    from dataloader.modulation_loader import ModulationLoader
    ds = ModulationLoader(data_path)
    out = []
    for i in range(min(n, len(ds))):
        out.append(ds[i]['latent'].numpy())
    return np.stack(out)


# ============================================================
#  Main
# ============================================================

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--specs", default="config/flowgs_distill/specs.json")
    p.add_argument("--ckpt", required=True, help="FlowGS checkpoint")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--method", default="heun")
    p.add_argument("--n_steps", type=int, default=8)
    p.add_argument("--data_path", default="config/stage1/modulations")

    p.add_argument("--compare_ddpm", action="store_true")
    p.add_argument("--ddpm_specs", default="config/stage2/specs.json")
    p.add_argument("--vae_ckpt", default="config/stage1/epoch=3599.ckpt")
    p.add_argument("--ddpm_ckpt", default="config/stage2/epoch=49999.ckpt")
    args = p.parse_args()

    np.random.seed(42)
    torch.manual_seed(42)

    print(f"\n  Latent-Space Evaluation  (N={args.n})")
    print(f"  FlowGS: {args.method} x{args.n_steps}")

    # Reference: training latents
    ref = load_training_latents(args.data_path, args.n)
    print(f"  Reference: {ref.shape[0]} training latents, dim={ref.shape[1]}")

    # FlowGS
    fg, fg_t = generate_latents(
        args.specs, args.ckpt, args.n, args.method, args.n_steps)
    print(f"  FlowGS: {fg.shape[0]} latents in {fg_t:.2f}s "
          f"({fg_t/fg.shape[0]:.4f} s/sample)")

    fg_cov, fg_mmd = compute_l2_cov_mmd(fg, ref)
    fg_fd = compute_fd(fg, ref)

    # DDPM (optional)
    dd_cov = dd_mmd = dd_fd = dd_t = None
    if args.compare_ddpm:
        dd, dd_t = generate_ddpm_latents(
            args.ddpm_specs, args.vae_ckpt, args.ddpm_ckpt, args.n)
        print(f"  DDPM: {dd.shape[0]} latents in {dd_t:.2f}s "
              f"({dd_t/dd.shape[0]:.4f} s/sample)")
        dd_cov, dd_mmd = compute_l2_cov_mmd(dd, ref)
        dd_fd = compute_fd(dd, ref)

    # Print
    W = 16
    print(f"\n{'=' * 58}")
    print(f"{'Metric':<26} {'FlowGS v2':>{W}} {'DDPM':>{W}}")
    print(f"{'-' * 58}")

    def _r(v, fmt=".4f"):
        return f"{v:{fmt}}" if v is not None else "—"

    print(f"{'L2-COV ↑':<26} {_r(fg_cov):>{W}} {_r(dd_cov):>{W}}")
    print(f"{'L2-MMD ↓':<26} {_r(fg_mmd):>{W}} {_r(dd_mmd):>{W}}")
    print(f"{'FD (Frechet Dist) ↓':<26} {_r(fg_fd, '.2f'):>{W}} {_r(dd_fd, '.2f'):>{W}}")
    print(f"{'Latent s/sample ↓':<26} {fg_t/args.n:{W}.4f}"
          f" {_r(dd_t/args.n if dd_t else None):>{W}}")
    if dd_t:
        spd = (dd_t / args.n) / (fg_t / args.n)
        print(f"{'Speedup':<26} {f'{spd:.1f}x':>{W}} {'1.0x':>{W}}")
    print(f"{'=' * 58}\n")
