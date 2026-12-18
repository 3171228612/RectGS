#!/usr/bin/env python3
"""
DDIM baseline at various step counts — the critical "Why not just use fewer DDIM steps?" experiment.

Evaluates the pretrained DDPM teacher using DDIM with {8, 16, 50, 100, 200, 1000} steps,
comparing against FlowGS at 8 Heun steps (16 NFE).

Usage:
    python eval_ddim_baseline.py --flowgs_ckpt config/flowgs_distill/epoch=3499.ckpt --n 500
"""

import torch
import numpy as np
import json, os, time, warnings, argparse
from scipy.linalg import sqrtm


def frechet_distance(mu1, s1, mu2, s2):
    diff = mu1 - mu2
    covmean = sqrtm(s1 @ s2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(s1 + s2 - 2 * covmean))


def compute_fd(f1, f2):
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1 = np.cov(f1, rowvar=False)
    s2 = np.cov(f2, rowvar=False)
    return frechet_distance(mu1, s1, mu2, s2)


def l2_cov_mmd(gen, ref):
    aa = (gen ** 2).sum(1, keepdims=True)
    bb = (ref ** 2).sum(1, keepdims=True)
    mat = aa + bb.T - 2 * gen @ ref.T
    mmd = mat.min(axis=0).mean()
    nearest = mat.argmin(axis=1)
    cov = len(set(nearest.tolist())) / len(ref)
    return cov, mmd


def load_training_latents(data_path, n):
    from dataloader.modulation_loader import ModulationLoader
    ds = ModulationLoader(data_path)
    out = [ds[i]['latent'].numpy() for i in range(min(n, len(ds)))]
    return np.stack(out)


def generate_ddim(ddpm_specs_path, vae_ckpt, ddpm_ckpt, n, ddim_steps):
    """Generate latents with DDPM using DDIM at specified step count."""
    specs = json.load(open(ddpm_specs_path))
    from models.diffusion import DiffusionModel
    from models.archs.diffusion_arch import DiffusionNet

    diff_specs = specs.get("diffusion_model_specs", {})
    diffusion_specs = specs.get("diffusion_specs", {})

    diffusion_specs['sampling_timesteps'] = ddim_steps
    diffusion_specs['ddim_sampling_eta'] = 0.0

    net = DiffusionNet(**diff_specs)
    model = DiffusionModel(model=net, **diffusion_specs).cuda().eval()

    ckpt = torch.load(ddpm_ckpt, map_location='cpu')
    sd = {k.replace("diffusion_model.", ""): v
          for k, v in ckpt['state_dict'].items()
          if k.startswith("diffusion_model.")}
    model.load_state_dict(sd, strict=False)

    t0 = time.time()
    with torch.no_grad():
        # Use ddim_sample directly (compatible with both old and new DiffusionModel)
        latents, _ = model.ddim_sample(
            dim=model.model.dim_in_out, batch_size=n, traj=False, cond=None)
    elapsed = time.time() - t0

    del model
    torch.cuda.empty_cache()
    return latents.cpu().numpy(), elapsed


def generate_flowgs(specs_path, ckpt_path, n, method='heun', n_steps=8):
    specs = json.load(open(specs_path))
    from models.flowgs_distill_combined import FlowGSDistillCombinedModel
    model = FlowGSDistillCombinedModel(specs=specs)

    ckpt = torch.load(ckpt_path, map_location='cpu')
    sd = {k.replace('diffusion_model.', '', 1): v
          for k, v in ckpt['state_dict'].items()
          if k.startswith('diffusion_model.')}
    model.diffusion_model.load_state_dict(sd, strict=False)

    if 'ema_shadow' in ckpt:
        cnt = 0
        for name, param in model.diffusion_model.model.named_parameters():
            if name in ckpt['ema_shadow']:
                param.data.copy_(ckpt['ema_shadow'][name])
                cnt += 1
        print(f"    EMA applied ({cnt} params)")

    model = model.cuda().eval()
    t0 = time.time()
    with torch.no_grad():
        latents = model.diffusion_model.generate_unconditional(
            n, method=method, n_steps=n_steps)
    elapsed = time.time() - t0
    del model
    torch.cuda.empty_cache()
    return latents.cpu().numpy(), elapsed


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--flowgs_specs", default="config/flowgs_distill/specs.json")
    p.add_argument("--flowgs_ckpt", required=True)
    p.add_argument("--ddpm_specs", default="config/stage2/specs.json")
    p.add_argument("--vae_ckpt", default="config/stage1/epoch=3599.ckpt")
    p.add_argument("--ddpm_ckpt", default="config/stage2/epoch=49999.ckpt")
    p.add_argument("--data_path", default="config/stage1/modulations")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--ddim_steps", default="8,16,50,100,200,1000",
                   help="Comma-separated DDIM step counts")
    args = p.parse_args()

    np.random.seed(42)
    torch.manual_seed(42)

    ddim_steps_list = [int(x) for x in args.ddim_steps.split(",")]

    print(f"\n{'='*70}")
    print(f"  DDIM Baseline Experiment (N={args.n})")
    print(f"  DDIM steps: {ddim_steps_list}")
    print(f"{'='*70}\n")

    ref = load_training_latents(args.data_path, args.n)
    print(f"Reference: {ref.shape[0]} training latents, dim={ref.shape[1]}\n")

    results = {}

    # FlowGS 8-step (our method)
    print(">> FlowGS (Heun x8, 16 NFE)...")
    fg, fg_t = generate_flowgs(args.flowgs_specs, args.flowgs_ckpt, args.n)
    fg_cov, fg_mmd = l2_cov_mmd(fg, ref)
    fg_fd = compute_fd(fg, ref)
    results['FlowGS-8'] = {
        'nfe': 16, 'cov': fg_cov, 'mmd': float(fg_mmd),
        'fd': fg_fd, 'time': fg_t
    }
    print(f"   COV={fg_cov:.4f}  MMD={fg_mmd:.2f}  FD={fg_fd:.2f}  time={fg_t:.2f}s\n")

    # DDIM at various steps
    for steps in ddim_steps_list:
        nfe = steps  # DDIM: 1 NFE per step
        print(f">> DDIM ({steps} steps, {nfe} NFE)...")
        dd, dd_t = generate_ddim(
            args.ddpm_specs, args.vae_ckpt, args.ddpm_ckpt, args.n, steps)
        dd_cov, dd_mmd = l2_cov_mmd(dd, ref)
        dd_fd = compute_fd(dd, ref)
        results[f'DDIM-{steps}'] = {
            'nfe': nfe, 'cov': dd_cov, 'mmd': float(dd_mmd),
            'fd': dd_fd, 'time': dd_t
        }
        print(f"   COV={dd_cov:.4f}  MMD={dd_mmd:.2f}  FD={dd_fd:.2f}  time={dd_t:.2f}s\n")

    # Summary table
    print(f"\n{'='*80}")
    print(f"{'Method':<18} {'NFE':>6} {'L2-COV↑':>10} {'L2-MMD↓':>10} {'FD↓':>10} {'Time(s)':>10}")
    print(f"{'-'*80}")
    for name, r in results.items():
        print(f"{name:<18} {r['nfe']:>6} {r['cov']:>10.4f} {r['mmd']:>10.2f} "
              f"{r['fd']:>10.2f} {r['time']:>10.2f}")
    print(f"{'='*80}")

    out_path = "eval_ddim_baseline_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out_path}")
