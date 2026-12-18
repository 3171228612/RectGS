#!/usr/bin/env python3
"""
FlowGS multi-method evaluation script.

Compares FlowGSDistill under different sampling strategies:
  - 1-NFE direct prediction
  - Euler 2/4/8 steps
  - Heun  2/4/8 steps (2x NFE per step)

Also compares against DDIM baseline at various step counts.

Usage:
    python eval_flowgs.py \
        --flowgs_ckpt config/flowgs_distill/epoch=9999.ckpt \
        --n 500

    # Only FlowGS methods, skip DDIM:
    python eval_flowgs.py \
        --flowgs_ckpt config/flowgs_distill/epoch=9999.ckpt \
        --n 500 --skip_ddim

    # Single method quick test:
    python eval_flowgs.py \
        --flowgs_ckpt config/flowgs_distill/epoch=9999.ckpt \
        --n 500 --method 1nfe
"""

import torch
import numpy as np
import json, os, time, warnings, argparse
from scipy.linalg import sqrtm


# ------------------------------------------------------------------ #
#  Metrics
# ------------------------------------------------------------------ #

def frechet_distance(mu1, s1, mu2, s2):
    diff = mu1 - mu2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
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


# ------------------------------------------------------------------ #
#  Data loading
# ------------------------------------------------------------------ #

def load_training_latents(data_path, n):
    from dataloader.modulation_loader import ModulationLoader
    ds = ModulationLoader(data_path)
    out = [ds[i]['latent'].numpy() for i in range(min(n, len(ds)))]
    return np.stack(out)


# ------------------------------------------------------------------ #
#  FlowGS generation
# ------------------------------------------------------------------ #

def load_flowgs_model(specs_path, ckpt_path):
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
    else:
        print("    No EMA shadow found, using raw weights")

    return model.cuda().eval()


def generate_flowgs(model, n, method, n_steps):
    t0 = time.time()
    with torch.no_grad():
        latents = model.diffusion_model.generate_unconditional(
            n, method=method, n_steps=n_steps)
    elapsed = time.time() - t0
    return latents.cpu().numpy(), elapsed


# ------------------------------------------------------------------ #
#  DDIM generation
# ------------------------------------------------------------------ #

def generate_ddim(ddpm_specs_path, ddpm_ckpt, n, ddim_steps):
    specs = json.load(open(ddpm_specs_path))
    from models.diffusion import DiffusionModel
    from models.archs.diffusion_arch import DiffusionNet

    diff_specs = specs.get("diffusion_model_specs", {})
    diffusion_specs = specs.get("diffusion_specs", {})
    diffusion_specs['sampling_timesteps'] = ddim_steps
    diffusion_specs['ddim_sampling_eta'] = 0.0

    net = DiffusionNet(**diff_specs)
    dm = DiffusionModel(model=net, **diffusion_specs).cuda().eval()

    ckpt = torch.load(ddpm_ckpt, map_location='cpu')
    sd = {k.replace("diffusion_model.", ""): v
          for k, v in ckpt['state_dict'].items()
          if k.startswith("diffusion_model.")}
    dm.load_state_dict(sd, strict=False)

    t0 = time.time()
    with torch.no_grad():
        latents, _ = dm.ddim_sample(
            dim=dm.model.dim_in_out, batch_size=n, traj=False, cond=None)
    elapsed = time.time() - t0

    del dm
    torch.cuda.empty_cache()
    return latents.cpu().numpy(), elapsed


# ------------------------------------------------------------------ #
#  Main
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="FlowGS multi-method evaluation")
    p.add_argument("--flowgs_specs",  default="config/flowgs_distill/specs.json")
    p.add_argument("--flowgs_ckpt",   required=True)
    p.add_argument("--ddpm_specs",    default="config/stage2/specs.json")
    p.add_argument("--ddpm_ckpt",     default="config/stage2/epoch=49999.ckpt")
    p.add_argument("--data_path",     default="config/stage1/modulations")
    p.add_argument("--n",             type=int, default=500)
    p.add_argument("--method",        default=None,
                   help="Single method to run: 1nfe | euler | heun. "
                        "If omitted, runs the full comparison suite.")
    p.add_argument("--steps",         type=int, default=None,
                   help="Number of steps (only used when --method is set)")
    p.add_argument("--skip_ddim",     action='store_true',
                   help="Skip DDIM baseline (saves time)")
    p.add_argument("--out",           default="eval_flowgs_results.json")
    args = p.parse_args()

    np.random.seed(42)
    torch.manual_seed(42)

    # ---- Reference latents ----------------------------------------- #
    print(f"\n{'='*70}")
    print(f"  FlowGS Evaluation  (N={args.n})")
    print(f"{'='*70}\n")

    ref = load_training_latents(args.data_path, args.n)
    print(f"Reference: {ref.shape[0]} training latents, dim={ref.shape[1]}\n")

    results = {}

    # ---- Build FlowGS model once ------------------------------------ #
    print("Loading FlowGSDistill model...")
    fg_model = load_flowgs_model(args.flowgs_specs, args.flowgs_ckpt)
    print()

    def run_fg(label, method, n_steps, nfe):
        print(f">> {label} ({method}, {n_steps} steps, {nfe} NFE)...")
        latents, t = generate_flowgs(fg_model, args.n, method, n_steps)
        cov, mmd = l2_cov_mmd(latents, ref)
        fd = compute_fd(latents, ref)
        results[label] = {'method': method, 'steps': n_steps, 'nfe': nfe,
                          'cov': float(cov), 'mmd': float(mmd),
                          'fd': float(fd), 'time': float(t)}
        print(f"   COV={cov:.4f}  MMD={mmd:.2f}  FD={fd:.2f}  time={t:.2f}s\n")

    if args.method is not None:
        # ---- Single method mode ------------------------------------ #
        n_steps = args.steps if args.steps is not None else 8
        if args.method == '1nfe':
            nfe = 1
        elif args.method == 'heun':
            nfe = n_steps * 2
        else:
            nfe = n_steps
        run_fg(f"FlowGS-{args.method}-{n_steps}step", args.method, n_steps, nfe)
    else:
        # ---- Full comparison suite --------------------------------- #
        # 1-NFE direct
        run_fg("FlowGS-1NFE",     '1nfe',  1, 1)

        # Euler: 2 / 4 / 8 steps
        for s in [2, 4, 8]:
            run_fg(f"FlowGS-Euler-{s}", 'euler', s, s)

        # Heun: 2 / 4 / 8 steps  (each step = 2 NFE)
        for s in [2, 4, 8]:
            run_fg(f"FlowGS-Heun-{s}",  'heun',  s, s * 2)

    # ---- DDIM baselines -------------------------------------------- #
    if not args.skip_ddim and args.method is None:
        for steps in [8, 16, 50, 100, 200]:
            nfe = steps
            print(f">> DDIM ({steps} steps, {nfe} NFE)...")
            dd, dd_t = generate_ddim(
                args.ddpm_specs, args.ddpm_ckpt, args.n, steps)
            cov, mmd = l2_cov_mmd(dd, ref)
            fd = compute_fd(dd, ref)
            results[f'DDIM-{steps}'] = {
                'method': 'ddim', 'steps': steps, 'nfe': nfe,
                'cov': float(cov), 'mmd': float(mmd),
                'fd': float(fd), 'time': float(dd_t)
            }
            print(f"   COV={cov:.4f}  MMD={mmd:.2f}  FD={fd:.2f}  time={dd_t:.2f}s\n")

    # ---- Summary table --------------------------------------------- #
    print(f"\n{'='*85}")
    print(f"{'Method':<22} {'NFE':>5} {'COV↑':>10} {'MMD↓':>10} {'FD↓':>10} {'Time(s)':>10}")
    print(f"{'-'*85}")
    for name, r in results.items():
        print(f"{name:<22} {r['nfe']:>5} {r['cov']:>10.4f} "
              f"{r['mmd']:>10.2f} {r['fd']:>10.2f} {r['time']:>10.2f}")
    print(f"{'='*85}")

    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {args.out}")

