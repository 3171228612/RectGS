#!/usr/bin/env python3
"""
FlowGS v2 vs DiffGS (DDPM) — Full 3D Generation Evaluation.

Metrics (standard from PointFlow / ShapeNet benchmarks):
  - COV-CD  (Coverage)        ↑  fraction of GT shapes matched
  - MMD-CD  (Min Match Dist)  ↓  quality of nearest matches
  - 1-NNA-CD                  →50%  distribution similarity
  - TMD     (diversity)       ↑  variety among generated samples
  - Speed   (s/sample)        ↓  latent generation wall-clock

Pipeline:
  1. Decode training latents through VAE  → GT reference point clouds
  2. Generate from FlowGS v2 (or v1)     → generated point clouds
  3. Generate from DDPM (DiffGS original) → generated point clouds
  4. Compute all metrics & print comparison table

Usage:
    # Full comparison (100 samples each, 8-step Heun for FlowGS)
    python eval_generation.py --n_samples 100 --method heun --n_steps 8

    # Quick sanity check
    python eval_generation.py --n_samples 20 --n_steps 4

    # Only FlowGS v2 (skip DDPM if already evaluated)
    python eval_generation.py --n_samples 100 --skip_ddpm --ddpm_ply_dir eval_ddpm
"""

import torch
import numpy as np
import json, os, time, warnings
from scipy.spatial import cKDTree as KDTree
from tqdm.auto import tqdm

# ============================================================
#  Point Cloud Utilities
# ============================================================

N_EVAL_POINTS = 2048


def normalize_pc(pts):
    centroid = pts.mean(axis=0)
    pts = pts - centroid
    scale = np.max(np.linalg.norm(pts, axis=1))
    if scale > 1e-8:
        pts = pts / scale
    return pts


def subsample_and_normalize(pts, n_points=N_EVAL_POINTS):
    if len(pts) > n_points:
        idx = np.random.choice(len(pts), n_points, replace=False)
        pts = pts[idx]
    elif len(pts) < n_points:
        idx = np.random.choice(len(pts), n_points, replace=True)
        pts = pts[idx]
    return normalize_pc(pts)


# ============================================================
#  Metrics
# ============================================================

def chamfer_distance(pc1, pc2):
    tree1 = KDTree(pc1)
    tree2 = KDTree(pc2)
    d1, _ = tree2.query(pc1)
    d2, _ = tree1.query(pc2)
    return np.mean(d1 ** 2) + np.mean(d2 ** 2)


def _cd_matrix(pcs_a, pcs_b, desc="CD matrix"):
    """Chamfer distance matrix [len(a), len(b)]."""
    n_a, n_b = len(pcs_a), len(pcs_b)
    mat = np.zeros((n_a, n_b))
    total = n_a * n_b
    with tqdm(total=total, desc=desc) as pbar:
        for i in range(n_a):
            for j in range(n_b):
                mat[i, j] = chamfer_distance(pcs_a[i], pcs_b[j])
                pbar.update(1)
    return mat


def compute_cov_mmd(gen_pcs, gt_pcs):
    """Coverage ↑ and MMD ↓."""
    mat = _cd_matrix(gen_pcs, gt_pcs, "COV/MMD")
    mmd = mat.min(axis=0).mean()
    nearest_gt = mat.argmin(axis=1)
    cov = len(set(nearest_gt.tolist())) / len(gt_pcs)
    return cov, mmd


def compute_1nna(gen_pcs, gt_pcs):
    """
    1-Nearest Neighbor Accuracy → closer to 50% means distributions match.
    >50% = generated distribution is farther from GT than GT is from itself.
    """
    all_pcs = gen_pcs + gt_pcs
    n_gen, n_gt = len(gen_pcs), len(gt_pcs)
    n = n_gen + n_gt
    labels = np.array([0] * n_gen + [1] * n_gt)

    mat = _cd_matrix(all_pcs, all_pcs, "1-NNA")
    np.fill_diagonal(mat, np.inf)

    nn_labels = labels[mat.argmin(axis=1)]
    acc_gen = (nn_labels[:n_gen] == 0).mean()
    acc_gt = (nn_labels[n_gen:] == 1).mean()
    return (acc_gen + acc_gt) / 2.0


def compute_tmd(gen_pcs, n_pairs=300):
    """Total Mutual Difference (diversity) ↑."""
    n = len(gen_pcs)
    if n < 2:
        return 0.0
    pairs = min(n_pairs, n * (n - 1) // 2)
    total = 0.0
    for _ in tqdm(range(pairs), desc="TMD"):
        i, j = np.random.choice(n, 2, replace=False)
        total += chamfer_distance(gen_pcs[i], gen_pcs[j])
    return total / pairs


# ============================================================
#  Decode latents → point clouds  (shared by GT / gen)
# ============================================================

def _decode_latents_to_pcs(model, latents, out_dir, label=""):
    """Decode latent vectors to normalized point clouds + save PLY."""
    from utils import pointcloud
    from convert import convert

    os.makedirs(out_dir, exist_ok=True)
    all_pcs = []
    batch = 10
    idx = 0

    for start in tqdm(range(0, len(latents), batch), desc=f"Decode {label}"):
        chunk = latents[start:start + batch].cuda()
        plane_features = model.vae_model.decode(chunk)
        for i in range(len(plane_features)):
            pf = plane_features[i].unsqueeze(0)
            with torch.no_grad():
                new_pc = pointcloud.create_pc_fast(
                    model.gs_model, pf, N=1024,
                    max_batch=2 ** 20, from_plane_features=True)
            new_pc_opt = pointcloud.pc_optimizer(
                model.gs_model, pf.detach(),
                new_pc.clone().detach().cuda())
            with torch.no_grad():
                pc_all = torch.cat([new_pc, new_pc_opt], dim=1)
                pts_raw = pc_all.reshape(-1, 3).cpu().numpy()
                all_pcs.append(subsample_and_normalize(pts_raw, N_EVAL_POINTS))

                pred_c, pred_g = model.gs_model.forward_with_plane_features(
                    pf, pc_all.reshape(1, -1, 3).float())
                g = torch.zeros(pts_raw.shape[0], 59).cpu()
                g[:, :3] = torch.from_numpy(pts_raw)
                g[:, 3:51] = pred_c[0].cpu()
                g[:, 51] = 2.9444
                g[:, 52:55] = 0.9 * torch.log(pred_g[0, :, 0:3]).cpu()
                g[:, 55:59] = pred_g[0, :, 3:7].cpu()
                convert(g.numpy(), f'{out_dir}/gaussian_{idx}.ply')
            idx += 1

    return all_pcs


# ============================================================
#  Build models
# ============================================================

def _build_vae_shell(specs, vae_ckpt):
    """Build model with VAE/GS loaded (no diffusion weights needed)."""
    task = specs.get('training_task', 'flowgs')
    if task == 'flowgs_distill':
        from models.flowgs_distill_combined import FlowGSDistillCombinedModel
        model = FlowGSDistillCombinedModel(specs=specs)
    elif task in ('flowgs', 'flowgs_e2e'):
        from models.flowgs_combined_model import FlowGSCombinedModel
        model = FlowGSCombinedModel(specs=specs)
    else:
        from models import CombinedModel
        model = CombinedModel(specs=specs)

    ckpt = torch.load(vae_ckpt, map_location='cpu')
    vae_state = {k: v for k, v in ckpt['state_dict'].items()
                 if k.startswith('gs_model.') or k.startswith('vae_model.')}
    model.load_state_dict(vae_state, strict=False)
    return model


def _load_diffusion_weights(model, ckpt_path, use_ema=True):
    """Load diffusion checkpoint + optionally apply EMA."""
    ckpt = torch.load(ckpt_path, map_location='cpu')
    sd = {}
    for k, v in ckpt['state_dict'].items():
        if k.startswith('diffusion_model.'):
            sd[k.replace('diffusion_model.', '', 1)] = v
    model.diffusion_model.load_state_dict(sd, strict=False)

    if use_ema and 'ema_shadow' in ckpt:
        n = 0
        for name, param in model.diffusion_model.model.named_parameters():
            if name in ckpt['ema_shadow']:
                param.data.copy_(ckpt['ema_shadow'][name])
                n += 1
        print(f"  Applied EMA ({n} keys)")
    return model


# ============================================================
#  Generate GT reference (decode training latents through VAE)
# ============================================================

def generate_gt(specs, vae_ckpt, n_gt, data_path):
    """Decode the first n_gt training latents as GT reference set."""
    print(f"\n>>> Generating GT reference ({n_gt} shapes)...")
    model = _build_vae_shell(specs, vae_ckpt).cuda().eval()

    from dataloader.modulation_loader import ModulationLoader
    dataset = ModulationLoader(data_path)
    latents = torch.stack([dataset[i]['latent'] for i in range(min(n_gt, len(dataset)))])

    gt_pcs = _decode_latents_to_pcs(model, latents, './eval_gt/', label='GT')
    print(f"  GT: {len(gt_pcs)} shapes decoded")
    del model
    torch.cuda.empty_cache()
    return gt_pcs


# ============================================================
#  Generate from FlowGS (v1 or v2)
# ============================================================

def generate_flowgs(specs, vae_ckpt, diff_ckpt, n_samples,
                    method='heun', n_steps=8):
    task = specs.get('training_task', 'flowgs')
    print(f"\n>>> Generating FlowGS ({task}, {method} x{n_steps})...")
    model = _build_vae_shell(specs, vae_ckpt)
    model = _load_diffusion_weights(model, diff_ckpt, use_ema=True)
    model = model.cuda().eval()

    t0 = time.time()
    with torch.no_grad():
        latents = model.diffusion_model.generate_unconditional(
            n_samples, method=method, n_steps=n_steps)
    latent_time = time.time() - t0

    out_dir = f'./eval_flowgs_{task}_{method}{n_steps}/'
    pcs = _decode_latents_to_pcs(model, latents, out_dir, label='FlowGS')
    print(f"  FlowGS: {len(pcs)} samples, latent gen: {latent_time:.2f}s "
          f"({latent_time / max(len(pcs), 1):.4f} s/sample)")
    del model
    torch.cuda.empty_cache()
    return pcs, latent_time


# ============================================================
#  Generate from DDPM (original DiffGS)
# ============================================================

def generate_ddpm(ddpm_specs, vae_ckpt, diff_ckpt, n_samples):
    print(f"\n>>> Generating DDPM ({n_samples} samples, DDIM)...")
    from models import CombinedModel
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CombinedModel.load_from_checkpoint(
            vae_ckpt, specs=ddpm_specs, strict=False)
        ckpt = torch.load(diff_ckpt, map_location='cpu')
        sd = {k.replace("diffusion_model.", ""): v
              for k, v in ckpt['state_dict'].items()}
        model.diffusion_model.load_state_dict(sd, strict=False)
    model = model.cuda().eval()

    t0 = time.time()
    with torch.no_grad():
        latents = model.diffusion_model.generate_unconditional(n_samples)
    latent_time = time.time() - t0

    pcs = _decode_latents_to_pcs(model, latents, './eval_ddpm/', label='DDPM')
    print(f"  DDPM: {len(pcs)} samples, latent gen: {latent_time:.2f}s "
          f"({latent_time / max(len(pcs), 1):.4f} s/sample)")
    del model
    torch.cuda.empty_cache()
    return pcs, latent_time


# ============================================================
#  Load pre-generated PLY files
# ============================================================

def load_pcs_from_dir(d, n_max=None):
    import trimesh
    pcs = []
    files = sorted([f for f in os.listdir(d) if f.endswith('.ply')])
    if n_max:
        files = files[:n_max]
    for f in tqdm(files, desc=f"Loading {d}"):
        mesh = trimesh.load(os.path.join(d, f))
        pts = np.array(mesh.vertices) if hasattr(mesh, 'vertices') else None
        if pts is not None and len(pts) > 0:
            pcs.append(subsample_and_normalize(pts, N_EVAL_POINTS))
    return pcs


# ============================================================
#  Main
# ============================================================

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="FlowGS v2 vs DDPM Evaluation")
    p.add_argument("--n_samples", type=int, default=100)
    p.add_argument("--n_gt", type=int, default=200,
                   help="Number of GT shapes to decode from training set")
    p.add_argument("--n_steps", type=int, default=8)
    p.add_argument("--method", default='heun', choices=['euler', 'heun'])

    p.add_argument("--skip_gt", action='store_true')
    p.add_argument("--skip_ddpm", action='store_true')
    p.add_argument("--skip_flowgs", action='store_true')
    p.add_argument("--skip_metrics", action='store_true',
                   help="Only generate, don't compute metrics")

    p.add_argument("--flowgs_specs", default="config/flowgs_distill/specs.json")
    p.add_argument("--flowgs_ckpt", default="config/flowgs_distill/epoch=9999.ckpt")
    p.add_argument("--ddpm_specs", default="config/stage2/specs.json")
    p.add_argument("--vae_ckpt", default="config/stage1/epoch=3599.ckpt")
    p.add_argument("--ddpm_ckpt", default="config/stage2/epoch=49999.ckpt")
    p.add_argument("--data_path", default="config/stage1/modulations")

    p.add_argument("--gt_dir", default="eval_gt")
    p.add_argument("--ddpm_dir", default="eval_ddpm")
    args = p.parse_args()

    np.random.seed(42)
    torch.manual_seed(42)

    print(f"\n{'=' * 65}")
    print(f"  FlowGS v2 vs DiffGS (DDPM)  —  Full Evaluation")
    print(f"  Samples: {args.n_samples}  |  GT: {args.n_gt}  |"
          f"  FlowGS: {args.method} x{args.n_steps}")
    print(f"{'=' * 65}")

    # ---- GT ----
    if not args.skip_gt:
        fg_specs = json.load(open(args.flowgs_specs))
        gt_pcs = generate_gt(fg_specs, args.vae_ckpt, args.n_gt, args.data_path)
    elif os.path.isdir(args.gt_dir):
        gt_pcs = load_pcs_from_dir(args.gt_dir, args.n_gt)
        print(f"  Loaded {len(gt_pcs)} GT from {args.gt_dir}")
    else:
        gt_pcs = []

    # ---- FlowGS v2 ----
    fg_time = 0
    if not args.skip_flowgs:
        fg_specs = json.load(open(args.flowgs_specs))
        fg_pcs, fg_time = generate_flowgs(
            fg_specs, args.vae_ckpt, args.flowgs_ckpt,
            args.n_samples, args.method, args.n_steps)
    else:
        d = f'eval_flowgs_flowgs_distill_{args.method}{args.n_steps}'
        fg_pcs = load_pcs_from_dir(d, args.n_samples) if os.path.isdir(d) else []
        print(f"  Loaded {len(fg_pcs)} FlowGS from {d}")

    # ---- DDPM ----
    dd_time = 0
    if not args.skip_ddpm:
        dd_specs = json.load(open(args.ddpm_specs))
        dd_pcs, dd_time = generate_ddpm(
            dd_specs, args.vae_ckpt, args.ddpm_ckpt, args.n_samples)
    elif os.path.isdir(args.ddpm_dir):
        dd_pcs = load_pcs_from_dir(args.ddpm_dir, args.n_samples)
        print(f"  Loaded {len(dd_pcs)} DDPM from {args.ddpm_dir}")
    else:
        dd_pcs = []

    if args.skip_metrics:
        print("\n  Skipping metrics (--skip_metrics). PLY files saved.")
        exit(0)

    # ---- Metrics ----
    results = {}

    if fg_pcs:
        print("\n>>> FlowGS metrics...")
        tmd_fg = compute_tmd(fg_pcs)
        results['fg_tmd'] = tmd_fg
        if gt_pcs:
            n_eval = min(len(fg_pcs), len(gt_pcs))
            cov_fg, mmd_fg = compute_cov_mmd(fg_pcs[:n_eval], gt_pcs[:n_eval])
            nna_fg = compute_1nna(fg_pcs[:n_eval], gt_pcs[:n_eval])
            results.update(fg_cov=cov_fg, fg_mmd=mmd_fg, fg_1nna=nna_fg)

    if dd_pcs:
        print("\n>>> DDPM metrics...")
        tmd_dd = compute_tmd(dd_pcs)
        results['dd_tmd'] = tmd_dd
        if gt_pcs:
            n_eval = min(len(dd_pcs), len(gt_pcs))
            cov_dd, mmd_dd = compute_cov_mmd(dd_pcs[:n_eval], gt_pcs[:n_eval])
            nna_dd = compute_1nna(dd_pcs[:n_eval], gt_pcs[:n_eval])
            results.update(dd_cov=cov_dd, dd_mmd=mmd_dd, dd_1nna=nna_dd)

    # ---- Print Table ----
    W = 18
    print(f"\n{'=' * 70}")
    print(f"  RESULTS  (N_gen={args.n_samples}, N_gt={len(gt_pcs)})")
    print(f"{'=' * 70}")
    print(f"{'Metric':<25} {'FlowGS v2':>{W}} {'DDPM':>{W}}")
    print(f"{'-' * 61}")

    def _fmt(key, label, fmt_str=".6f", better="↓"):
        fg_val = results.get(f'fg_{key}', None)
        dd_val = results.get(f'dd_{key}', None)
        fg_s = f"{fg_val:{fmt_str}}" if fg_val is not None else "—"
        dd_s = f"{dd_val:{fmt_str}}" if dd_val is not None else "—"
        print(f"{label:<25} {fg_s:>{W}} {dd_s:>{W}}")

    _fmt('cov',  'COV-CD ↑')
    _fmt('mmd',  'MMD-CD ↓')
    _fmt('1nna', '1-NNA-CD →50%')
    _fmt('tmd',  'TMD (diversity) ↑')

    n_fg = max(len(fg_pcs), 1)
    n_dd = max(len(dd_pcs), 1)
    fg_spd = f"{fg_time / n_fg:.4f}" if fg_time > 0 else "—"
    dd_spd = f"{dd_time / n_dd:.4f}" if dd_time > 0 else "—"
    print(f"{'Latent s/sample ↓':<25} {fg_spd:>{W}} {dd_spd:>{W}}")

    if fg_time > 0 and dd_time > 0:
        speedup = (dd_time / n_dd) / (fg_time / n_fg)
        print(f"{'Speedup':<25} {f'{speedup:.1f}x':>{W}} {'1.0x':>{W}}")

    print(f"{'=' * 70}")
    print(f"\nInterpretation:")
    print(f"  COV ↑  = how many GT shapes are 'covered' by generated shapes")
    print(f"  MMD ↓  = average quality of nearest match to each GT shape")
    print(f"  1-NNA →50% = distribution similarity (50% = identical distributions)")
    print(f"  TMD ↑  = diversity among generated samples")
    print(f"  Speedup = DDPM time / FlowGS time per sample\n")

    # Save results JSON
    results['fg_time'] = fg_time
    results['dd_time'] = dd_time
    results['n_samples'] = args.n_samples
    results['n_gt'] = len(gt_pcs)
    results['flowgs_method'] = f"{args.method}_{args.n_steps}"
    with open('eval_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to eval_results.json")
