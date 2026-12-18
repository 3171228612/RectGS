#!/usr/bin/env python3
"""
FlowGS v2 vs DiffGS (DDPM) — Complete Evaluation.

Produces a paper-ready table with ALL metrics:
  Latent:      L2-COV ↑, L2-MMD ↓, FD (Frechet Distance) ↓
  Point Cloud: COV-CD ↑, MMD-CD ↓, 1-NNA-CD →50%
  Speed:       s/sample, Speedup

Key features:
  - Incremental caching: each batch of 10 samples is appended to disk
    immediately, so interrupted runs resume from where they left off.
  - --fast_decode: skip pc_optimizer (~30% faster per sample)
  - --pc_steps: choose which step counts get expensive PC decoding
    (latent metrics are computed for ALL --steps regardless)

Usage:
    python -u eval_full.py \
        --flowgs_ckpt config/flowgs_distill/epoch=3499.ckpt \
        --steps 8,4,2 --pc_steps 4 \
        --n_samples 50 --n_gt 50 \
        --fast_decode --compare_ddpm
"""

import torch
import numpy as np
import json, os, sys, io, time, warnings, contextlib
from scipy.linalg import sqrtm
from tqdm.auto import tqdm

CACHE_DIR = "eval_cache"
N_EVAL_POINTS = 2048


# ================================================================
#  Utility: suppress stdout from pc_optimizer / create_pc_fast
# ================================================================

@contextlib.contextmanager
def suppress_stdout():
    old = sys.stdout
    sys.stdout = io.StringIO()
    try:
        yield
    finally:
        sys.stdout = old


# ================================================================
#  Point Cloud helpers
# ================================================================

def normalize_pc(pts):
    c = pts.mean(0)
    pts = pts - c
    s = np.max(np.linalg.norm(pts, axis=1))
    if s > 1e-8:
        pts = pts / s
    return pts


def subsample_and_normalize(pts, n=N_EVAL_POINTS):
    if len(pts) > n:
        idx = np.random.choice(len(pts), n, replace=False)
        pts = pts[idx]
    elif len(pts) < n:
        idx = np.random.choice(len(pts), n, replace=True)
        pts = pts[idx]
    return normalize_pc(pts)


# ================================================================
#  Latent-space metrics
# ================================================================

def frechet_distance(mu1, s1, mu2, s2):
    diff = mu1 - mu2
    covmean = sqrtm(s1 @ s2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(s1 + s2 - 2 * covmean))


def compute_fd(a, b):
    return frechet_distance(a.mean(0), np.cov(a, rowvar=False),
                            b.mean(0), np.cov(b, rowvar=False))


def l2_matrix(a, b):
    aa = (a ** 2).sum(1, keepdims=True)
    bb = (b ** 2).sum(1, keepdims=True)
    return aa + bb.T - 2 * a @ b.T


def compute_l2_cov_mmd(gen, ref):
    mat = l2_matrix(gen, ref)
    mmd = mat.min(axis=0).mean()
    cov = len(set(mat.argmin(axis=1).tolist())) / len(ref)
    return float(cov), float(mmd)


# ================================================================
#  GPU Chamfer distance
# ================================================================

def chamfer_gpu(pc1_t, pc2_t):
    """Chamfer distance on GPU tensors [P,3]."""
    dist = torch.cdist(pc1_t.unsqueeze(0), pc2_t.unsqueeze(0)).squeeze(0)
    d1 = dist.min(dim=1)[0].pow(2).mean()
    d2 = dist.min(dim=0)[0].pow(2).mean()
    return (d1 + d2).item()


def cd_matrix_gpu(pcs_a, pcs_b, desc="CD matrix", batch_b=50):
    """GPU-batched Chamfer distance matrix [Na, Nb]."""
    a_t = torch.tensor(np.stack(pcs_a), dtype=torch.float32, device='cuda')
    b_t = torch.tensor(np.stack(pcs_b), dtype=torch.float32, device='cuda')
    Na, Nb = len(pcs_a), len(pcs_b)
    mat = np.zeros((Na, Nb))
    with tqdm(total=Na, desc=desc) as pbar:
        for i in range(Na):
            ai = a_t[i]  # [P, 3]
            for js in range(0, Nb, batch_b):
                je = min(js + batch_b, Nb)
                bj = b_t[js:je]                        # [batch, P, 3]
                ai_exp = ai.unsqueeze(0).expand(je - js, -1, -1)
                dist = torch.cdist(ai_exp, bj)         # [batch, P, P]
                d1 = dist.min(dim=2)[0].pow(2).mean(dim=1)
                d2 = dist.min(dim=1)[0].pow(2).mean(dim=1)
                mat[i, js:je] = (d1 + d2).cpu().numpy()
            pbar.update(1)
    return mat


def compute_cov_mmd_gpu(gen_pcs, gt_pcs):
    mat = cd_matrix_gpu(gen_pcs, gt_pcs, "COV/MMD")
    mmd = mat.min(axis=0).mean()
    cov = len(set(mat.argmin(axis=1).tolist())) / len(gt_pcs)
    return float(cov), float(mmd)


def compute_1nna_gpu(gen_pcs, gt_pcs):
    all_pcs = gen_pcs + gt_pcs
    n_gen, n_gt = len(gen_pcs), len(gt_pcs)
    labels = np.array([0] * n_gen + [1] * n_gt)
    mat = cd_matrix_gpu(all_pcs, all_pcs, "1-NNA")
    np.fill_diagonal(mat, np.inf)
    nn_labels = labels[mat.argmin(axis=1)]
    acc_gen = (nn_labels[:n_gen] == 0).mean()
    acc_gt = (nn_labels[n_gen:] == 1).mean()
    return float((acc_gen + acc_gt) / 2.0)


# ================================================================
#  Model builders
# ================================================================

def _build_vae_shell(specs, vae_ckpt):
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
    vae_sd = {k: v for k, v in ckpt['state_dict'].items()
              if k.startswith('gs_model.') or k.startswith('vae_model.')}
    model.load_state_dict(vae_sd, strict=False)
    return model


def _load_diffusion_ema(model, ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    sd = {k.replace('diffusion_model.', '', 1): v
          for k, v in ckpt['state_dict'].items()
          if k.startswith('diffusion_model.')}
    model.diffusion_model.load_state_dict(sd, strict=False)
    if 'ema_shadow' in ckpt:
        n = 0
        for name, param in model.diffusion_model.model.named_parameters():
            if name in ckpt['ema_shadow']:
                param.data.copy_(ckpt['ema_shadow'][name])
                n += 1
        print(f"    EMA applied ({n} params)")
    return model


# ================================================================
#  Decode latents → normalised point clouds (incremental cache)
# ================================================================

def _decode_latents_to_pcs(model, latents, cache_name, fast=False):
    """Decode with incremental caching — each batch is appended to disk."""
    from utils import pointcloud

    existing = _load_partial(cache_name)
    done = len(existing)
    total = len(latents)
    if done >= total:
        print(f"    {cache_name}: all {done} already cached, skipping")
        return existing

    if done > 0:
        print(f"    {cache_name}: resuming from {done}/{total}")

    all_pcs = list(existing)
    batch = 10
    for start in tqdm(range(done, total, batch),
                      desc=f"Decode {cache_name}", initial=done // batch,
                      total=(total + batch - 1) // batch):
        end = min(start + batch, total)
        chunk = latents[start:end].cuda()
        plane_features = model.vae_model.decode(chunk)
        batch_pcs = []
        for i in range(len(plane_features)):
            pf = plane_features[i].unsqueeze(0)
            with torch.no_grad():
                new_pc = pointcloud.create_pc_fast(
                    model.gs_model, pf, N=1024,
                    max_batch=2 ** 20, from_plane_features=True)
            if fast:
                pts = new_pc.reshape(-1, 3).cpu().numpy()
            else:
                with suppress_stdout():
                    new_pc_opt = pointcloud.pc_optimizer(
                        model.gs_model, pf.detach(),
                        new_pc.clone().detach().cuda())
                with torch.no_grad():
                    pc_all = torch.cat([new_pc, new_pc_opt], dim=1)
                    pts = pc_all.reshape(-1, 3).cpu().numpy()
            batch_pcs.append(subsample_and_normalize(pts, N_EVAL_POINTS))

        all_pcs.extend(batch_pcs)
        _save_partial(all_pcs, cache_name)
    return all_pcs


def _cache_path(name):
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f"{name}.npz")


def _save_partial(pcs, name):
    np.savez_compressed(_cache_path(name), pcs=np.stack(pcs))


def _load_partial(name):
    p = _cache_path(name)
    if os.path.isfile(p):
        data = np.load(p)['pcs']
        return [data[i] for i in range(len(data))]
    return []


def load_pcs(name, expected_n=None):
    pcs = _load_partial(name)
    if pcs and (expected_n is None or len(pcs) >= expected_n):
        return pcs
    return None


# ================================================================
#  Generation helpers
# ================================================================

def generate_flowgs_latents(specs, vae_ckpt, diff_ckpt, n, method, n_steps):
    """Generate latents + time them. Returns (latents_tensor, elapsed_sec)."""
    model = _build_vae_shell(specs, vae_ckpt)
    model = _load_diffusion_ema(model, diff_ckpt)
    model = model.cuda().eval()
    t0 = time.time()
    with torch.no_grad():
        lat = model.diffusion_model.generate_unconditional(n, method=method, n_steps=n_steps)
    elapsed = time.time() - t0
    del model
    torch.cuda.empty_cache()
    return lat.cpu(), elapsed


def generate_ddpm_latents(ddpm_specs, vae_ckpt, ddpm_ckpt, n):
    from models import CombinedModel
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CombinedModel.load_from_checkpoint(
            vae_ckpt, specs=ddpm_specs, strict=False)
        ckpt = torch.load(ddpm_ckpt, map_location='cpu')
        sd = {k.replace("diffusion_model.", ""): v
              for k, v in ckpt['state_dict'].items()}
        model.diffusion_model.load_state_dict(sd, strict=False)
    model = model.cuda().eval()
    t0 = time.time()
    with torch.no_grad():
        lat = model.diffusion_model.generate_unconditional(n)
    elapsed = time.time() - t0
    del model
    torch.cuda.empty_cache()
    return lat.cpu(), elapsed


def load_training_latents(data_path, n):
    from dataloader.modulation_loader import ModulationLoader
    ds = ModulationLoader(data_path)
    out = [ds[i]['latent'] for i in range(min(n, len(ds)))]
    return torch.stack(out)


# ================================================================
#  Main
# ================================================================

def main():
    import argparse
    p = argparse.ArgumentParser(description="FlowGS v2 vs DDPM — Complete Evaluation")
    p.add_argument("--flowgs_ckpt", required=True)
    p.add_argument("--steps", default="8,4,2",
                   help="Comma-separated FlowGS step counts for latent metrics")
    p.add_argument("--pc_steps", default=None,
                   help="Which step counts get PC decode (default: same as --steps). "
                        "Use fewer to save time, e.g. --pc_steps 4")
    p.add_argument("--method", default="heun", choices=["euler", "heun"])
    p.add_argument("--n_samples", type=int, default=50)
    p.add_argument("--n_gt", type=int, default=50)

    p.add_argument("--compare_ddpm", action="store_true")
    p.add_argument("--flowgs_specs", default="config/flowgs_distill/specs.json")
    p.add_argument("--ddpm_specs", default="config/stage2/specs.json")
    p.add_argument("--vae_ckpt", default="config/stage1/epoch=3599.ckpt")
    p.add_argument("--ddpm_ckpt", default="config/stage2/epoch=49999.ckpt")
    p.add_argument("--data_path", default="config/stage1/modulations")

    p.add_argument("--skip_pc", action="store_true",
                   help="Skip point-cloud decode + metrics (latent only)")
    p.add_argument("--fast_decode", action="store_true",
                   help="Skip pc_optimizer during decode (~30%% faster)")
    p.add_argument("--force_decode", action="store_true",
                   help="Re-decode even if cache exists")
    args = p.parse_args()

    step_list = [int(s) for s in args.steps.split(",")]
    pc_step_list = ([int(s) for s in args.pc_steps.split(",")]
                    if args.pc_steps else step_list)
    np.random.seed(42)
    torch.manual_seed(42)

    fg_specs = json.load(open(args.flowgs_specs))
    dd_specs = json.load(open(args.ddpm_specs)) if args.compare_ddpm else None

    print(f"\n{'=' * 70}")
    print(f"  FlowGS v2 vs DDPM  — Complete Evaluation")
    print(f"  Steps: {step_list} | Samples: {args.n_samples} | GT: {args.n_gt}")
    print(f"{'=' * 70}\n")

    # ==============================================================
    #  Phase 1: Generate ALL latents (fast, < 1 min total)
    # ==============================================================
    print("=" * 50)
    print("  PHASE 1 — Latent Generation")
    print("=" * 50)

    ref_lat = load_training_latents(args.data_path, args.n_gt).numpy()
    print(f"  Reference: {ref_lat.shape[0]} training latents, dim={ref_lat.shape[1]}")

    fg_latents = {}
    fg_times = {}
    for ns in step_list:
        print(f"\n  >> FlowGS {args.method} x{ns} ...")
        lat, t = generate_flowgs_latents(
            fg_specs, args.vae_ckpt, args.flowgs_ckpt,
            args.n_samples, args.method, ns)
        fg_latents[ns] = lat
        fg_times[ns] = t
        print(f"     {lat.shape[0]} latents in {t:.2f}s "
              f"({t / lat.shape[0]:.4f} s/sample)")

    dd_lat = dd_time = None
    if args.compare_ddpm:
        print(f"\n  >> DDPM (DDIM) ...")
        dd_lat_t, dd_time = generate_ddpm_latents(
            dd_specs, args.vae_ckpt, args.ddpm_ckpt, args.n_samples)
        dd_lat = dd_lat_t.numpy()
        print(f"     {dd_lat.shape[0]} latents in {dd_time:.2f}s "
              f"({dd_time / dd_lat.shape[0]:.4f} s/sample)")

    # ==============================================================
    #  Phase 2: Latent-space metrics (instant)
    # ==============================================================
    print(f"\n{'=' * 50}")
    print("  PHASE 2 — Latent Metrics")
    print("=" * 50)

    latent_results = {}
    for ns in step_list:
        fg_np = fg_latents[ns].numpy()
        cov, mmd = compute_l2_cov_mmd(fg_np, ref_lat)
        fd = compute_fd(fg_np, ref_lat)
        latent_results[ns] = dict(l2_cov=cov, l2_mmd=mmd, fd=fd,
                                  time=fg_times[ns])
        print(f"  FlowGS {ns}-step: L2-COV={cov:.4f}  L2-MMD={mmd:.2f}  FD={fd:.2f}")

    if dd_lat is not None:
        cov, mmd = compute_l2_cov_mmd(dd_lat, ref_lat)
        fd = compute_fd(dd_lat, ref_lat)
        latent_results['ddpm'] = dict(l2_cov=cov, l2_mmd=mmd, fd=fd,
                                      time=dd_time)
        print(f"  DDPM:            L2-COV={cov:.4f}  L2-MMD={mmd:.2f}  FD={fd:.2f}")

    if args.skip_pc:
        _print_table(latent_results, step_list, args, pc_results=None)
        return

    # ==============================================================
    #  Phase 3: Decode latents → point clouds (incremental cache)
    # ==============================================================
    fast_tag = " [FAST]" if args.fast_decode else ""
    print(f"\n{'=' * 50}")
    print(f"  PHASE 3 — Decode to Point Clouds{fast_tag}")
    print(f"  PC steps: {pc_step_list}  |  ~{args.n_gt + args.n_samples * (len(pc_step_list) + (1 if args.compare_ddpm else 0))} total decodes")
    print("=" * 50)

    vae_model = _build_vae_shell(fg_specs, args.vae_ckpt).cuda().eval()

    gt_cache = load_pcs("gt", args.n_gt)
    if gt_cache is None or args.force_decode:
        print(f"\n  >> GT ({args.n_gt} shapes)...")
        gt_lat_tensor = torch.from_numpy(ref_lat)
        gt_pcs = _decode_latents_to_pcs(
            vae_model, gt_lat_tensor, "gt", fast=args.fast_decode)
    else:
        gt_pcs = gt_cache
        print(f"  GT: {len(gt_pcs)} cached point clouds loaded")

    fg_pcs = {}
    for ns in pc_step_list:
        cache_name = f"flowgs_{args.method}{ns}"
        cached = load_pcs(cache_name, args.n_samples)
        if cached is None or args.force_decode:
            print(f"\n  >> FlowGS {args.method} x{ns} ({args.n_samples} shapes)...")
            fg_pcs[ns] = _decode_latents_to_pcs(
                vae_model, fg_latents[ns], cache_name, fast=args.fast_decode)
        else:
            fg_pcs[ns] = cached
            print(f"  FlowGS {ns}-step: {len(cached)} cached point clouds loaded")

    dd_pcs = None
    if args.compare_ddpm:
        cached = load_pcs("ddpm", args.n_samples)
        if cached is None or args.force_decode:
            print(f"\n  >> DDPM ({args.n_samples} shapes)...")
            dd_pcs = _decode_latents_to_pcs(
                vae_model, dd_lat_t, "ddpm", fast=args.fast_decode)
        else:
            dd_pcs = cached
            print(f"  DDPM: {len(cached)} cached point clouds loaded")

    del vae_model
    torch.cuda.empty_cache()

    # ==============================================================
    #  Phase 4: Point cloud metrics (GPU Chamfer)
    # ==============================================================
    print(f"\n{'=' * 50}")
    print("  PHASE 4 — Point Cloud Metrics (GPU Chamfer)")
    print("=" * 50)

    pc_results = {}
    for ns in pc_step_list:
        n_eval = min(len(fg_pcs[ns]), len(gt_pcs))
        print(f"\n  >> FlowGS {ns}-step vs GT (n={n_eval})...")
        cov, mmd = compute_cov_mmd_gpu(fg_pcs[ns][:n_eval], gt_pcs[:n_eval])
        nna = compute_1nna_gpu(fg_pcs[ns][:n_eval], gt_pcs[:n_eval])
        pc_results[ns] = dict(cov_cd=cov, mmd_cd=mmd, nna_cd=nna)
        print(f"     COV-CD={cov:.4f}  MMD-CD={mmd:.6f}  1-NNA={nna:.4f}")

    if dd_pcs is not None:
        n_eval = min(len(dd_pcs), len(gt_pcs))
        print(f"\n  >> DDPM vs GT (n={n_eval})...")
        cov, mmd = compute_cov_mmd_gpu(dd_pcs[:n_eval], gt_pcs[:n_eval])
        nna = compute_1nna_gpu(dd_pcs[:n_eval], gt_pcs[:n_eval])
        pc_results['ddpm'] = dict(cov_cd=cov, mmd_cd=mmd, nna_cd=nna)
        print(f"     COV-CD={cov:.4f}  MMD-CD={mmd:.6f}  1-NNA={nna:.4f}")

    _print_table(latent_results, step_list, args, pc_results)


# ================================================================
#  Print paper-ready table
# ================================================================

def _print_table(lat, step_list, args, pc_results):
    W = 14
    cols = [f"FlowGS ({s})" for s in step_list]
    if 'ddpm' in lat:
        cols.append("DDPM (1000)")
    keys = step_list + (['ddpm'] if 'ddpm' in lat else [])

    print(f"\n\n{'=' * (26 + W * len(cols))}")
    print("  PAPER TABLE — FlowGS v2 vs DDPM")
    print(f"{'=' * (26 + W * len(cols))}")
    header = f"{'Metric':<26}" + "".join(f"{c:>{W}}" for c in cols)
    print(header)
    print("-" * len(header))

    def _row(label, getter, fmt=".4f"):
        vals = []
        for k in keys:
            v = getter(k)
            vals.append(f"{v:{fmt}}" if v is not None else "—")
        print(f"{label:<26}" + "".join(f"{v:>{W}}" for v in vals))

    if pc_results:
        _row("COV-CD  ↑",
             lambda k: pc_results.get(k, {}).get('cov_cd'))
        _row("MMD-CD  ↓",
             lambda k: pc_results.get(k, {}).get('mmd_cd'), ".6f")
        _row("1-NNA-CD  →50%",
             lambda k: pc_results.get(k, {}).get('nna_cd'))

    _row("L2-COV  ↑",
         lambda k: lat.get(k, {}).get('l2_cov'))
    _row("L2-MMD  ↓",
         lambda k: lat.get(k, {}).get('l2_mmd'), ".2f")
    _row("FD  ↓",
         lambda k: lat.get(k, {}).get('fd'), ".2f")

    def _time(k):
        d = lat.get(k)
        if d and d.get('time'):
            return d['time'] / args.n_samples
        return None
    _row("Time (s/sample)  ↓", _time)

    dd_spd = _time('ddpm')
    if dd_spd and dd_spd > 0:
        def _speedup(k):
            t = _time(k)
            return dd_spd / t if t and t > 0 else None
        _row("Speedup", _speedup, ".1f")

    print(f"{'=' * len(header)}\n")

    results = {"latent": {str(k): v for k, v in lat.items()}}
    if pc_results:
        results["pointcloud"] = {str(k): v for k, v in pc_results.items()}
    results["config"] = dict(
        steps=step_list, method=args.method,
        n_samples=args.n_samples, n_gt=args.n_gt)
    out_path = "eval_full_results.json"
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
