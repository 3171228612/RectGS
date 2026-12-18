#!/usr/bin/env python3
"""
Render generated 3DGS from multiple viewpoints and compute FID.

Pipeline:
  1. Decode latents → PLY files (with incremental caching)
  2. Load PLY → GaussianModel → render from N fixed viewpoints
  3. Compute FID between generated and GT rendered image sets

Usage:
    python -u eval_render_fid.py \
        --flowgs_ckpt config/flowgs_distill/epoch=3499.ckpt \
        --steps 4 --n_samples 50 --n_gt 50 --compare_ddpm
"""

import sys, os, types

PROC_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'process_data')
sys.path.insert(0, PROC_DATA)

# NOTE: Do NOT hijack 'utils' here — DiffGS/models/ needs DiffGS/utils/,
# while process_data/scene/ and gaussian_renderer/ need process_data/utils/.
# We handle the swap locally inside render_ply().

import torch
import torch.nn.functional as F
import numpy as np
import math, json, time, warnings, io, contextlib
from scipy.linalg import sqrtm
from tqdm.auto import tqdm
from torchvision import transforms
from PIL import Image

N_VIEWS = 20
IMAGE_SIZE = 256
RENDER_RADIUS = 2.5
FOV_DEG = 49.1
PLY_CACHE = "eval_ply"
RENDER_CACHE = "eval_renders"


# ================================================================
#  Suppress stdout helper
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
#  Camera creation — removed, now in render_helper.py
# ================================================================


# ================================================================
#  Rendering — delegated to render_helper.py subprocess
#  to avoid DiffGS/utils vs process_data/utils module conflicts
# ================================================================

RENDER_HELPER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'render_helper.py')

def _render_via_subprocess(ply_dir, out_dir, n_views=N_VIEWS,
                           radius=RENDER_RADIUS, fov_deg=FOV_DEG,
                           img_size=IMAGE_SIZE):
    """Call render_helper.py in a clean subprocess."""
    import subprocess
    cmd = [
        sys.executable, RENDER_HELPER,
        '--ply_dir', ply_dir,
        '--out_dir', out_dir,
        '--n_views', str(n_views),
        '--radius', str(radius),
        '--fov_deg', str(fov_deg),
        '--img_size', str(img_size),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.returncode != 0:
        print(f"  [render_helper ERROR]\n{result.stderr}")
        raise RuntimeError(f"render_helper.py failed with code {result.returncode}")


# ================================================================
#  PLY generation (decode latents → PLY files)
# ================================================================

def _decode_latents_to_ply(model, latents, out_dir, label=""):
    """Decode latent vectors to full 3DGS PLY files."""
    os.makedirs(out_dir, exist_ok=True)

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from utils import pointcloud
    from convert import convert

    existing = len([f for f in os.listdir(out_dir) if f.endswith('.ply')])
    if existing >= len(latents):
        print(f"    {label}: {existing} PLY already cached, skipping")
        return

    if existing > 0:
        print(f"    {label}: resuming from {existing}/{len(latents)}")

    batch = 10
    idx = existing
    for start in tqdm(range(existing, len(latents), batch),
                      desc=f"PLY {label}", initial=existing // batch,
                      total=(len(latents) + batch - 1) // batch):
        end = min(start + batch, len(latents))
        chunk = latents[start:end].cuda()
        plane_features = model.vae_model.decode(chunk)
        for i in range(len(plane_features)):
            pf = plane_features[i].unsqueeze(0)
            with torch.no_grad():
                new_pc = pointcloud.create_pc_fast(
                    model.gs_model, pf, N=1024,
                    max_batch=2 ** 20, from_plane_features=True)
            with suppress_stdout():
                new_pc_opt = pointcloud.pc_optimizer(
                    model.gs_model, pf.detach(),
                    new_pc.clone().detach().cuda())
            with torch.no_grad():
                pc_all = torch.cat([new_pc, new_pc_opt], dim=1)
                pts = pc_all.reshape(-1, 3)
                pred_c, pred_g = model.gs_model.forward_with_plane_features(
                    pf, pc_all.reshape(1, -1, 3).float())
                g = torch.zeros(pts.shape[0], 59).cpu()
                g[:, :3] = pts.cpu()
                g[:, 3:51] = pred_c[0].cpu()
                g[:, 51] = 2.9444
                g[:, 52:55] = 0.9 * torch.log(pred_g[0, :, 0:3]).cpu()
                g[:, 55:59] = pred_g[0, :, 3:7].cpu()
                convert(g.numpy(), os.path.join(out_dir, f'gaussian_{idx}.ply'))
            idx += 1


# ================================================================
#  FID computation (InceptionV3)
# ================================================================

class InceptionFeatureExtractor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import inception_v3, Inception_V3_Weights
        inception = inception_v3(weights=Inception_V3_Weights.DEFAULT)
        inception.eval()
        self.blocks = torch.nn.Sequential(
            inception.Conv2d_1a_3x3, inception.Conv2d_2a_3x3,
            inception.Conv2d_2b_3x3,
            torch.nn.MaxPool2d(3, stride=2),
            inception.Conv2d_3b_1x1, inception.Conv2d_4a_3x3,
            torch.nn.MaxPool2d(3, stride=2),
            inception.Mixed_5b, inception.Mixed_5c, inception.Mixed_5d,
            inception.Mixed_6a, inception.Mixed_6b, inception.Mixed_6c,
            inception.Mixed_6d, inception.Mixed_6e,
            inception.Mixed_7a, inception.Mixed_7b, inception.Mixed_7c,
            torch.nn.AdaptiveAvgPool2d((1, 1)),
        )

    @torch.no_grad()
    def forward(self, x):
        x = F.interpolate(x, size=(299, 299), mode='bilinear',
                          align_corners=False)
        x = self.blocks(x)
        return x.flatten(1)


def extract_features(image_dir, model, batch_size=32):
    """Extract InceptionV3 features from directory of images."""
    normalize = transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])
    files = sorted([f for f in os.listdir(image_dir)
                    if f.endswith(('.png', '.jpg'))])
    all_feats = []
    batch = []
    for f in tqdm(files, desc=f"Features {os.path.basename(image_dir)}"):
        img = Image.open(os.path.join(image_dir, f)).convert('RGB')
        t = transforms.ToTensor()(img)
        batch.append(normalize(t))
        if len(batch) >= batch_size:
            x = torch.stack(batch).cuda()
            all_feats.append(model(x).cpu())
            batch = []
    if batch:
        x = torch.stack(batch).cuda()
        all_feats.append(model(x).cpu())
    return torch.cat(all_feats).numpy()


def compute_fid(feats1, feats2, eps=1e-6):
    """Compute FID between two sets of InceptionV3 features.
    Uses regularisation from pytorch-fid to handle rank-deficient
    covariance matrices (N_samples < feature_dim).
    """
    mu1, mu2 = feats1.mean(0), feats2.mean(0)
    s1 = np.cov(feats1, rowvar=False)
    s2 = np.cov(feats2, rowvar=False)
    diff = mu1 - mu2

    # First attempt without regularisation
    covmean, _ = sqrtm(s1.dot(s2), disp=False)

    # If result contains NaN/Inf, add eps to diagonal (standard pytorch-fid trick)
    if not np.isfinite(covmean).all():
        print(f"  [FID] sqrtm not finite, adding eps={eps} to diagonal")
        offset = np.eye(s1.shape[0]) * eps
        covmean, _ = sqrtm((s1 + offset).dot(s2 + offset), disp=False)

    # Numerical error might give slight imaginary component
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            print(f"  [FID] Warning: large imaginary component "
                  f"max={np.max(np.abs(covmean.imag)):.6f}")
        covmean = covmean.real

    mean_diff = float(diff.dot(diff))
    trace_term = float(np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))
    fid = mean_diff + trace_term
    print(f"  [FID debug] mean_diff={mean_diff:.4f}  trace_term={trace_term:.4f}  raw_fid={fid:.4f}")
    return max(fid, 0.0)  # FID is non-negative by definition


def compute_kid(feats1, feats2, degree=3, gamma=None, coef0=1,
                num_subsets=100, max_subset_size=1000):
    """Compute KID (Kernel Inception Distance) between two feature sets.

    Uses polynomial kernel: k(x, y) = (gamma * x^T y + coef0)^degree
    Unbiased MMD^2 estimator averaged over random subsets.

    Returns:
        kid_mean: mean KID over subsets
        kid_std:  std of KID over subsets
    """
    n = min(feats1.shape[0], feats2.shape[0])
    m = min(n, max_subset_size)
    if gamma is None:
        gamma = 1.0 / feats1.shape[1]

    kid_values = []
    for _ in range(num_subsets):
        idx1 = np.random.choice(feats1.shape[0], m, replace=False)
        idx2 = np.random.choice(feats2.shape[0], m, replace=False)
        x = feats1[idx1]
        y = feats2[idx2]

        # Polynomial kernel
        Kxx = (gamma * (x @ x.T) + coef0) ** degree
        Kyy = (gamma * (y @ y.T) + coef0) ** degree
        Kxy = (gamma * (x @ y.T) + coef0) ** degree

        # Unbiased MMD^2 estimator
        # E[k(x,x')] - 2*E[k(x,y)] + E[k(y,y')]
        # Remove diagonal (self-similarity) for unbiased estimate
        np.fill_diagonal(Kxx, 0)
        np.fill_diagonal(Kyy, 0)
        mmd2 = (Kxx.sum() / (m * (m - 1))
                - 2 * Kxy.sum() / (m * m)
                + Kyy.sum() / (m * (m - 1)))
        kid_values.append(mmd2)

    kid_values = np.array(kid_values)
    kid_mean = float(np.mean(kid_values))
    kid_std = float(np.std(kid_values))
    print(f"  [KID debug] mean={kid_mean:.6f}  std={kid_std:.6f}  "
          f"(x1000 permil = {kid_mean * 1000:.4f})")
    return kid_mean, kid_std


# ================================================================
#  Model builders (same as eval_full.py)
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
#  Main
# ================================================================

def main():
    import argparse
    p = argparse.ArgumentParser(description="Render 3DGS + Compute FID")
    p.add_argument("--flowgs_ckpt", required=True)
    p.add_argument("--steps", default="4",
                   help="Comma-separated step counts for FlowGS")
    p.add_argument("--method", default="heun")
    p.add_argument("--n_samples", type=int, default=50)
    p.add_argument("--n_gt", type=int, default=50)
    p.add_argument("--n_views", type=int, default=N_VIEWS)

    p.add_argument("--compare_ddpm", action="store_true")
    p.add_argument("--flowgs_specs", default="config/flowgs_distill/specs.json")
    p.add_argument("--ddpm_specs", default="config/stage2/specs.json")
    p.add_argument("--vae_ckpt", default="config/stage1/epoch=3599.ckpt")
    p.add_argument("--ddpm_ckpt", default="config/stage2/epoch=49999.ckpt")
    p.add_argument("--data_path", default="config/stage1/modulations")

    p.add_argument("--skip_decode", action="store_true",
                   help="Skip PLY decode, use existing PLY files")
    p.add_argument("--skip_render", action="store_true",
                   help="Skip rendering, use existing images")
    args = p.parse_args()

    step_list = [int(s) for s in args.steps.split(",")]
    np.random.seed(42)
    torch.manual_seed(42)

    fg_specs = json.load(open(args.flowgs_specs))
    dd_specs = json.load(open(args.ddpm_specs)) if args.compare_ddpm else None

    print(f"\n{'=' * 60}")
    print(f"  Rendered FID Evaluation")
    print(f"  Steps: {step_list} | Samples: {args.n_samples} | "
          f"GT: {args.n_gt} | Views: {args.n_views}")
    print(f"{'=' * 60}")

    # ==============================================================
    #  Phase 1: Decode latents → PLY files
    # ==============================================================
    if not args.skip_decode:
        print(f"\n{'=' * 50}")
        print("  PHASE 1 — Decode Latents to PLY")
        print("=" * 50)

        from dataloader.modulation_loader import ModulationLoader
        ds = ModulationLoader(fg_specs.get('Data_path', args.data_path))
        gt_lat = torch.stack([ds[i]['latent']
                              for i in range(min(args.n_gt, len(ds)))])

        model = _build_vae_shell(fg_specs, args.vae_ckpt).cuda().eval()

        print(f"\n  >> GT ({args.n_gt})...")
        _decode_latents_to_ply(model, gt_lat,
                               os.path.join(PLY_CACHE, "gt"), "GT")

        for ns in step_list:
            print(f"\n  >> FlowGS {args.method} x{ns} ({args.n_samples})...")
            model = _load_diffusion_ema(model, args.flowgs_ckpt)
            with torch.no_grad():
                lat = model.diffusion_model.generate_unconditional(
                    args.n_samples, method=args.method, n_steps=ns)
            _decode_latents_to_ply(model, lat,
                                   os.path.join(PLY_CACHE, f"flowgs_{ns}"),
                                   f"FlowGS-{ns}")

        if args.compare_ddpm:
            print(f"\n  >> DDPM latent generation ({args.n_samples})...")
            from models import CombinedModel
            from models.diffusion import DiffusionModel
            from models.archs.diffusion_arch import DiffusionNet
            ddpm_diff = DiffusionModel(
                model=DiffusionNet(**dd_specs["diffusion_model_specs"]),
                **dd_specs["diffusion_specs"]).cuda().eval()
            ckpt = torch.load(args.ddpm_ckpt, map_location='cpu')
            sd = {k.replace("diffusion_model.", ""): v
                  for k, v in ckpt['state_dict'].items()
                  if k.startswith("diffusion_model.")}
            ddpm_diff.load_state_dict(sd, strict=False)
            with torch.no_grad():
                dd_lat = ddpm_diff.generate_unconditional(args.n_samples)
            del ddpm_diff
            torch.cuda.empty_cache()

            print(f"\n  >> DDPM PLY decode ({args.n_samples})...")
            _decode_latents_to_ply(model, dd_lat,
                                   os.path.join(PLY_CACHE, "ddpm"), "DDPM")

        del model
        torch.cuda.empty_cache()

    # ==============================================================
    #  Phase 2: Render PLY → images
    # ==============================================================
    if not args.skip_render:
        print(f"\n{'=' * 50}")
        print("  PHASE 2 — Render from Fixed Viewpoints (subprocess)")
        print("=" * 50)

        def _render_dir(ply_dir, img_dir, label):
            print(f"  {label}: rendering {ply_dir} → {img_dir}")
            _render_via_subprocess(ply_dir, img_dir, n_views=args.n_views)

        _render_dir(os.path.join(PLY_CACHE, "gt"),
                    os.path.join(RENDER_CACHE, "gt"), "GT")
        for ns in step_list:
            _render_dir(os.path.join(PLY_CACHE, f"flowgs_{ns}"),
                        os.path.join(RENDER_CACHE, f"flowgs_{ns}"),
                        f"FlowGS-{ns}")
        if args.compare_ddpm:
            _render_dir(os.path.join(PLY_CACHE, "ddpm"),
                        os.path.join(RENDER_CACHE, "ddpm"), "DDPM")

    # ==============================================================
    #  Phase 3: Compute FID & KID
    # ==============================================================
    print(f"\n{'=' * 50}")
    print("  PHASE 3 — Compute FID & KID")
    print("=" * 50)

    inception = InceptionFeatureExtractor().cuda().eval()
    gt_dir = os.path.join(RENDER_CACHE, "gt")
    gt_feats = extract_features(gt_dir, inception)
    print(f"  GT features: {gt_feats.shape}")

    results = {}
    for ns in step_list:
        fg_dir = os.path.join(RENDER_CACHE, f"flowgs_{ns}")
        fg_feats = extract_features(fg_dir, inception)
        fid = compute_fid(fg_feats, gt_feats)
        kid_mean, kid_std = compute_kid(fg_feats, gt_feats)
        results[f"flowgs_{ns}"] = {
            "fid": fid, "kid_mean": kid_mean, "kid_std": kid_std}
        print(f"  FlowGS {ns}-step  FID: {fid:.2f}  "
              f"KID(‰): {kid_mean * 1000:.4f} ± {kid_std * 1000:.4f}")

    if args.compare_ddpm:
        dd_dir = os.path.join(RENDER_CACHE, "ddpm")
        dd_feats = extract_features(dd_dir, inception)
        fid = compute_fid(dd_feats, gt_feats)
        kid_mean, kid_std = compute_kid(dd_feats, gt_feats)
        results["ddpm"] = {
            "fid": fid, "kid_mean": kid_mean, "kid_std": kid_std}
        print(f"  DDPM          FID: {fid:.2f}  "
              f"KID(‰): {kid_mean * 1000:.4f} ± {kid_std * 1000:.4f}")

    # Print table
    W = 14
    cols = [f"FlowGS ({ns})" for ns in step_list]
    if "ddpm" in results:
        cols.append("DDPM (1000)")
    print(f"\n{'=' * (20 + W * len(cols))}")
    header = f"{'Metric':<20}" + "".join(f"{c:>{W}}" for c in cols)
    print(header)
    print("-" * len(header))

    # FID row
    fid_vals = [f"{results.get(f'flowgs_{ns}', {}).get('fid', 0):.2f}"
                for ns in step_list]
    if "ddpm" in results:
        fid_vals.append(f"{results['ddpm']['fid']:.2f}")
    print(f"{'FID ↓':<20}" + "".join(f"{v:>{W}}" for v in fid_vals))

    # KID row (in permil ‰)
    kid_vals = [f"{results.get(f'flowgs_{ns}', {}).get('kid_mean', 0) * 1000:.3f}"
                for ns in step_list]
    if "ddpm" in results:
        kid_vals.append(f"{results['ddpm']['kid_mean'] * 1000:.3f}")
    print(f"{'KID (‰) ↓':<20}" + "".join(f"{v:>{W}}" for v in kid_vals))

    print(f"{'=' * len(header)}\n")

    with open("eval_fid_kid_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to eval_fid_kid_results.json")


if __name__ == "__main__":
    main()
