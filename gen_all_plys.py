#!/usr/bin/env python3
"""
为论文可视化生成所有需要的PLY文件:
  - DDIM 不同步数 (8, 100)
  - FlowGS 不同步数 (Euler-2, Euler-8, Heun-4, Heun-8)
  
用法:
  source ~/miniconda3/etc/profile.d/conda.sh && conda activate diffgs
  cd ~/DiffGS
  # DDIM baselines
  CUDA_VISIBLE_DEVICES=1 python gen_all_plys.py --type ddim --steps 8 --n 5
  CUDA_VISIBLE_DEVICES=1 python gen_all_plys.py --type ddim --steps 100 --n 5
  # FlowGS variants
  CUDA_VISIBLE_DEVICES=1 python gen_all_plys.py --type flowgs --method euler --steps 2 --n 5
  CUDA_VISIBLE_DEVICES=1 python gen_all_plys.py --type flowgs --method euler --steps 8 --n 5
  CUDA_VISIBLE_DEVICES=1 python gen_all_plys.py --type flowgs --method heun  --steps 4 --n 5
  CUDA_VISIBLE_DEVICES=1 python gen_all_plys.py --type flowgs --method heun  --steps 8 --n 5
"""
import argparse, json, os, sys, warnings
import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from models import CombinedModel
from utils import pointcloud
from convert import convert


def build_combined(specs):
    s = dict(specs)
    s["training_task"] = "combined"
    s.setdefault("sdf_lr", 1e-4)
    s.setdefault("diff_lr", 1e-4)
    return CombinedModel(specs=s)


def load_vae(model, path):
    ck = torch.load(path, map_location="cpu")
    sd = {k:v for k,v in ck["state_dict"].items()
          if k.startswith("gs_model.") or k.startswith("vae_model.")}
    model.load_state_dict(sd, strict=False)
    print(f"[VAE] {path}")


def load_ddpm(model, path):
    ck = torch.load(path, map_location="cpu")
    sd = {k.replace("diffusion_model.","",1):v
          for k,v in ck["state_dict"].items()
          if k.startswith("diffusion_model.")}
    model.diffusion_model.load_state_dict(sd, strict=False)
    print(f"[DDPM] {path}")


def gen_ddim_latents(model, n, steps):
    """DDIM sampling with given number of steps."""
    dm = model.diffusion_model
    # 设置 DDIM 步数
    dm.sampling_timesteps = steps
    dm.ddim_sampling_eta = 0.0
    with torch.no_grad():
        if hasattr(dm, 'ddim_sample'):
            latents, _ = dm.ddim_sample(
                dim=dm.model.dim_in_out, batch_size=n, traj=False, cond=None)
        else:
            latents = dm.generate_unconditional(n, use_ddim=True)
    return latents


def gen_flowgs_latents(model_path, specs, n, method, steps):
    """FlowGS sampling."""
    from models.flowgs_distill_combined import FlowGSDistillCombinedModel
    fm_model = FlowGSDistillCombinedModel(specs=specs)
    # load VAE
    ck = torch.load(specs["modulation_ckpt_path"], map_location="cpu")
    sd = {k:v for k,v in ck["state_dict"].items()
          if k.startswith("gs_model.") or k.startswith("vae_model.")}
    fm_model.load_state_dict(sd, strict=False)
    # load FlowGS weights
    ck2 = torch.load(model_path, map_location="cpu")
    sd2 = {k.replace("diffusion_model.","",1):v
           for k,v in ck2["state_dict"].items()
           if k.startswith("diffusion_model.")}
    fm_model.diffusion_model.load_state_dict(sd2, strict=False)
    # apply EMA if available
    if "ema_shadow" in ck2:
        cnt = 0
        for name, p in fm_model.diffusion_model.model.named_parameters():
            if name in ck2["ema_shadow"]:
                p.data.copy_(ck2["ema_shadow"][name])
                cnt += 1
        print(f"[EMA] applied {cnt} params")
    fm_model = fm_model.cuda().eval()
    with torch.no_grad():
        latents = fm_model.diffusion_model.generate_unconditional(
            n, method=method, n_steps=steps)
    return fm_model, latents


def latents_to_ply(model, latents, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    plane_features = model.vae_model.decode(latents)
    for i in range(len(plane_features)):
        pf = plane_features[i].unsqueeze(0)
        with torch.no_grad():
            new_pc = pointcloud.create_pc_fast(
                model.gs_model, pf, N=1024, max_batch=2**20,
                from_plane_features=True)
        opt_disp = pointcloud.pc_optimizer(
            model.gs_model, pf.detach(), new_pc.clone().detach().cuda())
        with torch.no_grad():
            full = torch.cat([new_pc, opt_disp], dim=1).reshape(1,-1,3).float()
            pc, gs = model.gs_model.forward_with_plane_features(pf, full)
            g = torch.zeros(full.shape[1], 59).cpu()
            g[:,:3] = full[0]; g[:,3:51] = pc[0]; g[:,51] = 2.9444
            g[:,52:55] = 0.9*torch.log(gs[0,:,0:3]); g[:,55:59] = gs[0,:,3:7]
            path = os.path.join(out_dir, f"gaussian_{i}.ply")
            convert(g.detach().cpu().numpy(), path)
            print(f"  -> {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--type", required=True, choices=["ddim", "flowgs"])
    p.add_argument("--method", default="euler", help="euler/heun (flowgs only)")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--cat", default="chair", choices=["chair","airplane","car"])
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    if a.cat == "chair":
        distill_spec = "config/flowgs_distill/specs.json"
    else:
        distill_spec = f"config/flowgs_distill_{a.cat}/specs.json"
    specs = json.load(open(os.path.join(ROOT, distill_spec)))

    if a.type == "ddim":
        tag = f"generate_{a.cat}_ddim{a.steps}"
        out_dir = os.path.join(ROOT, tag)
        print(f"\n=== DDIM-{a.steps} for {a.cat} -> {tag} ===")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = build_combined(specs)
            load_vae(model, specs["modulation_ckpt_path"])
            load_ddpm(model, specs["ddpm_teacher_ckpt_path"])
            model = model.cuda().eval()
        latents = gen_ddim_latents(model, a.n, a.steps)
        latents_to_ply(model, latents, out_dir)
    else:
        tag = f"generate_{a.cat}_{a.method}{a.steps}"
        out_dir = os.path.join(ROOT, tag)
        # find flowgs ckpt
        if a.cat == "chair":
            ckpt = "config/flowgs_distill/epoch=9999.ckpt"
        else:
            ckpt = f"config/flowgs_distill_{a.cat}/epoch=9999.ckpt"
        ckpt_path = os.path.join(ROOT, ckpt)
        if not os.path.exists(ckpt_path):
            print(f"ERROR: {ckpt_path} not found")
            return
        print(f"\n=== FlowGS-{a.method}-{a.steps} for {a.cat} -> {tag} ===")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fm_model, latents = gen_flowgs_latents(
                ckpt_path, specs, a.n, a.method, a.steps)
        latents_to_ply(fm_model, latents, out_dir)

    print("DONE")


if __name__ == "__main__":
    main()
