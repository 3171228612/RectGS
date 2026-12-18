#!/usr/bin/env python3
"""
FlowGS Test Script — Generate 3D Gaussians using Flow Matching.

Usage:
    # 8-step Euler (default, good speed/quality balance):
    python test_flowgs.py -e config/flowgs_generate/ -n 5 --epoches 1

    # 8-step Heun (higher quality, same NFE count):
    python test_flowgs.py -e config/flowgs_generate/ -n 5 --epoches 1 --method heun --steps 8

    # Quick smoke test (random weights, verify pipeline):
    python test_flowgs.py -e config/flowgs_generate/ -n 1 --epoches 1 --smoke_test
"""

import torch
import torch.utils.data
from torch.nn import functional as F
import pytorch_lightning as pl

import os
import json
import time
from tqdm.auto import tqdm
from einops import rearrange, reduce
import numpy as np
import warnings

from models import *
from utils import evaluate, pointcloud
from diff_utils.helpers import *
from convert import convert


def _build_model(specs):
    """Build the right model class based on training_task."""
    task = specs.get('training_task', 'flowgs')
    if task == 'flowgs_distill':
        from models.flowgs_distill_combined import FlowGSDistillCombinedModel
        return FlowGSDistillCombinedModel(specs=specs)
    else:
        from models.flowgs_combined_model import FlowGSCombinedModel
        return FlowGSCombinedModel(specs=specs)


def test_flowgs_generation():
    """Generate 3DGS samples using trained FlowGS model."""

    gen_specs = specs.get("generation_specs", {})
    method = args.method or gen_specs.get("method", "euler")
    n_steps = args.steps or gen_specs.get("n_steps", 4)

    task = specs.get('training_task', 'flowgs')
    print(f"\n{'='*60}")
    print(f"  FlowGS Generation ({task})")
    print(f"  Method: {method}, Steps: {n_steps}")
    print(f"  Samples per epoch: {args.num_samples}")
    print(f"  Epochs: {args.epoches}")
    print(f"{'='*60}\n")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        model = _build_model(specs)

        if not args.smoke_test:
            # Load VAE weights from Stage 1 checkpoint
            vae_ckpt = torch.load(specs["modulation_ckpt_path"], map_location='cpu')
            vae_state = {}
            for k, v in vae_ckpt['state_dict'].items():
                if k.startswith('gs_model.') or k.startswith('vae_model.'):
                    vae_state[k] = v
            model.load_state_dict(vae_state, strict=False)

            # Load FlowGS weights from Stage 2 checkpoint
            if "diffusion_ckpt_path" in specs and os.path.exists(specs["diffusion_ckpt_path"]):
                fm_ckpt = torch.load(specs["diffusion_ckpt_path"], map_location='cpu')
                fm_state = {}
                for k, v in fm_ckpt['state_dict'].items():
                    new_key = k.replace("diffusion_model.", "")
                    fm_state[new_key] = v
                # strict=False: aux_model may not exist in old checkpoints
                missing, unexpected = model.diffusion_model.load_state_dict(
                    fm_state, strict=False
                )
                print(f"✓ Loaded FlowGS checkpoint: {specs['diffusion_ckpt_path']}")
                if missing:
                    print(f"  ℹ Missing keys (expected if aux_model not saved): "
                          f"{len(missing)} keys")
                if unexpected:
                    print(f"  ⚠ Unexpected keys: {unexpected[:5]}")

                # Try to load EMA weights if available in checkpoint
                if 'ema_shadow' in fm_ckpt:
                    ema_shadow = fm_ckpt['ema_shadow']
                    model_state = model.diffusion_model.model.state_dict()
                    ema_applied = 0
                    for name in model_state:
                        if name in ema_shadow:
                            model_state[name].copy_(ema_shadow[name])
                            ema_applied += 1
                    model.diffusion_model.model.load_state_dict(model_state)
                    print(f"  ✓ Loaded EMA weights ({ema_applied}/{len(model_state)} keys)")
                else:
                    print(f"  ℹ No EMA weights found, using raw model weights")
            else:
                print("⚠ No FlowGS checkpoint found, using random weights")
        else:
            print("🔥 Smoke test mode: using random weights")

        model = model.cuda().eval()

    os.makedirs("./generate_flowgs/", exist_ok=True)

    idx = 0
    total_gen_time = 0
    total_decode_time = 0

    for e in range(args.epoches):
        # ---- Step 1: Generate latents ---- #
        t0 = time.time()
        samples = model.diffusion_model.generate_unconditional(
            args.num_samples, method=method, n_steps=n_steps
        )
        gen_time = time.time() - t0
        total_gen_time += gen_time
        print(f"[Epoch {e}] Latent generation: {gen_time:.2f}s "
              f"({args.num_samples} samples, {method} x{n_steps})")

        # ---- Step 2: Decode to 3DGS ---- #
        t1 = time.time()
        plane_features = model.vae_model.decode(samples)

        for i in range(len(plane_features)):
            plane_feature = plane_features[i].unsqueeze(0)
            with torch.no_grad():
                print(f'  Creating points for sample {idx}...')
                new_pc = pointcloud.create_pc_fast(
                    model.gs_model, plane_feature, N=1024,
                    max_batch=2**20, from_plane_features=True
                )
            new_pc_optimizer = pointcloud.pc_optimizer(
                model.gs_model, plane_feature.detach(),
                new_pc.clone().detach().cuda()
            )
            with torch.no_grad():
                new_pc = torch.cat([new_pc, new_pc_optimizer], dim=1)
                new_pc = new_pc.reshape(1, -1, 3).float()
                pred_color, pred_gs = model.gs_model.forward_with_plane_features(
                    plane_feature, new_pc
                )
                gaussian = torch.zeros(new_pc.shape[1], 59).cpu()
                gaussian[:, :3] = new_pc[0]
                gaussian[:, 3:51] = pred_color[0]
                gaussian[:, 51] = 2.9444
                gaussian[:, 52:55] = 0.9 * torch.log(pred_gs[0, :, 0:3])
                gaussian[:, 55:59] = pred_gs[0, :, 3:7]
                out_path = f"./generate_flowgs/gaussian_{idx}.ply"
                convert(gaussian.detach().cpu().numpy(), out_path)
                print(f"  ✓ Saved: {out_path}")
                idx += 1

        decode_time = time.time() - t1
        total_decode_time += decode_time

    # ---- Summary ---- #
    print(f"\n{'='*60}")
    print(f"  Generation Complete!")
    print(f"  Total samples: {idx}")
    print(f"  Latent generation time: {total_gen_time:.2f}s")
    print(f"  Decode + mesh time:     {total_decode_time:.2f}s")
    print(f"  Avg per sample (gen):   {total_gen_time/max(idx,1):.3f}s")
    print(f"  Avg per sample (total): {(total_gen_time+total_decode_time)/max(idx,1):.3f}s")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    import argparse

    arg_parser = argparse.ArgumentParser(description="FlowGS 3DGS Generation")
    arg_parser.add_argument("--exp_dir", "-e", required=True)
    arg_parser.add_argument("--num_samples", "-n", default=5, type=int)
    arg_parser.add_argument("--epoches", default=1, type=int)
    arg_parser.add_argument("--method", default=None, choices=['euler', 'heun'])
    arg_parser.add_argument("--steps", default=None, type=int)
    arg_parser.add_argument("--smoke_test", action='store_true',
                          help="Use random weights (skip checkpoint loading)")

    args = arg_parser.parse_args()
    specs = json.load(open(os.path.join(args.exp_dir, "specs.json")))
    print(specs["Description"])

    test_flowgs_generation()

