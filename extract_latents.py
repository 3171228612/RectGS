#!/usr/bin/env python3
"""
从 DiffGS 预训练 DDPM 提取 latent 向量，作为 FlowGS 的训练数据。

策略：
1. 加载 Stage 2 的 DDPM checkpoint（已学会 latent 分布）
2. 用 DDPM 采样生成大量 768-dim latent 向量
3. 保存为 FlowGS 的训练数据格式（与 ModulationLoader 兼容）

这样 FlowGS 学的分布和 DiffGS 完全一致，对比实验公平。
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
from tqdm import tqdm

def main():
    parser = argparse.ArgumentParser(description="Extract latent vectors from pretrained DDPM")
    parser.add_argument("-n", "--num_samples", type=int, default=3000,
                        help="Number of latent samples to generate (default: 3000)")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for DDPM sampling")
    parser.add_argument("--output_dir", type=str, default="config/stage1/modulations",
                        help="Output directory (compatible with ModulationLoader)")
    parser.add_argument("--ddpm_ckpt", type=str, default="config/stage2/epoch=49999.ckpt",
                        help="Path to Stage 2 DDPM checkpoint")
    parser.add_argument("--use_ddim", action="store_true", default=True,
                        help="Use DDIM for faster sampling (default: True)")
    parser.add_argument("--ddim_steps", type=int, default=50,
                        help="Number of DDIM steps (default: 50)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"=== FlowGS Latent 数据提取器 ===")
    print(f"目标: 从 DDPM 生成 {args.num_samples} 个 768-dim latent 向量")
    print(f"DDPM checkpoint: {args.ddpm_ckpt}")
    print(f"输出目录: {args.output_dir}")
    print(f"采样方式: {'DDIM ' + str(args.ddim_steps) + ' steps' if args.use_ddim else 'DDPM 1000 steps'}")

    # 加载模型
    print("\n[1/3] 加载 DDPM 模型...")
    
    # 读取 stage2 specs
    specs_path = os.path.join(os.path.dirname(args.ddpm_ckpt), "specs.json")
    if not os.path.exists(specs_path):
        # 如果 stage2 specs 不在 checkpoint 同级目录, 用默认配置
        specs = {
            "training_task": "diffusion",
            "diffusion_specs": {
                "timesteps": 1000,
                "objective": "pred_x0",
                "loss_type": "l2",
                "sampling_timesteps": args.ddim_steps
            },
            "diffusion_model_specs": {
                "dim": 768,
                "dim_in_out": 768,
                "depth": 4,
                "ff_dropout": 0.3,
                "cond": False
            }
        }
    else:
        with open(specs_path, 'r') as f:
            specs = json.load(f)
        # 确保设置 sampling_timesteps
        if "sampling_timesteps" not in specs.get("diffusion_specs", {}):
            specs.setdefault("diffusion_specs", {})["sampling_timesteps"] = args.ddim_steps

    from models.archs.diffusion_arch import DiffusionNet
    from models.diffusion import DiffusionModel

    model = DiffusionModel(
        model=DiffusionNet(**specs["diffusion_model_specs"]),
        **specs["diffusion_specs"]
    )

    # 加载权重
    ckpt = torch.load(args.ddpm_ckpt, map_location='cpu')
    state_dict = ckpt.get('state_dict', ckpt)
    
    # 处理 state_dict 的 key prefix
    new_state_dict = {}
    for k, v in state_dict.items():
        # 移除 'diffusion_model.' 前缀
        if k.startswith('diffusion_model.'):
            new_state_dict[k[len('diffusion_model.'):]] = v
        else:
            new_state_dict[k] = v
    
    model.load_state_dict(new_state_dict, strict=False)
    model = model.cuda().eval()
    print(f"  模型加载成功! 参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 批量生成
    print(f"\n[2/3] 生成 latent 向量...")
    all_latents = []
    num_batches = (args.num_samples + args.batch_size - 1) // args.batch_size

    dim = model.model.dim_in_out  # 768
    with torch.no_grad():
        for i in tqdm(range(num_batches), desc="DDPM Sampling"):
            bs = min(args.batch_size, args.num_samples - len(all_latents))
            if args.use_ddim:
                latents, _ = model.ddim_sample(dim=dim, batch_size=bs, cond=None)
            else:
                latents, _ = model.sample(dim=dim, batch_size=bs, cond=None)
            all_latents.append(latents.cpu().numpy())
    
    all_latents = np.concatenate(all_latents, axis=0)[:args.num_samples]
    print(f"  生成完毕! Shape: {all_latents.shape}")
    print(f"  统计: mean={all_latents.mean():.4f}, std={all_latents.std():.4f}, "
          f"min={all_latents.min():.4f}, max={all_latents.max():.4f}")

    # 保存为 ModulationLoader 兼容格式
    print(f"\n[3/3] 保存到 {args.output_dir} ...")
    os.makedirs(args.output_dir, exist_ok=True)
    
    for idx in tqdm(range(args.num_samples), desc="Saving latents"):
        out_dir = os.path.join(args.output_dir, str(idx))
        os.makedirs(out_dir, exist_ok=True)
        np.savetxt(os.path.join(out_dir, "latent.txt"), all_latents[idx])
    
    print(f"\n=== 完成! ===")
    print(f"  共生成 {args.num_samples} 个 latent 向量")
    print(f"  保存在 {args.output_dir}/{{0..{args.num_samples-1}}}/latent.txt")
    print(f"  可直接用于 FlowGS 训练: python train.py -e config/flowgs/ -b 32 -w 8")

if __name__ == "__main__":
    main()

