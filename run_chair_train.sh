#!/bin/bash
# Chair FlowGS 训练全流程: extract latents -> train flowgs_distill
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate diffgs
cd ~/DiffGS

echo "=== Step 1: Extract latents ==="
CUDA_VISIBLE_DEVICES=2 python extract_latents.py \
    -n 3000 --batch_size 64 \
    --output_dir config/stage1/modulations \
    --ddpm_ckpt config/stage2/epoch=49999.ckpt

echo "=== Step 2: Train FlowGS distill ==="
CUDA_VISIBLE_DEVICES=2 python train.py -e config/flowgs_distill -b 128

echo "=== DONE ==="
