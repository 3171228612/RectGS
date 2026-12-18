#!/bin/bash
# ============================================================
# Master training script: all 3 categories × 3 stages
# Usage:
#   bash train_all.sh              # 全部从头跑
#   bash train_all.sh airplane     # 只跑 airplane
#   bash train_all.sh car stage2   # 只跑 car 的 stage2
# ============================================================
set -e
cd ~/DiffGS

# 不硬编码 GPU，使用外部 export CUDA_VISIBLE_DEVICES
echo "Using GPUs: ${CUDA_VISIBLE_DEVICES:-all}"

CATEGORIES=("airplane" "car" "table")
TARGET_CAT=${1:-"all"}
TARGET_STAGE=${2:-"all"}

log() {
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "  $1"
    echo "  $(date '+%Y-%m-%d %H:%M:%S')"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
}

for CAT in "${CATEGORIES[@]}"; do
    if [[ "$TARGET_CAT" != "all" && "$TARGET_CAT" != "$CAT" ]]; then
        continue
    fi

    # ── Stage 1: Gaussian VAE (3600 epochs) ──
    if [[ "$TARGET_STAGE" == "all" || "$TARGET_STAGE" == "stage1" ]]; then
        CKPT="config/stage1_${CAT}/epoch=3599.ckpt"
        if [ -f "$CKPT" ]; then
            log "[SKIP] Stage 1 $CAT — checkpoint exists: $CKPT"
        else
            log "[START] Stage 1: Gaussian VAE — $CAT"
            python train.py -e config/stage1_${CAT} -b 4 -w 8
            log "[DONE] Stage 1 $CAT"
        fi
    fi

    # ── Stage 2: DDPM Teacher (50000 epochs) ──
    if [[ "$TARGET_STAGE" == "all" || "$TARGET_STAGE" == "stage2" ]]; then
        CKPT="config/stage2_${CAT}/epoch=49999.ckpt"
        if [ -f "$CKPT" ]; then
            log "[SKIP] Stage 2 $CAT — checkpoint exists: $CKPT"
        else
            log "[START] Stage 2: DDPM Teacher — $CAT"
            python train.py -e config/stage2_${CAT} -b 32 -w 8
            log "[DONE] Stage 2 $CAT"
        fi
    fi

    # ── Stage 3: FlowGS Distill (10000 epochs) ──
    if [[ "$TARGET_STAGE" == "all" || "$TARGET_STAGE" == "stage3" || "$TARGET_STAGE" == "flowgs" ]]; then
        CKPT="config/flowgs_distill_${CAT}/epoch=9999.ckpt"
        if [ -f "$CKPT" ]; then
            log "[SKIP] FlowGS $CAT — checkpoint exists: $CKPT"
        else
            log "[START] Stage 3: FlowGS Distill — $CAT"
            python train.py -e config/flowgs_distill_${CAT} -b 128 -w 8
            log "[DONE] FlowGS $CAT"
        fi
    fi

    log "[COMPLETE] All stages done for $CAT"
done

log "ALL TRAINING COMPLETE!"
echo ""
echo "Checkpoints:"
for CAT in "${CATEGORIES[@]}"; do
    echo "  $CAT:"
    ls -lh config/stage1_${CAT}/epoch=3599.ckpt 2>/dev/null && echo "    Stage 1: OK" || echo "    Stage 1: MISSING"
    ls -lh config/stage2_${CAT}/epoch=49999.ckpt 2>/dev/null && echo "    Stage 2: OK" || echo "    Stage 2: MISSING"
    ls -lh config/flowgs_distill_${CAT}/epoch=9999.ckpt 2>/dev/null && echo "    FlowGS:  OK" || echo "    FlowGS:  MISSING"
done
