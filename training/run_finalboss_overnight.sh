#!/usr/bin/env bash
# ==============================================================================
# CardioVision Final-Boss Overnight One-Click Runner
#   7-Channel 2.5D Temporal nnU-Net v2 (ResEnc-M, Dataset002_CAMUS_Cine25D)
#   - 100% isolated from Dataset001_CAMUS & all presentation deliverables
#   - Strict 0% leakage (exact Dataset001 Fold 0 split)
#   - Chains: (1) Build & Preprocess -> (2) 250ep Train + .npz Val -> (3) Final Benchmark
#
# Usage:
#   bash /home/ayu/bootcamp/training/run_finalboss_overnight.sh
#   bash /home/ayu/bootcamp/training/run_finalboss_overnight.sh --resume   # resume interrupted run
# ==============================================================================
set -euo pipefail

source ~/venv_camus/bin/activate

export nnUNet_compile=false
export nnUNet_raw=/home/ayu/bootcamp/nnUNet_data/nnUNet_raw
export nnUNet_preprocessed=/home/ayu/bootcamp/nnUNet_data/nnUNet_preprocessed
export nnUNet_results=/home/ayu/bootcamp/nnUNet_data/nnUNet_results

LOG_FILE="/home/ayu/bootcamp/eval_outputs/finalboss_overnight.log"
mkdir -p /home/ayu/bootcamp/eval_outputs

TRAIN_FLAG="--fresh"
if [[ "${1:-}" == "--resume" ]]; then
  TRAIN_FLAG="--continue-training"
fi

{
  echo "======================================================================"
  echo "[START] Final-Boss 7-Ch 2.5D nnU-Net v2 Overnight Pipeline"
  echo "  Time       : $(date '+%Y-%m-%d %H:%M:%S %Z')"
  echo "  Mode Flag  : $TRAIN_FLAG"
  echo "  Log File   : $LOG_FILE"
  echo "======================================================================"

  echo ""
  echo "[STEP 1/3] Building & Preprocessing Dataset002_CAMUS_Cine25D (7-ch, 0% leakage)..."
  python /home/ayu/bootcamp/training/prepare_cine25d_nnunet.py --batch-cap 6

  echo ""
  echo "[STEP 2/3] Training 7-Ch 2.5D nnU-Net v2 ResEnc-M (250 epochs, Anti-Overfit Regularization)..."
  python /home/ayu/bootcamp/training/train_nnunet_nomirror_250.py \
    --dataset 2 \
    --config 2d \
    --fold 0 \
    --plans nnUNetResEncUNetMPlans \
    --trainer nnUNetTrainerNoMirroring \
    --epochs 250 \
    --max-rot-deg 35 \
    --p-rot 0.50 \
    --p-scale 0.40 \
    --occlusion-p 0.20 \
    --weight-decay 1e-4 \
    --output-tag Cine25D_FinalBoss \
    "$TRAIN_FLAG"

  echo ""
  echo "[STEP 3/3] Running Final-Boss 6-Model Ensemble Benchmark & Nested OOF CV..."
  python /home/ayu/bootcamp/training/eval_6model_finalboss.py

  echo ""
  echo "======================================================================"
  echo "[COMPLETE] All 3 stages finished at $(date '+%Y-%m-%d %H:%M:%S %Z')"
  echo "  Report JSON: /home/ayu/bootcamp/eval_outputs/eval_6model_finalboss_fold0.json"
  echo "======================================================================"
} 2>&1 | tee -a "$LOG_FILE"
