#!/usr/bin/env bash
# ============================================================================
# KGAR-Net Master Experiment Runner
# 后台执行全部 Stage 1-5 实验，每阶段完成后自动进入下一阶段
# Usage: nohup bash scripts/run_all_experiments.sh > logs/experiments.log 2>&1 &
# ============================================================================
set -uo pipefail  # Continue on individual experiment failure, but catch unset vars

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_CMD="${PYTHON_CMD:-python}"

DATA_ROOT="${DATA_ROOT:-data}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="logs"
mkdir -p "$LOG_DIR" runs

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_DIR/experiment_${TIMESTAMP}.log"; }

run_exp() {
    local name="$1"
    shift
    log "START: $name"
    log "CMD: $PYTHON_CMD src/train.py $*"
    if $PYTHON_CMD src/train.py "$@" 2>&1 | tee -a "$LOG_DIR/${name}.log"; then
        log "DONE : $name"
        return 0
    else
        log "FAIL : $name (exit code $?)"
        return 1
    fi
}

log "============================================="
log "KGAR-Net Master Experiment Runner START"
log "Timestamp: $TIMESTAMP"
log "GPUs: $($PYTHON_CMD -c 'import torch; print(torch.cuda.device_count())')"
log "============================================="

COMMON="--epochs 50 --batch-size 32 --seed 42 --amp"
KGAR_COMMON="$COMMON --knowledge-csv knowledge/disease_knowledge_template.csv"

# ============================================================================
# STAGE 1: PlantDoc single-dataset closed loop (8 experiments)
# ============================================================================
log ""
log "########## STAGE 1: PlantDoc Closed Loop ##########"

PD_DATA="--dataset-type imagefolder \
  --train-dir $DATA_ROOT/processed/plantdoc/train \
  --val-dir $DATA_ROOT/processed/plantdoc/val \
  --test-dir $DATA_ROOT/processed/plantdoc/test"

for bb in resnet50 mobilenet_v3_small efficientnet_b0 swin_t; do
    # Baseline
    run_exp "stage1_plantdoc_${bb}_baseline" \
      --model baseline $PD_DATA --backbone $bb $COMMON \
      --output-dir "runs/plantdoc_${bb}_baseline"

    # KGAR-Net
    run_exp "stage1_plantdoc_${bb}_kgar" \
      --model kgar $PD_DATA --backbone $bb $KGAR_COMMON \
      --output-dir "runs/plantdoc_${bb}_kgar"
done

log "STAGE 1 COMPLETE"

# ============================================================================
# STAGE 2: Ablation (5 experiments on ResNet-50)
# ============================================================================
log ""
log "########## STAGE 2: Ablation Study ##########"

# 2.1 Baseline (already done in Stage 1)
log "SKIP: plantdoc_resnet50_baseline (already done)"

# 2.2 KGAR with λ_rel=0
run_exp "stage2_kgar_norel" \
  --model kgar $PD_DATA --backbone resnet50 $KGAR_COMMON \
  --lambda-rel 0 --output-dir runs/plantdoc_resnet50_kgar_norel

# 2.3 KGAR with λ_attr=0
run_exp "stage2_kgar_noattr" \
  --model kgar $PD_DATA --backbone resnet50 $KGAR_COMMON \
  --lambda-attr 0 --output-dir runs/plantdoc_resnet50_kgar_noattr

# 2.4 KGAR with both aux losses off (cls only)
run_exp "stage2_kgar_clsonly" \
  --model kgar $PD_DATA --backbone resnet50 $KGAR_COMMON \
  --lambda-attr 0 --lambda-rel 0 --output-dir runs/plantdoc_resnet50_kgar_clsonly

# 2.5 Full KGAR (already done in Stage 1)
log "SKIP: plantdoc_resnet50_kgar (already done)"

# 2.6 KGAR with λ_rel=0.5 (stronger relation loss)
run_exp "stage2_kgar_rel05" \
  --model kgar $PD_DATA --backbone resnet50 $KGAR_COMMON \
  --lambda-rel 0.5 --output-dir runs/plantdoc_resnet50_kgar_rel05

# 2.7 KGAR with λ_attr=0.5 (stronger attribute loss)
run_exp "stage2_kgar_attr05" \
  --model kgar $PD_DATA --backbone resnet50 $KGAR_COMMON \
  --lambda-attr 0.5 --output-dir runs/plantdoc_resnet50_kgar_attr05

log "STAGE 2 COMPLETE"

# ============================================================================
# STAGE 3: PlantVillage (4 experiments)
# ============================================================================
log ""
log "########## STAGE 3: PlantVillage ##########"

PV_DATA="--dataset-type imagefolder \
  --train-dir $DATA_ROOT/processed/plantvillage/train \
  --val-dir $DATA_ROOT/processed/plantvillage/val \
  --test-dir $DATA_ROOT/processed/plantvillage/test"

PV_COMMON="--epochs 30 --batch-size 64 --seed 42 --amp"

for bb in resnet50 mobilenet_v3_small; do
    run_exp "stage3_plantvillage_${bb}_baseline" \
      --model baseline $PV_DATA --backbone $bb $PV_COMMON \
      --output-dir "runs/plantvillage_${bb}_baseline"

    run_exp "stage3_plantvillage_${bb}_kgar" \
      --model kgar $PV_DATA --backbone $bb $PV_COMMON \
      --knowledge-csv knowledge/disease_knowledge_template.csv \
      --output-dir "runs/plantvillage_${bb}_kgar"
done

log "STAGE 3 COMPLETE"

# ============================================================================
# STAGE 4: FGVC7 (2 experiments)
# ============================================================================
log ""
log "########## STAGE 4: FGVC7 ##########"

FGVC7_DATA="--dataset-type imagefolder \
  --train-dir $DATA_ROOT/processed/plant_pathology_2020/train \
  --val-dir $DATA_ROOT/processed/plant_pathology_2020/val \
  --test-dir $DATA_ROOT/processed/plant_pathology_2020/test"

run_exp "stage4_fgvc7_resnet50_baseline" \
  --model baseline $FGVC7_DATA --backbone resnet50 $COMMON \
  --output-dir runs/fgvc7_resnet50_baseline

run_exp "stage4_fgvc7_resnet50_kgar" \
  --model kgar $FGVC7_DATA --backbone resnet50 $KGAR_COMMON \
  --output-dir runs/fgvc7_resnet50_kgar

log "STAGE 4 COMPLETE"

# ============================================================================
# STAGE 5: FGVC8 multi-label (2 experiments)
# ============================================================================
log ""
log "########## STAGE 5: FGVC8 Multi-Label ##########"

FGVC8_IMG_ROOT="$DATA_ROOT/raw/plant-pathology-2021-fgvc8"

if [ -d "$FGVC8_IMG_ROOT" ]; then
    LABEL_COLS="scab rust healthy multiple_diseases frog_eye_leaf_spot complex powdery_mildew"

    run_exp "stage5_fgvc8_resnet50_baseline" \
      --model baseline \
      --dataset-type multilabel_csv \
      --train-csv "$DATA_ROOT/processed/plant_pathology_2021/train.csv" \
      --val-csv "$DATA_ROOT/processed/plant_pathology_2021/val.csv" \
      --test-csv "$DATA_ROOT/processed/plant_pathology_2021/test.csv" \
      --image-root "$FGVC8_IMG_ROOT" \
      --image-col image --label-cols $LABEL_COLS \
      --backbone resnet50 $COMMON \
      --output-dir runs/fgvc8_resnet50_baseline

    run_exp "stage5_fgvc8_resnet50_kgar" \
      --model kgar \
      --dataset-type multilabel_csv \
      --train-csv "$DATA_ROOT/processed/plant_pathology_2021/train.csv" \
      --val-csv "$DATA_ROOT/processed/plant_pathology_2021/val.csv" \
      --test-csv "$DATA_ROOT/processed/plant_pathology_2021/test.csv" \
      --image-root "$FGVC8_IMG_ROOT" \
      --image-col image --label-cols $LABEL_COLS \
      --backbone resnet50 $KGAR_COMMON \
      --output-dir runs/fgvc8_resnet50_kgar
else
    log "WARNING: FGVC8 image root not found at $FGVC8_IMG_ROOT, skipping Stage 5"
fi

log "STAGE 5 COMPLETE"

# ============================================================================
log ""
log "============================================="
log "ALL EXPERIMENTS COMPLETED"
log "Timestamp: $(date '+%Y-%m-%d %H:%M:%S')"
log "============================================="
