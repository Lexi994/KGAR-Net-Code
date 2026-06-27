#!/usr/bin/env bash
# Resume experiments from MobileNetV3 after fixing the feature_dim bug
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
PYTHON_CMD="${PYTHON_CMD:-python}"
DATA_ROOT="${DATA_ROOT:-data}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="logs"
mkdir -p "$LOG_DIR" runs

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_DIR/resume_${TIMESTAMP}.log"; }

run_exp() {
    local name="$1"; shift
    log "START: $name"
    if $PYTHON_CMD src/train.py "$@" 2>&1 | tee -a "$LOG_DIR/${name}.log"; then
        log "DONE : $name"
        return 0
    else
        log "FAIL : $name (exit code $?)"
        return 1
    fi
}

COMMON="--epochs 50 --batch-size 32 --seed 42 --amp"
KGAR_COMMON="$COMMON --knowledge-csv knowledge/disease_knowledge_template.csv"
PD_DATA="--dataset-type imagefolder --train-dir $DATA_ROOT/processed/plantdoc/train --val-dir $DATA_ROOT/processed/plantdoc/val --test-dir $DATA_ROOT/processed/plantdoc/test"

log "====== RESUME: Stage 1 from MobileNetV3 ======"

# === Remaining Stage 1: MobileNetV3, EfficientNet-B0, Swin-T ===
for bb in mobilenet_v3_small efficientnet_b0 swin_t; do
    run_exp "s1_${bb}_baseline" --model baseline $PD_DATA --backbone $bb $COMMON --output-dir "runs/plantdoc_${bb}_baseline"
    run_exp "s1_${bb}_kgar" --model kgar $PD_DATA --backbone $bb $KGAR_COMMON --output-dir "runs/plantdoc_${bb}_kgar"
done
log "STAGE 1 DONE"

# === Stage 2: Ablation ===
log "====== STAGE 2: Ablation ======"
run_exp "s2_kgar_norel" --model kgar $PD_DATA --backbone resnet50 $KGAR_COMMON --lambda-rel 0 --output-dir runs/plantdoc_resnet50_kgar_norel
run_exp "s2_kgar_noattr" --model kgar $PD_DATA --backbone resnet50 $KGAR_COMMON --lambda-attr 0 --output-dir runs/plantdoc_resnet50_kgar_noattr
run_exp "s2_kgar_clsonly" --model kgar $PD_DATA --backbone resnet50 $KGAR_COMMON --lambda-attr 0 --lambda-rel 0 --output-dir runs/plantdoc_resnet50_kgar_clsonly
run_exp "s2_kgar_rel05" --model kgar $PD_DATA --backbone resnet50 $KGAR_COMMON --lambda-rel 0.5 --output-dir runs/plantdoc_resnet50_kgar_rel05
run_exp "s2_kgar_attr05" --model kgar $PD_DATA --backbone resnet50 $KGAR_COMMON --lambda-attr 0.5 --output-dir runs/plantdoc_resnet50_kgar_attr05
log "STAGE 2 DONE"

# === Stage 3: PlantVillage ===
log "====== STAGE 3: PlantVillage ======"
PV_DATA="--dataset-type imagefolder --train-dir $DATA_ROOT/processed/plantvillage/train --val-dir $DATA_ROOT/processed/plantvillage/val --test-dir $DATA_ROOT/processed/plantvillage/test"
PV_COMMON="--epochs 30 --batch-size 64 --seed 42 --amp"
for bb in resnet50 mobilenet_v3_small; do
    run_exp "s3_pv_${bb}_baseline" --model baseline $PV_DATA --backbone $bb $PV_COMMON --output-dir "runs/plantvillage_${bb}_baseline"
    run_exp "s3_pv_${bb}_kgar" --model kgar $PV_DATA --backbone $bb $PV_COMMON --knowledge-csv knowledge/disease_knowledge_template.csv --output-dir "runs/plantvillage_${bb}_kgar"
done
log "STAGE 3 DONE"

# === Stage 4: FGVC7 ===
log "====== STAGE 4: FGVC7 ======"
FGVC7_DATA="--dataset-type imagefolder --train-dir $DATA_ROOT/processed/plant_pathology_2020/train --val-dir $DATA_ROOT/processed/plant_pathology_2020/val --test-dir $DATA_ROOT/processed/plant_pathology_2020/test"
run_exp "s4_fgvc7_r50_base" --model baseline $FGVC7_DATA --backbone resnet50 $COMMON --output-dir runs/fgvc7_resnet50_baseline
run_exp "s4_fgvc7_r50_kgar" --model kgar $FGVC7_DATA --backbone resnet50 $KGAR_COMMON --output-dir runs/fgvc7_resnet50_kgar
log "STAGE 4 DONE"

# === Stage 5: FGVC8 (multi-label) ===
log "====== STAGE 5: FGVC8 ======"
FGVC8_IMG="$DATA_ROOT/raw/plant-pathology-2021-fgvc8"
if [ -d "$FGVC8_IMG" ]; then
    LABELS="scab rust healthy multiple_diseases frog_eye_leaf_spot complex powdery_mildew"
    run_exp "s5_fgvc8_r50_base" --model baseline --dataset-type multilabel_csv \
      --train-csv "$DATA_ROOT/processed/plant_pathology_2021/train.csv" \
      --val-csv "$DATA_ROOT/processed/plant_pathology_2021/val.csv" \
      --test-csv "$DATA_ROOT/processed/plant_pathology_2021/test.csv" \
      --image-root "$FGVC8_IMG" --image-col image --label-cols $LABELS \
      --backbone resnet50 $COMMON --output-dir runs/fgvc8_resnet50_baseline
    run_exp "s5_fgvc8_r50_kgar" --model kgar --dataset-type multilabel_csv \
      --train-csv "$DATA_ROOT/processed/plant_pathology_2021/train.csv" \
      --val-csv "$DATA_ROOT/processed/plant_pathology_2021/val.csv" \
      --test-csv "$DATA_ROOT/processed/plant_pathology_2021/test.csv" \
      --image-root "$FGVC8_IMG" --image-col image --label-cols $LABELS \
      --backbone resnet50 $KGAR_COMMON --output-dir runs/fgvc8_resnet50_kgar
else
    log "WARNING: FGVC8 images not found, skip Stage 5"
fi
log "STAGE 5 DONE"
log "====== ALL EXPERIMENTS COMPLETE ======"
