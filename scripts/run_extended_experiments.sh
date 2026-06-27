#!/usr/bin/env bash
# Extended KGAR-Net confirmation experiments.
# Safe to rerun: completed runs with test_metrics.json are skipped.
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_CMD="${PYTHON_CMD:-python}"
DATA_ROOT="${DATA_ROOT:-data}"
LOG_DIR="logs"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR" runs knowledge/variants

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_DIR/extended_experiments_${TIMESTAMP}.log"; }

run_exp() {
    local name="$1"
    local out_dir="$2"
    shift 2
    if [ -f "$out_dir/test_metrics.json" ]; then
        log "SKIP: $name ($out_dir already has test_metrics.json)"
        return 0
    fi
    log "START: $name"
    log "CMD: $PYTHON_CMD src/train.py $* --output-dir $out_dir"
    if $PYTHON_CMD src/train.py "$@" --output-dir "$out_dir" 2>&1 | tee -a "$LOG_DIR/${name}.log"; then
        log "DONE : $name"
        return 0
    fi
    log "FAIL : $name"
    return 1
}

reeval_run() {
    local run_dir="$1"
    if [ ! -f "$run_dir/test_metrics.json" ]; then
        log "SKIP outputs: $run_dir has no test_metrics.json"
        return 0
    fi
    if [ -f "$run_dir/test_outputs.npz" ]; then
        log "SKIP outputs: $run_dir/test_outputs.npz exists"
        return 0
    fi
    log "EXPORT outputs: $run_dir"
    $PYTHON_CMD scripts/evaluate_checkpoint_outputs.py --run-dir "$run_dir" --overwrite 2>&1 | tee -a "$LOG_DIR/reeval_outputs_${TIMESTAMP}.log"
}

PD_DATA=(--dataset-type imagefolder
  --train-dir "$DATA_ROOT/processed/plantdoc/train"
  --val-dir "$DATA_ROOT/processed/plantdoc/val"
  --test-dir "$DATA_ROOT/processed/plantdoc/test")

FGVC7_DATA=(--dataset-type imagefolder
  --train-dir "$DATA_ROOT/processed/plant_pathology_2020/train"
  --val-dir "$DATA_ROOT/processed/plant_pathology_2020/val"
  --test-dir "$DATA_ROOT/processed/plant_pathology_2020/test")

FGVC8_DATA=(--dataset-type multilabel_csv
  --train-csv "$DATA_ROOT/processed/plant_pathology_2021/train.csv"
  --val-csv "$DATA_ROOT/processed/plant_pathology_2021/val.csv"
  --test-csv "$DATA_ROOT/processed/plant_pathology_2021/test.csv"
  --image-root "$DATA_ROOT/raw/plant-pathology-2021-fgvc8/train_images"
  --image-col image
  --label-cols complex frog_eye_leaf_spot healthy powdery_mildew rust scab)

COMMON=(--epochs 50 --batch-size 32 --amp)
COMMON_FGVC8=(--epochs 30 --batch-size 32 --amp)
KGAR=(--model kgar --knowledge-csv knowledge/disease_knowledge_template.csv)

log "Extended experiment runner started"
log "Python: $PYTHON_CMD"

log "Create knowledge variants"
$PYTHON_CMD scripts/make_knowledge_variants.py 2>&1 | tee -a "$LOG_DIR/knowledge_variants_${TIMESTAMP}.log"

log "Backfill probability outputs for completed runs"
for run_dir in runs/*; do
    [ -d "$run_dir" ] || continue
    [ -f "$run_dir/best.pt" ] || continue
    [ -f "$run_dir/args.json" ] || continue
    reeval_run "$run_dir"
done

for seed in 13 3407; do
    log "Stage A: PlantDoc backbone comparison seed $seed"
    for bb in resnet50 mobilenet_v3_small efficientnet_b0 swin_t; do
        run_exp "dr2_plantdoc_${bb}_baseline_seed${seed}" "runs/plantdoc_${bb}_baseline_seed${seed}" \
          --model baseline "${PD_DATA[@]}" --backbone "$bb" "${COMMON[@]}" --seed "$seed"
        run_exp "dr2_plantdoc_${bb}_kgar_seed${seed}" "runs/plantdoc_${bb}_kgar_seed${seed}" \
          "${KGAR[@]}" "${PD_DATA[@]}" --backbone "$bb" "${COMMON[@]}" --seed "$seed"
    done

    log "Stage B: PlantDoc tuned ResNet-50 KGAR seed $seed"
    run_exp "dr2_plantdoc_resnet50_kgar_rel05_seed${seed}" "runs/plantdoc_resnet50_kgar_rel05_seed${seed}" \
      "${KGAR[@]}" "${PD_DATA[@]}" --backbone resnet50 "${COMMON[@]}" --lambda-attr 0.2 --lambda-rel 0.5 --seed "$seed"

    log "Stage C: FGVC7 seed $seed"
    run_exp "dr2_fgvc7_resnet50_baseline_seed${seed}" "runs/fgvc7_resnet50_baseline_seed${seed}" \
      --model baseline "${FGVC7_DATA[@]}" --backbone resnet50 "${COMMON[@]}" --seed "$seed"
    run_exp "dr2_fgvc7_resnet50_kgar_seed${seed}" "runs/fgvc7_resnet50_kgar_seed${seed}" \
      "${KGAR[@]}" "${FGVC7_DATA[@]}" --backbone resnet50 "${COMMON[@]}" --seed "$seed"

    log "Stage D: FGVC8 seed $seed"
    run_exp "dr2_fgvc8_resnet50_baseline_seed${seed}" "runs/fgvc8_resnet50_baseline_seed${seed}" \
      --model baseline "${FGVC8_DATA[@]}" --backbone resnet50 "${COMMON_FGVC8[@]}" --seed "$seed"
    run_exp "dr2_fgvc8_resnet50_kgar_seed${seed}" "runs/fgvc8_resnet50_kgar_seed${seed}" \
      "${KGAR[@]}" "${FGVC8_DATA[@]}" --backbone resnet50 "${COMMON_FGVC8[@]}" --seed "$seed"
done

log "Stage E: knowledge effectiveness controls"
for seed in 13 42 3407; do
    for variant in random_attr shuffled_mapping no_disease; do
        run_exp "dr2_plantdoc_resnet50_${variant}_seed${seed}" "runs/plantdoc_resnet50_kgar_${variant}_seed${seed}" \
          --model kgar --knowledge-csv "knowledge/variants/${variant}.csv" "${PD_DATA[@]}" \
          --backbone resnet50 "${COMMON[@]}" --lambda-attr 0.2 --lambda-rel 0.5 --seed "$seed"
    done
done

for variant in random_edges no_symptom no_visual_terms no_crop_pathogen noise10; do
    run_exp "dr2_plantdoc_resnet50_${variant}_seed42" "runs/plantdoc_resnet50_kgar_${variant}_seed42" \
      --model kgar --knowledge-csv "knowledge/variants/${variant}.csv" "${PD_DATA[@]}" \
      --backbone resnet50 "${COMMON[@]}" --lambda-attr 0.2 --lambda-rel 0.5 --seed 42
done

log "Deep Research 2 experiment runner finished"
