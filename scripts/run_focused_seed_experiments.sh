#!/usr/bin/env bash
# Focused seed experiments after scope reduction.
# Runs only the core 3-seed comparisons and the three strongest knowledge controls.
# Safe to rerun: completed runs with test_metrics.json are skipped.
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_CMD="${PYTHON_CMD:-python}"
DATA_ROOT="${DATA_ROOT:-data}"
LOG_DIR="logs"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR" runs knowledge/variants

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_DIR/focused_seed_${TIMESTAMP}.log"; }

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

PD_DATA=(--dataset-type imagefolder
  --train-dir "$DATA_ROOT/processed/plantdoc/train"
  --val-dir "$DATA_ROOT/processed/plantdoc/val"
  --test-dir "$DATA_ROOT/processed/plantdoc/test")

FGVC7_DATA=(--dataset-type imagefolder
  --train-dir "$DATA_ROOT/processed/plant_pathology_2020/train"
  --val-dir "$DATA_ROOT/processed/plant_pathology_2020/val"
  --test-dir "$DATA_ROOT/processed/plant_pathology_2020/test")

COMMON=(--epochs 50 --batch-size 32 --amp)
KGAR=(--model kgar --knowledge-csv knowledge/disease_knowledge_template.csv)
TUNED=(--lambda-attr 0.2 --lambda-rel 0.5)

log "Focused seed experiment runner started"
log "Python: $PYTHON_CMD"

log "Create/refresh deterministic knowledge variants"
$PYTHON_CMD scripts/make_knowledge_variants.py 2>&1 | tee -a "$LOG_DIR/focused_knowledge_variants_${TIMESTAMP}.log"

for seed in 13 3407; do
    log "Core PlantDoc ResNet-50 tuned comparison seed $seed"
    run_exp "focused_plantdoc_resnet50_baseline_seed${seed}" "runs/plantdoc_resnet50_baseline_seed${seed}" \
      --model baseline "${PD_DATA[@]}" --backbone resnet50 "${COMMON[@]}" --seed "$seed"
    run_exp "focused_plantdoc_resnet50_kgar_rel05_seed${seed}" "runs/plantdoc_resnet50_kgar_rel05_seed${seed}" \
      "${KGAR[@]}" "${PD_DATA[@]}" --backbone resnet50 "${COMMON[@]}" "${TUNED[@]}" --seed "$seed"

    log "Core PlantDoc MobileNetV3 lightweight comparison seed $seed"
    run_exp "focused_plantdoc_mobilenet_v3_small_baseline_seed${seed}" "runs/plantdoc_mobilenet_v3_small_baseline_seed${seed}" \
      --model baseline "${PD_DATA[@]}" --backbone mobilenet_v3_small "${COMMON[@]}" --seed "$seed"
    run_exp "focused_plantdoc_mobilenet_v3_small_kgar_seed${seed}" "runs/plantdoc_mobilenet_v3_small_kgar_seed${seed}" \
      "${KGAR[@]}" "${PD_DATA[@]}" --backbone mobilenet_v3_small "${COMMON[@]}" --seed "$seed"

    log "Core FGVC7 minority/confusable comparison seed $seed"
    run_exp "focused_fgvc7_resnet50_baseline_seed${seed}" "runs/fgvc7_resnet50_baseline_seed${seed}" \
      --model baseline "${FGVC7_DATA[@]}" --backbone resnet50 "${COMMON[@]}" --seed "$seed"
    run_exp "focused_fgvc7_resnet50_kgar_seed${seed}" "runs/fgvc7_resnet50_kgar_seed${seed}" \
      "${KGAR[@]}" "${FGVC7_DATA[@]}" --backbone resnet50 "${COMMON[@]}" --seed "$seed"
done

log "Key knowledge-effectiveness controls on PlantDoc ResNet-50 tuned KGAR"
for seed in 13 42 3407; do
    for variant in random_attr shuffled_mapping no_disease; do
        run_exp "focused_plantdoc_resnet50_${variant}_seed${seed}" "runs/plantdoc_resnet50_kgar_${variant}_seed${seed}" \
          --model kgar --knowledge-csv "knowledge/variants/${variant}.csv" "${PD_DATA[@]}" \
          --backbone resnet50 "${COMMON[@]}" "${TUNED[@]}" --seed "$seed"
    done
done

log "Regenerate focused summaries"
$PYTHON_CMD scripts/analyze_experiment_results.py 2>&1 | tee -a "$LOG_DIR/focused_analysis_${TIMESTAMP}.log"

log "Focused seed experiment runner finished"
