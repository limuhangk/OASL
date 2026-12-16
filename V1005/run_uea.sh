#!/usr/bin/env bash
set -uo pipefail

# Shapelet V7 UEA experiments:
#   V6 backbone + standalone Occ CE; fixed residual only; sweep alpha in {0.1,0.2,0.3}.
#
# Examples:
#   DATASETS_TEXT="BasicMotions" ABLATIONS_TEXT="V7 V7_FIXED" USE_CPU=1 EPOCHS=2 bash V1005/run_uea.sh
#   DATASETS_TEXT="BasicMotions" ABLATIONS_TEXT="V1005_TRI_GINI" USE_CPU=1 EPOCHS=2 bash V1005/run_uea.sh
#   DATASETS_TEXT="BasicMotions" ABLATIONS_TEXT="V7_FIXED" ALPHAS_TEXT="0.1 0.2 0.3" bash V1005/run_uea.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR"

if [[ -n "${UEA_DATA_ROOT:-}" ]]; then
    DATA_ROOT="$UEA_DATA_ROOT"
elif [[ -d "${PROJECT_DIR}/data/UEA" ]]; then
    DATA_ROOT="${PROJECT_DIR}/data/UEA"
else
    DATA_ROOT="${PROJECT_DIR}/data/UEA"
fi

OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/outputs}"
NUM_SHAPELET="${NUM_SHAPELET:-10}"
SHAPELET_LEN="${SHAPELET_LEN:-0.05,0.1,0.2,0.3,0.5,0.8}"
SHAPELETS_PER_SCALE="${SHAPELETS_PER_SCALE:-}"
EPSILON="${EPSILON:-1.0}"
DISTANCE_FUNC="${DISTANCE_FUNC:-euclidean}"
MEMORY_EFFICIENT="${MEMORY_EFFICIENT:-false}"
DROPOUT="${DROPOUT:-0.0}"
LAMBDA_REG="${LAMBDA_REG:-0.1}"
LAMBDA_DIV="${LAMBDA_DIV:-0.1}"
LAMBDA_SBM="${LAMBDA_SBM:-1.0}"
LAMBDA_OCC="${LAMBDA_OCC:-1.0}"
LAMBDA_MERGED="${LAMBDA_MERGED:-1.0}"
LAMBDA_INCEPTION="${LAMBDA_INCEPTION:-1.0}"
LAMBDA_FINAL="${LAMBDA_FINAL:-1.0}"

# Occurrence V7
OCC_DETACH_SHAPELET="${OCC_DETACH_SHAPELET:-1}"
OCC_NORMALIZE_RESPONSE="${OCC_NORMALIZE_RESPONSE:-1}"
OCC_PRESENCE_GATE="${OCC_PRESENCE_GATE:-1}"
OCC_BRANCH_CHANNELS="${OCC_BRANCH_CHANNELS:-8}"
OCC_KERNEL_SIZE="${OCC_KERNEL_SIZE:-40}"
OCC_DEPTH="${OCC_DEPTH:-3}"
OCC_DROPOUT="${OCC_DROPOUT:-0.0}"
OCCURRENCE_RHO="${OCCURRENCE_RHO:-0.5}"
OCCURRENCE_TAU="${OCCURRENCE_TAU:-0.1}"

# Fixed residual fusion
FUSION_DETACH_SBM="${FUSION_DETACH_SBM:-1}"
# ALPHAS_TEXT="${ALPHAS_TEXT:-0.1 0.2 0.3}"
ALPHAS_TEXT="${ALPHAS_TEXT:-0.3}"
# Training
LR="${LR:-5e-3}"
EPOCHS="${EPOCHS:-500}"
BATCH_SIZE="${BATCH_SIZE:-2}"
PATIENCE="${PATIENCE:-30}"
USE_AMP="${USE_AMP:-1}"
USE_CPU="${USE_CPU:-0}"
# SEEDS_TEXT="${SEEDS_TEXT:-42}"
SEEDS_TEXT="${SEEDS_TEXT:-0 42 1234 8237 2023}"
ABLATIONS_TEXT="${ABLATIONS_TEXT:-V1005_TRI_GINI}"
# ABLATIONS_TEXT="${ABLATIONS_TEXT:-V7 V7_FIXED}"

DEFAULT_DATASETS=(
    # "ArticularyWordRecognition"
    # "AtrialFibrillation"
    # "BasicMotions"
    # "CharacterTrajectories"
    # "Cricket"
    # "DuckDuckGeese"
    "EigenWorms"
    # "Epilepsy"
    # "ERing"
    # "EthanolConcentration"
    # "FaceDetection"
    # "FingerMovements"
    # "HandMovementDirection"
    # "Handwriting"
    # "Heartbeat"
    # "InsectWingbeat"
    # "JapaneseVowels"
    # "Libras"
    # "LSST"
    # "MotorImagery"
    # "NATOPS"
    # "PEMS-SF"
    # "PenDigits"
    # "PhonemeSpectra"
    # "RacketSports"
    # "SelfRegulationSCP1"
    # "SelfRegulationSCP2"
    # "SpokenArabicDigits"
    # "StandWalkJump"
    # "UWaveGestureLibrary"
)

if [[ -n "${DATASETS_TEXT:-}" ]]; then
    read -r -a DATASETS <<< "$DATASETS_TEXT"
else
    DATASETS=("${DEFAULT_DATASETS[@]}")
fi
read -r -a ABLATIONS <<< "$ABLATIONS_TEXT"

EXTRA_ARGS=()
if [[ "$USE_AMP" == "1" && "$USE_CPU" != "1" ]]; then
    EXTRA_ARGS+=(--amp)
fi
if [[ "$USE_CPU" == "1" ]]; then
    EXTRA_ARGS+=(--cpu)
fi
if [[ -n "$SHAPELETS_PER_SCALE" ]]; then
    EXTRA_ARGS+=(--num_shapelet_per_scale "$SHAPELETS_PER_SCALE")
fi

for dataset in "${DATASETS[@]}"; do
    for seed in ${SEEDS_TEXT}; do
        for model in "${ABLATIONS[@]}"; do
            if [[ "$model" == "V7" || "$model" == "SBMV7" ]]; then
                ALPHAS=(0.0)
            else
                read -r -a ALPHAS <<< "$ALPHAS_TEXT"
            fi
            for alpha in "${ALPHAS[@]}"; do
                echo "========== Dataset: ${dataset} | seed=${seed} | model=${model} | alpha=${alpha} =========="
                python "${PROJECT_DIR}/run.py" \
                    --data_root "$DATA_ROOT" \
                    --dataset "$dataset" \
                    --model "$model" \
                    --num_shapelet "$NUM_SHAPELET" \
                    --scale_shapelet_len "$SHAPELET_LEN" \
                    --epsilon "$EPSILON" \
                    --distance_func "$DISTANCE_FUNC" \
                    --memory_efficient "$MEMORY_EFFICIENT" \
                    --dropout "$DROPOUT" \
                    --lambda_reg "$LAMBDA_REG" \
                    --lambda_div "$LAMBDA_DIV" \
                    --lambda_sbm "$LAMBDA_SBM" \
                    --lambda_occ "$LAMBDA_OCC" \
                    --lambda_merged "$LAMBDA_MERGED" \
                    --lambda_inception "$LAMBDA_INCEPTION" \
                    --lambda_final "$LAMBDA_FINAL" \
                    --occ_detach_shapelet "$OCC_DETACH_SHAPELET" \
                    --occ_normalize_response "$OCC_NORMALIZE_RESPONSE" \
                    --occ_presence_gate "$OCC_PRESENCE_GATE" \
                    --occ_branch_channels "$OCC_BRANCH_CHANNELS" \
                    --occ_kernel_size "$OCC_KERNEL_SIZE" \
                    --occ_depth "$OCC_DEPTH" \
                    --occ_dropout "$OCC_DROPOUT" \
                    --occurrence_rho "$OCCURRENCE_RHO" \
                    --occurrence_tau "$OCCURRENCE_TAU" \
                    --fusion_detach_sbm "$FUSION_DETACH_SBM" \
                    --occurrence_alpha "$alpha" \
                    --lr "$LR" \
                    --train_epochs "$EPOCHS" \
                    --batch_size "$BATCH_SIZE" \
                    --patience "$PATIENCE" \
                    --output_dir "$OUTPUT_DIR" \
                    --seed "$seed" \
                    "${EXTRA_ARGS[@]}" \
                    && echo "[OK] ${dataset} ${model} alpha=${alpha}" \
                    || echo "[FAIL] ${dataset} ${model} alpha=${alpha} skipped (OOM or error)"
                echo ""
            done
        done
    done
done

echo "All done. Results at: ${OUTPUT_DIR}/result/all_results.csv"
