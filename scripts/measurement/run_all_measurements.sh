# Full measurement campaign orchestrator.
# - 15 idle baselines (3 min each, no model)
# - 100 inference runs (5 models × 2 datasets × 10 reps)
# - 60s cooldown between every run
# - Interleaved run order to distribute thermal state across models
#
# Total run time is about 9 hours (180s per run × 115 runs + cooldowns)
# Run with: bash run_all_measurements.sh
# Resume from interruption: edit START_INDEX below
#
# PS! Run clean_slate.sh BEFORE this script. Do NOT run with editor/browser open.

set -e

OUTPUT_DIR="$HOME/thesis/results/energy_runs"
LOG_FILE="$OUTPUT_DIR/orchestrator_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$OUTPUT_DIR"

# config
DURATION=${DURATION:-180}         # 3 minutes per run
COOLDOWN=${COOLDOWN:-60}          # 60 seconds between runs
IDLE_REPS=${IDLE_REPS:-15}         # 15 idle baseline runs
INFERENCE_REPS=${INFERENCE_REPS:-10}     # 10 reps per (model, dataset)


MODELS=("yolov8n" "yolov5n" "ssdlite" "efficientdet_d0" "yolox_nano")
# Filtering datasets via env variable
#   DATASETS_ONLY=coco bash run_all_measurements.sh   # only COCO runs
#   DATASETS_ONLY=kitti bash run_all_measurements.sh  # only KITTI runs
#   (no env var)                                       # both
if [ -n "$DATASETS_ONLY" ]; then
    IFS=',' read -ra DATASETS <<< "$DATASETS_ONLY"
else
    DATASETS=("coco" "kitti")
fi

# resume support 
# to resume after interruption/error, set this to the index of the last completed run + 1
# (Look at the log file to determine where you left off)
START_INDEX=${START_INDEX:-0}


log() {
    echo "$(date -u +'%Y-%m-%d %H:%M:%S')  $*" | tee -a "$LOG_FILE"
}

run_idle() {
    local rep=$1
    log "[IDLE rep=$rep] Starting"
    python "$HOME/thesis/scripts/measurement/run_measurement.py" \
        --idle --rep "$rep" \
        --duration "$DURATION" \
        --output-dir "$OUTPUT_DIR" >> "$LOG_FILE" 2>&1
    log "[IDLE rep=$rep] Done"
}

run_inference() {
    local model=$1
    local dataset=$2
    local rep=$3
    log "[INF model=$model dataset=$dataset rep=$rep] Starting"
    python "$HOME/thesis/scripts/measurement/run_measurement.py" \
        --model "$model" --dataset "$dataset" --rep "$rep" \
        --duration "$DURATION" \
        --output-dir "$OUTPUT_DIR" >> "$LOG_FILE" 2>&1
    log "[INF model=$model dataset=$dataset rep=$rep] Done"
}

cooldown() {
    log "Cooling down for ${COOLDOWN}s"
    sleep "$COOLDOWN"
}

# build run
# Idle baselines first (15 runs), then interleaved inference runs.
# Interleave order: cycle through (model, dataset) pairs across reps.
#   rep1: yolov8n_coco, yolov5n_coco, ssdlite_coco, ..., yolox_nano_kitti
#   rep2: yolov8n_coco, yolov5n_coco, ...

PLAN=()
# Allow skipping idle baselines (useful for second-session runs)
if [ "${SKIP_IDLE:-0}" != "1" ]; then
    for ((rep=1; rep<=IDLE_REPS; rep++)); do
        PLAN+=("idle:$rep")
    done
else
    log "Skipping idle baselines (SKIP_IDLE=1)"
fi

for ((rep=1; rep<=INFERENCE_REPS; rep++)); do
    for model in "${MODELS[@]}"; do
        for dataset in "${DATASETS[@]}"; do
            PLAN+=("inf:$model:$dataset:$rep")
        done
    done
done

TOTAL=${#PLAN[@]}

log "Measurement campaign"
log "Total runs: $TOTAL ($IDLE_REPS idle + $((TOTAL - IDLE_REPS)) inference)"
log "Duration per run: ${DURATION}s + ${COOLDOWN}s cooldown"
log "Estimated wall time: $((TOTAL * (DURATION + COOLDOWN) / 60)) minutes"
log "Output dir: $OUTPUT_DIR"
log "Starting at index: $START_INDEX"
log ""

START_TIME=$(date +%s)

for ((i=START_INDEX; i<TOTAL; i++)); do
    item="${PLAN[$i]}"
    elapsed_min=$(( ($(date +%s) - START_TIME) / 60 ))
    remaining=$((TOTAL - i))
    eta_min=$((remaining * (DURATION + COOLDOWN) / 60))
    log "Run $((i+1))/$TOTAL  (elapsed ${elapsed_min}m, ETA ${eta_min}m)"

    IFS=':' read -r kind a b c <<< "$item"
    if [ "$kind" = "idle" ]; then
        run_idle "$a"
    else
        run_inference "$a" "$b" "$c"
    fi

    # Cooldown between runs
    if [ "$i" -lt $((TOTAL - 1)) ]; then
        cooldown
    fi
done

ELAPSED_TOTAL=$(( ($(date +%s) - START_TIME) / 60 ))
log ""
log "Campaign complete. Wall time: ${ELAPSED_TOTAL} min. Outputs: $OUTPUT_DIR"