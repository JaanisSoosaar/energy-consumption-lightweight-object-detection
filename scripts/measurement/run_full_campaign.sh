# Runs the entire measurement campaign end to end
# - Clean slate (sudo)
# - Thermal stabilization wait
# - Preflight verification
# - Smoke test (optional)
# - Real campaign
# - Restore normal state (sudo)
#
# Usage:
#   bash run_full_campaign.sh
#
# This script DOES require sudo for clean_slate and restore_normal phases.
# It will ask for sudo password once at start

set -e

SCRIPT_DIR="$HOME/thesis/scripts/measurement"
# check for scripts
for script in clean_slate.sh preflight_check.sh run_all_measurements.sh restore_normal.sh; do
    if [ ! -f "$SCRIPT_DIR/$script" ]; then
        echo "ERROR: Missing required script: $SCRIPT_DIR/$script"
        exit 1
    fi
done

LOG_DIR="$HOME/thesis/results/campaign_logs"
mkdir -p "$LOG_DIR"
MASTER_LOG="$LOG_DIR/full_campaign_$(date +%Y%m%d_%H%M%S).log"

log() {
    echo "$(date -u +'%H:%M:%S')  $*" | tee -a "$MASTER_LOG"
}

confirm() {
    local prompt="$1"
    read -p "$prompt [y/N] " -n 1 -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        log "User aborted."
        exit 1
    fi
}

# Pre-checks
log "Master measurement campaign"
log "Master log: $MASTER_LOG"
log ""

# Confirm sudo upfront so it doesn't prompt mid-run
log "Need sudo for clean_slate and restore_normal phases."
sudo -v
# Keep sudo active until the end
( while true; do sudo -n true; sleep 60; kill -0 $$ 2>/dev/null || exit; done ) &
SUDO_KEEPER_PID=$!
trap "kill $SUDO_KEEPER_PID 2>/dev/null" EXIT

log ""
log "Campaign overview:"
log "  Phase 1: Clean slate (~30 sec)"
log "  Phase 2: Thermal stabilization (5 min)"
log "  Phase 3: Preflight verification (10 sec)"
log "  Phase 4: Smoke test (optional, ~3 min)"
log "  Phase 5: Real campaign (~10 hours)"
log "  Phase 6: Restore normal state (~10 sec)"
log ""
confirm "Proceed?"

# Phase 1: Clean slate
log ""
log "Phase 1: Clean slate"
sudo bash "$SCRIPT_DIR/clean_slate.sh" 2>&1 | tee -a "$MASTER_LOG"

# Phase 2: Thermal stabilization
log ""
log "Phase 2: Thermal stabilization (5 minutes)"
log "Letting CPU settle to baseline before measurements..."
for remaining in 300 240 180 120 60; do
    log "  $remaining seconds remaining..."
    sleep 60
done
log "Stabilization complete."

# Show temperature after stabilization
TEMP=$(sensors 2>/dev/null | grep -E "^Package id 0" | grep -oE '\+[0-9]+\.[0-9]+' | head -1 | tr -d '+')
log "CPU package temp after stabilization: ${TEMP} C"

# Phase 3: Preflight verification
log ""
log "Phase 3: Preflight verification"
bash "$SCRIPT_DIR/preflight_check.sh" > "$LOG_DIR/preflight_during_campaign_$(date +%Y%m%d_%H%M%S).log" 2>&1
log "Preflight log saved. Reviewing key checks..."

# Quick sanity checks
GOV=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
TURBO=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo)
NET=$(nmcli networking)
AC=$(cat /sys/class/power_supply/AC*/online 2>/dev/null | head -1)

log "  Governor:   $GOV (expected: performance)"
log "  Turbo:      $TURBO (expected: 1)"
log "  Network:    $NET (expected: disabled)"
log "  AC online:  $AC (expected: 1)"

if [ "$GOV" != "performance" ] || [ "$TURBO" != "1" ] || [ "$NET" != "disabled" ] || [ "$AC" != "1" ]; then
    log "WARNING: One or more checks failed."
    confirm "Continue anyway?"
fi

# Phase 4: Smoke test (optional)
log ""
log "Phase 4: Smoke test"
log "Recommended: run a 2-3 minute smoke test before committing to 10 hours."
echo ""
read -p "Run smoke test? [Y/n] " -n 1 -r
echo ""
if [[ ! $REPLY =~ ^[Nn]$ ]]; then
    log "Running smoke test (DURATION=10, COOLDOWN=5, 2 idle + 1 inference per condition)..."
    DURATION=10 COOLDOWN=5 IDLE_REPS=2 INFERENCE_REPS=1 \
        bash "$SCRIPT_DIR/run_all_measurements.sh" 2>&1 | tee -a "$MASTER_LOG"
    log "Smoke test complete."
    log ""
    confirm "Smoke test passed. Proceed to full campaign?"
else
    log "Smoke test skipped."
    confirm "Skip smoke test and proceed directly to full campaign?"
fi

# Phase 5: Real campaign, choose scope
log ""
log "Phase 5: Real campaign"
log ""
log "Choose campaign scope:"
log "  1) COCO only      (~3.5 hours: 15 idle + 50 inference runs)"
log "  2) KITTI only     (~2.5 hours: 50 inference runs, no idle)"
log "  3) Both (full)    (~10 hours: 15 idle + 100 inference runs)"
log ""
read -p "Enter 1, 2, or 3: " -n 1 -r SCOPE
echo ""

case "$SCOPE" in
    1)
        log "Running COCO-only campaign"
        log "Started at: $(date)"
        log ""
        DURATION=180 COOLDOWN=60 IDLE_REPS=15 INFERENCE_REPS=10 \
            DATASETS_ONLY=coco \
            bash "$SCRIPT_DIR/run_all_measurements.sh" 2>&1 | tee -a "$MASTER_LOG"
        ;;
    2)
        log "Running KITTI-only campaign (skipping idle baselines)"
        log "  This assumes idle baselines already exist from a previous COCO session."
        log "Started at: $(date)"
        log ""
        DURATION=180 COOLDOWN=60 INFERENCE_REPS=10 \
            DATASETS_ONLY=kitti SKIP_IDLE=1 \
            bash "$SCRIPT_DIR/run_all_measurements.sh" 2>&1 | tee -a "$MASTER_LOG"
        ;;
    3)
        log "Running full campaign (both COCO and KITTI)"
        log "Started at: $(date)"
        log ""
        DURATION=180 COOLDOWN=60 IDLE_REPS=15 INFERENCE_REPS=10 \
            bash "$SCRIPT_DIR/run_all_measurements.sh" 2>&1 | tee -a "$MASTER_LOG"
        ;;
    *)
        log "Invalid scope. Aborting."
        exit 1
        ;;
esac

log ""
log "Phase 5 complete"
log "Finished at: $(date)"

# Phase 6: Restore normal state
log ""
log "Phase 6: Restoring normal system state"
sudo bash "$SCRIPT_DIR/restore_normal.sh" 2>&1 | tee -a "$MASTER_LOG"

log ""
log "CAMPAIGN COMPLETE"
log "Results: $HOME/thesis/results/energy_runs/"
log "Log: $MASTER_LOG"
log ""
