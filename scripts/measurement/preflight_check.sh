# Pre-flight system state check.
# Captures everything relevant to measurement reproducibility and cleanliness.
# Run AFTER clean_slate.sh, BEFORE run_all_measurements.sh.
# All output is also written to a timestamped log file.

OUTPUT_DIR="$HOME/thesis/results/preflight_logs"
LOG_FILE="$OUTPUT_DIR/preflight_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$OUTPUT_DIR"

run_check() {
    local label="$1"
    shift
    echo "" | tee -a "$LOG_FILE"
    echo "===== $label =====" | tee -a "$LOG_FILE"
    "$@" 2>&1 | tee -a "$LOG_FILE"
}

{
    echo "================================================"
    echo " PRE-FLIGHT SYSTEM STATE CHECK"
    echo " Date: $(date)"
    echo " Host: $(hostname)"
    echo " User: $(whoami)"
    echo " Kernel: $(uname -r)"
    echo "================================================"
} | tee "$LOG_FILE"

# Hardware
run_check "CPU model and frequency" lscpu
run_check "Memory" free -h
run_check "Distribution" lsb_release -a 2>/dev/null

# Power state
run_check "AC adapter online (must be 1)" \
    bash -c 'cat /sys/class/power_supply/AC*/online 2>/dev/null'
run_check "Battery status (should be Charging or Full)" \
    bash -c 'cat /sys/class/power_supply/BAT*/status 2>/dev/null; cat /sys/class/power_supply/BAT*/capacity 2>/dev/null'

# CPU governor + turbo state (set by clean_slate.sh)
run_check "CPU governor (should be 'performance')" \
    bash -c 'for c in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo "$c: $(cat $c)"; done | head -8'
run_check "Turbo Boost (should be 1 = disabled)" \
    cat /sys/devices/system/cpu/intel_pstate/no_turbo
run_check "Current CPU frequencies" \
    bash -c 'for c in /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq; do echo "$c: $(cat $c) kHz"; done | head -8'

# Thermal state
run_check "Thermal zones" \
    bash -c 'for z in /sys/class/thermal/thermal_zone*; do
        type=$(cat $z/type 2>/dev/null)
        temp=$(cat $z/temp 2>/dev/null)
        if [ -n "$temp" ]; then
            echo "$z ($type): $((temp/1000)) C"
        fi
    done'
run_check "lm-sensors output" sensors

# RAPL availability
run_check "RAPL domains and read permissions" \
    bash -c 'for d in /sys/class/powercap/intel-rapl:*/name; do
        dir=$(dirname $d)
        name=$(cat $d)
        energy_file="$dir/energy_uj"
        if [ -r "$energy_file" ]; then
            echo "[OK]  $dir ($name): $(cat $energy_file) uJ"
        else
            echo "[FAIL] $dir ($name): cannot read $energy_file"
        fi
    done'

# Network state (should be off for measurements)
run_check "Network state (should be 'disabled')" nmcli networking
run_check "Active network connections (should be empty)" \
    bash -c 'nmcli --fields NAME,TYPE,DEVICE connection show --active 2>/dev/null | head -5'
run_check "Bluetooth state" \
    bash -c 'bluetoothctl show 2>/dev/null | grep -E "Powered|Discovering" || echo "bluetoothctl not available"'

# What is currently running
run_check "Top 15 processes by CPU usage" \
    bash -c 'ps aux --sort=-%cpu | head -16'
run_check "Top 10 processes by memory" \
    bash -c 'ps aux --sort=-%mem | head -11'

# System services that could wake the CPU
run_check "Currently running services (should be minimal)" \
    bash -c 'systemctl list-units --type=service --state=running --no-pager --no-legend | wc -l; echo "(count above)"; systemctl list-units --type=service --state=running --no-pager --no-legend'

run_check "Active timers (could fire during measurement)" \
    bash -c 'systemctl list-timers --no-pager --no-legend | head -20'

# User-level processes
run_check "User-level systemd units" \
    bash -c 'systemctl --user list-units --state=running --no-pager --no-legend 2>/dev/null | head -20 || echo "(no user units)"'

# Suspend / sleep prevention
run_check "GNOME idle delay (should be 0 = never)" \
    bash -c 'gsettings get org.gnome.desktop.session idle-delay 2>/dev/null || echo "gsettings not available"'
run_check "GNOME AC suspend behavior (should be nothing)" \
    bash -c 'gsettings get org.gnome.settings-daemon.plugins.power sleep-inactive-ac-type 2>/dev/null || echo "gsettings not available"'

# Snap auto-refresh state
run_check "Snap auto-refresh schedule (should be deferred)" \
    bash -c 'snap refresh --time 2>/dev/null || echo "snap not installed"'

# Disable pending package updates
run_check "Apt daily timer state" \
    bash -c 'systemctl is-active apt-daily.timer 2>/dev/null; systemctl is-active apt-daily-upgrade.timer 2>/dev/null'
run_check "Unattended-upgrades service state" \
    systemctl is-active unattended-upgrades

# Disk and IO
run_check "Disk usage of thesis directory" \
    bash -c 'df -h $HOME/thesis 2>/dev/null | tail -1'
run_check "Free disk space" df -h /

# Python environment
run_check "Python venv" \
    bash -c 'echo "VIRTUAL_ENV=$VIRTUAL_ENV"; which python; python --version'
run_check "Key Python packages" \
    bash -c 'pip list 2>/dev/null | grep -iE "torch|ultralytics|pycoco|opencv|pillow|numpy" | head -15'

# File system check
run_check "Required directories exist" \
    bash -c 'for d in \
        ~/thesis/data/coco/val2017 \
        ~/thesis/data/coco/annotations \
        ~/thesis/data/kitti/training/image_2 \
        ~/thesis/data/kitti/annotations \
        ~/thesis/scripts/measurement \
        ~/thesis/weights/yolox_nano \
        ~/thesis/weights/efficientdet_d0 \
        ; do
        if [ -d "$d" ]; then echo "[OK]  $d"; else echo "[MISSING] $d"; fi
    done'

run_check "Required model files exist" \
    bash -c 'for f in \
        ~/thesis/weights/yolox_nano/yolox_nano.pth \
        ~/thesis/weights/efficientdet_d0/tf_efficientdet_d0_34-f153e0cf.pth \
        ; do
        if [ -f "$f" ]; then
            echo "[OK]  $f ($(du -h $f | cut -f1))"
        else
            echo "[MISSING] $f"
        fi
    done'

# Summary
echo "" | tee -a "$LOG_FILE"
echo "================================================" | tee -a "$LOG_FILE"
echo " Pre-flight check complete." | tee -a "$LOG_FILE"
echo " Log saved to: $LOG_FILE" | tee -a "$LOG_FILE"
echo "================================================" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"
echo "Manual review checklist:" | tee -a "$LOG_FILE"
echo "  [ ] AC adapter shows 1 (plugged in)" | tee -a "$LOG_FILE"
echo "  [ ] CPU governor is 'performance'" | tee -a "$LOG_FILE"
echo "  [ ] Turbo Boost is 1 (disabled)" | tee -a "$LOG_FILE"
echo "  [ ] CPU temp is below 70 C (idle baseline)" | tee -a "$LOG_FILE"
echo "  [ ] All RAPL domains show [OK]" | tee -a "$LOG_FILE"
echo "  [ ] Network is 'disabled'" | tee -a "$LOG_FILE"
echo "  [ ] Top CPU process is your shell, NOT a browser/app/service" | tee -a "$LOG_FILE"
echo "  [ ] No timer fires within next 12 hours" | tee -a "$LOG_FILE"
echo "  [ ] All required files [OK]" | tee -a "$LOG_FILE"