# Clean-slate system preparation for energy measurement.
# For HP EliteBook 840 G8, Ubuntu 24.04.
# Run with: sudo bash clean_slate.sh
# Reverse with: sudo bash restore_normal.sh

set -e

echo "=== Clean-slate setup for energy measurement ==="
echo "Date: $(date)"
echo ""

# 1. Verify AC power
AC_ONLINE=$(cat /sys/class/power_supply/AC*/online 2>/dev/null | head -1)
if [ "$AC_ONLINE" != "1" ]; then
    echo "ERROR: AC power not detected. Plug in the charger before measuring."
    exit 1
fi
echo "[OK] AC power connected"

# 2. Stop power-profiles-daemon (conflicts with manual CPU governor)
systemctl stop power-profiles-daemon 2>/dev/null && echo "[OK] Stopped power-profiles-daemon" || true

# 3. Disable Intel Turbo Boost (deterministic CPU frequency)
echo 1 | tee /sys/devices/system/cpu/intel_pstate/no_turbo > /dev/null
TURBO=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo)
if [ "$TURBO" = "1" ]; then
    echo "[OK] Turbo Boost disabled"
else
    echo "[WARN] Could not disable Turbo Boost"
fi

# 4. Set CPU governor to performance on all cores
cpupower frequency-set -g performance > /dev/null 2>&1
GOV=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
if [ "$GOV" = "performance" ]; then
    echo "[OK] CPU governor: performance (all cores)"
else
    echo "[WARN] CPU governor: $GOV (expected performance)"
fi

# 5. Stop background services that wake the CPU
systemctl stop unattended-upgrades 2>/dev/null && echo "[OK] Stopped unattended-upgrades" || true
systemctl stop apt-daily.timer apt-daily-upgrade.timer 2>/dev/null && echo "[OK] Stopped apt timers" || true
systemctl stop snapd.refresh.timer 2>/dev/null && echo "[OK] Stopped snap refresh timer" || true
systemctl stop snapd 2>/dev/null && echo "[OK] Stopped snapd" || true
systemctl stop fwupd-refresh.timer 2>/dev/null && echo "[OK] Stopped fwupd-refresh timer" || true
systemctl stop sysstat-collect.timer 2>/dev/null && echo "[OK] Stopped sysstat-collect timer" || true
systemctl stop motd-news.timer 2>/dev/null && echo "[OK] Stopped motd-news timer" || true
systemctl stop logrotate.timer 2>/dev/null && echo "[OK] Stopped logrotate timer" || true
systemctl stop dpkg-db-backup.timer 2>/dev/null && echo "[OK] Stopped dpkg-db-backup timer" || true
systemctl stop systemd-tmpfiles-clean.timer 2>/dev/null && echo "[OK] Stopped tmpfiles-clean timer" || true
systemctl stop man-db.timer 2>/dev/null && echo "[OK] Stopped man-db timer" || true
systemctl stop e2scrub_all.timer 2>/dev/null && echo "[OK] Stopped e2scrub timer" || true
systemctl stop fstrim.timer 2>/dev/null && echo "[OK] Stopped fstrim timer" || true
systemctl stop update-notifier-download.timer 2>/dev/null && echo "[OK] Stopped update-notifier timer" || true
systemctl stop tracker-miner-fs-3 2>/dev/null || true
systemctl stop packagekit 2>/dev/null || true
systemctl stop cups.service cups-browsed.service 2>/dev/null && echo "[OK] Stopped CUPS" || true
systemctl stop avahi-daemon 2>/dev/null && echo "[OK] Stopped avahi" || true

# 6. Stop Bluetooth (radio polling adds psys noise)
systemctl stop bluetooth 2>/dev/null && echo "[OK] Stopped bluetooth" || true
rfkill block bluetooth 2>/dev/null && echo "[OK] Bluetooth radio off" || true

# 7. Disable Wi-Fi network
nmcli networking off 2>/dev/null && echo "[OK] Network disabled" || echo "[WARN] Could not disable network"
rfkill block wifi 2>/dev/null && echo "[OK] Wi-Fi radio off" || true

# 8. Stop GNOME-related services that waste CPU (display stays on for the script's run)
# (Not stopping gnome-shell because we want to keep terminal usable.)

# 9. Show currently busy processes (for visual verification)
echo ""
echo "=== Top CPU consumers right now ==="
ps aux --sort=-%cpu | head -10

# 10. Close known noisy applications (with confirmation)
echo ""
echo "=== Checking for noisy applications ==="
APPS_TO_KILL=()
pgrep -i firefox >/dev/null 2>&1 && APPS_TO_KILL+=("firefox")
pgrep -i "code$" >/dev/null 2>&1 && APPS_TO_KILL+=("code (VS Code)")
pgrep -i chromium >/dev/null 2>&1 && APPS_TO_KILL+=("chromium")
pgrep -i chrome >/dev/null 2>&1 && APPS_TO_KILL+=("chrome")
pgrep -i thunderbird >/dev/null 2>&1 && APPS_TO_KILL+=("thunderbird")
pgrep -i slack >/dev/null 2>&1 && APPS_TO_KILL+=("slack")
pgrep -i spotify >/dev/null 2>&1 && APPS_TO_KILL+=("spotify")
pgrep -i discord >/dev/null 2>&1 && APPS_TO_KILL+=("discord")
pgrep -i teams >/dev/null 2>&1 && APPS_TO_KILL+=("teams")
pgrep -i zoom >/dev/null 2>&1 && APPS_TO_KILL+=("zoom")
pgrep -i gnome-control-center >/dev/null 2>&1 && APPS_TO_KILL+=("gnome-control-center")

if [ ${#APPS_TO_KILL[@]} -eq 0 ]; then
    echo "[OK] No noisy applications detected"
else
    echo "Found running applications that will affect measurements:"
    for app in "${APPS_TO_KILL[@]}"; do
        echo "  - $app"
    done
    echo ""
    echo "WARNING: Kill these applications? Unsaved work will be lost."
    echo "         (You should save important work in browser tabs etc. first.)"
    read -p "Kill these now? [y/N] " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        pkill -i firefox 2>/dev/null && echo "[OK] Killed firefox" || true
        pkill -i "^code$" 2>/dev/null && echo "[OK] Killed VS Code" || true
        pkill -i chromium 2>/dev/null && echo "[OK] Killed chromium" || true
        pkill -i chrome 2>/dev/null && echo "[OK] Killed chrome" || true
        pkill -i thunderbird 2>/dev/null && echo "[OK] Killed thunderbird" || true
        pkill -i slack 2>/dev/null && echo "[OK] Killed slack" || true
        pkill -i spotify 2>/dev/null && echo "[OK] Killed spotify" || true
        pkill -i discord 2>/dev/null && echo "[OK] Killed discord" || true
        pkill -i teams 2>/dev/null && echo "[OK] Killed teams" || true
        pkill -i zoom 2>/dev/null && echo "[OK] Killed zoom" || true
        pkill -i gnome-control-center 2>/dev/null && echo "[OK] Killed gnome-control-center" || true
        sleep 2
        echo "[OK] Applications closed"
    else
        echo "[SKIP] Applications NOT killed. Close them manually before launching campaign."
    fi
fi

# 11. Show CPU temperature
echo ""
echo "=== Current CPU temperature ==="
sensors 2>/dev/null | grep -E "Package id|Core" || echo "lm-sensors output unavailable"

# 12. Show RAPL state
echo ""
echo "=== RAPL counters available ==="
ls /sys/class/powercap/intel-rapl:*/name 2>/dev/null | while read f; do
    NAME=$(cat "$f")
    DIR=$(dirname "$f")
    ENERGY=$(cat "$DIR/energy_uj" 2>/dev/null || echo "ERROR_READ_DENIED")
    echo "  $DIR ($NAME): $ENERGY uJ"
done

echo ""
echo "=== Setup complete ==="
echo ""
echo "Next steps:"
echo "  1. Wait 5 minutes for thermal stabilization"
echo "  2. Re-run preflight_check.sh to verify clean state"
echo "  3. Launch run_all_measurements.sh"
echo ""
echo "Or use the master orchestrator: bash run_full_campaign.sh"