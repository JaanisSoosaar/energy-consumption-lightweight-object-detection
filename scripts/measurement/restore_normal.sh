# Reverse clean-slate setup. Run after all measurements are done.
# Run with: sudo bash restore_normal.sh

echo "=== Restoring normal system state ==="

# Re-enable Turbo Boost
echo 0 | tee /sys/devices/system/cpu/intel_pstate/no_turbo > /dev/null
echo "[OK] Turbo Boost re-enabled"

# Restart power-profiles-daemon
systemctl start power-profiles-daemon 2>/dev/null && echo "[OK] power-profiles-daemon restarted" || true

# Restore default CPU governor
cpupower frequency-set -g powersave > /dev/null 2>&1
echo "[OK] CPU governor restored to powersave"

# Re-enable network and radios
nmcli networking on 2>/dev/null && echo "[OK] Network re-enabled" || true
rfkill unblock wifi 2>/dev/null && echo "[OK] Wi-Fi radio on" || true
rfkill unblock bluetooth 2>/dev/null && echo "[OK] Bluetooth radio on" || true
systemctl start bluetooth 2>/dev/null && echo "[OK] Bluetooth restarted" || true

# Restart background services
for s in unattended-upgrades snapd cups cups-browsed avahi-daemon; do
    systemctl start "$s" 2>/dev/null && echo "[OK] $s restarted" || true
done

# Restart background timers
for t in apt-daily.timer apt-daily-upgrade.timer snapd.refresh.timer \
    fwupd-refresh.timer sysstat-collect.timer motd-news.timer \
    logrotate.timer dpkg-db-backup.timer systemd-tmpfiles-clean.timer \
    man-db.timer e2scrub_all.timer fstrim.timer \
    update-notifier-download.timer; do
    systemctl start "$t" 2>/dev/null || true
done
echo "[OK] Background timers restarted"

echo ""
echo "=== Normal state restored ==="