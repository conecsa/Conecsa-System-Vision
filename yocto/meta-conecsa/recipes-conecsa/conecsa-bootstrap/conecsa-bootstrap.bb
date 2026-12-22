SUMMARY = "Conecsa host configuration for the docker-compose stack"
DESCRIPTION = "Installs the Docker daemon config with the nvidia runtime, the \
GPIO udev rule, tmpfiles.d for /dev/shm, systemd-networkd and Wi-Fi config, \
NTP servers, the SSH hardening drop-in, the host mDNS advertisement, the \
unique-hostname and clock-floor units, and zram/sysctl memory tuning, and \
enables the services the stack expects to find running at boot."
LICENSE = "MIT"
LIC_FILES_CHKSUM = "file://${COMMON_LICENSE_DIR}/MIT;md5=0835ade698e0bcf8506ecda2f7b4f302"

SRC_URI = " \
    file://daemon.json \
    file://50-conecsa-gpio.rules \
    file://conecsa-shm.conf \
    file://20-wired.network \
    file://00-conecsa-ntp.conf \
    file://zram.conf \
    file://99-conecsa-memory.conf \
    file://30-wireless.network \
    file://wpa_supplicant.conf.example \
    file://10-conecsa-sshd-hardening.conf \
    file://conecsa-hub.avahi.service \
    file://conecsa-set-hostname.sh \
    file://conecsa-hostname.service \
    file://10-conecsa-wait-online.conf \
    file://rtl8822ce.conf \
    file://conecsa-fake-hwclock.sh \
    file://conecsa-fake-hwclock.service \
    file://conecsa-fake-hwclock-save.service \
    file://conecsa-fake-hwclock-save.timer \
    file://conecsa-ap-forwarding.service \
    "

S = "${WORKDIR}"

inherit allarch systemd

# On this image GID 999 is already reserved for the systemd/udev "render"
# group. The GPIO rules use that group to preserve the group_add "999" from
# docker-compose.

do_install() {
    # docker daemon
    install -d ${D}${sysconfdir}/docker
    install -m 0644 ${WORKDIR}/daemon.json ${D}${sysconfdir}/docker/daemon.json

    # udev rule
    install -d ${D}${sysconfdir}/udev/rules.d
    install -m 0644 ${WORKDIR}/50-conecsa-gpio.rules \
        ${D}${sysconfdir}/udev/rules.d/50-conecsa-gpio.rules

    # tmpfiles.d for /dev/shm
    install -d ${D}${sysconfdir}/tmpfiles.d
    install -m 0644 ${WORKDIR}/conecsa-shm.conf \
        ${D}${sysconfdir}/tmpfiles.d/conecsa-shm.conf

    # systemd-networkd DHCP fallback for any eth*/en* interface. Without
    # this, the image boots with only docker0 + lo (systemd-networkd is
    # enabled but has no .network match → ignores the physical NIC).
    install -d ${D}${sysconfdir}/systemd/network
    install -m 0644 ${WORKDIR}/20-wired.network \
        ${D}${sysconfdir}/systemd/network/20-wired.network

    # systemd-timesyncd: pin public NTP servers. The .network files ignore
    # DHCP-advertised NTP servers, which can be unreachable on site LANs and
    # would keep timesyncd from falling back to public ones.
    install -d ${D}${sysconfdir}/systemd/timesyncd.conf.d
    install -m 0644 ${WORKDIR}/00-conecsa-ntp.conf \
        ${D}${sysconfdir}/systemd/timesyncd.conf.d/00-conecsa-ntp.conf

    # Override of the zram-swap-init default (meta-openembedded zram_0.2.bb).
    # Without this file zram allocates 100% of RAM with lz4; with it the
    # device drops to 50% of RAM with lzo-rle (the only algorithm every
    # fielded kernel is guaranteed to have — neither CONFIG_CRYPTO_ZSTD nor,
    # on some kernels, CONFIG_CRYPTO_LZ4 is built in; a wrong algorithm makes
    # zram-swap fail at boot and the device runs swapless).
    install -d ${D}${sysconfdir}/default
    install -m 0644 ${WORKDIR}/zram.conf \
        ${D}${sysconfdir}/default/zram

    # Memory sysctl tuning, paired with the zram above and with
    # transparent_hugepage=madvise on the kernel cmdline.
    install -d ${D}${sysconfdir}/sysctl.d
    install -m 0644 ${WORKDIR}/99-conecsa-memory.conf \
        ${D}${sysconfdir}/sysctl.d/99-conecsa-memory.conf

    # WiFi: systemd-networkd DHCP for any wireless interface (Type=wlan
    # matches wlP* / wlan* regardless of predictable-name layout). The
    # credentials file is shipped as a template only — the operator copies
    # it to wpa_supplicant-<iface>.conf and enables wpa_supplicant@<iface>
    # after first boot. No SSID/PSK baked into the image (anti-leak via
    # the git repo / image artifacts).
    install -m 0644 ${WORKDIR}/30-wireless.network \
        ${D}${sysconfdir}/systemd/network/30-wireless.network
    install -d ${D}${sysconfdir}/wpa_supplicant
    install -m 0644 ${WORKDIR}/wpa_supplicant.conf.example \
        ${D}${sysconfdir}/wpa_supplicant/wpa_supplicant.conf.example

    # RTL8822CE regulatory channel plan: the vendor driver has no country
    # table, so the plan that lets 36-48 start an access point is chosen by
    # module parameter (the plan itself is added to rtl8822_setting.bin by the
    # tegra-firmware bbappend in recipes-tegra-overrides).
    install -d ${D}${sysconfdir}/modprobe.d
    install -m 0644 ${WORKDIR}/rtl8822ce.conf \
        ${D}${sysconfdir}/modprobe.d/rtl8822ce.conf

    # Don't let systemd-networkd-wait-online block boot (and thus docker and
    # the whole compose stack) on a managed-but-down NIC. The default waits for
    # ALL links and times out after 120s; --any + a short timeout caps it.
    install -d ${D}${systemd_system_unitdir}/systemd-networkd-wait-online.service.d
    install -m 0644 ${WORKDIR}/10-conecsa-wait-online.conf \
        ${D}${systemd_system_unitdir}/systemd-networkd-wait-online.service.d/10-conecsa-wait-online.conf

    # SSH hardening: key-only login, no passwords, root via key only. The
    # drop-in is parsed before the debug-tweaks lines (Include is near the
    # top of sshd_config) so it wins. Serial console stays as the
    # provisioning/recovery channel. The allowed-hosts restriction is set
    # per key (from="...") when the operator pastes authorized_keys over
    # serial — see the comments in the file.
    install -d ${D}${sysconfdir}/ssh/sshd_config.d
    install -m 0644 ${WORKDIR}/10-conecsa-sshd-hardening.conf \
        ${D}${sysconfdir}/ssh/sshd_config.d/10-conecsa-sshd-hardening.conf

    # Pre-create /root/.ssh with strict perms so the operator can drop
    # authorized_keys over serial without sshd rejecting it for loose
    # ownership/permissions. (sshd requires the dir 0700 and the file 0600,
    # both owned by root.)
    install -d -m 0700 ${D}/root/.ssh

    # mDNS: advertise _conecsa._tcp from the HOST avahi-daemon so the
    # conecsa-hub-vision app can discover this device. The api-gateway runs on a
    # docker bridge network, so its in-container advertiser only reaches the
    # bridge (172.18.x) — host avahi advertises the real LAN address instead.
    install -d ${D}${sysconfdir}/avahi/services
    install -m 0644 ${WORKDIR}/conecsa-hub.avahi.service \
        ${D}${sysconfdir}/avahi/services/conecsa-hub.service

    # Unique-hostname-on-first-boot helper + its oneshot unit. Prevents multiple
    # devices on one LAN from colliding (the hub identifies a device by hostname).
    install -d ${D}${sbindir}
    install -m 0755 ${WORKDIR}/conecsa-set-hostname.sh \
        ${D}${sbindir}/conecsa-set-hostname
    install -d ${D}${systemd_system_unitdir}
    install -m 0644 ${WORKDIR}/conecsa-hostname.service \
        ${D}${systemd_system_unitdir}/conecsa-hostname.service

    # Clock persistence. The board has no RTC battery and the sites have no
    # reachable NTP server, so without a saved floor the clock returns to the
    # epoch on every power cut — and a clock older than the hub CA's not_before
    # makes the device reject every hub call over mTLS. The os-base hardware agent writes
    # the same state file when it accepts a time from the hub
    # (os-base/agent/time_agent.py).
    install -m 0755 ${WORKDIR}/conecsa-fake-hwclock.sh \
        ${D}${sbindir}/conecsa-fake-hwclock
    install -m 0644 ${WORKDIR}/conecsa-fake-hwclock.service \
        ${D}${systemd_system_unitdir}/conecsa-fake-hwclock.service
    install -m 0644 ${WORKDIR}/conecsa-fake-hwclock-save.service \
        ${D}${systemd_system_unitdir}/conecsa-fake-hwclock-save.service
    install -m 0644 ${WORKDIR}/conecsa-fake-hwclock-save.timer \
        ${D}${systemd_system_unitdir}/conecsa-fake-hwclock-save.timer

    # Access point on the wired network (AP_WIRED): the packet-filter rules
    # that let the stations through, applied at boot while the agent's flag
    # file exists (ConditionPathExists) and started by the agent on demand.
    install -m 0644 ${WORKDIR}/conecsa-ap-forwarding.service \
        ${D}${systemd_system_unitdir}/conecsa-ap-forwarding.service
    install -d ${D}${localstatedir}/lib/conecsa
}

FILES:${PN} = " \
    ${sysconfdir}/docker/daemon.json \
    ${sysconfdir}/udev/rules.d/50-conecsa-gpio.rules \
    ${sysconfdir}/tmpfiles.d/conecsa-shm.conf \
    ${sysconfdir}/systemd/network/20-wired.network \
    ${sysconfdir}/systemd/network/30-wireless.network \
    ${sysconfdir}/systemd/timesyncd.conf.d/00-conecsa-ntp.conf \
    ${sysconfdir}/default/zram \
    ${sysconfdir}/sysctl.d/99-conecsa-memory.conf \
    ${sysconfdir}/wpa_supplicant/wpa_supplicant.conf.example \
    ${sysconfdir}/modprobe.d/rtl8822ce.conf \
    ${systemd_system_unitdir}/systemd-networkd-wait-online.service.d/10-conecsa-wait-online.conf \
    ${sysconfdir}/ssh/sshd_config.d/10-conecsa-sshd-hardening.conf \
    ${sysconfdir}/avahi/services/conecsa-hub.service \
    ${sbindir}/conecsa-set-hostname \
    ${systemd_system_unitdir}/conecsa-hostname.service \
    ${sbindir}/conecsa-fake-hwclock \
    ${systemd_system_unitdir}/conecsa-fake-hwclock.service \
    ${systemd_system_unitdir}/conecsa-fake-hwclock-save.service \
    ${systemd_system_unitdir}/conecsa-fake-hwclock-save.timer \
    ${systemd_system_unitdir}/conecsa-ap-forwarding.service \
    ${localstatedir}/lib/conecsa \
    /root/.ssh \
    "

# SYSTEMD_SERVICE stays empty: every unit this recipe needs at boot, its own
# and the ones owned by other packages, is enabled in pkg_postinst below.
# weston is enabled by weston-init and started through graphical.target (see
# conecsa-image.bb and the weston-init bbappend in this layer).
SYSTEMD_SERVICE:${PN} = " "
SYSTEMD_AUTO_ENABLE:${PN} = "disable"

# Enable docker.service at boot. The docker-moby recipe only registers
# docker.socket (on-demand activation), which does NOT start dockerd at
# boot — so containers with `restart: unless-stopped` would not come back
# after reboot. We enable docker.service explicitly here (we cannot use
# SYSTEMD_SERVICE because the unit belongs to the docker-moby package and
# the QA systemd_check_services check would reject it). docker.service has
# [Install] WantedBy=multi-user.target, so offline enable works.
pkg_postinst:${PN}() {
    if type systemctl >/dev/null 2>/dev/null; then
        OPTS=""
        [ -n "$D" ] && OPTS="--root=$D"
        systemctl $OPTS enable docker.service
        # Advertise _conecsa._tcp on the LAN for conecsa-hub-vision discovery.
        # avahi-daemon.service belongs to the avahi-daemon package (oe-core), so
        # we enable it here rather than via SYSTEMD_SERVICE (QA would reject a
        # foreign unit). It has [Install] WantedBy=multi-user.target.
        systemctl $OPTS enable avahi-daemon.service
        # Assign a unique hostname on first boot (before networking/avahi).
        systemctl $OPTS enable conecsa-hostname.service
        # Restore the saved clock before anything validates a certificate, and
        # keep saving it while the system runs (no RTC battery on this board).
        systemctl $OPTS enable conecsa-fake-hwclock.service
        systemctl $OPTS enable conecsa-fake-hwclock-save.timer
        # Forwarding for the access point on the wired network; a no-op at
        # boot until the os-base agent has written its flag file.
        systemctl $OPTS enable conecsa-ap-forwarding.service
    fi
}

# RDEPENDS enforces the order: docker/containerd/nvidia-container-toolkit
# are installed before /etc/docker/daemon.json becomes useful. The recipe
# that provides /usr/bin/nvidia-container-runtime is nvidia-container-toolkit
# in meta-tegra (there is no separate nvidia-container-runtime recipe).
# avahi-daemon (oe-core) provides the host mDNS responder + avahi-daemon.service
# enabled above; it publishes /etc/avahi/services/conecsa-hub.service on the LAN.
RDEPENDS:${PN} = " \
    docker-moby \
    containerd-opencontainers \
    nvidia-container-toolkit \
    wpa-supplicant \
    avahi-daemon \
    "
