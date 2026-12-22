# Troubleshooting

- **API does not connect**: verify the `api-gateway` is up on port 5000 and can
  reach inference over gRPC (`inference-service:50061`). On a fresh start the
  gateway logs a few "connection refused" retries while the inference-service
  starts, then self-heals
- **Stream has no video**: verify permissions on `/dev/video0` and that the
  webcam-server is publishing frames to SHM
  (`ls /dev/shm/conecsa_frame_shm`)
- **"Camera not connected" in the UI / detection refuses to start**: the
  webcam-server cannot open the device, so it publishes **no frames at all** —
  only the `no_camera` health status, which the inference-service and the UI use
  to block detection (`POST /api/v1/start` → 409). Check `CAMERA_INDEX` in
  docker-compose and that `/dev/video*` exists on the host; the server keeps
  retrying every 5s, so a re-plugged camera recovers on its own
- **The remote camera is not capturing**: `camera_detail` in
  `GET /api/v1/camera/devices` (and the Camera Status line) says why —
  `unauthorized` is the token, `unreachable` the address/port or a phone that
  left the network, `stalled` or `bad_stream` the app itself; the server
  retries at 1 s, 2 s, then every 5 s and never falls back to the local
  camera. See [remote camera](remote-camera.md)
- **The access point will not start, or is gone**: a refused start answers
  with the reason in `message` (no wired link, subnet overlap, blocked
  channel, no `/run/systemd/network` mount, …) and a failed one leaves the
  radio back in station mode; an agent restart or a reboot brings a
  started access point back by itself.
  "No 5 GHz channel can start an access point right now" after the agent's
  own scan means the radio runs NVIDIA's stock world-wide channel plan
  (`cat /proc/net/rtl88x2ce/chplan_id_list` prints `0x7F` alone): the Conecsa
  image adds plan `0x62`, see
  [regulatory channel plan](yocto-build.md#regulatory-channel-plan); until
  the device is reflashed, join a 5 GHz network on 36–48 or bring one in
  range and retry.
  While it is up the hub reaches the device over the cable only, and a Wi-Fi
  change answers `409`. See the
  [hardware agent](services/os-hardware-agent.md#wi-fi-access-point)
- **A station on the access point cannot reach the wired network** (a PLC,
  the hub on the cable): by default the access point is an isolated subnet
  and the device neither routes nor bridges it. Set `AP_WIRED=1` on
  `os-base` and restart it; the start then needs the wired port to carry a
  configured address ("a link-local one does not count"). If the stations
  get leases and reach the device but nothing beyond it, the host unit
  `conecsa-ap-forwarding.service` is missing or failed (`systemctl status`
  on the device; the agent's log says "could not be started"): it ships with
  the Conecsa image and applies the rules while `/var/lib/conecsa/ap-wired`
  exists. See
  [access point on the wired network](services/os-hardware-agent.md#access-point-on-the-wired-network)
- **"Training model…" / "Converting model…" on the Start button, or
  `POST /api/v1/start` → 409 with a "training/conversion is in progress"
  message**: the single GPU is owned by a training job or a TensorRT engine
  build. Wait for it (`GET /api/v1/training/train/status`,
  `GET /api/v1/model/conversion`) or cancel the training; Start re-enables
  by itself when the job ends
- **Live video lags or looks frozen from a remote hub (VPN / slow link)**
  while the same device streams normally on the LAN: the processed feed is
  ~40–50 fps of ~130 KB JPEGs (around 45 Mbit/s), far more than a VPN
  carries, and anything queued between the gateway's MJPEG generator and the
  viewer is shown late — a 16 MB queue on a 1 MB/s link is video from 16 s
  ago, and a dip in the link looks like a freeze. The generator is
  latest-wins, so the cure is to keep that queue short: the gateway runs with
  `WAITRESS_OUTBUF_HIGH_WATERMARK` at ~2 frames and the compose `sysctls` cap
  `net.ipv4.tcp_wmem`/`tcp_rmem` on `api-gateway` and `system-vision`. To
  check a device, read the stream sockets' queues inside the containers
  (`cat /proc/net/tcp`, hex `tx_queue:rx_queue` on the `:5000` and `:443`
  connections — they should stay well under 512 KiB) and read the
  `video_feed_processed` line the nginx access log writes when a stream
  closes: it ends with the bytes sent and the request time in seconds, so
  bytes ÷ seconds is the rate that viewer got and that ÷ frame size (about
  130 KB) its frame rate. Inference and detection records are not affected:
  frames reach the gateway over a shared-memory ring the writer never waits on
- **Video drops out after a few seconds**: usually insufficient USB power — the
  camera resets off the bus under streaming load
  (`dmesg | grep -i "usb disconnect"`). Use a powered USB hub / shorter cable.
  webcam-server self-recovers once the camera is stable again
- **A backend container is "healthy" but nothing works**: `GET /api/v1/ready`
  reports each backend's gRPC health (`inference`, `training`, `hardware`) and
  answers `503 degraded` while the inference-service is not serving;
  `/api/v1/health` only proves the gateway process is up. A service whose gRPC
  port could not be bound exits non-zero and is restarted by compose
  (`docker compose logs <service>` shows `could not bind`)
- **SHM not available**: confirm `ipc: shareable` on webcam-server and
  `ipc: "service:webcam-server"` on inference-service, api-gateway **and**
  training-service. Restart those together — joining a recreated IPC namespace
  requires it, so restarting webcam-server alone strands the others' `/dev/shm`
- **TensorRT not available**: inference runs on TensorRT, which needs an
  NVIDIA GPU (JetPack on the device); detection cannot start without it
- **WASM build fails**: check `rustup target list --installed | grep wasm32`
- **Protobuf incompatibility**: run `scripts/compile-proto.sh` or rebuild
  the Docker containers (protos are compiled at build time)
- **Flow does not open**: in the dev stack check `http://localhost:1880`;
  confirm the service is up with `docker compose logs flow`
- **TensorRT cold start is slow**: starting the TensorRT worker takes about
  30 s. The inference-service starts it in the background at boot, so only a
  request that arrives before it is ready waits
- **Audit rows never reach the hub**: the backlog routes answer the paired hub
  only. A `403` means the request did not arrive through the mTLS terminator —
  check pairing and that nginx is in enforcing mode. Confirm the gateway has a
  writable `/data/audit` (volume `conecsa-audit-data`); on failure it logs
  `audit buffer … disabled` and stops recording rather than breaking requests
- **Audit events show no user**: the device authenticates nobody, so the actor
  is whatever the hub stamps. Actions taken outside the hub's device proxy are
  recorded anonymously by design; see
  [Audit trail](services/hub-vision.md#audit-trail)
- **Settings → Audit shows hub events waiting or dropped**: waiting events are
  in the hub's `audit-outbox/` directory and are written to `audit.db` as soon
  as it opens or the failing insert recovers (check the hub log for `audit
  outbox drain failed`). A dropped count means the outbox reached its 10,000
  event bound while the store was unavailable; those events are gone
- **Audit rows are missing from the external database**: the mirror is
  best-effort and write-only. While PostgreSQL/SQL Server is unreachable rows
  stay pending in the hub's local `audit.db` and are copied when it returns —
  the Audit page reads the local copy and is unaffected

## Running on the custom Yocto image (Jetson Orin Nano)

When the host is the lean Yocto image (see [Yocto build](yocto-build.md) and
[Flashing](yocto-build.md#flashing-the-jetson-orin-nano)), and **not** the stock
JetPack/Ubuntu, there are differences that affect `docker-compose.yml`:

- **NVIDIA libraries in `/usr/lib/`, not `/usr/lib/aarch64-linux-gnu/`**:
  Yocto is single-arch. The TensorRT/cuDNN bind-mounts in compose use
  source `/usr/lib/...` (host) → destination
  `/usr/lib/aarch64-linux-gnu/...` (container). cuDLA lives in
  `/usr/local/cuda-12.6/lib/`. Symptom if wrong:
  `libnvinfer.so.10: cannot open shared object file`.
- **Do not bind-mount `/usr/lib/aarch64-linux-gnu/{nvidia,tegra}` as
  directories**: it collides with `tegra-container-passthrough` (per-file
  injection by `runtime: nvidia`) and breaks the container with
  `read-only file system` at init. Let the runtime handle those libraries;
  only TensorRT/cuDNN/cuDLA need an explicit mount.
- **Docker at boot**: the image enables `docker.service` (via
  `conecsa-bootstrap`), so containers with `restart: unless-stopped` come
  back after reboot. On JetPack `docker.socket` (socket activation) was
  enough.
- **No `apt`**: the image uses RPM/DNF (`rpm -qa`, `dnf install`) and does
  not ship a configured remote feed.
- **Display shows the kiosk, not a console**: the DisplayPort runs the
  `hub-vision` Weston kiosk (empty compositor background until the hub binary
  is deployed with `scripts/build-hub-jetson.sh`); there is no getty on
  `tty0`. Administer via the serial console (root, no password) or SSH.
  **SSH is key-only** (no passwords), optionally limited per key with
  `from=` — the root key is provisioned over serial after flashing (see
  [SSH hardening](yocto-build.md#ssh-hardening-key-only-permitted-hosts)).
  Until then SSH refuses logins; serial is the provisioning channel.
- **A reboot never comes back, serial console at `Shell>`**: the UEFI rootfs
  retry counter ran out (images built before 2026-09-25 lacked the service
  that resets it). Clear the flag from the shell and rebuild, see
  [UEFI Shell after a few reboots](yocto-build.md#uefi-shell-after-a-few-reboots-rootfs-retry-count).
- **Kiosk troubleshooting** (blank webview, weston/seatd failures, slow boot
  from `wait-online`): see the Troubleshooting section of
  [Yocto build](yocto-build.md#troubleshooting).
