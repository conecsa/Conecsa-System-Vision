// SPDX-FileCopyrightText: 2026 Conecsa
//
// SPDX-License-Identifier: AGPL-3.0-only

//! POSIX shared-memory producer: a double-buffered frame region plus
//! protobuf-encoded config/health regions in the header (the camera SHM ring
//! consumed by the inference-service and api-gateway).
//!
//! # Publication protocol (header version 4) — must match
//! `os-base/conecsa_shm/camera_ring.py`
//!
//! `FRAME_WRITE_SEQ` is an odd/even generation counter (a seqlock):
//!
//! 1. writer: `seq += 1` (→ odd, "publication open"), release-ordered;
//! 2. writer: payload into the inactive slot, then ALL metadata
//!    (`WIDTH`/`HEIGHT` on change, `FORMAT_FLAG`, `FRAME_SIZE`,
//!    `ACTIVE_SLOT`) — everything a reader pairs with this frame;
//! 3. writer: `seq += 1` (→ even, "published"), release-ordered.
//!
//! Readers load the seq (acquire); an odd value means a write is in flight.
//! On even, they copy the frame and metadata, re-load the seq, and accept
//! only when it is unchanged — otherwise the copy may be torn (the writer
//! can lap a slow reader with only two slots) and they retry. The Python
//! side has no fences; its contract is aligned 8-byte accesses plus that
//! double-read validation.
//!
//! The config region runs the same protocol the other way round, on
//! `CONFIG_WRITE_SEQ`: the consumer makes it odd, writes the payload and its
//! size, and makes it even; [`ShmProducer::poll_config`] copies on an even
//! value and takes the copy only if the value did not move meanwhile.

use prost::Message;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};

/// Magic number identifying a valid conecsa SHM segment.
const SHM_MAGIC: u32 = 0xC04E_5A01;
/// Version 2 introduced the seqlock publication protocol (see the module
/// docs); version 3 grew the config region to 4 KiB for the IP camera list
/// and added `FORMAT_RAW_BGR`; version 4 made `CONFIG_WRITE_SEQ` an odd/even
/// counter too. Readers reject a mismatched version, so mixed
/// old/new services fail loudly instead of tearing frames.
const SHM_VERSION: u32 = 4;
const HEADER_SIZE: usize = 4352;
const CONFIG_PAYLOAD_MAX: usize = 4096;
const HEALTH_PAYLOAD_MAX: usize = 64;
const SHM_SLOT_MIN_BYTES_DEFAULT: usize = 8 * 1024 * 1024;

/// Offsets into the SHM header; must match `os-base/conecsa_shm/camera_ring.py`.
mod off {
    pub const MAGIC: usize = 0;
    pub const VERSION: usize = 4;
    pub const WIDTH: usize = 8;
    pub const HEIGHT: usize = 12;
    pub const CHANNELS: usize = 16;
    pub const MAX_FRAME_BYTES: usize = 20;
    pub const FRAME_WRITE_SEQ: usize = 24;
    pub const ACTIVE_SLOT: usize = 32;
    pub const FORMAT_FLAG: usize = 36;
    pub const FRAME_SIZE: usize = 40;
    // Config region
    pub const CONFIG_WRITE_SEQ: usize = 44;
    pub const CONFIG_SIZE: usize = 48;
    pub const CONFIG_PAYLOAD: usize = 52;
    // Health region (52 + 4096 = 4148)
    pub const HEALTH_WRITE_SEQ: usize = 4148;
    pub const HEALTH_SIZE: usize = 4152;
    pub const HEALTH_PAYLOAD: usize = 4156;
}

/// Include prost-generated protobuf types.
pub mod proto {
    include!(concat!(env!("OUT_DIR"), "/conecsa.rs"));
}

/// Format flags written to the SHM header.
pub const FORMAT_RAW_RGB: u32 = 0;
pub const FORMAT_JPEG: u32 = 1;
/// Raw BGR24, the byte order OpenCV consumers use, so they skip a conversion.
pub const FORMAT_RAW_BGR: u32 = 2;

/// POSIX shared-memory producer.
///
/// Creates a named SHM segment with a double-buffered frame region and
/// protobuf-encoded config/health regions in the header.
pub struct ShmProducer {
    ptr: *mut u8,
    total_size: usize,
    slot_size: usize,
    shm_name: std::ffi::CString,
    last_config_seq: AtomicU32,
    /// Frames refused because they did not fit one slot (see `fits_slot`).
    dropped_frames: AtomicU64,
}

/// After the first drop, log every Nth so an oversized stream cannot flood
/// the journal at frame rate.
const DROP_LOG_EVERY: u64 = 100;

// SAFETY: `ptr` is a private mmap'd region that outlives the struct (unmapped
// only in Drop); all access to it goes through raw-pointer/atomic operations
// that never materialize a `&mut`, and the only local mutable state
// (`last_config_seq`) is atomic. Cross-process synchronization is handled by
// the release/acquire atomics in the mapped header.
unsafe impl Send for ShmProducer {}
unsafe impl Sync for ShmProducer {}

impl ShmProducer {
    fn read_slot_min_bytes() -> usize {
        std::env::var("SHM_SLOT_MIN_BYTES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| *v >= 1_500_000)
            .unwrap_or(SHM_SLOT_MIN_BYTES_DEFAULT)
    }

    /// Create (or re-create) the named shared-memory segment. The slot is at
    /// least `SHM_SLOT_MIN_BYTES`, so a local camera's larger fallback modes fit.
    pub fn new(name: &str, width: u32, height: u32) -> Result<Self, String> {
        Self::with_slot_min(name, width, height, Self::read_slot_min_bytes())
    }

    /// Create a segment whose slot holds exactly one `width`×`height` RAW
    /// frame: an IP camera's ring, whose frames are always scaled to that
    /// size. Four of them must fit the container's `/dev/shm` next to the
    /// main ring, so they take no `SHM_SLOT_MIN_BYTES` floor.
    pub fn new_exact(name: &str, width: u32, height: u32) -> Result<Self, String> {
        Self::with_slot_min(name, width, height, 0)
    }

    fn with_slot_min(name: &str, width: u32, height: u32, slot_min: usize) -> Result<Self, String> {
        // Compute frame size in bytes using usize and checked arithmetic to avoid overflow.
        let pixels = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| "frame dimensions too large".to_string())?;
        let frame_bytes = pixels
            .checked_mul(3)
            .ok_or_else(|| "frame size too large".to_string())?;
        let slot_size = std::cmp::max(frame_bytes, slot_min);
        let total_size = slot_size
            .checked_mul(2)
            .and_then(|v| HEADER_SIZE.checked_add(v))
            .ok_or_else(|| "shared memory segment size too large".to_string())?;

        let shm_name = std::ffi::CString::new(format!("/{name}"))
            .map_err(|e| format!("invalid shm name: {e}"))?;

        unsafe {
            // Remove stale segment if any.
            libc::shm_unlink(shm_name.as_ptr());

            let fd = libc::shm_open(
                shm_name.as_ptr(),
                libc::O_CREAT | libc::O_RDWR | libc::O_EXCL,
                0o666,
            );
            if fd < 0 {
                return Err(format!(
                    "shm_open failed: {}",
                    std::io::Error::last_os_error()
                ));
            }

            if libc::ftruncate(fd, total_size as libc::off_t) != 0 {
                libc::close(fd);
                libc::shm_unlink(shm_name.as_ptr());
                return Err(format!(
                    "ftruncate failed: {}",
                    std::io::Error::last_os_error()
                ));
            }
            // Reserve the pages now. A tmpfs segment is sparse after
            // ftruncate; when /dev/shm is full the first write to a missing
            // page raises SIGBUS and kills the whole process (the stranded
            // IPC namespace follows). Reserving turns that into an error.
            let reserved = libc::posix_fallocate(fd, 0, total_size as libc::off_t);
            if reserved != 0 {
                libc::close(fd);
                libc::shm_unlink(shm_name.as_ptr());
                return Err(format!(
                    "cannot reserve {total_size} bytes in /dev/shm: {} (raise the container's shm_size)",
                    std::io::Error::from_raw_os_error(reserved)
                ));
            }

            let ptr = libc::mmap(
                std::ptr::null_mut(),
                total_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            );
            libc::close(fd);

            if ptr == libc::MAP_FAILED {
                libc::shm_unlink(shm_name.as_ptr());
                return Err(format!("mmap failed: {}", std::io::Error::last_os_error()));
            }

            let ptr = ptr as *mut u8;

            std::ptr::write_bytes(ptr, 0, total_size);

            Self::write_u32(ptr, off::MAGIC, SHM_MAGIC);
            Self::write_u32(ptr, off::VERSION, SHM_VERSION);
            Self::write_u32(ptr, off::WIDTH, width);
            Self::write_u32(ptr, off::HEIGHT, height);
            Self::write_u32(ptr, off::CHANNELS, 3);
            Self::write_u32(ptr, off::MAX_FRAME_BYTES, slot_size as u32);

            Ok(Self {
                ptr,
                total_size,
                slot_size,
                shm_name,
                last_config_seq: AtomicU32::new(0),
                dropped_frames: AtomicU64::new(0),
            })
        }
    }

    /// Largest frame one slot holds, in bytes. The network source uses it to
    /// refuse an oversized part before buffering it.
    pub fn slot_size(&self) -> usize {
        self.slot_size
    }

    /// Frames refused because they exceeded the slot (RAW and JPEG alike).
    /// A diagnostic counter, read by the tests.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn dropped_frames(&self) -> u64 {
        self.dropped_frames.load(Ordering::Relaxed)
    }

    /// Whether a frame of `len` bytes fits one slot; counts and (rate-limited)
    /// logs the drop otherwise.
    ///
    /// An oversized JPEG is dropped, never truncated: the consumer only checks
    /// `size <= slot_size` and would accept a clipped, invalid image. Raise
    /// `SHM_SLOT_MIN_BYTES` when drops happen.
    fn fits_slot(&self, len: usize, what: &str, dims: Option<(u32, u32)>) -> bool {
        if len <= self.slot_size {
            return true;
        }
        let dropped = self.dropped_frames.fetch_add(1, Ordering::Relaxed) + 1;
        if dropped == 1 || dropped.is_multiple_of(DROP_LOG_EVERY) {
            let dims = dims.map(|(w, h)| format!(" ({w}x{h})")).unwrap_or_default();
            eprintln!(
                "[webcam] {what} frame dropped (#{dropped}): {len} bytes exceeds SHM slot {} bytes{dims}; raise SHM_SLOT_MIN_BYTES",
                self.slot_size
            );
        }
        false
    }

    /// Publish a raw RGB frame (format_flag = 0).
    pub fn publish_frame_rgb(&self, data: &[u8], w: u32, h: u32) {
        // Never publish dimensions that cannot fit in one slot; that breaks
        // the consumer reshape path for RAW frames.
        if !self.fits_slot(data.len(), "RAW", Some((w, h))) {
            return;
        }

        // Dimensions are written inside the publication window (see
        // publish_frame) so a reader can never pair them with another frame.
        self.publish_frame(data, FORMAT_RAW_RGB, Some((w, h)));
    }

    /// Publish a raw BGR frame (format_flag = 2).
    pub fn publish_frame_bgr(&self, data: &[u8], w: u32, h: u32) {
        if !self.fits_slot(data.len(), "RAW", Some((w, h))) {
            return;
        }
        self.publish_frame(data, FORMAT_RAW_BGR, Some((w, h)));
    }

    /// Publish a JPEG frame (format_flag = 1).
    pub fn publish_frame_jpeg(&self, data: &[u8]) {
        if !self.fits_slot(data.len(), "JPEG", None) {
            return;
        }
        self.publish_frame(data, FORMAT_JPEG, None);
    }

    /// Publish frame — the seqlock writer (see the module docs). Callers
    /// checked `fits_slot`, so the whole payload is copied.
    fn publish_frame(&self, data: &[u8], format: u32, dims: Option<(u32, u32)>) {
        debug_assert!(data.len() <= self.slot_size, "callers check fits_slot");
        let len = data.len();

        unsafe {
            let seq = self.atomic_u64(off::FRAME_WRITE_SEQ);
            // Open the publication window: odd seq. Single writer, so a plain
            // load+store replaces an RMW; the release fence orders the odd
            // store before every data write below.
            let s = seq.load(Ordering::Relaxed);
            debug_assert!(s.is_multiple_of(2), "publication window left open");
            seq.store(s + 1, Ordering::Relaxed);
            fence(Ordering::Release);

            // Read current active slot, toggle to the other one.
            let cur = self.atomic_u32(off::ACTIVE_SLOT).load(Ordering::Relaxed);
            let new_slot = 1 - cur;

            // Write frame data into the NEW slot.
            let slot_offset = HEADER_SIZE + (new_slot as usize) * self.slot_size;
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.add(slot_offset), len);

            // All metadata belonging to this frame, inside the window.
            if let Some((w, h)) = dims {
                Self::write_u32(self.ptr, off::WIDTH, w);
                Self::write_u32(self.ptr, off::HEIGHT, h);
            }
            Self::write_u32(self.ptr, off::FORMAT_FLAG, format);
            Self::write_u32(self.ptr, off::FRAME_SIZE, len as u32);
            self.atomic_u32(off::ACTIVE_SLOT)
                .store(new_slot, Ordering::Relaxed);

            // Close the window: even seq publishes everything above.
            seq.store(s + 2, Ordering::Release);
        }
    }

    /// Check whether the consumer has written a new config.  Returns the
    /// deserialized `CameraConfig` if the sequence counter advanced.
    /// Takes `&self`: the polling cursor is atomic, so no exclusive reference
    /// is needed.
    ///
    /// A publication in flight, or one that lands while the payload is copied,
    /// is left for the next poll without being acknowledged: a config is only
    /// ever decoded from a copy proven whole.
    pub fn poll_config(&self) -> Option<proto::CameraConfig> {
        unsafe {
            let seq = self.atomic_u32(off::CONFIG_WRITE_SEQ).load(Ordering::Acquire);
            if !seq.is_multiple_of(2) || seq == self.last_config_seq.load(Ordering::Relaxed) {
                return None;
            }

            let size = Self::read_u32(self.ptr, off::CONFIG_SIZE) as usize;
            let mut payload = vec![0u8; size.min(CONFIG_PAYLOAD_MAX)];
            std::ptr::copy_nonoverlapping(
                self.ptr.add(off::CONFIG_PAYLOAD),
                payload.as_mut_ptr(),
                payload.len(),
            );
            fence(Ordering::Acquire);
            if self.atomic_u32(off::CONFIG_WRITE_SEQ).load(Ordering::Relaxed) != seq {
                return None;
            }

            // Whole, so handled for good, even if its content is unusable.
            self.last_config_seq.store(seq, Ordering::Relaxed);
            if size == 0 || size > CONFIG_PAYLOAD_MAX {
                return None;
            }
            proto::CameraConfig::decode(payload.as_slice()).ok()
        }
    }

    /// What the consumer does in `CameraRingReader.write_config_bytes`: the
    /// sequence odd, payload, size, the sequence even. Tests only.
    #[cfg(test)]
    pub(crate) fn write_config_for_test(&self, cfg: &proto::CameraConfig) {
        let buf = cfg.encode_to_vec();
        assert!(buf.len() <= CONFIG_PAYLOAD_MAX, "test config exceeds the region");
        unsafe {
            self.atomic_u32(off::CONFIG_WRITE_SEQ)
                .fetch_add(1, Ordering::Relaxed);
            fence(Ordering::Release);
            std::ptr::copy_nonoverlapping(
                buf.as_ptr(),
                self.ptr.add(off::CONFIG_PAYLOAD),
                buf.len(),
            );
            Self::write_u32(self.ptr, off::CONFIG_SIZE, buf.len() as u32);
            self.atomic_u32(off::CONFIG_WRITE_SEQ)
                .fetch_add(1, Ordering::Release);
        }
    }

    /// Write health status into the SHM header.
    pub fn publish_health(&self, status: &proto::HealthStatus) {
        let buf = status.encode_to_vec();
        if buf.len() > HEALTH_PAYLOAD_MAX {
            return;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                buf.as_ptr(),
                self.ptr.add(off::HEALTH_PAYLOAD),
                buf.len(),
            );
            Self::write_u32(self.ptr, off::HEALTH_SIZE, buf.len() as u32);
            self.atomic_u32(off::HEALTH_WRITE_SEQ)
                .fetch_add(1, Ordering::Release);
        }
    }

    // ── helpers ──────────────────────────────────────────────────────

    unsafe fn write_u32(base: *mut u8, offset: usize, val: u32) {
        unsafe { (base.add(offset) as *mut u32).write(val) };
    }

    unsafe fn read_u32(base: *const u8, offset: usize) -> u32 {
        unsafe { (base.add(offset) as *const u32).read() }
    }

    unsafe fn atomic_u32(&self, offset: usize) -> &AtomicU32 {
        unsafe { &*(self.ptr.add(offset) as *const AtomicU32) }
    }

    unsafe fn atomic_u64(&self, offset: usize) -> &AtomicU64 {
        unsafe { &*(self.ptr.add(offset) as *const AtomicU64) }
    }
}

impl Drop for ShmProducer {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.total_size);
            libc::shm_unlink(self.shm_name.as_ptr());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn poll_config_works_through_a_shared_arc() {
        // poll_config takes &self (atomic cursor), so two handles to the same
        // producer can poll without any exclusive-reference cast.
        let name = format!("conecsa-shm-test-{}", std::process::id());
        let shm = Arc::new(ShmProducer::new(&name, 64, 64).expect("create segment"));
        let clone = Arc::clone(&shm);
        assert!(shm.poll_config().is_none());
        assert!(clone.poll_config().is_none());
        shm.publish_frame_jpeg(b"\xff\xd8fake-jpeg");
    }

    #[test]
    fn published_frames_leave_an_even_generation() {
        // The seqlock contract readers depend on: seq is even between
        // publications and advances by exactly 2 per frame.
        let name = format!("conecsa-shm-seq-test-{}", std::process::id());
        let shm = ShmProducer::new(&name, 64, 64).expect("create segment");
        let seq_at = |shm: &ShmProducer| unsafe {
            shm.atomic_u64(off::FRAME_WRITE_SEQ).load(Ordering::Acquire)
        };
        assert_eq!(seq_at(&shm), 0);
        shm.publish_frame_jpeg(b"one");
        assert_eq!(seq_at(&shm), 2);
        shm.publish_frame_rgb(&[0u8; 64 * 64 * 3], 64, 64);
        assert_eq!(seq_at(&shm), 4);
    }

    #[test]
    fn an_oversized_jpeg_is_dropped_not_truncated() {
        // A JPEG larger than the slot is dropped, never published truncated.
        let name = format!("conecsa-shm-oversize-test-{}", std::process::id());
        let shm = ShmProducer::new(&name, 64, 64).expect("create segment");
        let seq_at = |shm: &ShmProducer| unsafe {
            shm.atomic_u64(off::FRAME_WRITE_SEQ).load(Ordering::Acquire)
        };
        let too_big = vec![0xFFu8; shm.slot_size + 1];
        shm.publish_frame_jpeg(&too_big);
        assert_eq!(seq_at(&shm), 0, "nothing was published");
        assert_eq!(shm.dropped_frames(), 1);
        shm.publish_frame_rgb(&too_big, 64, 64);
        assert_eq!(shm.dropped_frames(), 2);
        // A frame that exactly fills the slot is still fine.
        shm.publish_frame_jpeg(&too_big[..shm.slot_size]);
        assert_eq!(seq_at(&shm), 2);
        assert_eq!(shm.dropped_frames(), 2);
    }

    #[test]
    fn a_jpeg_frame_leaves_the_header_dimensions_unset() {
        // Consumers decode a JPEG's size from its bytes, so a remote camera
        // may change resolution freely: only a RAW frame writes the header
        // dimensions, and a JPEG leaves whatever they were.
        let name = format!("conecsa-shm-jpeg-dims-test-{}", std::process::id());
        let shm = ShmProducer::new(&name, 64, 48).expect("create segment");
        let dims = |shm: &ShmProducer| unsafe {
            (
                ShmProducer::read_u32(shm.ptr, off::WIDTH),
                ShmProducer::read_u32(shm.ptr, off::HEIGHT),
            )
        };
        assert_eq!(dims(&shm), (64, 48), "the creation size until a RAW frame says otherwise");
        shm.publish_frame_jpeg(b"\xff\xd8a-1920x1080-jpeg\xff\xd9");
        assert_eq!(dims(&shm), (64, 48));
        shm.publish_frame_rgb(&[0u8; 32 * 16 * 3], 32, 16);
        assert_eq!(dims(&shm), (32, 16));
        shm.publish_frame_jpeg(b"\xff\xd8another-jpeg\xff\xd9");
        assert_eq!(dims(&shm), (32, 16), "a JPEG never touches the dimensions");
    }

    #[test]
    fn a_config_written_the_consumer_way_is_polled_once() {
        // The test writer mirrors camera_ring.py; poll_config sees it exactly once.
        let name = format!("conecsa-shm-config-test-{}", std::process::id());
        let shm = ShmProducer::new(&name, 64, 64).expect("create segment");
        let cfg = proto::CameraConfig {
            source: Some(proto::CameraSource::Network as i32),
            network_host: "192.0.2.7".to_string(),
            network_port: 8080,
            ..Default::default()
        };
        shm.write_config_for_test(&cfg);
        assert_eq!(shm.poll_config(), Some(cfg));
        assert_eq!(shm.poll_config(), None);
    }

    #[test]
    fn a_config_is_not_read_while_it_is_being_written() {
        // A second config lands on the first one's bytes before its size.
        let name = format!("conecsa-shm-config-open-test-{}", std::process::id());
        let shm = ShmProducer::new(&name, 64, 64).expect("create segment");
        let long = proto::CameraConfig {
            source: Some(proto::CameraSource::Ip as i32),
            ip_cameras: four_ip_cameras_at_their_maxima(),
            ..Default::default()
        };
        let short = proto::CameraConfig { width: 640, ..Default::default() };
        shm.write_config_for_test(&long);
        let bytes = short.encode_to_vec();
        unsafe {
            let seq = shm.atomic_u32(off::CONFIG_WRITE_SEQ);
            seq.fetch_add(1, Ordering::Release);
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                shm.ptr.add(off::CONFIG_PAYLOAD),
                bytes.len(),
            );
            assert_eq!(shm.poll_config(), None, "half written");
            assert_eq!(shm.poll_config(), None);
            ShmProducer::write_u32(shm.ptr, off::CONFIG_SIZE, bytes.len() as u32);
            seq.fetch_add(1, Ordering::Release);
        }
        assert_eq!(shm.poll_config(), Some(short), "left for a later poll, not lost");
        assert_eq!(shm.poll_config(), None);
    }

    #[test]
    fn alternating_configs_are_never_mixed() {
        let name = format!("conecsa-shm-config-stress-test-{}", std::process::id());
        let shm = Arc::new(ShmProducer::new(&name, 64, 64).expect("create segment"));
        let long = proto::CameraConfig {
            source: Some(proto::CameraSource::Ip as i32),
            ip_cameras: four_ip_cameras_at_their_maxima(),
            ..Default::default()
        };
        let short = proto::CameraConfig { width: 640, ..Default::default() };
        let writer = {
            let (shm, long, short) = (Arc::clone(&shm), long.clone(), short.clone());
            std::thread::spawn(move || {
                for _ in 0..20_000 {
                    shm.write_config_for_test(&long);
                    shm.write_config_for_test(&short);
                }
            })
        };
        while !writer.is_finished() {
            if let Some(cfg) = shm.poll_config() {
                assert!(cfg == long || cfg == short, "a mix of two configs was applied");
            }
        }
        writer.join().expect("writer");
        // The last one always arrives, unless the loop above already took it.
        assert!(shm.poll_config().is_none_or(|cfg| cfg == short));
        assert_eq!(shm.poll_config(), None);
    }

    /// Fields 1-11 at `max`, no source or network fields.
    fn config_with_numbers_at(max: u32) -> proto::CameraConfig {
        proto::CameraConfig {
            camera_index: max,
            width: max,
            height: max,
            framerate: max,
            auto_exposure: true,
            exposure_time: max,
            rgb_red: max,
            rgb_green: max,
            rgb_blue: max,
            gamma: max,
            gain: max,
            ..Default::default()
        }
    }

    #[test]
    fn a_config_at_its_validated_maxima_takes_exactly_119_bytes() {
        // Mirrored by inference-service/tests/test_shm_config_payload.py.
        let cfg = proto::CameraConfig {
            source: Some(proto::CameraSource::Network as i32),
            network_host: "255.255.255.255".to_string(),
            network_port: 65_535,
            network_token: "Z".repeat(32),
            ..config_with_numbers_at(u32::MAX)
        };
        assert_eq!(cfg.encode_to_vec().len(), 119);
    }

    /// Four IP cameras with every string at its validated maximum.
    fn four_ip_cameras_at_their_maxima() -> Vec<proto::IpCamera> {
        (0..4)
            .map(|_| proto::IpCamera {
                url: format!("rtsp://{}", "h".repeat(249)),
                username: "u".repeat(64),
                password: "p".repeat(64),
            })
            .collect()
    }

    #[test]
    fn the_worst_case_config_fits_the_region_with_room_to_spare() {
        // Mirrored by inference-service/tests/test_shm_config_payload.py.
        // Every number at u32::MAX, the network fields at their maxima and
        // four IP cameras at theirs: under half of the 4 KiB region.
        let cfg = proto::CameraConfig {
            source: Some(i32::MAX),
            network_host: "255.255.255.255".to_string(),
            network_port: u32::MAX,
            network_token: "Z".repeat(32),
            ip_cameras: four_ip_cameras_at_their_maxima(),
            ..config_with_numbers_at(u32::MAX)
        };
        assert_eq!(cfg.encode_to_vec().len(), 1705);
        assert!(cfg.encode_to_vec().len() <= CONFIG_PAYLOAD_MAX / 2);
    }

    #[test]
    fn a_config_written_with_ip_cameras_is_polled_intact() {
        let name = format!("conecsa-shm-ip-config-test-{}", std::process::id());
        let shm = ShmProducer::new(&name, 64, 64).expect("create segment");
        let cfg = proto::CameraConfig {
            source: Some(proto::CameraSource::Ip as i32),
            ip_cameras: four_ip_cameras_at_their_maxima(),
            ..Default::default()
        };
        shm.write_config_for_test(&cfg);
        assert_eq!(shm.poll_config(), Some(cfg));
    }

    #[test]
    fn a_bgr_frame_records_its_format_and_dimensions() {
        let name = format!("conecsa-shm-bgr-test-{}", std::process::id());
        let shm = ShmProducer::new(&name, 64, 64).expect("create segment");
        shm.publish_frame_bgr(&[0u8; 32 * 16 * 3], 32, 16);
        let (fmt, w, h) = unsafe {
            (
                ShmProducer::read_u32(shm.ptr, off::FORMAT_FLAG),
                ShmProducer::read_u32(shm.ptr, off::WIDTH),
                ShmProducer::read_u32(shm.ptr, off::HEIGHT),
            )
        };
        assert_eq!((fmt, w, h), (FORMAT_RAW_BGR, 32, 16));
    }

    #[test]
    fn health_with_a_detail_fits_its_region() {
        let health = proto::HealthStatus {
            status: "no_camera".to_string(),
            detail: proto::CameraHealthDetail::BadStream as i32,
            ..Default::default()
        };
        assert!(health.encode_to_vec().len() <= HEALTH_PAYLOAD_MAX);
    }

    #[test]
    fn the_ip_aggregate_health_fits_its_region() {
        // The main ring's IP-mode health: the longest status, the highest
        // detail and four cameras — and, as a margin, any count at all.
        for count in [4, u32::MAX] {
            for status in ["starting", "capturing", "no_camera"] {
                let health = proto::HealthStatus {
                    status: status.to_string(),
                    detail: proto::CameraHealthDetail::BadStream as i32,
                    ip_camera_count: count,
                };
                assert!(health.encode_to_vec().len() <= HEALTH_PAYLOAD_MAX);
            }
        }
    }

    #[test]
    fn an_exact_segment_takes_no_slot_floor() {
        let name = format!("conecsa-shm-exact-test-{}", std::process::id());
        let shm = ShmProducer::new_exact(&name, 32, 16).expect("create segment");
        assert_eq!(shm.slot_size(), 32 * 16 * 3);
        let floored = ShmProducer::new(&format!("{name}-floor"), 32, 16).expect("create segment");
        assert!(floored.slot_size() >= 1_500_000);
    }

    #[test]
    fn the_header_declares_protocol_version_4() {
        let name = format!("conecsa-shm-ver-test-{}", std::process::id());
        let shm = ShmProducer::new(&name, 64, 64).expect("create segment");
        let version = unsafe { ShmProducer::read_u32(shm.ptr, off::VERSION) };
        assert_eq!(version, 4, "readers key mixed-version rejection on this");
    }
}
