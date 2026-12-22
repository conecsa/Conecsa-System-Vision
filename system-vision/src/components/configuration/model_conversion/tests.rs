// SPDX-FileCopyrightText: 2026 Conecsa
//
// SPDX-License-Identifier: AGPL-3.0-only

//! Unit tests for the conversion-overlay pure helpers (headless browser).
use super::*;
use wasm_bindgen_test::*;

#[wasm_bindgen_test]
fn terminal_statuses_end_the_job() {
    assert!(is_terminal("done"));
    assert!(is_terminal("failed"));
    assert!(!is_terminal("pending"));
    assert!(!is_terminal("converting_to_onnx"));
    assert!(!is_terminal("converting_to_engine"));
}

/// The engine build: the backend stays at 45 from start to finish.
const ENGINE_MILESTONE: u8 = 45;

#[wasm_bindgen_test]
fn the_bar_moves_during_the_whole_engine_build() {
    // Builds take about ten minutes on the device. No minute of the first
    // fifteen may pass without the number changing.
    let bar: Vec<u8> = (0..=15)
        .map(|minute| ramp_progress(f64::from(minute) * 60.0, ENGINE_MILESTONE))
        .collect();
    assert_eq!(bar[0], ENGINE_MILESTONE);
    assert!(bar.windows(2).all(|w| w[1] > w[0]), "stalled: {bar:?}");
}

#[wasm_bindgen_test]
fn a_running_job_never_shows_a_finished_bar() {
    for milestone in [0, 5, 40, 45] {
        assert!(ramp_progress(100_000.0, milestone) <= 95);
    }
    assert_eq!(ramp_progress(100_000.0, 100), 100);
}

#[wasm_bindgen_test]
fn a_new_milestone_never_moves_the_bar_back() {
    for elapsed in [0.0, 20.0, 300.0, 5_000.0] {
        let bar: Vec<u8> = [0, 5, 40, 45, 96, 100]
            .into_iter()
            .map(|milestone| ramp_progress(elapsed, milestone))
            .collect();
        assert!(bar.windows(2).all(|w| w[1] >= w[0]), "went back: {bar:?}");
    }
}

#[wasm_bindgen_test]
fn negative_elapsed_cannot_wrap_the_bar() {
    // A clock that ran backwards must stay at the milestone, not wrap or panic.
    assert_eq!(ramp_progress(-1.8e9, 0), 0);
    assert_eq!(ramp_progress(-1.8e9, 45), 45);
}

#[wasm_bindgen_test]
fn overlay_message_falls_back_while_the_job_is_queued() {
    assert_eq!(
        overlay_message("A step added later…", "best.pt", Locale::pt_BR),
        "A step added later…"
    );
    // A queued job has no step message yet; the overlay must still say something.
    assert!(overlay_message("", "best.pt", Locale::en).contains("best.pt"));
}

#[wasm_bindgen_test]
fn the_step_message_follows_the_language() {
    let steps = [
        "Converting .pt to ONNX…",
        "ONNX export complete. Building TensorRT engine…",
        "Building TensorRT .engine (this may take several minutes)…",
        "Reading the enrollment photos…",
        "Building the face engines (first gallery only; several minutes)…",
        "Enrolling photo 3 of 20…",
    ];
    for step in steps {
        for locale in [Locale::pt_BR, Locale::es] {
            let shown = overlay_message(step, "best.pt", locale);
            assert_ne!(shown, step);
            assert_ne!(shown, overlay_message(step, "best.pt", Locale::en));
        }
    }
    let enroll = overlay_message("Enrolling photo 3 of 20…", "f", Locale::pt_BR);
    assert!(enroll.contains('3') && enroll.contains("20"), "{enroll}");
}

#[wasm_bindgen_test]
fn the_recognised_steps_are_the_ones_the_service_writes() {
    const SERVICE: &str = concat!(
        include_str!("../../../../../inference-service/api/services/conversion_service.py"),
        include_str!("../../../../../inference-service/api/services/face_gallery_builder.py"),
    );
    for text in [
        MSG_ONNX,
        MSG_ONNX_DONE,
        MSG_ENGINE,
        MSG_FACE_PHOTOS,
        MSG_FACE_ENGINES,
        MSG_FACE_ENROLL,
    ] {
        assert!(SERVICE.contains(&format!("\"{text}")), "not written any more: {text}");
    }
}

#[wasm_bindgen_test]
fn only_one_driver_may_finish_a_job() {
    let (active, set_active) = signal(Some("j1".to_string()));

    // The poll and the event handler both see "done" for j1 …
    assert!(claim_finished("j1", active, set_active));
    // … but only the first claim wins, so the result is toasted once.
    assert!(!claim_finished("j1", active, set_active));
    assert_eq!(active.get_untracked(), None);
}

#[wasm_bindgen_test]
fn a_stale_job_cannot_close_someone_elses_overlay() {
    let (active, set_active) = signal(Some("j2".to_string()));
    assert!(!claim_finished("j1", active, set_active));
    assert_eq!(active.get_untracked().as_deref(), Some("j2"));
}
