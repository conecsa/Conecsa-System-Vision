// SPDX-FileCopyrightText: 2026 Conecsa
//
// SPDX-License-Identifier: AGPL-3.0-only

use std::time::Duration;

use leptos::prelude::*;

use super::alert_message::{AlertKind, AlertMessage};
use super::stream_info_message::StreamInfoMessage;

/// How long a message stays: 3 s plus 0.05 s per character, at most 5 s.
pub(super) fn reading_time(msg: &str) -> Duration {
    Duration::from_millis((3000 + 50 * msg.chars().count() as u64).min(5000))
}

/// Clear each message once its time is up. Every message gets the whole of its
/// own time: a new one, even with the same text, or a dismissal cancels the
/// timer of the one before, and so does leaving the page.
pub(super) fn setup_auto_close(
    msg_signal: ReadSignal<String>,
    set_msg_signal: WriteSignal<String>,
    duration: fn(&str) -> Duration,
) {
    Effect::new(move |_| {
        let time = msg_signal.with(|msg| (!msg.is_empty()).then(|| duration(msg)));
        let Some(time) = time else {
            return;
        };
        let clear = move || {
            let _ = set_msg_signal.try_set(String::new());
        };
        if let Ok(timer) = set_timeout_with_handle(clear, time) {
            on_cleanup(move || timer.clear());
        }
    });
}

#[component]
pub fn PopupMessages(
    error_msg: ReadSignal<String>,
    success_msg: ReadSignal<String>,
    info_view: ReadSignal<Option<String>>,
    set_error_msg: WriteSignal<String>,
    set_success_msg: WriteSignal<String>,
    _set_info_view: WriteSignal<Option<String>>,
) -> impl IntoView {
    // Auto-close messages after 3-5 seconds (duration based on message length)
    setup_auto_close(error_msg, set_error_msg, reading_time);
    setup_auto_close(success_msg, set_success_msg, reading_time);

    view! {
        // The outer box stays zero-height in the normal flow; the messages are
        // absolutely positioned so they float as an overlay over the content
        // below instead of taking layout space and pushing everything down.
        <div class="relative w-full z-50">
            <div class="absolute inset-x-0 top-0 flex flex-col gap-2">
                <AlertMessage message=error_msg kind=AlertKind::Error />
                <AlertMessage message=success_msg kind=AlertKind::Success />
                <StreamInfoMessage info_view=info_view />
            </div>
        </div>
    }
}
