// SPDX-FileCopyrightText: 2026 Conecsa
//
// SPDX-License-Identifier: AGPL-3.0-only

//! The alerts' auto-close timers, run against the real clock with short times.

use std::time::Duration;

use gloo_timers::future::TimeoutFuture;
use leptos::mount::mount_to;
use leptos::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_test::*;

use super::popup_messages::{reading_time, setup_auto_close};

const TIME_MS: u32 = 300;

fn short(_: &str) -> Duration {
    Duration::from_millis(TIME_MS as u64)
}

/// Mount the timers alone; dropping the handle disposes them.
fn mounted(msg: ReadSignal<String>, set_msg: WriteSignal<String>) -> impl Sized {
    let host = document().create_element("div").unwrap().unchecked_into::<web_sys::HtmlElement>();
    mount_to(host, move || setup_auto_close(msg, set_msg, short))
}

#[wasm_bindgen_test]
fn longer_messages_stay_longer_within_bounds() {
    assert_eq!(reading_time("x"), Duration::from_millis(3050));
    assert_eq!(reading_time(&"é".repeat(20)), Duration::from_millis(4000));
    assert_eq!(reading_time(&"x".repeat(500)), Duration::from_millis(5000));
}

#[wasm_bindgen_test]
async fn a_replaced_message_keeps_its_own_time() {
    let owner = Owner::new();
    owner.set();
    // The second is the same text as the first: still a new message.
    for next in ["second", "first"] {
        let (msg, set_msg) = signal("first".to_string());
        let _page = mounted(msg, set_msg);
        TimeoutFuture::new(TIME_MS * 2 / 3).await;
        set_msg.set(next.to_string());
        TimeoutFuture::new(TIME_MS * 2 / 3).await;
        assert_eq!(msg.get_untracked(), next, "the first one's timer is gone");
        TimeoutFuture::new(TIME_MS * 2 / 3).await;
        assert_eq!(msg.get_untracked(), "");
    }
}

#[wasm_bindgen_test]
async fn a_dismissed_message_leaves_no_timer_behind() {
    let owner = Owner::new();
    owner.set();
    let (msg, set_msg) = signal("first".to_string());
    let _page = mounted(msg, set_msg);
    TimeoutFuture::new(TIME_MS / 3).await;
    set_msg.set(String::new());
    TimeoutFuture::new(TIME_MS / 3).await;
    set_msg.set("second".to_string());
    TimeoutFuture::new(TIME_MS * 2 / 3).await;
    assert_eq!(msg.get_untracked(), "second");
}

#[wasm_bindgen_test]
async fn leaving_the_page_cancels_the_timer() {
    let owner = Owner::new();
    owner.set();
    let (msg, set_msg) = signal("first".to_string());
    let page = mounted(msg, set_msg);
    TimeoutFuture::new(TIME_MS / 3).await;
    drop(page);
    TimeoutFuture::new(TIME_MS).await;
    assert_eq!(msg.get_untracked(), "first");
}
