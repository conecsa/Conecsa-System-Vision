// SPDX-FileCopyrightText: 2026 Conecsa
//
// SPDX-License-Identifier: AGPL-3.0-only

//! Unit tests for the ordering of status replies and events.
use super::*;
use wasm_bindgen_test::*;

#[wasm_bindgen_test]
fn an_older_status_reply_never_replaces_a_newer_one() {
    let mut order = ReplyOrder::default();
    let (before_start, after_start) = (order.ask(), order.ask());
    assert!(order.accept(after_start));
    assert!(!order.accept(before_start), "asked before the access point started");
    let next = order.ask();
    assert!(order.accept(next));
}

#[wasm_bindgen_test]
fn replies_slower_than_the_timer_are_still_shown() {
    let mut order = ReplyOrder::default();
    let first = order.ask();
    let second = order.ask();
    assert!(order.accept(first));
    let _third = order.ask();
    assert!(order.accept(second));
}

#[wasm_bindgen_test]
fn a_read_under_way_when_an_event_arrives_is_old() {
    // Asked while a job ran, answered after its "done" event: showing it
    // would bring the finished job's badge back.
    let mut order = ReplyOrder::default();
    let while_running = order.ask();
    order.pushed();
    assert!(!order.accept(while_running));
    // The other way round: a read asked for after the event sees a new job.
    let after_done = order.ask();
    assert!(order.accept(after_done));
}

#[wasm_bindgen_test]
fn an_idle_reply_does_not_hide_a_job_an_event_announced() {
    let mut order = ReplyOrder::default();
    let (idle, also_idle) = (order.ask(), order.ask());
    assert!(order.accept(idle));
    order.pushed(); // a new job started
    assert!(!order.accept(also_idle));
}
