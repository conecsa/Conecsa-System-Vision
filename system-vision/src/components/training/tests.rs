// SPDX-FileCopyrightText: 2026 Conecsa
//
// SPDX-License-Identifier: AGPL-3.0-only

//! The dataset gallery following changes made by other clients, against a
//! `window.fetch` answered from a list the test edits.

use gloo_timers::future::TimeoutFuture;
use leptos::mount::mount_to;
use leptos::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_test::*;

use super::dataset_gallery::{Coalesce, DatasetGallery};
use crate::i18n::I18nContextProvider;

#[wasm_bindgen_test]
fn a_burst_of_changes_costs_one_more_request() {
    let mut requests = Coalesce::default();
    assert!(requests.ask());
    assert!(!requests.ask());
    assert!(!requests.ask());
    assert!(requests.done(), "the changes that came meanwhile");
    assert!(!requests.done());
    assert!(requests.ask(), "idle again");
}

/// `window.fetch` answers `/training/datasets` with `window.__datasets`.
struct FakeFetch;

impl FakeFetch {
    fn install() -> Self {
        js_sys::eval(
            "window.__fetch = window.fetch; window.__lists = 0;
             window.fetch = () => { window.__lists++; return Promise.resolve(new Response(
               JSON.stringify({ datasets: window.__datasets }),
               { headers: { 'Content-Type': 'application/json' } })); };",
        )
        .unwrap();
        FakeFetch
    }

    fn serve(&self, names: &[&str]) {
        let list: Vec<_> = names
            .iter()
            .enumerate()
            .map(|(i, name)| serde_json::json!({ "dataset_id": format!("d{i}"), "name": name }))
            .collect();
        js_sys::eval(&format!("window.__datasets = {}", serde_json::json!(list))).unwrap();
    }

    fn lists(&self) -> u32 {
        js_sys::eval("window.__lists").unwrap().as_f64().unwrap() as u32
    }
}

impl Drop for FakeFetch {
    fn drop(&mut self) {
        let _ = js_sys::eval("window.fetch = window.__fetch");
    }
}

#[wasm_bindgen_test]
async fn the_gallery_follows_other_clients_and_the_training_job() {
    let owner = Owner::new();
    owner.set();
    let api = FakeFetch::install();
    api.serve(&["bolts"]);
    let (changed, set_changed) = signal(0u32);
    let (training, set_training) = signal("d0".to_string());
    let (_, set_error) = signal(String::new());
    let (_, set_success) = signal(String::new());
    let host = document().create_element("div").unwrap().unchecked_into::<web_sys::HtmlElement>();
    let _page = mount_to(host.clone(), move || {
        view! {
            <I18nContextProvider>
                <DatasetGallery
                    datasets_refresh=changed
                    training_dataset=training
                    on_open=Callback::new(|_| {})
                    set_error_msg=set_error
                    set_success_msg=set_success
                />
            </I18nContextProvider>
        }
    });
    let names = || {
        let cards = host.query_selector_all(".ui-dataset-card-name").unwrap();
        (0..cards.length())
            .filter_map(|i| cards.item(i)?.text_content())
            .collect::<Vec<_>>()
    };
    TimeoutFuture::new(100).await;
    assert_eq!(names(), ["bolts"]);
    let marked = host.inner_html();

    // Another client creates one and renames the other.
    api.serve(&["screws", "nuts"]);
    let before = api.lists();
    for _ in 0..20 {
        set_changed.update(|n| *n += 1);
        TimeoutFuture::new(0).await;
    }
    TimeoutFuture::new(100).await;
    assert_eq!(names(), ["screws", "nuts"]);
    assert!(api.lists() > before);

    // ... and deletes them; the job ends with the gallery open.
    api.serve(&["bolts"]);
    set_changed.update(|n| *n += 1);
    TimeoutFuture::new(100).await;
    assert_eq!(names(), ["bolts"]);
    assert_eq!(host.inner_html(), marked);
    set_training.set(String::new());
    TimeoutFuture::new(50).await;
    assert_ne!(host.inner_html(), marked, "the badge is gone");
}
