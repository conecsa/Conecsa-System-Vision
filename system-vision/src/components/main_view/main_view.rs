// SPDX-FileCopyrightText: 2026 Conecsa
//
// SPDX-License-Identifier: AGPL-3.0-only

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use gloo_timers::future::TimeoutFuture;
use leptos::prelude::*;
use leptos::task::spawn_local;

use crate::api;
use crate::app::{check_api_health, refresh_status, SystemStatus};
use crate::components::application_select::use_application;
use crate::components::common::reply_order::ReplyOrder;
use crate::components::configuration::model_conversion::PendingConversion;
use crate::components::control_panel::ViewMode;
use crate::components::training::{TrainingConfirmModal, TrainingView};
use crate::i18n::*;
use crate::models::{AppState, PerformanceStats};

use super::main_component::MainComponent;

/// The dashboard view a host page can inject through Leptos context before
/// mounting [`MainView`].
///
/// The only consumer is the interactive user manual (`manual/sim-device`),
/// which drives the device UI from its prose and scrolls the prose when the
/// reader navigates inside the simulated device. Absent from context,
/// `MainView` owns a private signal and behaves exactly as before.
#[derive(Clone, Copy)]
pub struct HostView(pub RwSignal<ViewMode>);

#[component]
pub fn MainView() -> impl IntoView {
    let i18n = use_i18n();
    let host_view = use_context::<HostView>()
        .map(|h| h.0)
        .unwrap_or_else(|| RwSignal::new(ViewMode::LiveStream));
    // Provided (and loaded) here, before any consumer renders: the app and
    // the interactive manual both mount MainView.
    let application = use_application();
    let (status, set_status) = signal(None::<SystemStatus>);
    let (stats, set_stats) = signal(None::<PerformanceStats>);
    let (models, set_models) = signal(Vec::new());
    let (threshold, set_threshold) = signal(0.75_f32);
    let (overlay_threshold, set_overlay_threshold) = signal(0.45_f32);
    let (error_msg, set_error_msg) = signal(String::new());
    let (success_msg, set_success_msg) = signal(String::new());
    let (api_health, set_api_health) = signal(false);
    let (info_view, set_info_view) = signal(None::<String>);
    let (current_view, set_current_view) = (host_view.read_only(), host_view.write_only());
    // Bumped after a model select so model-scoped state (detection areas,
    // thresholds) is refreshed across sibling panels.
    let (model_refresh, set_model_refresh) = signal(0u32);
    let (camera_refresh, set_camera_refresh) = signal(0u32);
    // Latest camera health from the event stream; Camera Settings shows it live.
    let (camera_health, set_camera_health) = signal(None::<api::CameraHealth>);
    let (network_refresh, set_network_refresh) = signal(0u32);
    let (gpio_refresh, set_gpio_refresh) = signal(0u32);
    // Training page entry is confirmed (it stops inference); on training
    // completion the resulting conversion job is handed to Configuration.
    let (show_training_confirm, set_show_training_confirm) = signal(false);
    let (pending_conversion, set_pending_conversion) = signal(None::<PendingConversion>);
    // Latest `conversion_changed` payload from the app event stream. Lives here
    // rather than in Configuration because the training view replaces the whole
    // dashboard: events that arrive while training is on screen must still be
    // waiting for Configuration when it remounts.
    let (conversion_event, set_conversion_event) = signal(None::<api::ConversionStatusResponse>);
    // Set by Configuration while any model conversion runs; disables Start
    // Detection so the GPU stays free for the TensorRT engine build.
    let (converting, set_converting) = signal(false);
    // True while a training job owns the GPU (`training_progress` events plus
    // a status read on mount/snapshot/recovery, since a page reload, the hub
    // iframe or a federated round can land on the dashboard mid-run);
    // disables Start Detection like `converting`. The gateway refuses the
    // start (409) in the same states — this is the explanation, not the gate.
    let (training_active, set_training_active) = signal(false);
    // The dataset that job trains on (empty without one): the gallery marks it.
    let (training_dataset, set_training_dataset) = signal(String::new());
    let show_training_job = move |job: api::TrainingJobStatus| {
        let active = job.is_active();
        let _ = set_training_active.try_set(active);
        let _ = set_training_dataset.try_set(if active { job.dataset_id } else { String::new() });
    };
    // A read can be answered after a newer event (or read): its state is old.
    let training_order = StoredValue::new(ReplyOrder::default());
    let refresh_training_active = move || {
        let Some(request) = training_order.try_update_value(ReplyOrder::ask) else {
            return;
        };
        spawn_local(async move {
            if let Ok(job) = api::get_training_status().await
                && training_order.try_update_value(|o| o.accept(request)) == Some(true)
            {
                show_training_job(job);
            }
        });
    };
    // Bumped when any client changes a dataset; only the gallery follows it,
    // so an open editor keeps what is being drawn.
    let (datasets_refresh, set_datasets_refresh) = signal(0u32);

    // Load initial data
    spawn_local(async move {
        refresh_status(set_status, set_error_msg).await;
        check_api_health(set_api_health).await;
    });
    refresh_training_active();

    // Both background resources below end with the component: the poll loop
    // checks `alive` each tick and the SSE handle is dropped (closing the
    // EventSource) from `on_cleanup`. MainView is the single child of App
    // today, so this only matters once a router or conditional render can
    // remount it — but a remount that kept the old poller and stream would
    // double the gateway load and the refreshes, silently.
    let alive = Arc::new(AtomicBool::new(true));
    // Owner-scoped slot (the handle is not Send, so a local StoredValue).
    let sse_handle = StoredValue::new_local(None::<api::AppEventStreamHandle>);
    {
        let alive = alive.clone();
        on_cleanup(move || {
            alive.store(false, Ordering::Relaxed);
            sse_handle.update_value(|slot| {
                slot.take();
            });
        });
    }

    // Auto-refresh status and API health every 5 seconds. The high-frequency
    // PerformanceStats fields are pushed in real time via SSE below, so this
    // loop only covers the slow-changing fields (active model, is_running,
    // thresholds).
    let refresh_interval = {
        let alive = alive.clone();
        move || {
            let alive = alive.clone();
            spawn_local(async move {
                loop {
                    TimeoutFuture::new(5000).await;
                    if !alive.load(Ordering::Relaxed) {
                        break;
                    }
                    refresh_status(set_status, set_error_msg).await;
                    check_api_health(set_api_health).await;
                }
            });
        }
    };

    Effect::new(move |_| {
        refresh_interval();
    });

    // Unified application stream: ONE SSE connection per page load carrying
    // both invalidation events and high-rate performance stats. Any client can
    // change backend state (device UI, Node-RED, curl), so this reconciles the
    // mounted UI with authoritative backend reads whenever a relevant event
    // arrives; stats (`type: "stats"`) feed the dedicated `stats` signal in
    // real time. The handle lives in `sse_handle` for the MainView lifetime
    // and is dropped — closing the connection — on cleanup.
    Effect::new(move |_| {
        match api::subscribe_app_events(move |event| {
            // High-rate stats channel multiplexed onto the same stream.
            if event.event_type == "stats" {
                match serde_json::from_value::<PerformanceStats>(event.data.clone()) {
                    Ok(s) => set_stats.set(Some(s)),
                    Err(e) => leptos::logging::error!("Failed to parse stats event: {}", e),
                }
                return;
            }

            let is_snapshot = event.event_type == "state_snapshot";
            let has_key = |key: &str| event.keys.iter().any(|k| k == key);

            // Model-conversion progress. The device publishes the whole job on
            // every status change, so the overlay can render the real steps
            // instead of guessing from a poll it may not be able to make.
            // Matched on the type, not the `conversion` key: the gateway's
            // `conversion_started` carries that key too, but its payload is the
            // upload response rather than a job.
            if event.event_type == "conversion_changed" {
                match serde_json::from_value::<api::ConversionStatusResponse>(event.data.clone()) {
                    Ok(job) => set_conversion_event.set(Some(job)),
                    Err(e) => {
                        leptos::logging::error!("Failed to parse conversion event: {}", e)
                    }
                }
            }

            // Training-job progress: only whether one runs, and on which
            // dataset, matters here (the editor reads the full job itself). Matched on the
            // type: the `training` key is shared with other training-service
            // events whose payload is not a job.
            if event.event_type == "training_progress" {
                match serde_json::from_value::<api::TrainingJobStatus>(event.data.clone()) {
                    Ok(job) => {
                        let _ = training_order.try_update_value(ReplyOrder::pushed);
                        show_training_job(job);
                    }
                    Err(e) => leptos::logging::error!("Failed to parse training event: {}", e),
                }
            }
            if is_snapshot {
                refresh_training_active();
            }

            // The application type changed (any client, or the hub): re-read
            // it. The same event also carries the "models" and "status" keys
            // handled below, since a switch may deselect the active model.
            if event.event_type == "application_changed" || is_snapshot || has_key("application")
            {
                application.reload();
            }

            if is_snapshot || has_key("models") {
                let locale = i18n.get_locale_untracked();
                spawn_local(async move {
                    crate::app::load_models(set_models, set_error_msg, locale).await;
                });
            }

            if is_snapshot || has_key("status") || has_key("thresholds") {
                spawn_local(async move {
                    refresh_status(set_status, set_error_msg).await;
                });
            }

            if is_snapshot || has_key("classes") || has_key("areas") {
                set_model_refresh.update(|n| *n = n.wrapping_add(1));
            }

            if is_snapshot || has_key("datasets") || has_key("dataset") {
                set_datasets_refresh.update(|n| *n = n.wrapping_add(1));
            }

            if is_snapshot || has_key("camera") {
                set_camera_refresh.update(|n| *n = n.wrapping_add(1));
            }

            // Camera health is its own event and key: it changes while the
            // operator may be editing Camera Settings, so it must update the
            // status row without reloading (and wiping) the form.
            if event.event_type == "camera_health_changed" {
                match serde_json::from_value::<api::CameraHealth>(event.data.clone()) {
                    Ok(health) => set_camera_health.set(Some(health)),
                    Err(e) => leptos::logging::error!("Failed to parse camera health event: {}", e),
                }
            }

            if is_snapshot || has_key("network") {
                set_network_refresh.update(|n| *n = n.wrapping_add(1));
            }

            if is_snapshot || has_key("gpio") {
                set_gpio_refresh.update(|n| *n = n.wrapping_add(1));
            }
        }) {
            Ok(handle) => sse_handle.set_value(Some(handle)),
            Err(e) => leptos::logging::error!("Failed to open app event SSE: {}", e),
        }
    });

    // Keep threshold sliders synced with backend values (including external changes).
    Effect::new(move |_| {
        if let Some(status) = status.get() {
            set_threshold.set(status.confidence_threshold);
            set_overlay_threshold.set(status.overlay_threshold);
        }
    });

    // Fallback for a missed `application_changed` (SSE down): the 5 s status
    // poll carries the task; when it disagrees with what the UI shows, re-read
    // the application. Only once a read has answered — a failing read must
    // never be "corrected" into the selector.
    Effect::new(move |_| {
        if let Some(status) = status.get() {
            let shown = application.state.get_untracked();
            if shown.is_known() && AppState::from_task(status.task.as_deref()) != shown {
                application.reload();
            }
        }
    });

    // After a model select, refresh status immediately so the per-model
    // thresholds reflect on screen without waiting for the 5s poll. Detection
    // areas are refreshed by LiveVideoStream, which also watches model_refresh;
    // classes are refreshed by Configuration, which also watches it.
    Effect::new(move |prev: Option<u32>| {
        let key = model_refresh.get();
        // Skip the initial run (mount already fetches status).
        if prev.is_some() {
            spawn_local(async move {
                refresh_status(set_status, set_error_msg).await;
            });
        }
        key
    });

    // When the backend transitions from unreachable to healthy (cold start or
    // a backend restart), it has just restored the persisted model and its
    // per-model settings. Bump model_refresh so every per-model value
    // (thresholds, detection areas, classes) reloads — the one-shot mount
    // fetches would otherwise have run before the backend was ready, leaving
    // stale defaults until a manual reload or model re-select.
    Effect::new(move |was_healthy: Option<bool>| {
        let healthy = api_health.get();
        if was_healthy == Some(false) && healthy {
            set_model_refresh.update(|n| *n = n.wrapping_add(1));
            refresh_training_active();
        }
        healthy
    });

    let on_training_request = Callback::new(move |_| {
        // Training releases the GPU runtime, which would interrupt an
        // in-progress engine build — the backend's ReleaseRuntime refuses
        // during a conversion anyway, so block here and explain why.
        if converting.get_untracked() {
            let locale = i18n.get_locale_untracked();
            set_error_msg
                .set(td_string!(locale, main::conversion_wait_before_training).to_string());
            return;
        }
        set_show_training_confirm.set(true);
    });

    // Only the Training/non-Training distinction should swap the top-level view.
    // A `Memo` notifies only when this boolean actually flips, so navigating
    // among the dashboard views (Live/Camera/Flow/Settings) does NOT recreate
    // `MainComponent` (and thus does not remount long-lived children like
    // StatusComponent). Within MainComponent, the primary pane still switches
    // per `current_view`.
    // A device still waiting for its application type never shows training.
    let is_training = Memo::new(move |_| {
        current_view.get() == ViewMode::Training && !application.state.get().gated()
    });

    view! {
        {move || if is_training.get() {
            view! {
                <TrainingView
                    datasets_refresh=datasets_refresh
                    training_dataset=training_dataset
                    set_current_view=set_current_view
                    set_pending_conversion=set_pending_conversion
                />
            }.into_any()
        } else {
            view! {
                <MainComponent
                    status=status
                    set_status=set_status
                    stats=stats
                    models=models
                    set_models=set_models
                    threshold=threshold
                    set_threshold=set_threshold
                    overlay_threshold=overlay_threshold
                    set_overlay_threshold=set_overlay_threshold
                    error_msg=error_msg
                    set_error_msg=set_error_msg
                    success_msg=success_msg
                    set_success_msg=set_success_msg
                    api_health=api_health
                    info_view=info_view
                    set_info_view=set_info_view
                    current_view=current_view
                    set_current_view=set_current_view
                    model_refresh=model_refresh
                    set_model_refresh=set_model_refresh
                    camera_refresh=camera_refresh
                    camera_health=camera_health
                    network_refresh=network_refresh
                    gpio_refresh=gpio_refresh
                    on_training_request=on_training_request
                    external_conversion=pending_conversion
                    conversion_event=conversion_event
                    converting=converting
                    set_converting=set_converting
                    training_active=training_active
                />
            }.into_any()
        }}

        <TrainingConfirmModal
            visible=show_training_confirm
            set_visible=set_show_training_confirm
            set_current_view=set_current_view
            set_error_msg=set_error_msg
        />
    }
}
