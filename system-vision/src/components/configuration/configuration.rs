// SPDX-FileCopyrightText: 2026 Conecsa
//
// SPDX-License-Identifier: AGPL-3.0-only

use crate::api;
use crate::app::{load_models, refresh_status, ModelInfo, SystemStatus};
use crate::components::application_select::use_application;
use crate::components::class_names::ClassNames;
use crate::components::detection_models::DetectionModels;
use crate::components::panel_header::PanelHeader;
use crate::i18n::*;
use crate::models::Task;
use leptos::prelude::*;
use leptos::task::spawn_local;

use super::conversion_overlay::ConversionOverlay;
use super::model_conversion;
use super::threshold_slider::ThresholdSlider;

#[component]
pub fn Configuration(
    _status: ReadSignal<Option<SystemStatus>>,
    models: ReadSignal<Vec<ModelInfo>>,
    set_models: WriteSignal<Vec<ModelInfo>>,
    threshold: ReadSignal<f32>,
    set_threshold: WriteSignal<f32>,
    overlay_threshold: ReadSignal<f32>,
    set_overlay_threshold: WriteSignal<f32>,
    set_error_msg: WriteSignal<String>,
    set_success_msg: WriteSignal<String>,
    set_status: WriteSignal<Option<SystemStatus>>,
    // Per-model refresh trigger (owned by MainView). Bumped on model select
    // and when the backend becomes healthy; we fan it out to the classes
    // re-fetch below so per-model classes reload alongside areas/thresholds.
    model_refresh: ReadSignal<u32>,
    set_model_refresh: WriteSignal<u32>,
    /// Conversion started elsewhere (the training-service uploading its
    /// trained model). When set, the standard overlay + poll attach to it —
    /// same UX as a manual .pt upload.
    external_conversion: ReadSignal<Option<model_conversion::PendingConversion>>,
    /// Latest `conversion_changed` payload seen on the app event stream (owned
    /// by MainView, which survives the training view replacing the dashboard).
    /// This is the overlay's primary driver: it carries the backend's own step
    /// message and progress, so the overlay works even when the poll does not.
    conversion_event: ReadSignal<Option<api::ConversionStatusResponse>>,
    /// Mirrors "a conversion is in progress" up to the control panel so it can
    /// disable Start Detection while the engine is being built.
    set_converting: WriteSignal<bool>,
) -> impl IntoView {
    let i18n = use_i18n();
    // Role gating: the detection thresholds are admin-only; sliders stay visible.
    let privileged = crate::components::access::privileged();
    let restricted_title = move || {
        if privileged {
            ""
        } else {
            t_string!(i18n, common::restricted_to_admins)
        }
    };
    // Classification has no NMS, so the overlay (IoU) threshold does not
    // apply and its slider is hidden. For face recognition both thresholds
    // apply, as the face detector's score gate and its NMS overlap.
    let application = use_application();
    let overlay_applies = move || application.task() != Some(Task::Classify);
    // Per-model segmentation instance limit: shown on a segmentation device
    // only, following the value the status reports.
    let segment_applies = move || application.task() == Some(Task::Segment);
    let (max_instances, set_max_instances) = signal(32u32);
    Effect::new(move |_| {
        if let Some(limit) = _status.get().and_then(|s| s.segment_max_instances) {
            set_max_instances.set(limit);
        }
    });
    // Face recognition: the gallery match threshold, the smallest face worth
    // recognizing and how many faces one frame may carry. Same shape as the
    // segmentation instance limit: the status reports the values in effect and
    // every change is one POST, followed by a status re-read.
    let face_applies = move || application.task() == Some(Task::Face);
    let (match_threshold, set_match_threshold) = signal(0.363f32);
    let (min_size_px, set_min_size_px) = signal(40u32);
    let (max_faces, set_max_faces) = signal(5u32);
    Effect::new(move |_| {
        let Some(status) = _status.get() else { return };
        if let Some(v) = status.face_match_threshold {
            set_match_threshold.set(v);
        }
        if let Some(v) = status.face_min_size_px {
            set_min_size_px.set(v);
        }
        if let Some(v) = status.face_max_faces {
            set_max_faces.set(v);
        }
    });
    // State for loading / conversion overlay — owned here so the overlay covers the full panel
    let (active_job_id, set_active_job_id) = signal(Option::<String>::None);
    let (overlay_message, set_overlay_message) = signal(String::new());
    let (overlay_progress, set_overlay_progress) = signal(0u8);

    // A job id is set for the whole duration of any conversion (manual upload
    // or training handoff) and cleared when it finishes.
    Effect::new(move |_| set_converting.set(active_job_id.get().is_some()));

    // Primary driver: every `conversion_changed` event the device publishes.
    // Adopting a job here means the overlay appears for conversions this tab
    // never started (training handoff, another operator, a page opened
    // mid-conversion) and its step text tracks the backend directly.
    Effect::new(move |_| {
        let Some(status) = conversion_event.get() else {
            return;
        };
        let locale = i18n.get_locale_untracked();
        let active = active_job_id.get_untracked();

        if model_conversion::is_terminal(&status.status) {
            // Only the job we are showing may close the overlay, and only once
            // — the fallback poll is watching the same job.
            if !model_conversion::claim_finished(
                &status.job_id,
                active_job_id,
                set_active_job_id,
            ) {
                return;
            }
            spawn_local(async move {
                let filename = status.original_filename.clone();
                model_conversion::apply_terminal_status(
                    &status,
                    &filename,
                    locale,
                    set_success_msg,
                    set_error_msg,
                    set_models,
                    set_model_refresh,
                )
                .await;
            });
            return;
        }

        set_overlay_message.set(model_conversion::overlay_message(
            &status.message,
            &status.original_filename,
            locale,
        ));
        set_overlay_progress.set(model_conversion::ramp_progress(
            status.elapsed_secs.unwrap_or(0.0),
            status.progress,
        ));
        if active.as_deref() == Some(status.job_id.as_str()) {
            return; // already attached; the update above is all that was needed
        }

        set_active_job_id.set(Some(status.job_id.clone()));
        // The poll is only a fallback for a dead event stream, so it starts
        // from the age the device just reported rather than from zero.
        spawn_local(async move {
            model_conversion::poll_conversion_job(
                model_conversion::ConversionPollConfig {
                    job_id: status.job_id,
                    initial_elapsed_secs: status.elapsed_secs.unwrap_or(0.0),
                    original_filename: status.original_filename,
                    timeout_secs: 660.0,
                    i18n,
                },
                active_job_id,
                set_active_job_id,
                set_overlay_message,
                set_overlay_progress,
                set_success_msg,
                set_error_msg,
                set_models,
                set_model_refresh,
            )
            .await;
        });
    });

    Effect::new(move |_| {
        let Some(pc) = external_conversion.get() else {
            return;
        };
        if active_job_id.get_untracked().is_some() {
            return;
        }
        let locale = i18n.get_locale_untracked();
        set_active_job_id.set(Some(pc.job_id.clone()));
        set_overlay_message.set(td_string!(
            locale,
            models::converting_to_engine,
            name = pc.filename.clone()
        ));
        set_overlay_progress.set(0);
        spawn_local(async move {
            model_conversion::poll_conversion_job(
                model_conversion::ConversionPollConfig {
                    job_id: pc.job_id,
                    initial_elapsed_secs: pc.elapsed_secs,
                    original_filename: pc.filename,
                    timeout_secs: 660.0,
                    i18n,
                },
                active_job_id,
                set_active_job_id,
                set_overlay_message,
                set_overlay_progress,
                set_success_msg,
                set_error_msg,
                set_models,
                set_model_refresh,
            )
            .await;
        });
    });

    // Trigger that ClassNames watches: incrementing it causes a re-fetch of
    // the active model's classes. Driven by the per-model `model_refresh`
    // trigger (model select / backend-healthy) via the Effect below.
    let (refresh_classes, set_refresh_classes) = signal(0u32);

    // Fan `model_refresh` out to the classes re-fetch. Skip the initial run —
    // ClassNames already fetches on mount.
    Effect::new(move |prev: Option<u32>| {
        let key = model_refresh.get();
        if prev.is_some() {
            set_refresh_classes.update(|n| *n = n.wrapping_add(1));
        }
        key
    });

    // Load models on mount
    let mount_locale = i18n.get_locale_untracked();
    spawn_local(async move {
        load_models(set_models, set_error_msg, mount_locale).await;
    });

    let update_threshold = Callback::new(move |val: f32| {
        let locale = i18n.get_locale_untracked();
        spawn_local(async move {
            match api::set_threshold(val).await {
                Ok(_) => {
                    set_success_msg.set(td_string!(
                        locale,
                        models::threshold_set,
                        value = format!("{:.2}", val)
                    ));
                    refresh_status(set_status, set_error_msg).await;
                }
                Err(e) => set_error_msg.set(td_string!(
                    locale,
                    models::failed_to_set_threshold,
                    err = e
                )),
            }
        });
    });

    let update_overlay_threshold = Callback::new(move |val: f32| {
        let locale = i18n.get_locale_untracked();
        spawn_local(async move {
            match api::set_overlay_threshold(val).await {
                Ok(_) => {
                    set_success_msg.set(td_string!(
                        locale,
                        models::overlay_threshold_set,
                        value = format!("{:.2}", val)
                    ));
                    refresh_status(set_status, set_error_msg).await;
                }
                Err(e) => set_error_msg.set(td_string!(
                    locale,
                    models::failed_to_set_overlay_threshold,
                    err = e
                )),
            }
        });
    });

    let update_max_instances = Callback::new(move |val: u32| {
        let locale = i18n.get_locale_untracked();
        spawn_local(async move {
            match api::set_segment_max_instances(val).await {
                Ok(_) => {
                    set_success_msg.set(td_string!(
                        locale,
                        models::segment_max_instances_set,
                        value = val.to_string()
                    ));
                    refresh_status(set_status, set_error_msg).await;
                }
                Err(e) => set_error_msg.set(td_string!(
                    locale,
                    models::failed_to_set_segment_max_instances,
                    err = e
                )),
            }
        });
    });

    // One writer for the three face settings: only the changed field is sent.
    let update_face_settings = Callback::new(move |(settings, message): (api::FaceSettings, String)| {
        let locale = i18n.get_locale_untracked();
        spawn_local(async move {
            match api::set_face_settings(settings).await {
                Ok(_) => {
                    set_success_msg.set(message);
                    refresh_status(set_status, set_error_msg).await;
                }
                Err(e) => set_error_msg.set(td_string!(
                    locale,
                    models::failed_to_set_face_settings,
                    err = e
                )),
            }
        });
    });

    view! {
        // Scrolls at every width: the side panel only grants the card its own
        // scroll from 1280px up (app-layout.css), and in the hub's narrower
        // webview a task with more settings would otherwise cut its last
        // sections off.
        <div class="ui-card ui-card-pad ui-card-scroll h-full min-h-0 flex flex-col relative">
            <ConversionOverlay
                active_job_id=active_job_id
                message=overlay_message
                progress=overlay_progress
            />

            // ===== Configuration Header =====
            <PanelHeader
                title=move || t_string!(i18n, models::configuration_title)
                trailing=view! {
                    <div class="flex items-center gap-2">
                        <span class="ui-label-xs">{t!(i18n, models::runtime_label)}</span>
                        <span class="ui-badge ui-badge-primary normal-case">
                            "TensorRT"
                        </span>
                    </div>
                }.into_any()
            >
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M10.325 4.317c.426-1.756 2.924-1.756 3.35 0a1.724 1.724 0 002.573 1.066c1.543-.94 3.31.826 2.37 2.37a1.724 1.724 0 001.065 2.572c1.756.426 1.756 2.924 0 3.35a1.724 1.724 0 00-1.066 2.573c.94 1.543-.826 3.31-2.37 2.37a1.724 1.724 0 00-2.572 1.065c-.426 1.756-2.924 1.756-3.35 0a1.724 1.724 0 00-2.573-1.066c-1.543.94-3.31-.826-2.37-2.37a1.724 1.724 0 00-1.065-2.572c-1.756-.426-1.756-2.924 0-3.35a1.724 1.724 0 001.066-2.573c-.94-1.543.826-3.31 2.37-2.37.996.608 2.296.07 2.572-1.065z" />
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
            </PanelHeader>

            // ===== Confidence Threshold Section =====
            <ThresholdSlider
                label=move || t_string!(i18n, models::confidence_threshold)
                description=move || if face_applies() {
                    t_string!(i18n, models::confidence_threshold_desc_face)
                } else {
                    t_string!(i18n, models::confidence_threshold_desc)
                }
                value=threshold
                set_value=set_threshold
                on_change=update_threshold
                disabled=!privileged
                title=restricted_title
            />

            // ===== Overlay Threshold Section (detection only) =====
            <Show when=overlay_applies>
                <ThresholdSlider
                    label=move || t_string!(i18n, models::overlay_threshold)
                    description=move || if face_applies() {
                        t_string!(i18n, models::overlay_threshold_desc_face)
                    } else {
                        t_string!(i18n, models::overlay_threshold_desc)
                    }
                    value=overlay_threshold
                    set_value=set_overlay_threshold
                    on_change=update_overlay_threshold
                    disabled=!privileged
                    title=restricted_title
                />
            </Show>

            // ===== Instance Limit Section (segmentation only) =====
            <Show when=segment_applies>
                <div class="mb-4">
                    <h3 class="ui-section-title mb-2">
                        {move || t_string!(i18n, models::segment_max_instances)}
                    </h3>
                    <div class="flex items-center gap-3 mb-2">
                        <input
                            type="range"
                            min="1"
                            max="64"
                            step="1"
                            prop:value=move || max_instances.get().to_string()
                            on:input=move |ev| {
                                if let Ok(val) = event_target_value(&ev).parse::<u32>() {
                                    set_max_instances.set(val);
                                }
                            }
                            on:change=move |ev| {
                                if let Ok(val) = event_target_value(&ev).parse::<u32>() {
                                    update_max_instances.run(val);
                                }
                            }
                            disabled=!privileged
                            title=restricted_title
                            aria-label=move || t_string!(i18n, models::segment_max_instances)
                            class="ui-range"
                        />
                        <span class="ui-value min-w-12 text-center text-sm">
                            {move || max_instances.get().to_string()}
                        </span>
                    </div>
                    <p class="ui-help text-sm leading-relaxed">
                        {move || t_string!(i18n, models::segment_max_instances_desc)}
                    </p>
                </div>
            </Show>

            // ===== Face Recognition Section (face only) =====
            <Show when=face_applies>
                <div class="mb-4">
                    <h3 class="ui-section-title mb-2">
                        {move || t_string!(i18n, models::face_match_threshold)}
                    </h3>
                    <div class="flex items-center gap-3 mb-2">
                        <input
                            type="range"
                            min="0"
                            max="1"
                            step="0.005"
                            prop:value=move || match_threshold.get().to_string()
                            on:input=move |ev| {
                                if let Ok(val) = event_target_value(&ev).parse::<f32>() {
                                    set_match_threshold.set(val);
                                }
                            }
                            on:change=move |ev| {
                                if let Ok(val) = event_target_value(&ev).parse::<f32>() {
                                    set_match_threshold.set(val);
                                    let locale = i18n.get_locale_untracked();
                                    update_face_settings.run((
                                        api::FaceSettings {
                                            match_threshold: Some(val),
                                            ..Default::default()
                                        },
                                        td_string!(
                                            locale,
                                            models::face_match_threshold_set,
                                            value = format!("{val:.3}")
                                        ),
                                    ));
                                }
                            }
                            disabled=!privileged
                            title=restricted_title
                            aria-label=move || t_string!(i18n, models::face_match_threshold)
                            class="ui-range"
                        />
                        <span class="ui-value min-w-12 text-center text-sm">
                            {move || format!("{:.3}", match_threshold.get())}
                        </span>
                    </div>
                    <p class="ui-help text-sm leading-relaxed mb-4">
                        {move || t_string!(i18n, models::face_match_threshold_desc)}
                    </p>

                    <h3 class="ui-section-title mb-2">
                        {move || t_string!(i18n, models::face_min_size)}
                    </h3>
                    <div class="flex items-center gap-3 mb-2">
                        <input
                            type="range"
                            min="0"
                            max="1024"
                            step="8"
                            prop:value=move || min_size_px.get().to_string()
                            on:input=move |ev| {
                                if let Ok(val) = event_target_value(&ev).parse::<u32>() {
                                    set_min_size_px.set(val);
                                }
                            }
                            on:change=move |ev| {
                                if let Ok(val) = event_target_value(&ev).parse::<u32>() {
                                    set_min_size_px.set(val);
                                    let locale = i18n.get_locale_untracked();
                                    update_face_settings.run((
                                        api::FaceSettings {
                                            min_size_px: Some(val),
                                            ..Default::default()
                                        },
                                        td_string!(
                                            locale,
                                            models::face_min_size_set,
                                            value = val.to_string()
                                        ),
                                    ));
                                }
                            }
                            disabled=!privileged
                            title=restricted_title
                            aria-label=move || t_string!(i18n, models::face_min_size)
                            class="ui-range"
                        />
                        <span class="ui-value min-w-12 text-center text-sm">
                            {move || format!("{} px", min_size_px.get())}
                        </span>
                    </div>
                    <p class="ui-help text-sm leading-relaxed mb-4">
                        {move || t_string!(i18n, models::face_min_size_desc)}
                    </p>

                    <h3 class="ui-section-title mb-2">
                        {move || t_string!(i18n, models::face_max_faces)}
                    </h3>
                    <div class="flex items-center gap-3 mb-2">
                        <input
                            type="range"
                            min="1"
                            max="20"
                            step="1"
                            prop:value=move || max_faces.get().to_string()
                            on:input=move |ev| {
                                if let Ok(val) = event_target_value(&ev).parse::<u32>() {
                                    set_max_faces.set(val);
                                }
                            }
                            on:change=move |ev| {
                                if let Ok(val) = event_target_value(&ev).parse::<u32>() {
                                    set_max_faces.set(val);
                                    let locale = i18n.get_locale_untracked();
                                    update_face_settings.run((
                                        api::FaceSettings {
                                            max_faces: Some(val),
                                            ..Default::default()
                                        },
                                        td_string!(
                                            locale,
                                            models::face_max_faces_set,
                                            value = val.to_string()
                                        ),
                                    ));
                                }
                            }
                            disabled=!privileged
                            title=restricted_title
                            aria-label=move || t_string!(i18n, models::face_max_faces)
                            class="ui-range"
                        />
                        <span class="ui-value min-w-12 text-center text-sm">
                            {move || max_faces.get().to_string()}
                        </span>
                    </div>
                    // One paragraph, not two: this is the tallest section in
                    // the panel and every line pushes the models further down.
                    <p class="ui-help text-sm leading-relaxed">
                        {move || format!(
                            "{} {}",
                            t_string!(i18n, models::face_max_faces_desc),
                            t_string!(i18n, models::face_privacy_note),
                        )}
                    </p>
                </div>
            </Show>

            // ===== Class Names Section =====
            <ClassNames
                refresh_classes=refresh_classes
                set_error_msg=set_error_msg
                set_success_msg=set_success_msg
                face=Signal::derive(face_applies)
            />

            // ===== Detection Models Section =====
            <DetectionModels
                models=models
                set_models=set_models
                set_model_refresh=set_model_refresh
                active_job_id=active_job_id
                set_active_job_id=set_active_job_id
                set_overlay_message=set_overlay_message
                set_overlay_progress=set_overlay_progress
                set_error_msg=set_error_msg
                set_success_msg=set_success_msg
            />
        </div>
    }
}
