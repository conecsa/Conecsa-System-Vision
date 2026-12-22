// SPDX-FileCopyrightText: 2026 Conecsa
//
// SPDX-License-Identifier: AGPL-3.0-only

use crate::api;
use crate::app::{load_models, ModelInfo};
use crate::i18n::*;
use leptos::prelude::*;
use leptos::task::spawn_local;
use wasm_bindgen::JsCast;

use crate::components::configuration::model_conversion::{
    overlay_message, poll_conversion_job, ramp_progress, ConversionPollConfig,
};

use super::context_menu::ModelContextMenu;
use super::model_list::ModelList;
use super::section_header::ModelSectionHeader;

#[component]
pub fn DetectionModels(
    models: ReadSignal<Vec<ModelInfo>>,
    set_models: WriteSignal<Vec<ModelInfo>>,
    // Bumped after a successful model select so all per-model state
    // (detection areas, thresholds, classes) is refreshed on screen.
    set_model_refresh: WriteSignal<u32>,
    // Overlay signals are owned by Configuration so the overlay can cover the full panel
    active_job_id: ReadSignal<Option<String>>,
    set_active_job_id: WriteSignal<Option<String>>,
    set_overlay_message: WriteSignal<String>,
    set_overlay_progress: WriteSignal<u8>,
    set_error_msg: WriteSignal<String>,
    set_success_msg: WriteSignal<String>,
) -> impl IntoView {
    let i18n = use_i18n();
    let application = crate::components::application_select::use_application();
    let file_input_ref = NodeRef::<leptos::html::Input>::new();

    let (context_menu_visible, set_context_menu_visible) = signal(false);
    let (context_menu_x, set_context_menu_x) = signal(0);
    let (context_menu_y, set_context_menu_y) = signal(0);
    let (selected_model_for_delete, set_selected_model_for_delete) = signal(String::new());

    // On mount, recover any in-progress conversion that was running before a page
    // refresh. The app event stream normally gets here first; this covers the
    // case where the conversion started before this tab opened.
    spawn_local(async move {
        let jobs = match api::list_active_conversions().await {
            Ok(resp) => resp.jobs,
            // Log the failure: silently returning would look exactly like
            // "no conversion is running".
            Err(e) => {
                leptos::logging::error!("Could not list active conversions: {}", e);
                return;
            }
        };
        let Some(job) = jobs.into_iter().next() else {
            return;
        };
        if active_job_id.get_untracked().is_some() {
            return; // the event stream already attached this overlay
        }

        // The device reports the job's own age; deriving it from `started_at`
        // would subtract the device's clock from the browser's.
        let elapsed = job.elapsed_secs.unwrap_or(0.0);
        set_active_job_id.set(Some(job.job_id.clone()));
        set_overlay_message.set(overlay_message(
            &job.message,
            &job.original_filename,
            i18n.get_locale_untracked(),
        ));
        set_overlay_progress.set(ramp_progress(elapsed, job.progress));

        poll_conversion_job(
            ConversionPollConfig {
                job_id: job.job_id,
                initial_elapsed_secs: elapsed,
                original_filename: job.original_filename,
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

    let upload_model = Callback::new(move |_| {
        if let Some(input) = file_input_ref.get() {
            input.click();
        }
    });

    // Name of the active model (the one shown as selected in the list).
    let active_model: Signal<Option<String>> = Signal::derive(move || {
        models
            .get()
            .iter()
            .find(|m| m.is_active)
            .map(|m| m.name.clone())
    });

    // Programmatic anchor click: the browser drives the download (filename
    // comes from the gateway's Content-Disposition).
    let download_model = Callback::new(move |_: ()| {
        let locale = i18n.get_locale_untracked();
        let Some(name) = active_model.get_untracked() else {
            return;
        };
        let url = api::model_download_url(&name);
        let Some(document) = web_sys::window().and_then(|w| w.document()) else {
            return;
        };
        let Ok(anchor) = document.create_element("a") else {
            set_error_msg.set(td_string!(locale, models::could_not_start_download).to_string());
            return;
        };
        let _ = anchor.set_attribute("href", &url);
        let _ = anchor.set_attribute("download", &name);
        anchor.unchecked_ref::<web_sys::HtmlElement>().click();
        // The browser saves without a path picker, so tell the user where.
        set_success_msg.set(td_string!(locale, models::downloading_to_folder, name = name));
    });

    let on_file_change = move |_| {
        let locale = i18n.get_locale_untracked();
        if let Some(input) = file_input_ref.get() {
            let input_element = input.unchecked_ref::<web_sys::HtmlInputElement>();

            if let Some(files) = input_element.files() {
                if let Some(file) = files.get(0) {
                    let file_name = file.name();

                    let allowed_extensions = [".pt", ".onnx", ".engine", ".plan"];
                    let has_valid_ext = allowed_extensions
                        .iter()
                        .any(|ext| file_name.ends_with(ext));

                    if !has_valid_ext {
                        set_error_msg.set(td_string!(
                            locale,
                            models::invalid_file_type_allowed,
                            exts = allowed_extensions.join(", ")
                        ));
                        input_element.set_value("");
                        return;
                    }

                    set_active_job_id.set(Some("uploading".to_string()));
                    set_overlay_message.set(td_string!(
                        locale,
                        models::uploading_file,
                        name = file_name.clone()
                    ));
                    set_overlay_progress.set(0);
                    // The upload declares the device's task, verified at
                    // activation; unknown → the backend uses the device's own.
                    let task = application.state.get_untracked().task().map(|t| t.id());

                    spawn_local(async move {
                        match api::upload_model_file(file, task).await {
                            Ok(resp) if resp.status == "converting" => {
                                if let Some(job_id) = resp.job_id.clone() {
                                    // The event stream usually adopts the job
                                    // before this response lands; a second poll
                                    // on the same job would be pure noise.
                                    if active_job_id.get_untracked().as_deref()
                                        == Some(job_id.as_str())
                                    {
                                        return;
                                    }
                                    set_active_job_id.set(Some(job_id.clone()));

                                    let initial_elapsed_secs = api::get_conversion_status(&job_id)
                                        .await
                                        .ok()
                                        .and_then(|s| {
                                            set_overlay_message.set(overlay_message(
                                                &s.message,
                                                &s.original_filename,
                                                locale,
                                            ));
                                            s.elapsed_secs
                                        })
                                        .unwrap_or(0.0);

                                    poll_conversion_job(
                                        ConversionPollConfig {
                                            job_id,
                                            initial_elapsed_secs,
                                            original_filename: file_name,
                                            timeout_secs: 600.0,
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
                                } else {
                                    set_active_job_id.set(None);
                                    set_error_msg.set(
                                        td_string!(locale, models::upload_no_job_id).to_string(),
                                    );
                                }
                            }
                            Ok(_) => {
                                set_active_job_id.set(None);
                                set_success_msg.set(td_string!(
                                    locale,
                                    models::model_uploaded,
                                    name = file_name
                                ));
                                load_models(set_models, set_error_msg, locale).await;
                                set_model_refresh.update(|n| *n = n.wrapping_add(1));
                            }
                            Err(e) => {
                                set_active_job_id.set(None);
                                set_error_msg.set(td_string!(
                                    locale,
                                    models::failed_to_upload_model,
                                    err = e
                                ));
                            }
                        }
                    });

                    input_element.set_value("");
                }
            }
        }
    };

    enum ModelOp {
        Select,
        Delete,
    }

    let handle_model = move |op: ModelOp, model_name: String| {
        let locale = i18n.get_locale_untracked();
        spawn_local(async move {
            let result: Result<(ModelOp, String), String> = match op {
                ModelOp::Select => api::select_model(&model_name)
                    .await
                    .map(|_| {
                        (
                            ModelOp::Select,
                            td_string!(locale, models::model_selected, name = model_name.clone()),
                        )
                    })
                    .map_err(|e| td_string!(locale, models::failed_to_select_model, err = e)),
                ModelOp::Delete => api::delete_model(&model_name)
                    .await
                    .map(|_| {
                        (
                            ModelOp::Delete,
                            td_string!(locale, models::model_deleted, name = model_name.clone()),
                        )
                    })
                    .map_err(|e| td_string!(locale, models::failed_to_delete_model, err = e)),
            };
            match result {
                Ok((completed_op, msg)) => {
                    set_success_msg.set(msg);
                    load_models(set_models, set_error_msg, locale).await;
                    if matches!(completed_op, ModelOp::Select) {
                        set_model_refresh.update(|n| *n = n.wrapping_add(1));
                    }
                }
                Err(e) => set_error_msg.set(e),
            }
        });
    };

    let select_model_handler =
        Callback::new(move |model_name: String| handle_model(ModelOp::Select, model_name));
    let delete_model_handler =
        Callback::new(move |model_name: String| handle_model(ModelOp::Delete, model_name));

    let confirm_delete = Callback::new(move |_| {
        let model_name = selected_model_for_delete.get();
        if !model_name.is_empty() {
            delete_model_handler.run(model_name);
        }
        set_context_menu_visible.set(false);
    });

    let privileged = crate::components::access::privileged();

    view! {
        <div
            // Never shrink: the list caps its own height (max-h + scroll), so
            // this block only needs its content's height. As `flex-1 min-h-0`
            // it absorbed the panel's leftover space instead, and once the
            // sections above filled the card — the face settings were what
            // tipped it over — that leftover was zero and the models vanished.
            class="shrink-0 flex flex-col"
            on:click=move |_| {
                if context_menu_visible.get() {
                    set_context_menu_visible.set(false);
                }
            }
        >
            <input
                type="file"
                accept=".pt,.onnx,.engine,.plan"
                disabled=!privileged
                node_ref=file_input_ref
                on:change=on_file_change
                style="display: none;"
            />

            <ModelSectionHeader active_model=active_model on_download=download_model on_upload=upload_model />

            <ModelList
                models=models
                on_select=select_model_handler
                set_context_menu_x=set_context_menu_x
                set_context_menu_y=set_context_menu_y
                set_selected_model_for_delete=set_selected_model_for_delete
                set_context_menu_visible=set_context_menu_visible
                set_error_msg=set_error_msg
            />

            <ModelContextMenu
                visible=context_menu_visible
                x=context_menu_x
                y=context_menu_y
                on_confirm_delete=confirm_delete
            />
        </div>
    }
}
