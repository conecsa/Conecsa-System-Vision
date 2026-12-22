// SPDX-FileCopyrightText: 2026 Conecsa
//
// SPDX-License-Identifier: AGPL-3.0-only

use crate::app::{format_size, ModelInfo};
use crate::i18n::*;
use crate::models::{GeometryMismatch, ModelScore};
use leptos::prelude::*;

use wasm_bindgen::JsCast;

#[component]
pub(super) fn ModelRow(
    model: ModelInfo,
    on_select: Callback<String>,
    set_context_menu_x: WriteSignal<i32>,
    set_context_menu_y: WriteSignal<i32>,
    set_selected_model_for_delete: WriteSignal<String>,
    set_context_menu_visible: WriteSignal<bool>,
    set_error_msg: WriteSignal<String>,
) -> impl IntoView {
    let i18n = use_i18n();
    // Role gating: selecting and deleting models are admin-only, as the gateway
    // enforces (`POST /api/v1/model/select` answers 403 for the user role).
    let privileged = crate::components::access::privileged();
    let model_name_for_context = model.name.clone();
    let model_name_for_select = model.name.clone();
    let is_active = model.is_active;
    // A package under construction (or left by an interrupted build) is not
    // a model to select: the device refuses it, so offer nothing but delete.
    let building = model.is_enrollment_package();
    // The validation score recorded at conversion, hidden when there is none.
    let score = model.score().map(|(kind, pct)| {
        let label = match kind {
            ModelScore::Map50_95 => t!(i18n, models::score_map50_95).into_any(),
            ModelScore::AccuracyTop1 => t!(i18n, models::score_accuracy_top1).into_any(),
        };
        view! { " · " {label} {format!(" {pct:.1}%")} }
    });
    // Written out rather than in a tooltip, which a touch screen never shows.
    let geometry_warning = model.geometry_warning().map(|mismatch| {
        let text = match mismatch {
            GeometryMismatch::FramesOnGrid => t!(i18n, models::geometry_frames_on_grid).into_any(),
            GeometryMismatch::TilesOnWholeFrame => {
                t!(i18n, models::geometry_tiles_on_whole_frame).into_any()
            }
            GeometryMismatch::TileSize => t!(i18n, models::geometry_tile_size).into_any(),
        };
        view! { <span class="ui-help ui-help-warning">{text}</span> }
    });

    view! {
        <div
            class={if model.is_active {
                "ui-row ui-row-clickable ui-row-selected px-4 py-3.5"
            } else {
                "ui-row ui-row-clickable px-4 py-3.5"
            }}
            on:contextmenu=move |ev| {
                ev.prevent_default();
                if !privileged {
                    return;
                }
                if !is_active {
                    if let Some(mouse_event) = ev.dyn_ref::<web_sys::MouseEvent>() {
                        set_context_menu_x.set(mouse_event.client_x());
                        set_context_menu_y.set(mouse_event.client_y());
                        set_selected_model_for_delete.set(model_name_for_context.clone());
                        set_context_menu_visible.set(true);
                    }
                } else {
                    let locale = i18n.get_locale_untracked();
                    set_error_msg.set(
                        td_string!(locale, models::cannot_delete_active_model).to_string(),
                    );
                }
            }
        >
            <div class="flex flex-col gap-1 min-w-0">
                <span class="ui-value text-sm">{model.name.clone()}</span>
                <span class="ui-help">{format_size(model.size)}{score}</span>
                {geometry_warning}
            </div>
            {if model.is_active {
                view! {
                    <span class="ui-badge ui-badge-primary">
                        {t!(i18n, models::active)}
                    </span>
                }.into_any()
            } else if building {
                view! {
                    <span class="ui-badge">
                        {t!(i18n, models::building_gallery)}
                    </span>
                }.into_any()
            } else {
                view! {
                    <button
                        class="ui-button ui-button-primary ui-button-xs disabled:opacity-50 disabled:cursor-not-allowed"
                        disabled=!privileged
                        title=move || {
                            if privileged {
                                ""
                            } else {
                                t_string!(i18n, common::restricted_to_admins)
                            }
                        }
                        on:click=move |_| {
                            on_select.run(model_name_for_select.clone());
                        }
                    >
                        {t!(i18n, models::select)}
                    </button>
                }.into_any()
            }}
        </div>
    }
}
