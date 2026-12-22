// SPDX-FileCopyrightText: 2026 Conecsa
//
// SPDX-License-Identifier: AGPL-3.0-only

//! AI-assisted labeling actions: the assistant selector (SAM3 prompts or an
//! existing device engine), Suggest / Detect, and accepting suggestions into
//! the open image's labels.

use leptos::prelude::*;
use leptos::task::spawn_local;

use crate::api::{self, LabelPolygon};
use crate::i18n::*;
use crate::models::Task;

use super::actions::{
    self,
    clear_labels, queue_labels, redo_labels, step_image, undo_labels,
};
use super::label_queue::{LabelOp, LabelWrite};
use super::logic::{self, ClassSlot, ImageStep, SamTarget};
use super::state::{AiState, Assistant, EditorState, I18n};

// ── shared async steps ────────────────────────────────────────────────────────

/// Whether `image_id` is still the open image (false once the editor is gone):
/// the gallery stays interactive while a suggestion request is in flight.
fn is_open(st: EditorState, image_id: &str) -> bool {
    st.images.selected.try_get_untracked().flatten().as_deref() == Some(image_id)
}

/// Re-read both assistant statuses (the gateway unloads one when the other
/// loads, so both can change on any load).
pub(super) async fn refresh_assistants(ai: AiState) {
    if let Ok(s) = api::get_sam_status().await {
        let _ = ai.sam_status.try_set(Some(s));
    }
    if let Ok(s) = api::get_label_model_status().await {
        let _ = ai.model_status.try_set(Some(s));
    }
}

/// Tail of every load/unload: refresh both statuses and release `busy`.
async fn finish_assistant_switch(ai: AiState) {
    refresh_assistants(ai).await;
    let _ = ai.busy.try_set(false);
}

/// Resolve `name` against `class_list`, creating the class when missing (the
/// list and the state are updated from the backend's reply). On failure the
/// `failed_create_class` toast is shown and the caller must abort.
async fn ensure_class(
    st: EditorState,
    locale: Locale,
    ds: &str,
    class_list: &mut Vec<String>,
    name: &str,
) -> Result<ClassSlot, ()> {
    if let Some(idx) = logic::resolve_class(class_list, name) {
        return Ok(ClassSlot::Existing(idx));
    }
    match api::add_training_class(ds, name).await {
        Ok(r) => {
            actions::sync_classes(st, r);
            *class_list = st.classes.list.try_get_untracked().unwrap_or_default();
            Ok(ClassSlot::Created(
                logic::resolve_class(class_list, name)
                    .unwrap_or(class_list.len().saturating_sub(1)),
            ))
        }
        Err(e) => {
            st.notices.error(td_string!(
                locale,
                training::failed_create_class,
                name = name.to_string(),
                err = e
            ));
            Err(())
        }
    }
}

// ── assistant selector ────────────────────────────────────────────────────────

pub(super) fn assistant_change(st: EditorState, i18n: I18n) -> Callback<Assistant> {
    Callback::new(move |next: Assistant| {
        let ai = st.ai;
        if ai.busy.get_untracked() {
            return;
        }
        ai.clear_suggestions();
        let prev = ai.assistant.get_untracked();
        ai.assistant.set(next.clone());
        let locale = i18n.get_locale_untracked();
        match next {
            Assistant::Off => {
                // Free the private TensorRT worker right away; SAM keeps its
                // idle-unload timer (a re-toggle would otherwise pay the
                // ~1 min cold load again).
                if matches!(prev, Assistant::Model(_)) {
                    ai.busy.set(true);
                    spawn_local(async move {
                        if let Err(e) = api::unload_label_model().await {
                            leptos::logging::warn!("label-model unload failed: {e}");
                        }
                        finish_assistant_switch(ai).await;
                    });
                }
            }
            Assistant::Sam => {
                // Lazily load on first use.
                let loaded = ai
                    .sam_status
                    .get_untracked()
                    .map(|s| s.loaded)
                    .unwrap_or(false);
                if loaded {
                    return;
                }
                ai.busy.set(true);
                spawn_local(async move {
                    match api::load_sam().await {
                        Ok(_) => st
                            .notices
                            .success(td_string!(locale, training::sam_model_loaded).to_string()),
                        Err(e) => {
                            st.notices.error(td_string!(
                                locale,
                                training::failed_load_sam,
                                err = e
                            ));
                            let _ = ai.assistant.try_set(Assistant::Off);
                        }
                    }
                    finish_assistant_switch(ai).await;
                });
            }
            Assistant::Model(name) => {
                ai.busy.set(true);
                spawn_local(async move {
                    let stem = api::model_stem(&name).to_string();
                    match api::load_label_model(&name).await {
                        Ok(_) => st.notices.success(td_string!(
                            locale,
                            training::model_loaded,
                            name = stem
                        )),
                        Err(e) => {
                            st.notices.error(td_string!(
                                locale,
                                training::failed_load_model,
                                name = stem,
                                err = e
                            ));
                            let _ = ai.assistant.try_set(Assistant::Off);
                        }
                    }
                    finish_assistant_switch(ai).await;
                });
            }
        }
    })
}

// ── suggestions ───────────────────────────────────────────────────────────────

pub(super) fn sam_suggest(st: EditorState, i18n: I18n) -> Callback<()> {
    Callback::new(move |_: ()| {
        let ai = st.ai;
        let Some(id) = st.images.selected.get_untracked() else {
            st.notices
                .error(t_string!(i18n, training::select_image_first).to_string());
            return;
        };
        let text = ai.sam_text.get_untracked();
        let points = ai.sam_points.get_untracked();
        if text.trim().is_empty() && points.is_empty() {
            st.notices
                .error(t_string!(i18n, training::sam_prompt_needed).to_string());
            return;
        }
        if ai.busy.get_untracked() {
            return;
        }
        let threshold = ai.threshold.get_untracked();
        ai.busy.set(true);
        let locale = i18n.get_locale_untracked();
        spawn_local(async move {
            let ds = st.dataset_id.get_value();
            match api::sam_segment(&ds, &id, text.trim(), &points, threshold).await {
                // Another image was opened meanwhile: these are not its objects.
                Ok(_) if !is_open(st, &id) => {}
                Ok(r) if r.boxes.is_empty() => {
                    st.notices
                        .success(td_string!(locale, training::sam_no_objects).to_string());
                    let _ = ai.suggestions.try_set(Vec::new());
                }
                Ok(r) => {
                    let _ = ai.suggestion_polygons.try_set(r.polygons);
                    let _ = ai.suggestions.try_set(r.boxes);
                    let _ = ai.suggested_for.try_set(Some(id.clone()));
                }
                Err(e) => {
                    st.notices
                        .error(td_string!(locale, training::segmentation_failed, err = e))
                }
            }
            // SAM suggestions carry no class of their own.
            let _ = ai.suggestion_names.try_set(Vec::new());
            if let Ok(s) = api::get_sam_status().await {
                let _ = ai.sam_status.try_set(Some(s));
            }
            let _ = ai.busy.try_set(false);
        });
    })
}

pub(super) fn model_detect(st: EditorState, i18n: I18n) -> Callback<()> {
    Callback::new(move |_: ()| {
        let ai = st.ai;
        let Some(id) = st.images.selected.get_untracked() else {
            st.notices
                .error(t_string!(i18n, training::select_image_first).to_string());
            return;
        };
        let Assistant::Model(name) = ai.assistant.get_untracked() else {
            return;
        };
        if ai.busy.get_untracked() {
            return;
        }
        let threshold = ai.threshold.get_untracked();
        // Reload silently when the backend no longer reports this engine as
        // loaded (a runtime release unloads it).
        let needs_load = logic::model_needs_load(ai.model_status.get_untracked().as_ref(), &name);
        ai.busy.set(true);
        let locale = i18n.get_locale_untracked();
        spawn_local(async move {
            let ds = st.dataset_id.get_value();
            if needs_load && let Err(e) = api::load_label_model(&name).await {
                st.notices.error(td_string!(
                    locale,
                    training::failed_load_model,
                    name = api::model_stem(&name).to_string(),
                    err = e
                ));
                // No engine behind the selector: snap back to Off rather
                // than leaving a "Model" assistant that cannot detect.
                let _ = ai.assistant.try_set(Assistant::Off);
                finish_assistant_switch(ai).await;
                return;
            }
            match api::label_detect(&ds, &id, threshold).await {
                // Another image was opened meanwhile: drop the stale result.
                Ok(_) if !is_open(st, &id) => {}
                // A classification engine suggests the image's class.
                Ok(r) if st.task == Task::Classify => {
                    if r.image_class.is_none() {
                        st.notices
                            .success(td_string!(locale, training::model_no_class).to_string());
                    }
                    let _ = ai.class_suggestion.try_set(r.image_class);
                    let _ = ai.suggested_for.try_set(Some(id.clone()));
                }
                Ok(r) if r.boxes.is_empty() => {
                    st.notices
                        .success(td_string!(locale, training::model_no_objects).to_string());
                    let _ = ai.suggestions.try_set(Vec::new());
                    let _ = ai.suggestion_names.try_set(Vec::new());
                }
                Ok(r) => {
                    let _ = ai.suggestion_polygons.try_set(r.polygons);
                    let _ = ai.suggestions.try_set(r.boxes);
                    let _ = ai.suggestion_names.try_set(r.class_names);
                    let _ = ai.suggested_for.try_set(Some(id.clone()));
                }
                Err(e) => st
                    .notices
                    .error(td_string!(locale, training::detection_failed, err = e)),
            }
            if let Ok(s) = api::get_label_model_status().await {
                let _ = ai.model_status.try_set(Some(s));
            }
            let _ = ai.busy.try_set(false);
        });
    })
}

/// Accept the pending suggestions into the open image's boxes and save.
pub(super) fn accept(st: EditorState, i18n: I18n) -> Callback<()> {
    Callback::new(move |_: ()| {
        let ai = st.ai;
        let pending = ai.suggestions.get_untracked();
        if pending.is_empty() {
            return;
        }
        // Each suggestion's mask rings (segmentation), parallel to `pending`.
        let pending_rings = ai.suggestion_polygons.get_untracked();
        // The image the suggestions were computed for (set together with them).
        let Some(image_id) = ai.suggested_for.get_untracked() else {
            return;
        };
        let names = ai.suggestion_names.get_untracked();
        let from_model = matches!(ai.assistant.get_untracked(), Assistant::Model(_));
        // SAM: the text prompt IS the class label — accepting "bottle"
        // suggestions tags them as class "bottle" (creating it if needed),
        // NOT the manually-selected active class. Point-only suggestions (no
        // prompt) fall back to the active class.
        let prompt = ai.sam_text.get_untracked().trim().to_string();
        let active = st.classes.active.get_untracked();
        let locale = i18n.get_locale_untracked();
        let epoch = st.label_queue.epoch();
        spawn_local(async move {
            let ds = st.dataset_id.get_value();
            let mut class_list = st.classes.list.try_get_untracked().unwrap_or_default();
            let mut tagged = Vec::with_capacity(pending.len());
            if from_model {
                // Model suggestions carry the model's class names: resolve
                // each against the dataset, creating the missing ones.
                for (i, mut b) in pending.into_iter().enumerate() {
                    let Some(name) = logic::model_suggestion_name(&names, i) else {
                        continue;
                    };
                    let Ok(slot) = ensure_class(st, locale, &ds, &mut class_list, &name).await
                    else {
                        return;
                    };
                    b.class_id = slot.index() as u32;
                    tagged.push((b, i));
                }
            } else {
                let class_id = match logic::sam_accept_target(&prompt, &class_list, active) {
                    SamTarget::Existing(idx) | SamTarget::Active(idx) => idx as u32,
                    SamTarget::Create => {
                        let Ok(slot) =
                            ensure_class(st, locale, &ds, &mut class_list, &prompt).await
                        else {
                            return;
                        };
                        // A class created from the prompt becomes the active one.
                        if let ClassSlot::Created(idx) = slot {
                            let _ = st.classes.active.try_set(idx);
                        }
                        slot.index() as u32
                    }
                    SamTarget::NoClasses => {
                        st.notices.error(
                            td_string!(locale, training::create_class_before_accepting).to_string(),
                        );
                        return;
                    }
                };
                tagged.extend(pending.into_iter().enumerate().map(|(i, mut b)| {
                    b.class_id = class_id;
                    (b, i)
                }));
            }

            // Another image was opened while a class was created (or this
            // one's labels are not in yet): the editor does not hold this
            // image's labels, and the switch dropped these suggestions.
            // Or a class removal came in: the ids tagged so far may name others.
            if !st.images.holds_labels_of(&image_id) || st.label_queue.epoch() != epoch {
                return;
            }
            if st.task == Task::Segment {
                // Each accepted object becomes its mask's rings (or its box
                // promoted to a rectangle), one new instance per object.
                let mut polygons = st.images.polygons.try_get_untracked().unwrap_or_default();
                let first = logic::next_instance(&polygons);
                for (instance, (b, i)) in (first..).zip(&tagged) {
                    for ring in logic::suggestion_rings(b, pending_rings.get(*i)) {
                        polygons.push(LabelPolygon {
                            class_id: b.class_id,
                            instance,
                            points: ring,
                        });
                    }
                }
                let _ = st.images.polygons.try_set(polygons.clone());
                ai.clear_suggestions();
                st.images.record_history();
                let save = LabelWrite {
                    image_id,
                    boxes: st.images.boxes.try_get_untracked().unwrap_or_default(),
                    polygons,
                    image_class: st.images.image_class.try_get_untracked().flatten(),
                    notify: false,
                    epoch: st.label_queue.epoch(),
                };
                queue_labels(st, locale, LabelOp::Write(save));
                return;
            }
            let mut bs = st.images.boxes.try_get_untracked().unwrap_or_default();
            bs.extend(tagged.into_iter().map(|(b, _)| b));
            let _ = st.images.boxes.try_set(bs.clone());
            ai.clear_suggestions();
            st.images.record_history();
            let save = LabelWrite {
                image_id,
                boxes: bs,
                polygons: st.images.polygons.try_get_untracked().unwrap_or_default(),
                image_class: st.images.image_class.try_get_untracked().flatten(),
                notify: false,
                epoch: st.label_queue.epoch(),
            };
            queue_labels(st, locale, LabelOp::Write(save));
        });
    })
}

/// Classification: accept the model's suggested class for the image it was
/// computed for. The model's class name is resolved against the dataset
/// (created when missing), then picked like a click on that class — or, when
/// another image was opened while the class was created, written to the
/// suggestion's own image without touching the open one.
pub(super) fn accept_class(
    st: EditorState,
    i18n: I18n,
    pick_class: Callback<Option<u32>>,
) -> Callback<()> {
    Callback::new(move |_: ()| {
        let Some(suggestion) = st.ai.class_suggestion.get_untracked() else {
            return;
        };
        let Some(image_id) = st.ai.suggested_for.get_untracked() else {
            return;
        };
        let locale = i18n.get_locale_untracked();
        spawn_local(async move {
            let ds = st.dataset_id.get_value();
            let mut class_list = st.classes.list.try_get_untracked().unwrap_or_default();
            let name = suggestion.class_name.trim().to_string();
            let Ok(slot) = ensure_class(st, locale, &ds, &mut class_list, &name).await else {
                return;
            };
            let class_id = slot.index() as u32;
            if is_open(st, &image_id) {
                pick_class.run(Some(class_id));
                return;
            }
            // Another image is open: queue the class for this one (behind any
            // save of it still pending).
            let save = LabelWrite {
                image_id,
                boxes: Vec::new(),
                polygons: Vec::new(),
                image_class: Some(class_id),
                notify: false,
                epoch: st.label_queue.epoch(),
            };
            queue_labels(st, locale, LabelOp::Write(save));
        });
    })
}

pub(super) fn clear(st: EditorState) -> Callback<()> {
    Callback::new(move |_: ()| st.ai.clear_suggestions())
}

/// Surfaced by the editor when the user tries to draw a box with no class.
pub(super) fn need_class(st: EditorState, i18n: I18n) -> Callback<()> {
    Callback::new(move |_: ()| {
        st.notices
            .error(t_string!(i18n, training::create_class_before_drawing).to_string());
    })
}

/// Surfaced by the editor when a drawn or edited ring crosses itself.
pub(super) fn refused(st: EditorState, i18n: I18n) -> Callback<()> {
    Callback::new(move |_: ()| {
        st.notices
            .error(t_string!(i18n, training::polygon_self_intersects).to_string());
    })
}

// ── label editor bundle ───────────────────────────────────────────────────────

/// The label editor's callbacks (toolbar, assistant panels and canvas).
#[derive(Clone, Copy)]
pub(crate) struct LabelActions {
    pub(crate) on_assistant_change: Callback<Assistant>,
    pub(crate) on_sam_suggest: Callback<()>,
    pub(crate) on_model_detect: Callback<()>,
    pub(crate) on_accept: Callback<()>,
    pub(crate) on_clear: Callback<()>,
    /// Persist the current boxes (true = show a toast).
    pub(crate) on_save: Callback<bool>,
    /// Fired when the user tries to draw a box with no class selected.
    pub(crate) on_need_class: Callback<()>,
    /// Fired when a drawn or edited polygon ring crosses itself.
    pub(crate) on_refused: Callback<()>,
    /// Step the open image's labels back / forward through the edit history.
    pub(crate) on_undo: Callback<()>,
    pub(crate) on_redo: Callback<()>,
    /// Remove every label of the open image (one undoable edit).
    pub(crate) on_clear_labels: Callback<()>,
    /// Open another image of the gallery (arrow keys, Home / End, PageUp /
    /// PageDown) through the gallery's own select callback.
    pub(crate) on_step_image: Callback<ImageStep>,
}

impl LabelActions {
    pub(super) fn new(
        st: EditorState,
        i18n: I18n,
        on_save: Callback<bool>,
        on_select: Callback<String>,
    ) -> Self {
        Self {
            on_assistant_change: assistant_change(st, i18n),
            on_sam_suggest: sam_suggest(st, i18n),
            on_model_detect: model_detect(st, i18n),
            on_accept: accept(st, i18n),
            on_clear: clear(st),
            on_save,
            on_need_class: need_class(st, i18n),
            on_refused: refused(st, i18n),
            on_undo: undo_labels(st, i18n),
            on_redo: redo_labels(st, i18n),
            on_clear_labels: clear_labels(st, on_save),
            on_step_image: step_image(st, on_select),
        }
    }
}
