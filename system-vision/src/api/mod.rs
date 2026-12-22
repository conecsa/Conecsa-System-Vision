// SPDX-FileCopyrightText: 2026 Conecsa
//
// SPDX-License-Identifier: AGPL-3.0-only

//! Backend access layer (HTTP/SSE).

pub fn parse_classes_text(text: &str) -> Vec<String> {
    text.lines()
        .map(|line| line.trim().to_string())
        .filter(|line| !line.is_empty())
        .collect()
}

// ── service module ────────────────────────────────────────────────────────────

pub mod wasm32;

// ── re-exports ────────────────────────────────────────────────────────────────

pub use wasm32::http::fetch_api;

pub use wasm32::services::application::{get_application, set_application};

pub use wasm32::services::detection::{
    get_snapshot, set_face_settings, set_overlay_threshold, set_segment_max_instances,
    set_threshold, start_detection, stop_detection, FaceSettings,
};

pub use wasm32::services::model::{
    delete_model, get_conversion_status, list_active_conversions, list_training_models,
    list_training_models_for, model_download_url, model_stem, select_model,
    upload_model_dialog, upload_model_file,
    ActiveConversionsResponse, ConversionStatusResponse, TrainingModelLists,
    UploadModelResponse,
};

pub use wasm32::services::classes::{
    clear_classes, get_classes, upload_classes, upload_classes_dialog, upload_classes_file,
};

pub use wasm32::services::camera::{
    camera_source_body, get_camera_devices, ip_cameras_body, update_camera_config,
    update_camera_source, update_ip_cameras, update_stereo_config, CameraDevice,
    CameraDevicesResponse, CameraHealth, IpCamera, IpCameraUpdate, IP_CAMERAS_MAX_DEFAULT,
    SOURCE_IP, SOURCE_LOCAL, SOURCE_NETWORK,
};

pub use wasm32::services::detection_areas::{
    create_detection_area, delete_detection_area, discard_detection_area, edit_detection_area,
    list_detection_areas, save_detection_area, send_area_command, set_area_shape, DetectionArea,
    DetectionAreasResponse,
};

pub use wasm32::services::system::get_system_metrics;

pub use wasm32::services::network::{
    connect_wifi, forget_wifi, get_network_config, scan_wifi, set_network_config, InterfaceConfig,
    NetworkConfig, NetworkSetResponse, WifiConnectResponse, WifiNetwork, WifiScanResponse,
    WifiStatus,
    get_ap_status, start_ap, stop_ap, ApStation, ApStatus,
};

pub use wasm32::services::gpio::{
    get_gpio_status, set_gpio_trigger, GpioStatus, GpioTriggerResponse,
};

pub use wasm32::services::power::{system_power, SystemPowerResponse};

pub use wasm32::services::event_stream::{subscribe_app_events, AppEvent, AppEventStreamHandle};

pub use wasm32::services::training::{
    add_training_class, cancel_training, capture_training_image, create_dataset, delete_dataset,
    delete_training_image, finish_training, get_label_model_status, get_sam_status,
    get_training_classes, get_training_dataset, get_training_labels, get_training_status,
    label_detect, list_datasets, list_training_images, load_label_model, load_sam,
    remove_training_class, rename_dataset, rename_training_class, replicate_training_image,
    sam_segment, set_dataset_cover, set_training_image_class, set_training_labels,
    set_training_polygons, start_training, training_dataset_export_url, training_enter,
    training_exit, training_heartbeat, training_image_url, training_preview_url,
    unload_label_model, upload_dataset_zip, upload_training_image, DatasetSummary, EpochMetrics,
    LabelBox,
    LabelClassSuggestion, LabelDetectResponse, LabelModelStatusResponse, LabelPolygon,
    ClassesResponse, LabelsResponse, SamStatusResponse, TrainingDatasetInfo, TrainingImageInfo, TrainingJobStatus,
};

#[cfg(test)]
mod tests;
