# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Model controller: listing, upload (with conversion tracking), selection,
deletion and download."""
import json
import logging
import os
import re

import grpc
from flask import Response, request

from ..gpu import TRAINING_JOB_HEADER, GpuBusy, Purpose, busy_response, gpu_session
from ..grpc_clients import clients, inf
from ..helpers import (
    _grpc_error,
    _hub_verified,
    _json,
    _json_error,
    _json_success,
    _publish_event,
    _publish_if_success,
    _response_json,
    _status_from_message,
)
from . import api_bp

logger = logging.getLogger(__name__)


def _model_dict(m) -> dict:
    """Serialize a ModelInfo message (a producer without tasks means ``detect``).

    ``map50_95`` / ``accuracy_top1`` are ``None`` when the model records no score,
    ``geometry_mismatch`` when its training geometry matches the device's tiling
    (or is unknown).
    """
    return {"name": m.name, "size": m.size, "modified": m.modified, "is_active": m.is_active,
            "has_weights": m.has_weights, "task": m.task or "detect",
            "map50_95": round(m.map50_95, 4) if m.HasField("map50_95") else None,
            "accuracy_top1": (round(m.accuracy_top1, 4) if m.HasField("accuracy_top1")
                              else None),
            "geometry_mismatch": m.geometry_mismatch or None}


@api_bp.route('/api/v1/models', methods=['GET'])
def list_models():
    """GET /api/v1/models — gateway relay.

    ``?task=<task>`` keeps only the models of that task (the device UI lists
    only the models its application can run); without it every model is
    listed, as the hub, recipes and the training-service expect.
    """
    try:
        ml = clients.model.ListModels(inf.Empty())
    except grpc.RpcError as exc:
        return _grpc_error(exc)
    models = [_model_dict(m) for m in ml.models]
    task = (request.args.get("task") or "").strip()
    if task:
        models = [m for m in models if m["task"] == task]
    return _json({"models": models})


# Training geometry a client may declare on upload (see ModelUploadMeta in
# proto/inference.proto); anything else is treated as "unknown".
#: Uploads the inference-service activates as they land (``model_paths.ENGINE_FILE_EXTENSIONS``).
_ENGINE_EXTENSIONS = (".engine", ".plan")
_TRAIN_GEOMETRY_RE = re.compile(r"^(frames|tiles:(auto|[1-9]\d*))$")


def _train_geometry_from_form(value) -> str:
    """The declared training geometry, or ``""`` when absent or malformed."""
    text = (value or "").strip().lower()
    return text if _TRAIN_GEOMETRY_RE.match(text) else ""


def _task_from_form(value) -> str:
    """The task declared for an upload, normalized; ``""`` = the device's task.

    Validation is the inference-service's (it knows the supported tasks).
    """
    return (value or "").strip().lower()[:32]


def _upload_stream(filename, imgsz, file_stream, train_geometry="", task=""):
    """Yield ModelChunk messages (metadata first, then file chunks) for the upload RPC."""
    yield inf.ModelChunk(meta=inf.ModelUploadMeta(filename=filename, imgsz=imgsz,
                                                  train_geometry=train_geometry, task=task))
    while True:
        chunk = file_stream.read(1 << 20)
        if not chunk:
            break
        yield inf.ModelChunk(chunk=chunk)


@api_bp.route('/api/v1/model', methods=['POST'])
def upload_model():
    """POST /api/v1/model — gateway relay."""
    if "file" not in request.files:
        return _json_error("No file provided")
    file = request.files["file"]
    try:
        # 0 = no size: the inference-service exports a .pt at the size it was
        # trained at, else at the task's default once it has resolved the
        # upload's task (224 for classification, 640 otherwise).
        imgsz = max(0, int(request.form.get("imgsz") or 0))
    except (TypeError, ValueError):
        imgsz = 0
    train_geometry = _train_geometry_from_form(request.form.get("train_geometry"))
    task = _task_from_form(request.form.get("task"))
    try:
        # A prebuilt engine is activated on arrival (like a select); anything
        # else is converted, which only a training job refuses — except that
        # job's own result upload, which the training-service names with the
        # job's id (never honoured on a hub-relayed request). Training's
        # labeling assistants go first.
        # The GPU lock is held through the upload, so a queued conversion or
        # an activated engine cannot slip between another route's checks and
        # its operation.
        if os.path.splitext(file.filename or "")[1].lower() in _ENGINE_EXTENSIONS:
            session = gpu_session(Purpose.ENGINE_UPLOAD)
        else:
            upload_job = None if _hub_verified() else request.headers.get(TRAINING_JOB_HEADER)
            session = gpu_session(Purpose.CONVERSION, upload_name=file.filename,
                                  upload_job=upload_job)
        with session:
            result = clients.model.UploadModel(
                _upload_stream(file.filename, imgsz, file.stream, train_geometry, task))
    except GpuBusy as exc:
        return busy_response(exc)
    except grpc.RpcError as exc:
        return _grpc_error(exc)
    try:
        body = json.loads(result.json) if result.json else {}
    except ValueError:
        body = {}
    resp = _json(body, result.http_status)
    if resp.status_code < 400:
        status = body.get("status", "")
        if status == "converting":
            _publish_event("conversion_started", ["models", "conversion"], data=body)
        else:
            _publish_event("model_changed",
                           ["models", "status", "classes", "areas", "thresholds", "camera"],
                           data=body)
    return resp


@api_bp.route('/api/v1/model/select', methods=['POST'])
def select_model():
    """POST /api/v1/model/select — gateway relay."""
    data = request.get_json(silent=True)
    if not data or "model_name" not in data:
        return _json_error("Missing model_name parameter")
    model_name = data["model_name"]
    try:
        # Activation loads an engine: refused while a training or a
        # conversion holds the GPU; the labeling assistants go first. A
        # running detection adopts the new model, so it does not block.
        with gpu_session(Purpose.MODEL_SELECT):
            was_running = clients.detection.GetStatus(inf.Empty()).is_running
            r = clients.model.SelectModel(inf.ModelName(name=model_name))
    except GpuBusy as exc:
        return busy_response(exc)
    except grpc.RpcError as exc:
        return _grpc_error(exc)
    if not r.success:
        return _json_error(r.message, _status_from_message(r.message))
    resp = _json_success(message="Model selected and loaded successfully",
                         model=model_name, path=r.message, was_running=was_running)
    return _publish_if_success(
        resp, "model_changed",
        ["status", "models", "classes", "areas", "thresholds", "camera"],
        data=_response_json(resp))


@api_bp.route('/api/v1/model/conversion', methods=['GET'])
def list_active_conversions():
    """GET /api/v1/model/conversion — gateway relay."""
    try:
        cl = clients.model.ListConversions(inf.Empty())
    except grpc.RpcError as exc:
        return _grpc_error(exc)
    return _json({"jobs": [_conversion_dict(j) for j in cl.jobs]})


@api_bp.route('/api/v1/model/conversion/<job_id>', methods=['GET'])
def get_conversion_status(job_id):
    """GET /api/v1/model/conversion/<job_id> — gateway relay."""
    try:
        job = clients.model.GetConversion(inf.ConversionId(job_id=job_id))
    except grpc.RpcError as exc:
        if exc.code() == grpc.StatusCode.NOT_FOUND:
            return _json_error(f"Conversion job '{job_id}' not found", 404)
        return _grpc_error(exc)
    data = _conversion_dict(job)
    if job.status == "done" and job.engine_filename:
        data["auto_select_hint"] = job.engine_filename
    return _json(data)


def _conversion_dict(job) -> dict:
    """Serialize a conversion job to its JSON dict."""
    return {
        "job_id": job.job_id,
        "original_filename": job.original_filename,
        "status": job.status,
        "progress": job.progress,
        "message": job.message,
        "error": job.error,
        "engine_filename": job.engine_filename,
        "started_at": job.started_at,
        # Age from the device's monotonic clock. Clients must use this rather
        # than `now - started_at`: the browser and the device do not share a
        # wall clock, and the hub can step the device's mid-conversion.
        "elapsed_secs": job.elapsed_secs,
    }


@api_bp.route('/api/v1/model/<model_name>', methods=['DELETE'])
def delete_model(model_name):
    """DELETE /api/v1/model/<model_name> — gateway relay."""
    if not model_name:
        return _json_error("Missing model_name parameter")
    try:
        r = clients.model.DeleteModel(inf.ModelName(name=model_name))
    except grpc.RpcError as exc:
        return _grpc_error(exc)
    if not r.success:
        return _json_error(r.message, _status_from_message(r.message))
    resp = _json_success(message=f"Model '{model_name}' deleted successfully")
    return _publish_if_success(resp, "models_changed", ["models"], data={"model": model_name})


@api_bp.route('/api/v1/model/<model_name>/download', methods=['GET'])
def download_model(model_name):
    """GET /api/v1/model/<model_name>/download — gateway relay."""
    return _stream_model_file(clients.model.DownloadModel, model_name,
                              os.path.basename(model_name), f"Model '{model_name}' not found")


@api_bp.route('/api/v1/model/<model_name>/weights', methods=['GET'])
def download_model_weights(model_name):
    """GET /api/v1/model/<model_name>/weights — the model's training checkpoint.

    The .pt the engine was converted from (`has_weights` in the model list);
    the training-service fetches it to fine-tune from the model or to run it
    as a labeling assistant. 404 when the model keeps none.
    """
    stem = os.path.splitext(os.path.basename(model_name))[0]
    return _stream_model_file(clients.model.DownloadModelWeights, model_name,
                              f"{stem}.pt", f"Model '{model_name}' has no training checkpoint")


def _stream_model_file(rpc, model_name, download_name, not_found_message):
    """Relay a server-streaming model-file RPC as an attachment download."""
    stream = rpc(inf.ModelName(name=model_name), timeout=600)
    # Pull the first chunk before answering: a NOT_FOUND raises here, while
    # the HTTP status can still be set (streamed bodies can't change it later).
    try:
        first = next(stream, None)
    except grpc.RpcError as exc:
        if exc.code() == grpc.StatusCode.NOT_FOUND:
            return _json_error(not_found_message, 404)
        return _grpc_error(exc)

    def generate():
        """Yield the model file bytes relayed from the inference-service."""
        try:
            if first is not None:
                yield first.chunk
            for msg in stream:
                yield msg.chunk
        except grpc.RpcError as exc:
            logger.warning("DownloadModel stream aborted: %s", exc)
            return

    # Names are validated basenames server-side; also strip header-unsafe characters defensively.
    safe_name = download_name.replace('"', '').replace('\r', '').replace('\n', '')
    return Response(
        generate(),
        mimetype="application/octet-stream",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_name}"',
            "Cache-Control": "no-store",
        },
    )
