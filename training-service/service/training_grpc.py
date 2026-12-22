# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""gRPC server for the training-service (proto/training.proto, :50071).

Thin servicer over the dataset/capture/SAM/training services; the api-gateway
is the only client and relays REST↔gRPC plus the event stream onto its SSE bus
(same shape as the inference-service's inference_grpc.py).
"""
import json
import logging
import os
import subprocess
import sys
from concurrent import futures
from typing import Optional

import grpc

# Generated *_pb2 / *_pb2_grpc modules do a flat `import training_pb2`, so their
# directory must be importable. In the image the stubs are generated next to
# this file (service/proto, see Dockerfile.training-service). For local dev they
# come from scripts/compile-proto.sh, which writes them to api-gateway/gateway/
# proto — fall back to that when the co-located dir is absent.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROTO_DIR = os.path.join(_HERE, "proto")
if not os.path.isdir(_PROTO_DIR):
    _repo_root = os.path.abspath(os.path.join(_HERE, os.pardir, os.pardir))
    _PROTO_DIR = os.path.join(_repo_root, "api-gateway", "gateway", "proto")
if _PROTO_DIR not in sys.path:
    sys.path.insert(0, _PROTO_DIR)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import training_pb2 as pb  # noqa: E402
import training_pb2_grpc as pb_grpc  # noqa: E402
from conecsa_common.tasks import DEFAULT_TASK, FACE, is_task  # noqa: E402

from .capture_service import (  # noqa: E402
    corners_to_letterbox,
    letterbox_square,
    points_to_letterbox,
)
from .dataset_import import image_dimensions_from_bytes  # noqa: E402
from .dataset_service import (  # noqa: E402
    FACE_EXPORT_REFUSED,
    Box,
    DatasetError,
    LabelKindError,
    NamedBox,
    NamedPolygon,
    Polygon,
    points_to_pairs,
)

logger = logging.getLogger(__name__)

_EVENT_KEEPALIVE_S = 15.0


def _clamp01(v: float) -> float:
    """Clamp a normalized coordinate into 0..1."""
    return min(1.0, max(0.0, float(v)))


def _corners_to_native(x1: float, y1: float, x2: float, y2: float):
    """Normalized corners → normalized YOLO (cx, cy, w, h) on the same image.

    Native-geometry counterpart of ``corners_to_letterbox``: the stored image
    is the uploaded one, so no remapping — just the center/size form.
    """
    x1, y1, x2, y2 = (_clamp01(v) for v in (x1, y1, x2, y2))
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0, _clamp01(x2 - x1), _clamp01(y2 - y1)


def _geometry_dimensions(geometry: dict):
    """Stored image size implied by a dataset ``geometry``, ``(0, 0)`` if unknown.

    Every image of a letterboxed dataset is the recorded square. A native
    dataset stores each upload at its own size, so there is no answer on
    record; ``0`` is the proto's documented "unknown".
    """
    size = int(geometry.get("letterbox", 0))
    return (size, size) if size > 0 else (0, 0)


def _jpeg_dimensions(data: bytes):
    """(width, height) of an encoded image, decoding only the header.

    Falls back to a full decode when the header is unrecognized; returns
    ``None`` when neither works.
    """
    dims = image_dimensions_from_bytes(data)
    if dims is not None:
        return dims
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    return int(w), int(h)


def _image_pb(entry) -> "pb.ImageInfo":
    """Convert a dataset image entry to an ``ImageInfo`` message."""
    info = pb.ImageInfo(
        image_id=entry.image_id,
        created_at=float(entry.created_at),
        labeled=bool(entry.labeled),
        box_count=int(entry.box_count),
        replica=bool(getattr(entry, "replica", False)),
    )
    image_class = getattr(entry, "image_class", None)
    if image_class is not None:
        info.image_class = int(image_class)
    return info


def _job_pb(job) -> "pb.TrainingJob":
    """Convert a training-job object to a ``TrainingJob`` message."""
    return pb.TrainingJob(
        job_id=job.job_id,
        status=job.status,
        progress=int(job.progress),
        epoch=int(job.epoch),
        total_epochs=int(job.total_epochs),
        message=job.message,
        error=job.error,
        model_name=job.model_name,
        conversion_job_id=job.conversion_job_id,
        metrics_json=json.dumps(job.metrics or {}),
        metrics_history_json=json.dumps(getattr(job, "history", None) or []),
        started_at=float(job.started_at),
        dataset_id=job.dataset_id,
        result_weights_id=job.result_weights_id,
        federated=bool(job.federated),
        base_model=getattr(job, "base_model", ""),
        geometry=getattr(job, "geometry", ""),
    )


def _meta_pb(meta: dict) -> "pb.DatasetMeta":
    """Convert a dataset metadata dict to a ``DatasetMeta`` message."""
    return pb.DatasetMeta(
        dataset_id=meta["dataset_id"],
        name=meta["name"],
        created_at=float(meta["created_at"]),
        cover_image_id=meta["cover_image_id"],
        image_count=int(meta["image_count"]),
        labeled_count=int(meta["labeled_count"]),
        class_count=int(meta["class_count"]),
        task=str(meta.get("task") or "detect"),
    )


def _event_pb(ev: dict) -> "pb.Event":
    """Convert an event dict to an ``Event`` message (data carried as JSON)."""
    return pb.Event(
        version=int(ev.get("version", 0)),
        type=str(ev.get("type", "")),
        timestamp=float(ev.get("timestamp", 0.0)),
        source=str(ev.get("source", "")),
        keys=list(ev.get("keys", []) or []),
        data=json.dumps(ev.get("data", {}) or {}),
    )


class TrainingControlServicer(pb_grpc.TrainingControlServicer):
    """`TrainingControl` RPCs — datasets, labeling, SAM3 and the training job.

    Thin adapters over the in-process training/dataset/SAM services; dataset
    images travel as unary bytes (small JPEGs), not over SHM.
    """

    def __init__(self, application):
        self._app = application

    @property
    def _registry(self):
        return self._app.dataset_registry

    def _ds(self, dataset_id: str):
        """Resolve a dataset or raise DatasetError (mapped per-handler)."""
        return self._registry.get(dataset_id)

    # ── dataset registry ──────────────────────────────────────────────────────

    def ListDatasets(self, request, context):
        """RPC: list datasets."""
        return pb.DatasetList(datasets=[_meta_pb(m) for m in self._registry.list()])

    def CreateDataset(self, request, context):
        """RPC: create a dataset labeled for ``request.task`` (empty = detect)."""
        task = request.task or DEFAULT_TASK
        if not is_task(task):
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(f"Unknown dataset task '{task}'")
            return pb.DatasetMeta()
        try:
            return _meta_pb(self._registry.create(request.name, task))
        except DatasetError as exc:
            context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
            context.set_details(str(exc))
            return pb.DatasetMeta()

    def RenameDataset(self, request, context):
        """RPC: rename dataset."""
        try:
            return _meta_pb(self._registry.rename(request.dataset_id, request.name))
        except DatasetError as exc:
            context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
            context.set_details(str(exc))
            return pb.DatasetMeta()

    def DeleteDataset(self, request, context):
        """RPC: delete dataset."""
        try:
            self._ds(request.dataset_id)  # map unknown ids to NOT_FOUND
        except DatasetError as exc:
            context.set_code(grpc.StatusCode.NOT_FOUND)
            context.set_details(str(exc))
            return pb.Result()
        try:
            self._registry.delete(request.dataset_id)
            return pb.Result(success=True, message="Dataset deleted")
        except DatasetError as exc:
            context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
            context.set_details(str(exc))
            return pb.Result()

    def SetDatasetCover(self, request, context):
        """RPC: set dataset cover."""
        try:
            ds = self._ds(request.dataset_id)
        except DatasetError as exc:
            context.set_code(grpc.StatusCode.NOT_FOUND)
            context.set_details(str(exc))
            return pb.Result()

        if ds.frozen:
            context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
            context.set_details("Dataset is locked while a training job is running")
            return pb.Result()

        try:
            ds.set_cover(request.image_id)
        except DatasetError as exc:
            context.set_code(grpc.StatusCode.NOT_FOUND)
            context.set_details(str(exc))
            return pb.Result()

        self._app.event_service.publish(
            "datasets_changed", keys=["datasets"],
            data={"dataset_id": request.dataset_id,
                  "cover_image_id": request.image_id},
        )
        return pb.Result(success=True, message="Cover set")

    def UploadDataset(self, request_iterator, context):
        """RPC: upload dataset."""
        first = next(request_iterator, None)
        if first is None or first.WhichOneof("payload") != "meta":
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details("First upload message must carry the dataset meta")
            return pb.DatasetUploadResult()
        name = first.meta.name
        # The device's task (from the gateway): the archive must be laid out
        # for it and the new dataset records it.
        task = first.meta.task or DEFAULT_TASK
        if not is_task(task):
            return pb.DatasetUploadResult(success=False,
                                          message=f"Unknown dataset task '{task}'")
        budget = self._app.config.MAX_DATASET_UPLOAD_MB * 1024 * 1024
        zip_path = os.path.join(self._app.config.datasets_dir,
                                f".upload-{os.urandom(8).hex()}.zip")
        try:
            total = 0
            with open(zip_path, "wb") as f:
                for msg in request_iterator:
                    if msg.WhichOneof("payload") != "chunk":
                        raise DatasetError("Unexpected non-chunk upload message")
                    total += len(msg.chunk)
                    if total > budget:
                        raise DatasetError(
                            f"Dataset ZIP exceeds the "
                            f"{self._app.config.MAX_DATASET_UPLOAD_MB} MB limit"
                        )
                    f.write(msg.chunk)
            meta = self._registry.import_zip(name, zip_path, task=task)
            return pb.DatasetUploadResult(success=True,
                                          message="Dataset imported",
                                          dataset=_meta_pb(meta))
        except DatasetError as exc:
            # The message is user-facing (shown by the frontend), but keep it
            # in the service log too so failed imports are diagnosable.
            logger.warning("Dataset import '%s' rejected: %s", name, exc)
            return pb.DatasetUploadResult(success=False, message=str(exc))
        finally:
            if os.path.exists(zip_path):
                os.remove(zip_path)

    def ExportDataset(self, request, context):
        """RPC: export dataset (never a face dataset: FAILED_PRECONDITION)."""
        try:
            dataset = self._ds(request.dataset_id)
        except DatasetError as exc:
            context.set_code(grpc.StatusCode.NOT_FOUND)
            context.set_details(str(exc))
            return
        if dataset.task() == FACE:
            # Enrollment photos are biometric data kept on the device; this
            # is the hub's download and device-to-device transfer path.
            context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
            context.set_details(FACE_EXPORT_REFUSED)
            return
        zip_path = os.path.join(self._app.config.datasets_dir,
                                f".export-{os.urandom(8).hex()}.zip")
        try:
            count = dataset.export_zip(zip_path)
            logger.info("Exporting dataset %s: %d images, %d bytes",
                        request.dataset_id, count, os.path.getsize(zip_path))
            with open(zip_path, "rb") as f:
                while True:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        break
                    yield pb.DatasetExportChunk(chunk=chunk)
        finally:
            if os.path.exists(zip_path):
                os.remove(zip_path)

    # ── federated training ────────────────────────────────────────────────────

    def ExportDatasetShard(self, request, context):
        """RPC: export one deterministic IID shard of a dataset."""
        if not (2 <= request.num_shards <= 16) or \
                request.shard_index >= request.num_shards:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details("num_shards must be 2..16 and shard_index < num_shards")
            return
        try:
            dataset = self._ds(request.dataset_id)
        except DatasetError as exc:
            context.set_code(grpc.StatusCode.NOT_FOUND)
            context.set_details(str(exc))
            return
        if dataset.task() == FACE:
            # Enrollment photos are biometric data kept on the device.
            context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
            context.set_details("Face datasets cannot take part in federated training")
            return
        zip_path = os.path.join(self._app.config.datasets_dir,
                                f".export-{os.urandom(8).hex()}.zip")
        try:
            count = dataset.export_zip(
                zip_path, num_shards=int(request.num_shards),
                shard_index=int(request.shard_index), seed=request.seed,
            )
            logger.info("Exporting shard %d/%d of dataset %s: %d images, %d bytes",
                        request.shard_index, request.num_shards,
                        request.dataset_id, count, os.path.getsize(zip_path))
            with open(zip_path, "rb") as f:
                while True:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        break
                    yield pb.DatasetExportChunk(chunk=chunk)
        except DatasetError as exc:
            # No partition gives every shard what its training gate asks for.
            context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
            context.set_details(str(exc))
        finally:
            if os.path.exists(zip_path):
                os.remove(zip_path)

    def CheckDatasetShards(self, request, context):
        """RPC: whether a dataset splits into shards that can each be trained on."""
        if not 2 <= request.num_shards <= 16:
            return pb.Result(success=False, message="num_shards must be 2..16")
        try:
            self._ds(request.dataset_id).check_shards(int(request.num_shards))
            return pb.Result(success=True, message="The dataset can be split")
        except DatasetError as exc:
            return pb.Result(success=False, message=str(exc))

    def UploadWeights(self, request_iterator, context):
        """RPC: upload weights."""
        first = next(request_iterator, None)
        if first is None or first.WhichOneof("payload") != "meta":
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details("First upload message must carry the weights meta")
            return pb.WeightsUploadResult()
        name = first.meta.name
        # The task the checkpoint was trained for ("" = unchecked); a job
        # started from it refuses a dataset of another task.
        task = first.meta.task
        if task and not is_task(task):
            return pb.WeightsUploadResult(success=False,
                                          message=f"Unknown weights task '{task}'")
        if task == FACE:
            return pb.WeightsUploadResult(
                success=False,
                message="Face models have no training checkpoint to federate")

        def _chunks():
            """Chunks."""
            for msg in request_iterator:
                if msg.WhichOneof("payload") != "chunk":
                    raise DatasetError("Unexpected non-chunk upload message")
                yield msg.chunk

        try:
            weights_id, size = self._app.weights_store.save_stream(_chunks(), task=task)
            logger.info("Weights '%s' stashed as %s (%d bytes)",
                        name, weights_id, size)
            return pb.WeightsUploadResult(success=True, message="Weights stashed",
                                          weights_id=weights_id, size=size)
        except DatasetError as exc:
            logger.warning("Weights upload '%s' rejected: %s", name, exc)
            return pb.WeightsUploadResult(success=False, message=str(exc))

    def DownloadWeights(self, request, context):
        """RPC: download weights."""
        try:
            path = self._app.weights_store.path(request.weights_id)
        except DatasetError as exc:
            context.set_code(grpc.StatusCode.NOT_FOUND)
            context.set_details(str(exc))
            return
        with open(path, "rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                yield pb.WeightsDownloadChunk(chunk=chunk)

    def AverageWeights(self, request, context):
        """RPC: average stashed checkpoints (FedAvg, CPU child process)."""
        ids = list(request.weights_ids)
        if len(ids) < 2:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details("Averaging needs at least two weights ids")
            return pb.AverageResult()
        try:
            paths = [self._app.weights_store.path(i) for i in ids]
        except DatasetError as exc:
            context.set_code(grpc.StatusCode.NOT_FOUND)
            context.set_details(str(exc))
            return pb.AverageResult()
        # Checkpoints of different tasks cannot be averaged (different heads).
        tasks = {t for t in (self._app.weights_store.task_of(i) for i in ids) if t}
        if FACE in tasks:
            return pb.AverageResult(
                success=False, message="Face galleries cannot be averaged (federated)")
        if len(tasks) > 1:
            return pb.AverageResult(
                success=False,
                message=f"The checkpoints were trained for different tasks "
                        f"({', '.join(sorted(tasks))})")

        out_path = os.path.join(self._app.config.weights_dir,
                                f".avg-{os.urandom(8).hex()}.pt")
        env = os.environ.copy()
        env["PYTHONPATH"] = "/app/training-service"
        cmd = [sys.executable, "-m", "service._weights_averager",
               "--inputs", *paths, "--output", out_path]
        try:
            proc = subprocess.run(cmd, env=env, capture_output=True,
                                  text=True, timeout=240)
            payload = {}
            for line in reversed(proc.stdout.strip().splitlines() or [""]):
                try:
                    payload = json.loads(line)
                    break
                except ValueError:
                    continue
            if proc.returncode != 0 or not payload.get("done"):
                message = payload.get("error") or \
                    f"Averager exited with code {proc.returncode}"
                logger.warning("Weights averaging failed: %s", message)
                return pb.AverageResult(success=False, message=message)
            weights_id = self._app.weights_store.stash_file(
                out_path, task=next(iter(tasks), ""))
            logger.info("Averaged %d checkpoints into %s", len(ids), weights_id)
            return pb.AverageResult(success=True, message="Checkpoints averaged",
                                    weights_id=weights_id)
        except subprocess.TimeoutExpired:
            return pb.AverageResult(success=False, message="Averaging timed out")
        finally:
            if os.path.exists(out_path):
                os.remove(out_path)

    def DeleteWeights(self, request, context):
        """RPC: delete weights."""
        try:
            self._app.weights_store.delete(request.weights_id)
        except DatasetError as exc:
            return pb.Result(success=False, message=str(exc))
        return pb.Result(success=True, message="Weights deleted")

    # ── dataset / capture ─────────────────────────────────────────────────────

    def GetDataset(self, request, context):
        """RPC: get dataset."""
        try:
            info = self._ds(request.dataset_id).info()
        except DatasetError as exc:
            context.set_code(grpc.StatusCode.NOT_FOUND)
            context.set_details(str(exc))
            return pb.DatasetInfo()
        return pb.DatasetInfo(
            image_count=info["image_count"],
            labeled_count=info["labeled_count"],
            classes=info["classes"],
            min_images=info["min_images"],
            dataset_id=info["dataset_id"],
            name=info["name"],
            cover_image_id=info["cover_image_id"],
            task=info.get("task") or DEFAULT_TASK,
        )

    def CaptureImage(self, request, context):
        """RPC: capture image."""
        try:
            dataset = self._ds(request.dataset_id)
            dataset.check_geometry(self._app.config.DATASET_IMG_SIZE)
            jpeg = self._app.capture_service.capture_dataset_image()
            if jpeg is None:
                context.set_code(grpc.StatusCode.UNAVAILABLE)
                context.set_details("No camera frame available")
                return pb.ImageInfo()
            entry = dataset.add_image(jpeg)
            self._app.event_service.publish(
                "dataset_changed", keys=["dataset"],
                data={"dataset_id": request.dataset_id, "image_id": entry.image_id},
            )
            return _image_pb(entry)
        except DatasetError as exc:
            context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
            context.set_details(str(exc))
            return pb.ImageInfo()

    def AddDatasetImage(self, request, context):
        """RPC: add an externally captured, pre-labeled image to a dataset.

        The image is stored in the dataset's geometry: letterboxed to the
        square (boxes remapped with ``corners_to_letterbox``, polygon points
        with ``points_to_letterbox``) or, for a native-resolution dataset,
        re-encoded as-is with the boxes converted straight to center/size
        form and the points kept.
        """
        try:
            dataset = self._ds(request.dataset_id)
            size = int(self._app.config.DATASET_IMG_SIZE)
            dataset.check_geometry(size)
            img = cv2.imdecode(
                np.frombuffer(request.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR
            )
            if img is None:
                context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
                context.set_details("Body is not a decodable image")
                return pb.ImageInfo()
            src_h, src_w = img.shape[:2]
            rings = [(p, points_to_pairs(p.points)) for p in request.polygons]
            if size > 0:
                stored = letterbox_square(img, size)
                boxes = [
                    NamedBox(b.class_name,
                             *corners_to_letterbox(b.x1, b.y1, b.x2, b.y2,
                                                   src_w, src_h, size))
                    for b in request.boxes
                ]
                polygons = [
                    NamedPolygon(p.class_name, points_to_letterbox(pairs, src_w, src_h, size),
                                 p.instance)
                    for p, pairs in rings
                ]
            else:
                stored = img
                boxes = [
                    NamedBox(b.class_name, *_corners_to_native(b.x1, b.y1, b.x2, b.y2))
                    for b in request.boxes
                ]
                polygons = [
                    NamedPolygon(p.class_name, [[_clamp01(x), _clamp01(y)] for x, y in pairs],
                                 p.instance)
                    for p, pairs in rings
                ]
            ok, buf = cv2.imencode(".jpg", stored, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                context.set_code(grpc.StatusCode.INTERNAL)
                context.set_details("Failed to encode the dataset image")
                return pb.ImageInfo()
            # A classification pre-label is the image's class, by name.
            entry = dataset.add_labeled_image(buf.tobytes(), boxes,
                                              image_class=request.image_class or None,
                                              polygons=polygons)
            self._app.event_service.publish(
                "dataset_changed", keys=["dataset"],
                data={"dataset_id": request.dataset_id, "image_id": entry.image_id},
            )
            return _image_pb(entry)
        except LabelKindError as exc:
            # Boxes on a classification/segmentation dataset.
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(str(exc))
            return pb.ImageInfo()
        except DatasetError as exc:
            context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
            context.set_details(str(exc))
            return pb.ImageInfo()

    def ListImages(self, request, context):
        """RPC: list images."""
        try:
            entries = self._ds(request.dataset_id).list_images()
        except DatasetError as exc:
            context.set_code(grpc.StatusCode.NOT_FOUND)
            context.set_details(str(exc))
            return pb.ImageList()
        return pb.ImageList(images=[_image_pb(e) for e in entries])

    def GetImage(self, request, context):
        """RPC: get image (``width``/``height`` are the stored dimensions).

        An unreadable blob is still returned rather than failing the fetch.
        Its dimensions then come from the dataset's recorded geometry: the
        letterbox square when there is one, else ``0x0`` for a native
        dataset, where nothing on record knows the size (the proto documents
        0 as "unknown").
        """
        try:
            dataset = self._ds(request.dataset_id)
            data = dataset.get_image_bytes(request.image_id)
            dims = _jpeg_dimensions(data) or _geometry_dimensions(dataset.geometry())
            width, height = dims
            return pb.ImageBlob(image_id=request.image_id, jpeg=data,
                                width=width, height=height)
        except DatasetError as exc:
            context.set_code(grpc.StatusCode.NOT_FOUND)
            context.set_details(str(exc))
            return pb.ImageBlob()

    def DeleteImage(self, request, context):
        """RPC: delete image."""
        try:
            self._ds(request.dataset_id).delete_image(request.image_id)
            self._app.event_service.publish(
                "dataset_changed", keys=["dataset"],
                data={"dataset_id": request.dataset_id, "deleted": request.image_id},
            )
            return pb.Result(success=True, message="Image deleted")
        except DatasetError as exc:
            return pb.Result(success=False, message=str(exc))

    def ReplicateImage(self, request, context):
        """RPC: replicate a labeled image (image + labels) `count` times."""
        try:
            n = self._ds(request.dataset_id).replicate_image(
                request.image_id, request.count)
            self._app.event_service.publish(
                "dataset_changed", keys=["dataset"],
                data={"dataset_id": request.dataset_id,
                      "replicated": request.image_id, "count": n},
            )
            return pb.Result(success=True, message=f"{n} replicas created")
        except DatasetError as exc:
            return pb.Result(success=False, message=str(exc))

    # ── labels ────────────────────────────────────────────────────────────────

    def GetLabels(self, request, context):
        """RPC: an image's labels (boxes, polygon rings, or a classification image's class)."""
        try:
            dataset = self._ds(request.dataset_id)
            boxes, polygons, image_class, revision = dataset.read_labels(request.image_id)
        except DatasetError as exc:
            context.set_code(grpc.StatusCode.NOT_FOUND)
            context.set_details(str(exc))
            return pb.Labels()
        labels = pb.Labels(
            image_id=request.image_id,
            dataset_id=request.dataset_id,
            class_revision=revision,
            boxes=[pb.Box(class_id=b.class_id, cx=b.cx, cy=b.cy, w=b.w, h=b.h)
                   for b in boxes],
            polygons=[pb.Polygon(class_id=p.class_id, instance=p.instance,
                                 points=[v for point in p.points for v in point])
                      for p in polygons],
        )
        if image_class is not None:
            labels.image_class = image_class
        return labels

    def SetLabels(self, request, context):
        """RPC: replace an image's labels (the dataset's task decides the kind)."""
        try:
            self._ds(request.dataset_id).set_labels(
                request.image_id,
                [Box(b.class_id, b.cx, b.cy, b.w, b.h) for b in request.boxes],
                image_class=(request.image_class if request.HasField("image_class")
                             else None),
                polygons=[Polygon(p.class_id, points_to_pairs(p.points), p.instance)
                          for p in request.polygons],
                revision=(request.class_revision if request.HasField("class_revision")
                          else None),
            )
            return pb.Result(success=True, message="Labels saved")
        except DatasetError as exc:
            return pb.Result(success=False, message=str(exc))

    # ── classes ───────────────────────────────────────────────────────────────

    def _classes_result(self, context, dataset_id, fn) -> "pb.ClassList":
        """Run a classes mutation *fn* and return the dataset's class list."""
        try:
            dataset = self._ds(dataset_id)
            fn(dataset)
            classes, removed = dataset.class_list()
            self._app.event_service.publish(
                "dataset_changed", keys=["dataset"],
                data={"dataset_id": dataset_id, "classes": classes},
            )
            return pb.ClassList(classes=classes, removed=removed)
        except DatasetError as exc:
            context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
            context.set_details(str(exc))
            return pb.ClassList()

    def GetClasses(self, request, context):
        """RPC: get classes."""
        try:
            classes, removed = self._ds(request.dataset_id).class_list()
        except DatasetError as exc:
            context.set_code(grpc.StatusCode.NOT_FOUND)
            context.set_details(str(exc))
            return pb.ClassList()
        return pb.ClassList(classes=classes, removed=removed)

    def AddClass(self, request, context):
        """RPC: add class."""
        return self._classes_result(
            context, request.dataset_id, lambda ds: ds.add_class(request.name)
        )

    def RenameClass(self, request, context):
        """RPC: rename class."""
        return self._classes_result(
            context, request.dataset_id,
            lambda ds: ds.rename_class(
                request.index, request.name,
                revision=(request.class_revision if request.HasField("class_revision")
                          else None)),
        )

    def RemoveClass(self, request, context):
        """RPC: remove class."""
        return self._classes_result(
            context, request.dataset_id,
            lambda ds: ds.remove_class(request.index, request.expected_name),
        )

    # ── SAM ───────────────────────────────────────────────────────────────────

    def GetSamStatus(self, request, context):
        """RPC: get sam status."""
        s = self._app.sam_service.status()
        return pb.SamStatus(available=s["available"], loaded=s["loaded"],
                            message=s["message"])

    def LoadSam(self, request, context):
        """RPC: load sam."""
        if self._app.training_service.is_active():
            return pb.Result(success=False,
                             message="Cannot load SAM while training is running")
        try:
            self._app.sam_service.load()
            return pb.Result(success=True, message="SAM loaded")
        except Exception as exc:  # noqa: BLE001
            return pb.Result(success=False, message=str(exc))

    def UnloadSam(self, request, context):
        """RPC: unload sam."""
        try:
            self._app.sam_service.unload()
            return pb.Result(success=True, message="SAM unloaded")
        except Exception as exc:  # noqa: BLE001
            return pb.Result(success=False, message=str(exc))

    def SamSegment(self, request, context):
        """RPC: sam segment."""
        if self._app.training_service.is_active():
            return pb.SamResult(success=False,
                                message="Cannot segment while training is running")
        try:
            dataset = self._ds(request.dataset_id)
            if dataset.task() == FACE:
                # A face photo is labeled with a person, never with a mask.
                return pb.SamResult(
                    success=False,
                    message="SAM3 labeling assistance does not apply to face datasets")
            image_path = dataset._image_path(request.image_id)
            if not os.path.exists(image_path):
                return pb.SamResult(success=False,
                                    message=f"Image '{request.image_id}' not found")
            points = [
                {"x": p.x, "y": p.y, "positive": p.positive}
                for p in request.points
            ]
            boxes, scores, polygons = self._app.sam_service.segment(
                image_path, request.text_prompt, points,
                threshold=request.threshold,
            )
            return pb.SamResult(
                success=True,
                boxes=[pb.Box(cx=b["cx"], cy=b["cy"], w=b["w"], h=b["h"])
                       for b in boxes],
                scores=[float(s) for s in scores],
                # `instance` indexes boxes/scores (SamResult.polygons).
                polygons=[pb.Polygon(instance=index,
                                     points=[v for point in ring for v in point])
                          for index, rings in enumerate(polygons) for ring in rings],
            )
        except Exception as exc:  # noqa: BLE001
            return pb.SamResult(success=False, message=str(exc))

    # ── training ──────────────────────────────────────────────────────────────

    def StartTraining(self, request, context):
        """RPC: start training."""
        try:
            job = self._app.training_service.start(
                request.dataset_id, request.model_name,
                epochs=int(request.epochs), batch=int(request.batch),
                patience=int(request.patience),
                initial_weights_id=request.initial_weights_id,
                federated=bool(request.federated),
                base_model=request.base_model,
            )
            return _job_pb(job)
        except DatasetError as exc:
            context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
            context.set_details(str(exc))
            return pb.TrainingJob()

    def GetTraining(self, request, context):
        """RPC: get training."""
        return _job_pb(self._app.training_service.get_job())

    def CancelTraining(self, request, context):
        """RPC: cancel training."""
        service = self._app.training_service
        if service.cancel():
            return pb.Result(success=True, message="Cancel requested")
        return pb.Result(success=False, message=(
            "The training is already finishing and can no longer be canceled"
            if service.is_active() else "No training job running"))

    def FinishTraining(self, request, context):
        """RPC: finish training."""
        ok = self._app.training_service.finish_early()
        return pb.Result(success=ok,
                         message="Finishing early" if ok else "No training job running")

    # ── telemetry ─────────────────────────────────────────────────────────────

    def StreamEvents(self, request, context):
        """RPC: stream events."""
        events = self._app.event_service
        version, snap = events.snapshot()
        yield _event_pb(snap)
        last = version
        while context.is_active():
            new_version, evs, changed = events.wait_for_changes(last, _EVENT_KEEPALIVE_S)
            if changed:
                for ev in evs:
                    yield _event_pb(ev)
            last = new_version


def serve_grpc(application, listen_addr: Optional[str] = None) -> grpc.Server:
    """Bind and start the TrainingControl gRPC server; return it.

    Runs on the calling thread so a bind failure is a plain exception the
    entry point can turn into a non-zero exit (the daemon-thread start used
    to ignore ``add_insecure_port`` returning 0). Registers the standard gRPC
    health service, SERVING once the port is open; ``grpc.so_reuseport`` is
    off so a second instance cannot silently share the port.
    """
    addr = listen_addr or application.config.GRPC_LISTEN
    from grpc_health.v1 import health, health_pb2, health_pb2_grpc

    # Explicit receive cap: labeled-image uploads (AddDatasetImage) travel
    # as one message, so the default 4 MiB rejected large JPEGs with a
    # bare RESOURCE_EXHAUSTED. Dataset ZIPs and weights stream in ~1 MiB
    # chunks and are unaffected.
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=8),
        options=[
            ("grpc.max_receive_message_length", 32 * 1024 * 1024),
            ("grpc.so_reuseport", 0),
        ],
    )
    pb_grpc.add_TrainingControlServicer_to_server(
        TrainingControlServicer(application), server
    )
    health_servicer = health.HealthServicer()
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)
    # grpcio returns 0 on a bind failure in some releases and raises in
    # others; both become one RuntimeError below.
    try:
        bound = server.add_insecure_port(addr)
    except RuntimeError as exc:
        raise RuntimeError(f"could not bind the training gRPC server to {addr}: {exc}") from exc
    if bound == 0:
        raise RuntimeError(f"could not bind the training gRPC server to {addr}")
    server.start()
    health_servicer.set("", health_pb2.HealthCheckResponse.SERVING)
    logger.info("TrainingControl gRPC server listening on %s", addr)
    return server
