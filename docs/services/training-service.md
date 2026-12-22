# Training Service (Python, headless)

On-device dataset capture, SAM3-assisted labeling and YOLO training. Like the
inference-service it is **headless**: the only surface is a **gRPC control
server** on `:50071` (`proto/training.proto`, `TrainingControl`), after which
the process blocks. The api-gateway owns all HTTP/SSE. Heavy work (torch /
ultralytics / SAM3) always runs in **child processes**; this service is only the
control plane.

## Responsibilities

- **Datasets** — multiple datasets live under
  `{DATA_DIR}/datasets/{dataset_id}/` (`{DATA_DIR}` = `TRAINING_DATA_DIR`,
  default `/data/training`; camera captures + YOLO labels + classes).
  Every dataset-scoped RPC carries the `dataset_id` explicitly; the server keeps
  no "active dataset" state. Each dataset is labeled for one **task**
  (`meta.json["task"]`, absent = `detect`), fixed at creation from the
  device's application, and accepts only that task's label kind: boxes for
  detection, polygon rings for segmentation (one `class x1 y1 … xn yn` row
  per ring), one class per image for classification **and for face
  recognition**, where the class is the enrolled person (stored as a
  one-line label file holding the class id). Datasets can also be imported
  from / exported to a ZIP in the task's standard layout: YOLO
  (`images/` + `labels/` + `data.yaml`) for detection and, with polygon rows,
  for segmentation; one folder of images per class (optionally under
  `train/`, `val/`, `test/`, with a `classes.txt` fixing the class order) for
  classification. An archive of another task (box rows for segmentation,
  polygon rows for detection, class folders for either) is refused rather
  than converted behind the operator's back; the device's task travels with
  the upload.
- **Capture** — captures the current camera frame (read from the camera SHM
  ring) into a dataset. The compose file sets `STEREO_COMBINE` /
  `STEREO_BLEND_ALPHA` to the same values on this service and the
  inference-service so captured images match the geometry the live detector
  sees (there is no runtime sync; both code defaults are `none`).
- **Dataset geometry** — `TRAIN_DATASET_IMG_SIZE` decides how every image
  (capture, ZIP import, hub ingest) is stored. The default `0` stores the
  stereo-combined frame at its native resolution (e.g. 1280×720) and leaves
  letterboxing to ultralytics at train time, so the same dataset trains any
  `imgsz` on real pixels (training at 1280 on a 640×640 dataset would only
  upscale already-downscaled pixels). A value > 0 stores the frame
  letterboxed to that square with YOLO gray padding, the format of datasets
  created by older firmware (`640`), which stay usable with their recorded
  geometry. Labels are always normalized to the stored image, and `GetImage`
  reports the real stored `width`/`height`. Each dataset records its geometry
  in `meta.json` (`{"letterbox": 640}` or `{"native": true}`; a dataset
  without the key is letterbox 640) when it is created, and the service refuses to add
  images to a dataset whose recorded geometry differs from the current
  setting (`FAILED_PRECONDITION`: *dataset X stores 640×640 letterboxed
  images; set TRAIN_DATASET_IMG_SIZE=640 or create a new dataset*), so a
  dataset never mixes formats.
- **Training geometry** — `TRAIN_TILE` decides what the trainer actually sees.
  The inference-service slices every frame into square tiles by default
  (`TILING_MODE=grid`, tile side = the frame's short side) and a model only
  performs at the scale it was trained at, so with the default `auto` the
  split builder writes every image of both the train and the valid split as
  its tile crops — the same `conecsa_common.tiling` grid, side = the image's
  short side, so any 16:9 camera gives two crops per frame at any
  resolution — with the labels clipped and re-normalised per tile: a box
  survives in a tile when at least `TRAIN_TILE_MIN_VISIBLE` of its area lies
  inside it, a tile whose only content was a smaller fragment is skipped
  rather than taught as background, and a tile no box touches is a genuine
  negative. Validation runs on tiles too, so the reported metrics describe
  the geometry the model is deployed in. Images the grid cannot slice (a
  640×640 letterboxed dataset, a square image) are symlinked whole,
  as is everything with `TRAIN_TILE=off` — the pairing for a device running
  `TILING_MODE=off`. The crops are job scratch under `runs/<job>/dataset/`
  and are removed when the job ends (`best.pt` stays under
  `runs/<job>/weights/`). The effective geometry (`frames`, `tiles:auto` or
  `tiles:<px>`) is declared on the `best.pt` upload and recorded in the
  model's settings sidecar, where the inference-service checks it against
  `TILING_MODE` on activation.
- **Classification datasets** — train a classifier on whole images: the
  split builder writes `train/<class>/` and `val/<class>/` symlink folders
  (ultralytics' `data=<root>` layout) instead of tiles, splitting each class
  on its own and giving every dataset class a folder in both splits, even an
  empty one, so the class indices are identical across splits and federated
  shards; unlabeled images are left out. Training needs at least 2 classes
  with 2 or more different labeled images each, starts from `TRAIN_BASE_WEIGHTS_CLS`
  (YOLO26s-cls) at `TRAIN_IMG_SIZE_CLS` (224), and the resulting `best.pt` is
  uploaded with `task: classify` at that size.
- **Segmentation datasets** — label objects with polygon rings. Every ring
  any producer writes — the label editor, SAM3's masks, the hub's ingest, a
  ZIP import — is normalized at the stored image size
  (`conecsa_common.polygons`): rasterised and re-extracted, so crossing edges
  and holes cannot survive, pieces smaller than 0.05 % of the image are
  dropped, and a ring saved again unchanged stays exactly as it was. The
  split crops the same tiles as detection: each ring is rasterised, cut to
  the tile and re-extracted, so a concave outline split by a tile edge
  becomes one ring per visible piece, and `TRAIN_TILE_MIN_VISIBLE` applies to
  the visible area. Training starts from `TRAIN_BASE_WEIGHTS_SEG`
  (YOLO26s-seg) at `TRAIN_IMG_SIZE`, and `best.pt` is uploaded with
  `task: segment` and its tile geometry.
- **Replicate** — duplicates a labeled image (the JPEG plus its YOLO labels)
  1–50 times to quickly reach the training minimum (`TRAIN_MIN_IMAGES`, 20).
  Replicas are flagged in `meta.json` (`replica_image_ids`) so the gallery can
  mark them; an unlabeled source or an already-replicated image is rejected.
  Copies only oversample the training side: the split is over photos (JPEGs
  compared by content, so copies whose flag was lost count too), a photo and
  all its copies stay on one side, and validation uses each photo once.
  Replicas therefore count towards the minimum, but a job also needs at least
  2 different labeled images (a classifier: 2 in each of 2 classes).
- **Class removal** — removing a class drops its labels and moves the ids
  after it down by one, in one step that survives a power cut. The dataset
  keeps the list of removals, whose length is its *class revision*
  (`ClassList.removed`). A label save says at which revision its ids were
  taken, and one from before a removal is moved to the current numbering, so
  a client whose answer was lost, or a second one, never labels the wrong
  class.
- **Pre-labeled ingest** (`AddDatasetImage`) — accepts an externally captured
  image plus pre-labels carried by **class name** with normalized corner
  coordinates on the uploaded image. The JPEG is stored in the dataset's
  geometry like a camera capture: letterboxed to the square with the
  coordinates mapped into letterbox space (with the same rounding as the
  letterbox itself), or kept at its own resolution with the corners converted
  to center/size form. Class names are resolved
  against `classes.json`, leaving out the
  optional display color (`Cap` is the class stored as `Cap #12abef`) —
  missing names are appended — so the image arrives already labeled. A segmentation dataset
  takes rings by class name (`polygons`, mapped into the stored geometry
  point by point) and a classification dataset the image's class by name
  (`image_class`) instead of boxes. This is
  how the hub feeds a record's clean frame back into a dataset for
  retraining; the operator only adjusts the class in the label editor when
  the model got it wrong. The editor zooms the image up to 8× (Ctrl+wheel or
  a pinch about the cursor, the zoom buttons, `+`/`-`/`0` keys) and pans it
  (wheel, middle-button or Space+drag, two fingers); labels are stored
  normalized, so the zoom never changes what is saved. Every completed edit
  is one undo step (Ctrl+Z / Ctrl+Y or the undo / redo buttons, which appear
  once there is something to undo; the history is per open image) and
  **Clear labels** (the eraser button, shown while the image has labels)
  removes the image's labels as one undoable step. Selecting a label reveals
  its class list and delete button in the editor's tool strip. The arrow
  keys nudge the selected box, ring or vertex by one
  screen pixel (ten with Shift), saved once on release; with nothing selected
  they step to the previous / next image (Home / End, PageUp / PageDown too).
- **SAM3-assisted labeling** — an on-demand SAM3 worker
  (`SAM3_CHECKPOINT`, HF-gated and baked into the image at build time) turns a
  user prompt into boxes and, for each, its mask as normalized rings (a
  segmentation dataset keeps the rings, a detection dataset the box), loaded
  and unloaded explicitly to free GPU memory.
- **Model-assisted labeling** — any engine already on the device can be the
  labeling assistant instead of SAM3. It does not run here: the gateway hands
  the dataset image to the [inference-service](inference-service.md), which
  runs the engine on a private TensorRT worker with the same preprocessing
  (`TILING_MODE`) and decode path as live detection, so the suggestions are
  exactly what the device would detect. Boxes come back tagged with the
  engine's class names; the editor resolves them against the dataset's
  classes (creating missing ones) on accept. A classification engine suggests
  the image's class instead, a segmentation engine each object's rings, and
  only engines of the dataset's task are
  offered (the gateway refuses the others). The engine is unloaded when the
  training page exits, when detection starts and by every GPU handover.
- **Fine-tuning from an existing model** — `StartTraining.base_model` (a
  model-list name such as `X.engine`, one with `has_weights`) makes the run
  start from that model's checkpoint sidecar — the inference-service keeps the
  `.pt` a conversion started from (an earlier on-device run's `best.pt`, a
  manual or federated `.pt` upload) under `weights/` next to the engine —
  fetched through the gateway's model weights route into `{DATA_DIR}/base/`
  instead of the baked-in `TRAIN_BASE_WEIGHTS`. Retraining under the same model
  name replaces the engine and its sidecar, so a model's checkpoint on the
  device is always its latest `best.pt`. A model converted by older firmware
  keeps no checkpoint until retrained or re-uploaded. The base model must be a
  model of the dataset's task. Exclusive with the federated
  `initial_weights_id`.
- **Training job** — one ultralytics run at a time, executed in a child process
  that streams one JSON line per epoch; the service folds those into the job
  state and publishes `training_progress` events. Each line is written after
  the epoch's validation and carries the ultralytics `results.csv` keys
  (`train/*_loss`, `val/*_loss`, `metrics/mAP50-95(B)` …); the job keeps one
  row per epoch as `history` (losses plus the task's headline metric), which
  the device's training screen charts. On success the resulting
  `best.pt` is uploaded through the api-gateway's model-upload route, which renames it to the user-chosen model name and starts
  the `pt → onnx → engine` conversion on the inference-service — the same path a
  manual upload takes.

## Face galleries

A dataset of task `face` holds one class per person and that person's photos
(camera captures and uploads alike). "Train" on it is **not** a YOLO run: the
service packages the labeled images as `<name>.faces` — a ZIP with a
`manifest.json` (format 1) and the images — and uploads it through the normal
model upload with `task=face`, where the inference-service builds the gallery.
Epochs, batch size, an initial-weights checkpoint, a base model and federated
training do not apply and are refused; a face dataset validates for training
with a single person holding a single photo. See
[Face recognition](../face-recognition.md).

## Federated training (hub-orchestrated FedAvg)

The [hub](hub-vision.md) can train one model across every paired device
without any device-to-device traffic: it ferries opaque `.pt` blobs over its
per-device mTLS channel. The service-side building blocks:

- **Shard export** — `ExportDatasetShard` exports one deterministic IID shard
  of a dataset. Photos are dealt with all their copies so that every shard
  passes the training gate on its own (`TRAIN_MIN_IMAGES` images, 2 different
  labeled ones, or 2 classes with 2 different images each for a
  classification dataset); the export is refused with the reason when no such
  split is found. The N shards of one seed are disjoint in content, cover the
  full dataset and are as even in images as whole photos allow.
  `CheckDatasetShards` answers beforehand whether a number of shards works. `data.yaml` (a classification dataset: `classes.txt`)
  always carries the full class list so per-shard checkpoints stay
  averageable.
- **Weights stash** — opaque checkpoints under `{DATA_DIR}/weights/{id}.pt`
  (`UploadWeights` / `DownloadWeights` / `DeleteWeights`), capped by
  `TRAINING_MAX_WEIGHTS_MB` and pruned after `TRAINING_WEIGHTS_TTL_SEC`. A
  checkpoint may carry the task it was trained for (`WeightsUploadMeta.task`,
  or the job's dataset task for a stashed result) in a `<id>.task` sidecar: a
  job refuses weights of another task and `AverageWeights` refuses to mix
  tasks.
- **Federated train mode** — `TrainRequest.federated` starts the regular job
  from a stashed checkpoint (`initial_weights_id`, falling back to the baked-in
  base weights of the dataset's task — `TRAIN_BASE_WEIGHTS`,
  `TRAIN_BASE_WEIGHTS_CLS` or `TRAIN_BASE_WEIGHTS_SEG`) and, on success, stashes the resulting **`last.pt`** (same
  number of local epochs on every device) as `result_weights_id` instead of
  uploading a model. The round trains on the same split as a local job (tile
  crops under the default `TRAIN_TILE=auto`) and reports its effective
  `geometry` in the job status; the hub requires every participant to report
  the same value and declares it on the final model upload.
- **Averaging** — `AverageWeights` FedAvg-merges ≥2 stashed checkpoints in a
  CPU child process (the same isolation rule as the trainer):
  float tensors of the `model` **and** `ema` state dicts averaged in fp32 and
  cast back, non-float buffers kept from the first checkpoint, optimizer state
  dropped. CPU-only, so it never competes with a GPU training job.

## GPU sharing

Training and inference share a single Jetson GPU (8 GB, shared with the CPU),
which cannot hold two heavy workloads at once. Every route that loads
something onto it first goes through one shared release in the gateway
(`gateway/gpu.py`, `acquire_gpu`). The release refuses in exactly three states:

- detection is running;
- a training job is in progress (`preparing`, `training`, `uploading`);
- a model conversion is in progress (`pending`, `converting_to_onnx`,
  `converting_to_engine`).

Every other holder is evicted for the caller: the SAM3 checkpoint, the
labeling engine, idle TensorRT workers, and a training handover left behind by
a training page that was closed without exiting. On the inference side the
release is `ManagementControl.FreeGpu`. A job's own result upload (its
`best.pt` or `.faces`, sent while the job is `uploading`) is not blocked by
that job: the training-service names the job in an `X-Conecsa-Training-Job`
header, which nginx clears on every request it relays and the gateway ignores
on a hub-verified one. A refusal answers `409` with
`{"error", "gpu_busy": "detection" | "training" | "conversion"}`; `503` when a
check that must answer cannot reach the training or inference service.

GPU requests run one at a time. The gateway holds a single lock from a
request's checks through its own call: the Start, the model select or upload,
the SAM3 or labeling-engine load, a SAM3 segment, a labeling-engine detection,
the training start, the application switch, and an exit that resumes
detection. No other GPU request can land in between.
A request that cannot get the lock within 15 seconds answers `503` ("Another
GPU operation is in progress; try again in a moment."), for example a Start
during a SAM3 cold load. A training start that fails outside training mode
undoes the handover it took, restoring detection if it was running. Leaving
training mode with a resume first unloads SAM3 and the labeling engine,
verified: if either stays loaded, the exit fails instead of resuming detection
beside it (the orphan watchdog retries).

The one GPU consumer outside the gateway is the inference-service's own boot,
which restores the selected model and starts detection. It asks the
training-service first (`TRAINING_GRPC_ADDR`, two-second deadline): during a
job it selects the model without loading it and takes the training handover
over, so leaving training mode resumes detection. A training-service that does
not answer (a whole-device boot) counts as no job.

The checks are not only made up front. A conversion and a running detection
are probed before anything is evicted, so a refused request keeps its
assistant. Model select, a prebuilt engine upload and Start check again for a
conversion inside the inference-service, under the same lock a conversion
takes when it is queued. A build that starts after the gateway's check is
therefore still refused (`409`). A task the device cannot run is refused
without freeing anything.

Eviction is verified, not best-effort. An assistant whose unload fails, is
refused, or still reports loaded afterwards refuses the caller (`500`, with
`gpu_busy: null`), and so does a TensorRT worker or SAM3 worker that survives
terminate and kill. A SAM3 status that cannot be read refuses too (`503`); the
one exception is a training-service nobody answers on at all (`UNAVAILABLE`)
for the purposes that tolerate an unreachable training-service (Start, model
select, uploads, entering training): the SAM3 worker is a child process of
that container and is gone with it.

| Route | Refused while | Frees |
|---|---|---|
| `PUT /api/v1/application` | detection, training, conversion | everything |
| `POST /api/v1/start` | training, conversion | SAM3 and the labeling engine (detection keeps its runtime) |
| `POST /api/v1/training/enter`, `/training/train` | conversion | everything, stopping detection |
| `POST /api/v1/training/sam/load` (and a segment that loads SAM3) | detection, training, conversion | everything but SAM3 |
| `POST /api/v1/training/label-model/load` | detection, training, conversion | everything |
| `POST /api/v1/model/select` | training, conversion | SAM3 and the labeling engine (a running detection adopts the model) |
| `POST /api/v1/model` of a `.engine`/`.plan` (activated on arrival) | training, conversion | SAM3 and the labeling engine |
| `POST /api/v1/model` of a `.pt`/`.onnx`/`.faces` (converted) | training — except the job's own result, `<model_name>.pt` or `.faces` sent while it is `uploading` | SAM3 and the labeling engine |

Changing the application type and loading an assistant never stop detection:
stop it first. Entering training mode does, because the device UI asks for
that confirmation.

Entering training mode hands the GPU over: one `FreeGpu` call with
`stop_detection` and `begin_handover` stops detection, frees the GPU and marks
the handover under a single inference-side lock, so no Start or conversion can
land in between. Exiting resumes detection (`ResumeRuntime`). The
gateway exposes this as `/api/v1/training/enter` and `/api/v1/training/exit`.
While a training job is active the GPU stays with the trainer:
`POST /api/v1/start` answers `409` (the device UI shows the Start button
disabled as "Training model…"), and a `/training/exit` does not resume
detection — leaving the training page mid-run keeps inference stopped until
the job ends and its model conversion finishes. The handover never locks the
device: the next GPU consumer's release ends it, as do exiting training mode
and an explicit Start.

!!! note "Sizing for the Orin Nano 8 GB"
    `TRAIN_BATCH` defaults to 4 and `TRAIN_WORKERS` to 0 (single-process
    DataLoader — the small shared `/dev/shm` from webcam-server's IPC namespace
    cannot back worker tensors). `TRAIN_STALL_TIMEOUT_SEC` is a liveness
    watchdog (kills a *hung* trainer with no output), not a cap on total
    duration; set `TRAIN_TIMEOUT_SEC` for an overall wall-clock cap.

## Reference

- Workflow endpoints: [HTTP API reference — Training](../api-reference.md#training-relayed-to-the-training-service)
- Python API: [`service` package](../reference/python-api/index.md)
- gRPC contract: [`proto/training.proto`](../reference/proto.md)
- Configuration: [training-service env vars](../configuration.md#training-service)
