# Changelog

## 1.3.0 — unreleased

- **detection**: `on-change` mode no longer misses objects that cross the
  picture quickly. The node asked the device three times a second what was
  detected at that instant, so an object that came and went between two polls
  appeared on the screen and never in the flow, and two equal objects in a row
  could count as one. The device now files every change of the objects per
  class and area, and the node reads them with a cursor: one message per
  change, in order, each with its own `result_seq`, `change_id` and frame. A
  flow can therefore receive several messages from one poll where it used to
  receive one or none. `interval` mode still samples and is not meant to drive
  an actuator (devices from this release on; older ones behave as before).

## 1.2.0 — 2026-12-22

- **system-status**: interval readings stop with the node. The first reading
  and a request still out are cancelled when the node is removed or redeployed,
  and only one reading is out at a time.
- **all nodes**: accented and other non-ASCII text in a reply is no longer
  garbled when the network splits it in the middle of a character.
- **detection**: the snapshot poll no longer outlives the node. The start-up
  poll and a request still out are cancelled when the node is removed or
  redeployed, so a late answer cannot emit or repaint the badge; only one
  poll is out at a time, so a slow device does not stack requests; and every
  request has a 5 s deadline. `request()` in `lib/http-client.js` gained a
  `timeoutMs` option (10 s by default) and returns a handle with `abort()`.
- **all nodes**: nodes that follow a device's event or stats stream
  (**detection** with *Emit on trigger*, **threshold**, **start-stop**,
  **detection-models**, **gpio**, **stats**) now share one connection per
  device and stream instead of opening one each. The device serves every open
  stream on a thread of its own from a fixed pool, so a flow with many nodes
  used to compete with its own snapshot polls and configuration calls. The
  connection opens with the first node and closes with the last; a node that
  joins later is seeded with the snapshot the stream opened with.
- **detection**: new *Emit on trigger* option (off by default). With it the
  node follows the device's event stream and, each time a trigger fires —
  the camera trigger enabled by the **camera-trigger** node, the hub or the
  device screen, or the GPIO trigger input (pin 7) going high while GPIO
  trigger mode is on — emits the inference the device correlated with it,
  even when the result is the same as before and even when it is empty
  (`total` 0): one message per trigger, for capture-on-demand flows. Until
  now an unchanged scene produced nothing in `on-change` mode, because the
  snapshot carried nothing that told a fresh inference from the frozen one,
  and nothing announced a GPIO edge at all. The device gives every trigger
  an id, answers it with the first frame admitted after it and keeps one
  entry per trigger; the node reads those entries with a cursor, so a result
  is never paired with the wrong trigger and two triggers in quick
  succession yield two messages. The message carries `trigger_id`,
  `trigger_source` (`trigger` or `gpio`) and the frame's `result_seq`. A
  trigger no frame answered within 5 s is reported on the badge and as a
  warning (devices from this release on).

- **examples**: new `face-access.json` — two-factor access control on a face
  recognition device: a badge reader (an **inject** node standing in for it)
  and the **detection** node (polled every second) both feed a function node that
  releases only when the badge holder's face is recognized above a minimum
  similarity within a few seconds of the badge → a core **trigger** node
  pulsing → the **gpio** node on pin 29. Import it from Import → Examples.
  Face recognition has no liveness check, so a face alone opens nothing.
- **detection**: the help and README document face recognition devices — the
  payload's `task` value `face`, one item per face whose `class_name` is the
  person's name (or `unknown`) and whose `confidence` is the similarity to
  that person, and `total` counting the faces in the frame. Passed through
  as-is; no code changes.

- **detection**: the help and README document classification devices — the
  payload's `task`, the single frame-class item without `bbox`, and the top-k
  under `candidates`. The node already passed them through; no code changes.
- **detection**: the help and README document segmentation devices — each
  item's `polygons` (its outline as rings of normalized vertices) and the
  payload's `polygons_truncated`. Passed through as-is; no code changes.

## 1.1.3 — 2026-09-22

- Require a badge beside the face in the access example.

## 1.1.2 — 2026-09-03

- The bundled `NOTICE` now names the scoped packageeq
  `@conecsa/node-red-contrib-conecsa-system-vision`. No functional changes.

## 1.1.1 — 2026-08-22

- Published under the `@conecsa` npm scope:
  `@conecsa/node-red-contrib-conecsa-system-vision`. README and install
  instructions updated; no code changes.

## 1.1.0 — 2026-08-22

First public release on npm.

- **Hub mode.** New `conecsa-hub` configuration node (host, port, API key,
  CA certificate upload, verify) holding the connection to a Conecsa hub's
  Developer API. Every node gained a **Hub** and a **Device** field; with both
  set, requests go to `https://<hub>:<port>/devices/<device>/api/...` carrying
  `X-Api-Key` and trusting the hub CA. Without a hub the nodes keep calling an
  api-gateway directly.
- **"Inference URL" is now "API endpoint"** (same stored property; existing
  flows keep their value). Read-only when a hub is selected.
- **Node type ids are prefixed** `conecsa-` (`conecsa-stats`,
  `conecsa-start-stop`, …) so they cannot collide with other packages. Palette
  labels are unchanged. Flows built with the unprefixed types (1.0.0, only ever
  shipped inside the device image) must be re-imported: export, replace the
  `"type"` values, import.
- HTTP error statuses (401, 403, 503, …) are now reported as node errors
  instead of being parsed as successful replies.
- `detection` tags its payload with the hub device id when no explicit
  device id is configured.
- License: Apache-2.0.

## 1.0.0

Internal release bundled in the Conecsa System Vision device image.
