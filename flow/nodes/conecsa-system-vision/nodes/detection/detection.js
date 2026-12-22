// SPDX-FileCopyrightText: 2026 Conecsa
//
// SPDX-License-Identifier: Apache-2.0

/**
 * @file detection node — per-class breakdown of the active detections.
 *   `on-change` or interval mode; can include the processed frame as base64.
 *   In `on-change` mode it reads every change the device filed since the last
 *   poll (the snapshot's `change_results`), so an object that is in the
 *   picture for less than a poll still yields its message.
 *   With "emit on trigger" it also emits the inference the device correlated
 *   with each trigger — the camera trigger being enabled or the GPIO trigger
 *   input going high — whatever the breakdown: exactly one outcome per
 *   trigger, read from the snapshot's `trigger_results` with a cursor.
 * @param {object} RED Node-RED runtime, injected when the node type registers.
 */
module.exports = function (RED) {
  "use strict";
  const { request, subscribeShared } = require("../../lib/http-client");
  const { initNode } = require("../../lib/node-base");

  // After a trigger event, interval mode polls this fast until the device has
  // resolved every trigger, for at most this long. The device expires an
  // unanswered trigger by itself (5 s), so the window only has to outlast it.
  const TRIGGER_POLL_MS = 300;
  const TRIGGER_POLL_WINDOW_MS = 8000;
  // Deadline of one snapshot request. Below the trigger window, so a device
  // that stops answering cannot keep a poll out past it.
  const REQUEST_TIMEOUT_MS = 5000;

  function DetectionNode(config) {
    const node = this;
    initNode(RED, node, config);

    node.mode = config.mode || "on-change";
    node.interval = (parseFloat(config.interval) || 5) * 1000;
    node.includeFrame = config.includeFrame !== false;
    node.emitOnTrigger = config.emitOnTrigger === true;

    // Optional device identity tag on the payload (node config, else — in hub
    // mode — the device this node addresses, else DEVICE_ID env). Leave empty
    // on a device to let the hub attribute records to the device it discovered
    // over mDNS, matched by the request's source IP. Avoid relying on the
    // container hostname here — it is not the device's host hostname.
    node.deviceId = (config.deviceId || node.device || process.env.DEVICE_ID || "").trim();


    let timer = null;
    let startTimer = null;
    let lastSignature = null;
    // On-change state on a device that keeps a change ledger: the last change
    // consumed, sent as `after_change` with every poll. Ids restart with the
    // device's inference service; `changeEpoch` tells when. Without a ledger
    // the node compares the snapshots it happens to see (`lastSignature`).
    let changeEpoch;
    let changeCursor = 0;
    // Frames already emitted, by `result_seq`: the snapshot this node started
    // from, and trigger results whose frame is also a change.
    let startSeq = 0;
    const triggerSeqs = new Set();
    // One snapshot request at a time, cancelled when the node closes: a slow
    // device must not stack polls, and a response that arrives after the node
    // was removed or redeployed must neither emit nor touch the badge.
    let closed = false;
    let inFlight = null;
    // A regular tick fell while a trigger poll was out: that response is
    // then handled as the regular poll too, so the tick is not lost.
    let regularDue = false;
    // "Emit on trigger" state. The device gives every trigger an id and
    // keeps one entry per trigger — the result of the frame admitted for it,
    // or `expired` — in a bounded window. `triggerCursor` is the last id this
    // node consumed; it is sent as `after_trigger` with every snapshot poll,
    // so two triggers before one poll still yield two messages and a result
    // is never paired with the wrong trigger. Ids restart with the device's
    // inference service: `triggerEpoch` tells when.
    let triggerEpoch;
    let triggerCursor = 0;
    let triggerUnsupportedWarned = false;
    // Fast poll in interval mode (see TRIGGER_POLL_MS): its timer, its local
    // monotonic deadline (never the wall clock — the hub steps the device's
    // clock) and the number of trigger events seen, to tell whether a poll
    // started after the last one.
    let triggerTimer = null;
    let triggerDeadline = 0;
    let triggerEvents = 0;
    let eventStream = null;

    function buildSignature(body) {
      const detections = Array.isArray(body && body.detections) ? body.detections : [];
      // Count detections by class + area label, ignoring confidence so the
      // signature stays stable frame-to-frame (used for on-change mode).
      const counts = {};
      for (const d of detections) {
        const cls = d && d.class_name ? d.class_name : "";
        const areaLabel = d && d.area && d.area.label ? d.area.label : "none";
        const key = `${cls}@${areaLabel}`;
        counts[key] = (counts[key] || 0) + 1;
      }
      const sortedCounts = {};
      for (const key of Object.keys(counts).sort()) {
        sortedCounts[key] = counts[key];
      }

      return JSON.stringify({
        detections: sortedCounts,
        total: body && typeof body.total === "number" ? body.total : 0,
        model: body && body.model ? body.model : "",
        acceleration_type: body && body.acceleration_type ? body.acceleration_type : "",
        runtime_type: body && body.runtime_type ? body.runtime_type : "",
      });
    }

    // `triggerPoll`: a fast poll started by a trigger event in interval mode —
    // it only collects trigger results and never emits on the regular path.
    function fetchSnapshot(triggerPoll) {
      if (closed) {
        return;
      }
      if (inFlight) {
        regularDue = regularDue || !triggerPoll;
        return;
      }
      const includeFrame = node.includeFrame ? "true" : "false";
      let path = `/api/v1/detections/snapshot?include_frame=${includeFrame}`;
      // The first poll only learns where the device's trigger ledger stands;
      // triggers that fired before this node started are not replayed.
      if (node.emitOnTrigger && triggerEpoch !== undefined) {
        path += `&after_trigger=${triggerCursor}`;
      }
      if (node.mode === "on-change" && changeEpoch !== undefined) {
        path += `&after_change=${changeCursor}`;
      }
      const eventsAtStart = triggerEvents;

      inFlight = request(node.target, "GET", path, null, (err, body) => {
        inFlight = null;
        if (regularDue) {
          regularDue = false;
          triggerPoll = false;
        }
        if (closed) {
          return;
        }
        if (err) {
          node.status({ fill: "red", shape: "ring", text: "error" });
          node.error("Detection snapshot failed: " + err.message);
          return;
        }

        let triggered = false;
        if (node.emitOnTrigger) {
          triggered = consumeTriggerResults(body, eventsAtStart);
        }
        // Never part of the regular payload: each entry was emitted (or
        // reported) on its own above.
        delete body.trigger_results;
        if (triggerPoll) {
          return;
        }

        if (node.mode === "on-change" && consumeChanges(body, triggered)) {
          return;
        }
        delete body.change_results;

        if (node.mode === "on-change") {
          const signature = buildSignature(body);
          if (signature === lastSignature) {
            return;
          }
          lastSignature = signature;
        }

        const { total, text } = describe(body);
        // A trigger outcome reported by this poll keeps the badge.
        if (!triggered) {
          node.status({
            fill: total > 0 ? "green" : "blue",
            shape: "dot",
            text,
          });
        }

        // Only emit when there is at least one detection.
        if (total <= 0) {
          return;
        }

        emit(body);
      }, { timeoutMs: REQUEST_TIMEOUT_MS });
    }

    // Emit the changes carried by a snapshot and advance the cursor. Returns
    // false when the snapshot itself is to be handled: on a device without a
    // change ledger, and on the first contact with one.
    function consumeChanges(body, triggered) {
      const epoch = body.change_epoch;
      if (epoch === undefined) {
        return false;
      }
      if (epoch !== changeEpoch) {
        const first = changeEpoch === undefined;
        changeEpoch = epoch;
        triggerSeqs.clear();
        if (first) {
          // Start from the present: the current state, then what follows it.
          changeCursor = body.latest_change_id || 0;
          startSeq = body.result_seq || 0;
          return false;
        }
        // The inference service restarted: all it holds is new to this node.
        changeCursor = 0;
        startSeq = 0;
        return true;
      }

      const changes = Array.isArray(body.change_results) ? body.change_results : [];
      for (const change of changes) {
        const id = change.change_id;
        if (typeof id !== "number" || id <= changeCursor) {
          continue;
        }
        if (id > changeCursor + 1) {
          node.warn(`${id - changeCursor - 1} detection change(s) were no longer available on the device`);
        }
        changeCursor = id;
        // Only emit when there is at least one detection, and once per frame.
        if (change.total > 0 && change.result_seq > startSeq && !triggerSeqs.has(change.result_seq)) {
          emit(change);
        }
      }
      if (!triggered) {
        const { total, text } = describe(body);
        node.status({ fill: total > 0 ? "green" : "blue", shape: "dot", text });
      }
      return true;
    }

    // Emit the trigger results carried by a snapshot and advance the cursor.
    // Returns whether this snapshot reported a trigger outcome.
    function consumeTriggerResults(body, eventsAtStart) {
      const epoch = body.trigger_epoch;
      if (epoch === undefined) {
        // A device that predates trigger correlation: say so instead of
        // guessing which result belongs to which trigger.
        if (!triggerUnsupportedWarned) {
          triggerUnsupportedWarned = true;
          node.warn("Emit on trigger needs a device that reports trigger results; update the device.");
        }
        stopTriggerPoll();
        return false;
      }
      const latest = typeof body.latest_trigger_id === "number" ? body.latest_trigger_id : 0;
      if (epoch !== triggerEpoch) {
        // First contact: start from the present. A new epoch later on means
        // the inference service restarted and its ids began again at 1 —
        // everything it holds is new to this node.
        triggerCursor = triggerEpoch === undefined ? latest : 0;
        triggerEpoch = epoch;
        if (triggerCursor < latest) {
          startTriggerPoll(false);
        }
        return false;
      }

      let reported = false;
      const results = Array.isArray(body.trigger_results) ? body.trigger_results : [];
      for (const result of results) {
        const id = result && result.trigger_id;
        // A slower overlapping poll may carry entries already consumed.
        if (typeof id !== "number" || id <= triggerCursor) {
          continue;
        }
        if (id > triggerCursor + 1) {
          // The device's bounded window moved past entries nobody read.
          node.warn(`${id - triggerCursor - 1} trigger result(s) were no longer available on the device`);
        }
        triggerCursor = id;
        reported = true;
        if (result.trigger_status === "ok") {
          // Emit even when the breakdown is unchanged (the scene may be
          // static) and even when it is empty — one message per trigger.
          lastSignature = buildSignature(result);
          triggerSeqs.add(result.result_seq);
          if (triggerSeqs.size > 64) {
            triggerSeqs.delete(triggerSeqs.values().next().value);
          }
          const { total, text } = describe(result);
          node.status({
            fill: total > 0 ? "green" : "blue",
            shape: "dot",
            text: "trigger: " + text,
          });
          emit(result);
        } else {
          // No frame was processed for this trigger in time (detection
          // stopped, no camera, the other trigger closed).
          node.status({ fill: "yellow", shape: "ring", text: "trigger: no result" });
          node.warn(`Trigger ${id} got no result (${result.trigger_status})`);
        }
      }

      if (triggerCursor < latest) {
        // Triggers still in the device's pipeline (or beyond this page).
        startTriggerPoll(false);
      } else if (eventsAtStart === triggerEvents) {
        // Caught up, and no trigger event arrived while this poll was out.
        stopTriggerPoll();
      }
      return reported;
    }

    // The status badge text for a snapshot and its result count.
    function describe(body) {
      const detections = Array.isArray(body.detections) ? body.detections : [];
      const total = body.total || 0;
      const classes = [...new Set(detections.map((d) => d && d.class_name).filter(Boolean))];
      const noArea = detections.filter((d) => !(d && d.area)).length;

      let text;
      if (total > 0) {
        text = `${total} obj (${classes.join(", ")})`;
        if (noArea > 0) {
          text += ` · ${noArea} no area`;
        }
      } else {
        text = "no detections";
      }
      return { total, text };
    }

    function emit(body) {
      // Tag the payload with the device identity for the hub (only when set;
      // otherwise the hub resolves the device by source IP).
      if (node.deviceId) {
        body.device_id = node.deviceId;
      }
      node.send({ payload: body });
    }

    function stopTriggerPoll() {
      if (triggerTimer) {
        clearInterval(triggerTimer);
        triggerTimer = null;
      }
    }

    // Results are pending on the device: collect them promptly. On-change
    // mode already polls this fast; interval mode needs its own timer, which
    // ends when the node has caught up or the window closes (the regular poll
    // still carries the cursor, so a late result is delivered, not lost).
    // `extend`: a trigger event restarts the window; results the device
    // still reports as pending only keep a running window going, so a device
    // that never resolves them cannot hold the fast poll open for good.
    function startTriggerPoll(extend) {
      if (extend || !triggerTimer) {
        triggerDeadline = performance.now() + TRIGGER_POLL_WINDOW_MS;
      }
      if (node.mode === "on-change" || triggerTimer) {
        return;
      }
      triggerTimer = setInterval(() => {
        if (performance.now() >= triggerDeadline) {
          stopTriggerPoll();
          node.status({ fill: "yellow", shape: "ring", text: "trigger: no result" });
          return;
        }
        fetchSnapshot(true);
      }, TRIGGER_POLL_MS);
      fetchSnapshot(true);
    }

    if (node.emitOnTrigger) {
      // The gateway publishes `trigger_changed` for every enable, whoever
      // requested it; the device publishes `gpio_trigger_changed` on every
      // edge of the trigger input while GPIO trigger mode is on. The events
      // only say "a trigger was opened, poll now": which result belongs to
      // which trigger is decided on the device, so a missed or late event
      // delays a message but cannot mispair or drop it. Both gates must be
      // open for frames to flow, so an edge while the camera trigger is
      // disabled yields an `expired` entry.
      eventStream = subscribeShared(node.target, "/api/v1/events/stream", {
        onEvent: (event) => {
          const data = event.data || {};
          if (
            (event.type === "trigger_changed" && data.trigger_enabled === true) ||
            (event.type === "gpio_trigger_changed" && data.active === true)
          ) {
            triggerEvents += 1;
            startTriggerPoll(true);
          }
        },
        onError: () => {
          node.status({ fill: "red", shape: "ring", text: "events unreachable" });
        },
      });
    }

    const pollInterval = node.mode === "on-change" ? 300 : node.interval;
    timer = setInterval(() => fetchSnapshot(false), pollInterval);
    startTimer = setTimeout(() => {
      startTimer = null;
      fetchSnapshot(false);
    }, 1000);

    node.on("close", function () {
      closed = true;
      if (startTimer) {
        clearTimeout(startTimer);
        startTimer = null;
      }
      if (timer) {
        clearInterval(timer);
        timer = null;
      }
      if (inFlight) {
        inFlight.abort();
        inFlight = null;
      }
      stopTriggerPoll();
      if (eventStream) {
        eventStream.close();
        eventStream = null;
      }
    });
  }

  RED.nodes.registerType("conecsa-detection", DetectionNode);
};
