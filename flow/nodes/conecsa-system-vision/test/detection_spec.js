// SPDX-FileCopyrightText: 2026 Conecsa
//
// SPDX-License-Identifier: Apache-2.0

"use strict";
const helper = require("node-red-node-test-helper");
const detectionNode = require("../nodes/detection/detection.js");
const { startMockGateway } = require("./_mock-gateway");

helper.init(require.resolve("node-red"));

describe("detection node", () => {
  let gw;

  beforeEach((done) => { helper.startServer(done); });
  afterEach(async () => {
    await helper.unload();
    await new Promise((r) => helper.stopServer(r));
    if (gw) await gw.close();
    gw = null;
  });

  it("emits the snapshot payload when there are detections", async () => {
    gw = await startMockGateway({
      "GET /api/v1/detections/snapshot": (req, res) =>
        res.end(
          JSON.stringify({
            total: 1,
            model: "yolo",
            detections: [{ class_name: "cap", area: { label: "zone-1" } }],
          })
        ),
    });
    const flow = [
      { id: "n1", type: "conecsa-detection", inferenceUrl: gw.url, mode: "on-change", includeFrame: false, wires: [["n2"]] },
      { id: "n2", type: "helper" },
    ];
    await helper.load(detectionNode, flow);
    const n2 = helper.getNode("n2");

    const msg = await new Promise((resolve) => n2.on("input", resolve));
    expect(msg.payload.total).toBe(1);
    expect(msg.payload.detections[0].class_name).toBe("cap");
  }, 8000);

  it("tags the payload with the configured device id", async () => {
    gw = await startMockGateway({
      "GET /api/v1/detections/snapshot": (req, res) =>
        res.end(JSON.stringify({ total: 1, model: "m", detections: [{ class_name: "cap" }] })),
    });
    const flow = [
      { id: "n1", type: "conecsa-detection", inferenceUrl: gw.url, mode: "on-change", deviceId: "cam-7", wires: [["n2"]] },
      { id: "n2", type: "helper" },
    ];
    await helper.load(detectionNode, flow);
    const n2 = helper.getNode("n2");

    const msg = await new Promise((resolve) => n2.on("input", resolve));
    expect(msg.payload.device_id).toBe("cam-7");
  }, 8000);

  it("does not emit when there are no detections", async () => {
    gw = await startMockGateway({
      "GET /api/v1/detections/snapshot": (req, res) =>
        res.end(JSON.stringify({ total: 0, model: "m", detections: [] })),
    });
    const flow = [
      { id: "n1", type: "conecsa-detection", inferenceUrl: gw.url, mode: "on-change", wires: [["n2"]] },
      { id: "n2", type: "helper" },
    ];
    await helper.load(detectionNode, flow);
    const n2 = helper.getNode("n2");

    let emitted = false;
    n2.on("input", () => (emitted = true));
    // Wait past the initial fetch (setTimeout 1s + 300ms poll) to be sure.
    await new Promise((r) => setTimeout(r, 1500));
    expect(emitted).toBe(false);
  }, 8000);

  it("passes a classification result through: one item without bbox, the task and the candidates", async () => {
    gw = await startMockGateway({
      "GET /api/v1/detections/snapshot": (req, res) =>
        res.end(
          JSON.stringify({
            task: "classify",
            total: 1,
            model: "pets.engine",
            detections: [{ class_name: "cat", confidence: 0.91, area: null, color: "#00ff00" }],
            candidates: [
              { class_id: 0, class_name: "cat", confidence: 0.91 },
              { class_id: 1, class_name: "dog", confidence: 0.09 },
            ],
          })
        ),
    });
    const flow = [
      { id: "n1", type: "conecsa-detection", inferenceUrl: gw.url, mode: "on-change", includeFrame: false, wires: [["n2"]] },
      { id: "n2", type: "helper" },
    ];
    await helper.load(detectionNode, flow);
    const n2 = helper.getNode("n2");

    const msg = await new Promise((resolve) => n2.on("input", resolve));
    expect(msg.payload.task).toBe("classify");
    expect(msg.payload.total).toBe(1);
    expect(msg.payload.detections).toHaveLength(1);
    expect(msg.payload.detections[0].bbox).toBeUndefined();
    expect(msg.payload.candidates.map((c) => c.class_name)).toEqual(["cat", "dog"]);
  }, 8000);

  it("passes a segmentation result through: each item keeps its outline", async () => {
    const ring = [
      [0.1, 0.2],
      [0.3, 0.2],
      [0.3, 0.4],
    ];
    gw = await startMockGateway({
      "GET /api/v1/detections/snapshot": (req, res) =>
        res.end(
          JSON.stringify({
            task: "segment",
            total: 1,
            model: "parts.engine",
            detections: [
              { class_name: "bolt", confidence: 0.88, area: null, color: "#ff0000", bbox: [0.1, 0.2, 0.3, 0.4], polygons: [ring] },
            ],
          })
        ),
    });
    const flow = [
      { id: "n1", type: "conecsa-detection", inferenceUrl: gw.url, mode: "on-change", includeFrame: false, wires: [["n2"]] },
      { id: "n2", type: "helper" },
    ];
    await helper.load(detectionNode, flow);
    const n2 = helper.getNode("n2");

    const msg = await new Promise((resolve) => n2.on("input", resolve));
    expect(msg.payload.task).toBe("segment");
    expect(msg.payload.detections[0].polygons).toEqual([ring]);
  }, 8000);
});

describe("detection node — polling lifecycle", () => {
  let gw;

  beforeEach((done) => { helper.startServer(done); });
  afterEach(async () => {
    await helper.unload();
    await new Promise((r) => helper.stopServer(r));
    if (gw) await gw.close();
    gw = null;
  });

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const body = JSON.stringify({ total: 1, model: "m", detections: [{ class_name: "cap" }] });

  async function load(extra) {
    const flow = [
      { id: "n1", type: "conecsa-detection", inferenceUrl: gw.url, mode: "on-change", includeFrame: false, ...extra, wires: [["n2"]] },
      { id: "n2", type: "helper" },
    ];
    await helper.load(detectionNode, flow);
    const received = [];
    helper.getNode("n2").on("input", (msg) => received.push(msg));
    return received;
  }

  it("does not poll after the node closes before its first poll", async () => {
    gw = await startMockGateway({ "GET /api/v1/detections/snapshot": (req, res) => res.end(body) });
    await load({ mode: "interval", interval: "30" });
    await helper.unload(); // before the 1 s start-up poll
    await sleep(1300);
    expect(gw.requests).toHaveLength(0);
  }, 8000);

  it("drops a response that arrives after the node closed", async () => {
    const pending = [];
    gw = await startMockGateway({ "GET /api/v1/detections/snapshot": (req, res) => pending.push(res) });
    const received = await load();
    await sleep(1200); // the poll is out, the device has not answered
    expect(pending.length).toBeGreaterThan(0);
    const n1 = helper.getNode("n1");
    const statuses = [];
    n1.status = (s) => statuses.push(s);
    await helper.unload();
    pending.forEach((res) => res.end(body));
    await sleep(300);
    expect(received).toHaveLength(0);
    expect(statuses).toHaveLength(0);
  }, 8000);

  it("keeps one poll out at a time while the device is slow", async () => {
    let open = 0;
    let peak = 0;
    gw = await startMockGateway({
      "GET /api/v1/detections/snapshot": (req, res) => {
        open += 1;
        peak = Math.max(peak, open);
        setTimeout(() => {
          open -= 1;
          res.end(body);
        }, 1000); // three poll periods
      },
    });
    const received = await load();
    await sleep(3300);
    expect(peak).toBe(1);
    expect(received.length).toBeGreaterThan(0);
  }, 8000);
});

describe("detection node — changes between polls", () => {
  let gw;

  beforeEach((done) => { helper.startServer(done); });
  afterEach(async () => {
    await helper.unload();
    await new Promise((r) => helper.stopServer(r));
    if (gw) await gw.close();
    gw = null;
  });

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const empty = { total: 0, detections: [] };
  const cap = { total: 1, detections: [{ class_name: "cap", area: null }] };

  // A device with a change ledger: `see()` finishes a frame that changed the
  // breakdown, the way the inference service files it.
  function mockDevice() {
    const state = { epoch: "c1", seq: 1, changes: [], latest: 0, body: empty, extra: {} };
    const see = (body) => {
      state.seq += 1;
      state.latest += 1;
      state.body = body;
      state.changes.push({ change_id: state.latest, model: "m", result_seq: state.seq, frame: null, ...body });
      return state.seq;
    };
    const routes = {
      "GET /api/v1/detections/snapshot": (req, res) => {
        const after = new URL(req.url, "http://x").searchParams.get("after_change");
        const body = { model: "m", result_seq: state.seq, ...state.body, ...state.extra, change_epoch: state.epoch, latest_change_id: state.latest };
        if (after !== null) body.change_results = state.changes.filter((c) => c.change_id > Number(after));
        res.end(JSON.stringify(body));
      },
    };
    return { state, see, routes };
  }

  async function load(extra) {
    const flow = [
      { id: "n1", type: "conecsa-detection", inferenceUrl: gw.url, mode: "on-change", includeFrame: false, deviceId: "cam-7", ...extra, wires: [["n2"]] },
      { id: "n2", type: "helper" },
    ];
    await helper.load(detectionNode, flow);
    const received = [];
    helper.getNode("n2").on("input", (msg) => received.push(msg.payload));
    await sleep(1400); // the start-up poll and one more
    return received;
  }

  it("emits an object that came and went between two polls", async () => {
    const device = mockDevice();
    gw = await startMockGateway(device.routes);
    const received = await load();
    const seq = device.see(cap);
    device.see(empty);
    await sleep(800);
    expect(received).toHaveLength(1);
    expect(received[0].result_seq).toBe(seq);
    expect(received[0].detections[0].class_name).toBe("cap");
    expect(received[0].device_id).toBe("cam-7");
    expect(received[0].change_results).toBeUndefined();
  }, 8000);

  it("emits two equal objects in a row as two messages, in order", async () => {
    const device = mockDevice();
    gw = await startMockGateway(device.routes);
    const received = await load();
    const first = device.see(cap);
    device.see(empty);
    const second = device.see(cap);
    await sleep(800);
    expect(received.map((p) => p.result_seq)).toEqual([first, second]);
  }, 8000);

  it("emits what is already in the picture once, and nothing older", async () => {
    const device = mockDevice();
    device.see(cap);
    device.see(empty);
    const now = device.see(cap);
    gw = await startMockGateway(device.routes);
    const received = await load();
    await sleep(700);
    expect(received.map((p) => p.result_seq)).toEqual([now]);
  }, 8000);

  it("reads everything again after the inference service restarts", async () => {
    const device = mockDevice();
    for (let i = 0; i < 5; i += 1) device.see(empty);
    gw = await startMockGateway(device.routes);
    const received = await load();
    Object.assign(device.state, { epoch: "c2", seq: 0, latest: 0, changes: [] });
    const seq = device.see(cap);
    device.see(empty);
    await sleep(1000);
    expect(received.map((p) => p.result_seq)).toEqual([seq]);
  }, 8000);

  it("does not repeat a trigger's frame that is also a change", async () => {
    const device = mockDevice();
    Object.assign(device.state.extra, { trigger_epoch: "e1", latest_trigger_id: 0 });
    gw = await startMockGateway(device.routes);
    const received = await load({ emitOnTrigger: true });
    const seq = device.see(cap);
    Object.assign(device.state.extra, {
      latest_trigger_id: 1,
      trigger_results: [{ trigger_id: 1, trigger_source: "gpio", trigger_status: "ok", model: "m", result_seq: seq, ...cap }],
    });
    await sleep(800);
    expect(received).toHaveLength(1);
    expect(received[0].trigger_id).toBe(1);
  }, 8000);
});

describe("detection node — emit on trigger", () => {
  let gw;

  beforeEach((done) => { helper.startServer(done); });
  afterEach(async () => {
    await helper.unload();
    await new Promise((r) => helper.stopServer(r));
    if (gw) await gw.close();
    gw = null;
  });

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  const cap = { total: 1, detections: [{ class_name: "cap", area: null }] };

  // A device with a trigger ledger. `state.snapshot` is the latest-value
  // snapshot; `fire()` opens a trigger and `resolve()` files its outcome, the
  // way the inference service does once the admitted frame finishes.
  function mockDevice(snapshot) {
    const state = { snapshot, epoch: "e1", latest: 0, results: [] };
    return {
      state,
      fire() {
        state.latest += 1;
        return state.latest;
      },
      resolve(id, result) {
        state.results.push({ trigger_id: id, trigger_source: "trigger", ...result });
        state.results.sort((x, y) => x.trigger_id - y.trigger_id);
      },
      routes: {
        "GET /api/v1/detections/snapshot": (req, res) => {
          const after = new URL(req.url, "http://x").searchParams.get("after_trigger");
          const body = { model: "m", ...state.snapshot, trigger_epoch: state.epoch, latest_trigger_id: state.latest };
          if (after !== null) {
            body.trigger_results = state.results.filter((r) => r.trigger_id > Number(after));
          }
          res.end(JSON.stringify(body));
        },
      },
    };
  }

  const ok = (result_seq, extra) => ({ trigger_status: "ok", model: "m", result_seq, ...cap, ...extra });

  async function loadFlow(extra) {
    const flow = [
      { id: "n1", type: "conecsa-detection", inferenceUrl: gw.url, mode: "on-change", includeFrame: false, emitOnTrigger: true, ...extra, wires: [["n2"]] },
      { id: "n2", type: "helper" },
    ];
    await helper.load(detectionNode, flow);
    const received = [];
    helper.getNode("n2").on("input", (msg) => received.push(msg));
    return received;
  }

  // Push one event down the node's SSE subscription.
  async function pushEvent(event) {
    const deadline = Date.now() + 2000;
    while (gw.sseClients.length === 0 && Date.now() < deadline) await sleep(20);
    expect(gw.sseClients.length).toBe(1);
    gw.sseClients[0].write("data: " + JSON.stringify(event) + "\n\n");
    await sleep(50);
  }

  // The gateway publishes this for every enable, whoever asked for it.
  function enableEvent(trigger_id) {
    return pushEvent({ type: "trigger_changed", keys: ["trigger"], data: { trigger_enabled: true, trigger_id } });
  }

  // The device publishes this on every edge of the GPIO trigger input.
  function gpioEdge(active, trigger_id) {
    return pushEvent({ type: "gpio_trigger_changed", keys: [], data: { active, trigger_id } });
  }

  it("emits the result correlated with the trigger even when the scene is unchanged", async () => {
    const device = mockDevice({ ...cap, result_seq: 1 });
    gw = await startMockGateway(device.routes);
    const received = await loadFlow();
    await sleep(1500);
    expect(received).toHaveLength(1);

    const id = device.fire();
    await enableEvent(id);
    device.resolve(id, ok(2)); // the same object, freshly inferred
    await sleep(800);
    expect(received).toHaveLength(2);
    expect(received[1].payload.trigger_id).toBe(id);
    expect(received[1].payload.result_seq).toBe(2);
    expect(received[1].payload.detections[0].class_name).toBe("cap");
    expect(received[1].payload.trigger_results).toBeUndefined();
  }, 8000);

  it("does not take a newer snapshot for the trigger's result", async () => {
    // The snapshot moves on (a frame admitted before the trigger finishes,
    // then the stream continues) while the trigger is still in the pipeline.
    const device = mockDevice({ total: 0, detections: [], result_seq: 1 });
    gw = await startMockGateway(device.routes);
    const received = await loadFlow();
    await sleep(1300);

    const id = device.fire();
    await enableEvent(id);
    device.state.snapshot.result_seq = 2;
    await sleep(700);
    expect(received).toHaveLength(0);

    device.resolve(id, ok(3));
    device.state.snapshot.result_seq = 9;
    await sleep(700);
    expect(received).toHaveLength(1);
    expect(received[0].payload.result_seq).toBe(3);
  }, 8000);

  it("emits one message per trigger when two fire before a poll completes", async () => {
    const device = mockDevice({ total: 0, detections: [], result_seq: 1 });
    gw = await startMockGateway(device.routes);
    const received = await loadFlow();
    await sleep(1300);

    const first = device.fire();
    const second = device.fire();
    device.resolve(first, ok(2));
    device.resolve(second, ok(3));
    await gpioEdge(true, first);
    await gpioEdge(true, second);
    await sleep(800);
    expect(received.map((m) => m.payload.trigger_id)).toEqual([first, second]);
    expect(received.map((m) => m.payload.result_seq)).toEqual([2, 3]);
  }, 8000);

  it("does not replay triggers that fired before the node started", async () => {
    const device = mockDevice({ total: 0, detections: [], result_seq: 0 });
    const old = device.fire();
    device.resolve(old, ok(1));
    gw = await startMockGateway(device.routes);
    const received = await loadFlow();
    await sleep(1800);
    expect(received).toHaveLength(0);
  }, 8000);

  it("emits nothing and reports it when the trigger expires", async () => {
    const device = mockDevice({ ...cap, result_seq: 1 });
    gw = await startMockGateway(device.routes);
    const received = await loadFlow();
    await sleep(1500);
    expect(received).toHaveLength(1);

    const id = device.fire();
    await enableEvent(id);
    device.resolve(id, { trigger_status: "expired" });
    await sleep(800);
    expect(received).toHaveLength(1);
  }, 8000);

  it("emits an empty result after the trigger", async () => {
    const device = mockDevice({ total: 0, detections: [], result_seq: 1 });
    gw = await startMockGateway(device.routes);
    const received = await loadFlow();
    await sleep(1500);
    expect(received).toHaveLength(0);

    const id = device.fire();
    await enableEvent(id);
    device.resolve(id, ok(2, { total: 0, detections: [] }));
    await sleep(800);
    expect(received).toHaveLength(1);
    expect(received[0].payload.total).toBe(0);
    expect(received[0].payload.detections).toEqual([]);
  }, 8000);

  it("catches the result in interval mode without waiting for the interval", async () => {
    const device = mockDevice({ ...cap, result_seq: 1 });
    gw = await startMockGateway(device.routes);
    const received = await loadFlow({ mode: "interval", interval: "5" });
    await sleep(1500);
    expect(received).toHaveLength(1);

    const id = device.fire();
    await gpioEdge(true, id);
    await sleep(400); // still in the device's pipeline: keep polling
    device.resolve(id, ok(2));
    await sleep(800);
    expect(received).toHaveLength(2);
    expect(received[1].payload.result_seq).toBe(2);

    // Caught up: the fast poll stops.
    await sleep(400);
    const before = gw.requests.length;
    await sleep(900);
    expect(gw.requests.length).toBe(before);
  }, 8000);

  it("starts over when the device's ledger restarts", async () => {
    const device = mockDevice({ total: 0, detections: [], result_seq: 1 });
    for (let i = 0; i < 5; i++) device.fire();
    gw = await startMockGateway(device.routes);
    const received = await loadFlow();
    await sleep(1300);

    // The inference service restarted: ids begin again at 1.
    device.state.epoch = "e2";
    device.state.latest = 0;
    device.state.results = [];
    const id = device.fire();
    device.resolve(id, ok(1));
    await sleep(900);
    expect(received.map((m) => m.payload.trigger_id)).toEqual([1]);
  }, 8000);

  it("ignores a falling edge of the GPIO trigger", async () => {
    const device = mockDevice({ ...cap, result_seq: 1 });
    gw = await startMockGateway(device.routes);
    const received = await loadFlow({ mode: "interval", interval: "5" });
    await sleep(1500);
    const before = gw.requests.length;

    await gpioEdge(false);
    await sleep(700);
    expect(gw.requests.length).toBe(before);
    expect(received).toHaveLength(1);
  }, 8000);

  it("warns instead of guessing on a device without trigger results", async () => {
    gw = await startMockGateway({
      "GET /api/v1/detections/snapshot": (req, res) =>
        res.end(JSON.stringify({ model: "m", ...cap, result_seq: 1 })),
    });
    const received = await loadFlow();
    await sleep(1500);
    await enableEvent(1);
    await sleep(600);
    expect(received).toHaveLength(1); // the regular on-change message only
  }, 8000);

  it("follows the event stream only when the option is set", async () => {
    const device = mockDevice({ total: 0, detections: [], result_seq: 1 });
    gw = await startMockGateway(device.routes);
    await loadFlow({ emitOnTrigger: false });
    await sleep(500);
    expect(gw.requests.some((r) => r.path === "/api/v1/events/stream")).toBe(false);
    expect(gw.requests.some((r) => r.url.includes("after_trigger"))).toBe(false);
  }, 8000);
});
