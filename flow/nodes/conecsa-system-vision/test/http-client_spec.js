// SPDX-FileCopyrightText: 2026 Conecsa
//
// SPDX-License-Identifier: Apache-2.0

"use strict";
const http = require("http");
const { request, subscribeSSE, subscribeShared, inferenceBaseUrl, normalizeTarget } = require("../lib/http-client");
const { startMockHub } = require("./_mock-hub");

/** Start a throwaway HTTP server on an ephemeral port; resolves with {url, close}. */
function startServer(handler) {
  return new Promise((resolve) => {
    const server = http.createServer(handler);
    server.listen(0, "127.0.0.1", () => {
      const { port } = server.address();
      resolve({
        url: `http://127.0.0.1:${port}`,
        close: () => new Promise((r) => server.close(r)),
      });
    });
  });
}

describe("inferenceBaseUrl", () => {
  const savedEnv = process.env.INFERENCE_URL;
  afterEach(() => {
    if (savedEnv === undefined) delete process.env.INFERENCE_URL;
    else process.env.INFERENCE_URL = savedEnv;
  });

  test("explicit per-node url wins", () => {
    process.env.INFERENCE_URL = "http://env:5000";
    expect(inferenceBaseUrl({ inferenceUrl: "http://node:9000" })).toBe(
      "http://node:9000"
    );
  });

  test("trims whitespace on explicit url", () => {
    expect(inferenceBaseUrl({ inferenceUrl: "  http://node:9000  " })).toBe(
      "http://node:9000"
    );
  });

  test("falls back to INFERENCE_URL env", () => {
    process.env.INFERENCE_URL = "http://env:5000";
    expect(inferenceBaseUrl({})).toBe("http://env:5000");
    expect(inferenceBaseUrl(null)).toBe("http://env:5000");
  });

  test("falls back to the api-gateway default", () => {
    delete process.env.INFERENCE_URL;
    expect(inferenceBaseUrl({})).toBe("http://api-gateway:5000");
    expect(inferenceBaseUrl({ inferenceUrl: "   " })).toBe(
      "http://api-gateway:5000"
    );
  });
});

describe("request", () => {
  // Two, three and four bytes in UTF-8.
  test.each(["é", "€", "😀"])("a reply split inside %s arrives intact", async (char) => {
    const text = `a${char}b`;
    const split = async (status, body, at) => {
      const bytes = Buffer.from(JSON.stringify(body));
      const server = await startServer((req, res) => {
        res.statusCode = status;
        res.write(bytes.subarray(0, at));
        // Later, so the halves arrive as two chunks.
        setTimeout(() => res.end(bytes.subarray(at)), 20);
      });
      try {
        return await new Promise((resolve) =>
          request(server.url, "GET", "/", null, (err, b) => resolve(err ? err.message : b))
        );
      } finally {
        await server.close();
      }
    };
    const width = Buffer.byteLength(char);
    for (let at = 1; at < width; at++) {
      const start = (body) => Buffer.from(JSON.stringify(body)).indexOf(char);
      const ok = { name: text };
      expect(await split(200, ok, start(ok) + at)).toEqual(ok);
      const bad = { error: text };
      expect(await split(500, bad, start(bad) + at)).toBe(`HTTP 500: ${text}`);
    }
  });

  test("GET parses the JSON response body", async () => {
    const server = await startServer((req, res) => {
      res.setHeader("Content-Type", "application/json");
      res.end(JSON.stringify({ ok: true, path: req.url }));
    });
    try {
      const body = await new Promise((resolve, reject) =>
        request(server.url, "GET", "/api/v1/status", null, (err, b) =>
          err ? reject(err) : resolve(b)
        )
      );
      expect(body).toEqual({ ok: true, path: "/api/v1/status" });
    } finally {
      await server.close();
    }
  });

  test("POST sends a JSON body with Content-Type and source header", async () => {
    let received;
    const server = await startServer((req, res) => {
      let data = "";
      req.on("data", (c) => (data += c));
      req.on("end", () => {
        received = {
          method: req.method,
          contentType: req.headers["content-type"],
          source: req.headers["x-conecsa-source"],
          body: JSON.parse(data),
        };
        res.end(JSON.stringify({ threshold: 0.6 }));
      });
    });
    try {
      const body = await new Promise((resolve, reject) =>
        request(
          server.url,
          "POST",
          "/api/v1/threshold",
          { threshold: 0.6 },
          (err, b) => (err ? reject(err) : resolve(b)),
          { source: "node-red:abc" }
        )
      );
      expect(body).toEqual({ threshold: 0.6 });
      expect(received.method).toBe("POST");
      expect(received.contentType).toBe("application/json");
      expect(received.source).toBe("node-red:abc");
      expect(received.body).toEqual({ threshold: 0.6 });
    } finally {
      await server.close();
    }
  });

  test("strips a trailing slash from the base url", async () => {
    const server = await startServer((req, res) => {
      res.end(JSON.stringify({ url: req.url }));
    });
    try {
      const body = await new Promise((resolve, reject) =>
        request(server.url + "/", "GET", "/x", null, (err, b) =>
          err ? reject(err) : resolve(b)
        )
      );
      expect(body.url).toBe("/x"); // not "//x"
    } finally {
      await server.close();
    }
  });

  test("invalid JSON yields an error", async () => {
    const server = await startServer((req, res) => res.end("not json"));
    try {
      const err = await new Promise((resolve) =>
        request(server.url, "GET", "/x", null, (e) => resolve(e))
      );
      expect(err).toBeInstanceOf(Error);
    } finally {
      await server.close();
    }
  });

  test("connection failure invokes the error callback", async () => {
    // Nothing listening on this port.
    const err = await new Promise((resolve) =>
      request("http://127.0.0.1:1", "GET", "/x", null, (e) => resolve(e))
    );
    // Node system errors can cross the jest vm realm, so assert on shape rather
    // than `instanceof Error`.
    expect(err).toBeTruthy();
    expect(typeof err.message).toBe("string");
    expect(err.code).toBeDefined(); // e.g. ECONNREFUSED
  });
});

describe("subscribeSSE", () => {
  test("parses data lines and forwards parsed JSON events", async () => {
    const server = await startServer((req, res) => {
      res.writeHead(200, { "Content-Type": "text/event-stream" });
      res.write(": heartbeat comment\n\n");
      res.write('data: {"type":"a","n":1}\n\n');
      res.write('data: {"type":"b","n":2}\n\n');
    });
    try {
      const events = [];
      const handle = await new Promise((resolve) => {
        const h = subscribeSSE(server.url, "/stream", {
          onEvent: (ev) => {
            events.push(ev);
            if (events.length === 2) resolve(h);
          },
        });
      });
      handle.close();
      expect(events).toEqual([
        { type: "a", n: 1 },
        { type: "b", n: 2 },
      ]);
    } finally {
      await server.close();
    }
  });

  test("reports an error for a non-200 status", async () => {
    const server = await startServer((req, res) => {
      res.writeHead(500);
      res.end();
    });
    try {
      const err = await new Promise((resolve) => {
        const h = subscribeSSE(server.url, "/stream", {
          onError: (e) => {
            h.close();
            resolve(e);
          },
          reconnectMs: 50,
        });
      });
      expect(err).toBeInstanceOf(Error);
      expect(err.message).toMatch(/status 500/);
    } finally {
      await server.close();
    }
  });
});

describe("request — deadline and abort", () => {
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  test("a device that never answers ends in a timeout error, once", async () => {
    const server = await startServer(() => {}); // accepts, says nothing
    try {
      const calls = [];
      await new Promise((resolve) => {
        request(server.url, "GET", "/slow", null, (err, body) => {
          calls.push([err, body]);
          resolve();
        }, { timeoutMs: 100 });
      });
      await sleep(100);
      expect(calls).toHaveLength(1);
      expect(calls[0][0].code).toBe("ETIMEDOUT");
    } finally {
      await server.close();
    }
  });

  test("an aborted request never calls back", async () => {
    const held = [];
    const server = await startServer((req, res) => held.push(res));
    try {
      const calls = [];
      const handle = request(server.url, "GET", "/slow", null, (...args) => calls.push(args));
      await sleep(100);
      handle.abort();
      handle.abort();
      held.forEach((res) => res.end("{}"));
      await sleep(100);
      expect(calls).toHaveLength(0);
    } finally {
      await server.close();
    }
  });

  test("a prompt answer is delivered and leaves no timer behind", async () => {
    const server = await startServer((req, res) => res.end('{"ok":true}'));
    try {
      const body = await new Promise((resolve, reject) =>
        request(server.url, "GET", "/x", null, (err, parsed) => (err ? reject(err) : resolve(parsed)), { timeoutMs: 60000 }),
      );
      expect(body).toEqual({ ok: true });
    } finally {
      await server.close();
    }
  });
});

describe("subscribeShared", () => {
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  // An SSE endpoint that opens with a snapshot and keeps every client.
  async function sseServer() {
    const clients = [];
    const server = await startServer((req, res) => {
      res.writeHead(200, { "Content-Type": "text/event-stream" });
      res.write('data: {"type":"state_snapshot","version":1}\n\n');
      clients.push(res);
      req.on("close", () => clients.splice(clients.indexOf(res), 1));
    });
    return { server, clients, push: (ev) => clients.forEach((c) => c.write("data: " + JSON.stringify(ev) + "\n\n")) };
  }

  test("any number of subscribers to one target and path share one connection", async () => {
    const { server, clients, push } = await sseServer();
    const seen = [[], [], []];
    const handles = seen.map((events) =>
      subscribeShared(server.url, "/api/v1/events/stream", { onEvent: (ev) => events.push(ev.type) }),
    );
    try {
      await sleep(150);
      expect(clients).toHaveLength(1);
      push({ type: "trigger_changed" });
      await sleep(100);
      expect(seen).toEqual(Array(3).fill(["state_snapshot", "trigger_changed"]));
    } finally {
      handles.forEach((h) => h.close());
      await sleep(50);
      expect(clients).toHaveLength(0);
      await server.close();
    }
  });

  test("a late subscriber is seeded with the snapshot the stream opened with", async () => {
    const { server, clients, push } = await sseServer();
    const first = subscribeShared(server.url, "/api/v1/events/stream", { onEvent: () => {} });
    await sleep(150);
    push({ type: "gpio_changed" });
    await sleep(50);
    const late = [];
    const second = subscribeShared(server.url, "/api/v1/events/stream", { onEvent: (ev) => late.push(ev.type) });
    await sleep(50);
    expect(late).toEqual(["state_snapshot"]);
    expect(clients).toHaveLength(1);
    first.close();
    second.close();
    await server.close();
  });

  test("the connection stays open until the last subscriber leaves, then reopens on demand", async () => {
    const { server, clients } = await sseServer();
    const a = subscribeShared(server.url, "/api/v1/events/stream", { onEvent: () => {} });
    const b = subscribeShared(server.url, "/api/v1/events/stream", { onEvent: () => {} });
    await sleep(150);
    a.close();
    a.close(); // closing twice must not release the other subscriber's stream
    await sleep(50);
    expect(clients).toHaveLength(1);
    b.close();
    await sleep(50);
    expect(clients).toHaveLength(0);
    const c = subscribeShared(server.url, "/api/v1/events/stream", { onEvent: () => {} });
    await sleep(150);
    expect(clients).toHaveLength(1);
    c.close();
    await server.close();
  });

  test("different paths, targets or credentials do not share", async () => {
    const { server, clients } = await sseServer();
    const handles = [
      subscribeShared(server.url, "/api/v1/events/stream", { onEvent: () => {} }),
      subscribeShared(server.url, "/api/v1/stats/stream", { onEvent: () => {} }),
      subscribeShared({ baseUrl: server.url, headers: { "X-Api-Key": "dummy-key" } }, "/api/v1/events/stream", { onEvent: () => {} }),
    ];
    await sleep(150);
    expect(clients).toHaveLength(3);
    handles.forEach((h) => h.close());
    await server.close();
  });

  test("one subscriber's failing handler does not starve the others", async () => {
    const { server, push } = await sseServer();
    const errors = [];
    const good = [];
    const bad = subscribeShared(server.url, "/api/v1/events/stream", {
      onEvent: () => {
        throw new Error("handler bug");
      },
      onError: (e) => errors.push(e.message),
    });
    const ok = subscribeShared(server.url, "/api/v1/events/stream", { onEvent: (ev) => good.push(ev.type) });
    await sleep(150);
    push({ type: "models_changed" });
    await sleep(100);
    expect(good).toEqual(["state_snapshot", "models_changed"]);
    expect(errors.length).toBeGreaterThan(0);
    bad.close();
    ok.close();
    await server.close();
  });
});

describe("request — HTTP error statuses", () => {
  test("a non-2xx JSON reply is an error carrying the status and body", async () => {
    const server = await startServer((req, res) => {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "invalid API key" }));
    });
    try {
      const err = await new Promise((resolve) =>
        request(server.url, "GET", "/devices", null, (e) => resolve(e))
      );
      expect(err).toBeInstanceOf(Error);
      expect(err.message).toBe("HTTP 401: invalid API key");
      expect(err.statusCode).toBe(401);
      expect(err.body).toEqual({ error: "invalid API key" });
    } finally {
      await server.close();
    }
  });

  test("a non-2xx non-JSON reply still reports the status", async () => {
    const server = await startServer((req, res) => {
      res.writeHead(502);
      res.end("<html>bad gateway</html>");
    });
    try {
      const err = await new Promise((resolve) =>
        request(server.url, "GET", "/x", null, (e) => resolve(e))
      );
      expect(err.message).toBe("HTTP 502");
      expect(err.statusCode).toBe(502);
    } finally {
      await server.close();
    }
  });
});

describe("normalizeTarget", () => {
  test("wraps a string base URL", () => {
    expect(normalizeTarget("http://a:1")).toEqual({ baseUrl: "http://a:1", headers: {}, tls: null });
  });
  test("keeps a target object and defaults its optional parts", () => {
    expect(normalizeTarget({ baseUrl: "https://h:8443/devices/d" })).toEqual({
      baseUrl: "https://h:8443/devices/d", headers: {}, tls: null,
    });
  });
  test("rejects anything else", () => {
    expect(() => normalizeTarget({})).toThrow(TypeError);
    expect(() => normalizeTarget(null)).toThrow(TypeError);
  });
});

describe("target objects over HTTPS (hub mode)", () => {
  let hub;
  afterEach(async () => {
    if (hub) await hub.close();
    hub = null;
  });

  function target(overrides = {}) {
    return Object.assign(
      {
        baseUrl: `${hub.url}/devices/conecsa-084936`,
        headers: { "X-Api-Key": hub.apiKey },
        tls: { ca: hub.ca, rejectUnauthorized: true },
      },
      overrides
    );
  }

  test("request sends the standing headers and trusts the hub CA", async () => {
    hub = await startMockHub({
      routes: { "GET /api/v1/status": (req, res) => res.end(JSON.stringify({ is_running: true })) },
    });
    const body = await new Promise((resolve, reject) =>
      request(target(), "GET", "/api/v1/status", null, (e, b) => (e ? reject(e) : resolve(b)), {
        source: "node-red:n1",
      })
    );
    expect(body).toEqual({ is_running: true });
    expect(hub.requests[0].path).toBe("/devices/conecsa-084936/api/v1/status");
    expect(hub.requests[0].apiKey).toBe(hub.apiKey);
    expect(hub.requests[0].headers["x-conecsa-source"]).toBe("node-red:n1");
  });

  test("verification fails against an unrelated CA or no CA", async () => {
    hub = await startMockHub();
    for (const tls of [{ ca: hub.otherCa, rejectUnauthorized: true }, { rejectUnauthorized: true }]) {
      const err = await new Promise((resolve) =>
        request(target({ tls }), "GET", "/api/v1/status", null, (e) => resolve(e))
      );
      expect(err).toBeTruthy();
      expect(err.code).toMatch(/SELF_SIGNED|UNABLE_TO_VERIFY|DEPTH_ZERO|CERT/);
    }
    expect(hub.requests).toHaveLength(0);
  });

  test("rejectUnauthorized:false connects without a CA", async () => {
    hub = await startMockHub({
      routes: { "GET /api/v1/status": (req, res) => res.end(JSON.stringify({ ok: 1 })) },
    });
    const body = await new Promise((resolve, reject) =>
      request(target({ tls: { rejectUnauthorized: false } }), "GET", "/api/v1/status", null, (e, b) =>
        e ? reject(e) : resolve(b)
      )
    );
    expect(body).toEqual({ ok: 1 });
  });

  test("a wrong key is a 401 error, not a parsed body", async () => {
    hub = await startMockHub();
    const err = await new Promise((resolve) =>
      request(target({ headers: { "X-Api-Key": "wrong-key-for-this-test" } }), "GET", "/api/v1/status", null, (e) =>
        resolve(e)
      )
    );
    expect(err.statusCode).toBe(401);
    expect(err.message).toMatch(/invalid API key/);
  });

  test("subscribeSSE carries the headers and TLS settings too", async () => {
    let sseRes;
    hub = await startMockHub({
      routes: {
        "GET /api/v1/events/stream": (req, res) => {
          res.writeHead(200, { "Content-Type": "text/event-stream" });
          sseRes = res;
          res.write('data: {"type":"state_snapshot"}\n\n');
        },
      },
    });
    const handle = await new Promise((resolve) => {
      const h = subscribeSSE(target(), "/api/v1/events/stream", {
        onEvent: (ev) => {
          expect(ev).toEqual({ type: "state_snapshot" });
          resolve(h);
        },
      });
    });
    handle.close();
    expect(sseRes).toBeDefined();
    expect(hub.requests[0].apiKey).toBe(hub.apiKey);
    expect(hub.requests[0].path).toBe("/devices/conecsa-084936/api/v1/events/stream");
  });
});
