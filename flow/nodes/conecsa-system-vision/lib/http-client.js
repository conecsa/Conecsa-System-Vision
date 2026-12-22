// SPDX-FileCopyrightText: 2026 Conecsa
//
// SPDX-License-Identifier: Apache-2.0

"use strict";
const http = require("http");
const https = require("https");

// Default base URL of the api-gateway, the device's HTTP surface. Single source
// of truth for every node.
const DEFAULT_INFERENCE_URL = "http://api-gateway:5000";

/**
 * Resolve the direct API base URL for a node (no hub involved).
 *
 * Precedence: an explicit per-node `inferenceUrl` (the "API endpoint" field in
 * the editor) → the `INFERENCE_URL` environment variable → the api-gateway
 * default. This lets the whole on-device deployment be repointed with one env
 * var instead of editing every node.
 *
 * @param {object} config - the node config (may carry `inferenceUrl`)
 * @returns {string} base URL, e.g. "http://api-gateway:5000"
 */
function inferenceBaseUrl(config) {
  const explicit = config && config.inferenceUrl && String(config.inferenceUrl).trim();
  return explicit || process.env.INFERENCE_URL || DEFAULT_INFERENCE_URL;
}

/**
 * A request target is either a plain base URL string (direct mode) or an
 * object describing how to reach the API through a hub:
 *
 *   { baseUrl: "https://hub:8443/devices/<id>",
 *     headers: { "X-Api-Key": "..." },          // merged into every request
 *     tls:     { ca: "<PEM>", rejectUnauthorized: true } }
 *
 * @param {string|object} target
 * @returns {{ baseUrl: string, headers: object, tls: object|null }}
 */
function normalizeTarget(target) {
  if (typeof target === "string") {
    return { baseUrl: target, headers: {}, tls: null };
  }
  if (!target || typeof target.baseUrl !== "string") {
    throw new TypeError(
      "http-client: target must be a base URL string or { baseUrl, headers, tls }",
    );
  }
  return {
    baseUrl: target.baseUrl,
    headers: target.headers || {},
    tls: target.tls || null,
  };
}

/**
 * Build the `{ fullUrl, mod, options }` triple shared by `request` and
 * `subscribeSSE`: joins the path onto the base URL, picks http/https, merges
 * the target's standing headers with the per-call ones and, for HTTPS, copies
 * the target's TLS settings (`ca`, `rejectUnauthorized`, `servername`) into
 * the request options — Node passes them straight through to `tls.connect`.
 */
function buildRequest(target, path, extraHeaders) {
  const t = normalizeTarget(target);
  const fullUrl = t.baseUrl.replace(/\/$/, "") + path;
  const isHttps = fullUrl.startsWith("https");
  const options = { headers: Object.assign({}, t.headers, extraHeaders || {}) };
  if (isHttps && t.tls) {
    if (t.tls.ca) options.ca = t.tls.ca;
    if (typeof t.tls.rejectUnauthorized === "boolean") {
      options.rejectUnauthorized = t.tls.rejectUnauthorized;
    }
    if (t.tls.servername) options.servername = t.tls.servername;
  }
  return { fullUrl, mod: isHttps ? https : http, options };
}

/**
 * Perform an HTTP/HTTPS JSON request.
 *
 * A non-2xx status is reported as an error (`err.statusCode`, `err.body`) —
 * a hub answering 401 for a bad API key, or 503 while its Developer API is
 * off, must not be mistaken for a successful reply.
 *
 * @param {string|object} target - base URL or target object (see normalizeTarget)
 * @param {string} method   - HTTP verb
 * @param {string} path     - e.g. "/api/v1/stats"
 * @param {object|null} body - JSON body (for POST/PUT) or null
 * @param {function} cb     - callback(err, parsedBody); called at most once,
 *   and never after `abort()`
 * @param {object} [opts]
 * @param {number} [opts.timeoutMs] - deadline for the whole exchange
 *   (default 10 s; 0 disables it). A device that accepts the connection and
 *   then says nothing must not hold a caller forever.
 * @returns {{ abort: () => void }} handle that cancels the request silently
 */
const DEFAULT_REQUEST_TIMEOUT_MS = 10000;

function request(target, method, path, body, cb, opts = {}) {
  const headers = Object.assign({}, opts.headers || {});
  if (body) {
    headers["Content-Type"] = "application/json";
  }
  if (opts.source) {
    headers["X-Conecsa-Source"] = opts.source;
  }

  const { fullUrl, mod, options } = buildRequest(target, path, headers);
  options.method = method;
  if (Object.keys(options.headers).length === 0) {
    delete options.headers;
  }

  // One outcome per request: the response, an error, the deadline or an
  // abort — whichever comes first; the rest is dropped.
  let settled = false;
  let deadline = null;
  const done = (err, parsed) => {
    if (settled) return;
    settled = true;
    if (deadline) {
      clearTimeout(deadline);
      deadline = null;
    }
    cb(err, parsed);
  };

  const req = mod.request(fullUrl, options, (res) => {
    let data = "";
    // Decoded across chunks: one may end in the middle of a character.
    res.setEncoding("utf8");
    res.on("data", (chunk) => (data += chunk));
    res.on("error", done);
    res.on("end", () => {
      let parsed;
      try {
        parsed = JSON.parse(data);
      } catch (e) {
        if (res.statusCode >= 400) {
          // An error status with a non-JSON body (nginx page, empty reply):
          // report the status rather than the parse failure.
          return done(httpError(res.statusCode, null));
        }
        return done(e);
      }
      if (res.statusCode >= 400) {
        return done(httpError(res.statusCode, parsed));
      }
      done(null, parsed);
    });
  });
  req.on("error", done);

  const timeoutMs = opts.timeoutMs === undefined ? DEFAULT_REQUEST_TIMEOUT_MS : opts.timeoutMs;
  if (timeoutMs > 0) {
    // A timer of our own, not the socket's idle timeout: a body that trickles
    // in forever is as stuck as one that never starts.
    deadline = setTimeout(() => {
      deadline = null;
      const err = new Error(`Request timed out after ${timeoutMs} ms`);
      err.code = "ETIMEDOUT";
      done(err);
      req.destroy();
    }, timeoutMs);
  }

  if (body) {
    req.write(JSON.stringify(body));
  }
  req.end();

  return {
    abort() {
      if (settled) return;
      settled = true;
      if (deadline) {
        clearTimeout(deadline);
        deadline = null;
      }
      req.destroy();
    },
  };
}

function httpError(statusCode, parsed) {
  const detail = parsed && typeof parsed.error === "string" ? `: ${parsed.error}` : "";
  const err = new Error(`HTTP ${statusCode}${detail}`);
  err.statusCode = statusCode;
  err.body = parsed;
  return err;
}

/**
 * Subscribe to a Server-Sent Events endpoint and forward each parsed
 * JSON `data:` payload through `onEvent`. Built on Node's stdlib `http`
 * module — no external dependency.
 *
 * The connection auto-reconnects with a fixed backoff on error or
 * server-side close. Heartbeat comment lines (lines starting with `:`)
 * are ignored.
 *
 * @param {string|object} target - base URL or target object (see normalizeTarget)
 * @param {string}   path     - e.g. "/api/v1/stats/stream"
 * @param {object}   handlers
 * @param {function} handlers.onEvent       - (parsedJson) => void
 * @param {function} [handlers.onError]     - (err) => void
 * @param {number}   [handlers.reconnectMs] - default 3000
 * @returns {{ close: () => void }} handle whose `close()` aborts the stream
 */
function subscribeSSE(target, path, { onEvent, onError, reconnectMs = 3000 } = {}) {
  const { fullUrl, mod, options } = buildRequest(target, path, {
    Accept: "text/event-stream",
    "Cache-Control": "no-cache",
  });

  let req = null;
  let closed = false;
  let reconnectTimer = null;

  function scheduleReconnect() {
    if (closed || reconnectTimer) return;
    reconnectTimer = setTimeout(() => {
      reconnectTimer = null;
      if (!closed) connect();
    }, reconnectMs);
  }

  function connect() {
    req = mod.get(fullUrl, options, (res) => {
      if (res.statusCode !== 200) {
        res.resume();
        if (onError) onError(new Error(`SSE returned status ${res.statusCode}`));
        return scheduleReconnect();
      }
      res.setEncoding("utf8");
      let buffer = "";
      res.on("data", (chunk) => {
        buffer += chunk;
        // SSE events are delimited by a blank line ("\n\n" or "\r\n\r\n").
        while (true) {
          const lfIdx = buffer.indexOf("\n\n");
          const crlfIdx = buffer.indexOf("\r\n\r\n");
          let idx;
          let delimLen;
          if (lfIdx >= 0 && (crlfIdx === -1 || lfIdx < crlfIdx)) {
            idx = lfIdx;
            delimLen = 2;
          } else if (crlfIdx >= 0) {
            idx = crlfIdx;
            delimLen = 4;
          } else {
            break;
          }

          const event = buffer.slice(0, idx);
          buffer = buffer.slice(idx + delimLen);
          const dataLines = [];
          for (const line of event.split(/\r?\n/)) {
            if (line.startsWith("data:")) {
              dataLines.push(line.slice(5).replace(/^ /, ""));
            }
            // Comment (":..."), `event:`, `id:` and `retry:` are ignored.
          }
          if (dataLines.length === 0) continue;
          try {
            onEvent(JSON.parse(dataLines.join("\n")));
          } catch (e) {
            if (onError) onError(e);
          }
        }
      });
      res.on("end", scheduleReconnect);
      res.on("error", (e) => {
        if (onError) onError(e);
        scheduleReconnect();
      });
    });
    req.on("error", (e) => {
      if (onError) onError(e);
      scheduleReconnect();
    });
  }

  connect();

  return {
    close() {
      closed = true;
      if (reconnectTimer) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
      if (req) {
        req.destroy();
        req = null;
      }
    },
  };
}

// Open shared subscriptions, keyed by target + path (see subscribeShared).
const sharedStreams = new Map();

function sharedKey(target, path) {
  const t = normalizeTarget(target);
  return JSON.stringify([t.baseUrl, path, t.headers, t.tls]);
}

/**
 * Subscribe to an SSE endpoint through one connection per target and path,
 * shared by every node in the runtime and closed when the last one leaves.
 *
 * The gateway serves each open stream on a thread of its own from a fixed
 * pool, so a flow with a dozen nodes watching the same device must not cost
 * a dozen threads there: they would compete with the short requests (the
 * snapshot poll, status, configuration) the same flow depends on.
 *
 * Same handlers and handle as `subscribeSSE`. A subscriber that joins an
 * already-open stream is handed the event that stream opened with — the
 * gateway's `state_snapshot`, or for a stream of plain payloads (stats) the
 * latest one — so it seeds its state exactly as on a connection of its own.
 *
 * @param {string|object} target - base URL or target object (see normalizeTarget)
 * @param {string}   path
 * @param {object}   handlers - { onEvent, onError, reconnectMs }
 * @returns {{ close: () => void }}
 */
function subscribeShared(target, path, { onEvent, onError, reconnectMs } = {}) {
  const key = sharedKey(target, path);
  let shared = sharedStreams.get(key);
  if (!shared) {
    shared = { subscribers: new Set(), opening: null, latest: null, stream: null };
    sharedStreams.set(key, shared);
    const each = (fn) => {
      // A subscriber may close (or another join) while events are delivered.
      for (const sub of [...shared.subscribers]) {
        if (!shared.subscribers.has(sub)) continue;
        try {
          fn(sub);
        } catch (e) {
          if (sub.onError) sub.onError(e);
        }
      }
    };
    shared.stream = subscribeSSE(target, path, {
      reconnectMs,
      onEvent: (event) => {
        if (event && event.type === "state_snapshot") shared.opening = event;
        shared.latest = event;
        each((sub) => sub.onEvent(event));
      },
      onError: (err) => each((sub) => sub.onError && sub.onError(err)),
    });
  }

  const subscriber = { onEvent, onError };
  // What a late joiner missed: the opening snapshot, else the latest payload.
  const replay = shared.opening || shared.latest;
  shared.subscribers.add(subscriber);
  let replayTimer = null;
  if (replay) {
    replayTimer = setImmediate(() => {
      replayTimer = null;
      if (shared.subscribers.has(subscriber)) onEvent(replay);
    });
  }

  return {
    close() {
      if (replayTimer) {
        clearImmediate(replayTimer);
        replayTimer = null;
      }
      if (!shared.subscribers.delete(subscriber)) return;
      if (shared.subscribers.size === 0) {
        sharedStreams.delete(key);
        shared.stream.close();
      }
    },
  };
}

module.exports = { request, subscribeSSE, subscribeShared, inferenceBaseUrl, normalizeTarget };
