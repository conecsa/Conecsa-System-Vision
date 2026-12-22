// SPDX-FileCopyrightText: 2026 Conecsa
//
// SPDX-License-Identifier: Apache-2.0

/**
 * @file system-status node — collects system metrics (CPU, RAM, disk,
 *   temperature, GPU) from `/api/system/status` on demand or on an interval.
 * @param {object} RED Node-RED runtime, injected when the node type registers.
 */
module.exports = function (RED) {
  "use strict";
  const { request } = require("../../lib/http-client");
  const { initNode } = require("../../lib/node-base");

  function SystemStatusNode(config) {
    const node = this;
    initNode(RED, node, config);

    node.mode = config.mode || "on-demand";
    node.interval = (parseFloat(config.interval) || 10) * 1000;

    let timer = null;
    let firstTimer = null;
    // Requests without an answer yet; aborted when the node closes.
    const pending = new Set();

    function fetchStatus() {
      const call = request(node.target, "GET", "/api/system/status", null, (err, body) => {
        pending.delete(call);
        if (err) {
          node.status({ fill: "red", shape: "ring", text: "error" });
          if (node.mode === "on-demand") {
            node.error("System status request failed: " + err.message);
          }
          return;
        }

        node.status({
          fill: "green",
          shape: "dot",
          text: `CPU: ${body.cpu_usage}% | RAM: ${body.ram_usage}%`,
        });

        node.send({ payload: body });
      });
      pending.add(call);
    }

    // A reply slower than the interval skips a reading, never queues one up.
    function poll() {
      if (pending.size === 0) fetchStatus();
    }

    if (node.mode === "interval") {
      timer = setInterval(poll, node.interval);
      firstTimer = setTimeout(poll, 1000);
    } else {
      node.on("input", function () {
        fetchStatus();
      });
    }

    node.on("close", function () {
      clearInterval(timer);
      clearTimeout(firstTimer);
      for (const call of pending) call.abort();
      pending.clear();
    });
  }

  RED.nodes.registerType("conecsa-system-status", SystemStatusNode);
};
