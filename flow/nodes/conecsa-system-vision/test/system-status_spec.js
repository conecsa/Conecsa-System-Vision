// SPDX-FileCopyrightText: 2026 Conecsa
//
// SPDX-License-Identifier: Apache-2.0

"use strict";
const { EventEmitter } = require("events");

// Requests are answered by hand: `calls` holds each one's callback and abort.
const calls = [];
jest.mock("../lib/http-client", () => ({
  ...jest.requireActual("../lib/http-client"),
  request: (_target, _method, _path, _body, cb) => {
    const call = { cb, abort: jest.fn() };
    calls.push(call);
    return call;
  },
}));
const systemStatusNode = require("../nodes/system-status/system-status.js");

const BODY = { cpu_usage: 1, ram_usage: 2 };

function deploy(config) {
  let Type;
  const RED = {
    nodes: {
      createNode: () => {},
      getNode: () => null,
      registerType: (_name, ctor) => (Type = ctor),
    },
  };
  systemStatusNode(RED);
  const node = Object.assign(new EventEmitter(), {
    status: jest.fn(),
    send: jest.fn(),
    error: jest.fn(),
  });
  Type.call(node, config);
  return node;
}

describe("system-status node", () => {
  beforeEach(() => {
    calls.length = 0;
    jest.useFakeTimers();
  });
  afterEach(() => jest.useRealTimers());

  it("reads after a second and then on the interval", () => {
    const node = deploy({ mode: "interval", interval: "5" });
    jest.advanceTimersByTime(1000);
    expect(calls).toHaveLength(1);
    calls[0].cb(null, BODY);
    jest.advanceTimersByTime(4000);
    expect(calls).toHaveLength(2);
    expect(node.send).toHaveBeenCalledTimes(1);
    node.emit("close");
  });

  it("closed within the first second, it never asks", () => {
    deploy({ mode: "interval", interval: "5" }).emit("close");
    jest.advanceTimersByTime(60000);
    expect(calls).toHaveLength(0);
    expect(jest.getTimerCount()).toBe(0);
  });

  it("keeps one reading out at a time", () => {
    const node = deploy({ mode: "interval", interval: "1" });
    jest.advanceTimersByTime(5000);
    expect(calls).toHaveLength(1);
    calls[0].cb(new Error("slow"));
    jest.advanceTimersByTime(1000);
    expect(calls).toHaveLength(2);
    node.emit("close");
  });

  it("aborts the requests still out when it closes, in either mode", () => {
    const polling = deploy({ mode: "interval", interval: "5" });
    jest.advanceTimersByTime(1000);
    polling.emit("close");
    expect(calls[0].abort).toHaveBeenCalledTimes(1);

    const onDemand = deploy({ mode: "on-demand" });
    onDemand.emit("input", {});
    onDemand.emit("input", {});
    calls[1].cb(null, BODY);
    onDemand.emit("close");
    expect(calls[1].abort).not.toHaveBeenCalled();
    expect(calls[2].abort).toHaveBeenCalledTimes(1);
  });
});
