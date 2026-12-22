#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: Apache-2.0

#
# test.sh — run every host-side unit-test suite in the repo.
#
# Suites:
#   1. Python (pytest)   — inference-service, training-service, api-gateway, os-base
#   2. Python (pyright)  — static types across every Python service; baseline is 0
#   3. Rust native       — ui-view, webcam-server, hub-vision (`cargo test`)
#   4. Rust wasm         — system-vision, ui-view, the manual's device simulator
#                          (`wasm-pack test`, headless browser)
#   5. Node-RED (jest)   — flow custom nodes
#   6. Licenses          — `reuse lint` + no AGPL imports from Apache layers
#
# These are the same suites .github/workflows/test.yml runs on a pull request.
#
# Prerequisites (see docs/getting-started.md):
#   - the repo `.venv` (./scripts/init.sh). pytest runs under it (or under $PYTHON,
#     if set); the proto stubs are generated on demand below.
#   - a Rust toolchain (+ wasm32-unknown-unknown for system-vision).
#   - wasm-pack and a browser/driver (firefox+geckodriver) for the wasm suite.
#   - node + npm for the Node-RED suite.
#
# NOTE: $PYTHON does NOT apply to pyright. Pyright resolves imports against the
# interpreter named by pyrightconfig.json (venvPath/venv → ./.venv), and that wins
# over anything on the command line or in the environment — so the type suite
# always describes ./.venv, whatever env you run the tests under.
#
# Usage:
#   scripts/test.sh                     # everything available
#   SKIP_WASM=1 SKIP_NODE=1 scripts/test.sh
#   PYTHON=/usr/bin/python3 scripts/test.sh    # pytest only — see the note above
#
# Granular skips: SKIP_PYTHON, SKIP_TYPES, SKIP_RUST, SKIP_WASM, SKIP_NODE,
# SKIP_LICENSES. A suite whose tool is missing (pyright, wasm-pack, npm) is
# warned about and skipped, and the last lines name every suite that did not
# run. With $CI set, a missing tool fails the run once the others are done.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Default to the repo venv when it exists: without it a bare `scripts/test.sh`
# fails with "No module named pytest" unless the caller remembered to activate.
# Absolute — the pytest suites run from inside each service directory.
if [[ -z "${PYTHON:-}" && -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PYTHON="$REPO_ROOT/.venv/bin/python"
fi
PYTHON="${PYTHON:-python3}"
WASM_BROWSER="${WASM_BROWSER:-firefox}"

# What ran and what did not, for the summary.
RAN=()
SKIPPED=()
MISSING=()

# selected NAME FLAG — whether to run a suite; notes it when FLAG=1 skips it.
selected() {
  if [[ "${!2:-0}" == "1" ]]; then
    SKIPPED+=("$1 ($2=1)")
    return 1
  fi
}

# missing NAME WHAT [HINT…] — a selected suite cannot run here.
missing() {
  echo "!! $2 — skipping: $1"
  MISSING+=("$1 ($2)")
  shift 2
  if (( $# )); then printf '   %s\n' "$@"; fi
}

# ── 1. Python ───────────────────────────────────────────────────────────────────
if selected "pytest" SKIP_PYTHON; then
  # The Tier-1/2 modules that touch proto rely on the generated Python stubs
  # under api-gateway/gateway/proto (gitignored). Generate them if absent.
  if [[ ! -f "api-gateway/gateway/proto/inference_pb2.py" ]]; then
    echo "==> Generating Python proto stubs"
    scripts/compile-proto.sh
  fi

  for svc in inference-service training-service api-gateway os-base; do
    echo "==> pytest: $svc"
    ( cd "$svc" && "$PYTHON" -m pytest -q )
  done
  RAN+=("pytest")
fi

# ── 2. Python (pyright) ─────────────────────────────────────────────────────────
if selected "pyright" SKIP_TYPES; then
  # Everything pyright needs is in pyrightconfig.json (venv, extraPaths, exclusions).
  # It resolves imports against the venv named THERE — ./.venv — regardless of
  # $PYTHON, of an activated virtualenv, or of which pyright binary we invoke. So
  # this suite always type-checks against ./.venv; there is no way to point it at
  # another environment from here without editing the config.
  PYRIGHT="${PYRIGHT:-}"
  if [[ -z "$PYRIGHT" ]]; then
    if [[ -x ".venv/bin/pyright" ]]; then
      PYRIGHT=".venv/bin/pyright"
    elif command -v pyright >/dev/null 2>&1; then
      PYRIGHT="pyright"
    fi
  fi

  if [[ -z "$PYRIGHT" ]]; then
    missing "pyright" "pyright not found" \
      "(install: ./scripts/init.sh, or pip install -r requirements-dev.txt)"
  elif [[ ! -x "$REPO_ROOT/.venv/bin/python" ]]; then
    # Without it, pyright silently falls back to some other interpreter and reports
    # the whole dependency tree as unresolved — errors that look like code defects
    # but are really "you have no .venv".
    missing "pyright" ".venv is missing" \
      "pyrightconfig.json resolves imports against ./.venv (not \$PYTHON)." \
      "Create it with ./scripts/init.sh, then re-run."
  else
    echo "==> pyright: Python services"
    "$PYRIGHT"
    RAN+=("pyright")
  fi
fi

# ── 3. Rust (native) ────────────────────────────────────────────────────────────
if selected "cargo" SKIP_RUST; then
  # Shared Apache-2.0 UI crate: pure math and gesture decisions test natively,
  # the wasm32 DOM glue is covered by the clippy below and the wasm suite (4).
  echo "==> cargo test: ui-view"
  cargo test --manifest-path shared/ui-view/Cargo.toml
  echo "==> clippy (wasm32): ui-view"
  cargo clippy --manifest-path shared/ui-view/Cargo.toml --all-targets --target wasm32-unknown-unknown -- -D warnings

  echo "==> cargo test: webcam-server"
  cargo test --manifest-path webcam-server/Cargo.toml

  # hub-vision lives only in the private monorepo; the public mirror exported by
  # scripts/export-mirror.sh ships this same test.sh without the crate.
  # --lib, as in CI (.github/workflows/test.yml): every test lives in the lib
  # target, and src/main.rs is a shim calling conecsa_hub_vision_lib::run(), so
  # a plain `cargo test` also emits the cdylib and links the whole Tauri binary
  # for nothing. Drop the flag in BOTH places if hub-vision ever gains
  # tests/*.rs, a src/bin or doctests.
  if [[ -f hub-vision/Cargo.toml ]]; then
    echo "==> cargo test: hub-vision"
    cargo test --manifest-path hub-vision/Cargo.toml --lib
    # The Jetson builder image (hub-vision/Dockerfile.hub-builder) uses its own
    # one-member workspace manifest and only the paths its .dockerignore
    # whitelists; prove that layout still resolves (seconds here, half an hour
    # on the device).
    echo "==> hub builder workspace layout"
    scripts/check-hub-builder.sh
  else
    # Not a missing tool: the open-source tree never has it.
    echo "!! hub-vision not present in this checkout — skipping its suite"
    SKIPPED+=("cargo: hub-vision (not in this checkout)")
  fi
  RAN+=("cargo")
fi

# ── 3b. Rust (wasm-only manual crates: clippy + host unit tests) ───────────────
# manual/{shell,sim-hub,sim-device} are private (they link hub-vision) and only
# exist for wasm32; a host-target build sees empty binaries plus the pure
# `guard` modules (postMessage origin/source decisions), whose unit tests run
# natively. The gate for the app code is the wasm32 clippy. Skipped with
# SKIP_RUST like the other cargo suites.
if [[ "${SKIP_RUST:-0}" != "1" && -d manual/shell ]]; then
  echo "==> clippy (wasm32): manual shell + simulators"
  cargo clippy -p conecsa-manual-shell -p conecsa-manual-sim-hub -p conecsa-manual-sim-device \
    --target wasm32-unknown-unknown -- -D warnings
  echo "==> cargo test (host): manual shell + simulators"
  cargo test -p conecsa-manual-shell -p conecsa-manual-sim-hub -p conecsa-manual-sim-device
fi

# ── 4. Rust (wasm, system-vision) ───────────────────────────────────────────────
if selected "wasm-pack" SKIP_WASM; then
  if command -v wasm-pack >/dev/null 2>&1; then
    echo "==> wasm-pack test: system-vision (headless $WASM_BROWSER)"
    wasm-pack test --headless "--$WASM_BROWSER" system-vision
    echo "==> wasm-pack test: ui-view (headless $WASM_BROWSER)"
    wasm-pack test --headless "--$WASM_BROWSER" shared/ui-view
    # Private, like the manual itself (see 3b).
    if [[ -d manual/sim-device ]]; then
      echo "==> wasm-pack test: manual sim-device (headless $WASM_BROWSER)"
      wasm-pack test --headless "--$WASM_BROWSER" manual/sim-device
    fi
    RAN+=("wasm-pack")
  else
    missing "wasm-pack" "wasm-pack not found" \
      "(install: cargo install wasm-pack; needs a browser + driver)"
  fi
fi

# ── 5. Node-RED (flow) ──────────────────────────────────────────────────────────
if selected "jest" SKIP_NODE; then
  if command -v npm >/dev/null 2>&1; then
    FLOW_DIR="flow/nodes/conecsa-system-vision"
    echo "==> jest: $FLOW_DIR"
    (
      cd "$FLOW_DIR"
      [[ -d node_modules ]] || npm install --no-audit --no-fund
      npm test
    )
    RAN+=("jest")
  else
    missing "jest" "npm not found"
  fi
fi

# ── 6. Licenses (REUSE + Apache layers never import AGPL code) ──────────────────
if selected "licenses" SKIP_LICENSES; then
  echo "==> license compliance"
  bash scripts/check-licenses.sh
  RAN+=("licenses")
fi

# ── Summary ─────────────────────────────────────────────────────────────────────
echo ""
echo "${#RAN[@]} suite(s) passed: ${RAN[*]:-none}"
if (( ${#SKIPPED[@]} )); then
  echo "${#SKIPPED[@]} skipped:"
  printf '  - %s\n' "${SKIPPED[@]}"
fi
if (( ${#MISSING[@]} )); then
  echo "${#MISSING[@]} could NOT run, a tool is missing:"
  printf '  - %s\n' "${MISSING[@]}"
  if [[ -n "${CI:-}" ]]; then
    exit 1
  fi
fi
