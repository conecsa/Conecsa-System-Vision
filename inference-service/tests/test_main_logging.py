# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""The entry point sends the service's INFO lines to the container log.

Regression: without a configured handler only WARNING and above came out, so
model restores, loads and conversions left no trace in ``docker logs``.
"""
import subprocess
import sys
from pathlib import Path

_SERVICE_DIR = Path(__file__).resolve().parents[1]

# main.py wires the whole service at import: stand in for the two modules it
# starts, which log the way the real ones do.
_RUN_MAIN = """
import logging, runpy, sys, types

composition = types.ModuleType("api.composition")
class Application:
    def __init__(self):
        logging.getLogger("api.services.model_service").info("while wiring")
    def initialize(self):
        logging.getLogger("api.composition").info("Restoring last-selected model")
composition.Application = Application

grpc_server = types.ModuleType("api.inference_grpc")
grpc_server.serve_grpc = lambda app: types.SimpleNamespace(
    wait_for_termination=lambda: None)

sys.modules["api.composition"] = composition
sys.modules["api.inference_grpc"] = grpc_server
runpy.run_path("main.py", run_name="__main__")
"""


def test_info_lines_reach_the_container_log():
    done = subprocess.run([sys.executable, "-c", _RUN_MAIN], cwd=_SERVICE_DIR,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert "api.services.model_service - INFO - while wiring" in done.stderr
    assert "api.composition - INFO - Restoring last-selected model" in done.stderr
    assert "Inference running headless" in done.stderr
