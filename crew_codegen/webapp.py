"""Minimal Flask UI for crew_codegen.

Usage:
    python -m crew_codegen.webapp     # then open http://127.0.0.1:5000

One generation job runs at a time (this is a local single-user tool); the
page polls /api/status to show live progress.
"""

import logging
import threading

from flask import Flask, jsonify, render_template, request

from .config import get_settings
from .llm import check_server
from .main import generate, save_outputs

logger = logging.getLogger("crew_codegen.webapp")

app = Flask(__name__)

_lock = threading.Lock()
_job: dict = {
    "status": "idle",  # idle | running | done | error
    "requirement": None,
    "iteration": 0,
    "phase": None,  # programming | reviewing | reviewed
    "history": [],
    "error": None,
}


def _run_job(requirement: str) -> None:
    def on_event(phase: str, iteration: int, entry: dict | None = None) -> None:
        _job["phase"] = phase
        _job["iteration"] = iteration
        if entry is not None:
            _job["history"].append(entry)

    try:
        history = generate(requirement, on_event=on_event)
        save_outputs(history)
        _job["status"] = "done"
    except Exception as exc:  # surface any failure to the UI
        logger.exception("Generation job failed")
        _job["status"] = "error"
        _job["error"] = str(exc)


@app.get("/")
def index():
    return render_template("index.html", settings=get_settings())


@app.post("/api/run")
def api_run():
    requirement = (request.get_json(silent=True) or {}).get("requirement", "").strip()
    if not requirement:
        return jsonify(error="requirement is required"), 400
    server_error = check_server()
    if server_error:
        return jsonify(error=server_error), 503
    with _lock:
        if _job["status"] == "running":
            return jsonify(error="a job is already running"), 409
        _job.update(
            status="running",
            requirement=requirement,
            iteration=0,
            phase="starting",
            history=[],
            error=None,
        )
    threading.Thread(target=_run_job, args=(requirement,), daemon=True).start()
    return jsonify(ok=True)


@app.get("/api/status")
def api_status():
    return jsonify(_job)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    settings = get_settings()
    logger.info("Starting UI at http://%s:%d", settings.web_host, settings.web_port)
    app.run(host=settings.web_host, port=settings.web_port, debug=False)


if __name__ == "__main__":
    main()
