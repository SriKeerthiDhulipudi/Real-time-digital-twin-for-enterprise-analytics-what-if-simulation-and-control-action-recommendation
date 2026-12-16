"""Local API for the federated enterprise decision-twin prototype."""

from __future__ import annotations

import json
import logging
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from enterprise_twin import CREDIT_CARD_FEATURE_NAMES, EnterpriseTwin, TwinError, load_creditcard_clients


ROOT = Path(__file__).resolve().parent
MAX_BODY = 12_000
MAX_UPLOAD_BODY = 20 * 1024 * 1024
STATIC_FILES = {
    "/static/app.js": ("static/app.js", "text/javascript; charset=utf-8"),
    "/static/styles.css": ("static/styles.css", "text/css; charset=utf-8"),
}
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
PUBLIC_SAMPLE_PATH = ROOT / "data" / "public" / "creditcard-twin-sample.csv"
TWIN_LOCK = threading.RLock()


def _build_twin_from_clients(
    clients,
    name: str = "OpenML Credit Card Fraud Detection",
    source: str = "https://www.openml.org/d/1597",
    sampling_note: str | None = None,
) -> EnterpriseTwin:
    rows = sum(len(client.labels) for client in clients)
    frauds = sum(int(client.labels.sum()) for client in clients)
    default_note = (
        "All 492 fraud examples plus a deterministic random sample of 20 non-fraud transactions per fraud. "
        "Clients are simulated from chronological time bins; each client's final 20% is held out. "
        "The case-control sample prevalence is not the population prevalence and model probabilities are not calibrated."
    )
    return EnterpriseTwin(
        clients=clients,
        feature_names=CREDIT_CARD_FEATURE_NAMES,
        dataset_info={
            "name": name,
            "source": source,
            "sample_rows": rows,
            "positive_rows": frauds,
            "negative_rows": rows - frauds,
            "negative_to_positive_sample_ratio": 20,
            "sampling_note": sampling_note or default_note,
        },
    )


def _load_default_twin() -> tuple[EnterpriseTwin, int]:
    stat = PUBLIC_SAMPLE_PATH.stat()
    clients = load_creditcard_clients(PUBLIC_SAMPLE_PATH)
    return _build_twin_from_clients(clients), stat.st_mtime_ns


TWIN, _WATCHED_MTIME_NS = _load_default_twin()
_USING_DEFAULT_FILE = True


def _reload_default_dataset() -> dict:
    global TWIN, _WATCHED_MTIME_NS, _USING_DEFAULT_FILE
    new_twin, mtime_ns = _load_default_twin()
    with TWIN_LOCK:
        TWIN = new_twin
        _WATCHED_MTIME_NS = mtime_ns
        _USING_DEFAULT_FILE = True
        return TWIN.summary()


def _maybe_reload_if_file_changed() -> None:
    if not _USING_DEFAULT_FILE:
        return
    try:
        current_mtime_ns = PUBLIC_SAMPLE_PATH.stat().st_mtime_ns
    except OSError:
        return
    if current_mtime_ns != _WATCHED_MTIME_NS:
        _reload_default_dataset()


def _load_uploaded_dataset(csv_text: str, name: str | None = None) -> dict:
    global TWIN, _USING_DEFAULT_FILE
    if not isinstance(csv_text, str) or not csv_text.strip():
        raise TwinError("Uploaded CSV content must be a non-empty string.")
    with tempfile.NamedTemporaryFile("w", suffix=".csv", encoding="utf-8", delete=False) as tmp:
        tmp.write(csv_text)
        tmp_path = Path(tmp.name)
    try:
        clients = load_creditcard_clients(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    dataset_name = name.strip() if isinstance(name, str) and name.strip() else "Live Uploaded Dataset"
    new_twin = _build_twin_from_clients(
        clients,
        name=dataset_name,
        source="live-upload",
        sampling_note="Live-updated dataset uploaded while the server is running; each client's final 20% is held out.",
    )
    with TWIN_LOCK:
        TWIN = new_twin
        _USING_DEFAULT_FILE = False
        return TWIN.summary()


class EnterpriseTwinHandler(BaseHTTPRequestHandler):
    server_version = "F09EnterpriseTwin/1.0"

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._send(
            status,
            json.dumps(payload, allow_nan=False).encode("utf-8"),
            "application/json; charset=utf-8",
        )

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            self._send(200, (ROOT / "static" / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path in STATIC_FILES:
            file_path, content_type = STATIC_FILES[path]
            self._send(200, (ROOT / file_path).read_bytes(), content_type)
        elif path in {"/api/state", "/api/health"}:
            _maybe_reload_if_file_changed()
            with TWIN_LOCK:
                self._json(200, TWIN.summary())
        else:
            self._json(404, {"error": "Not found."})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._json(400, {"error": "Content-Length must be a valid integer."})
            return
        max_allowed = MAX_UPLOAD_BODY if path == "/api/dataset/upload" else MAX_BODY
        if length <= 0 or length > max_allowed:
            self._json(413, {"error": "Request body is empty or too large."})
            return
        try:
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise TwinError("Request body must be a JSON object.")
            if path == "/api/simulate":
                with TWIN_LOCK:
                    result = TWIN.simulate(
                        payload.get("risk_threshold", 0.3),
                        payload.get("review_capacity", 0.1),
                        payload.get("intervention_strength", 0.2),
                    )
                self._json(200, result)
            elif path == "/api/recommend":
                priority = payload.get("priority", "balanced")
                with TWIN_LOCK:
                    self._json(200, TWIN.recommend(priority))
            elif path == "/api/train":
                rounds = payload.get("rounds", 30)
                noise = payload.get("noise_multiplier", 0.0)
                with TWIN_LOCK:
                    self._json(200, {"summary": TWIN.retrain(rounds, noise)})
            elif path == "/api/dataset/reload":
                self._json(200, {"summary": _reload_default_dataset(), "reloaded": True})
            elif path == "/api/dataset/upload":
                summary = _load_uploaded_dataset(payload.get("csv", ""), payload.get("name"))
                self._json(200, {"summary": summary, "uploaded": True})
            else:
                self._json(404, {"error": "Not found."})
        except (TwinError, json.JSONDecodeError, UnicodeDecodeError, TypeError) as error:
            self._json(400, {"error": str(error)})
        except Exception:
            logging.exception("Unexpected enterprise digital-twin failure")
            self._json(500, {"error": "Request failed unexpectedly. Check the local server log."})

    def log_message(self, format_string: str, *args) -> None:
        logging.info("%s - %s", self.address_string(), format_string % args)


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8009), EnterpriseTwinHandler)
    print("F09 Enterprise Decision Twin: http://127.0.0.1:8009")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping local enterprise digital-twin server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
