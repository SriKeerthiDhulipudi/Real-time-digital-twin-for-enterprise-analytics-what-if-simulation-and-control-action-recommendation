import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen

import server


class LiveDatasetServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.EnterpriseTwinHandler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def _post(self, path: str, payload: dict) -> dict:
        req = Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_live_dataset_upload_and_reload(self):
        csv_text = server.PUBLIC_SAMPLE_PATH.read_text(encoding="utf-8")
        uploaded = self._post("/api/dataset/upload", {"csv": csv_text, "name": "live-test.csv"})
        self.assertTrue(uploaded["uploaded"])
        self.assertEqual(uploaded["summary"]["dataset_info"]["name"], "live-test.csv")
        self.assertEqual(uploaded["summary"]["dataset_info"]["source"], "live-upload")

        reloaded = self._post("/api/dataset/reload", {})
        self.assertTrue(reloaded["reloaded"])
        self.assertEqual(
            reloaded["summary"]["dataset_info"]["name"],
            "OpenML Credit Card Fraud Detection",
        )
