"""ORBIT checks using temporary templates and a local server without TensorFlow."""

import json
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

import orbit


class TemplateTests(unittest.TestCase):
    def test_order_and_fallback(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(orbit, "ROOT", Path(folder)):
            sample = Path(folder, "sample_submission.csv")
            test = Path(folder, "test.csv")
            ids = [f"{i:06d}" for i in range(1100)]
            test.write_text("image_id\n" + "\n".join(ids), encoding="utf-8")
            sample.write_text("image_id,label\n" + "".join(f"{i},x\n" for i in reversed(ids)), encoding="utf-8-sig")
            self.assertEqual(orbit.competition_ids(), ids[::-1])
            for broken in [b"bad,header\n", b"\xff", b"image_id\n0\n", b"image_id\n" + b"0\n" * 1100]:
                with self.subTest(template=broken[:16]):
                    sample.write_bytes(broken)
                    self.assertEqual(orbit.competition_ids(), ids)
            test.write_text("image_id\n", encoding="utf-8")
            self.assertEqual(orbit.competition_ids(), [])


class ServerTests(unittest.TestCase):
    def setUp(self):
        state = patch.multiple(orbit, STATUS=dict(orbit.STATUS), BUSY=threading.Lock(),
                               STOP=threading.Event())
        state.start()
        self.addCleanup(state.stop)
        self.server = orbit.LocalServer((orbit.BIND, 0), orbit.Handler)
        self.server.local_host = f"{orbit.BIND}:{self.server.server_port}"
        self.addCleanup(self.server.server_close)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": .02}, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.shutdown)

    def request(self, path, body=None):
        conn = HTTPConnection(self.server.local_host, timeout=5)
        try:
            headers = {"Origin": "http://" + self.server.local_host, "X-Orbit": "local"}
            conn.request("GET" if body is None else "POST", path, body, headers)
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def test_server_identity_survives_status_updates(self):
        _, before = self.request("/api/status")
        orbit.publish({"ready": True, "version": 21}, False)
        _, after = self.request("/api/status")
        self.assertTrue(before["instance"])
        self.assertEqual(before["instance"], after["instance"])
        self.assertEqual(after["version"], 21)

    def test_reopen_finds_running_app_without_starting_another_monitor(self):
        port = self.server.server_port
        with patch("sys.argv", ["orbit.py", "--port", str(port), "--open"]), \
                patch("orbit.webbrowser.open") as opened, patch("orbit.monitor") as monitor, \
                patch("orbit.os.chdir"), patch.dict(orbit.os.environ):
            orbit.main()
            opened.assert_called_once_with("http://" + self.server.local_host + "/")
            monitor.assert_not_called()

    def test_available_samples_and_partial_status(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(orbit, "ROOT", Path(folder)):
            directory = Path(folder, "test")
            directory.mkdir()
            (directory / (orbit.SAMPLES[3] + ".jpg")).write_bytes(b"present")
            (directory / (orbit.SAMPLES[4] + ".jpg")).touch()
            self.assertEqual(orbit.available_samples(), [orbit.SAMPLES[3]])
            self.assertEqual(self.request("/sample/" + orbit.SAMPLES[1] + ".jpg")[0], 404)
        folds = {k: list(range(5)) for k in ["a", "b", "c", "d", "e"]}
        orbit.publish({"ready": True, "folds": folds}, False)
        self.assertFalse(self.request("/api/status")[1]["partial"])
        folds["e"] = [0]
        self.assertTrue(self.request("/api/status")[1]["partial"])

    def test_copy_path_requires_explicit_local_request(self):
        status, body = self.request("/api/status")
        self.assertEqual(status, 200)
        self.assertNotIn("folder", body)
        self.assertNotIn("device", body)
        self.assertEqual(self.request("/api/copy-path")[0], 404)
        self.assertEqual(self.request("/api/copy-path", b"")[1]["folder"], str(orbit.WEIGHTS))

    def test_foreign_origin_and_invalid_lengths(self):
        cases = [
            ({"Origin": "https://example.invalid", "X-Orbit": "local"}, 403),
            ({"Origin": "http://" + self.server.local_host, "X-Orbit": "local",
              "X-Orbit-Lengths": "1,2"}, 400),
        ]
        for headers, code in cases:
            with self.subTest(code=code):
                conn = HTTPConnection(self.server.local_host, timeout=5)
                try:
                    conn.request("POST", "/api/predict", b"ab", headers)
                    self.assertEqual(conn.getresponse().status, code)
                finally:
                    conn.close()

    def test_busy_upload_and_stop(self):
        orbit.STATUS.update(ready=True, checking=False)
        with orbit.BUSY:
            self.assertTrue(self.request('/api/status')[1]['busy'])
            status, body = self.request("/api/predict", b"x" * orbit.MAX_BYTES)
            self.assertEqual(status, 429)
            self.assertIn("error", body)
            self.assertEqual(self.request("/api/stop", b"")[0], 429)
            self.assertFalse(orbit.STOP.is_set())
        self.assertEqual(self.request("/api/stop", b""), (200, {"stopped": True}))
        self.thread.join(timeout=2)
        self.assertFalse(self.thread.is_alive())


if __name__ == "__main__":
    unittest.main()
