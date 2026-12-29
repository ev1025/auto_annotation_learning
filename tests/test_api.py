# -*- coding: utf-8 -*-
"""대시보드 API. 추론 서버는 대역이고 요청은 TestClient 로 보낸다."""
import asyncio
import io
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import _env
import dashboard_api as api
from fastapi.testclient import TestClient
from PIL import Image


class Api(unittest.TestCase):
    def setUp(self):
        _env.reset()
        api.sa._BUSY["on"] = False
        api._neg_last["t"] = 0.0
        # with 로 열어야 모든 요청이 서버처럼 이벤트 루프 하나를 같이 쓴다
        self.c = self.enterContext(TestClient(api.app))

    # ---- 업로드 · 추론 중계 ----
    def test_uploads_pass_name_and_bytes(self):
        def save(pid, name, data):
            with self.assertRaises(RuntimeError):       # 이벤트 루프에서 저장하면 그동안 다른 요청이 멈춘다
                asyncio.get_running_loop()
            return [pid, name, len(data)]

        for kind, fn in (("video", "upload_video"), ("model3d", "upload_model3d")):
            with mock.patch.object(api.reg, fn, side_effect=save):
                r = self.c.post(f"/api/parts/7/{kind}", files={"file": ("a.bin", b"12345")})
            self.assertEqual([7, "a.bin", 5], r.json())

    def test_slow_inference_does_not_block_other_requests(self):
        entered, other_done, seen = threading.Event(), threading.Event(), []

        def slow(url, files, **kw):
            entered.set()
            seen.append((files["image"][1], other_done.wait(3)))
            return mock.Mock(status_code=200, json=lambda: {"detections": []})

        with mock.patch.object(api.requests, "post", slow), ThreadPoolExecutor(1) as ex:
            f = ex.submit(self.c.post, "/api/detect", files={"image": ("f.jpg", b"jpg")})
            self.assertTrue(entered.wait(5))
            self.c.get("/api/gt/eval/status", params={"job": "none"})
            other_done.set()
            self.assertEqual({"detections": []}, f.result(5).json())
        self.assertEqual([(b"jpg", True)], seen)
        self.assertEqual(400, self.c.post("/api/detect", files={"image": ("f.jpg", b"")}).status_code)

    def test_simultaneous_false_detections_saved_once(self):
        both = threading.Barrier(2)

        class Last(dict):
            def __getitem__(self, k):
                v = super().__getitem__(k)
                try:
                    both.wait(0.3)          # 잠금이 없으면 두 요청이 여기서 만나 같은 옛 값을 본다
                except threading.BrokenBarrierError:
                    pass
                return v

        with mock.patch.object(api, "_neg_last", Last(t=0.0)), ThreadPoolExecutor(2) as ex:
            list(ex.map(lambda _: api._save_negative(b"jpg", []), range(2)))
        log = (api.NEG_DIR.parent / "collected.jsonl").read_text(encoding="utf-8")
        self.assertEqual(1, len(log.splitlines()))

    # ---- 영상 Range ----
    def test_video_range(self):
        fp = _env.TMP / "data" / "v.mp4"
        fp.write_bytes(b"0123456789")
        with mock.patch.object(api.reg, "video_file_path", return_value=fp):
            for rng, code, body, cr in (("bytes=-3", 206, b"789", "bytes 7-9/10"),
                                        ("bytes=-99", 206, b"0123456789", "bytes 0-9/10"),
                                        ("bytes=-0", 416, b"", "bytes */10"),
                                        ("bytes=2-4", 206, b"234", "bytes 2-4/10"),
                                        ("bytes=8-", 206, b"89", "bytes 8-9/10"),
                                        ("bytes=10-", 416, b"", "bytes */10")):
                with self.subTest(rng):
                    r = self.c.get("/api/parts/1/video/v/file", headers={"Range": rng})
                    self.assertEqual((code, body, cr), (r.status_code, r.content, r.headers["content-range"]))

    # ---- GT · 채점 ----
    def test_eval_ignores_weights_from_request(self):
        with mock.patch.object(api.ge, "start_eval", return_value={"job": "j"}) as m:
            self.assertEqual({"job": "j"}, self.c.post("/api/gt/eval", json={
                "parts": ["a"], "iou": 0.6, "report_conf": 0.7, "weights": "/tmp/x.pt"}).json())
        m.assert_called_once_with(["a"], 0.6, 0.7)

    def test_train_image_crop(self):
        _env.make_part("a", frames=1)

        def size(**q):
            r = self.c.get("/api/gt/train_image", params={"part": "a", "name": "v1_00000", **q})
            return Image.open(io.BytesIO(r.content)).size

        self.assertEqual((64, 48), size(crop=0))
        self.assertEqual(size(crop=1), size())
        self.assertNotEqual((64, 48), size())

    def test_gt_failures_are_200_with_error(self):
        (api.ge.SCAN_ROOT / "r1").mkdir(parents=True)
        (api.ge.SCAN_ROOT / "r1" / "collect.json").write_text("{}", encoding="utf-8")
        for r in (self.c.post("/api/gt/collect", json={"step": "abc"}),
                  self.c.get("/api/gt/collect/result", params={"run": "../x"}),
                  self.c.post("/api/gt/select", json={"run": None, "part": "a"})):
            self.assertEqual(200, r.status_code)
            self.assertTrue(r.json()["error"])
        self.assertFalse(api.sa._BUSY["on"])


if __name__ == "__main__":
    unittest.main()
