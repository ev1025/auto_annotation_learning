# -*- coding: utf-8 -*-
"""YOLO 추론 서버(backend/yolo_server/server.py). 모델은 올리지 않고 대역을 쓴다."""
import io
import json
import unittest
from types import SimpleNamespace
from unittest import mock

import _env   # noqa: F401 - 경로 준비
import numpy as np
import server
from fastapi import UploadFile
from PIL import Image


def det(cls, x, y, w, h, conf):
    return {"detection_class": cls, "confidence": conf, "bbox": {"x": x, "y": y, "w": w, "h": h}}


def fake_model(fail=False):
    """감지 0건을 돌려주는 모델 대역. fail 이면 추론에서 터진다."""
    return SimpleNamespace(names={0: "nut"}, predict=mock.Mock(
        side_effect=RuntimeError("추론 실패") if fail else None,
        return_value=[SimpleNamespace(names={0: "nut"}, boxes=None)]))


class DropNested(unittest.TestCase):
    def test_same_part_inside_keeps_more_confident(self):
        wide, narrow = det("a_test", 0, 0, 100, 100, 0.9), det("a_test", 20, 20, 40, 40, 0.8)
        self.assertEqual([wide], server.drop_nested([wide, narrow]))
        # 좁은 쪽이 더 확실하면 좁은 것이 앞에 온다
        wide, narrow = det("a_test", 0, 0, 100, 100, 0.7), det("a_test", 20, 20, 40, 40, 0.95)
        self.assertEqual(narrow, server.drop_nested([wide, narrow])[0])

    def test_same_part_apart_keeps_both(self):
        self.assertEqual(2, len(server.drop_nested([det("nut", 0, 0, 50, 50, 0.9), det("nut", 200, 200, 50, 50, 0.9)])))

    def test_different_parts_nested_keeps_both(self):
        self.assertEqual(2, len(server.drop_nested([det("nut", 0, 0, 100, 100, 0.9),
                                                    det("washer", 20, 20, 40, 40, 0.8)])))

    def test_half_overlap_keeps_both(self):
        self.assertEqual(2, len(server.drop_nested([det("nut", 0, 0, 100, 100, 0.9), det("nut", 80, 0, 40, 100, 0.8)])))

    def test_empty(self):
        self.assertEqual([], server.drop_nested([]))


class ToDetections(unittest.TestCase):
    def test_xyxy_to_xywh_rounding_and_unknown_class(self):
        got = server.to_detections(np.array([[10.126, 20, 110.5, 70.25], [0, 0, 1, 2]]), np.array([0, 7]),
                                   np.array([0.92349, 0.7]), {0: "nut"})
        self.assertEqual([
            {"detection_class": "nut", "detection_code": 0, "confidence": 0.923,
             "bbox": {"x": 10.13, "y": 20.0, "w": 100.37, "h": 50.25}},
            {"detection_class": "7", "detection_code": 7, "confidence": 0.7,
             "bbox": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 2.0}}], got)
        json.dumps(got)   # numpy 값이 섞이면 응답으로 못 나간다


class Endpoints(unittest.TestCase):
    def setUp(self):
        self.old = fake_model()
        p = mock.patch.dict(server.STATE, {"model": self.old}, clear=True)
        p.start()
        self.addCleanup(p.stop)

    def test_upload_over_limit_is_rejected_without_reading_all(self):
        buf = io.BytesIO()
        Image.new("RGB", (8, 8)).save(buf, "JPEG")
        jpg = buf.getvalue()          # JPEG 는 끝에 붙은 바이트를 무시하므로 크기만 늘릴 수 있다
        with mock.patch.object(server, "MAX_UPLOAD", 2000, create=True):
            self.assertEqual(0, server.detect(UploadFile(io.BytesIO(jpg.ljust(2000, b"\0"))), "T")["detection_count"])
            big = io.BytesIO(jpg.ljust(9000, b"\0"))
            r = server.detect(UploadFile(big), "T")
        self.assertIsInstance(r, server.JSONResponse)
        self.assertEqual((400, {"error": "invalid_image"}), (r.status_code, json.loads(r.body)))
        self.assertEqual(2001, big.tell())

    def test_reload_failure_keeps_old_model(self):
        for yolo in (mock.Mock(side_effect=RuntimeError("복사 중인 파일")), mock.Mock(return_value=fake_model(fail=True))):
            with mock.patch.object(server, "YOLO", yolo), self.assertLogs(level="ERROR"):
                r = server.reload_model()
            self.assertEqual((500, {"error": "reload_failed"}), (r.status_code, json.loads(r.body)))
            self.assertIs(self.old, server.STATE["model"])
            self.assertFalse(server.INFER_LOCK.locked())

    def test_reload_swaps_model(self):
        new = fake_model()
        with mock.patch.object(server, "YOLO", return_value=new):
            self.assertEqual({"ok": True, "model": server.MODEL_PATH.name, "classes": {"0": "nut"}}, server.reload_model())
        self.assertIs(new, server.STATE["model"])


if __name__ == "__main__":
    unittest.main()
