# -*- coding: utf-8 -*-
"""채점(gt_eval)의 순수 계산 · 라벨 읽기 · 프레임별 TP 표시."""
import contextlib
import io
import json
import sys
import types
import unittest
from unittest import mock

import _env
import cv2
import gt_eval as ge
import numpy as np
import torch

BOX = (0, 0, 10, 10)


def make_gt(part, name, text, size=(100, 100)):
    imgs, lbls = ge._gt_dirs(part)
    imgs.mkdir(parents=True, exist_ok=True)
    lbls.mkdir(parents=True, exist_ok=True)
    ge._wr(imgs / (name + ".jpg"), np.zeros((size[1], size[0], 3), np.uint8))
    lp = lbls / (name + ".txt")
    lp.write_text(text, encoding="utf-8")
    return lp


class Calc(unittest.TestCase):
    def test_selfcheck(self):
        with contextlib.redirect_stdout(io.StringIO()):
            ge._selfcheck()

    def test_iou_touching_or_empty_boxes(self):
        self.assertEqual(0.0, ge._iou(BOX, (10, 0, 20, 10)))
        self.assertEqual(0.0, ge._iou((5, 5, 5, 5), (5, 5, 5, 5)))
        self.assertAlmostEqual(25 / 175, ge._iou(BOX, (5, 5, 15, 15)))

    def test_match_takes_best_unused_gt(self):
        gts = {"a": [(0, 0, 10, 10), (2, 0, 12, 10)]}
        dets = [(0.5, "a", (2, 0, 12, 10)),       # 가장 잘 맞는 GT 는 이미 쓰여서 남은 것(IoU 80/120)과 맞는다
                (0.9, "a", (2, 0, 12, 10)),
                (0.4, "a", (0, 0, 10, 10)),       # 남은 GT 가 없다
                (0.3, "none", BOX)]               # GT 가 없는 이미지
        self.assertEqual([(0.9, "a", True), (0.5, "a", True), (0.4, "a", False), (0.3, "none", False)],
                         ge._match(dets, gts, 0.5))

    def test_ap_uses_envelope(self):
        flags = [(0.9, "a", False), (0.8, "a", True), (0.7, "b", True)]
        ap, rec, pre = ge._ap(flags, 2)
        self.assertAlmostEqual(2 / 3, ap)         # 포락선이 없으면 0.5 * 1/2 + 0.5 * 2/3
        self.assertEqual([0.0, 0.5, 1.0], rec)
        self.assertEqual([0.0, 0.5, 2 / 3], pre)

    def test_at_conf_includes_threshold(self):
        flags = [(0.9, "a", True), (0.5, "a", False), (0.4, "b", True)]
        self.assertEqual((1, 1, 3, 0.5, 0.25), ge._at_conf(flags, 4, 0.5)[:5])
        self.assertAlmostEqual(1 / 3, ge._at_conf(flags, 4, 0.5)[5])
        self.assertEqual((0, 0, 0, 0.0, 0.0, 0.0), ge._at_conf([], 0, 0.5))

    def test_thin_keeps_both_ends(self):
        self.assertEqual(([0.12346], [1.0]), ge._thin([0.123456], [1.0]))
        rec, pre = ge._thin([i / 1000 for i in range(1001)], [1 - i / 1000 for i in range(1001)], cap=5)
        self.assertEqual([0.0, 0.25, 0.5, 0.75, 1.0], rec)
        self.assertEqual([1.0, 0.75, 0.5, 0.25, 0.0], pre)

    def test_norm_boxes(self):
        self.assertEqual(([[0.5, 0.5, 0.2, 1.0]], None),
                         ge._norm_boxes([["0.5", 0.5, 0.2, 7], [0.5, 0.5, 0.2, 0.001]]))
        self.assertEqual(([], None), ge._norm_boxes([]))
        for bad in ("x", [[0.5, 0.5]], [[0.5, 0.5, "x", 0.1]]):
            bx, err = ge._norm_boxes(bad)
            self.assertIsNone(bx)
            self.assertTrue(err)

    def test_split_name(self):
        self.assertEqual(("v_1", 60), ge._split_name("v_1_00060"))
        self.assertEqual(("v_last", 0), ge._split_name("v_last"))


class Files(unittest.TestCase):
    def setUp(self):
        _env.reset()

    def test_broken_label_line(self):
        part = ge.GT_PARTS[0]
        lp = make_gt(part, "v_00000", "0 0.5 0.5 0.2 0.4\n\n0 0.5\n0 0.5 x 0.2 0.4\n")
        self.assertEqual([(40, 30, 60, 70)], ge._label_boxes_px(lp, 100, 100))
        self.assertEqual([[0.5, 0.5, 0.2, 0.4]], ge._file_boxes(part, "v_00000"))
        self.assertEqual({"boxes": [[0.5, 0.5, 0.2, 0.4]], "src": "file"}, ge.label_of(part, "v", 0))
        # 채점이 이 줄을 말없이 빼면 GT 수가 줄어 판정값이 바뀐다
        with self.assertRaisesRegex(ValueError, "v_00000.txt"):
            ge._load_gt(part)

    def evaluate(self, parts, conf, cls, xyxy, iou=0.5):
        """모델만 대역으로 바꾸고 채점을 끝까지 돌린다. 어느 이미지든 같은 검출을 준다."""
        boxes = types.SimpleNamespace(conf=torch.tensor(conf), cls=torch.tensor(cls), xyxy=torch.tensor(xyxy))
        self.predict = mock.Mock(return_value=[types.SimpleNamespace(boxes=boxes)])
        model = types.SimpleNamespace(names=dict(enumerate(parts)), predict=self.predict)
        ge.sa.JOBS["t"] = {}
        with mock.patch.dict(sys.modules, ultralytics=types.SimpleNamespace(YOLO=lambda w: model)):
            ge._run_eval("t", parts, iou, ge.REPORT_CONF)
        job = ge.sa.JOBS.pop("t")
        self.assertEqual("done", job["stage"], job)
        return job

    def test_map_and_verdict(self):
        _env.make_run("260101_000000", served=True)
        a, b = ge.GT_PARTS[:2]
        make_gt(a, "v_00000", "0 0.25 0.5 0.2 0.4\n", size=(200, 100))       # (30, 30, 70, 70)
        make_gt(b, "v_00000", "0 0.75 0.5 0.1 0.6\n", size=(200, 100))       # (140, 20, 160, 80)
        # b 의 첫 검출은 a 자리라 FP, 둘째는 GT 와 IoU 800/1200
        dets = ([0.9, 0.8, 0.7], [0.0, 1.0, 1.0],
                [[30.0, 30.0, 70.0, 70.0], [30.0, 30.0, 70.0, 70.0], [140.0, 20.0, 160.0, 60.0]])
        for iou, ap_b, pct, verdict in ((0.5, 0.5, 75.0, "pass"), (0.7, 0.0, 50.0, "fail")):
            r = self.evaluate([a, b], *dets, iou=iou)["result"]
            self.assertEqual({a: 1.0, b: ap_b}, {c["part"]: c["ap"] for c in r["classes"]})
            self.assertEqual((pct, verdict), (r["map50_pct"], r["verdict"]))
            self.predict.assert_called_once_with(source=mock.ANY, conf=ge.CURVE_CONF, imgsz=ge.EVAL_IMGSZ, verbose=False)

    def test_same_conf_detections_are_marked_one_by_one(self):
        part = ge.GT_PARTS[0]
        make_gt(part, "v_00000", "0 0.2 0.2 0.2 0.2\n")
        _env.make_run("260101_000000", served=True)
        # 낮은 conf 를 맨 앞에 둔다. 검출은 conf 순서로 쌓이지 않으므로 정렬한 뒤 짝지어야 맞는다
        job = self.evaluate([part], [0.4, 0.5, 0.5], [0.0, 0.0, 0.0],
                            [[40.0, 40.0, 50.0, 50.0], [10.0, 10.0, 30.0, 30.0], [60.0, 60.0, 80.0, 80.0]])
        c = job["result"]["classes"][0]
        self.assertEqual((1, 2, 0), (c["tp"], c["fp"], c["fn"]))
        out = ge.EVAL_ROOT / job["run"]
        pred = json.loads((out / "detail.json").read_text(encoding="utf-8"))[part]["v_00000"]["pred"]
        self.assertEqual([(10, 1), (60, 0), (40, 0)], [(p[0], p[6]) for p in pred])
        self.assertIn(f"{part},v_00000,1,1,2,0", (out / "프레임별_결과.csv").read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    unittest.main()
