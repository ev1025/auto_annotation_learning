# -*- coding: utf-8 -*-
"""학습 데이터 준비의 순수 계산(sam2_autolabel). 틀려도 오류 없이 학습만 망가지는 것들이다."""
import json
import os
import tempfile
import unittest
from pathlib import Path

import _env
import sam2_autolabel as sa


def _write(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


class StageLabels(unittest.TestCase):
    CODES = {"Igb_shim": 0, "unused": 1, "gear_box": 2}

    def setUp(self):
        _env.reset()
        self.oi, self.ol = _env.TMP / "results" / "in" / "images", _env.TMP / "results" / "in" / "labels"
        self.oi.mkdir(parents=True)
        self.ol.mkdir()
        _env.make_part("gear box", ("g1",), frames=2)
        _env.make_part("Igb_shim", ("v_2",), frames=4)
        _env.make_part("nocode", ("n",), frames=1)
        shim = sa.autolabel.AUTOLABELS / "Igb_shim"
        _write(shim / "labels" / "v_2_00000.txt", "0 0.1 0.2 0.3 0.4\nbroken\n0 0.5 0.6 0.7 0.8\n")
        _write(shim / "labels" / "v_2_00001.txt", "\n")                 # 빈 라벨
        (shim / "images" / "v_2" / "00002.jpg").unlink()                # 프레임 이미지 없음
        self.lbls = sorted(sa.autolabel.AUTOLABELS.glob("*/labels/*.txt"))

    def test_all_parts_reindexed(self):
        j = {}
        got = sa._stage_labels(j, self.lbls, None, self.CODES, self.oi, self.ol)
        self.assertEqual((["Igb_shim", "gear_box"], {"Igb_shim": 2, "gear_box": 2}, {"nocode": 1}, 7), got)
        self.assertEqual({"ingest_total": 7, "ingest_done": 7}, j)
        stems = ["g1_00000", "g1_00001", "v_2_00000", "v_2_00003"]
        self.assertEqual(stems, sorted(p.stem for p in self.oi.iterdir()))
        self.assertEqual(stems, sorted(p.stem for p in self.ol.iterdir()))
        self.assertEqual("0 0.1 0.2 0.3 0.4\n0 0.5 0.6 0.7 0.8\n",
                         (self.ol / "v_2_00000.txt").read_text(encoding="utf-8"))
        self.assertEqual("1 0.5 0.5 0.2 0.2\n",                         # 코드표 번호 2 가 아니라 학습 부품 순번 1
                         (self.ol / "g1_00001.txt").read_text(encoding="utf-8"))
        self.assertEqual((sa.autolabel.AUTOLABELS / "gear box" / "images" / "g1" / "00001.jpg").read_bytes(),
                         (self.oi / "g1_00001.jpg").read_bytes())

    def test_only_selected_parts(self):
        got = sa._stage_labels({}, self.lbls, {"gear_box"}, self.CODES, self.oi, self.ol)
        self.assertEqual((["gear_box"], {"gear_box": 2}, {}, 2), got)
        self.assertEqual("0 0.5 0.5 0.2 0.2\n", (self.ol / "g1_00000.txt").read_text(encoding="utf-8"))

    def test_cancel_stops_before_copy(self):
        with self.assertRaises(sa._Cancelled):
            sa._stage_labels({"cancel": True}, self.lbls, None, self.CODES, self.oi, self.ol)
        self.assertEqual([], list(self.oi.iterdir()))


class Boxes(unittest.TestCase):
    def test_xyxy_to_yolo(self):
        self.assertEqual((0.25, 0.5, 0.3, 0.6), sa._xyxy_to_yolo((20, 10, 80, 40), 200, 50))


class SynthPool(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=_env.TMP)
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)

    def _key(self, n_syn=10, **labels):
        ol = Path(tempfile.mkdtemp(dir=self.d))
        for name, text in labels.items():
            _write(ol / f"{name}.txt", text)
        return sa._pool_key(ol, n_syn, ["x/b2.jpg", "y/b1.jpg"], [None])

    def test_key(self):
        a, b = "0 0.5 0.5 0.2 0.2\n", "1 0.1 0.2 0.3 0.4\n"
        key = self._key(v_00000=a, v_00001=b)
        self.assertEqual("e06fa12d51e6", key)       # 이 값이 바뀌면 만들어 둔 보관소를 못 쓴다
        self.assertEqual(key, self._key(v_00000="7" + a[1:], v_00001=b, syn_00000=a))   # 클래스 번호 · 합성분은 안 본다
        self.assertNotEqual(key, self._key(v_00000=a, v_00001=b.replace("0.4", "0.5")))
        self.assertNotEqual(key, self._key(n_syn=11, v_00000=a, v_00001=b))

    def test_reuse_rewrites_class_numbers(self):
        pool, oi, ol = self.d / "pool", self.d / "images", self.d / "labels"
        for d in (pool, oi, ol):
            d.mkdir()
        box = [0.5, 0.5, 0.2, 0.1]
        boxes = {"syn_00000": [["shim", *box], ["gone", *box]], "syn_00001": [["gone", *box]],
                 "syn_00002": [["gear", *box]], "syn_00003": [["gear", *box]], "syn_00004": [["gear", *box]]}
        for name in boxes:
            (pool / f"{name}.jpg").write_bytes(name.encode())
        (pool / "syn_00002.jpg").unlink()
        _write(pool / "boxes.json", json.dumps(boxes))
        made = sa._pool_reuse(pool, oi, ol, 2, {"gear": 0, "shim": 1}, lambda *a: None)
        self.assertEqual(2, made)
        self.assertEqual({"syn_00000": "1 0.500000 0.500000 0.200000 0.100000\n",
                          "syn_00003": "0 0.500000 0.500000 0.200000 0.100000\n"},
                         {p.stem: p.read_text(encoding="utf-8") for p in ol.iterdir()})
        self.assertEqual(["syn_00000.jpg", "syn_00003.jpg"], sorted(p.name for p in oi.iterdir()))
        self.assertEqual(b"syn_00003", (oi / "syn_00003.jpg").read_bytes())

    def test_reuse_nothing_when_boxes_missing_or_broken(self):
        self.assertEqual(0, sa._pool_reuse(self.d, self.d, self.d, 2, {}, print))
        _write(self.d / "boxes.json", "{")
        self.assertEqual(0, sa._pool_reuse(self.d, self.d, self.d, 2, {}, print))


class CsvEpochs(unittest.TestCase):
    def test_latest_file_and_partial_rows(self):
        with tempfile.TemporaryDirectory(dir=_env.TMP) as d:
            self.assertEqual([], sa._csv_epochs(d))
            old, new = Path(d) / "a" / "results.csv", Path(d) / "b" / "results.csv"
            _write(old, "epoch\n9\n")
            os.utime(old, (1, 1))
            _write(new, "  epoch, train/box_loss, metrics/mAP50(B)\n1, 1.23456, 0.5\n2, , nan?\n3, 1.0")
            rows = sa._csv_epochs(d)
        self.assertEqual([(1, 1.2346, 0.5), (2, None, None)],        # 쓰는 중인 마지막 줄은 다음에 읽는다
                         [(r["epoch"], r["box"], r["map50"]) for r in rows])
        self.assertIsNone(rows[0]["cls"])                             # 파일에 없는 열


if __name__ == "__main__":
    unittest.main()
