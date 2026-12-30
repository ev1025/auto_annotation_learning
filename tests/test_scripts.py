# -*- coding: utf-8 -*-
"""채점 도구: 평가셋 합치기 · 코드표 읽기 · 적중 판정, 측정 실패 사유가 결과에 남는지."""
import contextlib
import io
import json
import os
import runpy
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import _env

sys.path += [str(_env.ROOT / "scripts"), str(_env.ROOT / "scripts" / "experiments")]
import build_multiclass   # noqa: E402
import compare_models_gt   # noqa: E402
import eval_gt   # noqa: E402
import gt_bootstrap   # noqa: E402
import sam2_autolabel as sa   # noqa: E402
from ultralytics.utils import YAML   # noqa: E402

PARTS = _env.config.PARTS_ROOT


def make_gt(part, labels):
    """labels = {이미지 이름: 라벨 글, 라벨 파일이 없으면 None}"""
    for d in ("images", "labels"):
        (PARTS / part / "gt" / d).mkdir(parents=True)
    for stem, text in labels.items():
        (PARTS / part / "gt" / "images" / f"{stem}.jpg").write_bytes(b"x")
        if text is not None:
            (PARTS / part / "gt" / "labels" / f"{stem}.txt").write_text(text, encoding="utf-8")


class GtDataset(unittest.TestCase):
    def setUp(self):
        _env.reset()
        p = mock.patch.object(eval_gt, "PARTS_ROOT", PARTS)
        p.start()
        self.addCleanup(p.stop)
        make_gt("b", {"f1": "0 0.5 0.5 0.2 0.2\n0 0.1 0.1 0.1 0.1\n", "nolabel": None})
        make_gt("unknown", {"f1": "0 0.5 0.5 0.2 0.2\n"})

    def test_build_dataset_remaps_class_and_skips_unlabeled(self):
        out = _env.TMP / "results" / "gt"
        _, info = eval_gt.build_dataset(["b", "unknown"], {0: "a", 1: "b"}, out)
        self.assertEqual({"parts": ["b"], "skipped": ["unknown"], "images": 1, "boxes": 2}, info)
        self.assertEqual(["b__f1.jpg"], os.listdir(out / "images"))
        self.assertEqual("1 0.5 0.5 0.2 0.2\n1 0.1 0.1 0.1 0.1\n",
                         (out / "labels" / "b__f1.txt").read_text(encoding="utf-8"))

    def test_compare_uses_same_dataset_and_records_error(self):
        weights = _env.make_run("r1") / "model" / "best.pt"
        # ap50 이 비어 있어 클래스별 값을 꺼내다 IndexError 가 난다
        box = SimpleNamespace(ap_class_index=[1], ap50=[], map50=.5, map=.4, mp=.3, mr=.2)
        model = SimpleNamespace(names={0: "a", 1: "b"}, val=lambda **kw: SimpleNamespace(box=box),
                                model=SimpleNamespace(parameters=lambda: []))
        said = io.StringIO()
        with mock.patch.dict(sys.modules, ultralytics=SimpleNamespace(YOLO=lambda w: model)), \
                mock.patch.object(compare_models_gt, "OUT", _env.TMP / "results" / "cmp"), \
                contextlib.redirect_stdout(said):
            compare_models_gt.main([str(weights)])
        row = json.loads(next((_env.TMP / "results" / "cmp").glob("*/results.json")).read_text(encoding="utf-8"))[0]
        self.assertEqual((1, ["b"]), (row["gt_images"], row["gt_parts"]))
        self.assertEqual({"error": "IndexError"}, row["per_class_ap50"])
        self.assertIn("IndexError: list index out of range", said.getvalue())


class DataYaml(unittest.TestCase):
    """data.yaml 에 적은 부품 이름을 ultralytics 가 글자 그대로 읽는지(대시보드 학습 · 스크립트 3개)."""
    NAMES = ["412_010_100", "Igb_nut", "no", "null", "볼트"]      # 이름순. 대시보드 학습은 이 순서로 번호를 매긴다

    def test_class_names_are_read_back_as_written(self):
        _env.reset()
        for n in self.NAMES:
            _env.make_part(n, frames=5)
        table = PARTS / "parts" / "part_codes.json"
        table.parent.mkdir()
        table.write_text(json.dumps({n: i for i, n in enumerate(self.NAMES)}), encoding="utf-8")
        got, where = [], []
        self.addCleanup(os.chdir, os.getcwd())       # 실험 스크립트 두 개는 작업 폴더를 옮긴다

        def train(data, **kw):                  # 학습은 하지 않고 ultralytics 가 이름을 어떻게 읽는지만 본다
            got.append(YAML.load(data)["names"])
            raise RuntimeError("stop")

        def yolo(weights):
            where.append(os.getcwd())
            return SimpleNamespace(add_callback=lambda *a: None, train=train)

        with mock.patch.dict(sys.modules, ultralytics=SimpleNamespace(YOLO=yolo)), \
                mock.patch.dict(sa.JOBS, t={}), \
                mock.patch.multiple(build_multiclass, BASE=str(_env.TMP), PART_CODES=str(table)), \
                mock.patch.object(sys, "argv", ["x", "--labels", str(_env.TMP)]), \
                mock.patch.dict(os.environ, XR_BASE=".", XR_CLASSES=",".join(self.NAMES)), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            sa._run_multiclass("t", "s", 1)     # 오류는 안에서 받아 기록한다
            yml, _ = eval_gt.build_dataset([], dict(enumerate(self.NAMES)), _env.TMP / "results" / "gt")
            got.append(YAML.load(yml)["names"])
            for name in ("build_multiclass.py", "train_2class_server.py"):
                os.chdir(_env.TMP)                   # 저장소 맨 위에서 XR_BASE=. 로 돌린다
                with self.assertRaisesRegex(RuntimeError, "stop"):
                    runpy.run_path(str(_env.ROOT / "scripts" / "experiments" / name), run_name="__main__")
        self.assertEqual([dict(enumerate(self.NAMES))] * 4, got)
        self.assertEqual([str(_env.config.PRETRAINED_DIR)] * 2, where[-2:])     # 받아 온 모델은 스크립트에서도 한 폴더에 모인다


class BenchInfer(unittest.TestCase):
    def test_onnx_export_failure_is_recorded(self):
        _env.reset()
        out = _env.TMP / "results" / "bench" / "t"
        (out / "runs" / "m" / "weights").mkdir(parents=True)
        (out / "runs" / "m" / "weights" / "best.pt").write_bytes(b"x")
        (out / "val.txt").write_text("a.jpg\n", encoding="utf-8")
        yolo = mock.Mock()
        yolo.export.side_effect = RuntimeError("no onnx")
        ort = SimpleNamespace(get_available_providers=lambda: ["CUDAExecutionProvider"])
        said = io.StringIO()
        with mock.patch.dict(sys.modules, ultralytics=SimpleNamespace(YOLO=lambda w: yolo), onnxruntime=ort), \
                mock.patch.dict(os.environ, XR_BASE=str(_env.TMP)), \
                mock.patch.object(sys, "argv", ["bench_infer.py", "t"]), contextlib.redirect_stdout(said):
            runpy.run_path(str(_env.ROOT / "scripts" / "experiments" / "bench_infer.py"))
        row = json.loads((out / "infer.json").read_text(encoding="utf-8"))["rows"][0]
        self.assertEqual({"error": "RuntimeError"}, row["onnx_cpu"])
        self.assertEqual({"error": "RuntimeError"}, row["onnx_gpu"])
        self.assertIn("RuntimeError: no onnx", said.getvalue())


class PureFunctions(unittest.TestCase):
    def test_load_classes_orders_by_code(self):
        _env.reset()
        table = _env.TMP / "data" / "part_codes.json"
        table.write_text('{"nut": 7, "bolt": 2, "볼트": 5}', encoding="utf-8")
        with mock.patch.object(build_multiclass, "PART_CODES", str(table)):
            self.assertEqual((["bolt", "볼트", "nut"], {"bolt": 0, "볼트": 1, "nut": 2}),
                             build_multiclass.load_classes())

    def test_hit_vector(self):
        gt = [0, 0, 10, 10]
        preds = {"hit": [[0, 0, 10, 6, .7, "a"]],         # conf 가 임계값과 같으면 센다
                 "far": [[0, 0, 10, 4, .9, "a"]],
                 "low": [[0, 0, 10, 10, .69, "a"]],
                 "other": [[0, 0, 10, 10, .9, "b"]],
                 "none": []}
        data = {"images": [{"file": f, "part": "a", "gt": [gt]} for f in preds],
                "exps": [{"id": "e", "models": {"m": {f: {"p": p} for f, p in preds.items()}}}]}
        self.assertEqual([1, 0, 0, 0, 0], gt_bootstrap.hit_vector(data, "e", "m", .7))


if __name__ == "__main__":
    unittest.main()
