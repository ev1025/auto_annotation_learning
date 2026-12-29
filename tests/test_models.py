# -*- coding: utf-8 -*-
"""학습 작업 시작 · 상태 조회와 모델 적용 · 고정 · 삭제(sam2_autolabel)."""
import json
import shutil
import threading
import unittest
from unittest import mock

import _env
import sam2_autolabel as sa

RUN, OLD, NAMED = "260102_000000", "260101_000000", "기준 모델"      # NAMED: 규약 밖 이름이지만 meta.json 이 있다


class Base(unittest.TestCase):
    def setUp(self):
        _env.reset()
        sa._BUSY["on"] = False
        sa._ACTIVE.update(job=None, kind=None, session=None)
        sa.JOBS_DIR.mkdir(parents=True, exist_ok=True)


class RunId(Base):
    BAD = ("..", ".", "autolabels", "_jobs", str(_env.TMP / "data"), "../data", RUN + "/", RUN + "/.", RUN + ".",
           RUN + " ", "./" + RUN, OLD + "/../" + RUN)

    def setUp(self):
        super().setUp()
        _env.make_run(OLD)
        _env.make_run(NAMED)
        _env.make_run(RUN, served=True)
        p = mock.patch.object(sa, "_deploy_to_yolo_server")
        p.start()
        self.addCleanup(p.stop)

    def test_delete_refuses_anything_but_a_run(self):
        with mock.patch.object(shutil, "rmtree") as rm:        # 막지 못했을 때 정말 지우지 않게
            for bad in self.BAD:
                with self.subTest(bad):
                    self.assertEqual({"error": "해당 버전이 없습니다."}, sa.delete_model(bad))
            self.assertIn("서비스 중", sa.delete_model(RUN)["error"])
            rm.assert_not_called()

    def test_delete_removes_only_that_run(self):
        for mid in (OLD, NAMED):
            self.assertEqual({"ok": True, "model_id": mid}, sa.delete_model(mid))
            self.assertFalse((sa.RESULTS / mid).exists())
        self.assertTrue((sa.RESULTS / RUN / "model" / "best.pt").exists())

    def test_apply_rollback_pin_use_the_same_check(self):
        for bad in (OLD + "/", "x/../" + OLD, str(sa.RESULTS / OLD)):
            with self.subTest(bad):
                self.assertEqual({"error": "해당 버전이 없습니다."}, sa.rollback_to(bad))
                self.assertIn("없는 모델", sa.model_pin(bad, keep=True)["error"])
                with self.assertLogs(sa.logger, "WARNING"):
                    self.assertEqual(RUN, sa.apply_model(bad)["session"])      # 지금처럼 최신 run 으로 폴백
                self.assertEqual(RUN, sa._served_runid())
        for mid in (OLD, NAMED):
            self.assertTrue(sa.model_pin(mid, keep=True)["ok"])
            self.assertEqual(mid, sa.rollback_to(mid)["model_id"])
            self.assertEqual(mid, sa.apply_model(mid)["session"])
            self.assertEqual(mid, sa.served_model()["model_id"])


class Served(Base):
    def test_apply_and_rollback_swap_the_served_files(self):
        for r in (OLD, RUN):
            (_env.make_run(r) / "model" / "best.pt").write_bytes(r.encode())
        (sa.RESULTS / RUN / "model" / "model.onnx").write_bytes(b"onnx")
        cfg = _env.config
        cfg.YOLO_SERVER_DIR.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, cfg.YOLO_SERVER_DIR)
        pts, onnxs = [cfg.NEW_MODEL_PT, cfg.YOLO_SERVER_DIR / "model.pt"], [cfg.NEW_MODEL_ONNX, cfg.YOLO_SERVER_DIR / "model.onnx"]
        with mock.patch("urllib.request.urlopen") as call:
            sa.apply_model(RUN)
            self.assertEqual([RUN.encode()] * 2 + [b"onnx"] * 2, [p.read_bytes() for p in pts + onnxs])
            sa.rollback_to(OLD)
        self.assertEqual([OLD.encode()] * 2, [p.read_bytes() for p in pts])
        self.assertEqual([False] * 2, [p.exists() for p in onnxs])       # 앞 모델의 onnx 가 남으면 pt 와 어긋난다
        self.assertEqual([cfg.YOLO_SERVER_URL + "/reload"] * 2, [c.args[0].full_url for c in call.call_args_list])

    def test_prune_spares_served_and_pinned_runs(self):
        served, pinned, plain, newest = runs = [f"26010{i}_000000" for i in range(1, 5)]
        for r in runs:
            _env.make_run(r, served=r == served)
        self.assertTrue(sa.model_pin(pinned, keep=True)["ok"])
        sa._prune_runs(keep=1)
        self.assertEqual([served, pinned, newest], sorted(d.name for d in sa._run_dirs()))


class JobStatus(Base):
    def test_only_job_ids_reach_a_file(self):
        _env.make_run(RUN)
        (sa.JOBS_DIR / "0123abcd.json").write_text('{"stage": "train"}', encoding="utf-8")
        (sa.JOBS_DIR / "running.json").write_text('{"pid": 1}', encoding="utf-8")
        for bad in (f"../{RUN}/meta", str(sa.RESULTS / RUN / "meta"), "running", "0123abcd\n", "", None):
            with self.subTest(bad):
                self.assertEqual({"error": "unknown job"}, sa.job_status(bad))
                self.assertNotIn(bad, sa.JOBS)       # 여기 남으면 cancel 이 그 경로로 파일을 만든다
        self.assertEqual({"stage": "train"}, sa.job_status("0123abcd"))


class StartMulticlass(Base):
    def setUp(self):
        super().setUp()
        self.proc = mock.Mock(pid=0x7FFFFFFC)        # 없는 프로세스 번호
        self.proc.poll.return_value = None
        self.proc.kill.side_effect = lambda: setattr(self.proc.poll, "return_value", -9)

    def failed(self, why):
        with self.assertLogs(sa.logger, "ERROR"):
            self.assertIn(why, sa.start_multiclass(None, 3)["error"])
        self.assertFalse(sa._BUSY["on"])
        self.assertFalse((sa.JOBS_DIR / "running.json").exists())
        self.assertEqual({}, sa.active_job())

    def test_bad_number_does_not_lock(self):
        with self.assertRaises(ValueError):
            sa.start_multiclass(None, "x")
        self.assertFalse(sa._BUSY["on"])

    def test_unlocks_when_process_cannot_start(self):
        with mock.patch.object(sa.subprocess, "Popen", side_effect=OSError("no process")):
            self.failed("no process")

    def test_stops_its_child_when_failing_after_start(self):
        with mock.patch.object(sa.subprocess, "Popen", return_value=self.proc), \
                mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("no thread")):
            self.failed("no thread")
        self.proc.kill.assert_called_once()

    def test_runs_until_child_ends(self):
        end, before = threading.Event(), set(threading.enumerate())
        self.proc.wait.side_effect = lambda: end.wait(5) and 0
        with mock.patch.object(sa.subprocess, "Popen", return_value=self.proc) as popen:
            job = sa.start_multiclass(None, "3", ("a",), 1)["job"]
        try:
            spec = json.loads((sa.JOBS_DIR / f"{job}.spec.json").read_text(encoding="utf-8"))
            self.assertEqual({"job": job, "session": sa.PERSIST, "epochs": 3, "classes": ["a"], "augment": True,
                              "job_file": str(sa.JOBS_DIR / f"{job}.json")}, spec)
            self.assertTrue(popen.call_args.kwargs["stdout"].closed)       # 자식이 물려받았으니 부모 쪽은 닫는다
            self.assertTrue(sa._BUSY["on"])
            self.assertEqual(job, sa.active_job()["job"])
            self.assertEqual({"job": job, "pid": self.proc.pid},
                             json.loads((sa.JOBS_DIR / "running.json").read_text(encoding="utf-8")))
        finally:
            end.set()
            for t in set(threading.enumerate()) - before:
                t.join(5)
        self.assertFalse(sa._BUSY["on"])
        self.assertFalse((sa.JOBS_DIR / "running.json").exists())
        self.proc.kill.assert_not_called()


class Compare(Base):
    def test_unlocks_when_failing_at_the_first_line(self):
        sa._BUSY["on"] = True
        sa.JOBS["0000000a"] = {"stage": "compare", "running": True, "error": None}
        with mock.patch.object(sa, "_latest_run", side_effect=OSError("disk")), self.assertLogs(sa.logger, "ERROR"):
            sa._run_compare("0000000a", "s")
        self.assertFalse(sa._BUSY["on"])
        self.assertEqual({"stage": "error", "running": False, "error": "OSError: disk"}, sa.JOBS["0000000a"])

    def test_start(self):
        self.assertEqual({"error": "세션이 없습니다."}, sa.start_compare(None))
        got, done = [], threading.Event()
        with mock.patch.object(sa, "_run_compare", side_effect=lambda *a: (got.extend(a), done.set())):
            job = sa.start_compare("s", "")["job"]
            self.assertTrue(done.wait(5))
        self.assertEqual([job, "s", None], got)
        self.assertEqual({"stage": "compare", "running": True, "error": None}, sa.JOBS[job])
        self.assertEqual({"job": job, "kind": "compare", "session": "s"}, sa._ACTIVE)
        self.assertEqual({"error": "이미 실행 중입니다. 끝난 뒤 다시 시도하세요."}, sa.start_compare("s"))
        sa._BUSY["on"] = False


if __name__ == "__main__":
    unittest.main()
