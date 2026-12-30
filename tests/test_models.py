# -*- coding: utf-8 -*-
"""학습 작업 시작 · 상태 조회와 모델 적용 · 고정 · 삭제(sam2_autolabel)."""
import json
import shutil
import subprocess
import sys
import threading
import unittest
from pathlib import Path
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

    JID = "0123abcd"

    def _left(self, pid=0x7FFFFFFC, **d):                    # 없는 프로세스 번호
        """학습 프로세스가 남긴 상태 파일과 '학습 중' 표시."""
        sa._job_file(self.JID).write_text(json.dumps({"stage": "train", "running": True, "error": None, "epoch": 3, **d}), encoding="utf-8")
        (sa.JOBS_DIR / "running.json").write_text(json.dumps({"job": self.JID, "pid": pid}), encoding="utf-8")

    def test_killed_training_is_an_error(self):
        """강제로 끝난 프로세스는 마지막 상태를 못 남긴다. 서버를 다시 켜면 _PROC 도 비어 있다."""
        for name, proc in (("서버는 그대로", {self.JID: mock.Mock(**{"poll.return_value": -9})}), ("서버를 다시 켬", {})):
            with self.subTest(name), mock.patch.dict(sa._PROC, proc, clear=True):
                self._left()
                d = sa.job_status(self.JID)
                self.assertEqual(("error", False, 3), (d["stage"], d["running"], d["epoch"]))
                self.assertIn("다시 시작", d["error"])
                for stage in ("done", "cancelled"):          # 끝까지 갔거나 사람이 멈춘 학습은 오류가 아니다
                    self._left(stage=stage, running=False)
                    self.assertEqual((stage, None), (sa.job_status(self.JID)["stage"], sa.job_status(self.JID)["error"]))

    def test_restarted_server_checks_the_pid_is_still_the_training(self):
        """서버만 다시 켰으면 학습은 살아 있다. 컨테이너를 다시 켜면 그 번호를 다른 프로세스가 쓸 수 있다."""
        for arg, running in ((f"{self.JID}.spec.json", True), ("dashboard_api.py", False)):
            with subprocess.Popen([sys.executable, "-c", "input()", arg], stdin=subprocess.PIPE) as p, self.subTest(arg):
                self._left(pid=p.pid)
                self.assertEqual(running, sa.job_status(self.JID)["running"])
                self.assertEqual(running, bool(sa._running_child()))
                sa._job_file("fedcba98").write_text('{"stage": "train", "running": true}', encoding="utf-8")
                self.assertFalse(sa.job_status("fedcba98")["running"])      # 도는 것은 다른 학습이다
                p.communicate(b"\n")
            self.assertEqual("error", sa.job_status(self.JID)["stage"])      # 방금 끝난 번호

    def test_finishing_while_asked_is_not_a_crash(self):
        """상태를 묻는 순간 정상으로 끝나면 마지막 상태를 읽어야 한다."""
        def poll():
            self._left(stage="done", running=False)
            return 0
        self._left()
        with mock.patch.dict(sa._PROC, {self.JID: mock.Mock(poll=poll)}):
            self.assertEqual("done", sa.job_status(self.JID)["stage"])

    def test_last_state_is_written_even_while_it_is_read(self):
        """윈도우는 화면이 상태 파일을 읽는 순간 그 파일을 못 바꾼다. 마지막 상태를 놓치면 끝난 학습이 죽은 것으로 보인다."""
        self._left()
        real, left = Path.replace, [1, 1]                    # 두 번 막히고 세 번째에 된다

        def replace(p, to):
            if left:
                left.pop()
                raise PermissionError("in use")
            return real(p, to)

        with mock.patch.object(Path, "replace", replace), mock.patch.object(sa.time, "sleep"):
            sa.JobIO(sa._job_file(self.JID), stage="done", running=False).flush(force=True)
        self.assertEqual("done", sa.job_status(self.JID)["stage"])

    def test_ctrl_c_is_not_a_normal_end(self):
        import train_proc
        spec = sa.JOBS_DIR / "spec.json"
        spec.write_text(json.dumps({"job": self.JID, "session": "s", "epochs": 1, "job_file": str(sa._job_file(self.JID))}), encoding="utf-8")
        self.addCleanup(sa._BUSY.update, on=False)
        with mock.patch.object(sa, "_run_multiclass", side_effect=KeyboardInterrupt), \
                mock.patch.object(sys, "argv", ["train_proc.py", str(spec)]), self.assertRaises(KeyboardInterrupt):
            train_proc.main()
        self.assertEqual("error", sa.job_status(self.JID)["stage"])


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
            # Ultralytics 는 시작 모델을 작업 폴더에서 찾고 없으면 거기에 내려받는다. 저장소 맨 위에 쌓이면 안 된다
            cwd = Path(popen.call_args.kwargs["cwd"])
            self.assertEqual(sa.config.MODELS_DIR / "pretrained", cwd)
            self.assertTrue(cwd.is_dir())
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
