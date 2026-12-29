# -*- coding: utf-8 -*-
"""시험 격리와 작업 시작 공용 함수(sam2_autolabel.start_job)."""
import threading
import unittest
from unittest import mock

import _env
import sam2_autolabel as sa


class Isolation(unittest.TestCase):
    def test_paths_and_db_are_temporary(self):
        from db.session import DB_URL
        for p in (sa.RESULTS, sa.JOBS_DIR, sa.LOG_DIR, sa.autolabel.AUTOLABELS, sa.config.NEW_MODEL_PT,
                  sa.config.YOLO_SERVER_DIR):
            self.assertTrue(p.is_relative_to(_env.TMP), p)
        self.assertIn(_env.TMP.as_posix(), DB_URL)


class StartJob(unittest.TestCase):
    def setUp(self):
        sa._BUSY["on"] = False

    def test_one_at_a_time_then_released(self):
        go, done = threading.Event(), threading.Event()

        def work(jid, x):
            go.wait(5)
            sa.JOBS[jid].update(got=x, running=False)
            sa._BUSY["on"] = False
            done.set()

        r = sa.start_job(work, 7, active={"kind": "t", "session": "s"}, stage="scan", total=3)
        self.assertEqual({"stage": "scan", "running": True, "error": None, "total": 3}, sa.JOBS[r["job"]])
        self.assertEqual({"job": r["job"], "kind": "t", "session": "s"}, sa._ACTIVE)
        self.assertIn("이미 실행 중", sa.start_job(work, 8)["error"])
        go.set()
        self.assertTrue(done.wait(5))
        self.assertEqual(7, sa.JOBS[r["job"]]["got"])
        self.assertFalse(sa._BUSY["on"])

    def test_lock_released_when_thread_cannot_start(self):
        with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("no thread")), \
                self.assertLogs(sa.logger, "ERROR"):
            self.assertIn("no thread", sa.start_job(lambda jid: None, active={"kind": "t"})["error"])
        self.assertFalse(sa._BUSY["on"])
        self.assertEqual({}, sa.active_job())


if __name__ == "__main__":
    unittest.main()
