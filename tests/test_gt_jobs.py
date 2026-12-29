# -*- coding: utf-8 -*-
"""gt_eval 의 작업 시작(잠금 · 초기 상태)과 이름 검사."""
import json
import threading
import unittest
from unittest import mock

import _env
import gt_eval as ge
import sam2_autolabel as sa


class StartJobs(unittest.TestCase):
    def setUp(self):
        _env.reset()                                      # GT 라벨이 남아 있으면 채점 대상이 달라진다
        sa._BUSY["on"] = False
        self.addCleanup(sa._BUSY.update, on=False)
        for p in (mock.patch.object(ge, "_video_of", return_value=True),
                  mock.patch.object(sa, "CKPT", _env.TMP)):      # 있는 경로이기만 하면 된다
            p.start()
            self.addCleanup(p.stop)

    # (시작, 작업 함수, 작업 인자, JOBS 초기값, _ACTIVE 에 올리는 값)
    CASES = (
        (lambda: ge.start_scan(["v1"], "7", None), "_run_scan", (["v1"], 7, 0.1),
         {"stage": "scan", "done": 0, "total": 0, "note": "준비 중"}, None),
        (lambda: ge.start_propagate("p", "v1", "3", (.5, .5, .1, .1), 4), "_run_propagate",
         ("v1", 3, [.5, .5, .1, .1], 4),
         {"stage": "propagate", "done": 0, "total": 8, "note": "준비 중", "part": "p"}, None),
        (lambda: ge.start_eval(), "_run_eval", (ge.GT_PARTS, 0.5, ge.REPORT_CONF, None),
         {"stage": "eval", "done": 0, "total": 0, "note": "준비 중", "log": []}, None),
        (lambda: ge.start_collect("9"), "_run_collect", (9,),
         {"stage": "start"}, {"kind": "gt_collect", "session": "gt"}),
    )

    def test_start_state(self):
        for start, target, args, state, active in self.CASES:
            with self.subTest(target), mock.patch.object(threading, "Thread") as th, \
                    mock.patch.dict(sa._ACTIVE, clear=True):
                jid = start()["job"]
                self.assertEqual({"running": True, "error": None, **state}, sa.JOBS[jid])
                self.assertEqual({"job": jid, **active} if active else {}, sa._ACTIVE)
                self.assertEqual({"target": getattr(ge, target), "args": (jid, *args), "daemon": True},
                                 th.call_args.kwargs)
                self.assertIn("이미 실행 중", start()["error"])
                sa._BUSY["on"] = False

    def test_lock_released_when_thread_cannot_start(self):
        for start, target, *_ in self.CASES:
            with self.subTest(target), self.assertLogs(sa.logger, "ERROR"), \
                    mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("no thread")):
                self.assertIn("no thread", start()["error"])
            self.assertFalse(sa._BUSY["on"])

    def test_bad_number_is_error_and_leaves_lock_free(self):
        for start in (lambda: ge.start_scan(["v1"], "x"), lambda: ge.start_scan(["v1"], 15, "x"),
                      lambda: ge.start_collect("x"), lambda: ge.start_collect(None)):
            self.assertIn("숫자가 아닙니다", start()["error"])
            self.assertFalse(sa._BUSY["on"])


class Names(unittest.TestCase):
    BAD = ("D:x", ".", "..", "a/b", "a\\b", "", None)

    def setUp(self):
        _env.reset()
        d = ge.SCAN_ROOT / "r1"
        d.mkdir(parents=True)
        (d / "collect.json").write_text(json.dumps({"cands": {"p": []}}), encoding="utf-8")

    def test_safe_name(self):
        for s in self.BAD:
            self.assertIsNone(ge._safe_name(s), s)
        for s in ("Igb_r-ring", "브라켓", "v1.2"):
            self.assertEqual(s, ge._safe_name(s))

    def test_bad_name_answers_like_a_missing_one(self):
        for s in self.BAD:
            with self.subTest(s):
                self.assertIn("없는 실행입니다", ge.set_select(s, "p", [])["error"])
                self.assertIn("프레임이 없습니다", ge.tap_box(s, 0, [[.5, .5, 1]])["error"])
                self.assertEqual([], ge.gt_inputs([s])["parts"])
                self.assertEqual([], ge.train_inputs([s])["parts"])
                if s:                                   # 빈 값은 최신 실행이라는 뜻이다
                    self.assertIn("없는 실행입니다", ge.gt_counts(s)["error"])
                    r = ge.collect_result(s)
                    self.assertIn("없는 실행입니다", r["error"])
                    self.assertEqual(["r1"], r["runs"])
        self.assertFalse((ge.SCAN_ROOT / "select.json").exists())

    def test_good_name_still_works(self):
        self.assertEqual({"ok": True, "part": "p", "n": 1}, ge.set_select("r1", "p", ["v1|3"]))
        self.assertEqual({"p": ["v1|3"]}, ge.collect_result("r1")["sel"])
        self.assertEqual("r1", ge.gt_counts()["run"])


if __name__ == "__main__":
    unittest.main()
