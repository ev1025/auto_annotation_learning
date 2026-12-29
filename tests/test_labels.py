# -*- coding: utf-8 -*-
"""프레임 자르기 · 라벨 저장소 · 참조샷(shots.json) · 라벨 생성 · 영상 삭제."""
import json
import os
import sys
import threading
import types
import unittest
from unittest import mock

import _env
import autolabel
import numpy as np
import sam2_autolabel as sa
import torch
from db import migrate_from_files as m
from db import reads


def key(part, stem="v1"):
    return f"bell412/{part}/videos/{stem}"


def shots_file(part):
    return _env.config.AUTOLABELS / part / "shots.json"


class Frames(unittest.TestCase):
    def setUp(self):
        _env.reset()
        _env.make_part("gear", frames=0)                 # 영상은 있고 프레임 폴더는 비어 있다
        self.vp = autolabel.resolve_video(key("gear"))
        self.dest = autolabel.cache_dir_of(self.vp)

    def cut(self, at=None, hook=None):
        """5프레임짜리 영상 대역을 자른다. at 번째 프레임을 읽기 직전에 hook 을 부른다."""
        class Cap:
            i = -1

            def get(self, _prop):
                return 5

            def read(self):
                self.i += 1
                if self.i == at:
                    hook()
                return self.i < 5, np.full((8, 8, 3), self.i, np.uint8)

            def release(self):
                pass

        with mock.patch.object(autolabel.cv2, "VideoCapture", lambda _path: Cap()):
            return autolabel._extract(self.vp, self.dest)

    def left(self):
        return sorted(p.name for p in self.dest.parent.iterdir())

    def test_interrupted_cut_is_not_taken_as_complete(self):
        def die():
            self.assertFalse(autolabel._source_info(self.vp)["ready"])    # 자르는 동안에도 준비된 것으로 보이지 않는다
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.cut(3, die)
        self.assertFalse(autolabel._source_info(self.vp)["ready"])
        self.assertEqual([f"{i:05d}.jpg" for i in range(5)], [p.name for p in self.cut()])
        self.assertEqual(["v1"], self.left())

    def test_failed_write_is_not_taken_as_complete(self):
        real = autolabel.cv2.imwrite
        with mock.patch.object(autolabel.cv2, "imwrite", lambda p, im: "00003" not in p and real(p, im)), \
                self.assertRaises(OSError):              # 디스크가 차면 imwrite 는 예외 없이 False 를 준다
            self.cut()
        self.assertFalse(autolabel._source_info(self.vp)["ready"])

    def test_frames_of_a_replaced_or_deleted_video_are_dropped(self):
        def replace():                                   # 지우고 바로 다시 올리면 같은 번호를 받는다
            self.vp.write_bytes(b"another video")
            os.utime(self.vp, (1, 1))

        for change in (replace, self.vp.unlink):
            self.assertEqual([], self.cut(3, change))
            self.assertEqual([], autolabel._cached_frames(self.dest))
        self.assertNotIn("v1.part", self.left())

    def test_delete_video_takes_the_unfinished_cut_with_it(self):
        with self.assertRaises(KeyboardInterrupt):
            self.cut(3, mock.Mock(side_effect=KeyboardInterrupt))
        self.assertTrue(sa.delete_video(key("gear"))["ok"])
        self.assertEqual([], self.left())


class DeleteVideo(unittest.TestCase):
    def setUp(self):
        _env.reset()

    def rows(self):
        n = reads.counts()
        return n["parts"], n["part_videos"], n["part_frames"]

    def test_db_rows_go_with_the_video_but_part_stays(self):
        _env.make_part("one")
        _env.make_part("two", stems=("v1", "v2"))
        _env.make_part("other", stems=("one",))          # 영상 이름이 다른 부품의 폴더명과 같다
        for p in ("one", "two", "other"):
            m.sync_part(p)
        self.assertEqual((3, 4, 12), self.rows())
        r = sa.delete_video(key("one"))
        self.assertEqual({"ok": True, "part": "one", "stem": "v1",
                          "removed_cache_frames": 3, "removed_label_files": 6}, r)
        self.assertEqual((3, 3, 9), self.rows())
        self.assertTrue(sa.delete_video(key("two"))["ok"])
        self.assertEqual((3, 2, 6), self.rows())

    def test_every_key_form_reaches_the_part(self):
        _env.make_part("gear")
        with mock.patch.object(m, "sync_part", return_value=None) as sync:
            for k in (key("gear"), "gear/v1", "v1", "gear",               # 영상이 있을 때
                      key("gear", "gone"), "gear/gone"):                  # 이미 지워졌을 때
                sa._db_sync_part(k)
        self.assertEqual([mock.call("gear")] * 6, sync.call_args_list)


class Shots(unittest.TestCase):
    def setUp(self):
        _env.reset()
        _env.make_part("gear", stems=("v1", "v2"))

    def test_simultaneous_saves_all_survive(self):
        n = 16
        gate, out = threading.Barrier(n), []

        def save(i):
            gate.wait(5)
            out.append(sa.save_shot(key("gear", f"v{i % 2 + 1}"), i, [[0.5, 0.5, 1]]))

        with mock.patch.object(sa, "_db_sync_part"):
            ts = [threading.Thread(target=save, args=(i,)) for i in range(n)]
            for t in ts:
                t.start()
            for t in ts:
                t.join(5)
        self.assertEqual([], [r for r in out if not r.get("ok")])
        data = json.loads(shots_file("gear").read_text(encoding="utf-8"))
        self.assertEqual(n, len(data["v1"]) + len(data["v2"]))

    def test_broken_file_is_not_overwritten(self):
        fp = shots_file("gear")
        fp.write_text('{"v2": {"3": [[0.1, 0.', encoding="utf-8")
        before = fp.read_bytes()
        self.assertIn("error", sa.save_shot(key("gear"), 0, [[0.5, 0.5, 1]]))
        self.assertIn("error", sa.delete_shot(key("gear"), 0))
        self.assertEqual({}, sa.load_shots())
        with self.assertLogs(sa.logger, "ERROR"):
            sa._save_shots(key("gear"), [[0, [[0.5, 0.5, 1]]]])
        with self.assertLogs(sa.logger, "ERROR"):
            self.assertTrue(sa.delete_video(key("gear"))["ok"])
        self.assertEqual(before, fp.read_bytes())

    def test_last_shot_takes_the_labels_with_it(self):
        for f in (0, 1):
            sa.save_shot(key("gear"), f, [[0.5, 0.5, 1]])
        sa.save_shot(key("gear", "v2"), 0, [[0.5, 0.5, 1]])
        self.assertEqual({"ok": True, "removed": True, "removed_labels": 0}, sa.delete_shot(key("gear"), 0))
        self.assertEqual({"ok": True, "removed": True, "removed_labels": 6}, sa.delete_shot(key("gear"), 1))
        self.assertEqual({"v2": {"0": [[0.5, 0.5, 1]]}}, sa.load_shots())
        self.assertEqual(3, len(list((_env.config.AUTOLABELS / "gear" / "labels").glob("*.txt"))))


class Label(unittest.TestCase):
    def setUp(self):
        _env.reset()
        _env.make_part("gear", stems=("v1", "v2"))
        sa._BUSY["on"] = False

    def run_job(self, start, *args):
        """SAM2 전파만 대역으로 바꾸고 작업을 이 스레드에서 끝까지 돌린다."""
        def propagate(video, shots, labels, boxs, progress=None):
            progress("propagate", 1, 3)
            return 2, 3

        with mock.patch.object(sa, "_propagate_into", propagate), \
                mock.patch.object(threading.Thread, "start", lambda t: t.run()):
            r = start("s", *args)
        self.assertEqual("autolabel", r["session"])
        self.assertFalse(sa._BUSY["on"])
        return sa.JOBS[r["job"]]

    def test_single_keeps_labels_when_shots_file_is_broken(self):
        shots_file("gear").write_text("{", encoding="utf-8")
        with self.assertLogs(sa.logger, "ERROR"):
            j = self.run_job(sa.start_parts_label, key("gear"), [[0, [[0.5, 0.5, 1]]]])
        self.assertEqual(("done", "v1", 2, 3, None), tuple(j[k] for k in ("stage", "video", "labels", "frames", "error")))

    def test_relabel_clears_only_that_video(self):
        self.run_job(sa.start_parts_label, key("gear"), [[0, [[0.5, 0.5, 1]]]])
        for d in ("labels", "boxs"):                     # 대역은 파일을 쓰지 않으므로 남은 것은 모두 옛것이다
            left = sorted(p.stem for p in (_env.config.AUTOLABELS / "gear" / d).iterdir())
            self.assertEqual(["v2_00000", "v2_00001", "v2_00002"], left)

    def test_propagated_mask_becomes_a_yolo_label(self):
        def mask(x0, y0, x1, y1):                        # 프레임은 가로 64 · 세로 48 이다
            m = torch.full((1, 1, 48, 64), -1.0)
            m[..., y0:y1, x0:x1] = 1.0
            return m

        sam = mock.Mock()
        sam.propagate_in_video.return_value = [(0, [1], mask(8, 12, 40, 36)), (1, [1], mask(0, 0, 5, 5))]
        out = _env.config.AUTOLABELS / "gear" / "out"
        out.mkdir()
        build = types.SimpleNamespace(build_sam2_video_predictor=lambda *a, **k: sam)
        with mock.patch.dict(sys.modules, {"sam2": types.SimpleNamespace(build_sam=build), "sam2.build_sam": build}):
            r = sa._propagate_into(key("gear"), [[0, [[0.25, 0.5, 1]]]], out, out)
        self.assertEqual((1, 3), r)                      # 10px 이하 마스크와 마스크가 없는 프레임은 라벨이 없다
        self.assertEqual({"v1_00000": "0 0.367188 0.489583 0.484375 0.479167\n"},
                         {p.stem: p.read_text(encoding="utf-8") for p in out.glob("*.txt")})
        self.assertEqual([[16.0, 24.0]], sam.add_new_points_or_box.call_args.kwargs["points"].tolist())

    def test_batch_skips_missing_video(self):
        shots = [[0, [[0.5, 0.5, 1]]]]
        j = self.run_job(sa.start_parts_label_batch,
                         [{"video": key("gear", v), "shots": shots} for v in ("v1", "gone", "v2")])
        self.assertEqual([{"video": v, "labels": 2, "frames": 3} for v in ("v1", "v2")], j["results"])
        self.assertEqual(("done", 3, 3), (j["stage"], j["done"], j["total"]))
        self.assertEqual({"v1", "v2"}, set(sa.load_shots()))

    def test_input_error_does_not_hold_the_lock(self):
        self.assertIn("참조샷", sa.start_parts_label("s", key("gear"), [])["error"])
        self.assertIn("탭한 부품", sa.start_parts_label_batch("s", [{"video": key("gear")}])["error"])
        with mock.patch.object(sa.autolabel, "resolve_video", side_effect=OSError("disk")), \
                self.assertRaises(OSError):
            sa.start_parts_label("s", key("gear"), [[0, [[0.5, 0.5, 1]]]])
        self.assertFalse(sa._BUSY["on"])


class FrameNames(unittest.TestCase):
    def setUp(self):
        _env.reset()
        _env.make_part("gear")

    def test_only_a_plain_name_reaches_the_disk(self):
        out = _env.config.AUTOLABELS / "gear" / "victim.jpg"
        out.write_bytes(b"x")
        for bad in (str(out), "../victim.jpg", "..", ".", "", "a/b.jpg"):
            self.assertEqual({"error": "잘못된 이름"}, sa.delete_train_frame("s", bad, "gear"), bad)
            self.assertIsNone(sa.train_frame_jpeg("s", bad, part="gear"), bad)
        self.assertTrue(out.exists())
        for bad in ("../autolabels/gear", str(out.parent), "..", ".", ""):
            self.assertEqual(0, sa.list_part_frames(bad)["count"], bad)
        self.assertEqual(3, sa.list_part_frames("gear")["count"])

    def test_bad_part_falls_back_to_the_file_name(self):
        elsewhere = _env.TMP / "elsewhere"
        self.assertIsNotNone(sa.train_frame_jpeg("s", "v1_00000.jpg", part=str(elsewhere)))
        self.assertEqual({"ok": True, "name": "v1_00000.jpg"},
                         sa.delete_train_frame("s", "v1_00000.jpg", str(elsewhere)))
        self.assertFalse((_env.config.AUTOLABELS / "gear" / "labels" / "v1_00000.txt").exists())


if __name__ == "__main__":
    unittest.main()
