# -*- coding: utf-8 -*-
"""프레임 자르기 · 라벨 저장소 · 참조샷(shots.json) · 라벨 생성 · 영상 삭제."""
import json
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import _env
import autolabel
import numpy as np
import parts_registry as reg
import sam2_autolabel as sa
import torch
from db import migrate_from_files as m
from db import reads


JPG = autolabel.cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
NEW = "0 0.1 0.1 0.2 0.2"                                # 대역이 만드는 라벨(_env.make_part 의 것과 다른 값)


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
        self.closed = closed = []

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
                closed.append(self)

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
        self.assertEqual((["v1"], 1), (self.left(), len(self.closed)))      # 안 닫으면 윈도우에서 그 영상을 못 지운다

    def test_frames_of_a_deleted_video_are_dropped(self):
        self.assertEqual([], self.cut(3, self.vp.unlink))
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
        self.used = {}                                   # 영상 -> SAM2 가 받은 점

    def run_job(self, start, *args, meanwhile=lambda stem: None):
        """SAM2 전파만 대역으로 바꾸고 작업을 이 스레드에서 끝까지 돌린다. 대역은 새 라벨 하나를 쓴다.
        meanwhile(영상) 은 그 라벨을 쓴 직후, 곧 라벨을 만드는 동안에 부른다."""
        def propagate(video, shots, labels, boxs, progress=None):
            progress("propagate", 1, 3)
            stem, frames = video.rsplit("/", 1)[-1], autolabel._frames(video)
            self.used[stem] = shots
            (labels / f"{stem}_00001.txt").write_text(NEW, encoding="utf-8")
            (boxs / f"{stem}_00001.jpg").write_bytes(JPG)
            meanwhile(stem)
            for f in frames:
                sa._rd(f)                                # 진짜 함수도 라벨을 쓸 때 프레임을 다시 읽는다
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

    def test_unsaved_points_are_still_used(self):
        p, real = [[0.5, 0.5, 1]], Path.replace
        sa.save_shot(key("gear", "v2"), 0, p)            # 파일은 있고, 거기에 v1 의 점은 없다

        def replace(f, to):                              # 다른 프로그램이 shots.json 을 열고 있어 저장하지 못한다(윈도우)
            if f.name == "shots.tmp":
                raise PermissionError("in use")
            return real(f, to)

        for start, arg in ((sa.start_parts_label, (key("gear"), [[0, p]])),
                           (sa.start_parts_label_batch, ([{"video": key("gear"), "shots": [[0, p]]}],))):
            self.used.clear()
            with mock.patch.object(Path, "replace", replace), self.assertLogs(sa.logger, "ERROR"):
                self.run_job(start, *arg)
            self.assertEqual({"v1": [[0, p]]}, self.used)

    def files(self, part="gear"):
        """부품의 라벨 · 박스 그림 {이름: 내용}"""
        root = _env.config.AUTOLABELS / part
        return {p.name: p.read_bytes() for d in ("labels", "boxs") for p in (root / d).iterdir()}

    def test_relabel_replaces_only_that_video(self):
        v2 = {k: v for k, v in self.files().items() if k.startswith("v2")}
        left = _env.config.AUTOLABELS / "gear" / "_new" / "labels"
        left.mkdir(parents=True)
        (left / "v2_00009.txt").write_text(NEW, encoding="utf-8")          # v2 를 만들다 서버가 꺼졌다
        self.run_job(sa.start_parts_label, key("gear"), [[0, [[0.5, 0.5, 1]]]])
        self.assertEqual({"v1_00001.txt": NEW.encode(), "v1_00001.jpg": JPG, **v2}, self.files())
        self.assertEqual(["boxs", "images", "labels", "shots.json"],
                         sorted(p.name for p in (_env.config.AUTOLABELS / "gear").iterdir()))
        self.assertEqual({"v1": 1, "v2": 3},             # 화면은 DB 만 본다
                         {k: v["labels"] for k, v in reads.parts_sessions()[0]["videos"].items()})

    def test_longer_name_is_another_video(self):         # 부품 이름을 v1_x 로 바꾼 뒤 올린 영상은 v1_x1 이다
        _env.make_part("gear", stems=("v1_x1",))
        other = {k: v for k, v in self.files().items() if k.startswith("v1_x1")}
        self.run_job(sa.start_parts_label, key("gear"), [[0, [[0.5, 0.5, 1]]]])
        self.assertEqual(other, {k: v for k, v in self.files().items() if k.startswith("v1_x1")})

    def test_renaming_the_part_while_labeling_is_an_error(self):           # '0장 완료' 로 끝나면 안 된다
        m.sync_part("gear")
        pid, before = reg.list_parts()["parts"][0]["id"], self.files()
        with self.assertLogs(sa.logger, "ERROR"):
            j = self.run_job(sa.start_parts_label, key("gear"), [[0, [[0.5, 0.5, 1]]]],
                             meanwhile=lambda _stem: self.assertTrue(reg.update_part(pid, "cog").get("ok")))
        self.assertEqual(("error", before), (j["stage"], self.files("cog")))

    def test_failed_relabel_keeps_the_old_labels(self):
        before = self.files()
        with self.assertLogs(sa.logger, "ERROR"):
            j = self.run_job(sa.start_parts_label, key("gear"), [[0, [[0.5, 0.5, 1]]]],
                             meanwhile=mock.Mock(side_effect=RuntimeError("out of memory")))
        self.assertEqual(("error", "RuntimeError: out of memory"), (j["stage"], j["error"]))
        self.assertEqual(before, self.files())
        self.assertEqual(["boxs", "images", "labels", "shots.json"],
                         sorted(p.name for p in (_env.config.AUTOLABELS / "gear").iterdir()))

    def test_labels_survive_a_failed_swap(self):
        real = Path.replace

        def replace(p, to):                              # 다른 프로그램이 박스 그림 하나를 열고 있다(윈도우)
            if p.parent.name == "boxs":
                raise PermissionError("in use")
            return real(p, to)

        before = self.files()
        with mock.patch.object(Path, "replace", replace), self.assertLogs(sa.logger, "ERROR"):
            j = self.run_job(sa.start_parts_label, key("gear"), [[0, [[0.5, 0.5, 1]]]])
        self.assertEqual(("error", set()), (j["stage"], set(before) - set(self.files())))

    def test_shots_changed_while_labeling_are_kept(self):
        p = [[0.5, 0.5, 1]]
        for v in ("v1", "v2"):
            for f in (0, 1):
                sa.save_shot(key("gear", v), f, p)       # 화면은 점을 찍을 때마다 저장한다

        def edit(stem):                                  # 첫 영상을 만드는 동안 두 영상의 점을 고친다
            if stem == "v1":
                for v in ("v1", "v2"):
                    self.assertTrue(sa.save_shot(key("gear", v), 2, p)["ok"])
                    self.assertTrue(sa.delete_shot(key("gear", v), 1)["removed"])

        items = [{"video": key("gear", v), "shots": [[0, p], [1, p]]} for v in ("v1", "v2")]
        self.run_job(sa.start_parts_label_batch, items, meanwhile=edit)
        self.assertEqual({v: {"0": p, "2": p} for v in ("v1", "v2")}, sa.load_shots())
        self.assertEqual({"v1": [[0, p], [1, p]], "v2": [[0, p], [2, p]]}, self.used)      # v2 는 차례가 온 때의 점으로

    def test_shots_missing_on_the_screen_are_kept(self):
        p, out = [[0.5, 0.5, 1]], [[0.1, 0.1, 0]]
        sa.save_shot(key("gear"), 2, p)                  # 다른 화면이 찍었다
        sa.save_shot(key("gear"), 1, out)                # 제외점뿐인 프레임은 화면이 보내지 않는다
        self.run_job(sa.start_parts_label, key("gear"), [[0, p]])
        self.assertEqual({"v1": {"0": p, "1": out, "2": p}}, sa.load_shots())
        self.assertEqual({"v1": [[0, p], [2, p]]}, self.used)

    def test_nothing_is_labeled_when_its_shots_or_video_are_gone(self):
        def retap(_stem):                                # 틀린 참조샷을 지우고 다시 찍었다. 지운 점의 라벨은 되살아나면 안 된다
            sa.delete_shot(key("gear"), 0)
            sa.save_shot(key("gear"), 0, [[0.8, 0.5, 1]])

        for gone in (retap, lambda stem: stem == "v1" and sa.delete_video(key("gear"))):
            items = [{"video": key("gear", v), "shots": [[0, [[0.5, 0.5, 1]]]]} for v in ("v1", "v2")]
            j = self.run_job(sa.start_parts_label_batch, items, meanwhile=gone)
            self.assertEqual(("done", [0, 2]), (j["stage"], [r["labels"] for r in j["results"]]))
            self.assertEqual({"v2_00001.txt": NEW.encode(), "v2_00001.jpg": JPG}, self.files())

    def test_clearing_points_keeps_the_labels(self):     # '모두 지우기' 는 점만 비운다. 만드는 중이든, 차례를 기다리든 같다
        def clear(stem):
            for v in ("v1", "v2"):
                self.assertTrue(sa.save_shot(key("gear", v), 0, [])["ok"])

        old = {k: v for k, v in self.files().items() if k.startswith("v2")}
        items = [{"video": key("gear", v), "shots": [[0, [[0.5, 0.5, 1]]]]} for v in ("v1", "v2")]
        self.run_job(sa.start_parts_label_batch, items, meanwhile=clear)
        self.assertEqual({"v1_00001.txt": NEW.encode(), "v1_00001.jpg": JPG, **old}, self.files())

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
            r = sa._propagate_into(key("gear"), [[0, [[0.25, 0.5, 1]]], [9, [[0.5, 0.5, 1]]]], out, out)    # 영상은 3장이다
        self.assertEqual((1, 3), r)                      # 10px 이하 마스크와 마스크가 없는 프레임은 라벨이 없다
        self.assertEqual({"v1_00000": "0 0.367188 0.489583 0.484375 0.479167\n"},
                         {p.stem: p.read_text(encoding="utf-8") for p in out.glob("*.txt")})
        self.assertEqual([[[16.0, 24.0]]], [c.kwargs["points"].tolist() for c in sam.add_new_points_or_box.call_args_list])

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

    def test_review_list_has_every_label(self):          # 영상이 둘이면 400장을 넘는다. 목록에 없는 라벨은 틀려도 지울 수 없다
        _env.make_part("gear", ("v1", "v2"), 201)
        m.sync_part("gear")
        for found in (sa.list_part_frames("gear"), reads.list_part_frames("gear")):
            self.assertEqual((402, "v2_00200.jpg"), (found["count"], found["frames"][-1]["name"]))

    def test_bad_part_falls_back_to_the_file_name(self):
        elsewhere = _env.TMP / "elsewhere"
        self.assertIsNotNone(sa.train_frame_jpeg("s", "v1_00000.jpg", part=str(elsewhere)))
        self.assertEqual({"ok": True, "name": "v1_00000.jpg"},
                         sa.delete_train_frame("s", "v1_00000.jpg", str(elsewhere)))
        self.assertFalse((_env.config.AUTOLABELS / "gear" / "labels" / "v1_00000.txt").exists())

    def test_deleted_frame_leaves_the_review_list_and_the_counts(self):
        _env.make_part("axle")                           # 영상 이름이 같고 이름순으로 앞인 다른 부품
        for part in ("gear", "axle"):
            m.sync_part(part)
        root = _env.config.AUTOLABELS / "gear"
        point = [[0.5, 0.5, 1]]
        sa.save_shot(key("gear"), 1, point)
        self.assertEqual({"ok": True, "name": "v1_00001.jpg"}, sa.delete_train_frame("s", "v1_00001.jpg", "gear"))
        # 화면의 목록과 라벨 수는 DB 에서, 학습은 라벨 파일에서 읽는다. 둘이 같이 줄어야 한다
        self.assertEqual(["v1_00000.jpg", "v1_00002.jpg"], [f["name"] for f in reads.list_part_frames("gear")["frames"]])
        self.assertEqual(sa.list_part_frames("gear"), reads.list_part_frames("gear"))
        self.assertEqual({"v1": {"labels": 5, "frames": 6}}, reads.parts_sessions()[0]["videos"])
        self.assertEqual(["v1_00000.jpg", "v1_00002.jpg"], sorted(p.name for p in (root / "boxs").iterdir()))
        self.assertEqual((3, {"v1": {"1": point}}), (len(list((root / "images" / "v1").iterdir())), reads.load_shots()))
        (root / "labels" / "v1_00000.txt").unlink()      # 예전에 파일만 지워져 목록에 남은 것도 다시 누르면 빠진다
        (root / "boxs" / "v1_00000.jpg").unlink()
        for name in ("v1_00000.jpg", "v1_00002.jpg"):
            self.assertEqual({"ok": True, "name": name}, sa.delete_train_frame("s", name, "gear"))
        self.assertEqual((0, {"parts": ["axle"]}), (reads.list_part_frames("gear")["count"], reads.labeled_parts()))

    def test_deleted_frame_that_the_db_still_lists_is_an_error(self):
        m.sync_part("gear")
        ok, bad = {"ok": True, "name": "v1_00001.jpg"}, {"error": "목록(DB)에 반영하지 못함"}
        with mock.patch.object(m, "sync_part", return_value=None):       # DB 가 잠깐 막힘
            self.assertEqual(bad, sa.delete_train_frame("s", "v1_00001.jpg", "gear"))
        self.assertEqual(3, reads.list_part_frames("gear")["count"])
        self.assertEqual(ok, sa.delete_train_frame("s", "v1_00001.jpg", "gear"))     # 다시 누르면 빠진다
        self.assertEqual(2, reads.list_part_frames("gear")["count"])
        self.assertEqual(bad, sa.delete_train_frame("s", "v1_00002.jpg", "old"))     # 다른 화면에서 이름을 바꾼 부품

    def test_failed_delete_keeps_the_label(self):        # 라벨만 지워지면 목록에는 있는데 학습에서는 빠진다
        real = Path.unlink

        def unlink(p, missing_ok=False):
            if p.suffix == ".jpg":
                raise PermissionError("in use")
            real(p, missing_ok)

        with mock.patch.object(Path, "unlink", unlink), self.assertRaises(PermissionError):
            sa.delete_train_frame("s", "v1_00001.jpg", "gear")
        self.assertTrue((_env.config.AUTOLABELS / "gear" / "labels" / "v1_00001.txt").exists())


if __name__ == "__main__":
    unittest.main()
