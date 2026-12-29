# -*- coding: utf-8 -*-
"""부품 등록 · 이름 변경 · 삭제 · 업로드(parts_registry)와 부품 번호(part_codes)."""
import json
import shutil
import threading
import unittest
from pathlib import Path
from unittest import mock

import _env
import part_codes
import parts_registry as reg
from sqlalchemy.exc import OperationalError

from db.models import Part, PartVideo
from db.session import SessionLocal, rel

ROOT, LABELS = _env.config.PARTS_ROOT, _env.config.AUTOLABELS
LAST = ROOT / "parts" / "last_code.txt"


def row(pid):
    with SessionLocal() as s:
        p = s.get(Part, pid)
        return p.name, p.folder, p.model_3d_path


class Base(unittest.TestCase):
    def setUp(self):
        _env.reset()
        self.server = reg.METAWORKS_DIR / "files"
        self.server.mkdir(parents=True)

    def part(self, name, **kw):
        r = reg.create_part(name, **kw)
        self.assertTrue(r.get("ok"), r)
        return r


class Rename(Base):
    def setUp(self):
        super().setUp()
        self.pid = self.part("gear")["id"]
        _env.make_part("gear")
        reg.dbsync.sync_part("gear")
        reg.upload_model3d(self.pid, "a.glb", b"3d")
        self.before = self.state()

    def state(self):
        files = [p.relative_to(_env.TMP).as_posix() for d in (ROOT, LABELS, self.server) for p in d.rglob("*")]
        return sorted(f for f in files if not f.endswith("last_code.txt")), row(self.pid)

    def test_moves_everything(self):
        self.assertEqual({"ok": True, "id": self.pid, "name": "cog"}, reg.update_part(self.pid, "cog"))
        files, db = self.state()
        self.assertEqual([f.replace("gear", "cog") for f in self.before[0]], files)
        self.assertEqual(("cog", "data/bell412/cog", "data/bell412/cog/3d/cog.glb"), db)
        self.assertEqual({"cog": 1}, part_codes.table())

    def test_bad_category_moves_nothing(self):
        self.assertEqual({"error": "없는 카테고리입니다."}, reg.update_part(self.pid, "cog", category_id=999))
        self.assertEqual(self.before, self.state())
        with self.assertRaises(ValueError):
            reg.update_part(self.pid, "cog", category_id="x")
        self.assertEqual(self.before, self.state())

    def test_existing_label_folder_is_refused(self):
        (LABELS / "cog").mkdir()
        self.assertIn("같은 이름의 폴더", reg.update_part(self.pid, "cog")["error"])
        (LABELS / "cog").rmdir()
        self.assertEqual(self.before, self.state())

    def test_commit_failure_puts_everything_back(self):
        with mock.patch("sqlalchemy.orm.Session.commit", side_effect=RuntimeError("db down")):
            self.assertIn("db down", reg.update_part(self.pid, "cog")["error"])
        self.assertEqual(self.before, self.state())

    def test_commit_failure_without_file_server(self):
        shutil.rmtree(self.server)
        before = self.state()
        with mock.patch("sqlalchemy.orm.Session.commit", side_effect=RuntimeError("db down")):
            self.assertIn("db down", reg.update_part(self.pid, "cog")["error"])
        self.assertEqual(before, self.state())

    def test_move_failure_puts_everything_back(self):
        real = Path.rename

        def rename(src, dst):
            if src == LABELS / "gear":
                raise PermissionError("locked")
            return real(src, dst)

        with mock.patch.object(Path, "rename", rename):
            self.assertIn("locked", reg.update_part(self.pid, "cog")["error"])
        self.assertEqual(self.before, self.state())

    def test_file_server_problem_does_not_block(self):
        with mock.patch.object(reg, "_fileserver_rename", side_effect=OSError("server")):
            self.assertTrue(reg.update_part(self.pid, "cog").get("ok"))
        self.assertTrue((ROOT / "cog" / "3d" / "cog.glb").exists())

    def test_db_outage_is_raised_after_putting_back(self):    # 화면 공통 503 으로 나가야 한다
        down = OperationalError("UPDATE parts", {}, Exception("db down"))
        with mock.patch("sqlalchemy.orm.Session.commit", side_effect=down):
            with self.assertRaises(OperationalError):
                reg.update_part(self.pid, "cog")
        self.assertEqual(self.before, self.state())

    def test_simultaneous_renames_run_one_after_another(self):
        seen, both, calls, got = set(), threading.Event(), [], []
        real_lock, real_valid, real_server = threading.Lock(), reg.valid_name, reg._fileserver_rename

        def arrived():
            seen.add(threading.get_ident())
            if len(seen) == 2:
                both.set()

        class Lock:
            def __enter__(self):
                arrived()
                real_lock.acquire()

            def __exit__(self, *_):
                real_lock.release()

        def valid(name):                                  # 다른 요청도 들어온 뒤에야 진행한다
            arrived()
            both.wait(5)
            return real_valid(name)

        def server(old, new, stored):
            calls.append((old, new))
            return real_server(old, new, stored)

        with mock.patch.object(reg, "_RENAME_LOCK", Lock(), create=True), \
                mock.patch.object(reg, "valid_name", valid), mock.patch.object(reg, "_fileserver_rename", server):
            ts = [threading.Thread(target=lambda n=n: got.append(reg.update_part(self.pid, n))) for n in ("cog", "nut")]
            for t in ts:
                t.start()
            for t in ts:
                t.join(10)
        self.assertEqual([True, True], [r.get("ok") for r in got])
        self.assertEqual(calls[0][1], calls[1][0])        # 두 번째는 바뀐 이름에서 시작한다
        files, db = self.state()
        self.assertEqual(sorted(f.replace("gear", db[0]) for f in self.before[0]), files)

    def test_db_error_without_rename_still_raises(self):
        with mock.patch("sqlalchemy.orm.Session.commit", side_effect=RuntimeError("db down")):
            with self.assertRaises(RuntimeError):
                reg.update_part(self.pid, description="x")


class Codes(Base):
    def test_deleted_number_is_not_reused(self):
        self.part("a")
        b = self.part("b")
        reg.delete_part(b["id"])
        self.assertEqual(3, self.part("c")["part_code"])

    def test_deleted_explicit_number_and_empty_table(self):
        reg.delete_part(self.part("a", code=50)["id"])
        self.assertEqual(51, self.part("b")["part_code"])

    def test_starts_from_json_when_no_record(self):
        LAST.parent.mkdir()
        part_codes.CODES_FILE.write_text(json.dumps({"old": 9}), encoding="utf-8")
        self.assertEqual(10, self.part("a")["part_code"])
        self.assertEqual("10", LAST.read_text(encoding="utf-8"))

    def test_ensure_skips_deleted_number(self):
        self.part("a")
        reg.delete_part(self.part("b")["id"])
        self.assertEqual({"a": 1, "x": 3}, part_codes.ensure(["a", "x"]))
        self.assertEqual(4, self.part("c")["part_code"])

    def test_broken_record_does_not_block(self):
        LAST.mkdir(parents=True)                          # 읽기도 쓰기도 안 되는 상태
        with mock.patch("builtins.print") as log:
            self.assertEqual(1, self.part("a")["part_code"])
            self.assertEqual(2, self.part("b")["part_code"])
        self.assertTrue(log.called)
        self.assertEqual({"a": 1, "b": 2}, json.loads(part_codes.CODES_FILE.read_text(encoding="utf-8")))


class Files(Base):
    def test_other_3d_extension_replaces_old_file(self):
        pid = self.part("gear")["id"]
        reg.upload_model3d(pid, "a.glb", b"old")
        r = reg.upload_model3d(pid, "a.obj", b"new")
        self.assertEqual("data/bell412/gear/3d/gear.obj", r["path"])
        for d in (ROOT / "gear" / "3d", self.server):
            self.assertEqual(["gear.obj"], [f.name for f in d.iterdir()])
        reg.upload_model3d(pid, "b.obj", b"newer")        # 같은 확장자는 덮어쓰기만
        for d in (ROOT / "gear" / "3d", self.server):
            self.assertEqual(b"newer", (d / "gear.obj").read_bytes())

    def test_old_3d_delete_failure_does_not_fail_upload(self):
        pid = self.part("gear")["id"]
        reg.upload_model3d(pid, "a.glb", b"old")
        with mock.patch.object(reg, "_fileserver_delete", side_effect=OSError("server")):
            self.assertTrue(reg.upload_model3d(pid, "a.obj", b"new")["ok"])
        self.assertFalse((ROOT / "gear" / "3d" / "gear.glb").exists())

    def test_delete_part_tells_what_is_left(self):
        pid = self.part("gear")["id"]
        with mock.patch.object(shutil, "rmtree"):
            r = reg.delete_part(pid)
        self.assertEqual({"ok": True, "name": "gear", "left": ["data/bell412/gear"]}, r)
        self.assertEqual({"ok": True, "name": "cog"}, reg.delete_part(self.part("cog")["id"]))

    def test_video_of_similarly_named_part_is_refused(self):
        pid = self.part("gear")["id"]
        _env.make_part("gear", stems=("in",))
        _env.make_part("gear2", stems=("out",))
        with SessionLocal() as s:
            for part, stem in (("gear", "in"), ("gear2", "out")):
                s.add(PartVideo(part_id=pid, stem=stem, path=rel(ROOT / part / "videos" / f"{stem}.mp4")))
            s.commit()
        self.assertEqual(ROOT / "gear" / "videos" / "in.mp4", reg.video_file_path(pid, "in"))
        self.assertIsNone(reg.video_file_path(pid, "out"))


@mock.patch.object(reg, "_extract_worker")
class UploadVideo(Base):
    def test_simultaneous_uploads_get_different_numbers(self, _worker):
        pid, got = self.part("gear")["id"], []
        both, real = threading.Barrier(2), Path.write_bytes

        def write(fp, data):
            both.wait(5)                                  # 둘 다 번호를 받은 뒤에야 쓴다
            return real(fp, data)

        with mock.patch.object(Path, "write_bytes", write):
            ts = [threading.Thread(target=lambda n=n: got.append(reg.upload_video(pid, n, n.encode())))
                  for n in ("a.mp4", "b.mov")]
            for t in ts:
                t.start()
            for t in ts:
                t.join(10)
        self.assertEqual(["gear1", "gear2"], sorted(r["video"] for r in got))
        self.assertEqual({b"a.mp4", b"b.mov"}, {(_env.TMP / r["path"]).read_bytes() for r in got})
        self.assertEqual(2, len(list((ROOT / "gear" / "videos").iterdir())))

    def test_name_used_in_another_part_is_skipped(self, _worker):    # 화면과 DB 조회는 영상 이름만으로 묶는다
        _env.make_part("cog", stems=("gear1",))          # gear 를 cog 로 바꾼 뒤 gear 를 다시 등록했다
        _env.make_part("ax", stems=("ax11",))            # ax 의 11번째와 ax1 의 첫 영상
        for part, video in (("gear", "gear2"), ("ax1", "ax12")):
            self.assertEqual(video, reg.upload_video(self.part(part)["id"], "a.mp4", b"x")["video"])

    def test_deleted_name_is_not_used_again(self, _worker):  # 열어 둔 화면의 옛 점과 만들던 라벨이 새 영상에 붙지 않게
        def upload():
            return reg.upload_video(pid, "a.mp4", b"x")["video"]

        pid = self.part("gear")["id"]
        _env.make_part("gear", stems=("gear1",))         # 이 규칙이 생기기 전에 올린 영상
        reg.dbsync.sync_part("gear")
        self.assertTrue(reg.delete_part_video(pid, "gear1")["ok"])
        self.assertEqual("gear2", upload())
        reg.delete_part(pid)                             # 부품째 지우고 같은 이름으로 다시 등록해도 같다
        pid = self.part("gear")["id"]
        self.assertEqual("gear3", upload())

    def test_failed_write_leaves_nothing(self, _worker):
        pid = self.part("gear")["id"]
        with mock.patch.object(Path, "write_bytes", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                reg.upload_video(pid, "a.mp4", b"x")
        self.assertEqual([], list((ROOT / "gear" / "videos").iterdir()))


class ExtractWorker(Base):
    def test_video_is_listed_even_if_cutting_fails(self):     # 목록에 없으면 지우지도, 다시 자르지도 못한다
        pid = self.part("gear")["id"]
        with mock.patch.object(reg.autolabel, "_extract", side_effect=OSError("disk full")), \
                mock.patch.object(threading.Thread, "start", lambda t: t.run()):
            job = reg.job_status(reg.upload_video(pid, "a.mp4", b"x")["job"])
        self.assertEqual(("error", False, "OSError: disk full"), (job["stage"], job["running"], job["error"]))
        self.assertEqual([("gear1", 0)], [(v["stem"], v["frames"]) for v in reg.list_part_videos(pid)["videos"]])
        self.assertTrue(reg.delete_part_video(pid, "gear1")["ok"])

    def test_unreadable_video_is_an_error(self):              # '프레임 0장 추출' 성공이나 '0장으로 준비됨' 이면 까닭을 알 수 없다
        pid = self.part("gear")["id"]
        with mock.patch.object(threading.Thread, "start", lambda t: t.run()):
            job = reg.job_status(reg.upload_video(pid, "a.avi", b"broken")["job"])
        self.assertEqual(("error", False), (job["stage"], job["running"]))
        self.assertEqual({"name": "gear/gear1", "count": 0, "error": job["error"]}, reg.autolabel.prepare("gear/gear1"))

    def test_rename_before_cutting_leaves_nothing_behind(self):    # 옛 이름의 빈 폴더가 남으면 그 이름을 다시 못 쓴다
        pid, sync, renames = self.part("gear")["id"], reg.dbsync.sync_part, [{"name": "cog"}]

        def rename_meanwhile(part):                           # 올린 영상을 DB 에 올리는 사이 다른 화면이 이름을 바꾼다
            r = sync(part)
            while renames:
                self.assertTrue(reg.update_part(pid, **renames.pop())["ok"])
            return r

        with mock.patch.object(reg.dbsync, "sync_part", rename_meanwhile), \
                mock.patch.object(threading.Thread, "start", lambda t: t.run()):
            job = reg.job_status(reg.upload_video(pid, "a.mp4", b"x")["job"])
        self.assertEqual("error", job["stage"])
        self.assertFalse((LABELS / "gear").exists())
        self.assertTrue(reg.update_part(pid, name="gear")["ok"])


if __name__ == "__main__":
    unittest.main()
