# -*- coding: utf-8 -*-
"""파일 -> DB 색인(migrate_from_files)과 DB 접속 문자열(session)."""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from sqlalchemy import event
from sqlalchemy.engine import make_url

import _env
from db import migrate_from_files as m
from db import reads, session


class SyncPart(unittest.TestCase):
    def setUp(self):
        _env.reset()

    def test_last_video_removed_clears_rows_but_keeps_part(self):
        _env.make_part("gear")
        m.sync_part("gear")
        (_env.config.PARTS_ROOT / "gear" / "videos" / "v1.mp4").unlink()
        shutil.rmtree(_env.config.AUTOLABELS / "gear" / "images" / "v1")
        m.sync_part("gear")
        n = reads.counts()
        self.assertEqual((1, 0, 0, 0), (n["parts"], n["part_videos"], n["part_frames"], n["sam2_annotations"]))

    def test_folder_without_video_is_not_registered(self):
        (_env.config.PARTS_ROOT / "empty" / "videos").mkdir(parents=True)
        m.sync_part("empty")
        self.assertEqual(0, reads.counts()["parts"])

    def test_overlapping_syncs_end_with_the_last_files(self):
        _env.make_part("gear")
        _env.make_part("nut")
        shots, real = _env.config.AUTOLABELS / "gear" / "shots.json", m.frames_dir_for
        for frame in ("0", "1"):                         # DB 에 행이 없을 때, 이미 있을 때
            want = {"v1": {frame: [[0.5, 0.5, 1]]}}
            read, runs = threading.Event(), []

            def slow(*a):                                # 처음 것은 옛 shots.json 을 읽은 채로 가장 늦게 끝난다
                runs.append(a)
                if len(runs) == 1:
                    read.set()
                    time.sleep(0.3)
                return real(*a)

            with self.subTest(frame):
                with mock.patch.object(m, "frames_dir_for", slow), ThreadPoolExecutor(6) as ex:
                    ex.submit(m.sync_part, "gear")
                    self.assertTrue(read.wait(5))
                    shots.write_text(json.dumps(want), encoding="utf-8")
                    list(ex.map(m.sync_part, ["gear", "nut"] * 2 + ["gear"]))
                self.assertEqual(want, reads.load_shots())
                self.assertEqual(2, reads.counts()["parts"])     # 다른 부품의 결과를 제 것으로 알면 빠진다
                self.assertLess(len(runs), 6)            # 기다리던 것끼리는 한 번으로 끝낸다

    def test_resync_follows_the_files_without_asking_per_frame(self):     # 점 하나, 프레임 하나를 고칠 때마다 도는 일이다
        _env.make_part("gear", frames=30)
        m.sync_part("gear")
        root, asked = _env.config.AUTOLABELS / "gear", []
        (root / "images" / "v1" / "00029.jpg").unlink()
        (root / "labels" / "v1_00028.txt").unlink()
        (root / "shots.json").write_text(json.dumps({"v1": {"28": [[0.5, 0.5, 1]]}}), encoding="utf-8")
        (root / "labels" / "v1_00027.txt").unlink()

        def ask(*a):
            asked.append(a[2])

        event.listen(session.engine, "before_cursor_execute", ask)
        try:
            m.sync_part("gear")
        finally:
            event.remove(session.engine, "before_cursor_execute", ask)
        n = reads.counts()
        self.assertEqual((29, 28), (n["part_frames"], n["sam2_annotations"]))
        self.assertEqual({"v1": {"28": [[0.5, 0.5, 1]]}}, reads.load_shots())
        self.assertLess(len(asked), 15, asked)

    def test_label_rows_left_by_deleted_frames_do_not_join_new_ones(self):     # 외래 키를 켜지 않은 SQLite 로 쓸 때
        _env.make_part("gear")
        m.sync_part("gear")
        with session.engine.connect() as c:
            c.exec_driver_sql("PRAGMA foreign_keys=OFF")
            c.exec_driver_sql("DELETE FROM part_frames")             # 라벨 행은 남고 프레임 번호는 다시 쓰인다
            c.commit()
            c.exec_driver_sql("PRAGMA foreign_keys=ON")
        (_env.config.AUTOLABELS / "gear" / "labels" / "v1_00000.txt").unlink()
        self.assertTrue(m.sync_part("gear"))
        self.assertEqual(2, reads.counts()["sam2_annotations"])

    def test_models_and_engine_exist_once(self):
        self.assertIs(reads.Part, m.Part)
        self.assertIs(session.engine, m.engine)
        self.assertFalse({"models", "session"} & set(sys.modules))

    def test_command_indexes_the_tree_named_by_env(self):
        tree = _env.config.AUTOLABELS.with_name("autolabels_tm")
        with mock.patch.object(_env.config, "AUTOLABELS", tree):
            _env.make_part("gear")
        shutil.copytree(_env.ROOT / "backend" / "db", _env.TMP / "backend" / "db", dirs_exist_ok=True)
        cmd = [sys.executable, str(_env.TMP / "backend" / "db" / "migrate_from_files.py")]
        for args, frames in ((["--dry-run"], 0), ([], 3)):
            p = subprocess.run(cmd + args, env={**os.environ, "XR_AUTOLABELS": "autolabels_tm", "PYTHONUTF8": "1"},
                               capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(0, p.returncode, p.stderr)
            self.assertEqual(frames, reads.counts()["part_frames"])
            self.assertEqual(frames, reads.counts()["sam2_annotations"])


class DbUrl(unittest.TestCase):
    def url(self, env_text):
        f = _env.TMP / "test.env"
        f.write_text(env_text, encoding="utf-8")
        clean = {k: v for k, v in os.environ.items() if not k.startswith("XR_DB_")}
        with mock.patch.dict(os.environ, clean, clear=True), mock.patch.object(session, "ENV_FILE", f):
            return make_url(session._build_url())

    def test_example_file(self):
        u = self.url((_env.ROOT / "deploy" / ".env.example").read_text(encoding="utf-8"))
        self.assertEqual("postgresql+psycopg://xr:change_me@127.0.0.1:5432/xr_autolearning",
                         u.render_as_string(hide_password=False))

    def test_password_reaches_driver_unchanged(self):
        for line, pw in (("p@ss%41/:x", "p@ss%41/:x"), ("a#b  # 설명", "a#b"), ("'a #b'  # 설명", "a #b"),
                         ('"a#b"', "a#b")):
            with self.subTest(line):
                u = self.url(f"XR_DB_PASSWORD={line}\nXR_DB_HOST=db\n")
                self.assertEqual((pw, "db", 5432), (u.password, u.host, u.port))

    def test_relative_sqlite_path_means_the_repo_root(self):     # 학습 프로세스는 작업 폴더가 다르다
        for path, want in (("./xr.db", _env.TMP / "xr.db"), ((_env.TMP / "a b.db").as_posix(), _env.TMP / "a b.db")):
            with self.subTest(path):
                self.assertEqual(want, Path(self.url(f"XR_DB_URL=sqlite+pysqlite:///{path}\n").database))
        self.assertEqual(":memory:", self.url("XR_DB_URL=sqlite+pysqlite:///:memory:\n").database)


if __name__ == "__main__":
    unittest.main()
