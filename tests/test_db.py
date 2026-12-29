# -*- coding: utf-8 -*-
"""파일 -> DB 색인(migrate_from_files)과 DB 접속 문자열(session)."""
import os
import shutil
import subprocess
import sys
import unittest
from unittest import mock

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


if __name__ == "__main__":
    unittest.main()
