# -*- coding: utf-8 -*-
"""파일 -> DB 색인(migrate_from_files)."""
import shutil
import unittest

import _env
from db import migrate_from_files as m
from db import reads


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


if __name__ == "__main__":
    unittest.main()
