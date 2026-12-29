# -*- coding: utf-8 -*-
"""정답 뷰어의 외부 전달용 한 파일(gt_viewer.py share)."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
import gt_viewer as gv   # noqa: E402


class Share(unittest.TestCase):
    def test_built_from_gt_viewer_html(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            Image.new("RGB", (64, 48), (40, 80, 120)).save(tmp / "a.jpg")
            (tmp / "preds.js").write_text("window.D = " + json.dumps(
                {"images": [{"part": "a", "file": "a__a.jpg", "src": "a.jpg", "w": 64, "h": 48,
                             "gt": [[1, 2, 30, 40]]}], "exps": []}) + ";\n", encoding="utf-8")
            page = Path(shutil.copy(ROOT / "gt_viewer.html", tmp))
            before = page.read_bytes()
            with mock.patch.multiple(gv, BASE=tmp, PREDS=tmp / "preds.js", HTML_PATH=page), \
                    mock.patch("builtins.print"):
                gv.share(tmp / "out.html")
            out = (tmp / "out.html").read_text(encoding="utf-8")
            self.assertEqual(before, page.read_bytes())
        # 채점 기록 절(첫 h2)이 빠지고 데이터를 읽는 <script> 한 줄이 내장 데이터로 바뀐다. 나머지는 정본 그대로다
        h2 = '<h2 class="sec">'
        top, record, *rest = (ROOT / "gt_viewer.html").read_text(encoding="utf-8").split(h2)
        self.assertIn("채점 기록", record)
        head, tail = h2.join([top, *rest]).split('<script src="scripts/gt_preds.js"></script>')
        self.assertTrue(out.startswith(head) and out.endswith(tail), "share 결과가 gt_viewer.html 과 다르다")
        data = json.loads(out[len(head):-len(tail)].removeprefix("<script>window.D = ").removesuffix(";</script>"))
        self.assertTrue(data["images"][0]["src"].startswith("data:image/jpeg;base64,"))


if __name__ == "__main__":
    unittest.main()
