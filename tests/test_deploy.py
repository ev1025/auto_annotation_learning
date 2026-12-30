# -*- coding: utf-8 -*-
"""배포 도구(deploy/): 납품 패키지 문서와 공유기 포트 스크립트. 네트워크 신호는 보내지 않는다."""
import contextlib
import io
import json
import re
import runpy
import sys
import tarfile
import unittest
from types import SimpleNamespace
from unittest import mock

import _env
import config
import sam2_autolabel as sa

sys.path.append(str(_env.ROOT / "deploy"))
import make_yolo_server_package as pkg   # noqa: E402
import server   # noqa: E402

PORTMAP = str(_env.ROOT / "deploy" / "router_portmap.py")


class Package(unittest.TestCase):
    def test_doc_matches_server_response(self):
        _env.reset()
        _env.make_run("r1", classes=("gearbox", "medicine"), served=True)
        config.NEW_MODEL_PT.write_bytes(b"not a real model")
        codes = config.PARTS_ROOT / "parts" / "part_codes.json"
        codes.parent.mkdir()
        codes.write_text(json.dumps({"gearbox": 7, "medicine": 36}), encoding="utf-8")
        with mock.patch.object(pkg, "SRC_SERVER", _env.ROOT / "backend" / "yolo_server" / "server.py"), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(0, pkg.main())

        out = _env.TMP / "dist" / "yolo_server_r1"
        with tarfile.open(out.with_suffix(".tar.gz")) as t:
            self.assertIn("yolo_server_r1/part_codes.json", t.getnames())
        doc = (out / "실행방법.md").read_text(encoding="utf-8")
        self.assertIn("| medicine | 36 |", doc)

        detect, health = (json.loads(b) for b in re.findall(r"```json\n(.*?)```", doc, re.S))
        det = detect["detections"][0]
        self.assertEqual(set(server.DetectResponse.model_fields), set(detect))
        self.assertEqual(set(server.Detection.model_fields), set(det))
        self.assertEqual(set(server.BBox.model_fields), set(det["bbox"]))
        with mock.patch.dict(server.STATE, model=SimpleNamespace(names={0: "gearbox", 1: "medicine"})):
            self.assertEqual(server.health(), health)
        fields = re.findall(r"^\| `(\w+)` \|", doc, re.M)
        self.assertEqual(set(server.Detection.model_fields), set(fields))


class InstallThor(unittest.TestCase):
    def test_looks_for_models_where_the_app_loads_them(self):
        script = (_env.ROOT / "deploy" / "install_thor.sh").read_text(encoding="utf-8")
        for p in (sa.CKPT, config.PRETRAINED_DIR / config.PRETRAINED):
            self.assertIn(f"[ -f {p.relative_to(config.BASE_DIR).as_posix()} ]", script)


class RouterPortmap(unittest.TestCase):
    ROOT_DESC = ("<service><serviceType>urn:x:WANIPConnection:1</serviceType>"
                 "<controlURL>/ctl</controlURL></service>")

    def run_cli(self, *args):
        """공유기 대역을 두고 명령으로 실행해 (보낸 SOAP 동작들, 화면 출력)을 돌려준다."""
        sent = []

        def urlopen(req, timeout=None):
            if isinstance(req, str):
                return io.BytesIO(self.ROOT_DESC.encode())
            self.assertEqual("http://router.test:5000/ctl", req.full_url)
            sent.append(req.get_header("Soapaction").split("#")[1].strip('"'))
            return io.BytesIO(b"<NewInternalClient>me</NewInternalClient>")

        out = io.StringIO()
        with mock.patch("socket.socket") as sock, mock.patch("urllib.request.urlopen", urlopen), \
                mock.patch.object(sys, "argv", [PORTMAP, *args]), contextlib.redirect_stdout(out):
            sock.return_value.recvfrom.return_value = (b"LOCATION: http://router.test:5000/desc.xml\r\n", None)
            sock.return_value.getsockname.return_value = ("me", 0)
            runpy.run_path(PORTMAP, run_name="__main__")
        return sent, out.getvalue()

    def test_import_and_unknown_command_do_not_touch_network(self):
        with mock.patch("socket.socket", side_effect=AssertionError("네트워크 탐색")):
            runpy.run_path(PORTMAP, run_name="router_portmap")
            with mock.patch.object(sys, "argv", [PORTMAP, "dele"]), self.assertRaises(SystemExit) as e:
                runpy.run_path(PORTMAP, run_name="__main__")
        self.assertIn("사용법", e.exception.code)          # 문자열이면 stderr 로 찍고 1 로 끝난다

    def test_commands(self):
        look, ip = "GetSpecificPortMappingEntry", "GetExternalIPAddress"
        for args, want, word in (((), [ip, look, look], "조회"), (("show",), [ip, look, look], "조회"),
                                 (("add",), [ip, "AddPortMapping", look, "AddPortMapping", look], "추가"),
                                 (("del",), [ip, "DeletePortMapping", "DeletePortMapping"], "삭제")):
            with self.subTest(args=args):
                sent, out = self.run_cli(*args)
                self.assertEqual(want, sent)
                self.assertEqual(2, out.count(word))
                self.assertNotIn("실패", out)


if __name__ == "__main__":
    unittest.main()
