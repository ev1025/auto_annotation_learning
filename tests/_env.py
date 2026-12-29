# -*- coding: utf-8 -*-
"""시험 격리. 실제 data · results · models · DB 대신 임시 폴더와 임시 SQLite 를 쓴다.

시험 파일은 backend 모듈보다 이것을 먼저 import 한다.
backend 모듈은 import 하는 순간 config 경로를 읽고 results/_logs 를 만들기 때문이다.
임시 폴더에 config.py 사본을 두면 BASE_DIR 이 그 폴더가 되어 나머지 경로가 모두 따라온다.

실행(저장소 루트에서): python -m unittest discover -s tests
"""
import atexit
import json
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="xr_test_")).resolve()

os.environ["XR_DB_URL"] = "sqlite+pysqlite:///" + (TMP / "test.db").as_posix()
os.environ["YOLO_SERVER_URL"] = "http://127.0.0.1:9"      # 받는 곳이 없는 포트. 실제 추론 서버를 부르지 않는다
os.environ["METAWORKS_DIR"] = str(TMP / "metaworks")
os.environ["YOLO_OFFLINE"] = "true"                       # ultralytics 가 import 할 때 하는 외부 DNS 조회를 막는다
os.environ.pop("XR_AUTOLABELS", None)

(TMP / "scripts").mkdir()
shutil.copy(ROOT / "scripts" / "config.py", TMP / "scripts")
sys.path[:0] = [str(TMP / "scripts"), str(ROOT / "backend"), str(ROOT / "backend" / "autolearning"),
                str(ROOT / "backend" / "yolo_server")]

import config   # noqa: E402
from sqlalchemy import event   # noqa: E402
from sqlalchemy.engine import Engine   # noqa: E402

assert config.BASE_DIR == TMP, "임시 config 가 아니라 실제 config 를 읽었다"


@event.listens_for(Engine, "connect")
def _foreign_keys(conn, _rec):
    conn.execute("PRAGMA foreign_keys=ON")                # SQLite 는 켜야 Postgres 처럼 CASCADE 가 돈다


@atexit.register
def _cleanup():
    logging.shutdown()                                    # 열린 로그 파일이 있으면 윈도우가 폴더를 못 지운다
    for name in ("db.session", "session"):
        if name in sys.modules:
            sys.modules[name].engine.dispose()
    shutil.rmtree(TMP, ignore_errors=True)


def reset():
    """data · results · models 와 DB 를 비운다. 파일 · DB 를 쓰는 시험은 setUp 에서 부른다."""
    for d in ("data", "results", "models", "metaworks"):
        shutil.rmtree(TMP / d, ignore_errors=True)        # 열려 있는 results/_logs 만 남는다
    config.PARTS_ROOT.mkdir(parents=True)
    config.AUTOLABELS.mkdir(parents=True)
    config.MODELS_DIR.mkdir()
    from db.models import Base
    from db.session import engine
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    if "autolabel" in sys.modules:
        sys.modules["autolabel"]._VIDX["vids"] = None     # 영상 목록 3초 캐시


def make_part(name, stems=("v1",), frames=3):
    """부품 폴더 · 영상 · 프레임 · 라벨을 만든다. DB 반영은 db.migrate_from_files.sync_part(name) 으로 한다."""
    from PIL import Image
    store = config.AUTOLABELS / name
    (config.PARTS_ROOT / name / "videos").mkdir(parents=True, exist_ok=True)
    (store / "labels").mkdir(parents=True, exist_ok=True)
    (store / "boxs").mkdir(exist_ok=True)
    for stem in stems:
        (config.PARTS_ROOT / name / "videos" / f"{stem}.mp4").write_bytes(b"not a real video")
        (store / "images" / stem).mkdir(parents=True, exist_ok=True)
        for i in range(frames):
            Image.new("RGB", (64, 48), (40 * i, 80, 120)).save(store / "images" / stem / f"{i:05d}.jpg")
            Image.new("RGB", (64, 48)).save(store / "boxs" / f"{stem}_{i:05d}.jpg")
            (store / "labels" / f"{stem}_{i:05d}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")


def make_run(runid, classes=("a",), served=False):
    """학습 결과 폴더(results/<runid>)를 만든다. 가중치는 자리만 채운 가짜 파일이다."""
    d = config.BASE_DIR / "results" / runid
    (d / "model").mkdir(parents=True)
    (d / "model" / "best.pt").write_bytes(b"not a real model")
    (d / "meta.json").write_text(json.dumps(
        {"model_id": runid, "label": runid, "classes": list(classes), "n_classes": len(classes)}), encoding="utf-8")
    if served:
        (d.parent / "_served.json").write_text(json.dumps({"run": runid}), encoding="utf-8")
    return d
