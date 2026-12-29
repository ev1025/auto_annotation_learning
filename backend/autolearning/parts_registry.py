# -*- coding: utf-8 -*-
"""parts_registry.py - 부품 등록/목록 백엔드(카테고리·부품·영상 업로드·프레임 사전 추출).

설계
- 이름·카테고리·설명은 파일로 표현할 수 없으므로 **DB 가 원본**이다(여기선 DB 필수, 폴백 없음).
- 영상·3D모델·프레임 같은 큰 파일은 내부 폴더에 두고 DB 엔 경로만 넣는다.
    영상   data/bell412/<부품>/videos/<파일>
    3D     data/bell412/<부품>/3d/<부품명>.<확장자>
    프레임 results/autolabels/<부품>/images/<stem>/00000.jpg   (저장소는 이 한 곳뿐)
- **프레임은 등록 시점에 백그라운드로 미리 추출**한다. 학습 화면에서 실시간으로 자르면
  화면 진입마다 OpenCV 연산을 기다려야 하고 부하가 반복된다.
- 삭제는 폴더를 바로 지운다(보관함 없음).
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # backend (db 패키지)

import config
import autolabel
import part_codes
from db import migrate_from_files as dbsync
from sqlalchemy import func
from sqlalchemy.exc import DBAPIError

from db.models import Category, Part, PartVideo
from db.session import SessionLocal, abspath, rel

PARTS_ROOT = config.PARTS_ROOT
VIDEO_EXT = config.VIDEO_EXT
MODEL3D_EXT = {".glb", ".gltf", ".obj", ".stl", ".ply", ".fbx"}
# 폴더명 겸 YOLO 클래스명. 한글(가-힣)도 허용한다.
# 막는 것은 경로 구분자·공백·점이다.
#   구분자(/ \)와 .. 는 경로를 벗어나게 한다
#   공백은 학습에서 클래스 이름을 맞출 때 밑줄로 바뀌어(정규화) 폴더명과 어긋난다
# 한글이 안전한 근거: 프레임 읽기는 fromfile+imdecode 라 경로 인코딩을 타지 않고,
# data.yaml·part_codes.json·라벨은 모두 UTF-8 로 쓴다. 학습 그림(plots)은 꺼 두었으므로
# matplotlib 이 한글을 네모로 그리는 문제도 나지 않는다.
NAME_RE = re.compile(r"^[A-Za-z0-9가-힣][A-Za-z0-9가-힣_\-]{0,63}$")

JOBS: dict[str, dict] = {}   # 프레임 추출 진행상태 (job_id -> dict)
_VIDEO_LOCK = threading.Lock()   # 영상 번호 고르기(동시에 올려도 번호가 겹치지 않게)
_RENAME_LOCK = threading.Lock()  # 부품 수정(겹치면 한쪽의 되돌리기 · 재동기화가 다른 쪽 결과를 되돌린다)


# ---------- 공용 ----------
def _err(msg: str) -> dict:
    return {"error": msg}


def valid_name(name: str) -> bool:
    """부품명은 폴더명·YOLO 클래스명으로 동시에 쓰인다. 한글·영문·숫자·_·- 허용."""
    return bool(name and NAME_RE.match(name))


# 카테고리 이름은 부품명의 접두어(`<카테고리>_<품목>`)로 그대로 들어간다.
# 그래서 부품명과 같은 문자 집합만 허용한다. 공백이 들어가면 그 카테고리로 등록하는
# 부품마다 이름이 valid_name 에서 거부돼(예: '전장 부품_relay') 등록이 실패한다.
CAT_RE = re.compile(r"^[A-Za-z0-9가-힣][A-Za-z0-9가-힣_\-]{0,31}$")


def valid_category(name: str) -> bool:
    return bool(name and CAT_RE.match(name))


CAT_ERR = ("카테고리 이름은 한글·영문·숫자·_·- 만 쓸 수 있습니다"
           "(공백·/ 는 안 됩니다). 부품명 앞에 그대로 붙기 때문입니다.")


def _safe_filename(name: str) -> str:
    """업로드 파일명 정리(경로 주입·공백 방지). 확장자는 유지."""
    base = Path(str(name or "")).name                  # 디렉터리 성분 제거
    base = re.sub(r"[^A-Za-z0-9._\-]", "_", base)
    return base.lstrip(".") or f"upload_{int(time.time())}"


# ---------- 카테고리 ----------
def list_categories() -> dict:
    with SessionLocal() as s:
        rows = s.query(Category).order_by(Category.sort_order, Category.name).all()
        return {"categories": [{"id": c.id, "name": c.name} for c in rows]}


def add_category(name: str) -> dict:
    name = (name or "").strip()
    if not name:
        return _err("카테고리 이름을 입력하세요.")
    if not valid_category(name):
        return _err(CAT_ERR)
    with SessionLocal() as s:
        if s.query(Category).filter_by(name=name).first():
            return _err(f"이미 있는 카테고리입니다: {name}")
        mx = s.query(Category).order_by(Category.sort_order.desc()).first()
        c = Category(name=name, sort_order=(mx.sort_order + 1) if mx else 0)
        s.add(c); s.commit()
        return {"ok": True, "id": c.id, "name": c.name}


def rename_category(cid: int, name: str) -> dict:
    name = (name or "").strip()
    if not name:
        return _err("카테고리 이름을 입력하세요.")
    if not valid_category(name):
        return _err(CAT_ERR)
    with SessionLocal() as s:
        c = s.get(Category, cid)
        if not c:
            return _err("없는 카테고리입니다.")
        dup = s.query(Category).filter(Category.name == name, Category.id != cid).first()
        if dup:
            return _err(f"이미 있는 카테고리입니다: {name}")
        c.name = name; s.commit()
        return {"ok": True, "id": c.id, "name": c.name}


def delete_category(cid: int) -> dict:
    """카테고리만 삭제. 그 카테고리였던 부품은 남고 분류만 비워진다(FK SET NULL)."""
    with SessionLocal() as s:
        c = s.get(Category, cid)
        if not c:
            return _err("없는 카테고리입니다.")
        n = s.query(Part).filter_by(category_id=cid).count()
        s.delete(c); s.commit()
        return {"ok": True, "unassigned": n}


# ---------- 부품 ----------
def _part_payload(s, p: Part) -> dict:
    vids = s.query(PartVideo).filter_by(part_id=p.id).all()
    frames = sum(v.n_frames or 0 for v in vids)
    return {"id": p.id, "name": p.name,
            "code": p.code,          # 클라이언트가 부품을 판별하는 불변 번호(자동증가 id 와 별개)
            "category_id": p.category_id,
            "category": p.category.name if p.category else None,
            "description": p.description or "",
            "has_model3d": bool(p.model_3d_path),
            "model3d_name": Path(p.model_3d_path).name if p.model_3d_path else None,
            "videos": [{"stem": v.stem, "role": v.role, "frames": v.n_frames or 0} for v in vids],
            "n_videos": len(vids), "frames": frames,
            "created_at": p.created_at.isoformat() if p.created_at else None}


def list_parts() -> dict:
    with SessionLocal() as s:
        rows = s.query(Part).order_by(Part.name).all()
        return {"parts": [_part_payload(s, p) for p in rows]}


def _next_code(s) -> int:
    """다음 부품 번호. 지운 번호는 재사용하지 않는다(클라이언트 매핑이 어긋나지 않게)."""
    cur = s.query(func.max(Part.code)).scalar()
    return max(int(cur or 0), part_codes.last_code()) + 1


def create_part(name: str, category_id=None, description: str = "", code=None) -> dict:
    """부품 행 + 폴더(videos/) 생성. 영상은 이후 upload_video 로 붙인다.

    code = 클라이언트가 부품을 판별하는 번호. 안 주면 다음 번호를 자동 부여한다.
    자동증가 id 와 별개인 이유: id 는 행을 지워도 번호가 되돌아오지 않아 기기마다 값이 갈린다."""
    name = (name or "").strip()
    if not valid_name(name):
        return _err("부품 이름은 한글·영문·숫자·_·- 만 쓸 수 있습니다(공백·/ 는 안 됩니다).")
    with SessionLocal() as s:
        if s.query(Part).filter_by(name=name).first():
            return _err(f"이미 등록된 부품입니다: {name}")
        pdir = PARTS_ROOT / name
        if pdir.exists() and any(pdir.iterdir()):
            return _err(f"같은 이름의 폴더가 이미 있습니다: {rel(pdir)}")
        cid = int(category_id) if category_id not in (None, "", "null") else None
        if cid is not None and not s.get(Category, cid):
            return _err("없는 카테고리입니다.")
        (pdir / "videos").mkdir(parents=True, exist_ok=True)
        if code in (None, "", "null"):
            code = _next_code(s)
        else:
            try:
                code = int(code)
            except (TypeError, ValueError):
                return _err("부품 번호는 정수여야 합니다.")
            if s.query(Part).filter_by(code=code).first():
                return _err(f"이미 쓰는 부품 번호입니다: {code}")
        p = Part(name=name, category_id=cid, description=(description or "").strip() or None,
                 folder=rel(pdir), code=code)
        s.add(p); s.commit()
        _export_codes()
        return {"ok": True, "id": p.id, "name": p.name, "folder": p.folder, "part_code": p.code}


def _export_codes() -> None:
    """DB -> data/bell412/parts/part_codes.json 사본 갱신.

    학습이 라벨 폴더명(부품명)을 이 표에서 찾아 클래스로 바꾼다. 표가 낡으면 그 부품의
    라벨이 통째로 '미매핑' 이 되어 학습이 "통합 라벨 부족(0)" 으로 죽는다.
    실제로 spring -> seal_spring 개명 뒤 표를 안 고쳐서 그 두 부품 학습이 막혔다.
    그래서 부품을 만들 때뿐 아니라 이름을 바꾸거나 지울 때도 반드시 다시 내보낸다.
    """
    try:
        part_codes.export_from_db()
    except Exception as e:                             # noqa: BLE001 - 등록·수정 자체를 막지 않는다
        print(f"[part_codes] json 내보내기 실패: {type(e).__name__}: {e}", flush=True)


def update_part(pid: int, name=None, category_id="keep", description=None) -> dict:
    """이름·카테고리·설명 수정. 이름 변경은 폴더도 함께 옮긴다(경로가 DB 에 들어있으므로 재동기화).

    검사를 모두 끝낸 뒤에 옮기고, 옮기는 중이나 DB 저장에서 실패하면 옮긴 것을 거꾸로 되돌린다."""
    with _RENAME_LOCK:
        return _update_part(pid, name, category_id, description)


def _update_part(pid: int, name, category_id, description) -> dict:
    with SessionLocal() as s:
        p = s.get(Part, pid)
        if not p:
            return _err("없는 부품입니다.")
        old = p.name
        new = name.strip() if name else old
        if new != old:
            if not valid_name(new):
                return _err("부품 이름은 한글·영문·숫자·_·- 만 쓸 수 있습니다(공백·/ 는 안 됩니다).")
            if s.query(Part).filter(Part.name == new, Part.id != pid).first():
                return _err(f"이미 등록된 부품입니다: {new}")
            new_dir = PARTS_ROOT / new
            moves = [(PARTS_ROOT / old, new_dir),
                     (autolabel.AUTOLABELS / old, autolabel.AUTOLABELS / new)]   # 라벨·프레임 저장소도 같이 이동
            for _, dst in moves:
                if dst.exists():
                    return _err(f"같은 이름의 폴더가 이미 있습니다: {rel(dst)}")
        if category_id != "keep":
            cid = int(category_id) if category_id not in (None, "", "null") else None
            if cid is not None and not s.get(Category, cid):
                return _err("없는 카테고리입니다.")
            p.category_id = cid
        if description is not None:
            p.description = description.strip() or None
        stored, undo = p.model_3d_path, []
        try:
            if new != old:
                for src, dst in moves:
                    if src.exists():
                        src.rename(dst)          # shutil.move 는 막히면 복사로 넘어가 반쯤 옮긴 상태를 남긴다
                        undo.append(lambda src=src, dst=dst: dst.rename(src))
                try:
                    if _fileserver_rename(old, new, stored):
                        undo.append(lambda: _fileserver_rename(new, old, stored))
                except Exception as e:           # 파일 서버 문제로 이름 변경이 막히면 안 된다
                    print(f"[파일서버] {old} -> {new} 3D 이름변경 실패: {type(e).__name__}: {e}", flush=True)
                if stored:                       # <부품>/3d/<부품명>.glb 도 새 이름으로
                    ext = Path(stored).suffix.lower()
                    old3d = new_dir / "3d" / f"{old}{ext}"         # 폴더는 이미 새 이름으로 옮겨졌다
                    new3d = new_dir / "3d" / f"{new}{ext}"
                    if old3d.exists():
                        old3d.replace(new3d)
                        undo.append(lambda: new3d.replace(old3d))
                    p.model_3d_path = rel(new3d)
                p.name, p.folder = new, rel(new_dir)
            s.commit()
        except Exception as e:                   # noqa: BLE001
            for back in reversed(undo):
                try:
                    back()
                except Exception as e2:          # noqa: BLE001 - 하나가 안 돼도 나머지는 되돌린다
                    print(f"[부품] {old} 이름변경 되돌리기 실패: {type(e2).__name__}: {e2}", flush=True)
            if new == old or isinstance(e, DBAPIError):      # DB 장애는 다른 요청처럼 공통 503 으로
                raise
            return _err(f"이름을 바꾸지 못했습니다: {type(e).__name__}: {str(e)[:200]}")
    autolabel._videos(force=True)          # 영상 인덱스 캐시 무효화(이름 바뀐 경우)
    dbsync.sync_part(new)                  # 이동된 경로로 영상·프레임 행 재동기화
    _export_codes()                        # 바뀐 이름을 코드표에도 반영(안 하면 그 부품 학습이 막힌다)
    return {"ok": True, "id": pid, "name": new}


def delete_part(pid: int) -> dict:
    """부품 삭제. 영상·프레임·라벨 폴더를 바로 지운다. DB 행은 CASCADE 로 함께 삭제.
    다 못 지운 폴더가 있으면 응답 left 에 그 경로를 담는다."""
    with SessionLocal() as s:
        p = s.get(Part, pid)
        if not p:
            return _err("없는 부품입니다.")
        name, stored = p.name, p.model_3d_path
        s.delete(p); s.commit()            # part_videos·part_frames·sam2_annotations 는 CASCADE
    try:
        _fileserver_delete(name, stored)
    except Exception as e:
        print(f"[파일서버] {name} 3D 삭제 실패: {type(e).__name__}: {e}", flush=True)
    for vp in (PARTS_ROOT / name / "videos").glob("*"):
        autolabel.retire_name(vp.stem)
    left = []
    for d in (PARTS_ROOT / name, autolabel.AUTOLABELS / name):
        shutil.rmtree(d, ignore_errors=True)
        if d.exists():                     # 윈도우에서 열려 있는 파일 등
            left.append(rel(d))
            print(f"[부품] {name} 삭제 뒤 폴더가 남았다: {left[-1]}", flush=True)
    autolabel._videos(force=True)
    _export_codes()                        # 지운 부품이 코드표에 남지 않게
    return {"ok": True, "name": name, **({"left": left} if left else {})}


# ---------- 파일 업로드 ----------
# MetaWorks 파일 서버(:3001)의 저장소 루트. 그쪽 .env 의 STORAGE_DIR 과 같은 값이어야 한다.
# 토르에서는 compose 가 호스트의 /var/lib/metaworks-files 를 붙여 준다. 폴더가 없으면(운영 PC)
# 복사를 건너뛴다.
METAWORKS_DIR = Path(os.environ.get("METAWORKS_DIR", "/var/lib/metaworks-files"))


def _copy_to_fileserver(part_name: str, src: Path) -> str | None:
    """3D 모델을 파일 서버 저장 폴더에 <부품명><확장자> 로 복사한다.

    XR 은 이름으로 파일을 찾으므로 원본 파일명이 아니라 부품명으로 저장한다.
    files/ 로 직접 쓰면 복사 중인 파일이 목록에 뜨고 잘린 파일이 내려간다(파일 서버 설계 4장).
    그래서 tmp/ 에 다 쓴 뒤 같은 파일시스템 안에서 이름만 바꾼다.
    """
    files_dir = METAWORKS_DIR / "files"
    if not files_dir.is_dir():
        return None            # 파일 서버가 없는 환경(운영 PC). 이미 <부품>/3d 에 부품명으로 있다.
    tmp_dir = METAWORKS_DIR / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    name = f"{part_name}{src.suffix.lower()}"
    tmp = tmp_dir / f"{name}.{uuid.uuid4().hex[:8]}"
    shutil.copyfile(src, tmp)
    tmp.replace(files_dir / name)          # 원자적 교체
    return name


def _fileserver_path(part_name: str, stored: str | None) -> Path | None:
    """파일 서버에 있는 그 부품의 3D 파일 경로. 우리가 복사해 둔 것만 대상으로 한다.

    stored(=parts.model_3d_path) 가 비어 있으면 우리가 올린 적이 없다는 뜻이므로
    같은 이름의 파일이 있어도 건드리지 않는다(남이 수동으로 넣은 파일 보호).
    """
    if not stored:
        return None
    files_dir = METAWORKS_DIR / "files"
    base = files_dir if files_dir.is_dir() else PARTS_ROOT / part_name / "3d"
    fp = base / f"{part_name}{Path(stored).suffix.lower()}"
    return fp if fp.exists() else None


def _fileserver_rename(old_name: str, new_name: str, stored: str | None) -> str | None:
    """부품 이름이 바뀌면 3D 파일명도 따라간다. XR 이 이름으로 찾기 때문."""
    if not stored:
        return None
    ext = Path(stored).suffix.lower()
    files_dir = METAWORKS_DIR / "files"
    if files_dir.is_dir():
        cands = [files_dir / f"{old_name}{ext}"]
    else:
        # 운영 PC. 이 함수가 불릴 때 부품 폴더는 이미 새 이름으로 옮겨져 있다.
        cands = [PARTS_ROOT / new_name / "3d" / f"{old_name}{ext}",
                 PARTS_ROOT / old_name / "3d" / f"{old_name}{ext}"]
    for fp in cands:
        if fp.exists():
            dst = fp.with_name(f"{new_name}{ext}")
            fp.replace(dst)
            return dst.name
    return None


def _fileserver_delete(part_name: str, stored: str | None) -> str | None:
    """부품이 삭제되면 파일 서버의 3D 파일도 지운다. 남으면 없는 부품의 파일이 계속 보인다."""
    fp = _fileserver_path(part_name, stored)
    if not fp:
        return None
    fp.unlink()
    return fp.name


def upload_model3d(pid: int, filename: str, data: bytes) -> dict:
    with SessionLocal() as s:
        p = s.get(Part, pid)
        if not p:
            return _err("없는 부품입니다.")
        fn = _safe_filename(filename)
        if Path(fn).suffix.lower() not in MODEL3D_EXT:
            return _err(f"3D 모델 확장자만 됩니다: {', '.join(sorted(MODEL3D_EXT))}")
        # XR 은 부품 이름으로 3D 를 찾는다. 원본 파일명은 버리고 <부품>/3d/<부품명>.glb 한 벌만 둔다.
        d = PARTS_ROOT / p.name / "3d"
        d.mkdir(parents=True, exist_ok=True)
        fp = d / f"{p.name}{Path(fn).suffix.lower()}"
        fp.write_bytes(data)
        old = p.model_3d_path
        p.model_3d_path = rel(fp); s.commit()
        try:
            served = _copy_to_fileserver(p.name, fp)
        except Exception as e:                       # 파일 서버 문제로 부품 등록이 실패하면 안 된다
            print(f"[파일서버] {p.name} 3D 복사 실패: {type(e).__name__}: {e}", flush=True)
            served = None
        if old and Path(old).suffix.lower() != fp.suffix:    # 확장자가 같으면 이미 덮어썼다
            for rm in (lambda: _fileserver_delete(p.name, old), lambda: abspath(old).unlink(missing_ok=True)):
                try:
                    rm()
                except Exception as e:               # noqa: BLE001 - 새 모델은 이미 올라갔다
                    print(f"[3D] {p.name} 옛 파일 삭제 실패: {type(e).__name__}: {e}", flush=True)
        return {"ok": True, "path": p.model_3d_path, "bytes": len(data),
                "fileserver": served}


def delete_model3d(pid: int) -> dict:
    """등록된 3D 모델 제거. 우리 파일·DB 경로·파일 서버 복사본을 함께 지운다."""
    with SessionLocal() as s:
        p = s.get(Part, pid)
        if not p:
            return _err("없는 부품입니다.")
        if not p.model_3d_path:
            return _err("등록된 3D 모델이 없습니다.")
        name, stored = p.name, p.model_3d_path
        p.model_3d_path = None
        s.commit()
    fp = abspath(stored)
    if fp and fp.exists():
        fp.unlink()
    d = PARTS_ROOT / name / "3d"
    if d.is_dir() and not any(d.iterdir()):
        d.rmdir()
    try:
        _fileserver_delete(name, stored)
    except Exception as e:                       # 파일 서버 문제로 삭제가 막히면 안 된다
        print(f"[파일서버] {name} 3D 삭제 실패: {type(e).__name__}: {e}", flush=True)
    return {"ok": True, "name": name}


def upload_video(pid: int, filename: str, data: bytes) -> dict:
    """영상 저장 후 프레임 추출을 백그라운드로 시작. 반환된 job 으로 진행률을 폴링한다."""
    with SessionLocal() as s:
        p = s.get(Part, pid)
        if not p:
            return _err("없는 부품입니다.")
        part_name = p.name
    ext = Path(_safe_filename(filename)).suffix.lower()
    if ext not in VIDEO_EXT:
        return _err(f"영상 확장자만 됩니다: {', '.join(sorted(VIDEO_EXT))}")
    vdir = PARTS_ROOT / part_name / "videos"
    vdir.mkdir(parents=True, exist_ok=True)
    # 원본 파일명을 쓰면 한글이 전부 '_' 로 뭉개져 서로 충돌한다(기어박스 촬영본.mp4 -> ________.mp4).
    # <부품명><번호> 로 저장하고, 번호는 쓴 적 없는 가장 작은 값을 쓴다. 화면과 DB 조회가 영상 이름만으로 묶으므로
    # 다른 부품의 영상(이름을 바꾼 부품의 영상은 옛 이름 그대로이고, ax 의 11번째와 ax1 의 첫째도 같다)과 지운 영상의 이름을 피한다.
    # 고른 번호는 <부품명><번호>.part 로 잡아 두고 거기에 쓴다. 영상 확장자가 아니라서 다 쓰기 전에는
    # 영상 목록에 안 뜨고, 확장자가 다른 영상도 같은 번호를 못 쓴다. 쓰는 동안은 잠그지 않는다.
    with _VIDEO_LOCK:
        n = 1
        while (autolabel.USED_NAMES / f"{part_name}{n}").exists() or any(PARTS_ROOT.glob(f"*/videos/{part_name}{n}.*")):
            n += 1
        tmp = vdir / f"{part_name}{n}.part"
        tmp.touch()
    fp = tmp.with_suffix(ext)
    try:
        tmp.write_bytes(data)
        with _VIDEO_LOCK:                  # 번호를 찾는 중에 이름이 바뀌면 그 번호가 빈 것으로 보일 수 있다
            tmp.replace(fp)
    except Exception:
        tmp.unlink(missing_ok=True)        # 남으면 그 번호를 영영 못 쓴다
        raise
    autolabel._videos(force=True)          # 새 영상이 즉시 인덱스에 잡히게
    job = uuid.uuid4().hex[:8]
    JOBS[job] = {"job": job, "part": part_name, "video": fp.stem, "stage": "extract",
                 "running": True, "count": 0, "error": None}
    threading.Thread(target=_extract_worker, args=(job, part_name, fp), daemon=True).start()
    return {"ok": True, "job": job, "part": part_name, "video": fp.stem,
            "path": rel(fp), "bytes": len(data)}


def _extract_worker(job: str, part_name: str, vp: Path) -> None:
    """등록 시점 프레임 사전 추출 + DB 동기화. 학습 화면에서 기다리지 않게 하는 핵심."""
    j = JOBS[job]
    try:
        dbsync.sync_part(part_name)        # 화면은 DB 만 본다. 자르다 실패하거나 서버가 꺼져도 목록에 떠야 지우거나 다시 자른다
        # 진행률을 잡에 기록한다(등록 화면이 % 로 보여준다)
        frames = autolabel._extract(vp, autolabel.cache_dir_of(vp),
                                    on_progress=lambda n, g: j.update(count=n, total=g, stage="extract"))
        if not frames:
            j.update(stage="error", running=False, error=autolabel.UNREADABLE)
            return
        j.update(count=len(frames), total=len(frames), stage="sync")
        dbsync.sync_part(part_name)        # part_videos.n_frames·part_frames 행 생성
        j.update(stage="done", running=False)
    except Exception as e:   # noqa: BLE001
        j.update(stage="error", running=False, error=f"{type(e).__name__}: {e}")


def job_status(job: str) -> dict:
    return JOBS.get(job) or {"error": "없는 작업입니다."}


# ---------- 부품별 영상 관리(모달용) ----------
def list_part_videos(pid: int) -> dict:
    """영상 관리 모달 재료: 영상별 stem·역할·프레임수·용량·썸네일 소스 키."""
    with SessionLocal() as s:
        p = s.get(Part, pid)
        if not p:
            return _err("없는 부품입니다.")
        out = []
        for v in s.query(PartVideo).filter_by(part_id=p.id).order_by(PartVideo.stem).all():
            fp = config.BASE_DIR / v.path
            out.append({
                "stem": v.stem, "role": v.role, "frames": v.n_frames or 0,
                "path": v.path,
                "size_mb": round(fp.stat().st_size / 1048576, 1) if fp.exists() else None,
                "exists": fp.exists(),
                # 프레임 썸네일 조회용 키(기존 /api/autolabel/frame 의 src 규약)
                "src": f"bell412/{p.name}/videos/{v.stem}",
            })
        return {"part": p.name, "id": p.id, "videos": out}


def video_file_path(pid: int, stem: str) -> Path | None:
    """미리보기 재생용 실제 영상 파일 경로. 부품 폴더 밖은 거부(경로 탈출 방지)."""
    with SessionLocal() as s:
        p = s.get(Part, pid)
        if not p:
            return None
        v = s.query(PartVideo).filter_by(part_id=p.id, stem=stem).first()
        if not v:
            return None
        fp = (config.BASE_DIR / v.path).resolve()
        root = (PARTS_ROOT / p.name).resolve()   # 세션 안에서 값을 뽑아둔다(닫힌 뒤 접근 금지)
    if not fp.is_relative_to(root) or not fp.exists():
        return None
    return fp


def delete_part_video(pid: int, stem: str) -> dict:
    """부품에서 영상 하나 삭제. 원본 파일과
    프레임·라벨·참조샷은 정리하고 DB 행도 prune 된다(sam2_autolabel.delete_video 재사용)."""
    with SessionLocal() as s:
        p = s.get(Part, pid)
        if not p:
            return _err("없는 부품입니다.")
        v = s.query(PartVideo).filter_by(part_id=p.id, stem=stem).first()
        if not v:
            return _err(f"없는 영상입니다: {stem}")
        part_name = p.name
    import sam2_autolabel as sa   # 지연 import (모듈 로드 시 SAM2 무게 회피)
    r = sa.delete_video(f"bell412/{part_name}/videos/{stem}")
    return r if r.get("ok") else _err(r.get("error", "삭제 실패"))
