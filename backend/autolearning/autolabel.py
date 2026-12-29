# -*- coding: utf-8 -*-
"""autolabel.py - 등록 영상 찾기와 프레임 저장소(컷 · 목록 · 화면용 JPEG).

data/ 아래 영상을 찾아 프레임으로 잘라 두고, 그 프레임을 라벨 생성 · 학습 · 화면이 함께 쓴다.
라벨 생성과 학습은 sam2_autolabel.py 가 한다. 여기서는 GPU 를 쓰지 않는다.
"""
import shutil
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))  # 공용 config
import cv2

import config

# 참조 소스 = data/ 하위 어디든(주제별 폴더 예: bell412/gearbox/videos/)의 영상. 새 영상 넣으면 자동 컷.
# results/<트리>/<부품>/{images/<stem>/, labels, boxs} (영속 = 라벨됨)
# 트리 이름을 환경변수로 고를 수 있게 둔다. 밝기보정(톤매핑) 프레임으로 학습할 때
# results/autolabels_tm 을 쓰기 때문이다. 예전에는 폴더를 서로 바꿔치기해 돌렸는데
# 그 방식은 어느 트리가 최신인지 흐려져 autolabels_tm 라벨이 낡은 채 남았다.
AUTOLABELS = config.AUTOLABELS
VIDEO_EXT = config.VIDEO_EXT
TARGET_FRAMES = 200                       # 영상당 목표 프레임 수(서브샘플, 과다·과부하 방지)

_CUT_LOCK = threading.Lock()   # 프레임 컷 동시 실행 방지

_VIDX = {"t": 0.0, "vids": None}   # _videos() 결과 짧은 TTL 캐시(프레임 요청마다 rglob 반복 방지)

def _videos(force=False):
    """data/ 하위 모든 영상(부품 폴더 재귀). '_' 로 시작하는 폴더(_eval 등)는 제외.
    프레임 요청마다 호출되므로 3초 TTL로 결과를 재사용(새 영상은 몇 초 내 반영)."""
    now = time.time()
    if not force and _VIDX["vids"] is not None and now - _VIDX["t"] < 3.0:
        return _VIDX["vids"]
    if not config.DATA_DIR.exists():
        _VIDX.update(t=now, vids=[]); return []
    vids = []
    for ext in VIDEO_EXT:
        vids += config.DATA_DIR.rglob(f"*{ext}")   # data/ 어느 주제 폴더든 재귀 탐색
    base = config.DATA_DIR.resolve()
    # 제외 규칙 두 개
    #   '_' 로 시작하는 폴더(_frame_cache·_negatives·_synth·보관용 _gearbox 등)
    #   부품 폴더 안의 eval (성능 확인용 미학습 영상. 등록 영상으로 잡히면 학습에 섞인다)
    def _keep(p):
        rel = _rel_to_data(p)
        if rel is None:
            return False
        return not any(part.startswith("_") or part == "eval" for part in rel.parts[:-1])
    out = sorted(p for p in vids if p.is_file() and _keep(p))
    _VIDX.update(t=now, vids=out)
    return out

def _rel_to_data(vp):
    """영상 Path -> DATA_DIR 기준 상대경로. 심링크를 따라가지 않는다.

    서버 작업폴더(xr_dash_260901)는 data/bell412 아래 영상이 다른 레포로 향한 심링크다.
    resolve() 로 실체를 따라가면 DATA_DIR 밖이라 relative_to 가 ValueError 를 냈고
    영상 목록이 통째로 비어 라벨 재생성이 시작조차 못 했다.
    식별에 필요한 것은 '우리 data/ 안에서의 자리'라서 링크 자체 경로로 계산한다.
    """
    base = config.DATA_DIR
    try:
        return Path(vp).relative_to(base)
    except ValueError:
        pass
    # 절대/상대가 섞였거나 base 가 링크인 경우만 실체 비교로 넘어간다
    try:
        return Path(vp).resolve().relative_to(base.resolve())
    except ValueError:
        return None


def part_root_of(vp):
    """영상 Path → 그 부품 루트 폴더(data/bell412/<부품>). 'videos' 폴더 아래면 상위, 아니면 부모."""
    return vp.parent.parent if vp.parent.name == "videos" else vp.parent

def video_key(vp):
    """영상 Path → 부품경로 기반 유니크 키 = data/ 기준 상대경로(확장자 제거).
    예: data/bell412/gearbox/videos/test1.mp4 → 'bell412/gearbox/videos/test1'."""
    rel = _rel_to_data(vp)
    return (rel.with_suffix("").as_posix() if rel is not None
            else Path(vp).with_suffix("").name)

def cache_dir_of(vp):
    """영상 Path → 그 영상의 프레임 저장소(results/autolabels/<부품>/images/<stem>).
    _frame_cache 폐지: autolabels/images 가 프레임(전 프레임) 저장소를 겸한다(SAM2 init_state·스크럽·학습이미지 공용)."""
    return AUTOLABELS / part_root_of(vp).name / "images" / vp.stem

USED_NAMES = AUTOLABELS / "_used"      # 지운 영상의 이름(이름마다 빈 파일 하나)

def retire_name(stem):
    """지울 영상의 이름을 적어 둔다. 새로 올린 영상이 이 이름을 다시 쓰면, 열어 둔 화면에 남은 점과 만들고 있던 라벨이 그 영상에 붙는다."""
    USED_NAMES.mkdir(parents=True, exist_ok=True)
    (USED_NAMES / stem).touch()

def resolve_video(src):
    """src → 실제 영상 Path. 부품경로 기반 유니크 식별(같은 stem 이 다른 부품에 있어도 안 꼬임).
    허용 형태:
      - 부품경로 상대: 'bell412/<부품>/videos/<stem>' (확장자 유무 무관)  ← 프론트 기본
      - '<부품>/<stem>' 축약
      - bare stem (레거시, 전역 유니크 가정) — 하위호환
    """
    if not src:
        return None
    s = str(src).replace("\\", "/").strip("/")
    base = config.DATA_DIR.resolve()
    vids = _videos()
    # 1) 부품경로 상대(전체/확장자무시) 정확 매칭
    for vp in vids:
        r = _rel_to_data(vp)
        if r is None:
            continue
        rel = r.as_posix()                                       # bell412/<부품>/videos/<stem>.mp4
        if s == rel or s == rel.rsplit(".", 1)[0]:
            return vp
    # 2) '<부품>/<stem>' 축약 매칭
    if "/" in s:
        for vp in vids:
            if s == f"{part_root_of(vp).name}/{vp.stem}":
                return vp
    # 3) bare stem (레거시)
    return next((vp for vp in vids if vp.stem == s), None)

def _cached_frames(d):
    """디렉토리 d 안의 프레임(jpg) 정렬 목록. 없으면 빈 리스트."""
    return sorted(d.glob("*.jpg")) if d.exists() else []

def _frames_dir(vp):
    """이 영상의 프레임 저장소(results/autolabels/<부품>/images/<stem>). 없으면 새로 컷.

    _frame_cache(부품별·중앙) 폴백은 제거했다. 잔여 프레임을 이 저장소로 이사 완료(2026-08-13)했고,
    폴백을 남겨두면 '어디에 있느냐에 따라 동작이 갈리는' 상태가 계속된다(프레임 수 누락의 원인이었음).
    """
    part_cache = cache_dir_of(vp)
    if _cached_frames(part_cache):
        return part_cache
    _extract(vp, part_cache)
    return part_cache

def frames_dir_for(src):
    """src(부품경로/stem) → 프레임 디렉토리(SAM2 init_state 의 video_path 용). 없으면 컷."""
    vp = resolve_video(src)
    return _frames_dir(vp) if vp else None

def _estimate_count(vp):
    cap = cv2.VideoCapture(str(vp))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if total <= 0:
        return 0
    stride = max(1, total // TARGET_FRAMES)
    return (total + stride - 1) // stride

def _extract(vp, dest, on_progress=None):
    """영상 -> 서브샘플 프레임 컷(부품별 캐시 dest 로). 이미 있으면 그대로 반환.

    dest 에 프레임이 한 장이라도 있으면 다 자른 것으로 본다. 그래서 <dest>.part 에 자르고, 다 자른 뒤에 이름을 바꾼다.
    on_progress(뽑은수, 목표수): 등록 화면이 % 를 보여줄 수 있게 중간 보고(선택).
    """
    if _cached_frames(dest):
        return _cached_frames(dest)
    with _CUT_LOCK:
        if _cached_frames(dest):          # 락 안에서 재확인(중복 컷 방지)
            return _cached_frames(dest)
        if not vp.exists():               # 기다리는 사이 지웠거나 부품 이름을 바꿨다. 옛 자리에 폴더를 만들면 그 이름을 다시 못 쓴다
            return []
        tmp = dest.with_name(dest.name + ".part")
        shutil.rmtree(tmp, ignore_errors=True)        # 자르다 끊겼으면 남아 있다
        tmp.mkdir(parents=True)
        cap = cv2.VideoCapture(str(vp))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        stride = max(1, total // TARGET_FRAMES) if total else 1
        i = out = 0
        goal = (total // stride) if total else 0        # 뽑을 장수(진행률 분모)
        if on_progress:
            on_progress(0, goal)
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i % stride == 0:
                if not cv2.imwrite(str(tmp / f"{out:05d}.jpg"), fr):
                    cap.release()                              # 안 닫으면 윈도우에서 이 영상을 못 지운다
                    shutil.rmtree(tmp, ignore_errors=True)     # 디스크가 찬 것이면 자리를 돌려준다
                    raise OSError(f"프레임을 저장하지 못했습니다: {tmp.name}/{out:05d}.jpg")
                out += 1
                if on_progress and out % 10 == 0:
                    on_progress(out, goal)
            i += 1
        cap.release()
        if out and vp.exists():                       # 자르는 사이에 지운 영상의 프레임은 남기지 않는다
            shutil.rmtree(dest, ignore_errors=True)   # 빈 폴더가 있으면 윈도우에서 이름을 못 바꾼다
            tmp.rename(dest)
        else:
            shutil.rmtree(tmp, ignore_errors=True)
        if on_progress:
            on_progress(out, goal or out)
    return _cached_frames(dest)

def _frames(src):
    """소스(부품경로/stem)의 프레임 목록. 부품별 캐시 우선, 레거시 중앙 캐시 폴백, 없으면 컷."""
    vp = resolve_video(src)
    if not vp:
        return []
    return _cached_frames(_frames_dir(vp))

def _source_info(vp):
    cached = _cached_frames(cache_dir_of(vp))   # 프레임 저장소는 한 곳뿐(레거시 _frame_cache 폴백 제거)
    return {"name": vp.stem, "key": video_key(vp),
            "count": len(cached) if cached else _estimate_count(vp),
            "ready": bool(cached)}

def list_folders():
    """영상이 있는 폴더별로 묶기. [{folder, label, videos:[{name,count,ready}]}].

    folder = data/ 기준 상대경로(예: bell412/gearbox/videos).
    label  = 사람이 볼 이름(끝이 videos면 상위 = 부품명, 예: bell412/gearbox).
    """
    groups = {}
    for vp in _videos():
        rel = vp.parent.relative_to(config.DATA_DIR).as_posix()
        groups.setdefault(rel, []).append(vp)
    out = []
    for rel in sorted(groups):
        parts = rel.split("/")
        label = "/".join(parts[:-1]) if parts[-1] == "videos" and len(parts) > 1 else rel
        # 부품 폴더(data/bell412/<부품>)는 등록 때 만들어지고, 영상은 그 아래 videos/ 로 들어간다.
        # 그래서 부품 폴더 mtime ≈ 등록 시각 → 화면에서 '최근 등록순' 정렬에 쓴다.
        try:
            mtime = (config.DATA_DIR / label).stat().st_mtime
        except OSError:
            mtime = 0
        out.append({"folder": rel, "label": label, "mtime": mtime,
                    "videos": [_source_info(vp) for vp in sorted(groups[rel])]})
    return out

UNREADABLE = "영상을 읽지 못했습니다. 파일이 깨졌거나 지원하지 않는 형식인지, 그사이 부품 이름을 바꾸거나 영상을 지우지 않았는지 확인하세요."

def prepare(src):
    """소스 프레임을 컷(없으면 생성)하고 프레임 수 반환. 소스 선택 시 호출. 한 장도 없으면 error 를 준다."""
    fs = _frames(src)
    if not fs:
        return {"name": src, "count": 0, "error": UNREADABLE}
    return {"name": src, "count": len(fs), "ready": True}

def load_img(p):
    """이미지를 읽고 가로 1024 이하로 축소."""
    im = cv2.imread(str(p))
    h, w = im.shape[:2]
    if w > 1024:
        im = cv2.resize(im, (1024, int(h * 1024 / w)))
    return im

def frame_jpeg(src, idx, w=960):
    """프레임 한 장을 JPEG 바이트로 (뷰어 표시용, 다운스케일)."""
    w = max(64, min(int(w or 960), 4096))   # 음수면 cv2.resize 가 예외 -> 500. 범위를 여기서 못 박는다
    fs = _frames(src)
    if not fs or idx < 0 or idx >= len(fs):
        return None
    im = load_img(fs[idx])
    if im is None:
        return None
    if im.shape[1] > w:
        im = cv2.resize(im, (w, int(im.shape[0] * w / im.shape[1])))
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes()
