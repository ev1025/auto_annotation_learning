# -*- coding: utf-8 -*-
"""sam2_autolabel.py - SAM2 오토라벨 · 멀티클래스 학습 · 모델 적용 백엔드.

흐름: 사람이 부품 영상에 점 탭 → (1) 마스크 확인 → (2) 영상 전파로 라벨 생성 (부품마다 반복)
      → 고른 부품의 라벨을 합쳐 YOLO 학습(대시보드와 다른 프로세스, train_proc.py)
      → 기존 모델과 비교 → 서비스 적용 또는 과거 버전으로 롤백.

산출물
  results/autolabels/<부품>/  images/<영상>/<프레임>.jpg · labels/ · boxs/(점·박스 확인 이미지) · shots.json(탭 포인트)
  results/<시각>/             학습 1회 = 모델 버전 1개. train/(학습 입력) · model/(best.pt·model.onnx)
                              · pred/<부품>/(평가 영상 예측 이미지) · meta.json · train.log
  results/_jobs/              학습 프로세스와 주고받는 진행 상황·중단 표시
  results/_served.json        서비스 중인 버전 포인터. 적용하면 그 가중치를 models/model.pt·onnx 로 복사한다
  ※ 평가 영상에는 정답 라벨이 없어 mAP 아님 = 검출률(프레임당 검출 여부)+신뢰도. 실제 성능은 사람 GT 로 잰다(gt_eval.py).

프레임 추출·저장소 경로는 autolabel.py 를 쓴다.
"""
import base64
import gc
import hashlib
import json
import logging
import logging.handlers
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))  # 공용 config·experiments
sys.path.insert(0, str(Path(__file__).resolve().parent))                   # backend/autolearning (autolabel 등)
import cv2
import numpy as np
import psutil
import torch

import config
import autolabel   # _frames, cache_dir_of (프레임 저장소 공용)


# ---- DB 동기화(선택적) ----
# 파일이 원본이고 DB 는 그 색인이다. 파일에 쓴 직후 아래 함수로 DB 를 최신화한다.
# DB 가 없거나 꺼져 있어도 라벨 생성·학습은 그대로 돌아야 하므로 import 실패는 무시한다.
def _db():
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # backend (db 패키지)
        from db import migrate_from_files as m   # noqa: PLC0415
        return m
    except Exception as e:   # noqa: BLE001
        print(f"[DB] 동기화 모듈 없음(파일만 기록): {type(e).__name__}: {e}", flush=True)
        return None


def _db_sync_part(video_or_part):
    """라벨 생성 직후 그 부품을 DB 에 동기화. 영상 키(부품경로 · <부품>/<stem> · stem)나 부품 폴더명을 받는다. 못 했으면 None."""
    m = _db()
    if not m:
        return
    try:
        vp = autolabel.resolve_video(video_or_part)
    except OSError as e:
        print(f"[DB] {video_or_part} 동기화 건너뜀: {type(e).__name__}: {e}", flush=True)
        return
    if vp:
        part = autolabel.part_root_of(vp).name
    else:   # 영상이 이미 지워졌으면 글자에서 뽑는다: …/<부품>/videos/<stem> · <부품>/<stem> · <부품>
        *dirs, last = [x for x in str(video_or_part or "").split("/") if x != "videos"]
        part = dirs[-1] if dirs else last
    st = m.sync_part(part) if part else None
    if st:
        print(f"[DB] {part} 동기화: 프레임 {st['frames']}(신규 {st['frames_new']}) "
              f"주석 {st['ann']}(참조샷 {st['ann_ref']})", flush=True)
    else:
        print(f"[DB] {video_or_part} 동기화 안 됨", flush=True)
    return st


def _db_sync_runs():
    """학습 완료·모델 적용·롤백 직후 학습이력/서비스모델을 DB 에 동기화."""
    m = _db()
    if not m:
        return
    st = m.sync_runs()
    if st:
        print(f"[DB] 학습이력 동기화: {st['runs']}건(신규 {st['runs_new']}), 서비스모델 {st['active']}", flush=True)


DEV = "cuda" if torch.cuda.is_available() else "cpu"
CFG = "configs/sam2.1/sam2.1_hiera_b+.yaml"
CKPT = config.PRETRAINED_DIR / "sam2.1_hiera_base_plus.pt"
RESULTS = config.BASE_DIR / "results"
CUTS_DIR = autolabel.AUTOLABELS / "_cuts"          # 누끼 캐시(라벨이 그대로면 재사용, 트리별 분리)
CUT_PER_CLASS = 60          # 부품당 누끼 상한. 인접 프레임은 사실상 같은 그림이라 더 뽑아도 다양성이 안 늘어난다
# 합성 결과 보관소. 세션마다 26,000장을 새로 만들면 5분·7GB 가 매번 쌓이는데, 라벨이 그대로면
# 만들어 두었던 그림을 그대로 쓰는 것이 맞다(세션 사이의 무작위성은 학습에 도움이 안 되고
# 조건 비교만 흐린다). 세션에는 하드링크로 넣어 디스크를 두 번 쓰지 않는다.
SYNTH_POOL = autolabel.AUTOLABELS / "_synth_pool"  # 합성 결과 재사용 풀(트리별 분리)
NEWLINE = chr(10)
VAL_CONF = 0.4
# 비교 화면에서 한 프레임에 표시할 박스 상한(신뢰도 상위). 덜 학습된 모델이
# 300개까지 뱉어 사진이 박스로 덮이는 것을 막는다. 전체 개수는 따로 표시한다.
BOX_CAP = 12
EPOCHS = config.EPOCHS

_IMG = {}          # SAM2 이미지 예측기 캐시(마스크 확인용)
_LOCK = threading.Lock()
# 위 예측기는 하나를 돌려 쓴다. 그런데 set_image 로 이미지를 넣어 두고 predict 로 꺼내는 구조라
# 요청이 겹치면 뒤 요청의 set_image 가 앞 요청의 상태를 덮어써서
# "An image must be set with .set_image(...) before mask prediction" 로 터진다.
# FastAPI 는 동기 함수를 스레드풀에서 돌리므로 실제로 겹친다(탭할 때마다 마스크를 부르게 한 뒤 드러났다).
# 한 번에 하나만 쓰게 막는다. 한 번 호출이 0.4초 수준이라 줄 세워도 체감 차이가 없다.
_MASK_LOCK = threading.Lock()
JOBS = {}
_BUSY = {"on": False}

def _rd(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)

def _b64(img, w=640, q=80):
    if w and img.shape[1] > w:
        img = cv2.resize(img, (w, int(img.shape[0] * w / img.shape[1])))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()

def _overlay(im, mask, color=(0, 200, 0), alpha=0.45):
    ov = im.copy(); ov[mask] = color
    return cv2.addWeighted(ov, alpha, im, 1 - alpha, 0)

def _ov_sizes(w, h):
    """오버레이(점·박스) 크기. 이미지의 긴 변에 비례시킨다.

    예전에는 세 군데가 서로 다른 기준을 썼다.
      - 마스크 미리보기: 가로 폭 기준(w/82, w/95)
      - 라벨 확인 이미지(boxs): 3px·반지름 10px 고정
      - 화면 탭 점(CSS): 8px 고정
    그래서 세로영상(1080x1920)과 가로영상(1920x1080), 미리보기와 확인 이미지에서
    점·박스 굵기가 제각각으로 보였다. 긴 변 기준 한 가지로 통일한다.
    """
    L = max(w, h)
    return (max(5, round(L / 110)),     # 점 반지름
            max(3, round(L / 220)),     # 박스 두께
            max(2, round(L / 550)))     # 점 흰 테두리


def _bbox(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

# ==================== (1) 마스크 확인: 단일 프레임 ====================
def _img_predictor():
    if "p" not in _IMG:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        _IMG["p"] = SAM2ImagePredictor(build_sam2(CFG, str(CKPT), device=DEV))
    return _IMG["p"]

def mask_preview(src, frame_idx, points):
    """탭 점으로 그 프레임 SAM2 마스크 생성 → 마스크·박스를 한 이미지에 합쳐 반환 + 면적/박스. (학습 무관, 가벼움)"""
    fs = autolabel._frames(src)
    if not fs or frame_idx < 0 or frame_idx >= len(fs):
        return {"error": "프레임 범위 밖"}
    if not points:
        return {"error": "점이 없습니다"}
    # 화면 좌표는 0~1 비율이다. 범위를 벗어난 값이 그대로 SAM2 로 가면 이미지 밖을 가리킨다.
    points = [[min(max(float(x), 0.0), 1.0), min(max(float(y), 0.0), 1.0), int(l)] for x, y, l in points]
    im = _rd(fs[frame_idx]); h, w = im.shape[:2]
    # set_image 로 넣고 predict 로 꺼내는 사이에 다른 요청이 끼어들면 안 된다(_MASK_LOCK 설명 참고).
    with _MASK_LOCK:
        pred = _img_predictor()
        with torch.inference_mode(), torch.autocast(DEV, dtype=torch.bfloat16):
            pred.set_image(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            pts = np.array([[rx * w, ry * h] for rx, ry, _ in points], dtype=np.float32)
            lbls = np.array([int(lab) for *_, lab in points], dtype=np.int32)
            masks, scores, _ = pred.predict(point_coords=pts, point_labels=lbls, multimask_output=True)
    m = masks[int(np.argmax(scores))].astype(bool)
    bb = _bbox(m)
    # 한 이미지에 마스크(초록 오버레이) + 박스(주황).
    # 탭 점은 여기서 굽지 않는다. 화면이 HTML 로 같은 점을 얹어 주는데, 두 기준이 달라
    # 점 크기가 제각각이었다. gearbox 만 가로영상(1920x1080)이고 나머지는 세로(1080x1920)라
    # 같은 계산에서도 폭 대비 지름이 1.77% / 3.15% 로 갈렸고, HTML 점은 2.40% 였다.
    # 그리는 곳을 화면 한 군데로 모아 어느 부품에서도 같은 크기로 보이게 한다.
    _r, bt, _ew = _ov_sizes(w, h)        # 박스 두께만 쓴다
    vis = _overlay(im, m)
    if bb:
        cv2.rectangle(vis, (bb[0], bb[1]), (bb[2], bb[3]), (0, 165, 255), bt)
    # 과포착 판정: 마스크가 프레임의 절반 넘게 덮으면 배경까지 먹은 것. 탭 점 간격은 신뢰불가
    # (사람은 부품 안쪽에 점 몇 개만 가까이 찍으므로) → 프레임 대비 마스크 '면적'으로만 판단.
    area_frac = float(m.sum()) / (w * h)
    if not bb:
        verdict = "empty"
    elif area_frac > 0.5:                               # 마스크가 프레임 절반 초과 = 배경까지 먹음(과포착)
        verdict = "over"
    else:
        verdict = "ok"
    gc.collect(); torch.cuda.empty_cache()
    # 화면은 프레임을 w=720 으로 받는다. 미리보기를 640 으로 주면 탭 프레임만 흐릿하게
    # 보여, 프레임을 넘길 때 그림이 들썩이는 것처럼 읽혔다. 같은 폭으로 맞춘다.
    return {"combo": _b64(vis, w=720), "area_frac": round(float(m.sum()) / (w * h), 4),
            "bbox": bb, "verdict": verdict}

def free_sam2():
    # 마스크를 만드는 도중에 예측기를 치우면 그 요청이 터진다. 끝날 때까지 기다렸다 비운다.
    with _MASK_LOCK:
        _IMG.clear()
    gc.collect(); torch.cuda.empty_cache()

# ==================== (2) 영상 전파 → 라벨 생성 ====================

def _propagate_into(video, shots, labels_dir, boxs_dir, progress=None):
    """영상 하나를 SAM2 전파 → labels_dir 에 <stem>_<frame>.txt(YOLO 라벨),
    boxs_dir 에 탭점+박스 확인 이미지. 프레임 이미지는 이미 autolabels/images/<stem>/ 캐시에 있으므로
    복사하지 않는다(_frame_cache 폐지·중복 제거). 라벨수·전체프레임수 반환.
    파일명 접두어는 항상 stem(슬래시 방지). 라벨 <stem>_<frame> ↔ 이미지 images/<stem>/<frame>.jpg 로 짝.

    progress(단계, 진행, 전체) 를 주면 진행 상황을 알려준다(화면의 tqdm 식 표시용).
    전파는 프레임 수만큼 돌기 때문에, 그동안 아무 숫자도 안 보이면 멈춘 것처럼 보였다."""
    from sam2.build_sam import build_sam2_video_predictor
    vp = autolabel.resolve_video(video)
    if not vp:
        raise RuntimeError(f"영상을 찾지 못함: {video}")
    stem = vp.stem
    fs = autolabel._frames(video)
    shots = [s for s in shots if 0 <= int(s[0]) < len(fs)]   # 이름이 같던 옛 영상의 점이 남아 있으면 없는 프레임을 가리킨다
    cache_dir = autolabel.frames_dir_for(video)        # = autolabels/<부품>/images/<stem> (전 프레임)
    predictor = build_sam2_video_predictor(CFG, str(CKPT), device=DEV)
    h, w = _rd(fs[0]).shape[:2]
    with torch.inference_mode(), torch.autocast(DEV, dtype=torch.bfloat16):
        state = predictor.init_state(video_path=str(cache_dir),
                                     offload_video_to_cpu=True, offload_state_to_cpu=True)
        for fi, pts in shots:
            p = np.array([[rx * w, ry * h] for rx, ry, _ in pts], dtype=np.float32)
            l = np.array([int(lab) for *_, lab in pts], dtype=np.int32)
            predictor.add_new_points_or_box(inference_state=state, frame_idx=int(fi), obj_id=1, points=p, labels=l)
        masks = {}
        for fidx, _ids, logits in predictor.propagate_in_video(state):
            m = logits[0].cpu().numpy(); masks[fidx] = (m[0] if m.ndim == 3 else m) > 0.0
            if progress:
                progress("propagate", len(masks), len(fs))     # 전파: 프레임 단위 진행
    del predictor, state; free_sam2()

    n = 0
    for i, p in enumerate(fs):
        if progress and (i % 10 == 0 or i == len(fs) - 1):
            progress("write", i + 1, len(fs))                  # 라벨 쓰기: 10장마다 갱신(과도한 갱신 방지)
        mk = masks.get(i)
        if mk is not None and mk.shape != (h, w):
            mk = cv2.resize(mk.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        bb = _bbox(mk) if mk is not None else None
        nm = f"{stem}_{p.stem}"   # 영상stem_번호 → 라벨/boxs 한 폴더에 통합해도 안 겹침
        if bb and (bb[2] - bb[0]) > 10 and (bb[3] - bb[1]) > 10:
            (labels_dir / f"{nm}.txt").write_text("0 %.6f %.6f %.6f %.6f\n" % _xyxy_to_yolo(bb, w, h),
                                                  encoding="utf-8")
            boxed = _rd(p).copy()                       # 박스 확인 이미지(라벨된 전 프레임)
            _r, _bt, _ew = _ov_sizes(w, h)
            cv2.rectangle(boxed, (bb[0], bb[1]), (bb[2], bb[3]), (0, 165, 255), _bt)
            cv2.putText(boxed, "part", (bb[0], max(bb[1] - 6, 16)), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.6, w / 1600), (0, 165, 255), _ew + 1)
            cv2.imwrite(str(boxs_dir / f"{nm}.jpg"), boxed)
            n += 1

    for fi, pts in shots:   # 탭 프레임: 점+마스크+박스 더 자세히(박스뷰 위에 덮어써 확인성↑)
        mk = masks.get(int(fi)); base = _rd(fs[int(fi)]); has = mk is not None and mk.shape == (h, w)
        vis = _overlay(base, mk) if has else base
        bb = _bbox(mk) if has else None
        _r, _bt, _ew = _ov_sizes(w, h)
        if bb:
            cv2.rectangle(vis, (bb[0], bb[1]), (bb[2], bb[3]), (0, 165, 255), _bt)
        for rx, ry, lab in pts:
            cv2.circle(vis, (int(rx * w), int(ry * h)), _r, (255, 60, 0) if lab else (0, 0, 255), -1)
            cv2.circle(vis, (int(rx * w), int(ry * h)), _r, (255, 255, 255), _ew)
        cv2.imwrite(str(boxs_dir / f"{stem}_{Path(fs[int(fi)]).stem}.jpg"), vis)
    return n, len(fs)

# 학습은 대시보드와 다른 프로세스에서 돈다. 두 프로세스가 같은 job 을 보게 하는 방법은
# 파일 하나다. 자식이 진행 상황을 <job>.json 으로 쓰고, 부모가 읽는다.
# 중단은 반대 방향이라 <job>.cancel 파일로 알린다.
#
# 왜 나눴나: 예전에는 학습이 대시보드와 같은 프로세스의 스레드였다. 램 캐시가 35,276장을
# 올리는 동안 프로세스가 I/O 대기(D 상태)로 멈춰 API 가 통째로 죽었고(정적 파일도 20초
# 타임아웃), 그래서 중단 버튼을 눌러도 요청이 서버에 닿지 못했다.
JOBS_DIR = RESULTS / "_jobs"
_PROC = {}                      # job -> subprocess.Popen (부모만 씀)


class JobIO(dict):
    """자식이 쓰는 job 딕셔너리. 값이 바뀌면 파일로 흘리고, 중단은 파일에서 읽는다."""

    def __init__(self, path, *a, **k):
        super().__init__(*a, **k)
        self._p = Path(path)
        self._c = Path(str(path) + ".cancel")
        self._t = 0.0

    def update(self, *a, **k):
        super().update(*a, **k)
        self.flush()

    def __setitem__(self, key, val):
        super().__setitem__(key, val)
        self.flush()

    def get(self, key, default=None):
        if key == "cancel" and self._c.exists():      # 부모가 만든 중단 표시
            return True
        return super().get(key, default)

    def flush(self, force=False):
        now = time.time()
        if not force and now - self._t < 0.7:         # 배치마다 쓰면 디스크가 시달린다
            return
        self._t = now
        # force = 마지막 상태. 윈도우는 화면이 읽는 순간 못 바꾸는데, 놓치면 다 끝난 학습이 죽은 것으로 보여 다시 해 본다
        for _ in range(20 if force else 1):
            try:
                self._p.parent.mkdir(parents=True, exist_ok=True)
                tmp = self._p.with_suffix(".tmp")
                tmp.write_text(json.dumps(self, ensure_ascii=False, default=str), encoding="utf-8")
                tmp.replace(self._p)                  # 읽는 쪽이 반쪽 파일을 보지 않게
                return
            except (OSError, TypeError):
                time.sleep(0.05 if force else 0)


def _job_file(jid):
    return JOBS_DIR / (str(jid) + ".json")


def job_status(jid):
    """부모가 보는 상태. 자식 프로세스가 쓴 파일이 있으면 그것이 최신이다."""
    if not re.fullmatch(r"[0-9a-f]{8}", str(jid)):      # 주소로 들어온 값이라 다른 .json 을 가리킬 수 있다
        return {"error": "unknown job"}
    f = _job_file(jid)
    if f.exists():
        try:
            # 파일보다 먼저 본다. 나중에 보면 그 사이 정상으로 끝난 학습을 죽은 것으로 안다
            p = _PROC.get(jid)                          # 서버를 다시 켜면 비어 있어 running.json 으로 확인한다
            alive = p.poll() is None if p else (_running_child() or {}).get("job") == jid
            d = json.loads(f.read_text(encoding="utf-8"))
            if d.get("running") and not alive:
                # 자식이 죽었는데 파일이 running 이면(강제 종료·크래시) 그대로 두지 않는다
                d.update(running=False, stage="error",
                         error="끝나기 전에 멈췄습니다(메모리 부족 · 서버 재시작 등). 학습을 다시 시작하세요.")
            JOBS[jid] = d
            return d
        except (OSError, ValueError):
            pass
    return JOBS.get(jid, {"error": "unknown job"})


def start_job(target, *args, active=None, **state):
    """한 번에 하나만 도는 백그라운드 작업을 시작한다. {"job": id} 또는 {"error": 사유}.

    값 검사와 변환은 부르는 쪽에서 먼저 끝낸다. 잠근 뒤에 실패하면 잠금이 안 풀려서
    서버를 다시 띄울 때까지 모든 작업이 '이미 실행 중' 으로 막힌다.
    target(job_id, *args) 은 끝날 때 _BUSY["on"] = False 로 스스로 잠금을 푼다.
    active={"kind":…, "session":…} 를 주면 화면을 새로 열어도 이어 보게 _ACTIVE 에 올린다.
    """
    with _LOCK:
        if _BUSY["on"]:
            return {"error": "이미 실행 중입니다. 끝난 뒤 다시 시도하세요."}
        _BUSY["on"] = True
    jid = uuid.uuid4().hex[:8]
    try:
        JOBS[jid] = {"stage": "start", "running": True, "error": None, **state}
        if active:
            _ACTIVE.update(job=jid, **active)
        threading.Thread(target=target, args=(jid, *args), daemon=True).start()
    except Exception as e:   # noqa: BLE001 - 여기서 실패하면 잠금을 풀 작업이 없다
        JOBS.pop(jid, None)  # 남겨 두면 active_job 이 돌지 않는 작업을 '진행 중' 으로 알린다
        _BUSY["on"] = False
        logger.exception("작업 시작 실패")
        return {"error": f"작업을 시작하지 못했습니다: {type(e).__name__}: {e}"}
    return {"job": jid}

# ==================== 멀티클래스 부품 라벨링 (장비별 위저드) ====================
# 부품별 저장소(results/autolabels/<부품>/)에 라벨을 누적. 파일명=<영상>_<프레임>.
# 부품 하나씩: 탭 → 라벨 생성(전파) → 다음 부품. 다 모으면 고른 부품만 통합 학습.
# 학습 run = results/<시각>/ (train/·model/·pred/<부품>/·meta.json).
# 개발자용 상세 로그(백그라운드 작업 추적): 회전 파일 + 타임스탬프 + 전체 트레이스백.
# 사용자용 친절 로그(job["log"], 프론트 터미널)와 분리 저장.
LOG_DIR = RESULTS / "_logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger("xr.parts")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    _fh = logging.handlers.RotatingFileHandler(
        LOG_DIR / "pipeline.log", maxBytes=2_000_000, backupCount=5, encoding="utf-8")
    _fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(_fh)
    logger.propagate = False

# ==================== 부품별 영속 오토라벨 저장소 ====================
# 오토라벨 산출(학습라벨+확인 이미지)을 학습 결과(results/<시각>/)와 분리해 부품별로 영속 보관한다.
#   results/autolabels/<부품>/{images/<영상>,labels,boxs}  (labels·boxs 파일명=<영상>_<프레임>)
# 프론트는 여전히 '세션' 개념으로 동작하므로, 이 영속 저장소 전체를 단일 세션(PERSIST)처럼 합성해 노출한다.
PERSIST = "autolabel"          # 프론트에 노출하는 단일 영속 세션 이름

def _video_stem(name):
    """파일명/stem에서 뒤 프레임번호 제거 → 영상 stem. 'train_00012'→'train', 'Gearbox_gearbox1_00007'→'Gearbox_gearbox1'."""
    return re.sub(r"_\d+$", "", Path(name).stem)

def _part_root_for_video(video):
    """영상(부품경로 키 또는 stem) → 그 부품 폴더(data/bell412/<부품>).
    resolve_video 로 부품경로 기반 유니크 해석(같은 stem 이 다른 부품에 있어도 안 꼬임).
    못 찾으면 안전 폴백(data/bell412/_unmapped)."""
    vp = autolabel.resolve_video(video)
    if vp is not None:
        return autolabel.part_root_of(vp)
    return config.PARTS_ROOT / "_unmapped"

def _autolabel_store(video):
    """영상(부품경로 키/stem) → 그 부품 영속 오토라벨 저장소 dict.
    results/autolabels/<부품>/{images/<stem>/, labels, boxs} (영속 = '라벨됨' 유지).
    images 는 프레임 저장소(전 프레임, autolabel.cache_dir_of 와 동일 트리)를 겸한다 = _frame_cache 폐지."""
    return _store_for_part(_part_root_for_video(video).name)

def _store_for_part(part):
    """부품 폴더명 → 그 부품 영속 저장소 dict. (검수 썸네일/삭제에서 part 를 알 때 유니크)."""
    base = autolabel.AUTOLABELS / part
    return {"root": base, "images": base / "images", "labels": base / "labels", "boxs": base / "boxs"}

def _is_name(name):
    """경로 한 칸짜리 이름인가. 경로에 그대로 붙여 읽고 지우므로 다른 폴더나 드라이브를 가리키면 안 된다."""
    return bool(name) and name != ".." and Path(name).name == name

def _store_for_frame(name):
    """프레임 파일명(<영상>_<프레임>.jpg) → 그 부품 저장소."""
    return _autolabel_store(_video_stem(name))

def _persist_videos():
    """부품별 영속 저장소를 스캔 → {영상stem: {labels, frames}}. 프론트 labeledMap 재료(세션 무관 통합)."""
    videos = {}
    if autolabel.AUTOLABELS.exists():
        for lbl_dir in autolabel.AUTOLABELS.glob("*/labels"):
            for tp in lbl_dir.glob("*.txt"):
                v = _video_stem(tp.name)
                d = videos.setdefault(v, {"labels": 0, "frames": 0})
                d["labels"] += 1
                d["frames"] += 1
    return videos

def parts_sessions():
    """부품별 영속 저장소(results/autolabels/<부품>)를 단일 세션(PERSIST)으로 합성해 반환(프론트 호환).
    videos={영상stem:{labels,frames}}, trained=현재 서비스 모델이 이미 가진 부품의 영상."""
    videos = _persist_videos()
    trained = []
    sv = served_model()          # 현재 서비스 모델이 보유한 부품 → 그 부품의 영상은 '학습됨'으로 표시
    if sv:
        classes = set(sv.get("classes", []))
        try:
            sys.path.insert(0, str(config.BASE_DIR / "scripts" / "experiments"))
            import build_multiclass as bm
            trained = [v for v in videos if bm.stem_to_class(f"{v}_0") in classes]
        except Exception:
            trained = []
    return [{"session": PERSIST, "videos": videos, "n_videos": len(videos),
             "total_labels": sum(v["labels"] for v in videos.values()),
             "trained": trained, "updated": ""}]

def _clear_video(store, video, keep=()):
    """그 영상(stem)의 라벨·boxs 만 지우고 지운 수를 반환. 프레임 이미지(images/<stem> 캐시)는 재사용하므로 보존.
    keep = 남길 파일 이름들."""
    n = 0
    for g in (store["labels"].glob(f"{video}_*.txt"),
              store["boxs"].glob(f"{video}_*.jpg")):
        for f in list(g):
            if f.name not in keep and _video_stem(f.name) == video:   # gear1 의 것을 지울 때 gear1_x1 은 다른 영상이다
                f.unlink(missing_ok=True); n += 1
    return n

# ==================== 참조샷(탭 포인트) 영속 저장/로드 ====================
# 라벨은 서버(autolabel/labels)에 영속하지만, 참조샷(사람이 찍은 탭 포인트)은 여태 프론트
# localStorage 에만 있어 이관·타 브라우저에서 안 떴다. → 부품 폴더에 shots.json 으로 durable 보관.
#   results/autolabels/<부품>/shots.json = {"<영상stem>": {"<프레임>": [[rx,ry,lab], ...]}}
_SHOTS_LOCK = threading.Lock()     # 탭마다 오는 저장 요청과 라벨 생성 스레드가 같은 파일을 고친다

def _shots_update(store, fn):
    """shots.json 을 읽어 fn(data) 로 고친 뒤 통째로 바꿔 넣고 fn 의 반환값을 돌려준다.
    읽지 못하면 ValueError. 빈 것으로 보고 덮어쓰면 사람이 찍은 점이 부품째 사라진다."""
    fp = store["root"] / "shots.json"
    with _SHOTS_LOCK:
        data = {}
        if fp.exists():
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                raise ValueError("shots.json 을 읽을 수 없습니다") from e
            if not isinstance(data, dict):
                raise ValueError("shots.json 을 읽을 수 없습니다")
        out = fn(data)
        tmp = fp.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(fp)                       # 읽는 쪽이 반쪽 파일을 보지 않게
    return out

def _save_shots(video, shots):
    """이 영상의 참조샷(탭 포인트)을 그 부품 shots.json 에 병합 저장.
    shots=[[frame,[[rx,ry,lab],...]],...] (화면이 보낸 점). 받은 프레임만 새로 쓰고 다른 영상과,
    그 영상의 다른 프레임(다른 화면이 찍은 점 · 제외점뿐인 프레임)은 보존한다. 저장했으면 True. 실패해도 라벨은 만들려고 로그만 남긴다.
    라벨을 만들기 전에만 부른다. 다 만든 뒤에 쓰면 만드는 동안 찍고 지운 점이 시작할 때로 되돌아간다."""
    vp = autolabel.resolve_video(video)
    if not vp:
        return
    stem = vp.stem
    store = _autolabel_store(video)
    store["root"].mkdir(parents=True, exist_ok=True)
    frames = {}
    for fi, pts in (shots or []):
        frames[str(int(fi))] = [[float(rx), float(ry), int(lab)] for rx, ry, lab in pts]
    try:
        _shots_update(store, lambda data: data.update({stem: {**(data.get(stem) or {}), **frames}}))
        return True
    except (OSError, ValueError):
        logger.exception("참조샷 저장 실패(라벨은 계속 만든다)")

def _shots_now(store, stem, sent):
    """지금 shots.json 에 있는 그 영상의 참조샷을 sent 와 같은 꼴로. 부품점이 있는 프레임만. 읽지 못하면 받은 점(sent) 그대로."""
    try:
        with _SHOTS_LOCK:
            frames = json.loads((store["root"] / "shots.json").read_text(encoding="utf-8")).get(stem) or {}
        return [[f, pts] for f, pts in sorted((int(k), v) for k, v in frames.items()) if any(q[2] for q in pts)]
    except (OSError, ValueError, AttributeError):
        return sent

_NO_SHOTS = set()                  # 마지막 참조샷까지 지운 영상. 그때 만들고 있던 라벨은 버린다(_label_one)

def save_shot(video, frame, points):
    """참조샷 한 프레임의 탭을 즉시 shots.json 에 저장.

    왜 필요한가: 탭 저장이 전파 함수(_save_shots) 안에만 있어서, 탭을 고치고 라벨 생성을
    돌리지 않으면 서버에 아무것도 남지 않았다. 화면은 새로고침 때 서버 값으로 통째
    교체하므로(loadShots) 고친 탭이 조용히 옛 값으로 되돌아갔다.
    삭제는 이미 즉시 저장(delete_shot)이라 추가·수정만 반대로 굴던 셈이다.
    빈 목록을 보내면 그 프레임 키를 지운다(라벨 파일은 건드리지 않는다 - delete_shot 의 몫).
    """
    vp = autolabel.resolve_video(video)
    if not vp:
        return {"error": f"영상을 찾지 못함: {video}"}
    try:
        fi = str(int(frame))
    except (TypeError, ValueError):
        return {"error": "frame 이 정수가 아닙니다."}
    pts = []
    for q in (points or []):
        if not isinstance(q, (list, tuple)) or len(q) < 3:
            return {"error": f"점 형식이 잘못됐습니다: {q}"}
        try:
            rx, ry, lab = float(q[0]), float(q[1]), int(q[2])
        except (TypeError, ValueError):
            return {"error": f"점 값이 숫자가 아닙니다: {q}"}
        if not (0.0 <= rx <= 1.0 and 0.0 <= ry <= 1.0):
            return {"error": "점이 화면 밖입니다."}
        pts.append([rx, ry, 1 if lab else 0])
    store = _autolabel_store(video)
    store["root"].mkdir(parents=True, exist_ok=True)

    def _put(data):
        frames = dict(data.get(vp.stem) or {})
        if pts:
            frames[fi] = pts
        else:
            frames.pop(fi, None)
        data[vp.stem] = frames
        return len(frames)

    try:
        n_frames = _shots_update(store, _put)
    except ValueError as e:
        return {"error": str(e)}
    except OSError as e:
        return {"error": f"저장 실패: {e}"}
    # 화면은 참조샷을 DB(load_shots)에서 되살린다. 파일만 쓰면 새로고침 때 안 보인다.
    _db_sync_part(video)
    return {"ok": True, "video": vp.stem, "frame": int(fi), "points": len(pts),
            "frames": n_frames}


def delete_shot(video, frame):
    """참조샷 1개(그 프레임의 탭 포인트) 삭제 → shots.json 에 즉시 반영.
    화면에서만 지우면 새로고침 때 서버 값으로 되살아난다."""
    vp = autolabel.resolve_video(video)
    if not vp:
        return {"error": f"영상을 찾지 못함: {video}"}
    store = _store_for_part(autolabel.part_root_of(vp).name)
    if not (store["root"] / "shots.json").exists():
        return {"ok": True, "removed": False}
    fi = str(int(frame))

    def _drop(data):
        frames = data.get(vp.stem) or {}
        removed = frames.pop(fi, None) is not None
        if frames:
            data[vp.stem] = frames
        else:
            data.pop(vp.stem, None)      # 남은 참조샷이 없으면 그 영상 키도 지운다
        return removed, bool(frames)

    try:
        removed, left = _shots_update(store, _drop)
    except ValueError as e:
        return {"error": str(e)}
    except OSError as e:
        return {"error": f"저장 실패: {e}"}
    # 참조샷이 하나도 없으면 그 라벨은 근거가 없어진다 -> 이 영상 라벨·박스 미리보기 삭제.
    # (라벨은 참조샷 여러 개가 합쳐진 전파 결과라 참조샷 1개분만 골라 지울 수는 없다)
    if not left:
        _NO_SHOTS.add(vp)            # 지우기 전에 적어야, 그 사이 새 라벨이 들어와도 한쪽은 지운다
    removed_labels = 0 if left else _clear_video(store, vp.stem)
    _db_sync_part(video)             # DB 참조샷·라벨 색인도 맞춘다
    logger.info(f"[delete_shot] {vp.stem} #{frame} removed={removed} labels={removed_labels}")
    return {"ok": True, "removed": removed, "removed_labels": removed_labels}


def load_shots():
    """모든 부품 shots.json 취합 → {"<영상stem>": {"<프레임>": [[rx,ry,lab],...]}}. 프론트 참조샷 복원용."""
    out = {}
    if not autolabel.AUTOLABELS.exists():
        return out
    for fp in sorted(autolabel.AUTOLABELS.glob("*/shots.json")):
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict):
            for video, frames in data.items():
                if isinstance(frames, dict):
                    out.setdefault(video, {}).update(frames)
    return out

def _label_one(j, video, vp, shots, saved, note, **state):
    """영상 하나 → SAM2 전파 → 그 부품 영속 저장소에 <stem>_<프레임>로 누적. (라벨수, 전체프레임수) 반환.
    새 라벨은 _new 에 다 만든 뒤에 옛것과 바꾼다. 만들다 실패하면 옛 라벨이 그대로 남는다.
    점은 받은 shots 가 아니라 지금 저장된 것을 쓴다. 일괄 작업에서 차례를 기다리는 동안 고친 점을 따르기 위해서다.
    받은 점을 저장하지 못했으면(saved 가 거짓) 파일에 없으므로 받은 것을 그대로 쓴다."""
    store = _store_for_part(autolabel.part_root_of(vp).name)
    _NO_SHOTS.discard(vp)
    if saved:
        shots = _shots_now(store, vp.stem, shots)
    if not shots:                              # 기다리는 동안 점을 모두 지웠다
        return 0, 0
    new = store["root"] / "_new"
    shutil.rmtree(new, ignore_errors=True)     # 만들다 서버가 꺼졌으면 남아 있다
    for d in (store["labels"], store["boxs"], store["images"], new / "labels", new / "boxs"):
        d.mkdir(parents=True, exist_ok=True)
    j.update(stage="propagate", note=note, prog_done=0, prog_total=0, prog_step="propagate", **state)

    def _prog(step, done, total):   # 화면에 tqdm 처럼 개수를 보여준다
        j.update(prog_step=step, prog_done=done, prog_total=total)

    try:
        n, tot = _propagate_into(video, shots, new / "labels", new / "boxs", progress=_prog)
        made = [p for g in ("labels", "boxs") for p in (new / g).iterdir()]
        for p in made:                         # 먼저 덮어쓴다. 옛것부터 지우면, 옮기다 멈췄을 때 둘 다 없어진다
            p.replace(store[p.parent.name] / p.name)
        _clear_video(store, vp.stem, keep={p.name for p in made})
        # 만드는 동안 영상이나 그 참조샷을 모두 지웠으면 라벨도 남기지 않는다(delete_video · delete_shot 과 같다).
        # 넣은 뒤에 본다. 먼저 보면, 보고 나서 넣기 전에 지운 것을 놓친다
        if not vp.exists() or vp in _NO_SHOTS:
            n = 0
            _clear_video(store, vp.stem)
    except Exception:
        if vp.exists() or not vp.parent.exists():   # videos 폴더째 없으면 영상을 지운 게 아니라 부품 이름을 바꾼 것이다
            raise
        n = tot = 0                            # 만드는 동안 영상을 지워 프레임을 못 읽었다. 일괄이면 다음 영상으로 간다
    finally:
        shutil.rmtree(new, ignore_errors=True)
        _db_sync_part(video)                   # 파일을 바꾼 직후 DB 색인 최신화(조회가 DB 라서 필수)
    return n, tot

def _run_parts_label(job_id, session, video, shots):
    """부품 영상 하나의 라벨 생성. video = 부품경로 키 또는 stem, 반환 식별자는 stem."""
    j = JOBS[job_id]
    try:
        vp = autolabel.resolve_video(video)
        if not vp:
            raise RuntimeError(f"영상을 찾지 못함: {video}")
        saved = _save_shots(video, shots)      # 참조샷(탭 포인트) 영속 저장 → 재접속·타 브라우저 복원
        n, tot = _label_one(j, video, vp, shots, saved, f"{vp.stem} 라벨 생성 중")
        boxs = _store_for_part(autolabel.part_root_of(vp).name)["boxs"]
        taps = [_b64(_rd(p), w=520) for p in sorted(boxs.glob(f"{vp.stem}_*.jpg"))][:6]
        j.update(stage="done", running=False, video=vp.stem, labels=n, frames=tot,
                 session=PERSIST, taps=taps)
    except Exception as e:
        logger.exception("백그라운드 작업 오류")
        j.update(stage="error", error=f"{type(e).__name__}: {e}", running=False)
    finally:
        _BUSY["on"] = False
        gc.collect(); torch.cuda.empty_cache()

def start_parts_label(session, video, shots):
    if not video or not shots:
        return {"error": "이 부품에 점(참조샷)이 없습니다."}
    vp = autolabel.resolve_video(video)
    r = start_job(_run_parts_label, PERSIST, video, shots, session=PERSIST, video=vp.stem if vp else video)
    return r if "error" in r else {**r, "session": PERSIST}

def _run_parts_label_batch(job_id, session, items):
    """탭한 부품 여러 개를 한 번에: 각 영상 SAM2 전파 → 각 부품 영속 저장소 누적. items=[{video,shots},...]."""
    j = JOBS[job_id]
    try:
        results = []
        total = len(items)
        # 차례가 왔을 때 쓰면, 앞 영상을 만드는 동안 고친 점이 되돌아간다
        saved = [_save_shots(it.get("video"), it.get("shots")) for it in items]
        for k, it in enumerate(items, 1):
            video, shots = it.get("video"), it.get("shots")
            if not video or not shots:
                continue
            vp = autolabel.resolve_video(video)
            if not vp:
                continue
            n, tot = _label_one(j, video, vp, shots, saved[k - 1], f"{k}/{total} · {vp.stem}", done=k - 1, total=total)
            results.append({"video": vp.stem, "labels": n, "frames": tot})
        j.update(stage="done", running=False, session=PERSIST, done=total, total=total, results=results)
    except Exception as e:
        logger.exception("백그라운드 작업 오류")
        j.update(stage="error", error=f"{type(e).__name__}: {e}", running=False)
    finally:
        _BUSY["on"] = False
        gc.collect(); torch.cuda.empty_cache()

def start_parts_label_batch(session, items):
    items = [it for it in (items or []) if it.get("video") and it.get("shots")]
    if not items:
        return {"error": "탭한 부품이 없습니다."}
    r = start_job(_run_parts_label_batch, PERSIST, items, session=PERSIST)
    return r if "error" in r else {**r, "session": PERSIST}

OCCL_P = 0.5              # 합성 객체 중 절반은 판넬로 부분 가림(7/30 레시피)
OCCL_FRAC = (0.35, 0.8)   # 가림 판넬 폭 = 부품 박스 폭의 35~80%


def _pool_key(ol, n_syn, bgs, occs):
    """합성 결과를 재사용해도 되는지 판단하는 지문.

    합성 그림은 (오려낸 부품 = 라벨 박스, 배경, 가림 누끼, 장수)로 결정된다.
    클래스 번호는 세션마다 다시 매기므로 지문에 넣지 않고, 라벨은 좌표만 본다.
    """
    h = hashlib.md5()
    for lp in sorted(Path(ol).glob("*.txt")):
        if lp.name.startswith("syn_"):
            continue
        h.update(lp.name.encode("utf-8"))
        for line in lp.read_text(encoding="utf-8").splitlines():
            f = line.split()
            if len(f) == 5:
                h.update((" ".join(f[1:])).encode("utf-8"))   # 클래스 번호 제외
    h.update(("|%d|%d|%d|%s|%s" % (n_syn, len(bgs), CUT_PER_CLASS,
                                   ",".join(sorted(Path(b).name for b in bgs)),
                                   str(len(occs)))).encode("utf-8"))
    return h.hexdigest()[:12]


def _pool_reuse(pool, oi, ol, n_syn, name2idx, logln):
    """보관소의 합성 그림을 세션에 하드링크로 넣고, 라벨만 이 세션의 클래스 번호로 다시 쓴다."""
    meta = pool / "boxes.json"
    if not meta.exists():
        return 0
    try:
        boxes = json.loads(meta.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return 0
    made = 0
    for name, items in sorted(boxes.items()):
        if made >= n_syn:
            break
        src = pool / (name + ".jpg")
        if not src.exists():
            continue
        lines = []
        for it in items:            # [클래스이름, cx, cy, w, h]
            ci = name2idx.get(it[0])
            if ci is None:          # 이 세션에서 안 배우는 부품이면 그 박스만 버린다
                continue
            lines.append("%d %.6f %.6f %.6f %.6f" % (ci, it[1], it[2], it[3], it[4]))
        if not lines:
            continue
        dst = oi / (name + ".jpg")
        try:
            if not dst.exists():
                os.link(src, dst)               # 하드링크: 같은 디스크면 용량이 늘지 않는다
        except OSError:
            shutil.copy(src, dst)               # 파일시스템이 다르면 복사로 내려온다
        (ol / (name + ".txt")).write_text(NEWLINE.join(lines) + NEWLINE, encoding="utf-8")
        made += 1
    if made:
        logln("배경 합성 재사용 · %d장" % made, "ok")
    return made


def _xyxy_to_yolo(bb, w, h):
    """픽셀 박스 (x0, y0, x1, y1) → YOLO 라벨 값 (cx, cy, w, h), 이미지 크기 대비 0~1."""
    return (bb[0] + bb[2]) / 2 / w, (bb[1] + bb[3]) / 2 / h, (bb[2] - bb[0]) / w, (bb[3] - bb[1]) / h


def _synth_augment(oi, ol, logln, n_syn=400, cancelled=None, class_weights=None, names=None):
    """멀티클래스 학습셋(oi/ol)의 객체를 SAM2로 누끼 → 실배경에 copy-paste 합성 n_syn장 추가.
    배경 과적합을 줄이는 opt-in 증강. 라벨의 원래 클래스 idx를 유지한다."""
    import random
    random.seed(0)
    # 합성에 쓰는 자원은 한 폴더에 모아 둔다.
    #   data/bell412/_synth/backgrounds/  누끼를 붙일 바닥(공장·격납고)
    #   data/bell412/_synth/occluders/    부품을 부분적으로 가릴 누끼(금속판넬 등, 알파 PNG)
    synth_dir = config.PARTS_ROOT / "_synth"
    bgdir = synth_dir / "backgrounds"
    bgs = [str(p) for p in bgdir.rglob("*.jpg")] if bgdir.exists() else []
    ocdir = synth_dir / "occluders"
    occs = []
    for op in sorted(ocdir.glob("*.png")) if ocdir.is_dir() else []:
        oi_img = cv2.imread(str(op), cv2.IMREAD_UNCHANGED)
        if oi_img is not None and oi_img.ndim == 3 and oi_img.shape[2] == 4:
            occs.append(oi_img)
    if not bgs:
        logln("배경 이미지 없음(data/bell412/_synth/backgrounds) → 배경 합성 증강 생략", "info"); return 0

    # 이미 만들어 둔 합성이 있으면 그것을 쓴다. 누끼(SAM2)보다 먼저 확인해서, 재사용되면
    # SAM2 를 올리지도 않는다(누끼 12분 + 합성 5분이 통째로 사라진다).
    name2idx = {n: i for i, n in enumerate(names or [])}
    reuse = os.environ.get("XR_SYNTH_REUSE", "1").lower() not in ("0", "false", "no")
    pool = None
    if reuse and name2idx:
        pool = SYNTH_POOL / _pool_key(ol, n_syn, bgs, occs)
        if pool.is_dir():
            made = _pool_reuse(pool, oi, ol, n_syn, name2idx, logln)
            if made:
                return made

    def _prep_bg(path):
        bg = _rd(path); h, w = bg.shape[:2]
        cw, ch = int(w * random.uniform(0.7, 1.0)), int(h * random.uniform(0.7, 1.0))
        x, y = random.randint(0, w - cw), random.randint(0, h - ch); bg = bg[y:y + ch, x:x + cw]
        s = 960 / max(bg.shape[:2])
        if s < 1:
            bg = cv2.resize(bg, (int(bg.shape[1] * s), int(bg.shape[0] * s)))
        if random.random() < 0.5:
            bg = cv2.flip(bg, 1)
        return np.clip(bg.astype(np.float32) * random.uniform(0.7, 1.25), 0, 255).astype(np.uint8)

    def _paste(bg, fg, x, y):
        H, W = bg.shape[:2]; h, w = fg.shape[:2]
        x0, y0 = max(0, x), max(0, y); x1, y1 = min(W, x + w), min(H, y + h)
        if x1 <= x0 or y1 <= y0:
            return None
        sub = fg[y0 - y:y1 - y, x0 - x:x1 - x]; al = sub[:, :, 3:4].astype(np.float32) / 255
        bg[y0:y1, x0:x1] = (sub[:, :, :3].astype(np.float32) * al + bg[y0:y1, x0:x1].astype(np.float32) * (1 - al)).astype(np.uint8)
        ys, xs = np.where(sub[:, :, 3] > 15)
        return None if len(xs) == 0 else (x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()), y0 + int(ys.max()))

    # 1) 누끼: 객체를 SAM2 마스크로 오려 RGBA 로 보관.
    #    비용이 큰 단계라 두 가지로 줄인다.
    #      (a) 부품당 CUT_PER_CLASS 장만 고르게 뽑는다. 인접 프레임은 거의 같은 그림이라
    #          495장을 다 돌려도 다양성이 늘지 않고 시간만 든다(실측 495장 = 2분 13초).
    #      (b) 잘라낸 조각을 캐시한다. 라벨이 그대로면 다음 학습부터 SAM2 를 안 돈다.
    CUTS_DIR.mkdir(parents=True, exist_ok=True)
    by_cls_src = {}                        # 클래스 -> [(이미지, 라벨)]
    for ip in sorted(oi.glob("*.jpg")):
        if ip.stem.startswith("syn_"):
            continue
        lp = ol / f"{ip.stem}.txt"
        if not lp.exists():
            continue
        head = lp.read_text(encoding="utf-8").split()
        if len(head) < 5:
            continue
        by_cls_src.setdefault(int(head[0]), []).append((ip, lp))
    picked = []
    for ci, items in sorted(by_cls_src.items()):
        step = max(1, len(items) // CUT_PER_CLASS)
        picked += [(ip, lp, ci) for ip, lp in items[::step][:CUT_PER_CLASS]]
    if not picked:
        logln("배경 합성 증강 생략(대상 없음)", "info"); return 0

    logln("배경 합성 증강 중...", "info")
    logger.info(f"[synth] 누끼 대상 {len(picked)}장 선별(부품당 최대 {CUT_PER_CLASS})")
    cuts, hit, miss = [], 0, 0
    pred = None
    for _k, (ip, lp, ci) in enumerate(picked):
        if cancelled and _k % 20 == 0 and cancelled():
            raise _Cancelled
        # 캐시 키에 박스 좌표의 해시를 붙인다. 전에는 파일 시각으로 무효화했는데(캐시가
        # 라벨보다 새것이면 재사용), 여기 들어오는 lp 는 세션 폴더에 방금 복사된 사본이라
        # 항상 캐시보다 새것이었다. 그래서 재사용이 언제나 0 이고 매 학습마다 2,100장을
        # 다시 오려 11분을 썼다(로그 "캐시 재사용 0 · 신규 2096"). 프레임은 안 바뀌고
        # 박스만 바뀌므로, 박스가 같으면 같은 누끼다.
        box_txt = lp.read_text(encoding="utf-8")
        key = hashlib.md5(box_txt.encode("utf-8")).hexdigest()[:8]
        cache = CUTS_DIR / f"{ip.stem}__{key}.png"
        if cache.exists():
            rgba = cv2.imread(str(cache), cv2.IMREAD_UNCHANGED)
            if rgba is not None and rgba.ndim == 3 and rgba.shape[2] == 4:
                cuts.append((rgba, ci)); hit += 1; continue
        if pred is None:                   # 캐시 미스가 하나라도 있을 때만 SAM2 를 올린다
            pred = _img_predictor()
        im = _rd(ip); h, w = im.shape[:2]
        # 이미지 예측기는 전역에 하나뿐이라 set_image 와 predict 사이에 다른 요청이 끼어들면
        # 서로의 이미지를 덮어쓴다. 실제로 이 합성이 도는 동안 GT 화면의 탭이
        # "An image must be set" 로 죽거나, 세로 영상의 마스크(1920행)를 가로 프레임(1080행)에
        # 씌우려다 IndexError 로 죽었다. 이미지 한 장 단위로 잠근다 - 탭은 장 사이에 들어온다.
        with _MASK_LOCK:
            try:
                pred.set_image(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            except Exception:
                continue
            for line in box_txt.splitlines():
                f = line.split()
                if len(f) != 5:
                    continue
                cx, cy, bw, bh = map(float, f[1:])
                box = np.array([(cx - bw / 2) * w, (cy - bh / 2) * h,
                                (cx + bw / 2) * w, (cy + bh / 2) * h], np.float32)
                try:
                    with torch.inference_mode(), torch.autocast(DEV, dtype=torch.bfloat16):
                        masks, _, _ = pred.predict(box=box, multimask_output=False)
                    m = masks[0]; m = (m[0] if m.ndim == 3 else m) > 0.0
                except Exception:
                    continue
                bb = _bbox(m)
                if not bb or bb[2] - bb[0] < 12 or bb[3] - bb[1] < 12:
                    continue
                xa, ya, xb, yb = bb
                a = cv2.GaussianBlur(m[ya:yb + 1, xa:xb + 1].astype(np.uint8) * 255, (3, 3), 0)
                rgba = np.dstack([im[ya:yb + 1, xa:xb + 1], a])
                cuts.append((rgba, int(f[0]))); miss += 1
                cv2.imwrite(str(cache), rgba)   # 다음 학습에서 재사용
    if pred is not None:
        free_sam2()
    if not cuts:
        logln("배경 합성 증강 생략(대상 없음)", "info"); return 0
    # 클래스별로 나눠 담는다. 한 통에서 뽑으면 라벨 많은 부품이 합성까지 독점한다.
    by_cls = {}
    for rgba, ci in cuts:
        by_cls.setdefault(ci, []).append(rgba)
    logger.info(f"[synth] 누끼 완료: 캐시 재사용 {hit} · 신규 {miss} · 총 {len(cuts)}개({len(by_cls)}종)")

    # 2) 합성: 배경에 1~2개 랜덤 붙여넣기(회전·스케일), 멀티클래스 라벨 기록
    made = 0
    pool_boxes = {}
    for k in range(n_syn):
        if cancelled and k % 50 == 0 and cancelled():
            raise _Cancelled
        bg = _prep_bg(random.choice(bgs)); H, W = bg.shape[:2]; labels = []; items = []
        for _ in range(1 if random.random() > 0.25 else 2):
            # 클래스 추첨: 기본 균등. class_weights(부품별 실촬 장수)를 주면 비례 추첨 —
            # 부품당 합성을 "실촬의 N배"로 맞출 때 쓴다(균등이면 라벨 많은 부품이 상대적으로 적게 받는다).
            cls_list = list(by_cls)
            if class_weights:
                w = [max(1, class_weights.get(c, 1)) for c in cls_list]
                ci = random.choices(cls_list, weights=w, k=1)[0]
            else:
                ci = random.choice(cls_list)
            rgba = random.choice(by_cls[ci])
            hh, ww = rgba.shape[:2]
            M = cv2.getRotationMatrix2D((ww / 2, hh / 2), random.uniform(-20, 20), 1.0)
            c, s = abs(M[0, 0]), abs(M[0, 1]); nw, nh = int(hh * s + ww * c), int(hh * c + ww * s)
            M[0, 2] += (nw - ww) / 2; M[1, 2] += (nh - hh) / 2
            cut = cv2.warpAffine(rgba, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
            tw = int(W * random.uniform(0.18, 0.42)); sc = tw / cut.shape[1]
            cut = cv2.resize(cut, (max(1, int(cut.shape[1] * sc)), max(1, int(cut.shape[0] * sc))))
            ch2, cw2 = cut.shape[:2]
            if cw2 >= W or ch2 >= H:
                continue
            bb = _paste(bg, cut, random.randint(0, W - cw2), random.randint(0, H - ch2))
            if not bb:
                continue
            # 부분 가림: 기체에 장착된 부품은 배관·판넬에 일부가 가려져 보인다. 판넬 누끼를 부품 위에
            # 얹고 라벨 박스는 그대로 둬서 "일부만 보이는 부품"을 배우게 한다(7/30 실험의 주 지렛대).
            if occs and random.random() < OCCL_P:
                oc = occs[random.randrange(len(occs))]
                bw2, bh2 = bb[2] - bb[0], bb[3] - bb[1]
                ow = max(8, int(bw2 * random.uniform(*OCCL_FRAC)))
                osc = ow / oc.shape[1]
                oc2 = cv2.resize(oc, (ow, max(8, int(oc.shape[0] * osc))))
                if random.random() < 0.5:
                    oc2 = cv2.flip(oc2, 1)
                ox = bb[0] + random.randint(-ow // 3, max(0, bw2 - ow // 2))
                oy = bb[1] + random.randint(-oc2.shape[0] // 3, max(0, bh2 - oc2.shape[0] // 2))
                _paste(bg, oc2, ox, oy)      # 라벨은 갱신하지 않는다
            box = _xyxy_to_yolo(bb, W, H)
            labels.append("%d %.6f %.6f %.6f %.6f" % (ci, *box))
            items.append([names[ci] if names and ci < len(names) else str(ci),
                          *(round(v, 6) for v in box)])
        if labels:
            nm = f"syn_{k:05d}"
            if pool is not None:            # 보관소에 원본을 두고 세션에는 하드링크만 건다
                pool.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(pool / (nm + ".jpg")), bg)
                try:
                    os.link(pool / (nm + ".jpg"), oi / (nm + ".jpg"))
                except OSError:
                    cv2.imwrite(str(oi / (nm + ".jpg")), bg)
                pool_boxes[nm] = items
            else:
                cv2.imwrite(str(oi / (nm + ".jpg")), bg)
            (ol / (nm + ".txt")).write_text(NEWLINE.join(labels) + NEWLINE, encoding="utf-8")
            made += 1
    if pool is not None and pool_boxes:      # 다음 학습이 그대로 쓸 수 있게 좌표를 이름으로 남긴다
        (pool / "boxes.json").write_text(json.dumps(pool_boxes, ensure_ascii=False),
                                         encoding="utf-8")
        logln(f"합성 보관소에 적립 · {pool.name} ({len(pool_boxes)}장)", "info")
    logln(f"배경 합성 증강 완료 · {made}장 추가"
          + (f" (판넬 가림 {len(occs)}종 적용)" if occs else " (가림 누끼 없음)"), "ok")
    return made

# ---- 내부 평가용 영상 ----
# data/bell412/<부품>/eval/*.mp4 : 성능 확인용 미학습 영상. 부품 폴더 안에 두어 그 부품의 자료가
# 한자리에 모이게 한다. autolabel._videos() 가 'eval' 폴더를 제외하므로 등록·목록·학습 화면에는
# 보이지 않는다. 프레임은 results/autolabels/eval/images/<stem> 에 쌓인다(autolabel.part_root_of 가
# videos 가 아닌 폴더는 그 폴더 이름을 저장소 이름으로 쓴다).
def eval_videos(part):
    d = config.PARTS_ROOT / part / "eval"
    return sorted(f for f in d.glob("*") if f.suffix.lower() in autolabel.VIDEO_EXT) if d.is_dir() else []


def _csv_epochs(runs_dir):
    """가장 최근 results.csv 를 [{epoch,box,cls,dfl,map50,map5095}, ...] 로 읽는다."""
    files = sorted(Path(runs_dir).glob("*/results.csv"), key=lambda f: f.stat().st_mtime)
    if not files:
        return []
    txt = files[-1].read_text(encoding="utf-8", errors="replace").strip().splitlines()
    if len(txt) < 2:
        return []
    head = [h.strip() for h in txt[0].split(",")]

    def pick(row, *names):
        for n in names:
            if n in head:
                v = row[head.index(n)].strip()
                if v:
                    try:
                        return round(float(v), 4)
                    except ValueError:
                        return None
        return None

    rows = []
    for ln in txt[1:]:
        row = ln.split(",")
        if len(row) < len(head):
            continue
        ep = pick(row, "epoch")
        if ep is None:
            continue
        rows.append({"epoch": int(ep),
                     "box": pick(row, "train/box_loss"), "cls": pick(row, "train/cls_loss"),
                     "dfl": pick(row, "train/dfl_loss"),
                     "map50": pick(row, "metrics/mAP50(B)", "metrics/mAP50"),
                     "map5095": pick(row, "metrics/mAP50-95(B)", "metrics/mAP50-95"),
                     # p·r·mAP 는 meta.json 기록용으로만 남긴다. 이 학습은 train 과 val 이
                     # 같은 폴더라 0.99 로 포화된다 — 성능 지표가 아니므로 화면에 그리지 않는다.
                     # 실제 성능은 사람 GT 로만 잰다(scripts/experiments/gt_viewer.py).
                     "p": pick(row, "metrics/precision(B)", "metrics/precision"),
                     "r": pick(row, "metrics/recall(B)", "metrics/recall")})
    return rows


class _Cancelled(Exception):
    """중단 요청. ultralytics 의 trainer.stop 은 에폭 경계에서만 확인되므로(100 에폭이면 몇 분씩
    안 멈춘다) 배치 콜백에서 이 예외를 올려 학습 루프를 즉시 빠져나온다."""


def _stage_labels(j, lbls, sel, name2idx, oi, ol):
    """부품별 라벨(class 0)을 골라 학습 폴더(oi 이미지 · ol 라벨)에 재색인해 넣는다.

    lbls = results/autolabels/<부품>/labels/<영상>_<프레임>.txt 목록, sel = 학습할 클래스 집합(None 이면 전체).
    돌려주는 값: (names, per, miss, input_cnt)
      names  학습 클래스. 이 순서가 라벨 번호이자 model.names 다(이하 클래스 표기 · 인덱스의 기준)
      per    {클래스: 넣은 장수}, miss {코드표에 없는 클래스: 버린 장수}, input_cnt 고른 부품의 라벨 총수
    """
    def _cls_of(lp):   # 부품 판정 = 라벨이 놓인 부품 폴더명(파일명 아님 → 안 꼬임)
        # 폴더명이 코드표·클래스명과 글자 그대로 같아야 한다. 카테고리 접두(Igb_·Tailrotor_·Tools_)가
        # 있어 소문자로 바꾸면 코드표(part_codes.json)와 안 맞아 전량 miss 로 탈락한다.
        return re.sub(r"\s+", "_", lp.parent.parent.name)

    if sel is not None:   # 선택한 부품만 산입 대상 → 진행바 분모도 선택분만
        lbls = [p for p in lbls if _cls_of(p) in sel]
    n_total = len(lbls)
    j.update(ingest_total=n_total, ingest_done=0)         # 산입 진행바(선택 부품 기준)
    per, miss = {}, {}
    # 1차 스캔: 부품별 라벨 수집.
    # 전역 목록(part_codes.json)을 그대로 쓰면 미학습 부품 뉴런이 남아 오검출 → 실제 학습 부품만 0..N-1 재색인.
    staged = []          # [(이미지경로, stem, 부품클래스, [박스4값,...]), ...]
    for k, lp in enumerate(lbls, 1):
        if k % 20 == 0 or k == n_total:
            j.update(ingest_done=k)                       # 산입 진행 실시간 갱신
            if j.get("cancel"):                           # 학습 전(라벨 산입) 단계에서도 중단이 먹게
                raise _Cancelled
        cls = _cls_of(lp)
        if cls not in name2idx:
            miss[cls] = miss.get(cls, 0) + 1; continue   # 코드표 미등록 부품 → 산입 실패
        video = _video_stem(lp.stem)                     # 라벨 <video>_<frame> → 이미지 images/<video>/<frame>.jpg
        ip = lp.parent.parent / "images" / video / f"{lp.stem[len(video) + 1:]}.jpg"
        if not ip.exists():
            continue                                     # 대응 프레임 이미지 없음 → 산입 실패
        boxes = [p[1:5] for p in (l.split() for l in lp.read_text(encoding="utf-8").splitlines()) if len(p) == 5]
        if not boxes:
            continue                                     # 빈 라벨 → 산입 실패
        staged.append((ip, lp.stem, cls, boxes))
        per[cls] = per.get(cls, 0) + 1
    # 압축 클래스공간: 실제 학습되는 부품만 정렬해 0..N-1 로 재색인(모델 nc = 학습 부품 수)
    names = sorted(per)
    cidx = {c: i for i, c in enumerate(names)}
    for _k, (ip, stem, cls, boxes) in enumerate(staged):   # 2차: 재색인 인덱스로 이미지·라벨 기록(<stem>=<video>_<frame>)
        if _k % 200 == 0 and j.get("cancel"):
            raise _Cancelled
        shutil.copy(ip, oi / f"{stem}.jpg")
        (ol / f"{stem}.txt").write_text(
            "\n".join(f"{cidx[cls]} {b[0]} {b[1]} {b[2]} {b[3]}" for b in boxes) + "\n",
            encoding="utf-8")
    return names, per, miss, n_total


def _run_multiclass(job_id, session, epochs, only_classes=None, augment=False):
    """부품별 저장소의 라벨(class 0) → 폴더명으로 클래스 재색인 → YOLO 학습 → 검출 평가.
    only_classes 지정 시 그 클래스만 학습. augment=True면 학습 전 배경 합성 증강 추가."""
    j = JOBS[job_id]

    # 로그는 세 곳으로 나간다.
    #   1) job["log"]                  프론트 터미널(폴링)
    #   2) results/_logs/pipeline.log  모든 작업이 섞이는 회전 로그(개발자용, 최근 것만)
    #   3) results/<시각>/train.log    이 학습만의 기록(모델·meta.json 과 같은 폴더에 남는다)
    # 3번이 없으면 학습이 끝난 뒤 "그때 무슨 일이 있었나"를 run 폴더만 보고는 알 수 없다.
    _runlog = {"path": None}

    def logln(msg, level="info"):
        j.setdefault("log", []).append({"level": level, "msg": msg})
        j.update()          # JobIO 면 파일로 흘린다(리스트 안쪽 변경은 감지되지 않는다)
        logger.log(logging.ERROR if level == "err" else logging.INFO, f"[multiclass:{job_id}] {msg}")
        p = _runlog["path"]
        if p:
            try:
                with open(p, "a", encoding="utf-8") as f:
                    f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} [{level}] {msg}\n")
            except Exception:   # noqa: BLE001 - 로그 기록 실패가 학습을 멈추면 안 된다
                pass

    try:
        runid = datetime.now().strftime("%y%m%d_%H%M%S")   # 이 학습 run = results/<시각>/
        session = runid
        sess = RESULTS / runid
        sess.mkdir(parents=True, exist_ok=True)
        _runlog["path"] = sess / "train.log"
        _runlog["sess"] = sess          # 취소·실패 정리에서 쓴다
        logln("학습 시작")
        logger.info(f"[multiclass:{job_id}] run {runid} 시작")   # run·job 은 서버 로그에만
        sys.path.insert(0, str(config.BASE_DIR / "scripts" / "experiments"))
        import build_multiclass as bm
        names, name2idx = bm.load_classes()
        # 학습 입력 = 부품별 영속 오토라벨(results/autolabels/<부품>/labels/<stem>_<frame>.txt).
        # 이미지는 results/autolabels/<부품>/images/<stem>/<frame>.jpg (프레임캐시 겸용).
        store_lbls = sorted(p for d in sorted(autolabel.AUTOLABELS.glob("*/labels")) for p in d.glob("*.txt"))
        if not store_lbls:
            raise RuntimeError("오토라벨 라벨이 없습니다. 부품을 먼저 탭·라벨 생성하세요.")

        # 1) 클래스 매핑 통합 (학습 입력 스테이징 = results/<시각>/train)
        j.update(stage="build", note="라벨 클래스 매핑 통합")
        logln("라벨 클래스 매핑 통합 중...", "info")
        oi, ol = sess / "train" / "images", sess / "train" / "labels"
        oi.mkdir(parents=True, exist_ok=True); ol.mkdir(parents=True, exist_ok=True)
        sel = set(only_classes) if only_classes else None    # 선택한 클래스만 학습(없으면 전체)
        # 고른 부품만 학습한다. 여기에 다른 부품을 자동으로 끼워 넣지 않는다.
        # 예전에는 '망각 방지'로 서비스 모델의 부품을 자동 합쳤는데, 한 부품만 고른 학습이
        # 35종 학습으로 불어나 25분씩 걸렸고 사용자가 고른 의미가 사라졌다(2026-09-02 제거).
        # 학습은 매번 from-scratch 라 고르지 않은 부품은 이 모델에서 사라진다. 그 사실은
        # 로그에만 남기고 학습 내용은 바꾸지 않는다. 적용 전 평가 화면이 수치로 다시 보여준다.
        if sel is not None:
            sv = served_model()
            gone = (set(sv.get("classes", [])) - sel) if sv else set()
            if gone:
                logger.info(f"[multiclass:{job_id}] 선택 {len(sel)}종만 학습 · 서비스 모델의 {len(gone)}종 제외")
        names, per, miss, input_cnt = _stage_labels(j, store_lbls, sel, name2idx, oi, ol)
        # 배경(네거티브) 산입: 부품이 없는 사진 = 라벨 파일 없이 이미지만 넣는다.
        # YOLO 는 라벨 없는 이미지를 '여기엔 아무 것도 없다'로 배운다(background). 클래스는 만들지 않는다.
        # 없으면 모델이 처음 보는 장면에서 36개 중 가장 비슷한 걸 골라 버린다(사무실 시리얼 사진을
        # gearbox 0.85 로 잡던 사고). 권장 비율은 학습셋의 10% 안쪽.
        n_bg = 0
        for _k, bp in enumerate(sorted((config.PARTS_ROOT / "_negatives" / "images").glob("*.jpg"))):
            if _k % 100 == 0 and j.get("cancel"):
                raise _Cancelled
            shutil.copy(bp, oi / f"bg_{bp.stem}.jpg")         # 라벨 파일을 쓰지 않는다 = 배경
            n_bg += 1
        if n_bg:
            logln(f"배경 사진 {n_bg}장 산입", "info")

        n_img = sum(per.values())
        if n_img < 5:
            raise RuntimeError(f"통합 라벨 부족({n_img}). 부품을 더 탭하세요. 미매핑: {miss}")
        # 학습률(산입률) = 정상 산입 ÷ 입력 × 100
        learn_rate = round(n_img / input_cnt * 100, 1) if input_cnt else 0.0
        j.update(input_total=input_cnt, ingested=n_img, learn_rate=learn_rate)
        # 학습률 로그는 학습 완료 후에 출력(산입 + 1 Epoch 완료가 확정돼야 학습률로 성립)
        yml = sess / "train" / "data.yaml"
        # 이름에 따옴표가 없으면 412_010_100 은 숫자로, no · null 은 거짓 · 빈 값으로 읽혀 다른 이름으로 학습된다
        nb = "\n".join(f"  {i}: {json.dumps(n, ensure_ascii=False)}" for i, n in enumerate(names))
        d = oi.resolve().as_posix()
        yml.write_text(f"path: {(sess / 'train').resolve().as_posix()}\ntrain:\n  - {d}\nval:\n  - {d}\nnames:\n{nb}\n",
                       encoding="utf-8")

        # 1.5) (opt-in) 배경 합성 증강: 누끼 → 실배경 copy-paste 로 학습셋 보강(배경 과적합 완화)
        #
        # 장수는 실촬에 비례시킨다. 예전에는 함수 기본값 400 장이 그대로 쓰여서, 실촬이 9천 장이든
        # 300 장이든 항상 400 장만 만들었다. 그래서 대시보드 학습으로는 지금 서비스 중인 모델
        # (실촬 9,083 + 합성 26,820 = 실촬의 3배)과 같은 레시피를 재현할 수 없었다.
        # 비율은 config.SYNTH_MULT 로 바꾼다. 0 이면 합성을 건너뛴다.
        n_aug = 0
        if augment:
            mult = float(os.environ.get("XR_SYNTH_MULT", getattr(config, "SYNTH_MULT", 3.0)))
            n_syn = int(round(n_img * mult))
            if n_syn > 0:
                j.update(note=f"배경 합성 증강 생성 중 (실촬 {n_img}장 x {mult:g} = {n_syn}장)")
                logln(f"배경 합성 증강 목표 {n_syn}장 (실촬 {n_img} x {mult:g})", "info")
                n_aug = _synth_augment(oi, ol, logln, n_syn=n_syn, names=names,
                                       cancelled=lambda: bool(j.get("cancel"))) or 0
            else:
                logln("합성 배수가 0 이라 배경 합성 증강을 건너뛴다", "info")

        # 학습에 실제로 들어가는 총 장수를 한 줄로 명확히 남긴다(로그만 보고 총량을 알 수 있게).
        # 예전엔 '합성 목표 684 / 재사용 681 / 배경 567' 이 따로 찍혀 총합을 사람이 더해야 했다.
        logln(f"학습 이미지 총 {n_img + n_aug + n_bg:,}장 = 실촬 {n_img:,} + 합성 {n_aug:,} + 배경 {n_bg:,}", "ok")

        # 2) 학습
        from ultralytics import YOLO
        j.update(stage="train", note=f"{n_img}장 / {len(per)}클래스", n_images=n_img,
                 n_augmented=n_aug, n_classes=len(per), epoch=0, total_epochs=epochs)
        # 배치 크기는 GPU VRAM 에 맞춰 조절해야 한다. 코드에 8 로 박혀 있으면
        # 8GB 카드에서 11m 을 돌릴 때 OOM 이 나도 손댈 곳이 없다. 설정으로 뺀다.
        #   RTX 5090(32GB) + 11m : 32 까지 됨      RTX 4060(8GB) + 11m : 4 권장
        #   config.TRAIN_BATCH 로 조절하고, 환경변수 XR_TRAIN_BATCH 가 있으면 그게 우선한다.
        batch = int(os.environ.get("XR_TRAIN_BATCH", getattr(config, "TRAIN_BATCH", 8)))
        logln(f"YOLO 학습 시작 (model={config.PRETRAINED}, epochs={epochs}, imgsz={config.IMG_SIZE}, "
              f"batch={batch}, device=0)", "info")
        model_dir = sess / "model"
        model = YOLO(config.PRETRAINED)
        bpe = max(1, (n_img + batch - 1) // batch)      # 에폭당 배치 수(진행바 계산용)
        total_batches = bpe * epochs
        _bcount = {"n": 0}

        def _on_batch(trainer):   # 배치마다 진행바 갱신 + 중단 요청 확인
            _bcount["n"] += 1
            j.update(train_frac=min(1.0, _bcount["n"] / total_batches))
            if j.get("cancel"):
                trainer.stop = True      # 정상 종료 경로(에폭 경계)
                raise _Cancelled         # 그 전에 지금 멈춘다

        # 에폭 진행은 콜백(on_fit_epoch_end) 대신 results.csv 를 읽어 만든다.
        # 이유: ultralytics 8.4.121 에서 이 콜백이 호출되지 않아 화면이 계속 Epoch 0 이었다
        # (배치 콜백은 정상). 같은 호출에서 name="model" 도 무시돼 run 폴더가 모델명으로 생겼다.
        # 버전이 또 바뀌어도 results.csv 는 항상 쓰이므로 파일을 진실로 삼는다.
        def _watch_csv(runs_dir, stop_evt):
            """학습 중 3초마다 results.csv 를 읽어 job(에폭·곡선·로그)을 갱신한다."""
            seen = 0
            while not stop_evt.wait(3):
                try:
                    rows = _csv_epochs(runs_dir)
                except Exception:   # noqa: BLE001 - 표시용이라 실패해도 학습은 계속
                    continue
                if len(rows) <= seen:
                    continue
                for r in rows[seen:]:
                    loss = None
                    if None not in (r["box"], r["cls"], r["dfl"]):
                        loss = round(r["box"] + r["cls"] + r["dfl"], 4)
                    j.update(epoch=r["epoch"], total_epochs=epochs, cur_loss=loss,
                             cur_map=r["map50"], cur_map5095=r["map5095"])
                    j.setdefault("curve", []).append(r)
                    # Recall·Precision·F1·mAP 는 화면·로그에 내보내지 않는다.
                    # 이 학습은 train 과 val 에 같은 폴더를 써서 자기가 외운 것을 다시 재는 값이라
                    # 성능처럼 읽히면 오해를 부른다(curve 에는 기록만 남긴다).
                    seg = [f"Epoch {r['epoch']}/{epochs}"]
                    if loss is not None:
                        seg.append(f"loss {loss:.3f}")
                    logln("  ".join(seg), "info")
                seen = len(rows)

        def _on_val_batch(_v):    # 검증 배치마다 중단 확인(검증은 1부품도 40초, 전체는 8분이다)
            if j.get("cancel"):
                raise _Cancelled

        model.add_callback("on_train_batch_end", _on_batch)
        model.add_callback("on_val_batch_end", _on_val_batch)
        runs_dir = model_dir / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        _stop = threading.Event()
        _watcher = threading.Thread(target=_watch_csv, args=(runs_dir, _stop), daemon=True)
        _watcher.start()
        try:
            # val=False: 검증셋이 학습셋과 같은 폴더라(위 data.yaml) 에폭마다 자기가 외운 것을
            # 다시 재는 값이 나온다. 그 한 번에 35,288장 8분이 들어 학습 시간이 1.3배가 됐다.
            # 실제 성능은 사람 GT 로만 잰다(mAP_Test.html). 마지막 에폭 한 번은 남는다 -
            # ultralytics 가 best.pt 를 고르는 근거로 쓰기 때문이다(trainer.py 의 final_epoch 조건).
            # 워커·캐시·mixup 은 이전 서비스 모델 학습(서버 260824_retrain3x)과 같은 값을 쓴다.
            # 워커는 기기에 따라 0 으로 내린다. 둘 다 실제로 겪은 고장이다.
            #   윈도우: spawn 이 pickle truncated 로 죽는다.
            #   Jetson(aarch64, 토르): CUDA 를 올린 프로세스가 워커를 포크하면 교착에 빠진다.
            #     1 에포크(48초)가 끝난 뒤 워커 14개가 do_sys_poll 로 멈춰 GPU 가 유휴로 놀았다.
            #     토르에서 정상 종료한 학습은 모두 workers=0 이던 때였다.
            import platform
            _dflt = 0 if (os.name == "nt" or platform.machine() in ("aarch64", "arm64"))                 else int(getattr(config, "TRAIN_WORKERS", 8))
            workers = int(os.environ.get("XR_TRAIN_WORKERS", _dflt))
            # 램 캐시도 기기를 본다. 토르에서 35,276장을 램에 올리는 동안 프로세스가 I/O 대기
            # (D 상태)로 통째로 멈춰 대시보드 API 가 20초 타임아웃으로 죽었다. 그때는 학습이 대시보드
            # 프로세스의 스레드라서 같이 멈췄다. 워커 0(Jetson 교착 회피)과 겹치면 적재를 전부 이 프로세스가 한다.
            _cdflt = ("none" if platform.machine() in ("aarch64", "arm64")
                      else getattr(config, "TRAIN_CACHE", "ram"))
            cache = os.environ.get("XR_TRAIN_CACHE", _cdflt)
            if str(cache).lower() in ("none", "false", "0", ""):
                cache = False
            mixup = float(os.environ.get("XR_MIXUP", getattr(config, "MIXUP", 0.2)))
            logln(f"학습 조건: batch {batch} · workers {workers} · cache {cache} · "
                  f"mixup {mixup} · degrees 15", "info")
            model.train(data=str(yml), epochs=epochs, imgsz=config.IMG_SIZE, batch=batch, device=0,
                        workers=workers, cache=cache, mixup=mixup, degrees=15.0,
                        project=str(runs_dir), name="model", exist_ok=True, verbose=False,
                        plots=False, val=False)
        except _Cancelled:
            pass                 # 아래 cancel 분기에서 정리한다
        finally:
            _stop.set()
            _watcher.join(timeout=5)
            try:   # 마지막 에폭이 감시 주기 사이에 끝났을 수 있어 한 번 더 읽는다
                _rows = _csv_epochs(runs_dir)
                if _rows and _rows[-1]["epoch"] > (j.get("epoch") or 0):
                    j.update(epoch=_rows[-1]["epoch"], total_epochs=epochs,
                             cur_map=_rows[-1]["map50"], cur_map5095=_rows[-1]["map5095"])
            except Exception:   # noqa: BLE001
                pass
        if j.get("cancel"):
            del model; gc.collect(); torch.cuda.empty_cache()
            raise _Cancelled          # 정리(세션 폴더 삭제)는 아래 except 한 곳에서만 한다
        w1 = Path(model.trainer.best)
        logln("학습 완료", "ok")
        onnx_src = None
        if j.get("cancel"):
            raise _Cancelled
        try:   # XR 배포용 ONNX 자동 변환(onnx 미설치 등 실패 시 건너뜀)
            onnx_src = Path(model.export(format="onnx", imgsz=config.IMG_SIZE))
        except Exception as e:
            logln(f"ONNX 변환 건너뜀 ({type(e).__name__})", "info")
        del model; gc.collect(); torch.cuda.empty_cache()

        # 3) test 영상 검출 평가 (정답 라벨 없어 mAP 아님 = 검출률+신뢰도+클래스분포+육안)
        eval_res = []
        # 학습한 부품 중 내부 평가 영상(data/bell412/<부품>/eval)이 있는 것만 검출률을 낸다. 없으면 건너뛴다.
        tests = [(cls, vp) for cls in sorted(per.keys()) for vp in eval_videos(cls)]
        if tests:
            j.update(stage="eval", eval_total=len(tests), eval_done=0, eval_frac=0.0)
            det = YOLO(str(w1))
            frames_of = lambda vp: autolabel._cached_frames(autolabel._frames_dir(vp))
            total_frames = sum(len(frames_of(vp)) for _, vp in tests) or 1
            done_frames = 0
            for part, vp_ts in tests:
                fs = frames_of(vp_ts)
                ts = vp_ts.stem                              # 결과 표기용 이름
                outd = sess / "pred" / part
                outd.mkdir(parents=True, exist_ok=True)
                hit, confs, cls_cnt = 0, [], {}
                for _fi, p in enumerate(fs):
                    if _fi % 10 == 0 and j.get("cancel"):
                        raise _Cancelled
                    im = _rd(p)
                    r = det.predict(source=im, conf=VAL_CONF, imgsz=config.IMG_SIZE, verbose=False)[0]
                    if len(r.boxes):
                        hit += 1
                        for b, c, cl in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                            r.boxes.cls.cpu().numpy()):
                            confs.append(float(c))
                            nm = names[int(cl)] if int(cl) < len(names) else str(int(cl))
                            cls_cnt[nm] = cls_cnt.get(nm, 0) + 1
                            x1, y1, x2, y2 = map(int, b)
                            _r, _bt, _ew = _ov_sizes(im.shape[1], im.shape[0])
                            cv2.rectangle(im, (x1, y1), (x2, y2), (0, 150, 255), _bt)
                            cv2.putText(im, f"{nm} {float(c):.2f}", (x1, max(y1 - 6, 16)),
                                        cv2.FONT_HERSHEY_SIMPLEX, max(0.6, im.shape[1] / 1600),
                                        (0, 150, 255), _ew + 1)
                    cv2.imwrite(str(outd / f"{p.stem}.jpg"), im)
                    done_frames += 1
                    if done_frames % 15 == 0:
                        j.update(eval_frac=done_frames / total_frames)
                top = sorted(cls_cnt.items(), key=lambda x: -x[1])[:3]
                eval_res.append({"src": ts, "frames": len(fs), "detected": hit,
                                 "rate": round(hit / len(fs), 3) if fs else 0.0,
                                 "mean_conf": round(float(np.mean(confs)), 3) if confs else 0.0,
                                 "top_classes": top,
                                 "samples": [_b64(_rd(p), w=300) for p in sorted(outd.glob("*.jpg"))[::max(1, len(fs) // 6)]][:6]})
                j.update(eval_done=len(eval_res), eval_frac=done_frames / total_frames)
            del det; gc.collect(); torch.cuda.empty_cache()

        # 모델 버전 = 이 run 폴더(results/<시각>). best.pt·onnx → model/, 기록·지표 → meta.json.
        now = datetime.now()
        model_id = runid                              # 버전 id = 시각 폴더명(results/<시각>)
        parts_list = sorted(per.keys())
        parts_short = ", ".join(parts_list[:3]) + (f" 외 {len(parts_list) - 3}개" if len(parts_list) > 3 else "")
        label = f"{now.strftime('%Y-%m-%d %H:%M')} · {len(per)}종 · {parts_short}"
        model_dir.mkdir(parents=True, exist_ok=True)
        reg_pt = model_dir / "best.pt"
        shutil.copy(w1, reg_pt)
        logln(f"모델 저장: {runid}/model/best.pt", "ok")
        reg_onnx = None
        if onnx_src and Path(onnx_src).exists():
            reg_onnx = model_dir / "model.onnx"
            shutil.copy(onnx_src, reg_onnx)
            logln("ONNX 변환 완료", "ok")
        try:   # YOLO 학습 runs 원본(대용량) 삭제 — best.pt 복사본만 유지
            shutil.rmtree(model_dir / "runs", ignore_errors=True)
        except Exception:
            pass
        eval_meta = [{k: r[k] for k in ("src", "frames", "detected", "rate", "mean_conf", "top_classes")} for r in eval_res]
        meta = {"run": True, "model_id": model_id, "label": label, "time": now.strftime("%Y-%m-%d %H:%M:%S"),
                "session": runid, "classes": parts_list, "n_classes": len(per), "per_class": per,
                "epochs": epochs,       # 학습 epoch 수. 없으면 mAP_Test '학습 상태'가 0 으로 뜬다
                "n_images": n_img, "learn_rate": learn_rate, "input_total": input_cnt, "miss": miss,
                "weights": str(reg_pt), "onnx": str(reg_onnx) if reg_onnx else None,
                "curve": j.get("curve", []), "log": j.get("log", []), "eval": eval_meta}
        (sess / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        _prune_runs(keep=10)                          # 오래된 run 정리(현재 서비스 버전은 보호)
        _db_sync_runs()                               # 학습 이력을 DB 에 반영
        logln("전체 완료", "ok")
        j.update(stage="done", running=False, session=runid, model_id=model_id, label=label,
                 weights=str(reg_pt), onnx=str(reg_onnx) if reg_onnx else None,
                 n_images=n_img, n_classes=len(per), per_class=per, eval=eval_res, miss=miss)
    except _Cancelled:                # 중단은 오류가 아니다(라벨 산입·복사·학습 어느 단계든)
        logln("학습을 중단했습니다.", "err")
        j.update(stage="cancelled", running=False)
        # 취소면 아무것도 남기지 않는다. 세션 폴더가 통째로 사라진다.
        # 중단분은 재개하지 않고 처음부터 다시 도는데, 합성 26,000장(7GB)이 그대로 쌓여 있었다.
        _sess = _runlog.get("sess")
        if _sess is not None:
            shutil.rmtree(_sess, ignore_errors=True)
            logger.info(f"[multiclass:{job_id}] 취소 정리: {_sess} 삭제")
    except Exception as e:
        logln(f"오류: {type(e).__name__}: {e}", "err")
        logger.exception(f"[multiclass:{job_id}] 학습 실패 (session={session})")
        j.update(stage="error", error=f"{type(e).__name__}: {e}", running=False)
        # 실패면 원인을 봐야 하니 train.log 만 남기고 데이터는 지운다.
        _sess = _runlog.get("sess")
        if _sess is not None:
            for sub in ("train", "model", "pred"):
                shutil.rmtree(_sess / sub, ignore_errors=True)
            logger.info(f"[multiclass:{job_id}] 실패 정리: {_sess} 에서 train.log 만 남김")
    finally:
        _BUSY["on"] = False
        gc.collect(); torch.cuda.empty_cache()

def _running_child():
    """다른 프로세스에서 학습이 도는지. 대시보드를 재시작해도 이 확인은 살아 있다.

    예전에는 _BUSY 가 메모리에만 있어서, 재시작 뒤 두 번째 학습이 그대로 시작돼
    같은 시각에 학습이 둘 돌았다(2026-09-02 08:29 / 08:48).
    """
    try:
        d = json.loads((JOBS_DIR / "running.json").read_text(encoding="utf-8"))
        # 번호가 살아 있는지만 보면 안 된다. 컨테이너를 다시 켜면 번호를 처음부터 매겨 남이 같은 번호를 쓴다
        return d if any(d["job"] in a for a in psutil.Process(int(d["pid"])).cmdline()) else None
    except (OSError, ValueError, KeyError, psutil.Error):
        return None


def _reap(jid, proc):
    """자식이 끝나면 잠금을 푼다. 마지막 상태를 못 남기고 죽었는지는 job_status 가 가린다."""
    rc = proc.wait()
    for f in (JOBS_DIR / "running.json", Path(str(_job_file(jid)) + ".cancel")):
        try:
            f.unlink()
        except OSError:
            pass
    _BUSY["on"] = False
    logger.info(f"[multiclass:{jid}] 학습 프로세스 종료(코드 {rc})")


def start_multiclass(session, epochs, only_classes=None, augment=False):
    live = _running_child()
    if live:
        return {"error": f"이미 실행 중입니다(job {live.get('job')})."}
    epochs = int(epochs or EPOCHS)
    only_classes = list(only_classes) if only_classes else None
    with _LOCK:
        if _BUSY["on"]:
            return {"error": "이미 실행 중입니다."}
        _BUSY["on"] = True
    try:
        return _spawn_multiclass(epochs, only_classes, augment)
    except Exception as e:   # noqa: BLE001 - 여기서 실패하면 잠금을 풀 _reap 이 없다
        _BUSY["on"] = False
        logger.exception("학습 시작 실패")
        return {"error": f"작업을 시작하지 못했습니다: {type(e).__name__}: {e}"}


def _spawn_multiclass(epochs, only_classes, augment):
    session = PERSIST                              # 단일 영속 세션(입력=부품폴더, 출력=results/<시각>)
    jid = uuid.uuid4().hex[:8]
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    spec = {"job": jid, "session": session, "epochs": epochs,
            "classes": only_classes,
            "augment": bool(augment), "job_file": str(_job_file(jid))}
    spec_f = JOBS_DIR / (jid + ".spec.json")
    spec_f.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    _job_file(jid).write_text(json.dumps(
        {"stage": "start", "running": True, "error": None, "log": [], "curve": []},
        ensure_ascii=False), encoding="utf-8")
    runner = Path(__file__).resolve().parent / "train_proc.py"
    # Ultralytics 는 시작 모델과 학습 전 점검용 모델(yolo26n.pt)을 작업 폴더에서 찾고, 없으면 거기에 내려받는다
    config.PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
    with open(JOBS_DIR / (jid + ".out"), "wb") as log_f:
        proc = subprocess.Popen([sys.executable, str(runner), str(spec_f)],
                                cwd=str(config.PRETRAINED_DIR), stdout=log_f, stderr=log_f)
    try:
        (JOBS_DIR / "running.json").write_text(
            json.dumps({"job": jid, "pid": proc.pid}), encoding="utf-8")
        _PROC[jid] = proc
        JOBS[jid] = {"stage": "start", "running": True, "error": None, "log": [], "curve": []}
        _ACTIVE.update(job=jid, kind="multiclass", session=session)
        threading.Thread(target=_reap, args=(jid, proc), daemon=True).start()
    except Exception:                              # 지켜볼 _reap 이 없는 자식을 남기지 않는다
        proc.kill()
        proc.wait()
        (JOBS_DIR / "running.json").unlink(missing_ok=True)
        raise
    logger.info(f"[multiclass:{jid}] 학습 프로세스 시작 pid={proc.pid}")
    return {"job": jid}

def cancel_multiclass(job=None):
    """학습 중단 요청. 배치 콜백이 이 표시를 보고 즉시 예외로 빠져나온다.

    화면을 새로 열거나 탭을 옮기면 프론트가 job id 를 잃는다. 그때도 멈춰야 하므로
    id 가 없거나 모르는 값이면 진행 중인 잡(_ACTIVE)을 대상으로 삼는다.
    """
    if not job or job not in JOBS:
        live = _running_child()
        job = (live or {}).get("job") or _ACTIVE.get("job")
    j = JOBS.get(job)
    if not job:
        return {"error": "진행 중인 학습이 없습니다."}
    # 자식 프로세스에 알리는 유일한 통로. 부모 메모리만 바꾸면 자식은 모른다.
    try:
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
        Path(str(_job_file(job)) + ".cancel").write_text("1", encoding="utf-8")
    except OSError:
        pass
    if isinstance(j, dict):
        j["cancel"] = True
    else:
        j = job_status(job)
    # 어느 단계에서 멈출 수 있는지 알려준다. 즉시 멈추는 단계와, 진행 중인 한 덩어리가
    # 끝나야 멈추는 단계가 다르다(데이터셋 스캔·램 캐싱·모델 저장은 중간에 못 끊는다).
    st = (j or {}).get("stage")
    when = {"build": "다음 파일 처리에서", "train": "다음 배치에서",
            "eval": "다음 프레임 묶음에서"}.get(st, "현재 단계가 끝나면")
    return {"ok": True, "job": job, "stage": st, "note": when + " 멈춥니다"}

# ==================== 3단계: 모델 평가·적용 (A/B 비교 → 서비스 적용/롤백) ====================
def weights_of(runid):
    """run 의 가중치 경로. meta.json 의 weights 문자열은 학습한 기계의 절대경로라
    다른 기계(Thor·컨테이너)에서 깨진다. 폴더 규약으로 직접 찾는 것이 유일하게 안전하다."""
    p = RESULTS / str(runid) / "model" / "best.pt"
    return p if p.exists() else None


SERVED_PTR = RESULTS / "_served.json"        # 현재 서비스 모델 포인터 {"run": "<시각>"}
_RUN_RE = re.compile(r"^\d{6}_\d{6}$")       # 학습 run 폴더명 = YYMMDD_HHMMSS
_ACTIVE = {"job": None, "kind": None, "session": None}   # 현재 진행 중인 학습/평가 잡(재진입 복구용)

def active_job():
    """지금 진행 중인 학습/평가 잡의 현재 상태. 페이지 재진입 시 이 잡에 다시 붙어 복구한다."""
    a = _ACTIVE
    if not a.get("job"):
        return {}
    j = job_status(a["job"])            # 자식이 쓴 파일이 최신이다
    if not j or not j.get("running"):
        return {}
    return {"job": a["job"], "kind": a["kind"], "session": a.get("session"), **j}

def _last_map50(curve):
    """학습 곡선에서 마지막 유효 mAP@0.5."""
    for e in reversed(curve or []):
        if e.get("map50") is not None:
            return round(float(e["map50"]), 3)
    return None

def _run_dirs():
    """results/ 아래 학습 run 폴더(최신순). meta.json 있는 시각(YYMMDD_HHMMSS) 폴더만."""
    if not RESULTS.exists():
        return []
    ds = [d for d in RESULTS.iterdir() if d.is_dir() and _RUN_RE.match(d.name) and (d / "meta.json").exists()]
    return sorted(ds, key=lambda d: d.name, reverse=True)

def _run_dir(runid):
    """밖에서 받은 run id 의 폴더. run 이 아니면 None.

    경로로 이어 붙이지 않고 실제 폴더 이름과 맞춰 본다. '..' 나 'autolabels' 는 물론,
    윈도우가 같은 폴더로 여는 '<run>.' 같은 변형으로 서비스 모델 보호를 비껴가는 것도 막힌다.
    이름이 규약(_RUN_RE) 밖이어도 meta.json 이 있으면 화면 목록에 나오므로 run 으로 본다."""
    for d in RESULTS.glob("*"):
        if d.name == str(runid) and d.is_dir() and (_RUN_RE.fullmatch(d.name) or (d / "meta.json").exists()):
            return d
    return None

def _run_meta(runid):
    mp = RESULTS / str(runid) / "meta.json"
    if not runid or not mp.exists():
        return None
    try:
        return json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        return None

def _latest_run():
    ds = _run_dirs()
    return ds[0].name if ds else None

def _served_runid():
    if SERVED_PTR.exists():
        try:
            return json.loads(SERVED_PTR.read_text(encoding="utf-8")).get("run")
        except Exception:
            return None
    return None

def _sync_served_files(runid):
    """현재 서비스 모델(run 의 best.pt·model.onnx)을 고정 경로로 복사한다.
    run 폴더(results/<시각>/model)는 버전 이력=소스로 유지하고, 외부 서빙·Thor TensorRT 는
    항상 같은 고정 경로(config.NEW_MODEL_PT=models/model.pt, NEW_MODEL_ONNX=models/model.onnx)를 쓴다.
    onnx 가 없으면(구 run) 고정 onnx 를 지워 pt 와 안 맞는 낡은 onnx 서빙을 막는다."""
    m = _run_meta(runid) or {}
    src_pt = weights_of(runid) or Path(m.get("weights", ""))
    if not src_pt.exists():
        return
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(src_pt, config.NEW_MODEL_PT)
    src_onnx = src_pt.parent / "model.onnx"
    if src_onnx.exists():
        shutil.copy(src_onnx, config.NEW_MODEL_ONNX)
    elif config.NEW_MODEL_ONNX.exists():
        try:
            config.NEW_MODEL_ONNX.unlink()
        except Exception:
            pass
    _deploy_to_yolo_server()   # 신규 모델 적용/롤백 시 YOLO 추론 서버로 자동 배포


def _deploy_to_yolo_server():
    """현재 고정 모델(models/model.pt·onnx)을 YOLO 추론 서버로 반영: 같은 파일시스템이면 복사 + 핫 리로드.

    복사와 리로드는 **서로 독립**이다. 예전에는 복사 실패 시 return 이라 리로드까지 못 갔다.
    토르는 컨테이너가 나뉘어 코드 마운트가 읽기 전용이고, 추론 서버는 공유 볼륨의
    /app/models/model.pt 를 직접 읽는다(SERVE_MODEL_FILE). 그래서 복사는 실패하는 게 정상인데
    그 실패가 리로드를 막아, 적용해도 추론 서버는 옛 모델을 계속 물고 있었다(2026-09-08 발견,
    9/5 하이픈 모델도 이 때문에 반영 안 됨). 리로드는 항상 시도한다."""
    dst = config.YOLO_SERVER_DIR
    if dst.exists():
        try:
            if config.NEW_MODEL_PT.exists():
                shutil.copy(config.NEW_MODEL_PT, dst / "model.pt")
            if config.NEW_MODEL_ONNX.exists():
                shutil.copy(config.NEW_MODEL_ONNX, dst / "model.onnx")
            elif (dst / "model.onnx").exists():
                (dst / "model.onnx").unlink()   # pt 와 안 맞는 낡은 onnx 제거
            logger.info(f"[deploy] YOLO 서버로 모델 배포: {dst}")
        except Exception as e:
            # 읽기 전용 마운트면 여기로 온다. 공유 볼륨을 직접 읽는 구성에선 복사가 필요 없다.
            logger.info(f"[deploy] YOLO 서버 파일 복사 생략({type(e).__name__}: {e})")
    try:   # 서버가 떠 있으면 핫 리로드. GPU 모델 로드 + 워밍업이 있어 5초로는 부족했다.
        import urllib.request
        urllib.request.urlopen(urllib.request.Request(config.YOLO_SERVER_URL + "/reload", method="POST"), timeout=60)
        logger.info("[deploy] YOLO 서버 모델 리로드 완료")
    except Exception as e:
        logger.warning(f"[deploy] YOLO 서버 리로드 실패({type(e).__name__}: {e}) "
                       "— 추론 서버가 옛 모델을 계속 쓸 수 있다. POST /reload 로 직접 리로드할 것")


def _set_served(runid):
    SERVED_PTR.write_text(json.dumps(
        {"run": runid, "applied": datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
        ensure_ascii=False, indent=2), encoding="utf-8")
    _sync_served_files(runid)   # 현재 모델을 고정 경로(models/model.pt·onnx)로 동기화
    _db_sync_runs()             # is_active(현재 서비스 모델)까지 DB 에 반영

def _pin_file(runid):
    return RESULTS / str(runid) / "pin.json"


def model_pin(runid, keep=None, alias=None):
    """모델 고정·별칭 설정. keep=True 면 자동 정리(최근 10개) 대상에서 빼 준다.

    왜 필요한가: 비교 기준이 되는 모델이 학습을 몇 번 더 하면 10개 밖으로 밀려 사라진다.
    서비스 중인 모델만 보호하고 있었는데, 서비스에 올리지 않은 기준 모델도 남겨야 한다.
    별칭은 "8월 기준", "톤매핑 실험" 처럼 사람이 알아볼 이름을 붙이는 칸이다.
    """
    runid = str(runid or "")
    if not _run_dir(runid) or not _run_meta(runid):
        return {"error": "없는 모델입니다: " + runid}
    f = _pin_file(runid)
    cur = {}
    if f.exists():
        try:
            cur = json.loads(f.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            cur = {}
    if keep is not None:
        cur["keep"] = bool(keep)
    if alias is not None:
        cur["alias"] = str(alias)[:60]        # 화면 한 줄에 들어가는 길이까지만
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(cur, ensure_ascii=False), encoding="utf-8")
    except OSError as e:
        return {"error": "저장 실패: %s" % e}
    logger.info(f"[pin] {runid} keep={cur.get('keep')} alias={cur.get('alias')!r}")
    return {"ok": True, "model_id": runid, **cur}


def _pin_of(runid):
    f = _pin_file(runid)
    if not f.exists():
        return {}
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {}


def _prune_runs(keep=10):
    """오래된 run 폴더 정리. 서비스 중인 run 과 고정(pin.json keep=true)한 run 은 보호."""
    served = _served_runid()
    for d in _run_dirs()[keep:]:
        if d.name == served:
            continue
        if _pin_of(d.name).get("keep"):
            logger.info(f"[prune] 고정된 run 보존: {d.name}")
            continue
        shutil.rmtree(d, ignore_errors=True)
        logger.info(f"[prune] 오래된 run 파기: {d.name}")

def served_model():
    """현재 서비스 중인 모델 = _served.json 이 가리키는 run. 없으면 None."""
    runid = _served_runid()
    m = _run_meta(runid) if runid else None
    w = weights_of(runid) if runid else None
    if m and w:
        cls = m.get("classes", [])
        return {"weights": str(w), "classes": cls, "n_classes": len(cls),
                "label": m.get("label", ""), "session": runid, "applied": runid, "model_id": runid,
                "time": m.get("time", ""), "map50": _last_map50(m.get("curve")),
                "gen_rate": m.get("gen_rate"), "newp_rate": m.get("newp_rate")}
    return None

def list_models():
    """run 버전 목록(최신순) — 버전 히스토리·선택형 롤백 UI 재료."""
    active_mid = _served_runid()
    out = []
    for d in _run_dirs():
        info = _run_meta(d.name) or {}
        mid = info.get("model_id") or d.name
        pin = _pin_of(d.name)
        out.append({"model_id": mid, "label": info.get("label", ""), "time": info.get("time", ""),
                    "alias": pin.get("alias", ""), "keep": bool(pin.get("keep")),
                    "classes": info.get("classes", []),
                    "n_classes": info.get("n_classes", len(info.get("classes", []))),
                    "n_images": info.get("n_images"), "map50": _last_map50(info.get("curve")),
                    "gen_rate": info.get("gen_rate"), "newp_rate": info.get("newp_rate"),
                    "has_pt": weights_of(mid) is not None,
                    "is_active": (active_mid is not None and active_mid == mid)})
    return {"models": out, "active": active_mid}

def apply_model(session=None):
    """학습 run 을 서비스로 지정(_served.json 포인터).

    session 은 run id(results/<시각>)여야 한다. 프론트가 평가 중인 run 을 명시해서 보낸다.
    유효한 run id 가 아니면 최신 run 으로 폴백하지만, 그 경우 평가 중에 끝난 다른 학습이
    올라갈 수 있어 경고를 남긴다."""
    runid = session if _run_dir(session) and _run_meta(session) else _latest_run()
    if session and runid != session:
        logger.warning(f"[apply] run id 가 아닌 값({session}) -> 최신 run({runid}) 으로 폴백")
    if not runid:
        return {"error": "학습된 모델이 없습니다."}
    m = _run_meta(runid) or {}
    _set_served(runid)
    return {"ok": True, "session": runid, "label": m.get("label", ""), "n_classes": m.get("n_classes", 0)}

def rollback_to(model_id):
    """선택형 롤백: 과거 run(model_id=<시각>)을 서비스로 지정."""
    m = _run_meta(model_id) if _run_dir(model_id) else None
    if not m:
        return {"error": "해당 버전이 없습니다."}
    _set_served(model_id)
    return {"ok": True, "model_id": model_id, "label": m.get("label", ""), "n_classes": m.get("n_classes", 0)}

def rollback():
    """신규 모델 폐기(서비스 모델 미변경). 프론트가 라벨 화면으로 복귀."""
    return {"ok": True}

def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None

def _run_compare(job_id, session, base_model_id=None):
    """신규 모델 vs 기존(서비스) 모델을 같은 테스트 영상에 돌려 '정답 클래스 검출률'(인식률) 비교.
    기존 부품(망각 여부)/신규 부품 성능을 분리 집계하고 적용·롤백을 권장한다."""
    j = JOBS[job_id]
    try:
        session = _latest_run()                    # 신규 모델 = 방금 학습한 최신 run(results/<시각>)
        logger.info(f"[compare:{job_id}] 시작 (session={session})")
        sys.path.insert(0, str(config.BASE_DIR / "scripts" / "experiments"))
        import build_multiclass as bm
        from ultralytics import YOLO
        meta = _run_meta(session)
        if not meta:
            raise RuntimeError("학습된 모델이 없습니다. 먼저 학습을 실행하세요.")
        new_w = str(weights_of(session) or meta.get("weights"))
        new_classes = list(meta.get("per_class", {}).keys())
        new_label = meta.get("label", session)
        if base_model_id:   # 타임라인에서 특정 과거 버전(run)을 기준으로 선택한 경우
            info = _run_meta(base_model_id)
            bw = str(weights_of(base_model_id) or (info or {}).get("weights", ""))
            base = ({"weights": bw, "classes": info.get("classes", []),
                     "label": info.get("label", "") or base_model_id, "session": base_model_id}
                    if info and Path(bw).exists() else served_model())
        else:
            base = served_model()
        base_classes = base["classes"] if base else []
        base_set = set(base_classes)
        base_label = (base.get("label") or base.get("session")) if base else "기존 모델 없음"

        # 클래스 → 비교에 쓸 영상. 내부 평가 영상(data/bell412/<부품>/eval)이 있으면 그것(미학습),
        # 없으면 그 부품 영상 아무거나(학습에 쓴 영상일 수 있음 = in-sample).
        vid_by_class = {}
        for vp in autolabel._videos():
            vid_by_class.setdefault(bm.stem_to_class(vp.stem + "_0"), vp)
        def _pick_video(c):
            ev = eval_videos(c)
            return ev[0] if ev else vid_by_class.get(c)

        # 테스트 대상: 신규 부품(전부) + 기존 부품 표본(최대 12)
        items = []   # (class, video_path, kind)
        for c in [x for x in new_classes if x not in base_set]:
            if _pick_video(c):
                items.append((c, _pick_video(c), "new"))
        for c in sorted(base_classes)[:12]:
            if _pick_video(c):
                items.append((c, _pick_video(c), "base"))
        if not items:
            raise RuntimeError("비교할 테스트 영상을 찾지 못했습니다.")

        total = len(items)
        j.update(stage="compare", compare_total=total, compare_done=0, compare_frac=0.0)
        new_model = YOLO(new_w)
        base_model = YOLO(base["weights"]) if base else None

        def _dets(model, img, cls):
            """검출 결과를 '사진에 굽지 않고' 좌표로 돌려준다(정답 여부 ok 포함).

            사진에 직접 그리지 않는 이유
              1) 화면에서 박스를 켜고 끌 수 있어야 한다(덜 학습된 모델은 한 프레임에
                 수백 개를 뱉어 사진이 박스로 덮인다).
              2) 기존/신규 두 모델이 같은 프레임을 쓰므로 사진은 한 장만 보내면 된다.
            신뢰도 높은 순으로 BOX_CAP 개만 보내고, 실제 검출 개수(n)는 따로 알려준다.
            """
            r = model.predict(source=img, conf=VAL_CONF, imgsz=640, verbose=False)[0]
            names = model.names
            out = []
            for b, cf, cl in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                 r.boxes.cls.cpu().numpy()):
                nm = names[int(cl)] if int(cl) in names else str(int(cl))
                x1, y1, x2, y2 = (int(v) for v in b)
                out.append({"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1,
                            "cls": nm, "conf": round(float(cf), 2), "ok": nm == cls})
            out.sort(key=lambda d: -d["conf"])
            return {"n": len(out), "box": out[:BOX_CAP]}

        def _rate(model, sub, cls):     # 프레임들 중 '정답 클래스'가 검출된 비율(인식률)
            names = model.names
            hit = 0
            for p in sub:
                r = model.predict(source=_rd(p), conf=VAL_CONF, imgsz=640, verbose=False)[0]
                if len(r.boxes) and any(
                        (names[int(cl)] if int(cl) in names else str(int(cl))) == cls
                        for cl in r.boxes.cls.cpu().numpy()):
                    hit += 1
            return round(hit / len(sub), 3) if sub else 0.0

        def _pick(seq, k):     # seq에서 k장을 균등 간격(양끝 포함)으로 고른다(부품 테이크 서브샘플)
            n = len(seq)
            if n == 0 or k <= 0:
                return []
            if k >= n:
                return list(seq)
            if k == 1:
                return [seq[0]]
            out, seen = [], set()
            for i in range(k):
                idx = round(i * (n - 1) / (k - 1))
                if idx not in seen:
                    seen.add(idx); out.append(seq[idx])
            return out

        # Before/After 샘플: 부품당 여러 프레임(신규 최대 5 / 기존 최대 3), 전체 상한 ~30장.
        # 부품 수가 많아 상한을 넘길 것 같으면 부품당 프레임 수를 비례 축소(부품당 최소 1).
        TOTAL_CAP = 30
        PART_CAP = {"new": 5, "base": 3}
        want = sum(PART_CAP[kd] for (_, _, kd) in items)
        scale = min(1.0, TOTAL_CAP / want) if want else 1.0

        rows, samples = [], []
        for k, (c, vp, kind) in enumerate(items, 1):
            fs = autolabel._cached_frames(autolabel._frames_dir(vp))
            sub = fs[::max(1, len(fs) // 15)][:15]
            new_r = _rate(new_model, sub, c)
            base_r = _rate(base_model, sub, c) if base_model else None
            # 화면의 '모델 결과 비교'를 없애면서 샘플 이미지 생성도 멈췄다. 정답이 없어 판단 근거가
            # 못 되는데 두 모델로 프레임을 다시 추론해 시간만 들었다. 판단은 인식률 하락 경고로 한다.
            # ponytail: 샘플이 다시 필요하면 이 자리에서 _dets·_pick 로 되살리면 된다.
            rows.append({"part": c, "kind": kind, "new_rate": new_r, "base_rate": base_r})
            j.update(compare_done=k, compare_frac=round(k / total, 3))

        del new_model, base_model
        gc.collect(); torch.cuda.empty_cache()

        base_rows = [r for r in rows if r["kind"] == "base"]
        new_rows = [r for r in rows if r["kind"] == "new"]
        gen_after = _mean([r["new_rate"] for r in base_rows])     # 기존 부품: 신규 모델
        gen_before = _mean([r["base_rate"] for r in base_rows])   # 기존 부품: 기존 모델
        newp_after = _mean([r["new_rate"] for r in new_rows])     # 신규 부품: 신규 모델
        newp_before = _mean([r["base_rate"] for r in new_rows])   # 신규 부품: 기존 모델(대개 ~0)
        gen_drop = round((gen_before - gen_after) * 100, 1) if (gen_before is not None and gen_after is not None) else 0.0

        # 판정 문구는 두 줄로 보낸다(한 줄로 길게 흐르면 읽기 어렵다).
        # 프론트가 .verdict-msg { white-space: pre-line } 으로 줄바꿈을 살려 그린다.
        if base_rows and gen_drop >= 10:
            reco = {"level": "rollback",
                    "msg": f"신규 부품은 인식하지만 기존 부품들의 인식률이 {gen_drop:.0f}%p 하락했습니다.\n"
                           "라벨링 마스크 영역을 좁게 재조정하여 다시 학습하는 것을 권장합니다."}
        elif (newp_after or 0) >= 0.7 and (not base_rows or gen_drop < 5):
            reco = {"level": "apply",
                    "msg": "새로운 부품이 성공적으로 학습되었으며,\n"
                           "기존 부품의 인식률도 안정적입니다."}
        else:
            reco = {"level": "review",
                    "msg": "신규 부품 인식률과 기존 부품 유지 여부가 애매합니다.\n"
                           "아래 샘플 이미지를 확인한 뒤 결정하세요."}

        if session:   # 신규 모델 run(results/<시각>)의 meta.json 에 인식률 스냅샷 저장(드롭다운 표시용)
            mjp = RESULTS / session / "meta.json"
            if mjp.exists():
                try:
                    minfo = json.loads(mjp.read_text(encoding="utf-8"))
                    minfo["gen_rate"], minfo["newp_rate"] = gen_after, newp_after
                    mjp.write_text(json.dumps(minfo, ensure_ascii=False, indent=2), encoding="utf-8")
                except Exception:
                    logger.exception("모델 인식률 스냅샷 저장 실패")

        j.update(stage="done", running=False, session=session,
                 new_label=new_label, base_label=base_label,
                 baseline={"session": base["session"] if base else None, "n_classes": len(base_classes)},
                 # n = 실제로 검사한 표본 종수, n_total = 기존 모델이 가진 전체 종수(표본만 재는 이유는 시간)
                 gen={"before": gen_before, "after": gen_after, "n": len(base_rows),
                      "n_total": len(base_classes)},
                 newp={"before": newp_before, "after": newp_after, "n": len(new_rows)},
                 rows=rows, samples=samples, recommend=reco)
    except Exception as e:
        logger.exception("백그라운드 작업 오류")
        j.update(stage="error", error=f"{type(e).__name__}: {e}", running=False)
    finally:
        _BUSY["on"] = False
        gc.collect(); torch.cuda.empty_cache()

def start_compare(session, base_model_id=None):
    if not session:
        return {"error": "세션이 없습니다."}
    return start_job(_run_compare, session, base_model_id or None,
                     active={"kind": "compare", "session": session}, stage="compare")

def delete_model(model_id):
    """버전(run=<시각>) 폴더 삭제. 현재 서비스 중인 run 은 삭제 금지."""
    if not model_id:
        return {"error": "model_id 없음"}
    if _served_runid() == str(model_id):
        return {"error": "현재 서비스 중인 모델은 삭제할 수 없습니다. 먼저 다른 버전으로 롤백하세요."}
    d = _run_dir(model_id)
    if not d:
        return {"error": "해당 버전이 없습니다."}
    shutil.rmtree(d, ignore_errors=True)
    _db_sync_runs()          # DB(train_runs)에서도 지운다. 목록(/api/sam2/models)은 DB 를 읽는다
    logger.info(f"[delete_model] run {model_id} 삭제")
    return {"ok": True, "model_id": model_id}

# ==================== 학습 데이터(생성 라벨) 검수·삭제 ====================
# 라벨은 부품별 영속 저장소(results/autolabels/<부품>)에 있고, 프론트에는 단일 세션(PERSIST)으로 노출.
# 프레임 파일명(<영상>_<프레임>)만으로 어느 부품 저장소인지 역추적한다(session 인자는 무시).

def labeled_parts():
    """autolabel 라벨이 하나라도 있는 부품(폴더=클래스) 집합 — 기존/신규 판정·검수 활성 판단용."""
    parts = set()
    for lbl_dir in autolabel.AUTOLABELS.glob("*/labels"):
        if any(lbl_dir.glob("*.txt")):
            parts.add(lbl_dir.parent.name)     # results/autolabels/<부품>/labels → <부품>
    return {"parts": sorted(parts)}

def list_part_frames(part, limit=400):
    """특정 부품(폴더=클래스)의 생성된 학습(라벨) 프레임 수집(검수용). part = 폴더명."""
    if not _is_name(part):
        return {"part": part, "count": 0, "frames": []}
    lbl_dir = autolabel.AUTOLABELS / part / "labels"
    out = []
    if lbl_dir.exists():
        for lp in sorted(lbl_dir.glob("*.txt")):
            out.append({"session": PERSIST, "name": lp.stem + ".jpg", "part": part})
            if len(out) >= limit:
                return {"part": part, "count": len(out), "frames": out, "truncated": True}
    return {"part": part, "count": len(out), "frames": out}

def train_frame_jpeg(session, name, w=360, part=None):
    """학습 프레임에 YOLO 라벨 bbox(초록)를 그려 JPEG 바이트로. 검수에서 어떤 라벨이 생성됐는지 확인용.
    ※ 썸네일로 축소한 뒤 박스를 그린다(고해상도에 그린 뒤 축소하면 선이 1px 미만으로 뭉개져 안 보임).
    part 지정 시 그 부품 저장소를 직접 사용(같은 이름 영상 모호성 제거), 없으면 파일명으로 역추적."""
    w = max(64, min(int(w or 360), 4096))   # 음수 w 로 cv2.resize 가 터지는 것 방지(frame_jpeg 와 동일)
    if not _is_name(name):
        return None
    if _is_name(part):
        store = _store_for_part(part)
    else:
        store = _store_for_frame(name)              # 파일명 → 그 부품 저장소(폴백)
    stem_name = Path(name).stem                     # <video>_<frame>
    video = _video_stem(stem_name)
    frame = stem_name[len(video) + 1:]
    ip = store["images"] / video / f"{frame}.jpg"   # 프레임 = images/<video>/<frame>.jpg (캐시 겸용)
    if not ip.exists():
        return None
    im = _rd(ip)
    boxes = []
    lp = store["labels"] / (stem_name + ".txt")
    if lp.exists():
        for line in lp.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) == 5:
                boxes.append(tuple(map(float, p[1:])))
    if w and im.shape[1] > w:                       # 먼저 축소
        im = cv2.resize(im, (w, int(im.shape[0] * w / im.shape[1])))
    h, wid = im.shape[:2]
    _r, _bt, _ew = _ov_sizes(wid, h)                # 축소된 표시 크기 기준(다른 화면과 같은 규칙)
    for cx, cy, bw, bh in boxes:
        cv2.rectangle(im, (int((cx - bw / 2) * wid), int((cy - bh / 2) * h)),
                      (int((cx + bw / 2) * wid), int((cy + bh / 2) * h)), (0, 180, 0), _bt)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else None

def delete_train_frame(session, name, part=None):
    """검수에서 잘못된 프레임(이미지+라벨+마스크) 삭제. part 지정 시 그 부품 저장소 직접, 없으면 파일명 역추적."""
    if not _is_name(name):
        return {"error": "잘못된 이름"}
    if _is_name(part):
        store = _store_for_part(part)
    else:
        store = _store_for_frame(name)
    stem_name = Path(name).stem
    for p in (store["boxs"] / name, store["labels"] / (stem_name + ".txt")):   # boxs·라벨 제거(프레임캐시는 보존)
        p.unlink(missing_ok=True)    # 라벨이 마지막이라 지우다 실패하면 목록에 그대로 남는다
    # 검수 목록과 라벨 수는 DB 에서 읽는다. 지울 파일이 없어도 맞춘다(DB 에만 남은 프레임도 다시 누르면 빠진다)
    if not _db_sync_part(f"{store['root'].name}/{_video_stem(name)}"):
        return {"error": "목록(DB)에 반영하지 못함"}
    return {"ok": True, "name": name}

# ==================== 영상 삭제(모달) — 원본·프레임·오토라벨 산출을 함께 정리 ====================
def delete_video(src):
    """영상 삭제: 원본 파일과 그 영상의 프레임·오토라벨 산출(<stem>_*)을 바로 지운다.
    src = 부품경로 키(bell412/<부품>/videos/<stem>) 또는 stem."""
    vp = autolabel.resolve_video(src)
    if not vp:
        return {"error": f"영상을 찾지 못함: {src}"}
    vp = vp.resolve()
    stem = vp.stem
    part_root = autolabel.part_root_of(vp)
    part = part_root.name

    # 1) 원본 영상 삭제
    autolabel.retire_name(stem)
    if vp.exists():
        vp.unlink()

    # 2) 프레임 이미지 삭제: autolabels/<부품>/images/<stem> (저장소는 한 곳뿐) — 재생성 가능
    removed_cache = 0
    d = autolabel.cache_dir_of(vp)
    if d.exists():
        removed_cache += len(list(d.glob("*.jpg")))
        shutil.rmtree(d, ignore_errors=True)
    shutil.rmtree(d.with_name(d.name + ".part"), ignore_errors=True)   # 자르다 만 것(autolabel._extract)

    # 3) 오토라벨 산출(이 영상분 <stem>_*)만 삭제 — 라벨·boxs. 다른 영상 라벨은 보존
    store = _store_for_part(part)
    removed_labels = _clear_video(store, stem)

    # 4) 참조샷(shots.json)에서 이 영상 항목 제거 — 안 지우면 같은 이름으로 재업로드할 때 옛 탭이 되살아난다
    if (store["root"] / "shots.json").exists():
        try:
            _shots_update(store, lambda data: data.pop(stem, None))
        except Exception:
            logger.exception("shots.json 정리 실패(무시)")

    autolabel._videos(force=True)   # 영상 목록 캐시 무효화(삭제 즉시 목록/폴더 반영)
    # 부품명만 넘기면 이름이 같은 다른 부품의 영상으로 풀릴 수 있어 영상 키로 넘긴다
    _db_sync_part(f"{part}/{stem}")  # DB 색인 정리(sync 가 사라진 영상·프레임 행을 prune 한다)
    logger.info(f"[delete_video] {part}/{stem} 삭제 (프레임 {removed_cache}장, 라벨 {removed_labels}건 정리)")
    return {"ok": True, "part": part, "stem": stem,
            "removed_cache_frames": removed_cache, "removed_label_files": removed_labels}
