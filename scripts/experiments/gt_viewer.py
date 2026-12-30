# -*- coding: utf-8 -*-
"""GT 사진에 정답·예측 박스를 겹쳐 브라우저에서 비교하는 뷰어.

화면은 같은 폴더의 gt_viewer.html 이 정본이다(직접 고친다). 여기서는 데이터만 갈아끼운다.

  python scripts/experiments/gt_viewer.py dump   실험·모델별 예측 -> scripts/gt_preds.js
  python scripts/experiments/gt_viewer.py share  외부 전달용 한 파일(gt_viewer.html 에 사진·데이터 내장)

  gt_viewer.html 을 열면 된다(file:// 로도 동작).
  사진은 복사하지 않고 data/bell412/<부품>/gt/images 원본을 그대로 참조한다.

새 실험이 생기면 아래 EXPS 에 한 줄 추가하고 dump 만 다시 돌린다(HTML 은 그대로).
preds.js 는 fetch 가 아니라 <script> 로 읽는다 -> file:// 로 열어도 동작한다.
"""
import json
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
GT_ROOT = BASE / "data" / "bell412"
CONF = 0.25              # 낮게 뽑아 두고 화면에서 슬라이더로 올린다

# 실험 = (클래스 수, 합성, 배경, 증강) 조합. base 는 {m} 에 모델명이 들어가는 가중치 경로.
EXPS = [
    {"id": "c36_syn_bg0", "label": "36클래스 · 합성 390 · 배경 없음",
     "classes": 36, "synth": 390, "bg": 0, "train": 8030,
     "base": "results/bench/260820_113527/{m}/weights/best.pt",
     "models": ["yolo11n", "yolo11s", "yolo11m", "yolo26s"]},
    {"id": "c36_syn_bg417", "label": "36클래스 · 합성 390 · 배경 417",
     "classes": 36, "synth": 390, "bg": 417, "train": 8447,
     "base": "results/bench/260820_191442_bg/{m}/weights/best.pt",
     "models": ["yolo11n", "yolo11s", "yolo11m", "yolo26s"]},
    {"id": "c36_bg417_aug", "label": "36클래스 · 배경 417 · 강한 증강",
     "classes": 36, "synth": 390, "bg": 417, "train": 8447,
     "base": "results/bench/260821_091951_aug/{m}/weights/best.pt",
     "models": ["yolo11n", "yolo11s", "yolo11m", "yolo26s"]},
    {"id": "c36_bg984", "label": "36클래스 · 합성 390 · 배경 984(격납고·조종실 포함)",
     "classes": 36, "synth": 390, "bg": 984, "train": 9014,
     "base": "results/bench/260821_093658_hangar/{m}/weights/best.pt",
     "models": ["yolo11n", "yolo11s", "yolo11m", "yolo26s"]},
    {"id": "c36_syn2121", "label": "36클래스 · 합성 2121(부품당 59) · 배경 417",
     "classes": 36, "synth": 2121, "bg": 417, "train": 10178,
     "base": "results/bench/260821_101947_synth2160/{m}/weights/best.pt",
     "models": ["yolo11n", "yolo11s", "yolo11m", "yolo26s"]},
    {"id": "c36_panel400", "label": "36클래스 · 합성 14127(부품당 392·판넬 가림) · 배경 984 · mixup+erasing",
     "classes": 36, "synth": 14127, "bg": 984, "train": 22751,
     "base": "results/bench/260821_panel400/{m}/weights/best.pt",
     "models": ["yolo11n", "yolo11s", "yolo11m", "yolo26n", "yolo26s", "yolo26m", "yolov8s", "yolov8m"]},
    {"id": "c36_3x", "label": "36클래스 · 합성 26820(실촬 비례 3배·판넬 가림) · 배경 567(사무실 제외)",
     "classes": 36, "synth": 26820, "bg": 567, "train": 36470,
     "base": "results/bench/260824_retrain3x/{m}/weights/best.pt",
     "models": ["yolo11m", "yolo11s", "yolo11n", "yolo26m", "yolo26s", "yolo26n", "yolov8m", "yolov8s"]},
    {"id": "c2_syn", "label": "2클래스 · 합성 462 · 배경 없음",
     "classes": 2, "synth": 462, "bg": 0, "train": 934,
     "base": "results/ablation_synth/gearbox_atest/20260810_093338/runs/model_{m}/weights/best.pt",
     "models": ["yolo11n", "yolo11s", "yolo11m", "yolo26n", "yolo26s", "yolo26m",
                "yolov8n", "yolov8s", "yolov8m"]},
    {"id": "c2_nosyn", "label": "2클래스 · 합성 없음 · 배경 없음",
     "classes": 2, "synth": 0, "bg": 0, "train": 472,
     "base": "results/ablation/gearbox_atest/20260806_205714/runs/model_{m}/weights/best.pt",
     "models": ["yolo11n", "yolo11s", "yolo11m", "yolo26n", "yolo26s", "yolo26m",
                "yolov8n", "yolov8s", "yolov8m"]},
]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    i = (x2 - x1) * (y2 - y1)
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)


def gt_images():
    """GT(사람이 그린 정답)가 있는 부품의 사진 목록. 라벨 없는 사진은 제외."""
    import cv2
    out = []
    for part in sorted(d.name for d in GT_ROOT.iterdir()
                       if not d.name.startswith("_")          # _사본·_negatives 같은 보조 폴더는 건너뛴다
                       and (d / "gt" / "images").is_dir() and (d / "gt" / "labels").is_dir()):
        for ip in sorted((GT_ROOT / part / "gt" / "images").glob("*.jpg")):
            lp = GT_ROOT / part / "gt" / "labels" / f"{ip.stem}.txt"
            if not lp.exists():
                continue
            h, w = cv2.imread(str(ip)).shape[:2]
            gts = []
            for ln in lp.read_text(encoding="utf-8").splitlines():
                f = ln.split()
                if len(f) != 5:
                    continue
                cx, cy, bw, bh = (float(v) for v in f[1:])
                gts.append([round((cx-bw/2)*w), round((cy-bh/2)*h),
                            round((cx+bw/2)*w), round((cy+bh/2)*h)])
            out.append({"part": part, "file": f"{part}__{ip.stem}.jpg",
                        "src": ip.relative_to(BASE).as_posix(),   # 원본 위치를 그대로 쓴다(복사 안 함)
                        "abs": str(ip), "w": w, "h": h, "gt": gts})
    return out


PREDS = BASE / "scripts" / "gt_preds.js"       # 예측 데이터(window.D). 화면이 <script> 로 읽는다
HTML_PATH = Path(__file__).resolve().with_name("gt_viewer.html")   # 화면 정본. share 가 읽기만 한다


def dump(dst: Path):
    """실험·모델별 예측 -> preds.js (window.D 에 넣는다)."""
    from ultralytics import YOLO
    images = gt_images()
    print("GT 이미지", len(images), flush=True)
    paths = [im["abs"] for im in images]
    data = {"images": [{k: v for k, v in im.items() if k != "abs"} for im in images], "exps": []}
    for e in EXPS:
        ent = {k: e[k] for k in ("id", "label", "classes", "synth", "bg", "train")}
        ent["models"] = {}
        for m in e["models"]:
            w = BASE / e["base"].format(m=m)
            if not w.exists():
                print("없음", w, flush=True)
                continue
            mod = YOLO(str(w))
            res = []
            for k in range(0, len(paths), 16):
                res += list(mod.predict(source=paths[k:k+16], conf=CONF, imgsz=640,
                                        device=0, verbose=False))
            per = {}
            for im, r in zip(images, res):
                bx = [[round(float(b[0])), round(float(b[1])), round(float(b[2])), round(float(b[3])),
                       round(float(cf), 2), mod.names[int(cl)]]
                      for b, cf, cl in zip(r.boxes.xyxy.cpu().numpy(),
                                           r.boxes.conf.cpu().numpy(),
                                           r.boxes.cls.cpu().numpy())]
                best = max([iou(b[:4], g) for b in bx if b[5] == im["part"] for g in im["gt"]] or [0.0])
                per[im["file"]] = {"p": bx, "iou": round(best, 3)}
            ent["models"][m] = per
            hit = sum(1 for v in per.values() if v["iou"] >= 0.5)
            print("{:16} {:9} IoU>=0.5 {}/{}".format(e["id"], m, hit, len(per)), flush=True)
            del mod
        data["exps"].append(ent)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("window.D = " + json.dumps(data, ensure_ascii=False) + ";\n", encoding="utf-8")
    print("저장", dst, f"{dst.stat().st_size/1024:.0f} KB")


def share(dst: Path, long_side: int = 1024, q: int = 80):
    """외부 전달용 한 파일 HTML. 사진을 data URI 로, 예측을 <script> 로 함께 박아 넣는다.
    이 파일만 있으면 어디서든 열린다(레포·사진·js 불필요). 대신 용량이 커진다."""
    import base64
    import cv2
    data = json.loads(re.sub(r"^window\.D = |;\s*$", "", PREDS.read_text(encoding="utf-8").strip()))
    for im in data["images"]:
        img = cv2.imread(str(BASE / im["src"]))
        r = long_side / max(img.shape[:2])
        if r < 1:
            img = cv2.resize(img, (round(img.shape[1]*r), round(img.shape[0]*r)))
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        im["src"] = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
    # 한 파일에는 예측 비교 화면만 담는다. 채점 기록 절(첫 h2)은 gt_viewer.html 에만 둔다
    html = re.sub(r'<h2 class="sec">gearbox GT.*?(?=<h2 class="sec">)', "",
                  HTML_PATH.read_text(encoding="utf-8"), count=1, flags=re.S).replace(
        '<script src="scripts/gt_preds.js"></script>',
        "<script>window.D = " + json.dumps(data, ensure_ascii=False) + ";</script>")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(html, encoding="utf-8")
    print(f"외부용 한 파일: {dst} ({dst.stat().st_size/1048576:.1f} MB · 사진 {len(data['images'])}장 내장)")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("dump", "share"):
        print(__doc__)
        raise SystemExit(1)
    if sys.argv[1] == "dump":
        dump(Path(sys.argv[2]) if len(sys.argv) > 2 else PREDS)
    else:
        share(Path(sys.argv[2]) if len(sys.argv) > 2 else BASE / "results" / "gt_viewer_공유.html")
