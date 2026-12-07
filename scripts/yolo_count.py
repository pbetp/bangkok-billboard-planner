"""Step 1 (local GPU): count people/vehicles in every CCTV frame with YOLO.

    python scripts/yolo_count.py              # index only: count images, check timestamps
    python scripts/yolo_count.py --test 200   # 200 random images -> data/raw/frame_counts_test.csv + docs/qa/yolo_samples/
    python scripts/yolo_count.py --run        # all images -> data/raw/frame_counts.csv (resumes if stopped)

Same logic as notebooks/1_raw_yolo_count.ipynb (cells 8-10), plus two extra columns:
  n_pedestrian : persons who are not riding a motorcycle/bicycle
  dhash        : 256-bit difference hash, used by clean.py to find frozen cameras
"""
import argparse
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")  # Thai file names crash the Windows console otherwise

ROOT = Path(__file__).resolve().parent.parent
IMAGES_ROOT = ROOT / "data" / "raw" / "images"
OUT_CSV = ROOT / "data" / "raw" / "frame_counts.csv"
TEST_CSV = ROOT / "data" / "raw" / "frame_counts_test.csv"
SAMPLES_DIR = ROOT / "docs" / "qa" / "yolo_samples"
TS_RE = re.compile(r"(\d{8})_(\d{6})\.jpg$")  # ..._20260825_061012.jpg -> ("20260825", "061012")

MODEL = "yolo11l.pt"
CONF = 0.25
IMGSZ = 640
BATCH = 64
CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
RIDER_OVERLAP = 0.3

# README contract columns first, then our additions (n_pedestrian, dhash) at the end
COLUMNS = ["path", "camera", "file", "timestamp", "read_error", "brightness", "contrast", "sharpness",
           "ahash", "h", "w", "n_person", "n_bicycle", "n_car", "n_motorcycle", "n_bus", "n_truck",
           "mean_conf", "n_pedestrian", "dhash"]


def build_index(images_root):
    """Return a DataFrame with one row per .jpg and columns: path, camera, file, timestamp."""
    rows = []
    for p in sorted(Path(images_root).rglob("*.jpg")):
        m = TS_RE.search(p.name)
        rows.append({
            "path": p.relative_to(images_root).as_posix(),
            "camera": p.parent.name,
            "file": p.name,
            "timestamp": m.group(1) + m.group(2) if m else None,  # "20260825" + "061012"
        })
    index = pd.DataFrame(rows)
    index["timestamp"] = pd.to_datetime(index["timestamp"], format="%Y%m%d%H%M%S", errors="coerce")
    return index


def read_image(path):
    """cv2.imread() returns None for Thai paths on Windows, so read the bytes with numpy and decode them."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except OSError:
        return None


# ----------------------------------------------------------------------------- YOUR PART (2 functions)

def dhash(gray):
    """256-bit difference hash of a grayscale image, returned as a hex string.

    1. resize the image to 17 pixels wide x 16 pixels high
    2. in every row, compare each pixel with the pixel to its right: left > right -> 1, else 0
       (16 rows x 16 comparisons = 256 bits)
    3. turn the 256 bits into one hex string
    """
    small = cv2.resize(gray, (17, 16), interpolation=cv2.INTER_AREA)  # (width, height) -> shape (16, 17)
    bits = small[:, :-1] > small[:, 1:]                                # each pixel vs its right neighbour: 16x16 True/False
    bit_string = "".join("1" if b else "0" for b in bits.flatten())    # 256 characters of "0"/"1"
    return hex(int(bit_string, 2))                                     # binary text -> number -> hex text


def count_pedestrians(xyxy, cls):
    """Number of persons who are NOT riding a motorcycle or bicycle.

    xyxy : numpy array, shape (n, 4): one box per detection, as [x1, y1, x2, y2] (top-left, bottom-right)
    cls  : numpy array, shape (n,):   class id per detection (0 person, 1 bicycle, 3 motorcycle, ...)

    A person is a rider if  (area of person box ∩ any bicycle/motorcycle box) / (area of person box) >= RIDER_OVERLAP.
    Return: number of persons - number of riders.
    """
    persons = xyxy[cls == 0]
    bikes = xyxy[(cls == 1) | (cls == 3)]
    riders = 0
    for p in persons:
        area = (p[2] - p[0]) * (p[3] - p[1])                 # width x height (right - left, bottom - top)
        for b in bikes:
            w = min(p[2], b[2]) - max(p[0], b[0])            # overlap width  (<= 0 means no overlap)
            h = min(p[3], b[3]) - max(p[1], b[1])            # overlap height
            if w > 0 and h > 0 and w * h / area >= RIDER_OVERLAP:
                riders += 1
                break                                        # count each person at most once
    return len(persons) - riders

# -----------------------------------------------------------------------------


def quality(img):
    """Image-quality numbers (same as the notebook) + our 256-bit dhash."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(g, (8, 8), interpolation=cv2.INTER_AREA)
    ahash = "".join("1" if v else "0" for v in (small > small.mean()).flatten())
    return dict(brightness=float(g.mean()), contrast=float(g.std()),
                sharpness=float(cv2.Laplacian(g, cv2.CV_64F).var()),
                ahash=hex(int(ahash, 2)), dhash=dhash(g), h=img.shape[0], w=img.shape[1])


def detect(model, todo, out_csv, n_samples=0):
    """Run YOLO on every row of `todo` in batches; append the results to out_csv after each batch."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for start in range(0, len(todo), BATCH):
        chunk = todo.iloc[start:start + BATCH].to_dict("records")
        imgs = [read_image(IMAGES_ROOT / r["path"]) for r in chunk]
        ok = [i for i, im in enumerate(imgs) if im is not None]
        res = model.predict([imgs[i] for i in ok], imgsz=IMGSZ, conf=CONF, classes=list(CLASSES),
                            half=True, verbose=False) if ok else []
        det = dict(zip(ok, res))

        out = []
        for i, r in enumerate(chunk):
            if imgs[i] is None:
                out.append({**r, "read_error": True})
                continue
            boxes = det[i].boxes
            cls = boxes.cls.cpu().numpy().astype(int)
            xyxy = boxes.xyxy.cpu().numpy()
            row = {**r, "read_error": False, **quality(imgs[i])}
            for k, name in CLASSES.items():
                row[f"n_{name}"] = int((cls == k).sum())
            row["n_pedestrian"] = count_pedestrians(xyxy, cls)
            row["mean_conf"] = float(boxes.conf.mean()) if len(cls) else np.nan
            out.append(row)
            if start + i < n_samples:  # save a few images with boxes drawn, to check by eye
                name = f"{r['camera']}_{r['timestamp']:%Y%m%d_%H%M%S}.jpg"
                cv2.imencode(".jpg", det[i].plot())[1].tofile(str(SAMPLES_DIR / name))

        # fixed column order, so every appended batch lines up with the header
        pd.DataFrame(out).reindex(columns=COLUMNS).to_csv(
            out_csv, mode="a", header=not out_csv.exists(), index=False)
        n = start + len(chunk)
        if (start // BATCH) % 20 == 0 or n == len(todo):
            el = time.time() - t0
            print(f"{n}/{len(todo)}  {el / 60:.1f} min  ~{el / n * (len(todo) - n) / 60:.0f} min left", flush=True)
    return time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=int, metavar="N", help="run on N random images (separate output file)")
    ap.add_argument("--run", action="store_true", help="run on all images (resumable)")
    ap.add_argument("--samples", action="store_true",
                    help="one image per camera with boxes (Tue 25 Aug, closest to 10:00) -> data/samples/<camera>.jpg")
    args = ap.parse_args()

    index = build_index(IMAGES_ROOT)
    print("images:", len(index))
    print("cameras:", index["camera"].nunique())
    print(f"timestamps parsed: {index['timestamp'].notna().mean() * 100:.2f} %")
    if not (args.test or args.run or args.samples):
        sys.exit()

    from ultralytics import YOLO  # slow import, so only when we actually detect
    model = YOLO(MODEL)

    if args.samples:  # for the dashboard's "Sample camera image" panel
        fc = pd.read_csv(OUT_CSV, parse_dates=["timestamp"])
        fc = fc[(fc.timestamp.dt.date == pd.Timestamp("2026-08-25").date()) & (fc.contrast >= 12) & (fc.sharpness >= 100)]
        fc["dist"] = (fc.timestamp.dt.hour * 60 + fc.timestamp.dt.minute - 600).abs()  # minutes from 10:00
        out_dir = ROOT / "data" / "samples"
        out_dir.mkdir(parents=True, exist_ok=True)
        for r in fc.sort_values("dist").groupby("camera").head(1).itertuples():
            res = model.predict(read_image(IMAGES_ROOT / r.path), imgsz=IMGSZ, conf=CONF,
                                classes=list(CLASSES), half=True, verbose=False)[0]
            cv2.imencode(".jpg", res.plot())[1].tofile(str(out_dir / f"{r.camera}.jpg"))
        print("sample images:", len(list(out_dir.glob("*.jpg"))), "->", out_dir)
    elif args.test:
        TEST_CSV.unlink(missing_ok=True)  # a test always starts fresh
        todo = index.sample(args.test, random_state=0).reset_index(drop=True)
        secs = detect(model, todo, TEST_CSV, n_samples=6)
        print(f"\n{secs / len(todo) * 1000:.0f} ms per image -> full run ~{secs / len(todo) * len(index) / 60:.0f} min")
        print(f"results: {TEST_CSV}\nsample images with boxes: {SAMPLES_DIR}")
    else:
        done = set(pd.read_csv(OUT_CSV, usecols=["path"])["path"]) if OUT_CSV.exists() else set()
        todo = index[~index["path"].isin(done)].reset_index(drop=True)
        print(f"already done {len(done)} | to do {len(todo)}")
        detect(model, todo, OUT_CSV)
        print("finished:", OUT_CSV)
