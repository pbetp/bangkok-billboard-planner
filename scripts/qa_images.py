"""Picture sheets for tuning the cleaning thresholds (and for the video).

    python scripts/qa_images.py

Reads data/raw/frame_counts.csv + data/raw/images/, writes docs/qa/*.jpg:
each sheet = 12 frames (4 x 3) with the metric value printed on each frame.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "data" / "raw" / "images"
QA = ROOT / "docs" / "qa"
W, H = 352, 288


def read(path):
    data = np.fromfile(str(IMAGES / path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return cv2.resize(img, (W, H)) if img is not None else np.zeros((H, W, 3), np.uint8)


def sheet(rows, label, out_name, title):
    """rows: DataFrame with 'path'; label(row) -> text printed on the frame."""
    tiles = []
    for r in rows.head(12).itertuples():
        img = read(r.path)
        cv2.rectangle(img, (0, 0), (W, 22), (0, 0, 0), -1)
        cv2.putText(img, label(r), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    tiles += [np.zeros((H, W, 3), np.uint8)] * (12 - len(tiles))
    grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 12, 4)])
    head = np.zeros((34, grid.shape[1], 3), np.uint8)
    cv2.putText(head, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imencode(".jpg", np.vstack([head, grid]), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(QA / out_name))
    print("wrote", QA / out_name)


def runs(d, col):
    """For each frame: is it a repeat of the previous frame's hash, and how long is its run of identical hashes."""
    same = d[col].eq(d.groupby("camera")[col].shift())
    grp = (~same).cumsum()
    return same, grp.map(grp.value_counts())


if __name__ == "__main__":
    QA.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ROOT / "data" / "raw" / "frame_counts.csv", parse_dates=["timestamp"])
    d = d.sort_values(["camera", "timestamp"]).reset_index(drop=True)
    tag = lambda r: f"cam {r.camera} {r.timestamp:%a %H:%M}"
    blank = d.contrast == 0

    sheet(d[blank].sample(12, random_state=0), lambda r: f"{tag(r)}  contrast 0",
          "1_blank_frames.jpg", f"Blank frames (contrast = 0): {blank.sum()} frames")
    for col in ["brightness", "contrast", "sharpness"]:
        low = d[~blank].sort_values(col)
        # 12 frames spread over the lowest 2% (not only the 12 very lowest), to see where "bad" starts
        pick = low.iloc[np.linspace(0, int(len(low) * 0.02), 12).astype(int)]
        sheet(pick, lambda r, c=col: f"{tag(r)}  {c[:5]} {getattr(r, c):.0f}",
              f"2_low_{col}.jpg", f"Lowest {col} (non-blank), spread over the lowest 2%")

    ds, dl = runs(d, "dhash")
    ah, al = runs(d, "ahash")
    frozen_d = ds & (dl >= 3) & ~blank
    only_a = ah & (al >= 3) & ~(ds & (dl >= 3)) & ~blank
    sheet(d[frozen_d].sample(min(12, frozen_d.sum()), random_state=0),
          lambda r: f"{tag(r)}  dhash repeat", "3_frozen_dhash.jpg",
          f"Frozen by dhash (same 256-bit hash >= 3 frames in a row): {frozen_d.sum()} non-blank frames")
    sheet(d[only_a].sample(min(12, only_a.sum()), random_state=0),
          lambda r: f"{tag(r)}  ahash only", "4_frozen_ahash_only.jpg",
          f"'Frozen' by the old 8x8 ahash but NOT by dhash: {only_a.sum()} frames")
