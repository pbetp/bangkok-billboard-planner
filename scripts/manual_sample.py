"""Step 5 (YOLO accuracy check): pick 40 usable frames for counting by hand.

    python scripts/manual_sample.py            # pick the 40 frames + write the counting sheet
    python scripts/manual_sample.py --redraw   # only redraw the images of the existing sheet

Images get a yellow line + shading (first idea: count only the near half). In the end the whole frame was
counted by hand (see docs/yolo_accuracy.md), so scripts/yolo_accuracy.py compares whole-frame counts.

20 day (09:00-16:59, no rain) + 10 dark (19:00-21:59) + 10 rainy (daytime, rain >= 1 mm in that hour),
at most one frame per camera. Writes:
  docs/qa/manual_sample/01.jpg ... 40.jpg   (random order, enlarged 2x for easier counting)
  data/processed/manual_count.csv           (fill in the manual_* columns; YOLO numbers are NOT shown on purpose)
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "qa" / "manual_sample"
SHEET = ROOT / "data" / "processed" / "manual_count.csv"
ZONE_Y = 0.5  # counting line, as a fraction of the image height (0 = top, 1 = bottom)


def save_images(sheet):
    """Save each frame enlarged 2x with the yellow counting line drawn across it."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for r in sheet.itertuples():
        img = cv2.imdecode(np.fromfile(str(ROOT / "data" / "raw" / "images" / r.path), np.uint8), cv2.IMREAD_COLOR)
        big = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        y = int(big.shape[0] * ZONE_Y)
        big[:y] = (big[:y] * 0.35).astype(np.uint8)  # shade the part above the line: only the bright zone counts
        cv2.line(big, (0, y), (big.shape[1], y), (0, 255, 255), 2)
        cv2.putText(big, "count below", (6, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imencode(".jpg", big, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(OUT_DIR / r.image))


if __name__ == "__main__":
    if "--redraw" in sys.argv:
        save_images(pd.read_csv(SHEET, encoding="utf-8-sig"))
        print(f"redrawn -> {OUT_DIR}")
        sys.exit()
    if SHEET.exists():
        sys.exit(f"{SHEET} already exists - delete it first if you really want a new sample (your counts are in it!)")
    f = pd.read_csv(ROOT / "data" / "processed" / "frames_clean.csv", parse_dates=["timestamp"])
    w = pd.read_csv(ROOT / "data" / "external" / "weather_hourly.csv", parse_dates=["time"])
    f["time"] = f.timestamp.dt.floor("h")
    f = f.merge(w[["camera", "time", "rain_mm"]], on=["camera", "time"], how="left")

    rng = np.random.default_rng(42)
    groups = {"day": (f.hour.between(9, 16) & (f.rain_mm == 0), 20),
              "dark": (f.hour >= 19, 10),
              "rain": (f.hour.between(7, 17) & (f.rain_mm >= 1), 10)}
    picks, used = [], set()
    for cond, (mask, n) in groups.items():
        pool = f[mask & ~f.camera.isin(used)].sample(frac=1, random_state=int(rng.integers(1e9)))
        pool = pool.groupby("camera").head(1).head(n)          # one frame per camera, for variety
        used |= set(pool.camera)
        picks.append(pool.assign(condition=cond))
    s = pd.concat(picks).sample(frac=1, random_state=7).reset_index(drop=True)  # shuffle: blind counting
    s["image"] = [f"{i + 1:02d}.jpg" for i in range(len(s))]

    save_images(s)
    sheet =s[["image", "path"]].assign(manual_car="", manual_motorcycle="", manual_bus="", manual_truck="",
                                        condition=s.condition)
    sheet[["path", "manual_car", "manual_motorcycle", "manual_bus", "manual_truck", "image", "condition"]] \
        .to_csv(SHEET, index=False, encoding="utf-8-sig")  # utf-8-sig so Excel shows the Thai paths correctly
    print(s.condition.value_counts().to_string(), f"\n-> {OUT_DIR}\n-> {SHEET}")
