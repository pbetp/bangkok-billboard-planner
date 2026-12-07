"""Person 2 – Cleaning + camera-hour table (+ average over all days).
Input : data/raw/frame_counts.csv (scripts/yolo_count.py), data/raw/cctv_info.csv (from the course Drive)
Output: data/processed/hourly.csv, hourly_avg.csv, cameras.csv, quality_report.csv, frames_clean.csv, coverage.csv
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")  # Thai names crash the Windows console otherwise

ROOT = Path(__file__).resolve().parents[1]
RAW, P = ROOT / "data" / "raw", ROOT / "data" / "processed"
P.mkdir(parents=True, exist_ok=True)

COUNT_COLS = ["n_car", "n_motorcycle", "n_bus", "n_truck", "n_person", "n_pedestrian"]

# Cleaning thresholds, chosen by looking at the picture sheets in docs/qa/ (python scripts/qa_images.py)
DARK_BRIGHTNESS = 15      # mean grey level below this = black / no signal. Darkest real frame is 29 (a lit night street)
FLAT_CONTRAST = 12        # blank frames (all white, contrast 0) and corrupted grey frames; normal grey roads start ~18
BLUR_SHARPNESS = 100      # fog / rain on the lens / glare; hazy-but-usable frames start ~130
FROZEN_RUN = 3            # same 256-bit dhash this many frames in a row = frozen feed
HOURS = range(6, 22)      # 06:00–21:59

JUNK = {"", "0", "nan", "connect bmacctv"}  # English names that carry no information
EN_FIXES = [(r"^\d+/\d+\s+", ""),                                   # Google Translate leftover "17/5000 "
            (r"^The front of the car is coming from (the )?", "From "),
            (r"^The car comes from ", "From "),
            (r"^from ", "From "),
            (r"\b(\w+) \1\b", r"\1"),                                # "Intersection Intersection"
            (r"\.$", "")]
# English place names that contradict the Thai name AND the coordinates (checked on a map)
PLACE_FIX = {1188: "Phutthamonthon Sai 2 Road crossing",           # EN said "Ratchathewi Intersection" (13 km away)
             572: "Borommaratchachonnani elevated road",           # EN said "Jor Por Ror Intersection"
             432: "Samyan Intersection",                           # EN said "Pathum Wan Intersection"
             619: "Henri Dunant Intersection"}                     # EN said "Pathum Wan Intersection"


def raw_file(name):
    """Use the real file if person 1 has delivered it, otherwise the fake one."""
    real, fake = RAW / f"{name}.csv", RAW / f"{name}_FAKE.csv"
    if real.exists():
        return real
    print(f"!! {real.name} not found – using FAKE data ({fake.name})")
    return fake


def tidy_en(s):
    s = re.sub(r"\s+", " ", str(s)).strip()
    for pattern, repl in EN_FIXES:
        s = re.sub(pattern, repl, s)
    return s.strip()


def tidy_th(s):
    return re.sub(r"^TF-[A-Z]+-\d+-", "", str(s)).strip()  # BMA prefix "TF-KS-01-"


def camera_name(r):
    """'<place> (<direction>)' in English; Thai where the English is junk; no direction if it only repeats the place."""
    place_en, dir_en = tidy_en(r.location_en), tidy_en(r.location_detail_en)
    if dir_en == place_en:          # detail only repeats the (maybe wrong) place name -> no direction info
        dir_en = ""
    place_en = PLACE_FIX.get(int(r.camera_id), place_en)
    place_th, dir_th = tidy_th(r.location), tidy_th(r.location_detail)
    place = place_th if place_en.lower() in JUNK else place_en
    if dir_en.lower() not in JUNK and dir_en != place_en:
        direction = dir_en
    elif dir_th != place_th:
        direction = dir_th
    else:
        direction = ""
    return pd.Series({"name": f"{place} ({direction})" if direction else place,
                      "name_th": f"{place_th} ({dir_th})" if dir_th != place_th else place_th,
                      "direction": direction})


def load_cameras():
    """cameras.csv: camera, name, lat, lon (+ name_th, direction). ip_address is never copied."""
    info = pd.read_csv(raw_file("cctv_info"), keep_default_na=False)
    if "location_en" not in info:  # fake data has a ready-made 'name' column
        return pd.DataFrame({"camera": info.camera_id.astype(str), "name": info["name"],
                             "lat": info.latitude, "lon": info.longitude})
    out = pd.concat([pd.DataFrame({"camera": info.camera_id.astype(str)}),
                     info.apply(camera_name, axis=1),
                     pd.DataFrame({"lat": info.latitude, "lon": info.longitude})], axis=1)
    dup = out.name.duplicated(keep=False)  # e.g. 411/412: same place, same text -> add the camera id
    out.loc[dup, "name"] = out.loc[dup, "name"] + " #" + out.loc[dup, "camera"]
    return out[["camera", "name", "lat", "lon", "name_th", "direction"]].drop_duplicates("camera")


def main():
    f = pd.read_csv(raw_file("frame_counts"), parse_dates=["timestamp"])
    f["camera"] = f.camera.astype(str)
    count_cols = [c for c in COUNT_COLS if c in f]  # fake data has no n_pedestrian
    n0 = len(f)
    f = f.sort_values(["camera", "timestamp"]).reset_index(drop=True)

    flags = pd.DataFrame(index=f.index)
    flags["read_error"] = f.read_error.fillna(False).astype(bool)
    flags["no_timestamp"] = f.timestamp.isna()
    flags["outside_hours"] = ~f.timestamp.dt.hour.isin(HOURS) & ~flags.no_timestamp
    flags["duplicate"] = f.duplicated(["camera", "timestamp"], keep="first") & ~flags.no_timestamp
    flags["dark"] = f.brightness < DARK_BRIGHTNESS
    flags["flat"] = f.contrast < FLAT_CONTRAST
    flags["blurry"] = f.sharpness < BLUR_SHARPNESS
    hash_col = "dhash" if "dhash" in f else "ahash"
    same = f[hash_col].eq(f.groupby("camera")[hash_col].shift())  # same picture as the previous frame?
    run_id = (~same).cumsum()                                     # new id every time the picture changes
    run_len = run_id.map(run_id.value_counts())                   # frames in a row that share this picture
    flags["frozen"] = same & (run_len >= FROZEN_RUN)              # every repeat (the 1st frame was a real capture)

    f["usable"] = ~flags.any(axis=1)
    only = flags & (flags.sum(axis=1) == 1).to_numpy()[:, None]   # frames removed by this rule and no other
    report = pd.DataFrame({"frames": flags.sum(), "only_this_rule": only.sum()})
    report.loc["removed (any rule)"] = [int((~f.usable).sum()), np.nan]
    report.loc["usable"] = [int(f.usable.sum()), np.nan]
    report["pct"] = (report.frames / n0 * 100).round(2)
    report.index.name = "rule"
    report.reset_index().to_csv(P / "quality_report.csv", index=False)
    print(report.to_string())

    # capture coverage: images per camera per day (shows the Thu 27 Aug outage)
    cov = f[~flags.no_timestamp].groupby(["camera", f.timestamp.dt.date]).size().unstack(fill_value=0)
    cov.to_csv(P / "coverage.csv")
    per_day = cov.sum()
    print("\nimages per day:\n" + per_day.to_string())
    ok = f[~flags.no_timestamp]
    gaps = ok.groupby(["camera", ok.timestamp.dt.date]).timestamp.diff().dt.total_seconds().div(60)
    print("capture gaps > 30 min (same day):", int((gaps > 30).sum()))

    c = f[f.usable].copy()
    # cap extreme counts per camera (detector glitches) at the 99.5th percentile
    for col in count_cols:
        cap = c.groupby("camera")[col].transform(lambda s: s.quantile(0.995))
        c[col] = np.minimum(c[col], cap)
    c["date"] = c.timestamp.dt.date
    c["hour"] = c.timestamp.dt.hour
    c["is_weekend"] = c.timestamp.dt.day_of_week >= 5
    c.to_csv(P / "frames_clean.csv", index=False)

    aggs = dict(n_frames=("path", "size"), car=("n_car", "mean"), motorcycle=("n_motorcycle", "mean"),
                bus=("n_bus", "mean"), truck=("n_truck", "mean"), person=("n_person", "mean"),
                brightness=("brightness", "mean"))
    if "n_pedestrian" in c:
        aggs["pedestrian"] = ("n_pedestrian", "mean")
    hourly = c.groupby(["camera", "date", "hour", "is_weekend"]).agg(**aggs).reset_index()
    hourly["vehicles"] = hourly[["car", "motorcycle", "bus", "truck"]].sum(axis=1)
    cols = ["camera", "date", "hour", "is_weekend", "n_frames", "car", "motorcycle", "bus", "truck",
            "person", "vehicles", "brightness"] + (["pedestrian"] if "pedestrian" in hourly else [])
    hourly[cols].round(3).to_csv(P / "hourly.csv", index=False)

    # average over all days -> one row per camera x (weekday/weekend) x hour
    avg_cols = ["car", "motorcycle", "bus", "truck", "person", "vehicles"] + \
               (["pedestrian"] if "pedestrian" in hourly else [])
    avg = hourly.groupby(["camera", "is_weekend", "hour"])[avg_cols].mean().reset_index()
    avg.round(3).to_csv(P / "hourly_avg.csv", index=False)
    load_cameras().to_csv(P / "cameras.csv", index=False)
    print(f"\n{n0} frames -> {len(c)} usable -> {len(hourly)} camera-hours")


if __name__ == "__main__":
    main()
