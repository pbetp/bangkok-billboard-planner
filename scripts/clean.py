"""Person 2 – Cleaning + camera-hour table (+ average over all days).
Input : data/raw/frame_counts.csv (from notebooks/step1), data/raw/cctv_info.csv (from the course Drive)
Output: data/processed/hourly.csv, hourly_avg.csv, cameras.csv, quality_report.csv, frames_clean.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, P = ROOT / "data" / "raw", ROOT / "data" / "processed"
P.mkdir(parents=True, exist_ok=True)

COUNT_COLS = ["n_car", "n_motorcycle", "n_bus", "n_truck", "n_person"]

# Cleaning thresholds – tune after looking at sample images, then explain each one in the video
DARK_BRIGHTNESS = 15      # mean grey level below this = black / no signal
FLAT_CONTRAST = 6         # almost no texture = grey or blank frame
BLUR_SHARPNESS = 15       # Laplacian variance below this = very blurry
FROZEN_RUN = 3            # same image hash this many frames in a row = frozen feed
HOURS = range(6, 22)      # 06:00–21:59


def raw_file(name):
    """Use the real file if person 1 has delivered it, otherwise the fake one."""
    real, fake = RAW / f"{name}.csv", RAW / f"{name}_FAKE.csv"
    if real.exists():
        return real
    print(f"!! {real.name} not found – using FAKE data ({fake.name})")
    return fake


def load_cameras(frames: pd.DataFrame) -> pd.DataFrame:
    info = pd.read_csv(raw_file("cctv_info"))
    cols = {c.lower(): c for c in info.columns}
    lat = next((cols[c] for c in cols if c in ("lat", "latitude", "y")), None)
    lon = next((cols[c] for c in cols if c in ("lon", "lng", "long", "longitude", "x")), None)
    # the id column is the one whose values match the camera folder names best
    cams = set(frames.camera.astype(str))
    id_col = max(info.columns, key=lambda c: info[c].astype(str).isin(cams).mean())
    match = info[id_col].astype(str).isin(cams).mean()
    print(f"cctv_info: id='{id_col}' lat='{lat}' lon='{lon}' match={match:.0%}")
    if match < 0.9:
        print("!! camera ids in cctv_info.csv do not match image folders well – check and fix the mapping")
    th = info[cols["location"]].astype(str) if "location" in cols else info[id_col].astype(str)
    en = info[cols["location_en"]].astype(str) if "location_en" in cols else th
    name = en.where(~en.str.contains("connect BMAcctv|nan", case=False), th)  # some English names are junk
    out = pd.DataFrame({"camera": info[id_col].astype(str), "name": name, "name_th": th,
                        "lat": info[lat] if lat else np.nan, "lon": info[lon] if lon else np.nan})
    return out.drop_duplicates("camera")


def main():
    f = pd.read_csv(raw_file("frame_counts"), parse_dates=["timestamp"])
    f["camera"] = f.camera.astype(str)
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
    same = f.ahash.eq(f.groupby("camera").ahash.shift())
    run = same.groupby((~same).cumsum()).cumsum()  # length of current run of identical hashes
    flags["frozen"] = run >= (FROZEN_RUN - 1)

    f["usable"] = ~flags.any(axis=1)
    report = flags.sum().rename("frames").to_frame()
    report.loc["usable"] = f.usable.sum()
    report["pct"] = (report.frames / n0 * 100).round(2)
    report.to_csv(P / "quality_report.csv")
    print(report)

    # capture gaps > 30 min (reported only)
    ok = f[~flags.no_timestamp]
    gaps = ok.groupby(["camera", ok.timestamp.dt.date]).timestamp.diff().dt.total_seconds().div(60)
    print("capture gaps > 30 min (same day):", int((gaps > 30).sum()))

    c = f[f.usable].copy()
    # cap extreme counts per camera (detector glitches) at the 99.5th percentile
    for col in COUNT_COLS:
        cap = c.groupby("camera")[col].transform(lambda s: s.quantile(0.995))
        c[col] = np.minimum(c[col], cap)
    c["date"] = c.timestamp.dt.date
    c["hour"] = c.timestamp.dt.hour
    c["is_weekend"] = c.timestamp.dt.dayofweek >= 5
    c.to_csv(P / "frames_clean.csv", index=False)

    hourly = (c.groupby(["camera", "date", "hour", "is_weekend"])
               .agg(n_frames=("path", "size"), car=("n_car", "mean"), motorcycle=("n_motorcycle", "mean"),
                    bus=("n_bus", "mean"), truck=("n_truck", "mean"), person=("n_person", "mean"),
                    brightness=("brightness", "mean"))
               .reset_index())
    hourly["vehicles"] = hourly[["car", "motorcycle", "bus", "truck"]].sum(axis=1)
    hourly.round(3).to_csv(P / "hourly.csv", index=False)

    # average over all days -> one row per camera x (weekday/weekend) x hour
    avg = (hourly.groupby(["camera", "is_weekend", "hour"])
                 [["car", "motorcycle", "bus", "truck", "person", "vehicles"]].mean().reset_index())
    avg.round(3).to_csv(P / "hourly_avg.csv", index=False)
    load_cameras(f).to_csv(P / "cameras.csv", index=False)
    print(f"{n0} frames -> {len(c)} usable -> {len(hourly)} camera-hours")


if __name__ == "__main__":
    main()
