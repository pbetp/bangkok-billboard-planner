"""Step 5: compare YOLO with the hand counts in data/processed/manual_count.csv.

    python scripts/yolo_accuracy.py

Hand counts = every vehicle visible in the whole frame (the counting line drawn on the images was not used).
YOLO counts = data/raw/frame_counts.csv, i.e. exactly the numbers the analysis uses.
Writes data/processed/yolo_vs_manual.csv (per image) and data/processed/yolo_accuracy.csv (summary).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "data" / "processed"
KINDS = ["car", "motorcycle", "bus", "truck"]

if __name__ == "__main__":
    m = pd.read_csv(P / "manual_count.csv", encoding="utf-8-sig")
    m["condition"] = m.condition.str.strip().str.lower().str.rstrip("s")   # tolerate edits like "darks"
    m = m.dropna(subset=[f"manual_{k}" for k in KINDS])                    # only the images that were counted
    fc = pd.read_csv(ROOT / "data" / "raw" / "frame_counts.csv", usecols=["path"] + [f"n_{k}" for k in KINDS])
    m = m.merge(fc.rename(columns={f"n_{k}": f"yolo_{k}" for k in KINDS}), on="path", how="left")
    assert m[[f"yolo_{k}" for k in KINDS]].notna().all().all(), "some paths not found in frame_counts.csv"
    m.to_csv(P / "yolo_vs_manual.csv", index=False, encoding="utf-8-sig")

    groups = {"all": m, "day": m[m.condition == "day"], "dark / rain": m[m.condition != "day"]}
    rows = []
    for grp, g in groups.items():
        for k in KINDS + ["all vehicles"]:
            cols = KINDS if k == "all vehicles" else [k]
            man = g[[f"manual_{c}" for c in cols]].sum(axis=1)
            yo = g[[f"yolo_{c}" for c in cols]].sum(axis=1)
            rows.append({"group": grp, "class": k, "images": len(g), "manual": int(man.sum()), "yolo": int(yo.sum()),
                         "yolo_as_pct_of_manual": round(yo.sum() / man.sum() * 100) if man.sum() else np.nan,
                         "correction_factor": round(man.sum() / yo.sum(), 2) if yo.sum() else np.nan,
                         "bias_per_image": round((yo - man).mean(), 2),
                         "mae_per_image": round((yo - man).abs().mean(), 2)})
    acc = pd.DataFrame(rows)
    acc.to_csv(P / "yolo_accuracy.csv", index=False)
    print(f"{len(m)} hand-counted images ({m.condition.value_counts().to_dict()})\n")
    print(acc.to_string(index=False))
