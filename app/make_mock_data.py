"""Generate MOCK data for the dashboard (made-up cameras and counts – NOT the course data).
Run:  python app/make_mock_data.py   ->  "data/mock (kie only)/cameras.csv", "hourly_avg.csv"
The dashboard uses these only while the real files in data/processed/ don't exist yet.
"""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "mock (kie only)"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2026)

N = 100
ROADS = ["Sukhumvit", "Rama IV", "Phahon Yothin", "Ratchadaphisek", "Silom", "Sathorn", "Petchaburi",
         "Lat Phrao", "Rama IX", "Charoen Krung", "Vibhavadi", "Phetkasem", "Ratchawithi", "Sirindhorn"]
cams = pd.DataFrame({
    "camera": [f"M{i:03d}" for i in range(1, N + 1)],
    "name": [f"Mock {ROADS[i % len(ROADS)]} #{i // len(ROADS) + 1}" for i in range(N)],
    "lat": np.round(rng.uniform(13.69, 13.83, N), 5),
    "lon": np.round(rng.uniform(100.45, 100.64, N), 5),
})
cams.to_csv(OUT / "cameras.csv", index=False)

rows = []
for i, cam in enumerate(cams.camera):
    kind, size = i % 3, rng.gamma(3, 4)                  # morning-peak / evening-peak / all-day
    mix = rng.uniform([.15, 0, .05, 0], [.6, .08, .25, .3])
    for we in (False, True):
        for h in range(6, 22):
            shape = {0: np.exp(-((h - 8) ** 2) / 4), 1: np.exp(-((h - 17.5) ** 2) / 5), 2: 0.7}[kind]
            lvl = size * (0.35 + shape) * (0.75 if we else 1.0) * rng.uniform(.9, 1.1)
            rows.append(dict(camera=cam, is_weekend=we, hour=h, car=lvl, motorcycle=lvl * mix[0],
                             bus=lvl * mix[1], truck=lvl * mix[2], person=lvl * mix[3]))
h = pd.DataFrame(rows)
h["vehicles"] = h[["car", "motorcycle", "bus", "truck"]].sum(axis=1)
h.round(3).to_csv(OUT / "hourly_avg.csv", index=False)
print("mock data ->", OUT)
