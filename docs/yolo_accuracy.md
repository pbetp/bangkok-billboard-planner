# YOLO accuracy check (manual counts)

**Question:** how close are YOLO's counts (`data/raw/frame_counts.csv`, yolo11l, conf 0.25, imgsz 640) to a human?

## Method
- 40 usable frames picked at random by `scripts/manual_sample.py`: 20 daytime (09–17 h, no rain),
  10 dark (19–21 h), 10 rainy (≥ 1 mm in that hour), at most one frame per camera, shuffled and renamed `01`–`40`.
- **22 of them were counted by hand** (12 day, 4 dark, 6 rain), by one person, **without seeing YOLO's numbers**.
- Rule: every car / motorcycle / bus / truck visible **anywhere in the frame** (vans = car, pickups = truck,
  count the bike not the rider, skip tuk-tuks). The line and shading drawn on the images were a first idea
  (count only the near half) and were **not** used in the end.
- Compared with YOLO's whole-frame counts for the same frames: `scripts/yolo_accuracy.py`
  → `data/processed/yolo_vs_manual.csv` (per image), `data/processed/yolo_accuracy.csv` (summary).

## Results (YOLO total as % of the hand count)

| | car | motorcycle | bus | truck | all vehicles |
|---|---|---|---|---|---|
| all 22 images | **103%** (100 vs 97) | **28%** (17 vs 60) | 78% (7 vs 9) | 767% (23 vs 3) | 87% (147 vs 169) |
| day (12) | 103% | 32% | 100% | 550% | 86% |
| dark / rain (10) | 103% | 22% | 67% | 1200% | 88% |

## What it means for the analysis
- **Cars: YOLO is about right** (103%), day and night. Use as is.
- **Motorcycles: YOLO finds only about 1 in 3.5** (28%; 32% by day, 22% in dark/rain). They are small in
  352×288 frames and the rider hides the bike. If motorcycle exposure matters, multiply by about **3.5**
  (correction factor in `yolo_accuracy.csv`), and say that it is an estimate from 22 images.
- **Trucks: YOLO over-counts** (23 vs 3): it often labels vans, minibuses and some cars as "truck"
  (visible in `docs/qa/yolo_samples/`). Safer to use **car + truck together** as "4-wheel vehicles".
- **Buses: too few in the sample** (9) to say anything.
- Bigger input size does not help: at imgsz 960/1280 YOLO found *fewer* motorcycles (tested on 200 frames).

## Limitations
22 images and one counter, so the percentages are rough (± tens of %). Far-away, tiny vehicles are hard
for a human too, so the hand counts are not perfect either.
