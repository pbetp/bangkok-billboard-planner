# YOLO accuracy check (manual counts)

How close are YOLO's counts (`data/raw/frame_counts.csv`, yolo11l, conf 0.25, imgsz 640) to a human's?

## Method
- `scripts/manual_sample.py` picked 40 usable frames at random: 20 daytime (09–17 h, no rain),
  10 dark (19–21 h) and 10 rainy (≥ 1 mm in that hour), at most one frame per camera, shuffled and renamed `01`–`40`.
- One person hand-counted 22 of them (12 day, 4 dark, 6 rain) without seeing YOLO's numbers.
- Rule: count every car, motorcycle, bus and truck visible anywhere in the frame. Vans count as cars and pickups
  as trucks; count the bike, not the rider; skip tuk-tuks. The line and shading drawn on the images come from a
  first idea (count only the near half) that we dropped.
- `scripts/yolo_accuracy.py` compares the hand counts with YOLO's whole-frame counts for the same frames and writes
  `data/processed/yolo_vs_manual.csv` (per image) and `data/processed/yolo_accuracy.csv` (summary).

## Results (YOLO total as % of the hand count)

| | car | motorcycle | bus | truck | all vehicles |
|---|---|---|---|---|---|
| all 22 images | **103%** (100 vs 97) | **28%** (17 vs 60) | 78% (7 vs 9) | 767% (23 vs 3) | 87% (147 vs 169) |
| day (12) | 103% | 32% | 100% | 550% | 86% |
| dark / rain (10) | 103% | 22% | 67% | 1200% | 88% |

## What it means for the analysis
- Cars: YOLO is about right (103%), by day and at night. Use the counts as they are.
- Motorcycles: YOLO finds only about 1 in 3.5 (28%; 32% by day, 22% in dark or rain). Motorcycles are small in
  352×288 frames and the rider hides the bike. If motorcycle exposure matters, multiply by about 3.5
  (the correction factor in `yolo_accuracy.csv`) and say that it is an estimate from 22 images.
- Trucks: YOLO over-counts (23 vs 3). It often labels vans, minibuses and some cars as "truck"
  (see `docs/qa/yolo_samples/`), so it is safer to use car + truck together as "4-wheel vehicles".
- Buses: the sample has too few (9) to say anything.
- A bigger input size does not help. At imgsz 960 and 1280, YOLO found fewer motorcycles (tested on 200 frames).

## Limitations
With 22 images and one counter, the percentages are rough (± tens of %). Far-away, tiny vehicles are hard
for a human to count too, so the hand counts are not perfect either.
