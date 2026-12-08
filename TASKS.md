# Who does what and how to start

Deadline: **Thu 10 Dec 2026, before 23:59**. Team goal: finished by Thu 10, 18:00.

```
 Person 1           Person 2                Person 3               Person 4
 RAW DATA     →     CLEAN (+ SCRAPE)   →   ANALYSIS         →    DASHBOARD + VIDEO
 Colab YOLO         scripts/clean.py        scripts/analysis.py    app/dashboard.py
 frame_counts.csv   scripts/scrape.py       docs/insights.md       slides, video
```

The real data is complete. `data/raw/frame_counts.csv` is in the repo, so there is no fake data any more:
`git pull` and run `python main.py` to get the real results.

## First time (everyone, once)
```bash
git clone https://github.com/pbetp/bangkok-billboard-planner.git
cd bangkok-billboard-planner
python -m venv .venv
# Windows: .venv\Scripts\activate     Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py            # clean → scrape → analysis (real data)
python main.py dashboard  # open the dashboard in the browser
```

## Every time you work
```bash
git pull                          # 1) always get your teammates' work first
# 2) edit only your own files (see the table above) → no conflicts
python main.py <your step>        # 3) test run
git add .
git commit -m "clean: add frozen-feed rule"
git push                          # 4) upload
```
If the push fails because a teammate pushed first, run `git pull` and then `git push` again.

## Person 1: raw data (count vehicles in the images)
- [ ] Tonight: open `notebooks/1_raw_yolo_count.ipynb` in Colab, set Runtime to T4 GPU and choose Run all (about 1–2 h)
- [ ] Check the line "timestamps parsed … %". It should be close to 100%; if not, send a few example file names so it can be fixed
- [ ] Download `frame_counts.csv` and `cctv_info.csv` from Drive (`MyDrive/cctv_project/`), put them in `data/raw/` and push by **Mon 7, noon**
- [ ] Tue 8: accuracy check. Sample 40 images (20 daytime, 20 dark or rain) and have each teammate hand-count 10 into `data/processed/manual_count.csv` (`path, manual_car, manual_motorcycle, manual_bus, manual_truck`), then summarise how much YOLO under- or over-counts
- [ ] In the video: explain the dataset, how vehicles were counted, and the accuracy results

## Person 2: cleaning and web scraping
- [ ] Mon 7: run `python main.py clean` and read the quality report. Tune the thresholds for darkness, frozen frames and blur at the top of `scripts/clean.py` by looking at real images
- [ ] Outputs: `hourly.csv` (camera × date × hour) and `hourly_avg.csv` (averaged over all days, camera × weekday/weekend × hour)
- [ ] Run `python main.py scrape` for 4 datasets: rain (Open-Meteo), PM2.5 (Open-Meteo), places and BTS/MRT stations around each camera (OpenStreetMap), holidays (Wikipedia)
- [ ] Write `docs/sources.md`: source, URL, what was collected and how it relates to billboards
- [ ] Bonus: a 5th source collected with Playwright, such as real billboard prices
- [ ] In the video: explain each cleaning rule, the share of images removed, and the scraped sources

## Person 3: data analysis
- [ ] Mon 7: run `python main.py analysis` and understand every step in `scripts/analysis.py`
- [ ] Find a reference for people per vehicle (car, motorcycle, bus) to replace the assumed numbers in `OCCUPANCY`
- [ ] Results needed: ranking of site × hour, a ranking stability check (Tue–Thu against Fri/Mon), camera groups (KMeans), target audience by vehicle type, the effect of rain, and the 10 best billboard sites
- [ ] Tue 8 afternoon: run on the real data and write 4–5 insights in your own words in `docs/insights.md`
- [ ] In the video: the analysis method and the insights

## Person 4: dashboard, slides and video
- [ ] Mon 7–Tue 8: run `python main.py dashboard` and improve the look or add pages in `app/dashboard.py`
- [ ] Wed 9: deploy to share.streamlit.io (main file `app/dashboard.py`). The repo must be public, or Streamlit must be given access
- [ ] Wed 9: slides with a pipeline diagram, and a video script that gives everyone a part to present
- [ ] Thu 10: edit the video to at most **14:30 minutes** and upload it to YouTube as unlisted

## Everyone
- [ ] Hand-count vehicles in 10 images (Tue 8)
- [ ] Record your own part (Wed 9, evening)
- [ ] Note in `docs/AI_USAGE.md` where and why you used AI

## Submission day checklist (Thu 10)
- [ ] YouTube video at most 15 minutes, unlisted, and it opens in an incognito window
- [ ] Google Drive folder (Anyone with link → Viewer) with the source code (zip) and the slides as PDF
- [ ] Drive link submitted on MyCourseVille
- [ ] Discord #project-showroom post: group name, short description, video, dashboard and GitHub links
- [ ] Repo made public (if you post the GitHub link)
