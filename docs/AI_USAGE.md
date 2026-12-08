# Gen-AI usage

| Where | Tool | Why | What we checked ourselves |
|---|---|---|---|
| Project skeleton, starter scripts (notebook, cleaning, scraping, analysis, dashboard) | Claude | Save setup time so we could focus on analysis | Ran every script, reviewed thresholds and assumptions |
| YOLO counting on a local GPU (`scripts/yolo_count.py`) | Claude (Claude Code) | Port the Colab notebook to run locally; it found that `cv2.imread` cannot open Thai file paths on Windows | Wrote `dhash` and `count_pedestrians` ourselves (guided line by line, tested on hand-made boxes); looked at test images with boxes; checked the full run (61,319 rows, 0 read errors, sensible daily curve) |
| Cleaning (`scripts/clean.py`, `scripts/qa_images.py`) | Claude | Camera-name cleaning, frozen-camera rule on dhash, picture sheets for choosing thresholds | Chose the thresholds by looking at the picture sheets; found and explained 2 bugs in the original cleaning code |
| Scraping (`scripts/scrape.py`) | Claude | Save raw responses, replace the holiday API (no Thai data) with Wikipedia, check robots.txt and terms of condo sites | Checked 100 cameras in every file and that rain looks plausible; decided not to scrape sites whose terms forbid it |
| YOLO accuracy check (`scripts/manual_sample.py`, `scripts/yolo_accuracy.py`) | Claude | Random blind sample of frames and the comparison table | Counted 22 frames by hand without seeing YOLO's numbers |
| Person 3 analysis and handover | ChatGPT (Codex) | Check the CCTV data, add the coverage flag, align hourly rainfall and help draft the insights | Person 3 chose the `person` score, coverage thresholds and four findings. Codex tested the real and mock analysis runs, verified the CSVs and checked the dashboard pages. |
| … | … | … | … |
