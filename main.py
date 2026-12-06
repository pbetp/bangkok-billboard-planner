"""Run the whole pipeline, or one step.

    python main.py            # all steps: clean -> scrape -> analysis  (then open the dashboard)
    python main.py fake       # make fake raw data (use until person 1 delivers frame_counts.csv)
    python main.py clean      # person 2: data/raw -> data/processed/hourly.csv, hourly_avg.csv
    python main.py scrape     # person 2: data/external/*.csv (needs internet)
    python main.py analysis   # person 3: scores, ranking, clusters, planner, docs/insights.md
    python main.py dashboard  # person 4: streamlit run app/dashboard.py

Step 1 (raw data) runs on Google Colab: notebooks/1_raw_yolo_count.ipynb
"""
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = {
    "fake": "scripts/fake_data.py",
    "clean": "scripts/clean.py",
    "scrape": "scripts/scrape.py",
    "analysis": "scripts/analysis.py",
}


def run(step):
    print(f"\n===== {step} =====")
    if step == "dashboard":
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "dashboard.py")])
    else:
        runpy.run_path(str(ROOT / STEPS[step]), run_name="__main__")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        if not (ROOT / "data/raw/frame_counts.csv").exists() and not (ROOT / "data/raw/frame_counts_FAKE.csv").exists():
            run("fake")
        run("clean")
        try:
            run("scrape")
        except Exception as e:  # no internet / API down: keep going with whatever is in data/external
            print("scrape failed, continuing:", e)
        run("analysis")
        print("\nDone. Open the dashboard with:  python main.py dashboard")
    else:
        for a in args:
            if a not in STEPS and a != "dashboard":
                sys.exit(__doc__)
            run(a)
