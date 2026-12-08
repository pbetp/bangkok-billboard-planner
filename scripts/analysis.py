"""Person 3 – Data science: exposure score, ranking, stability check, camera clusters, audience mix, rain effect, planner.
Inputs : data/processed/hourly.csv, cameras.csv, data/external/*.csv
Outputs: data/processed/scores.csv, cell_rank.csv, camera_summary.csv, stability.csv, rain_effect.csv,
         planner_top.csv, docs/insights.md (starter draft when missing)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
P, E, DOCS = ROOT / "data" / "processed", ROOT / "data" / "external", ROOT / "docs"

# People per vehicle (ASSUMPTION – find a source or state it clearly in the video).
OCCUPANCY = {"car": 1.5, "motorcycle": 1.3, "bus": 25.0, "truck": 1.2, "person": 1.0}
TRAIN_DAYS = ["2026-08-25", "2026-08-26", "2026-08-27"]   # Tue–Thu
TEST_DAYS = ["2026-08-28", "2026-08-31"]                   # Fri, Mon
MIN_USABLE_IMAGES = 3
MIN_DAYS_BY_TYPE = {False: 3, True: 2}  # weekdays, weekend days


def audience(row):
    """Simple rule for which ad category fits the traffic mix."""
    if row.bus_share > 0.25: return "mass market (bus riders)"
    if row.moto_share > 0.35: return "delivery / food apps (riders)"
    if row.truck_share > 0.25: return "B2B / logistics"
    if row.person_share > 0.25: return "retail / walk-in"
    return "cars: auto, finance, property"


def main():
    h = pd.read_csv(P / "hourly.csv", parse_dates=["date"])
    cams = pd.read_csv(P / "cameras.csv"); cams["camera"] = cams.camera.astype(str)
    h["camera"] = h.camera.astype(str)

    # 1) exposure = estimated people visible per snapshot
    h["exposure"] = sum(h[k] * v for k, v in OCCUPANCY.items())
    for k, v in OCCUPANCY.items():
        h[f"exp_{k}"] = h[k] * v

    # 2) join rain (per camera, per hour)
    w = E / "weather_hourly.csv"
    if w.exists():
        wx = pd.read_csv(w, parse_dates=["time"])
        wx["camera"] = wx.camera.astype(str)
        # Open-Meteo reports precipitation for the hour ending at each timestamp.
        rain_hour_start = wx.time - pd.Timedelta(hours=1)
        wx["date"] = rain_hour_start.dt.normalize()
        wx["hour"] = rain_hour_start.dt.hour
        h = h.merge(wx[["camera", "date", "hour", "rain_mm"]], on=["camera", "date", "hour"], how="left")
    h.to_csv(P / "scores.csv", index=False)

    # 3) rank camera x hour cells, separately for weekday / weekend
    cell = (h.assign(meets_image_minimum=h.n_frames.ge(MIN_USABLE_IMAGES))
              .groupby(["camera", "is_weekend", "hour"])
              .agg(exposure=("exposure", "mean"), car=("exp_car", "mean"), motorcycle=("exp_motorcycle", "mean"),
                   bus=("exp_bus", "mean"), truck=("exp_truck", "mean"), person=("exp_person", "mean"),
                   days=("date", "nunique"), qualifying_days=("meets_image_minimum", "sum")).reset_index())
    tot = cell[["car", "motorcycle", "bus", "truck", "person"]].sum(axis=1).replace(0, np.nan)
    cell["moto_share"], cell["bus_share"] = cell.motorcycle / tot, cell.bus / tot
    cell["truck_share"], cell["person_share"] = cell.truck / tot, cell.person / tot
    cell["audience"] = cell.apply(audience, axis=1)
    cell["rank"] = cell.groupby("is_weekend").exposure.rank(ascending=False, method="first").astype(int)
    cell = cell.merge(cams, on="camera", how="left")

    # Coverage is a display flag. The exposure average uses all observed days.
    qualifying_days = cell.pop("qualifying_days")
    cell["limited_data"] = qualifying_days.lt(cell.is_weekend.map(MIN_DAYS_BY_TYPE))
    study_dates = pd.date_range(h.date.min(), h.date.max())
    study_day_counts = pd.Series(study_dates.dayofweek >= 5).value_counts()
    day_type = cell.is_weekend.map({False: "weekdays", True: "weekend days"})
    reason = (
        qualifying_days.astype(str) + " of " + cell.is_weekend.map(study_day_counts).astype(str)
        + " " + day_type + f" had at least {MIN_USABLE_IMAGES} usable images for this hour."
    )
    cell["limited_data_reason"] = reason.where(cell.limited_data, "")
    cell.round(4).to_csv(P / "cell_rank.csv", index=False)

    # 4) stability: does a ranking built on Tue–Thu still hold on Fri & Mon?
    wd = h[~h.is_weekend]
    tr = wd[wd.date.isin(pd.to_datetime(TRAIN_DAYS))].groupby(["camera", "hour"]).exposure.mean()
    te = wd[wd.date.isin(pd.to_datetime(TEST_DAYS))].groupby(["camera", "hour"]).exposure.mean()
    both = pd.concat([tr.rename("train"), te.rename("test")], axis=1).dropna()
    rho = spearmanr(both.train, both.test).correlation
    top_tr = set(both.train.nlargest(50).index); top_te = set(both.test.nlargest(50).index)
    cam_tr = both.groupby(level=0).train.mean().nlargest(10).index
    cam_te = both.groupby(level=0).test.mean().nlargest(10).index
    stab = pd.DataFrame([{"spearman_cells": rho, "top50_cells_overlap": len(top_tr & top_te) / 50,
                          "top10_cameras_overlap": len(set(cam_tr) & set(cam_te)) / 10}])
    stab.round(3).to_csv(P / "stability.csv", index=False)

    # 5) cluster cameras by weekday hourly *shape* (normalised so size doesn't dominate)
    prof = wd.groupby(["camera", "hour"]).exposure.mean().unstack().fillna(0)
    shape = prof.div(prof.max(axis=1).replace(0, np.nan), axis=0).fillna(0)
    best = max(range(2, 7), key=lambda k: silhouette_score(shape, KMeans(k, n_init=10, random_state=0).fit_predict(shape)))
    km = KMeans(best, n_init=10, random_state=0).fit(shape)
    peak_of = {i: int(shape.columns[np.argmax(c)]) for i, c in enumerate(km.cluster_centers_)}
    summ = pd.DataFrame({"camera": prof.index, "cluster": km.labels_})
    summ["cluster_peak_hour"] = summ.cluster.map(peak_of)
    summ["cluster_name"] = summ.cluster_peak_hour.map(
        lambda p: ("morning peak" if p < 11 else ("midday" if p < 15 else "evening peak")) + f" (~{p}:00)")
    flat = shape.std(axis=1) < 0.12   # almost the same all day
    summ.loc[flat.values, "cluster_name"] = "flat all day"
    summ["weekday_daily_exposure"] = prof.sum(axis=1).values
    summ["peak_hour"] = prof.idxmax(axis=1).values
    we = h[h.is_weekend].groupby(["camera", "hour"]).exposure.mean().unstack().sum(axis=1)
    summ["weekend_daily_exposure"] = summ.camera.map(we)
    ctx = E / "camera_context.csv"
    if ctx.exists():
        c = pd.read_csv(ctx); c["camera"] = c.camera.astype(str); summ = summ.merge(c, on="camera", how="left")
    summ = summ.merge(cams, on="camera", how="left").sort_values("weekday_daily_exposure", ascending=False)
    summ.round(3).to_csv(P / "camera_summary.csv", index=False)

    # 6) compare exposure to the average for each camera, hour and day type
    rain_txt = "no weather data"
    if "rain_mm" in h:
        base = h.groupby(["camera", "hour", "is_weekend"]).exposure.transform("mean")
        h["rel"] = h.exposure / base.replace(0, np.nan)
        h["rainy"] = h.rain_mm >= 1.0
        re = h.groupby("rainy").rel.agg(["mean", "count"]).reset_index()
        re.round(3).to_csv(P / "rain_effect.csv", index=False)
        if re.rainy.any():
            rainy = re.loc[re.rainy].iloc[0]
            change_pct = (rainy["mean"] - 1) * 100
            rain_txt = (
                f"hours with ≥1 mm averaged {change_pct:+.1f}% relative to the exposure average "
                f"for their camera, hour and day type ({int(rainy['count']):,} camera-hours)"
            )

    # 7) select high-scoring weekday sites with at least 1 km between them
    def plan(n=10, min_km=1.0):
        chosen = []
        for r in summ.dropna(subset=["lat", "lon"]).itertuples():
            if all(np.hypot((r.lat - c.lat) * 111, (r.lon - c.lon) * 108) >= min_km for c in chosen):
                chosen.append(r)
            if len(chosen) == n: break
        return pd.DataFrame(chosen)
    top = plan()
    top.to_csv(P / "planner_top.csv", index=False)
    share = top.weekday_daily_exposure.sum() / summ.weekday_daily_exposure.sum() if len(top) else np.nan

    # 8) insights draft
    city = h.groupby(["is_weekend", "hour"]).exposure.mean().unstack(0)
    best_cell = cell[~cell.is_weekend].nsmallest(1, "rank").iloc[0]
    lines = [
        "# Insights (auto-generated draft – rewrite in your own words)",
        f"- City-wide weekday peak hour: **{int(city[False].idxmax())}:00**; weekend peak: **{int(city[True].idxmax())}:00**." if True in city else "",
        f"- Best single weekday slot: **{best_cell['name']} at {int(best_cell.hour)}:00** ({best_cell.audience}).",
        f"- The {len(top)} selected sites account for **{share:.0%}** of the summed weekday exposure score.",
        f"- KMeans found **{best}** groups. Camera profile labels: " + ", ".join(f"{k}: {v}" for k, v in summ.cluster_name.value_counts().items()) + ".",
        f"- Ranking stability (Tue–Thu → Fri/Mon): Spearman **{rho:.2f}**, top-10 camera overlap **{stab.top10_cameras_overlap.iat[0]:.0%}**.",
        f"- Rain: {rain_txt}.",
        "", "Assumptions: people per vehicle = " + ", ".join(f"{k} {v}" for k, v in OCCUPANCY.items()),
    ]
    DOCS.mkdir(parents=True, exist_ok=True)
    try:
        with (DOCS / "insights.md").open("x", encoding="utf-8") as insights:
            insights.write("\n".join(line for line in lines if line) + "\n")
    except FileExistsError:
        # Preserve the existing document, which may contain hand-written findings.
        pass
    print("\n".join(lines)); print(stab)


if __name__ == "__main__":
    main()
