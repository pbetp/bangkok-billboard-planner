"""Person 4 – Streamlit dashboard.  Run: streamlit run app/dashboard.py"""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
P, DOCS = ROOT / "data" / "processed", ROOT / "docs"
st.set_page_config(page_title="Bangkok Digital Billboard Planner", page_icon="🪧", layout="wide")


@st.cache_data
def load():
    cell = pd.read_csv(P / "cell_rank.csv")
    summ = pd.read_csv(P / "camera_summary.csv")
    stab = pd.read_csv(P / "stability.csv")
    q = pd.read_csv(P / "quality_report.csv", index_col=0) if (P / "quality_report.csv").exists() else None
    return cell, summ, stab, q


cell, summ, stab, quality = load()

st.sidebar.title("🪧 Billboard Planner")
day = st.sidebar.radio("Day type", ["Weekday", "Weekend"])
is_we = day == "Weekend"
hours = st.sidebar.slider("Hours", 6, 21, (6, 21))
c = cell[(cell.is_weekend == is_we) & cell.hour.between(*hours)]

tab_over, tab_map, tab_heat, tab_plan, tab_method = st.tabs(
    ["Overview", "Map", "Camera × hour", "Planner", "Data & method"])

with tab_over:
    st.title("Where and when should Bangkok's digital billboards run?")
    st.caption("100 BMA CCTV cameras · 25–31 Aug 2026 · 06:00–21:00 · exposure = estimated people visible per snapshot")
    city = c.groupby("hour").exposure.mean()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Cameras", summ.camera.nunique())
    k2.metric("Peak hour", f"{int(city.idxmax())}:00")
    k3.metric("Best camera", summ.iloc[0]["name"] if "name" in summ else summ.iloc[0].camera)
    k4.metric("Ranking stability (ρ)", f"{stab.spearman_cells.iat[0]:.2f}")
    st.plotly_chart(px.bar(city.reset_index(), x="hour", y="exposure",
                           title=f"Average exposure by hour ({day.lower()})"), width="stretch")
    st.subheader("Top 10 slots")
    st.dataframe(c.nsmallest(10, "rank")[["name", "hour", "exposure", "audience"]].round(1),
                 width="stretch", hide_index=True)

with tab_map:
    m = c.groupby(["camera", "name", "lat", "lon"]).agg(exposure=("exposure", "mean"),
                                                         audience=("audience", lambda s: s.mode().iat[0])).reset_index()
    fig = px.scatter_map(m, lat="lat", lon="lon", size="exposure", color="exposure", hover_name="name",
                         hover_data={"audience": True, "exposure": ":.1f", "lat": False, "lon": False},
                         color_continuous_scale="OrRd", zoom=10.5, height=600)
    st.plotly_chart(fig, width="stretch")

with tab_heat:
    n = st.slider("Show top N cameras", 10, 100, 30, step=10)
    top = c.groupby("name").exposure.mean().nlargest(n).index
    piv = c[c.name.isin(top)].pivot_table(index="name", columns="hour", values="exposure").loc[top]
    st.plotly_chart(px.imshow(piv, aspect="auto", color_continuous_scale="OrRd",
                              labels=dict(color="exposure"), height=max(400, 18 * n)), width="stretch")
    cam = st.selectbox("Camera detail", summ["name"])
    one = cell[cell.name == cam]
    mix = one.melt(id_vars=["hour", "is_weekend"], value_vars=["car", "motorcycle", "bus", "truck", "person"],
                   var_name="type", value_name="people")
    st.plotly_chart(px.area(mix[mix.is_weekend == is_we], x="hour", y="people", color="type",
                            title=f"{cam}: who passes by ({day.lower()})"), width="stretch")

with tab_plan:
    st.subheader("Plan a billboard network")
    a, b, d = st.columns(3)
    n_signs = a.number_input("Number of signs", 1, 30, 10)
    min_km = b.slider("Min distance between signs (km)", 0.0, 3.0, 1.0, 0.5)
    aud = d.multiselect("Target audience", sorted(cell.audience.unique()), default=sorted(cell.audience.unique()))
    cc = c[c.audience.isin(aud)]
    score = cc.groupby(["camera", "name", "lat", "lon"]).exposure.sum().sort_values(ascending=False).reset_index()
    chosen = []
    for r in score.itertuples():
        if all(np.hypot((r.lat - x.lat) * 111, (r.lon - x.lon) * 108) >= min_km for x in chosen):
            chosen.append(r)
        if len(chosen) == n_signs:
            break
    plan = pd.DataFrame(chosen)
    if len(plan):
        best_h = cc[cc.camera.isin(plan.camera)].sort_values("exposure", ascending=False).groupby("camera").head(3)
        plan["best_hours"] = plan.camera.map(best_h.groupby("camera").hour.apply(lambda s: ", ".join(f"{h}:00" for h in sorted(s))))
        st.metric("Share of total exposure covered", f"{plan.exposure.sum() / c.exposure.sum():.0%}")
        st.dataframe(plan[["name", "exposure", "best_hours"]].round(0), width="stretch", hide_index=True)
        st.plotly_chart(px.scatter_map(plan, lat="lat", lon="lon", hover_name="name", size="exposure",
                                       zoom=10.5, height=450), width="stretch")
    else:
        st.info("No slots match these filters.")

with tab_method:
    st.subheader("Pipeline")
    st.graphviz_chart("""digraph { rankdir=LR; node [shape=box, style=rounded];
      img [label="61k CCTV frames"]; yolo [label="YOLO counts\\n+ image quality"]; clean [label="Cleaning\\n(dark, frozen, dup)"];
      hourly [label="camera × hour"]; ext [label="Scraped: weather, PM2.5,\\nOSM places, holidays"];
      ds [label="Exposure score, ranking,\\nstability, clusters, planner"]; app [label="Dashboard"];
      img->yolo->clean->hourly->ds->app; ext->ds }""")
    if quality is not None:
        st.subheader("Data quality"); st.dataframe(quality)
    st.subheader("Ranking stability (train Tue–Thu → test Fri/Mon)"); st.dataframe(stab)
    if (DOCS / "insights.md").exists():
        st.markdown((DOCS / "insights.md").read_text())
