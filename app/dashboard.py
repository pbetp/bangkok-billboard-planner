"""Person 4 – Streamlit dashboard.   Run:  streamlit run app/dashboard.py   (or: python main.py dashboard)

Data source (picked automatically):
  REAL  data/processed/cameras.csv + data/processed/hourly_avg.csv   (made by the team)
  MOCK  "data/mock (kie only)/" cameras.csv + hourly_avg.csv       (made-up, from app/make_mock_data.py)
The mock set is used until both real files exist. A banner shows which one is on screen.

Optional real files – each section shows a "waiting for data" box until its file exists:
  data/processed/quality_report.csv   data/processed/manual_count.csv   data/processed/stability.csv
  data/processed/camera_summary.csv   docs/insights.md                  data/samples/<camera>.jpg
"""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
P, MOCK, DOCS = ROOT / "data" / "processed", ROOT / "data" / "mock (kie only)", ROOT / "docs"
st.set_page_config(page_title="Bangkok Billboard Planner", page_icon="🪧", layout="wide")

# People per vehicle – assumption, replace with a sourced number
OCCUPANCY = {"car": 1.5, "motorcycle": 1.3, "bus": 25.0, "truck": 1.2, "person": 1.0}
TYPES = list(OCCUPANCY)
METRICS = {
    "👀 People who see the sign (est.)": "exposure",
    "🚗 All vehicles": "vehicles",
    "🚙 Cars": "car",
    "🏍️ Motorcycles": "motorcycle",
    "🚌 Buses": "bus",
    "🚚 Trucks": "truck",
    "🚶 Pedestrians": "person",
}
HOURS = list(range(6, 22))
CENTER = {"lat": 13.762, "lon": 100.54}
DAY_LABEL = {False: "Weekday", True: "Weekend"}


# ---------------------------------------------------------------- data
@st.cache_data
def load():
    real = (P / "cameras.csv").exists() and (P / "hourly_avg.csv").exists()
    src = P if real else MOCK
    if not (src / "hourly_avg.csv").exists():
        st.error("No data found. Run `python app/make_mock_data.py` to create mock data."); st.stop()
    cams = pd.read_csv(src / "cameras.csv")
    h = pd.read_csv(src / "hourly_avg.csv")
    cams["camera"], h["camera"] = cams.camera.astype(str), h.camera.astype(str)
    dup = cams.name.duplicated(keep=False)
    cams.loc[dup, "name"] = cams.loc[dup, "name"] + " (" + cams.loc[dup, "camera"] + ")"
    h["is_weekend"] = h.is_weekend.astype(str).str.lower().isin(["true", "1"])
    if "vehicles" not in h:
        h["vehicles"] = h[["car", "motorcycle", "bus", "truck"]].sum(axis=1)
    h["exposure"] = sum(h[k] * v for k, v in OCCUPANCY.items())
    return cams, h.merge(cams, on="camera", how="inner"), not real


def optional(name):
    f = P / name
    return pd.read_csv(f) if f.exists() else None


def waiting(what, who):
    st.info(f"⏳ Waiting for **{what}** from {who} — this section fills in automatically once the file is in the repo.",
            icon="🧩")


def bangkok_map(df, size_col, height=620, highlight=None):
    fig = px.scatter_map(df, lat="lat", lon="lon", size=size_col, color=size_col, size_max=38,
                         color_continuous_scale="YlOrRd", hover_name="name",
                         hover_data={size_col: ":.1f", "lat": False, "lon": False},
                         zoom=11, center=CENTER, height=height, map_style="carto-positron")
    if highlight is not None and len(highlight):
        fig.add_trace(go.Scattermap(
            lat=highlight.lat, lon=highlight.lon, mode="markers+text",
            marker=dict(size=14, color="#1f4e79"), text=[f"#{i + 1}" for i in range(len(highlight))],
            textposition="top right", textfont=dict(size=15, color="#1f4e79"),
            hovertext=highlight.name, hoverinfo="text", showlegend=False))
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), coloraxis_colorbar=dict(title=""))
    return fig


cams, hourly, MOCK_MODE = load()

# ---------------------------------------------------------------- sidebar
st.sidebar.title("🪧 Billboard Planner")
st.sidebar.caption("100 BMA CCTV cameras · 25–31 Aug 2026 · 06:00–21:00")
page = st.sidebar.radio("Page", ["🗺️ Map by hour", "📈 Time patterns", "📍 Location detail",
                                 "🪧 Billboard planner", "ℹ️ Data & method"])
is_we = st.sidebar.radio("Day", ["Weekday", "Weekend"], horizontal=True) == "Weekend"
metric_label = st.sidebar.selectbox("Measure", list(METRICS))
metric = METRICS[metric_label]
unit = metric_label.split(" ", 1)[1]
day = DAY_LABEL[is_we]
d = hourly[hourly.is_weekend == is_we]

if MOCK_MODE:
    st.warning("**MOCK DATA** — cameras and numbers are made up for layout only. "
               "Real data appears automatically once `data/processed/cameras.csv` and "
               "`data/processed/hourly_avg.csv` exist.", icon="🚧")

# ---------------------------------------------------------------- 1. map by hour (main page)
if page == "🗺️ Map by hour":
    st.title("Right now, where is traffic highest?")
    mode = st.radio("Mode", ["Pick an hour", "▶ Play the whole day"], horizontal=True, label_visibility="collapsed")

    if mode == "Pick an hour":
        hour = st.select_slider("Time", options=HOURS, value=8, format_func=lambda h: f"{h:02d}:00–{h:02d}:59")
        now = d[d.hour == hour].sort_values(metric, ascending=False)
        left, right = st.columns([2.2, 1])
        with left:
            st.plotly_chart(bangkok_map(now, metric, highlight=now.head(3)), width="stretch")
            st.caption("Bigger / redder = more · labels #1–#3 = top locations this hour")
        with right:
            best = now.iloc[0]
            st.metric(f"🥇 #1 at {hour:02d}:00", f"{best[metric]:.1f}", unit, delta_color="off")
            st.markdown(f"**{best['name']}**")
            if hour > 6:
                prev = d[d.hour == hour - 1][metric].sum()
                st.metric("City total vs previous hour", f"{now[metric].sum():,.0f}",
                          f"{now[metric].sum() / prev - 1:+.0%}")
            st.markdown("**Top 10 this hour**")
            t10 = now.head(10).iloc[::-1]
            fig = px.bar(t10, x=metric, y="name", orientation="h", height=380, color=metric,
                         color_continuous_scale="YlOrRd")
            fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), yaxis_title="", xaxis_title="",
                              coloraxis_showscale=False)
            st.plotly_chart(fig, width="stretch")
    else:
        anim = d.sort_values("hour").copy()
        anim["time"] = anim.hour.map(lambda h: f"{h:02d}:00")
        fig = px.scatter_map(anim, lat="lat", lon="lon", size=metric, color=metric, animation_frame="time",
                             size_max=38, range_color=(0, anim[metric].quantile(0.98)), hover_name="name",
                             color_continuous_scale="YlOrRd", zoom=11, center=CENTER, height=650,
                             map_style="carto-positron")
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), coloraxis_colorbar=dict(title=""))
        st.plotly_chart(fig, width="stretch")
        peak = d.groupby("hour")[metric].sum()
        st.caption(f"Press ▶ below the map · city peak at **{peak.idxmax():02d}:00** · "
                   f"quietest at **{peak.idxmin():02d}:00**")

# ---------------------------------------------------------------- 2. time patterns
elif page == "📈 Time patterns":
    st.title("How the day unfolds")
    both = hourly.groupby(["is_weekend", "hour"])[metric].sum().reset_index()
    both["day"] = both.is_weekend.map(DAY_LABEL)
    st.plotly_chart(px.line(both, x="hour", y=metric, color="day", markers=True,
                            title=f"{unit}, all locations, by hour"), width="stretch")
    st.subheader(f"Heatmap: location × hour ({day})")
    n = st.slider("How many locations (highest first)", 10, 100, 30, 10)
    order = d.groupby("name")[metric].sum().nlargest(n).index
    piv = d[d.name.isin(order)].pivot_table(index="name", columns="hour", values=metric).loc[order]
    st.plotly_chart(px.imshow(piv, aspect="auto", color_continuous_scale="YlOrRd", height=max(420, 20 * n),
                              labels=dict(x="hour", y="", color="")), width="stretch")
    st.subheader("Location groups (morning peak / evening peak / all day)")
    clusters = optional("camera_summary.csv")
    if clusters is None:
        waiting("camera clusters (KMeans)", "person 3")
    else:
        clusters["camera"] = clusters.camera.astype(str)
        cl = clusters[["camera", "cluster_name"]].merge(cams, on="camera")
        st.plotly_chart(px.scatter_map(cl, lat="lat", lon="lon", color="cluster_name", hover_name="name",
                                       zoom=11, center=CENTER, height=500, map_style="carto-positron"),
                        width="stretch")

# ---------------------------------------------------------------- 3. one location
elif page == "📍 Location detail":
    st.title("One location at a time")
    names = list(d.groupby("name")[metric].sum().sort_values(ascending=False).index)
    cam = st.selectbox("Location (highest first)", names)
    one = hourly[hourly.name == cam]
    mine = one[one.is_weekend == is_we]
    info = one.iloc[0]
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown(f"**{info['name']}**")
        st.plotly_chart(bangkok_map(one.drop_duplicates("camera").assign(s=1.0), "s", height=260), width="stretch")
        st.metric("Rank (whole day)", f"#{names.index(cam) + 1} / {len(names)}")
        st.metric("Best hour", f"{int(mine.set_index('hour')[metric].idxmax()):02d}:00")
    with c2:
        mix = mine.melt(id_vars="hour", value_vars=TYPES, var_name="type", value_name="count")
        st.plotly_chart(px.area(mix, x="hour", y="count", color="type", height=330,
                                title=f"Who passes here, by hour ({day})"), width="stretch")
        wk = one.groupby(["is_weekend", "hour"])[metric].mean().reset_index()
        wk["day"] = wk.is_weekend.map(DAY_LABEL)
        st.plotly_chart(px.line(wk, x="hour", y=metric, color="day", markers=True, height=300,
                                title="Weekday vs weekend"), width="stretch")
    st.subheader("Sample camera image")
    img = ROOT / "data" / "samples" / f"{info['camera']}.jpg"
    if img.exists():
        st.image(str(img), caption="Boxes = what YOLO detected")
    else:
        waiting("a sample image with YOLO boxes", f"person 1 (data/samples/{info['camera']}.jpg)")

# ---------------------------------------------------------------- 4. planner
elif page == "🪧 Billboard planner":
    st.title("With N billboards, where should they go and which hours to sell?")
    a, b, c = st.columns(3)
    n_signs = a.number_input("Number of billboards", 1, 30, 10)
    min_km = b.slider("Minimum distance between billboards (km)", 0.0, 3.0, 1.0, 0.5,
                      help="Avoids putting two signs next to each other that reach the same people")
    hrs = c.slider("Hours of interest", 6, 21, (6, 21))
    dd = d[d.hour.between(*hrs)]
    score = (dd.groupby(["camera", "name", "lat", "lon"])[metric].sum()
             .sort_values(ascending=False).reset_index())
    chosen = []
    for r in score.itertuples():
        if all(np.hypot((r.lat - x.lat) * 111, (r.lon - x.lon) * 108) >= min_km for x in chosen):
            chosen.append(r)
        if len(chosen) == n_signs:
            break
    plan = pd.DataFrame(chosen)
    top_h = (dd[dd.camera.isin(plan.camera)].sort_values(metric, ascending=False).groupby("camera").head(3)
             .groupby("camera").hour.apply(lambda s: ", ".join(f"{h:02d}:00" for h in sorted(s))))
    plan["premium hours"] = plan.camera.map(top_h)
    plan.insert(0, "rank", range(1, len(plan) + 1))
    k1, k2 = st.columns(2)
    k1.metric(f"These {len(plan)} billboards cover", f"{plan[metric].sum() / score[metric].sum():.0%}",
              f"of all {unit.lower()}", delta_color="off")
    k2.metric("Chosen from", f"{len(score)} locations")
    left, right = st.columns([1.3, 1])
    left.plotly_chart(bangkok_map(plan, metric, height=520, highlight=plan), width="stretch")
    right.dataframe(plan[["rank", "name", metric, "premium hours"]].round(1), hide_index=True,
                    width="stretch", height=520)
    st.subheader("Which advertisers fit (by vehicle mix)")
    waiting("audience by hour (motorcycle / bus / truck share)", "person 3")

# ---------------------------------------------------------------- 5. data & method
else:
    st.title("Data & method")
    st.graphviz_chart("""digraph { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#fff4e6"];
      img [label="① 61k CCTV images\\n100 locations"]; yolo [label="YOLO vehicle / person\\ncounts + image quality"];
      clean [label="② Cleaning\\ndark / frozen / duplicate\\naverage over days"];
      ext [label="Web scraping\\nrain · PM2.5 · OSM · holidays"];
      ds [label="③ Analysis\\nscore · ranking · clusters · planner"]; app [label="④ Dashboard"];
      img->yolo->clean->ds->app; ext->ds }""")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Data quality")
        q = optional("quality_report.csv")
        if q is not None: st.dataframe(q, hide_index=True)
        else: waiting("the quality report", "person 2")
        st.subheader("YOLO accuracy (manual count check)")
        m = optional("manual_count.csv")
        if m is not None: st.dataframe(m, hide_index=True)
        else: waiting("manual counts", "person 1")
    with c2:
        st.subheader("Is the ranking stable? (Tue–Thu → Fri/Mon)")
        s = optional("stability.csv")
        if s is not None: st.dataframe(s, hide_index=True)
        else: waiting("the stability check", "person 3")
        st.subheader("Assumption: people per vehicle")
        st.dataframe(pd.DataFrame({"type": TYPES, "people / vehicle": [OCCUPANCY[t] for t in TYPES]}),
                     hide_index=True)
    st.subheader("Insights")
    ins = DOCS / "insights.md"
    if ins.exists(): st.markdown(ins.read_text())
    else: waiting("insights", "person 3")
    st.subheader("Limitations")
    st.markdown("- One week of data (25–31 Aug), no night-time images\n"
                "- YOLO under-counts distant vehicles and motorcycles\n"
                "- 'People who see the sign' is an estimate: vehicles × people per vehicle")
