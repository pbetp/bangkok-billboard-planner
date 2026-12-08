"""Person 4 – Streamlit dashboard for advertisers.   Run:  streamlit run app/dashboard.py   (or: python main.py dashboard)

Four pages, answer first:  Where to advertise · When to advertise · Location details · About the data
Look (colours, font): .streamlit/config.toml

Reads the team's real data (all in the repo):
  data/processed/cameras.csv, hourly_avg.csv, hourly.csv          (person 2: cleaning)
  data/processed/stability.csv, quality_report.csv, yolo_accuracy.csv
  data/external/camera_context.csv, weather_hourly.csv, air_hourly.csv   (person 2: scraping)
  docs/insights.md (person 3), data/samples/<camera>.jpg (person 1)
The score formula, people per vehicle and audience rule are imported from scripts/analysis.py (person 3),
so the numbers always match the team's analysis.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
P, E, DOCS = ROOT / "data" / "processed", ROOT / "data" / "external", ROOT / "docs"
sys.path.insert(0, str(ROOT / "scripts"))
from analysis import MIN_DAYS_BY_TYPE, MIN_USABLE_IMAGES, OCCUPANCY, audience  # noqa: E402

st.set_page_config(page_title="Bangkok Billboard Planner", page_icon=":material/signpost:", layout="wide")

MIN_KM = 1.0                                   # billboards at least this far apart
BLUE, AMBER, MUTED_BAR, GRAY = "#1E40AF", "#D97706", "#BFD3F2", "#94A3B8"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DAY_COLOR = {"Weekday": BLUE, "Weekend": AMBER}
GROUPS = {"car": "Car passengers", "motorcycle": "Motorbike riders", "bus": "Bus passengers",
          "truck": "Van & truck", "person": "People on the street"}
GROUP_COLOR = dict(zip(GROUPS.values(), ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
FIT = {"mass market (bus riders)": "mass-market brands (bus riders)",
       "cars: auto, finance, property": "car, finance and property brands (drivers)",
       "delivery / food apps (riders)": "delivery and food apps (motorbike riders)",
       "B2B / logistics": "trade and logistics brands",
       "retail / walk-in": "shops and restaurants (people on foot)"}
PEOPLE_HELP = ("Estimated number of people visible to the camera at a typical moment between 06:00 and 21:00: "
               "drivers and passengers (cars × 1.5, motorbikes × 1.3, buses × 25, vans/trucks × 1.2) "
               "plus people seen on the street.")


# ---------------------------------------------------------------- data
def short_name(r):
    n = str(r["name"])
    if isinstance(r["direction"], str) and n.endswith(f"({r['direction']})"):
        n = n[: -len(r["direction"]) - 2].strip()
    return n


@st.cache_data
def load():
    cams = pd.read_csv(P / "cameras.csv", encoding="utf-8")
    cams["camera"] = cams.camera.astype(str)
    label = cams.apply(short_name, axis=1)
    dup = label.duplicated(keep=False)                    # same spot, two directions -> add the direction
    label[dup] = label[dup] + " – " + cams.direction[dup].fillna("camera " + cams.camera)
    label = label.map(lambda s: s if len(s) <= 64 else s[:63].rstrip() + "…")
    dup = label.duplicated(keep=False)
    label[dup] = label[dup] + " (" + cams.camera[dup] + ")"
    cams["label"] = label
    ctx = E / "camera_context.csv"
    if ctx.exists():
        c = pd.read_csv(ctx); c["camera"] = c.camera.astype(str)
        cams = cams.merge(c, on="camera", how="left")

    daily = pd.read_csv(P / "hourly.csv", parse_dates=["date"])
    daily["camera"] = daily.camera.astype(str)
    daily["is_weekend"] = daily.is_weekend.astype(str).str.lower().isin(["true", "1"])
    q = (daily.assign(ok=daily.n_frames.ge(MIN_USABLE_IMAGES))      # same coverage rule as analysis.py
         .groupby(["camera", "is_weekend", "hour"]).ok.sum().rename("good_days").reset_index())
    q["limited_data"] = q.good_days.lt(q.is_weekend.map(MIN_DAYS_BY_TYPE))

    h = pd.read_csv(P / "hourly_avg.csv")
    h["camera"] = h.camera.astype(str)
    h["is_weekend"] = h.is_weekend.astype(str).str.lower().isin(["true", "1"])
    h = h.merge(q, on=["camera", "is_weekend", "hour"], how="left")
    h["limited_data"] = h.limited_data.fillna(False).astype(bool)
    for k, v in OCCUPANCY.items():
        h[f"ppl_{k}"] = h[k] * v
    h["exposure"] = h[[f"ppl_{k}" for k in OCCUPANCY]].sum(axis=1)
    tot = h.exposure.replace(0, np.nan)
    h["moto_share"], h["bus_share"] = h.ppl_motorcycle / tot, h.ppl_bus / tot
    h["truck_share"], h["person_share"] = h.ppl_truck / tot, h.ppl_person / tot
    h["audience"] = h.apply(audience, axis=1)
    return cams, h.merge(cams[["camera", "label", "lat", "lon"]], on="camera"), daily


@st.cache_data
def sites(is_weekend):
    """One row per camera, best first: average people in view, best hours, main audience."""
    _, h, _ = load()
    hd = h[h.is_weekend == is_weekend]
    ppl = [f"ppl_{k}" for k in OCCUPANCY]
    s = hd.groupby("camera").agg(people=("exposure", "mean"), **{c: (c, "sum") for c in ppl})
    share = s[ppl].div(s[ppl].sum(axis=1), axis=0)
    s["main"] = share.idxmax(axis=1).str[4:].map(GROUPS) + share.max(axis=1).map(lambda x: f" ({x:.0%})")
    top3 = hd[~hd.limited_data].sort_values("exposure", ascending=False).groupby("camera").head(3)
    s["best_hours"] = top3.groupby("camera").hour.apply(lambda x: "  ·  ".join(f"{v:02d}:00" for v in sorted(x)))
    s["fit"] = top3.groupby("camera").audience.agg(lambda x: x.mode().iat[0])
    s = s.join(cams.set_index("camera")).sort_values("people", ascending=False).reset_index()
    s.insert(0, "rank", range(1, len(s) + 1))
    return s


def pick(s, n):
    """Best site first, skipping any site closer than MIN_KM to one already picked (as in analysis.py)."""
    keep = []
    for r in s.itertuples():
        if all(np.hypot((r.lat - s.lat[k]) * 111, (r.lon - s.lon[k]) * 108) >= MIN_KM for k in keep):
            keep.append(r.Index)
        if len(keep) == n:
            break
    return s.loc[keep].reset_index(drop=True).assign(pick=lambda t: range(1, len(t) + 1))


def clean_fig(fig, height):
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0), legend_title_text="",
                      legend=dict(orientation="h", y=1.08, x=0), plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(showgrid=False, title="")
    fig.update_yaxes(gridcolor="#EEF2F7")
    return fig


def hour_axis(fig):
    return fig.update_xaxes(tickmode="array", tickvals=list(range(6, 22, 2)),
                            ticktext=[f"{h:02d}:00" for h in range(6, 22, 2)])


def day_picker(key):
    choice = st.segmented_control("Day", ["Weekday", "Weekend"], default="Weekday", key=key)
    return (choice or "Weekday") == "Weekend"


def base_map(height, zoom=11):
    fig = go.Figure()
    fig.update_layout(map=dict(style="carto-positron", zoom=zoom, center=CENTER), height=height,
                      margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
    return fig


cams, hourly, daily = load()
CENTER = {"lat": float(cams.lat.median()), "lon": float(cams.lon.median())}


# ---------------------------------------------------------------- page 1: where
def page_where():
    st.title("Where should your billboards go?")
    st.markdown("We counted the cars, motorbikes, buses and people in **61,000 photos from 100 Bangkok traffic "
                "cameras** (25–31 Aug 2026) and estimated how many people would see a billboard at each spot.")
    c1, c2, _ = st.columns([1.3, 1, 2])
    n = c1.segmented_control("Number of billboards", [3, 5, 10, 15], default=10, key="n_where") or 10
    with c2:
        is_we = day_picker("day_where")
    s = sites(is_we)
    plan = pick(s, n)
    day = "weekend" if is_we else "weekday"

    k1, k2, k3 = st.columns(3)
    k1.metric(f"Viewers these {len(plan)} sites reach", f"{plan.people.sum() / s.people.sum():.0%}",
              help="Share of all people in view at the 100 cameras.", border=True)
    k2.metric("Average people in view at a picked site", f"{plan.people.mean():.0f}",
              help=PEOPLE_HELP, border=True)
    top_fit = plan.fit.value_counts()
    k3.metric(f"Sites best for {FIT[top_fit.index[0]].split(' (')[0]}", f"{top_fit.iat[0]} of {len(plan)}",
              help="Based on who is in view at each site's best hours.", border=True)

    left, right = st.columns([0.85, 1.15], gap="medium")
    with left:
        fig = base_map(520)
        fig.add_trace(go.Scattermap(lat=s.lat, lon=s.lon, mode="markers", marker=dict(size=7, color=GRAY, opacity=0.6),
                                    hovertext=s.label, hoverinfo="text"))
        fig.add_trace(go.Scattermap(lat=plan.lat, lon=plan.lon, mode="markers+text",
                                    marker=dict(size=17, color=BLUE), text=plan.pick.astype(str),
                                    textposition="top right", textfont=dict(size=15, color=BLUE),
                                    hovertext=plan.pick.astype(str) + ". " + plan.label, hoverinfo="text"))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption("Blue = recommended site (number = rank) · grey = other cameras")
    with right:
        st.dataframe(
            plan[["pick", "label", "people", "best_hours", "main"]], hide_index=True, width="stretch",
            height=min(38 + 35 * len(plan), 560),
            column_config={
                "pick": st.column_config.NumberColumn("#", width="small"),
                "label": st.column_config.TextColumn("Location", width="medium"),
                "people": st.column_config.ProgressColumn("People in view", format="%.0f", min_value=0,
                                                          max_value=float(s.people.max()), help=PEOPLE_HELP),
                "best_hours": st.column_config.TextColumn("Best hours", help="The 3 busiest hours at this site."),
                "main": st.column_config.TextColumn("Largest audience"),
            })
    st.markdown(f"Picked sites are at least **{MIN_KM:g} km apart**, so two billboards don't reach the same crowd. "
                f"Numbers are for a typical {day}. See any site on **Location details**.")


# ---------------------------------------------------------------- page 2: when
def page_when():
    st.title("When should you advertise?")
    is_we = day_picker("day_when")
    hd = hourly[hourly.is_weekend == is_we]
    city = hd.groupby("hour").exposure.mean()
    prime = sorted(city.nlargest(3).index)
    other = hourly[hourly.is_weekend != is_we].groupby("hour").exposure.mean()
    day = "weekend" if is_we else "weekday"

    st.markdown(f"### Prime time on a {day}: {', '.join(f'{h:02d}:00' for h in prime)}")
    wd, we = (other, city) if is_we else (city, other)
    st.markdown(f"These hours have the most people in view, so they can be sold at a higher price. "
                f"Weekends have **{1 - we.sum() / wd.sum():.0%} fewer** people in view than weekdays, "
                f"mostly because the morning rush is much smaller "
                f"(06:00–09:00: {1 - we.loc[6:9].sum() / wd.loc[6:9].sum():.0%} fewer).")
    df = city.rename("people").reset_index()
    df["slot"] = np.where(df.hour.isin(prime), "Prime time", "Standard")
    fig = px.bar(df, x="hour", y="people", color="slot", color_discrete_map={"Prime time": AMBER, "Standard": MUTED_BAR},
                 hover_data={"people": ":.1f", "slot": False}, labels={"people": "People in view (average site)"})
    st.plotly_chart(hour_axis(clean_fig(fig, 340)).update_layout(bargap=0.2), width="stretch",
                    config={"displayModeBar": False})
    st.caption("21:00 is based on one photo per camera per day, so treat it as a rough figure.")

    st.subheader("Hour by hour across the city")
    hour = st.select_slider("Time of day", options=list(range(6, 22)), value=prime[-1],
                            format_func=lambda h: f"{h:02d}:00")
    now = hd[hd.hour == hour].sort_values("exposure", ascending=False)
    left, right = st.columns([2, 1], gap="medium")
    fig = px.scatter_map(now, lat="lat", lon="lon", size="exposure", color="exposure", size_max=30,
                         color_continuous_scale=SEQ, range_color=(0, hd.exposure.quantile(0.98)), hover_name="label",
                         hover_data={"exposure": ":.0f", "lat": False, "lon": False},
                         labels={"exposure": "People in view"}, zoom=11, center=CENTER, height=480,
                         map_style="carto-positron")
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), coloraxis_colorbar=dict(title="People", thickness=12))
    left.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with right:
        st.markdown(f"**Busiest sites at {hour:02d}:00**")
        for i, r in enumerate(now.head(5).itertuples(), 1):
            st.markdown(f"{i}. {r.label}  \n<span style='color:#475569'>{r.exposure:.0f} people in view</span>",
                        unsafe_allow_html=True)


# ---------------------------------------------------------------- page 3: one location
def page_detail():
    st.title("Location details")
    s = sites(False)
    choice = st.selectbox("Pick a location (ranked by weekday audience)", s.label,
                          format_func=lambda x: f"#{int(s.loc[s.label == x, 'rank'].iat[0])}  {x}")
    r = s[s.label == choice].iloc[0]
    one = hourly[hourly.camera == r.camera]
    th = r.name_th if isinstance(r.name_th, str) and r.name_th != r.label else ""
    st.markdown(f"### {r.label}")
    if th:
        st.caption(th)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Weekday rank", f"#{r['rank']} of {len(s)}", border=True)
    m2.metric("People in view", f"{r.people:.0f}", help=PEOPLE_HELP, border=True)
    m3.metric("Best hours", r.best_hours.replace("  ·  ", " · ") if isinstance(r.best_hours, str) else "–", border=True)
    m4.metric("Best for", FIT.get(r.fit, r.fit).split(" (")[0].capitalize(), border=True)

    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown("**People in view through the day**")
        wk = one.groupby(["is_weekend", "hour"]).exposure.mean().reset_index()
        wk["day"] = np.where(wk.is_weekend, "Weekend", "Weekday")
        fig = px.line(wk, x="hour", y="exposure", color="day", markers=True, color_discrete_map=DAY_COLOR,
                      labels={"exposure": "People in view"}, hover_data={"exposure": ":.0f"})
        fig.update_traces(line_width=2.5, marker_size=7)
        st.plotly_chart(hour_axis(clean_fig(fig, 320)), width="stretch", config={"displayModeBar": False})
    with right:
        st.markdown("**Who is in view (weekday)**")
        wd = one[~one.is_weekend].melt(id_vars="hour", value_vars=[f"ppl_{k}" for k in GROUPS],
                                       var_name="group", value_name="people")
        wd["group"] = wd.group.str[4:].map(GROUPS)
        fig = px.bar(wd, x="hour", y="people", color="group", color_discrete_map=GROUP_COLOR,
                     category_orders={"group": list(GROUPS.values())}, hover_data={"people": ":.1f"},
                     labels={"people": "People in view"})
        st.plotly_chart(hour_axis(clean_fig(fig, 320)).update_layout(bargap=0.15), width="stretch",
                        config={"displayModeBar": False})

    left, right = st.columns(2, gap="medium")
    img = ROOT / "data" / "samples" / f"{r.camera}.jpg"
    with left:
        st.markdown("**Camera view**")
        if img.exists():
            st.image(str(img), caption="Tue 25 Aug, about 10:00. Boxes show what was counted.", width="stretch")
    with right:
        st.markdown("**What is nearby (within 500 m)**")
        if pd.notna(r.get("n_mall")):
            st.markdown(f"- {int(r.n_mall)} shopping malls\n- {int(r.n_food)} restaurants and cafés\n"
                        f"- {int(r.n_office)} office buildings\n- {int(r.n_bus_stop)} bus stops\n"
                        f"- Nearest BTS/MRT station: **{r.nearest_station_m:,.0f} m**")
            st.caption("From OpenStreetMap.")
        fig = base_map(230, zoom=13).update_layout(map_center={"lat": r.lat, "lon": r.lon})
        fig.add_trace(go.Scattermap(lat=[r.lat], lon=[r.lon], mode="markers", marker=dict(size=16, color=BLUE),
                                    hovertext=[r.label], hoverinfo="text"))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------- page 4: about
def page_about():
    st.title("About the data")
    st.markdown("Bangkok's traffic cameras (BMA CCTV) take a photo about every 10 minutes. We used **61,319 photos "
                "from 100 cameras**, 25–31 August 2026, 06:00–21:00.")
    st.graphviz_chart("""digraph { rankdir=LR; bgcolor="transparent";
      node [shape=box, style="rounded,filled", fillcolor="#EEF2F7", color="#CBD5E1", fontname="Helvetica", fontsize=12];
      edge [color="#94A3B8"];
      a [label="61,319 camera photos"]; b [label="AI counts cars, motorbikes,\\nbuses, trucks, people"];
      c [label="Remove bad photos\\n(blank, blurry, frozen: 1.9%)"]; e [label="Weather, air quality,\\nnearby places, holidays"];
      d [label="Score each site\\nand hour"]; f [label="This dashboard"];
      a->b->c->d->f; e->d }""")

    st.subheader("How we score a site")
    st.markdown("**People in view** = car × 1.5 + motorbike × 1.3 + bus × 25 + van/truck × 1.2 + people on the street. "
                "The multipliers are average people per vehicle in Bangkok (Office of Transport and Traffic Policy "
                "and Planning). We average each site over the week, separately for weekdays and weekends.")

    st.subheader("Good to know")
    st.markdown("- One week of data in the rainy season, daytime only.\n"
                "- The score counts people in view at one moment, not how many pass in an hour.\n"
                "- Buses count as 25 people each, so sites on bus routes score high.\n"
                "- The AI misses many motorbikes in the small camera photos (see *Counting accuracy*).")

    with st.expander("Is the ranking reliable?"):
        stab = P / "stability.csv"
        if stab.exists():
            t = pd.read_csv(stab)
            st.markdown(f"- A ranking built on Tue–Thu still holds on Fri and Mon: **{t.top10_cameras_overlap.iat[0]:.0%}** "
                        f"of the top 10 sites are the same (rank correlation {t.spearman_cells.iat[0]:.2f}).")
        acc = P / "yolo_accuracy.csv"
        f = 3.53
        if acc.exists():
            a = pd.read_csv(acc)
            f = float(a[(a["group"] == "all") & (a["class"] == "motorcycle")].correction_factor.iat[0])
        wd = hourly[~hourly.is_weekend].copy()
        base = pick(sites(False), 10)
        adj = wd.assign(exposure=wd.exposure + wd.ppl_motorcycle * (f - 1)).groupby("camera").exposure.mean()
        alt = sites(False).assign(people=lambda t: t.camera.map(adj)).sort_values("people", ascending=False)
        alt = pick(alt.reset_index(drop=True), 10)
        st.markdown(f"- If we correct for the motorbikes the AI missed (× {f:.2f}), **{len(set(base.camera) & set(alt.camera))} "
                    f"of the 10** recommended weekday sites stay the same.")
    with st.expander("Counting accuracy"):
        acc = P / "yolo_accuracy.csv"
        if acc.exists():
            a = pd.read_csv(acc)
            a = a[a["group"] == "all"][["class", "manual", "yolo", "yolo_as_pct_of_manual"]]
            a.columns = ["What", "Counted by hand", "Counted by AI", "AI as % of hand count"]
            st.dataframe(a, hide_index=True)
            st.caption("22 photos counted by hand. Cars are counted well; motorbikes are under-counted; "
                       "vans are often called trucks.")
    with st.expander("Rain and air quality"):
        st.markdown(rain_summary())
    with st.expander("Data cleaning"):
        q = P / "quality_report.csv"
        if q.exists():
            st.dataframe(pd.read_csv(q), hide_index=True)
        st.caption("Thu 27 Aug 06:00–09:00 is missing for most cameras (camera outage).")
    with st.expander("Full analysis notes (team)"):
        ins = DOCS / "insights.md"
        if ins.exists():
            st.markdown(ins.read_text(encoding="utf-8"))


@st.cache_data
def rain_summary():
    w, a = E / "weather_hourly.csv", E / "air_hourly.csv"
    out = []
    if w.exists():
        w = pd.read_csv(w); w["camera"] = w.camera.astype(str)
        t = pd.to_datetime(w.time) - pd.Timedelta(hours=1)          # rain is reported at the end of the hour
        w["date"], w["hour"] = t.dt.normalize(), t.dt.hour
        x = daily.merge(w[["camera", "date", "hour", "rain_mm"]], on=["camera", "date", "hour"])
        x["exposure"] = sum(x[k] * v for k, v in OCCUPANCY.items())
        x["rel"] = x.exposure / x.groupby(["camera", "hour", "is_weekend"]).exposure.transform("mean").replace(0, np.nan)
        heavy, dry = x.loc[x.rain_mm >= 2, "rel"].mean(), x.loc[x.rain_mm < 0.5, "rel"].mean()
        out.append(f"- **Rain hardly changes the audience.** In heavy rain (≥ 2 mm/h) people in view were "
                   f"{heavy / dry - 1:+.0%} compared with dry hours, so rainy hours do not need a discount.")
    if a.exists():
        a = pd.read_csv(a)
        out.append(f"- **Air was clean this week** (median PM2.5 {a.pm25.median():.1f} µg/m³), so we could not test "
                   "whether smog keeps people indoors.")
    out.append("- **No public holiday** fell in the study week; holidays are likely closer to the weekend pattern.")
    return "\n".join(out)


nav = st.navigation([
    st.Page(page_where, title="Where to advertise", icon=":material/map:", default=True),
    st.Page(page_when, title="When to advertise", icon=":material/schedule:", url_path="when"),
    st.Page(page_detail, title="Location details", icon=":material/location_on:", url_path="location"),
    st.Page(page_about, title="About the data", icon=":material/info:", url_path="about"),
], position="top")
nav.run()
