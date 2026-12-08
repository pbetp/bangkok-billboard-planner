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
PINK, MUTED_BAR, GRAY = "#C83E75", "#F3D5E0", "#9E9E9E"   # Chula pink accent / prime time, standard hours, other sites
SEQ = ["#FBE3EC", "#F6C2D5", "#EE9BBA", "#E2729D", "#D1477A", "#A8325F", "#7A2245"]
DAY_COLOR = {"Weekday": PINK, "Weekend": "#8C8C8C"}
GROUPS = {"car": "Car passengers", "motorcycle": "Motorbike riders", "bus": "Bus passengers",
          "truck": "Van & truck", "person": "People on the street"}
GROUP_COLOR = dict(zip(GROUPS.values(), ["#5B5B5B", "#F2A600", "#DE5C8E", "#B8B8B8", "#00A888"]))
FIT = {"mass market (bus riders)": "mass-market brands (bus riders)",
       "cars: auto, finance, property": "car, finance and property brands (drivers)",
       "delivery / food apps (riders)": "delivery and food apps (motorbike riders)",
       "B2B / logistics": "trade and logistics brands",
       "retail / walk-in": "shops and restaurants (people on foot)"}
NEAR = {                                       # OpenStreetMap counts within 500 m (data/external/camera_context.csv)
    "Shopping mall": (lambda t: t.n_mall >= 1, "at least 1"),
    "BTS/MRT station": (lambda t: t.nearest_station_m <= 500, "station within 500 m"),
    "Offices": (lambda t: t.n_office >= 5, "at least 5 office buildings"),
    "Restaurants": (lambda t: t.n_food >= 20, "at least 20 restaurants or cafés"),
    "Schools": (lambda t: t.n_school >= 1, "at least 1"),
}
PEOPLE_HELP = ("Estimated number of people visible to the camera at a typical moment in the chosen hours: "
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
def sites(is_weekend, hours=(6, 21)):
    """One row per camera, best first: average people in view during `hours`, best hours, main audience."""
    _, h, _ = load()
    hd = h[(h.is_weekend == is_weekend) & h.hour.between(*hours)]
    ppl = [f"ppl_{k}" for k in OCCUPANCY]
    s = hd.groupby("camera").agg(people=("exposure", "mean"), **{c: (c, "sum") for c in ppl})
    seen = s[ppl].sum(axis=1) > 0                       # a camera can see nobody in a short time window
    share = s.loc[seen, ppl].div(s.loc[seen, ppl].sum(axis=1), axis=0)
    s["main"] = "–"
    s.loc[seen, "main"] = share.idxmax(axis=1).str[4:].map(GROUPS) + share.max(axis=1).map(lambda x: f" ({x:.0%})")
    # slots with too few photos (mostly 21:00) are only used when nothing better is in the time window
    top3 = hd.sort_values(["limited_data", "exposure"], ascending=[True, False]).groupby("camera").head(3)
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
    fig.update_yaxes(gridcolor="#EEEEEE")
    return fig


def hour_axis(fig):
    return fig.update_xaxes(tickmode="array", tickvals=list(range(6, 22, 2)),
                            ticktext=[f"{h:02d}:00" for h in range(6, 22, 2)])


def day_picker(key):
    choice = st.segmented_control("Day", ["Weekday", "Weekend"], default="Weekday", key=key)
    return (choice or "Weekday") == "Weekend"


def gmaps(lat, lon):
    return f"https://www.google.com/maps/search/?api=1&query={lat:.6f},{lon:.6f}"


def streetview(lat, lon):
    return f"https://www.google.com/maps/@?api=1&map_action=pano&viewpoint={lat:.6f},{lon:.6f}"


def map_links(label, lat, lon):
    """Two buttons that open the spot in Google Maps / Street View in a new tab."""
    st.markdown(f"**{label}**")
    with st.container(horizontal=True):
        st.link_button("Open in Google Maps", gmaps(lat, lon), icon=":material/open_in_new:")
        st.link_button("Street View", streetview(lat, lon), icon=":material/streetview:")


def clicked(event, frames):
    """Row of the point the user clicked on a map (frames = one dataframe per trace), else None."""
    pts = event.selection.points if event else []
    if not pts:
        return None
    p = pts[-1]
    return frames[p.get("curve_number", 0)].iloc[p["point_index"]]


def base_map(height, zoom=11):
    fig = go.Figure()
    fig.update_layout(map=dict(style="carto-positron", zoom=zoom, center=CENTER), height=height,
                      margin=dict(l=0, r=0, t=0, b=0), showlegend=False, uirevision="keep")   # keep zoom on rerun
    return fig


cams, hourly, daily = load()
CENTER = {"lat": float(cams.lat.median()), "lon": float(cams.lon.median())}


# ---------------------------------------------------------------- page 1: where
REC, OWN = "Recommend for me", "Pick my own"


def on_map_click():
    """Remember the clicked site; in 'Pick my own' mode a grey point adds the site and a pink one removes it."""
    pts = st.session_state.where_map.selection.points
    if not pts:
        st.session_state.where_hit = None
        return
    p = pts[-1]
    cam = st.session_state.where_traces[p.get("curve_number", 0)][p["point_index"]]
    st.session_state.where_hit = cam
    if st.session_state.get("mode_where") == OWN:
        mine = list(st.session_state.get("mine_where", []))
        st.session_state.mine_where = [c for c in mine if c != cam] if cam in mine else mine + [cam]


def page_where():
    st.title("Where should your billboards go?")
    st.markdown("We counted the cars, motorbikes, buses and people in **61,000 photos from 100 Bangkok traffic "
                "cameras** (25–31 Aug 2026) and estimated how many people would see a billboard at each spot.")
    st.session_state.mine_where = st.session_state.get("mine_where", [])   # keep your picks when you switch modes
    own = st.session_state.get("mode_where") == OWN
    c1, c2, c3 = st.columns([1, 0.9, 2.4], vertical_alignment="bottom")
    n = c1.segmented_control("Number of billboards", [3, 5, 10, 15], default=10, key="n_where", disabled=own) or 10
    with c2:
        is_we = day_picker("day_where")
    hours = c3.slider("Time of day", min_value=6, max_value=21, value=(6, 21), format="%02d:00", key="hours_where",
                      help="Drag both ends to pick the hours your ad runs. The cameras recorded 06:00–21:00 only.")
    m1, m2 = st.columns([1, 3.3], vertical_alignment="bottom")
    own = (m1.segmented_control("Sites", [REC, OWN], default=REC, key="mode_where") or REC) == OWN
    names = cams.set_index("camera").label.to_dict()
    near = []
    if own:
        m2.multiselect("Your sites", sorted(names, key=names.get), format_func=names.get, key="mine_where",
                       placeholder="Search a place, or click grey points on the map")
    else:
        near = m2.pills("Only sites near… (optional)", list(NEAR), selection_mode="multi", key="near_where",
                        help="From OpenStreetMap, within 500 m of the camera: " + "; ".join(
                            f"{k.lower()}: {v[1]}" for k, v in NEAR.items()) + ". Pick several to need all of them.")

    s = sites(is_we, hours)
    day = "weekend" if is_we else "weekday"
    when = "all day (06:00–21:00)" if hours == (6, 21) else f"{hours[0]:02d}:00–{hours[1]:02d}:59"
    ok = np.logical_and.reduce([NEAR[k][0](s) for k in near]) if near else np.ones(len(s), bool)
    if own:
        plan = s[s.camera.isin(st.session_state.mine_where)].reset_index(drop=True)
        plan["pick"] = plan["rank"]
        k = len(plan)
        st.markdown((f"**Your {'site' if k == 1 else f'{k} sites'} on a {day}, {when}.** " if k else
                     f"**Pick your own sites for a {day}, {when}.** ")
                    + "The number on each site is its rank out of 100 at this time.")
    else:
        plan = pick(s[ok].reset_index(drop=True), n)
        where = f", near {' + '.join(k if '/' in k else k.lower() for k in near)}" if near else ""
        st.markdown(f"**Best sites on a {day}, {when}{where}.** "
                    + (f"{ok.sum()} of 100 sites match. " if near else "")
                    + "Drag the time slider to see how the ranking moves.")
        if plan.empty:
            st.info("No site matches all of these. Remove one of the *near* choices.", icon=":material/search_off:")
            return

    k1, k2, k3 = st.columns(3)                  # always drawn, so the map below doesn't jump when you add a site
    these = {0: "your sites", 1: "this site"}.get(len(plan), f"these {len(plan)} sites")
    k1.metric(f"Viewers {these} reach", f"{plan.people.sum() / s.people.sum():.0%}" if len(plan) else "–",
              help="Share of all people in view at the 100 cameras.", border=True)
    k2.metric("Average people in view at a picked site", f"{plan.people.mean():.0f}" if len(plan) else "–",
              help=PEOPLE_HELP, border=True)
    top_fit = plan.fit.value_counts()
    k3.metric(f"Sites best for {FIT[top_fit.index[0]].split(' (')[0]}" if len(plan) else "Best for",
              f"{top_fit.iat[0]} of {len(plan)}" if len(plan) else "–",
              help="Based on who is in view at each site's best hours.", border=True)

    left, right = st.columns([0.85, 1.15], gap="medium")
    with left:
        fig = base_map(520)
        fig.add_trace(go.Scattermap(lat=s.lat, lon=s.lon, mode="markers", hovertext=s.label, hoverinfo="text",
                                    marker=dict(size=9 if own else 7, color=GRAY, opacity=np.where(ok, 0.6, 0.15))))
        fig.add_trace(go.Scattermap(lat=plan.lat, lon=plan.lon, mode="markers+text",
                                    marker=dict(size=17, color=PINK), text=plan.pick.astype(str),
                                    textposition="top right", textfont=dict(size=15, color=PINK),
                                    hovertext=plan.pick.astype(str) + ". " + plan.label, hoverinfo="text"))
        st.session_state.where_traces = [list(s.camera), list(plan.camera)]
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key="where_map",
                        on_select=on_map_click, selection_mode="points")
        hit = s[s.camera == st.session_state.get("where_hit")]
        if own:
            st.caption("Pink = your sites (number = rank out of 100) · **click a grey point to add it, "
                       "a pink one to remove it**")
        else:
            st.caption("Pink = recommended site (number = rank) · grey = other cameras"
                       + (" (faded = not near your choice)" if near else "")
                       + " · **click a point** to open it in Google Maps")
        if not hit.empty:
            map_links(hit.label.iat[0], hit.lat.iat[0], hit.lon.iat[0])
    with right:
        if plan.empty:
            st.info("Click grey points on the map, or search for places above, to add your billboard sites.",
                    icon=":material/add_location_alt:")
            return
        st.dataframe(
            plan.assign(gmap=[gmaps(a, b) for a, b in zip(plan.lat, plan.lon)])[
                ["pick", "label", "people", "best_hours", "main", "gmap"]], hide_index=True, width="stretch",
            height=min(38 + 35 * len(plan), 560),
            column_config={
                "pick": st.column_config.NumberColumn("Rank" if own else "#", width="small",
                                                      help="Rank out of 100 at this time." if own else None),
                "label": st.column_config.TextColumn("Location", width="medium"),
                "people": st.column_config.ProgressColumn("People in view", format="%.0f", min_value=0,
                                                          max_value=float(s.people.max()), help=PEOPLE_HELP),
                "best_hours": st.column_config.TextColumn("Best hours", help="The 3 busiest hours at this site."),
                "main": st.column_config.TextColumn("Largest audience"),
                "gmap": st.column_config.LinkColumn("Map", display_text=":material/open_in_new:", width="small",
                                                    help="Open in Google Maps (new tab)"),
            })
    if own:
        d = np.hypot((plan.lat.to_numpy()[:, None] - plan.lat.to_numpy()) * 111,
                     (plan.lon.to_numpy()[:, None] - plan.lon.to_numpy()) * 108)
        close = int((d[np.triu_indices(len(plan), 1)] < MIN_KM).sum())
        if close:
            st.warning(f"{close} pair{'s' if close > 1 else ''} of your sites {'are' if close > 1 else 'is'} less "
                       f"than {MIN_KM:g} km apart, so they may reach the same crowd.", icon=":material/warning:")
        st.markdown(f"Numbers are for a typical {day}, {when}. See any site on **Location details**.")
    else:
        st.markdown(f"Picked sites are at least **{MIN_KM:g} km apart**, so two billboards don't reach the same "
                    f"crowd. Numbers are for a typical {day}, {when}. See any site on **Location details**.")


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
    fig = px.bar(df, x="hour", y="people", color="slot", color_discrete_map={"Prime time": PINK, "Standard": MUTED_BAR},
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
    ev = left.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key="when_map",
                           on_select="rerun", selection_mode="points")
    with right:
        hit = clicked(ev, [now])
        if hit is not None:
            map_links(hit.label, hit.lat, hit.lon)
            st.divider()
        st.markdown(f"**Busiest sites at {hour:02d}:00**")
        for i, r in enumerate(now.head(5).itertuples(), 1):
            st.markdown(f"{i}. {r.label}  \n<span style='color:#777777'>{r.exposure:.0f} people in view</span>",
                        unsafe_allow_html=True)

    st.subheader("Does rain change the audience?")
    rain = rain_bands()
    if rain is not None:
        left, right = st.columns([1.3, 1], gap="large", vertical_alignment="center")
        fig = px.bar(rain, x="band", y="pct", text=rain.pct.map(lambda v: f"{v:.0f}%"),
                     color="band", color_discrete_sequence=[MUTED_BAR, "#E2729D", PINK],
                     hover_data={"hours": ":,", "band": False, "pct": False},
                     labels={"pct": "People in view (dry hours = 100%)", "hours": "Camera-hours"})
        fig.add_hline(y=100, line_dash="dot", line_color=GRAY)
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig = clean_fig(fig, 280).update_layout(showlegend=False, bargap=0.45)
        left.plotly_chart(fig.update_yaxes(range=[0, 120]), width="stretch", config={"displayModeBar": False})
        heavy = rain.pct.iat[-1] - 100
        right.markdown(f"**No: rainy hours keep their audience.** In heavy rain the number of people in view was "
                       f"**{heavy:+.0f}%** compared with a dry hour at the same site and time, so rainy hours "
                       "don't need a discount.\n\n"
                       f"Air was clean this week (median PM2.5 {air_median():.1f} µg/m³), and no public holiday fell "
                       "in the study week.")
        right.caption("Hourly rain and PM2.5 from Open-Meteo for each camera; holidays from Wikipedia.")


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
        with st.container(horizontal=True):
            st.link_button("Open in Google Maps", gmaps(r.lat, r.lon), icon=":material/open_in_new:")
            st.link_button("Street View", streetview(r.lat, r.lon), icon=":material/streetview:")
        fig = base_map(230, zoom=13).update_layout(map_center={"lat": r.lat, "lon": r.lon})
        fig.add_trace(go.Scattermap(lat=[r.lat], lon=[r.lon], mode="markers", marker=dict(size=16, color=PINK),
                                    hovertext=[r.label], hoverinfo="text"))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------- page 4: about
def page_about():
    st.title("About the data")
    st.markdown("Bangkok's traffic cameras (BMA CCTV) take a photo about every 10 minutes. We used **61,319 photos "
                "from 100 cameras**, 25–31 August 2026, 06:00–21:00.")
    st.graphviz_chart("""digraph { rankdir=LR; bgcolor="transparent";
      node [shape=box, style="rounded,filled", fillcolor="#FFE5E5", color="#E8A0A0", fontcolor="#333333", fontname="Helvetica", fontsize=12];
      edge [color="#999999"];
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
def rain_bands():
    """People in view in dry / light-rain / heavy-rain hours, relative to the same site, hour and day type."""
    f = E / "weather_hourly.csv"
    if not f.exists():
        return None
    w = pd.read_csv(f); w["camera"] = w.camera.astype(str)
    t = pd.to_datetime(w.time) - pd.Timedelta(hours=1)          # rain is reported at the end of the hour
    w["date"], w["hour"] = t.dt.normalize(), t.dt.hour
    x = daily.merge(w[["camera", "date", "hour", "rain_mm"]], on=["camera", "date", "hour"])
    x["exposure"] = sum(x[k] * v for k, v in OCCUPANCY.items())
    x["rel"] = x.exposure / x.groupby(["camera", "hour", "is_weekend"]).exposure.transform("mean").replace(0, np.nan)
    x["band"] = pd.cut(x.rain_mm, [-1, 0.5, 2, np.inf], right=False,
                       labels=["Dry (< 0.5 mm/h)", "Light rain (0.5–2 mm/h)", "Heavy rain (≥ 2 mm/h)"])
    r = x.groupby("band", observed=True).agg(rel=("rel", "mean"), hours=("rel", "size")).reset_index()
    r["pct"] = r.rel / r.rel.iat[0] * 100
    return r


@st.cache_data
def air_median():
    f = E / "air_hourly.csv"
    return float(pd.read_csv(f).pm25.median()) if f.exists() else float("nan")


PAGES = [
    st.Page(page_where, title="Where to advertise", icon=":material/map:", default=True),
    st.Page(page_when, title="When to advertise", icon=":material/schedule:", url_path="when"),
    st.Page(page_detail, title="Location details", icon=":material/location_on:", url_path="location"),
    st.Page(page_about, title="About the data", icon=":material/info:", url_path="about"),
]
nav = st.navigation(PAGES, position="hidden")
# Pink left menu like the Chula registration site, with big easy-to-click buttons
st.html("""<style>
.st-key-mainnav { gap: 0.5rem; }
.st-key-mainnav a { min-height: 54px; justify-content: flex-start; padding-left: 1rem; border-radius: 0.4rem;
                    background: #FFFFFF; border: 1px solid #F0AFAF; transition: background 150ms; }
.st-key-mainnav a:hover { background: #FFE5E5; border-color: #DE5C8E; }
.st-key-mainnav a p, .st-key-mainnav a span { font-size: 1.08rem !important; font-weight: 600; color: #333333; }
.st-key-mainnav .st-key-nav_%(cur)d a { background: #C83E75; border-color: #A8325F; }
.st-key-mainnav .st-key-nav_%(cur)d a p, .st-key-mainnav .st-key-nav_%(cur)d a span { color: #FFFFFF !important; }
.st-key-brand p { font-family: 'Times New Roman', serif; line-height: 1.3; margin: 0; }
</style>""" % {"cur": [pg.title for pg in PAGES].index(nav.title)})
with st.sidebar:
    with st.container(key="brand"):
        st.markdown("<span style='font-size:1.35rem;font-weight:700'>Bangkok Billboard Planner</span><br>"
                    "<span style='font-size:0.95rem'>2190513 Data Science · Chulalongkorn University</span>",
                    unsafe_allow_html=True)
    st.divider()
    with st.container(key="mainnav"):
        for i, pg in enumerate(PAGES):
            with st.container(key=f"nav_{i}"):
                st.page_link(pg, width="stretch")
    st.divider()
    st.caption("100 BMA traffic cameras · 25–31 Aug 2026 · 06:00–21:00")
nav.run()
