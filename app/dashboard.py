"""Person 4 – Streamlit dashboard.   Run:  streamlit run app/dashboard.py   (or: python main.py dashboard)

Works BEFORE the team's data exists: if data/processed/hourly_avg.csv is missing, it shows DEMO numbers
(real camera locations, made-up counts) with a 🚧 banner. When persons 1–3 push their files, it switches
to real data automatically — no code change needed.

Files it reads (all optional except the camera list):
  data/raw/cctv_info.csv              real 100 cameras (course Drive)          ← already in repo
  data/processed/hourly_avg.csv       person 2: camera × is_weekend × hour     ← main data
  data/processed/quality_report.csv   person 2
  data/processed/manual_count.csv     person 1
  data/processed/stability.csv        person 3
  data/processed/camera_summary.csv   person 3 (clusters)
  docs/insights.md                    person 3
"""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RAW, P, DOCS = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "docs"
st.set_page_config(page_title="Bangkok Billboard Planner", page_icon="🪧", layout="wide")

# people per vehicle – person 3 should replace with a sourced number
OCCUPANCY = {"car": 1.5, "motorcycle": 1.3, "bus": 25.0, "truck": 1.2, "person": 1.0}
TYPES = list(OCCUPANCY)
METRICS = {
    "👀 คนที่เห็นป้าย (ประมาณ)": "exposure",
    "🚗 รถทั้งหมด": "vehicles",
    "🚙 รถยนต์": "car",
    "🏍️ มอเตอร์ไซค์": "motorcycle",
    "🚌 รถเมล์": "bus",
    "🚚 รถบรรทุก": "truck",
    "🚶 คนเดินเท้า": "person",
}
HOURS = list(range(6, 22))
CENTER = {"lat": 13.762, "lon": 100.53}


# ---------------------------------------------------------------- data
@st.cache_data
def load_cameras() -> pd.DataFrame:
    for f in (P / "cameras.csv", RAW / "cctv_info.csv"):
        if f.exists():
            c = pd.read_csv(f)
            break
    else:
        st.error("ไม่พบรายชื่อกล้อง (data/raw/cctv_info.csv)"); st.stop()
    if "camera_id" in c:  # raw course file
        en = c.location_en.astype(str)
        name = en.where(~en.str.contains("connect BMAcctv|nan", case=False), c.location.astype(str))
        c = pd.DataFrame({"camera": c.camera_id.astype(str), "name": name, "name_th": c.location,
                          "lat": c.latitude, "lon": c.longitude})
    c["camera"] = c.camera.astype(str)
    if "name_th" not in c:
        c["name_th"] = c["name"]
    # a few cameras share the same English name -> make labels unique
    dup = c.name.duplicated(keep=False)
    c.loc[dup, "name"] = c.loc[dup, "name"] + " (#" + c.loc[dup, "camera"] + ")"
    return c


@st.cache_data
def demo_hourly(cams: pd.DataFrame) -> pd.DataFrame:
    """Made-up counts with realistic shapes (morning / evening / all-day cameras) – placeholder only."""
    rng = np.random.default_rng(7)
    rows = []
    for i, cam in enumerate(cams.camera):
        kind, size = i % 3, rng.gamma(3, 4)
        mix = rng.uniform([.15, 0, .05, 0], [.6, .08, .25, .3])
        for we in (False, True):
            for h in HOURS:
                shape = {0: np.exp(-((h - 8) ** 2) / 4), 1: np.exp(-((h - 17.5) ** 2) / 5), 2: 0.7}[kind]
                lvl = size * (0.35 + shape) * (0.75 if we else 1.0) * rng.uniform(.9, 1.1)
                rows.append(dict(camera=cam, is_weekend=we, hour=h, car=lvl, motorcycle=lvl * mix[0],
                                 bus=lvl * mix[1], truck=lvl * mix[2], person=lvl * mix[3]))
    return pd.DataFrame(rows)


@st.cache_data
def load_hourly(cams: pd.DataFrame):
    f = P / "hourly_avg.csv"
    if f.exists():
        h, demo = pd.read_csv(f), False
        h["camera"] = h.camera.astype(str)
    else:
        h, demo = demo_hourly(cams), True
    h["is_weekend"] = h.is_weekend.astype(str).str.lower().isin(["true", "1"])
    h["vehicles"] = h[["car", "motorcycle", "bus", "truck"]].sum(axis=1)
    h["exposure"] = sum(h[k] * v for k, v in OCCUPANCY.items())
    return h.merge(cams, on="camera", how="inner"), demo


def optional(name):
    f = P / name
    return pd.read_csv(f) if f.exists() else None


def waiting(what, who):
    st.info(f"⏳ รอข้อมูล **{what}** จาก{who} — ส่วนนี้จะขึ้นเองเมื่อไฟล์อยู่ใน repo", icon="🧩")


def bangkok_map(df, size_col, height=620, highlight=None):
    fig = px.scatter_map(df, lat="lat", lon="lon", size=size_col, color=size_col, size_max=38,
                         color_continuous_scale="YlOrRd", hover_name="name",
                         hover_data={"name_th": True, size_col: ":.1f", "lat": False, "lon": False},
                         zoom=11, center=CENTER, height=height, map_style="carto-positron")
    if highlight is not None and len(highlight):
        fig.add_trace(go.Scattermap(
            lat=highlight.lat, lon=highlight.lon, mode="markers+text",
            marker=dict(size=14, color="#1f4e79"), text=[f"#{i + 1}" for i in range(len(highlight))],
            textposition="top right", textfont=dict(size=15, color="#1f4e79"),
            hovertext=highlight.name, hoverinfo="text", showlegend=False))
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), coloraxis_colorbar=dict(title=""))
    return fig


cams = load_cameras()
hourly, DEMO = load_hourly(cams)

# ---------------------------------------------------------------- sidebar
st.sidebar.title("🪧 Billboard Planner")
st.sidebar.caption("กล้อง CCTV กทม. 100 จุด · 25–31 ส.ค. 2026 · 06:00–21:00")
page = st.sidebar.radio("หน้า", ["🗺️ แผนที่ตามเวลา", "📈 ช่วงเวลา", "📍 รายจุด", "🪧 แนะนำจุดติดป้าย", "ℹ️ ข้อมูล & วิธีการ"])
day = st.sidebar.radio("วัน", ["วันธรรมดา", "เสาร์–อาทิตย์"], horizontal=True)
metric_label = st.sidebar.selectbox("วัดด้วย", list(METRICS))
metric = METRICS[metric_label]
unit = metric_label.split(" ", 1)[1]
is_we = day != "วันธรรมดา"
d = hourly[hourly.is_weekend == is_we]

if DEMO:
    st.warning("**ข้อมูลตัวอย่าง** — ตำแหน่งกล้องเป็นของจริง แต่ตัวเลขยังเป็นค่าสมมติ "
               "จนกว่าจะมีไฟล์ `data/processed/hourly_avg.csv` จากคนที่ 2", icon="🚧")

# ---------------------------------------------------------------- 1. map by hour (main page)
if page == "🗺️ แผนที่ตามเวลา":
    st.title("ช่วงเวลานี้ จุดไหนคนผ่านเยอะที่สุด?")
    mode = st.radio("โหมด", ["เลือกชั่วโมง", "▶ เล่นทั้งวัน"], horizontal=True, label_visibility="collapsed")

    if mode == "เลือกชั่วโมง":
        hour = st.select_slider("เวลา", options=HOURS, value=8, format_func=lambda h: f"{h:02d}:00–{h:02d}:59")
        now = d[d.hour == hour].sort_values(metric, ascending=False)
        left, right = st.columns([2.2, 1])
        with left:
            st.plotly_chart(bangkok_map(now, metric, highlight=now.head(3)), width="stretch")
            st.caption("จุดใหญ่/แดง = เยอะ · ป้าย #1–#3 = อันดับสูงสุดของชั่วโมงนี้")
        with right:
            best = now.iloc[0]
            st.metric(f"🥇 อันดับ 1 ตอน {hour:02d}:00", f"{best[metric]:.1f}", unit, delta_color="off")
            st.markdown(f"**{best['name_th']}**  \n{best['name']}")
            if hour > 6:
                prev = d[d.hour == hour - 1][metric].sum()
                st.metric("รวมทั้งเมือง เทียบชั่วโมงก่อน", f"{now[metric].sum():,.0f}",
                          f"{now[metric].sum() / prev - 1:+.0%}")
            st.markdown("**Top 10 ชั่วโมงนี้**")
            t10 = now.head(10).iloc[::-1]
            fig = px.bar(t10, x=metric, y="name", orientation="h", height=380, color=metric,
                         color_continuous_scale="YlOrRd", hover_data={"name_th": True})
            fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), yaxis_title="", xaxis_title="",
                              coloraxis_showscale=False)
            st.plotly_chart(fig, width="stretch")
    else:
        anim = d.sort_values("hour").copy()
        anim["เวลา"] = anim.hour.map(lambda h: f"{h:02d}:00")
        fig = px.scatter_map(anim, lat="lat", lon="lon", size=metric, color=metric, animation_frame="เวลา",
                             size_max=38, range_color=(0, anim[metric].quantile(0.98)), hover_name="name",
                             color_continuous_scale="YlOrRd", zoom=11, center=CENTER, height=650,
                             map_style="carto-positron")
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), coloraxis_colorbar=dict(title=""))
        st.plotly_chart(fig, width="stretch")
        peak = d.groupby("hour")[metric].sum()
        st.caption(f"กด ▶ ใต้แผนที่ · ทั้งเมืองพีคตอน **{peak.idxmax():02d}:00** · เงียบสุด **{peak.idxmin():02d}:00**")

# ---------------------------------------------------------------- 2. time patterns
elif page == "📈 ช่วงเวลา":
    st.title("ทั้งวันเป็นยังไง")
    both = hourly.groupby(["is_weekend", "hour"])[metric].sum().reset_index()
    both["วัน"] = both.is_weekend.map({False: "วันธรรมดา", True: "เสาร์–อาทิตย์"})
    st.plotly_chart(px.line(both, x="hour", y=metric, color="วัน", markers=True,
                            title=f"{unit} รวมทุกจุด แยกตามชั่วโมง"), width="stretch")
    st.subheader(f"Heatmap: จุด × ชั่วโมง ({day})")
    n = st.slider("แสดงกี่จุด (เรียงจากมากไปน้อย)", 10, 100, 30, 10)
    order = d.groupby("name")[metric].sum().nlargest(n).index
    piv = d[d.name.isin(order)].pivot_table(index="name", columns="hour", values=metric).loc[order]
    st.plotly_chart(px.imshow(piv, aspect="auto", color_continuous_scale="YlOrRd", height=max(420, 20 * n),
                              labels=dict(x="ชั่วโมง", y="", color="")), width="stretch")
    st.subheader("กลุ่มของจุด (พีคเช้า / พีคเย็น / ทั้งวัน)")
    clusters = optional("camera_summary.csv")
    if clusters is None:
        waiting("การแบ่งกลุ่มกล้อง (KMeans)", "คนที่ 3")
    else:
        clusters["camera"] = clusters.camera.astype(str)
        cl = clusters[["camera", "cluster_name"]].merge(cams, on="camera")
        st.plotly_chart(px.scatter_map(cl, lat="lat", lon="lon", color="cluster_name", hover_name="name",
                                       zoom=11, center=CENTER, height=500, map_style="carto-positron"),
                        width="stretch")

# ---------------------------------------------------------------- 3. one camera
elif page == "📍 รายจุด":
    st.title("ดูทีละจุด")
    names = list(d.groupby("name")[metric].sum().sort_values(ascending=False).index)
    cam = st.selectbox("เลือกจุด (เรียงจากมากไปน้อย)", names)
    one = hourly[hourly.name == cam]
    mine = one[one.is_weekend == is_we]
    c1, c2 = st.columns([1, 2])
    with c1:
        info = one.iloc[0]
        st.markdown(f"**{info['name_th']}**  \n{info['name']}")
        st.plotly_chart(bangkok_map(one.drop_duplicates("camera").assign(s=1.0), "s", height=260), width="stretch")
        st.metric("อันดับทั้งวัน", f"#{names.index(cam) + 1} / {len(names)}")
        st.metric("ชั่วโมงที่ดีที่สุด", f"{int(mine.set_index('hour')[metric].idxmax()):02d}:00")
    with c2:
        mix = mine.melt(id_vars="hour", value_vars=TYPES, var_name="ประเภท", value_name="จำนวน")
        st.plotly_chart(px.area(mix, x="hour", y="จำนวน", color="ประเภท", height=330,
                                title=f"ใครผ่านจุดนี้ แต่ละชั่วโมง ({day})"), width="stretch")
        wk = one.groupby(["is_weekend", "hour"])[metric].mean().reset_index()
        wk["วัน"] = wk.is_weekend.map({False: "วันธรรมดา", True: "เสาร์–อาทิตย์"})
        st.plotly_chart(px.line(wk, x="hour", y=metric, color="วัน", markers=True, height=300,
                                title="วันธรรมดา vs เสาร์–อาทิตย์"), width="stretch")
    st.subheader("ตัวอย่างภาพจากกล้อง")
    img = ROOT / "data" / "samples" / f"{info['camera']}.jpg"
    if img.exists():
        st.image(str(img), caption="กรอบ = สิ่งที่ YOLO ตรวจเจอ")
    else:
        waiting("รูปตัวอย่าง + กรอบ YOLO", f"คนที่ 1 (ใส่ไว้ที่ data/samples/{info['camera']}.jpg)")

# ---------------------------------------------------------------- 4. planner
elif page == "🪧 แนะนำจุดติดป้าย":
    st.title("ถ้ามีป้าย N อัน ควรติดตรงไหน ขายช่วงไหน")
    a, b, c = st.columns(3)
    n_signs = a.number_input("จำนวนป้าย", 1, 30, 10)
    min_km = b.slider("ป้ายห่างกันอย่างน้อย (กม.)", 0.0, 3.0, 1.0, 0.5,
                      help="กันไม่ให้ติดป้ายซ้ำจุดใกล้ ๆ กัน ซึ่งคนดูกลุ่มเดียวกัน")
    hrs = c.slider("ช่วงเวลาที่สนใจ", 6, 21, (6, 21))
    dd = d[d.hour.between(*hrs)]
    score = (dd.groupby(["camera", "name", "name_th", "lat", "lon"])[metric].sum()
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
    plan["ช่วงขายแพงสุด"] = plan.camera.map(top_h)
    plan.insert(0, "อันดับ", range(1, len(plan) + 1))
    k1, k2 = st.columns(2)
    k1.metric(f"{len(plan)} ป้ายนี้ครอบคลุม", f"{plan[metric].sum() / score[metric].sum():.0%}", f"ของ{unit}ทั้งหมด",
              delta_color="off")
    k2.metric("เลือกจาก", f"{len(score)} จุด")
    left, right = st.columns([1.3, 1])
    left.plotly_chart(bangkok_map(plan, metric, height=520, highlight=plan), width="stretch")
    right.dataframe(plan[["อันดับ", "name_th", metric, "ช่วงขายแพงสุด"]].round(1), hide_index=True,
                    width="stretch", height=520)
    st.subheader("ควรขายโฆษณาให้ใคร (ตามประเภทรถที่ผ่าน)")
    waiting("กลุ่มเป้าหมายตามช่วงเวลา (สัดส่วนมอไซค์ / รถเมล์ / รถบรรทุก)", "คนที่ 3")

# ---------------------------------------------------------------- 5. data & method
else:
    st.title("ข้อมูล & วิธีการ")
    st.graphviz_chart("""digraph { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#fff4e6"];
      img [label="① รูป CCTV 61k\\n100 จุด"]; yolo [label="YOLO นับรถ/คน\\n+ วัดคุณภาพภาพ"];
      clean [label="② Clean\\nตัดรูปมืด/ค้าง/ซ้ำ\\nเฉลี่ยทุกวัน"]; ext [label="Web scraping\\nฝน · PM2.5 · OSM · วันหยุด"];
      ds [label="③ Analysis\\nคะแนน · อันดับ · กลุ่ม · planner"]; app [label="④ Dashboard"];
      img->yolo->clean->ds->app; ext->ds }""")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("คุณภาพข้อมูล")
        q = optional("quality_report.csv")
        if q is not None: st.dataframe(q, hide_index=True)
        else: waiting("quality report", "คนที่ 2")
        st.subheader("ความแม่นของ YOLO (นับมือเทียบ)")
        m = optional("manual_count.csv")
        if m is not None: st.dataframe(m, hide_index=True)
        else: waiting("ผลนับรถด้วยมือ", "คนที่ 1")
    with c2:
        st.subheader("อันดับนิ่งไหม (อ.–พฤ. → ศ./จ.)")
        s = optional("stability.csv")
        if s is not None: st.dataframe(s, hide_index=True)
        else: waiting("stability check", "คนที่ 3")
        st.subheader("สมมติฐาน: คนต่อคัน")
        st.dataframe(pd.DataFrame({"ประเภท": TYPES, "คน/คัน": [OCCUPANCY[t] for t in TYPES]}), hide_index=True)
    st.subheader("Insights")
    ins = DOCS / "insights.md"
    if ins.exists(): st.markdown(ins.read_text())
    else: waiting("insights", "คนที่ 3")
    st.subheader("ข้อจำกัด")
    st.markdown("- ข้อมูล 1 สัปดาห์ (25–31 ส.ค.) ไม่มีช่วงกลางคืน\n- YOLO นับรถไกล ๆ / มอไซค์ ขาด\n"
                "- 'คนที่เห็นป้าย' เป็นค่าประมาณจากจำนวนรถ × คนต่อคัน")
