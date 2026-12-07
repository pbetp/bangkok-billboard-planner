"""Person 2 – Web scraping / APIs (separate from Data Engineering, as the brief requires).
Needs data/processed/cameras.csv (from 01) for camera coordinates.
Sources:
 1. Open-Meteo historical weather API – hourly rain, temperature, cloud at every camera
 2. Open-Meteo air-quality API       – hourly PM2.5 at every camera
 3. OpenStreetMap Overpass API       – malls, offices, schools, food, BTS/MRT stations near each camera
 4. Wikipedia (HTML table)          – Thai public holidays 2026 (Nager.Date has no Thai data)
Every raw API response is saved in data/external/raw/ (proof of the scraping, and a cache:
re-running reads the saved file instead of calling the API again; delete it to fetch fresh data).
"""
import io
import json
import re
import sys
from pathlib import Path
import time
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
P, E = ROOT / "data" / "processed", ROOT / "data" / "external"
RAW_E = E / "raw"
RAW_E.mkdir(parents=True, exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8")
START, END = "2026-08-25", "2026-08-31"
RADIUS_M = 500
UA = {"User-Agent": "2190513-student-project (Chulalongkorn)"}


def get(url, **kw):
    for i in range(4):
        try:
            r = requests.get(url, headers=UA, timeout=120, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            print("  retry", i + 1, e)
            time.sleep(5 * (i + 1))
    raise RuntimeError(url)


def get_json(name, url, **kw):
    """Call the API once and keep the raw response in data/external/raw/<name>.json."""
    f = RAW_E / f"{name}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    data = get(url, **kw).json()
    f.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print("  saved", f.relative_to(ROOT))
    return data


def open_meteo(name, url, cams, hourly_vars, rename):
    out = []
    for i in range(0, len(cams), 50):  # several locations per request
        chunk = cams.iloc[i:i + 50]
        r = get_json(f"{name}_{i // 50 + 1}", url, params={"latitude": ",".join(chunk.lat.round(5).astype(str)),
                             "longitude": ",".join(chunk.lon.round(5).astype(str)),
                             "start_date": START, "end_date": END,
                             "hourly": ",".join(hourly_vars), "timezone": "Asia/Bangkok"})
        r = r if isinstance(r, list) else [r]
        for cam, loc in zip(chunk.camera, r):
            d = pd.DataFrame(loc["hourly"]).rename(columns=rename)
            d.insert(0, "camera", cam)
            out.append(d)
    return pd.concat(out)


def weather(cams):
    d = open_meteo("open_meteo_weather", "https://archive-api.open-meteo.com/v1/archive", cams,
                   ["precipitation", "temperature_2m", "cloud_cover"],
                   {"precipitation": "rain_mm", "temperature_2m": "temp_c", "cloud_cover": "cloud_pct"})
    d.to_csv(E / "weather_hourly.csv", index=False); print("weather:", d.shape)


def air(cams):
    d = open_meteo("open_meteo_air", "https://air-quality-api.open-meteo.com/v1/air-quality", cams,
                   ["pm2_5"], {"pm2_5": "pm25"})
    d.to_csv(E / "air_hourly.csv", index=False); print("air:", d.shape)


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371000 * 2 * np.arcsin(np.sqrt(a))


def osm(cams):
    pad = 0.02
    bbox = f"{cams.lat.min()-pad},{cams.lon.min()-pad},{cams.lat.max()+pad},{cams.lon.max()+pad}"
    q = f"""[out:json][timeout:180];
    (
      nwr["shop"="mall"]({bbox}); nwr["shop"="department_store"]({bbox});
      nwr["office"]({bbox}); nwr["building"="office"]({bbox});
      nwr["amenity"~"^(school|university|college)$"]({bbox});
      nwr["amenity"~"^(restaurant|cafe|fast_food)$"]({bbox});
      nwr["railway"="station"]["station"~"subway|light_rail|monorail"]({bbox});
      nwr["public_transport"="station"]["train"!="yes"]({bbox});
      nwr["highway"="bus_stop"]({bbox});
      nwr["advertising"~"^(billboard|screen)$"]({bbox});
    );
    out center tags;"""
    els = get_json("osm_overpass", "https://overpass-api.de/api/interpreter", params={"data": q})["elements"]
    rows = []
    for e in els:
        t = e.get("tags", {})
        lat = e.get("lat", e.get("center", {}).get("lat")); lon = e.get("lon", e.get("center", {}).get("lon"))
        if lat is None:
            continue
        if t.get("advertising") in ("billboard", "screen"): k = "billboard"  # existing competition
        elif t.get("shop") in ("mall", "department_store"): k = "mall"
        elif "office" in t or t.get("building") == "office": k = "office"
        elif t.get("amenity") in ("school", "university", "college"): k = "school"
        elif t.get("amenity") in ("restaurant", "cafe", "fast_food"): k = "food"
        elif t.get("highway") == "bus_stop": k = "bus_stop"
        else: k = "station"
        rows.append({"kind": k, "name": t.get("name:en", t.get("name", "")), "lat": lat, "lon": lon})
    pois = pd.DataFrame(rows)
    pois.to_csv(E / "osm_pois.csv", index=False)
    print("osm pois:", pois.kind.value_counts().to_dict())

    ctx = []
    for c in cams.itertuples():
        d = haversine(c.lat, c.lon, pois.lat.values, pois.lon.values)
        row = {"camera": c.camera}
        for k in ["mall", "office", "school", "food", "station", "bus_stop", "billboard"]:
            row[f"n_{k}"] = int(((pois.kind == k).values & (d <= RADIUS_M)).sum())
        st = d[(pois.kind == "station").values]
        row["nearest_station_m"] = float(st.min()) if len(st) else np.nan
        ctx.append(row)
    cols = ["camera", "n_mall", "n_office", "n_school", "n_food", "n_station", "n_bus_stop",
            "nearest_station_m", "n_billboard"]  # README contract order, then our extra column
    pd.DataFrame(ctx)[cols].to_csv(E / "camera_context.csv", index=False); print("camera context written")


def holidays():
    """Thai public holidays 2026, scraped from the HTML table on Wikipedia's 'Public holidays in Thailand'.
    (Nager.Date, the first choice, has no data for Thailand: it answers 204 No Content.)
    Only fixed-date holidays get a date; lunar ones ('Full moon, ...') change every year and are skipped."""
    page = get_json("wikipedia_thai_holidays", "https://en.wikipedia.org/w/api.php",
                    params={"action": "parse", "page": "Public holidays in Thailand", "prop": "text",
                            "format": "json", "formatversion": 2})
    table = pd.read_html(io.StringIO(page["parse"]["text"]))[0]  # first table = public holidays
    rows = []
    for r in table.itertuples(index=False):
        m = re.fullmatch(r"(\d{1,2})(?:–(\d{1,2}))? ([A-Z][a-z]+)", str(r.Date).strip())  # "6 April", "13–15 April"
        if not m:
            continue
        first, last, month = int(m.group(1)), int(m.group(2) or m.group(1)), m.group(3)
        for day in range(first, last + 1):
            rows.append({"date": pd.to_datetime(f"{day} {month} 2026", format="%d %B %Y").date(),
                         "name": re.sub(r"\[\d+\]", "", r.Name).strip(),
                         "name_th": str(r[2]).split(" (")[0]})
    d = pd.DataFrame(rows).sort_values("date")
    d.to_csv(E / "holidays.csv", index=False); print("holidays:", len(d))


if __name__ == "__main__":
    cams = pd.read_csv(P / "cameras.csv").dropna(subset=["lat", "lon"])
    print(len(cams), "cameras with coordinates")
    for step in (weather, air, osm):
        step(cams)
    holidays()
