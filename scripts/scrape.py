"""Person 2 – Web scraping / APIs (separate from Data Engineering, as the brief requires).
Needs data/processed/cameras.csv (from 01) for camera coordinates.
Sources:
 1. Open-Meteo historical weather API – hourly rain, temperature, cloud at every camera
 2. Open-Meteo air-quality API       – hourly PM2.5 at every camera
 3. OpenStreetMap Overpass API       – malls, offices, schools, food, BTS/MRT stations near each camera
 4. Nager.Date public-holiday API    – Thai public holidays 2026
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
P, E = ROOT / "data" / "processed", ROOT / "data" / "external"
E.mkdir(parents=True, exist_ok=True)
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


def open_meteo(url, cams, hourly_vars, rename):
    out = []
    for i in range(0, len(cams), 50):  # several locations per request
        chunk = cams.iloc[i:i + 50]
        r = get(url, params={"latitude": ",".join(chunk.lat.round(5).astype(str)),
                             "longitude": ",".join(chunk.lon.round(5).astype(str)),
                             "start_date": START, "end_date": END,
                             "hourly": ",".join(hourly_vars), "timezone": "Asia/Bangkok"}).json()
        r = r if isinstance(r, list) else [r]
        for cam, loc in zip(chunk.camera, r):
            d = pd.DataFrame(loc["hourly"]).rename(columns=rename)
            d.insert(0, "camera", cam)
            out.append(d)
    return pd.concat(out)


def weather(cams):
    d = open_meteo("https://archive-api.open-meteo.com/v1/archive", cams,
                   ["precipitation", "temperature_2m", "cloud_cover"],
                   {"precipitation": "rain_mm", "temperature_2m": "temp_c", "cloud_cover": "cloud_pct"})
    d.to_csv(E / "weather_hourly.csv", index=False); print("weather:", d.shape)


def air(cams):
    d = open_meteo("https://air-quality-api.open-meteo.com/v1/air-quality", cams,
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
    );
    out center tags;"""
    els = get("https://overpass-api.de/api/interpreter", params={"data": q}).json()["elements"]
    rows = []
    for e in els:
        t = e.get("tags", {})
        lat = e.get("lat", e.get("center", {}).get("lat")); lon = e.get("lon", e.get("center", {}).get("lon"))
        if lat is None:
            continue
        if t.get("shop") in ("mall", "department_store"): k = "mall"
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
        for k in ["mall", "office", "school", "food", "station", "bus_stop"]:
            row[f"n_{k}"] = int(((pois.kind == k).values & (d <= RADIUS_M)).sum())
        st = d[(pois.kind == "station").values]
        row["nearest_station_m"] = float(st.min()) if len(st) else np.nan
        ctx.append(row)
    pd.DataFrame(ctx).to_csv(E / "camera_context.csv", index=False); print("camera context written")


def holidays():
    d = pd.DataFrame(get("https://date.nager.at/api/v3/PublicHolidays/2026/TH").json())
    d = d.rename(columns={"localName": "name_th", "name": "name"})[["date", "name", "name_th"]]
    d.to_csv(E / "holidays.csv", index=False); print("holidays:", len(d))


if __name__ == "__main__":
    cams = pd.read_csv(P / "cameras.csv").dropna(subset=["lat", "lon"])
    print(len(cams), "cameras with coordinates")
    for step in (weather, air, osm):
        step(cams)
    holidays()
