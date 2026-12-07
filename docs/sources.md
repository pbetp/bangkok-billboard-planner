# External data sources (web scraping / APIs)

Course rule: *Simple Web Scraping / APIs: at least 3 additional data sources.*
We use **3 providers (4 datasets)**, all collected by `scripts/scrape.py` (`python main.py scrape`), all joined
to the 100 CCTV cameras. Every raw response is saved in `data/external/raw/` (proof, and a cache:
re-running reads the saved file instead of calling the site again).

| # | Source | Method | Output | Rows | Joins to the camera data on | Why it matters for billboards |
|---|---|---|---|---|---|---|
| 1 | **Open-Meteo** historical weather | API (JSON) | `weather_hourly.csv`: `camera, time, rain_mm, temp_c, cloud_pct` | 16,800 (100 cameras × 168 h) | `camera` + hour | Does rain change traffic, and so the audience a billboard gets? |
| 1b | **Open-Meteo** air quality | API (JSON) | `air_hourly.csv`: `camera, time, pm25` | 16,800 | `camera` + hour | Air quality next to the traffic (PM2.5 1.8–45 µg/m³, median 4.6 in this rainy week) |
| 2 | **OpenStreetMap** (Overpass API) | API (Overpass query language) | `camera_context.csv` (counts within 500 m + nearest rail station), `osm_pois.csv` (11,596 places) | 100 | `camera` (distance from its lat/lon) | Who passes by: office workers, students, shoppers, diners, transit users |
| 3 | **Wikipedia** "Public holidays in Thailand" | HTML scraping (`pandas.read_html`) | `holidays.csv`: `date, name, name_th` | 14 fixed-date holidays in 2026 | `date` | Checks that the study week is a normal week (it is: no holiday on 25–31 Aug 2026) |

## 1. Open-Meteo (weather + PM2.5)
- Endpoints: `https://archive-api.open-meteo.com/v1/archive` (variables `precipitation, temperature_2m, cloud_cover`)
  and `https://air-quality-api.open-meteo.com/v1/air-quality` (`pm2_5`), 25–31 Aug 2026, timezone Asia/Bangkok,
  so `time` matches the image timestamps.
- 50 cameras per request (the API accepts a list of coordinates), so 2 requests per dataset.
- **Limitation:** the weather model works on a grid of about 10 km, so the 100 cameras get only **9 different
  weather series**. Model rain has many tiny drizzle values: 53% of hours have > 0 mm, 24% ≥ 0.5 mm,
  6% ≥ 2 mm. Use **≥ 0.5 mm/h** as a "rain hour".

## 2. OpenStreetMap (Overpass API)
- Endpoint: `https://overpass-api.de/api/interpreter`, **one** query for a box around all cameras:
  malls / department stores, offices, schools / universities, restaurants / cafés / fast food,
  BTS / MRT / monorail stations, bus stops, billboards / screens.
- For each camera: number of each kind within **500 m** (haversine distance) and distance to the nearest station.
- **Limitation:** OSM counts what volunteers have *mapped*, not everything that exists. Tourist areas are mapped
  better (Bang Lamphu / Khao San: 254 food places within 500 m; Wongwian Yai: 21). Only 7 billboards are mapped
  in the whole area, so `n_billboard` (existing competition) is almost always 0.

## 3. Wikipedia: Thai public holidays (HTML scraping)
- Page: "Public holidays in Thailand", read through the MediaWiki API (`action=parse`), first HTML table parsed
  with `pandas.read_html`. Fixed-date holidays only (lunar ones change every year).
- Why not an API: the planned holiday API (Nager.Date) has **no data for Thailand** (it answers `204 No Content`).
- Use: none of the holidays falls in 25–31 Aug 2026 (closest: 12 Aug), so weekday/weekend patterns are normal.

## Responsible scraping
- A clear User-Agent naming the course project; 2 + 2 + 1 + 1 requests in total; retries wait 5–20 s.
- Raw responses cached in `data/external/raw/`, so the sites are not called again on re-runs.

## Checked but not used: condo listing prices (interactive, Playwright)
We wanted median condo price per m² near each camera (area wealth, for the audience match).
Before scraping we checked each site's `robots.txt` **and** terms of use (7 Dec 2026):

| Site | robots.txt | Terms of use | Decision |
|---|---|---|---|
| RentHub | allows listings | forbids automated programs collecting data | not scraped |
| PropertyHub | allows listings | same ban | not scraped |
| Hipflat | blocks bots (HTTP 401) | – | not scraped |
| Baania | allows | forbids copying parts of the site elsewhere without written permission | not scraped |
| DDproperty | allows listings | page needs JavaScript; group policy usually bans scraping | not scraped |
| FazWaz | allows (except `/api/`, map search) | legal page blocks automated reading (HTTP 429), not verified | not scraped |
| LivingInsider | allows | no terms page found | not scraped |

No site clearly allowed it, so we stopped here; the 3 sources above meet the requirement.
