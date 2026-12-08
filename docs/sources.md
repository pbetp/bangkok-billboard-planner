# External data sources (web scraping and APIs)

The course asks for at least 3 additional data sources collected by simple web scraping or APIs.
We use 3 providers for 4 datasets. `scripts/scrape.py` (`python main.py scrape`) collects all of them and joins
each one to the 100 CCTV cameras. Every raw response is saved in `data/external/raw/`, which is both a record of
what the sites returned and a cache: a re-run reads the saved file instead of calling the site again.

| # | Source | Method | Output | Rows | Joins to the camera data on | Why it matters for billboards |
|---|---|---|---|---|---|---|
| 1 | Open-Meteo historical weather | API (JSON) | `weather_hourly.csv`: `camera, time, rain_mm, temp_c, cloud_pct` | 16,800 (100 cameras × 168 h) | `camera` + hour | Does rain change traffic, and with it the audience a billboard gets? |
| 1b | Open-Meteo air quality | API (JSON) | `air_hourly.csv`: `camera, time, pm25` | 16,800 | `camera` + hour | Air quality next to the traffic (PM2.5 1.8–45 µg/m³, median 4.6 in this rainy week) |
| 2 | OpenStreetMap (Overpass API) | API (Overpass query language) | `camera_context.csv` (counts within 500 m + nearest rail station), `osm_pois.csv` (11,596 places) | 100 | `camera` (distance from its lat/lon) | Who passes by: office workers, students, shoppers, diners, transit users |
| 3 | Wikipedia "Public holidays in Thailand" | HTML scraping (`pandas.read_html`) | `holidays.csv`: `date, name, name_th` | 14 fixed-date holidays in 2026 | `date` | Checks that the study week is a normal week. It is: no holiday falls on 25–31 Aug 2026 |

## 1. Open-Meteo (weather and PM2.5)
- Endpoints: `https://archive-api.open-meteo.com/v1/archive` (variables `precipitation, temperature_2m, cloud_cover`)
  and `https://air-quality-api.open-meteo.com/v1/air-quality` (`pm2_5`), 25–31 Aug 2026, timezone Asia/Bangkok,
  so `time` matches the image timestamps.
- The API accepts a list of coordinates, so we send 50 cameras per request and need 2 requests per dataset.
- Limitation: the weather model works on a grid of about 10 km, so the 100 cameras get only 9 different
  weather series. Model rain has many tiny drizzle values: 53% of hours have > 0 mm, 24% ≥ 0.5 mm and
  6% ≥ 2 mm. Use ≥ 0.5 mm/h as a "rain hour".

## 2. OpenStreetMap (Overpass API)
- Endpoint: `https://overpass-api.de/api/interpreter`, with one query for a box around all cameras. It asks for
  malls and department stores, offices, schools and universities, restaurants, cafés and fast food,
  BTS, MRT and monorail stations, bus stops, and billboards or screens.
- For each camera we count each kind of place within 500 m (haversine distance) and measure the distance to the nearest station.
- Limitation: OSM holds what volunteers have mapped, which is not everything that exists. Tourist areas are mapped
  better: Bang Lamphu / Khao San has 254 food places within 500 m, Wongwian Yai has 21. Only 7 billboards are mapped
  in the whole area, so `n_billboard` (existing competition) is almost always 0.

## 3. Wikipedia: Thai public holidays (HTML scraping)
- Page: "Public holidays in Thailand", read through the MediaWiki API (`action=parse`). We parse the first HTML table
  with `pandas.read_html`. It lists fixed-date holidays only, because lunar holidays move every year.
- We planned to use the Nager.Date holiday API, but it has no data for Thailand (it answers `204 No Content`).
- None of the holidays falls in 25–31 Aug 2026 (the closest is 12 Aug), so the weekday and weekend patterns are normal.

## Responsible scraping
- Every request sends a User-Agent that names the course project. The whole run makes 2 + 2 + 1 + 1 requests, and retries wait 5–20 s.
- Raw responses are cached in `data/external/raw/`, so re-runs do not call the sites again.

## Checked but not used: condo listing prices (interactive, Playwright)
We wanted the median condo price per m² near each camera as a sign of how wealthy each area is, to match audiences.
Before scraping, on 7 Dec 2026, we checked each site's `robots.txt` and its terms of use:

| Site | robots.txt | Terms of use | Decision |
|---|---|---|---|
| RentHub | allows listings | forbids automated programs collecting data | not scraped |
| PropertyHub | allows listings | same ban | not scraped |
| Hipflat | blocks bots (HTTP 401) | – | not scraped |
| Baania | allows | forbids copying parts of the site elsewhere without written permission | not scraped |
| DDproperty | allows listings | page needs JavaScript; group policy usually bans scraping | not scraped |
| FazWaz | allows (except `/api/`, map search) | legal page blocks automated reading (HTTP 429), not verified | not scraped |
| LivingInsider | allows | no terms page found | not scraped |

No site clearly allowed scraping, so we stopped there. The 3 sources above meet the requirement.
