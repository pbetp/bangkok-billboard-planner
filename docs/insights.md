# Billboard analysis insights

## Four findings for the dashboard

1. **Some hours had limited data.** Our coverage rule flagged 186 of 3,165 location and hour slots. Of those, 167 were at 21:00, when each camera had at most one usable image per day. The `limited_data` field records which slots should display the caution.
2. **Rain patterns varied by group and intensity.** Across 276 camera, hour and day-type groups with all three rain bands, pedestrian detections per image fell 0.4% with 0.5 to under 2 mm of rain and rose 4.7% with at least 2 mm, relative to under 0.5 mm. Motorcycle detections rose 1.2% and 5.1%, respectively. These figures describe one week of detections. The ranking uses the exposure score without a rain adjustment.
3. **Estimated exposure peaked at 17:00 on weekdays and 12:00 on weekends.** Across the study cameras, these were the strongest hours to consider for general-audience premium packages. The ranking by site and hour can guide which locations to offer in each package.
4. **The Planner recommended 10 sites at least 1 km apart.** They account for about 20% of the summed weekday exposure score across the 100 cameras. This is a share of the snapshot-based score.

## How the exposure score works

The study used photos from 100 Bangkok CCTV cameras, taken about ten minutes apart. For each camera, date and hour, `hourly.csv` records the day type, usable frame count, brightness and average detections per image. We multiply vehicle counts by assumed occupancies and add the detected people.

`Estimated people in view per image = 1.5 × car + 1.3 × motorcycle + 25 × bus + 1.2 × truck + person`

Historical estimates give context for the occupancy assumptions. Thailand's Office of Transport and Traffic Policy and Planning reports 1.51 people per private car and 1.31 per motorcycle from its 2015 Bangkok study. Its Bangkok and vicinity estimates based on a 2011 study put large buses at 25.1 on weekdays and 20.9 on weekends. The model uses fixed values for the 2026 camera sample, including one value for all detected buses. [Bangkok vehicle occupancy, Table 16](https://www.otp.go.th/uploads/tiny_uploads/ProjectOTP/2560/Project17/1-Development.pdf#page=40) · [Large bus occupancy, Table 9](https://www.otp.go.th/uploads/tiny_uploads/PolicyPlan/25650426-TrackingDBT_Exsum-EN%20Final.pdf#page=51)

We average each camera's hourly scores across the available weekdays or weekend days. The weekday Planner sums these hourly scores for each camera and selects up to 10 sites in score order, using a minimum distance of 1 km between sites.

The ranking assumes that a larger audience in view at one time makes a location more attractive for a billboard. Consider two hypothetical locations with steady traffic and no repeat passers.

| Location | People in view at once | Average time in view | Estimated people passing per hour |
|---|---:|---:|---:|
| 1, slow traffic | 20 | 2 minutes | 600 |
| 2, moving traffic | 10 | 30 seconds | 1,200 |

Location 1 ranks higher by our score because 20 people are in view at once. In this example, each person also has more time to notice the ad. Location 2 has more distinct passers in an hour because people move through the view faster. The CCTV images are about ten minutes apart, so the ranking uses the estimated audience per snapshot. Estimating hourly reach at the real sites would require data on how people move through the view and a way to account for repeat passers.

## Supporting results

- The top individual weekday slot was 08:00 at camera 11, near Soi Rajavithi 6 in the direction from Victory Monument. Its audience label was `mass market (bus riders)`.
- KMeans found two weekday time-profile groups, with peaks around 16:00 and 17:00. The exported labels show 72 cameras with a 16:00 evening peak, 24 with a 17:00 evening peak, and four labeled `flat all day` by a separate rule.
- The Tuesday through Thursday ranking had a Spearman correlation of 0.84 with the Friday and Monday ranking. Eight of the top ten cameras appeared in both.
- After correcting the weather timestamps, the 1,939 camera-hours with at least 1 mm of rain averaged 0.8% above their camera, hour and day-type exposure average.

## Weekday bus and motorcycle patterns

The August CCTV sample showed more motorcycles in the morning. Cameras detected an average of 1.22 motorcycles per image from 07:00 to 09:59, about 29% above 11:00 to 13:59. Buses were more visible in the late afternoon, averaging 0.288 per image from 16:00 to 18:59, about 14% above 11:00 to 13:59. Motorcycle counts peaked at 08:00 and bus counts at 16:00. Both peak hours also held when 27 August, the day with the morning outage, was excluded.

BMTA reported 534,708 riders on 1 December 2026. That is 22,280 per hour when averaged over the full day, or 35,647 per hour if the entire day's total is spread over the 15 hours from 06:00 to 21:00. The December figure describes ridership across the BMTA network. For the August CCTV estimates, we used the observed vehicle counts at each hour with the existing occupancy assumptions of 25 people per bus and 1.3 per motorcycle. [BMTA daily ridership](https://www.bmta.co.th/bus-customer-stats/1274)

## Analysis log (8 December 2026)

We kept `person` in the main exposure score, which matches the current dashboard formula. The `person` count includes some riders, so the score can count them both as detected people and as vehicle occupants. Using `pedestrian` in the comparison lowered mean exposure by 2.6%. The weekday top 10 contained the same cameras, while the score for camera 603 at 09:00 on weekdays fell by 17.5%.

We added a sample coverage check to `cell_rank.csv`. A day counts toward the minimum when a camera has at least three usable images in that hour. The export marks a slot as limited data if fewer than three of five weekdays qualify or fewer than two weekend days qualify, depending on the day type. The score still averages all days with an observation.

We verified that the existing scores and ranks match the baseline and that all 3,165 slots match the dashboard input by camera, day type, and hour.

We corrected the rain join to use rainfall from the same hour as the images. Open-Meteo labels each accumulation at the end of the hour, so the 09:00 reading covers the 08:00 to 08:59 image slot. [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)

