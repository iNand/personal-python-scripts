# personal-python-scripts

A playground for small Python scripts. Everything in this repository is under the MIT license.

## Ride film

`ride_clean_hud_animation.py` draws a bicycle day with GeoPandas and `matplotlib.animation`. It reads a personal CSV, projects the track to Web Mercator, and renders a short follow-camera film:

- an overview card, then a dive down to the start
- a point that stays in the middle of the frame and takes its color from speed
- a trail of the last stretch, in the same colors
- a still, blue hold between rides when the clock gap is long enough
- one on-map label per landmark
- the opening and closing metres drawn on one shared point, so the two ends of a loop look the same

The picture is display-only. The CSV files are left as they are.

The files in this directory are a synthetic loop around public places in Munich: Odeonsplatz, Ludwigstraße, the Englischer Garten, and the Hofgarten. Drop in your own export and edit the words and pacing in `ride_config.py`.

### Run

Python 3.11 or newer, plus [ffmpeg](https://ffmpeg.org/) on `PATH`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python ride_clean_hud_animation.py --schedule
python ride_clean_hud_animation.py
```

`--schedule` prints the pauses and the landmark labels, and does not download a map. The plain command writes `ride_clean_hud.mp4`. The first run downloads map tiles into `cache/`.

| flag | effect |
| --- | --- |
| `--schedule` | print the timeline and exit |
| `--preview` | write a few PNG frames to `preview/` |
| `--frames 90` | render only the first 90 frames |
| `--csv`, `--meta`, `--output`, `--ride-id` | override the paths in `ride_config.py` |

### Segment CSV

`ride_segments.csv` is UTF-8, with a header, commas, and a decimal point. Rows are played in file order, not sorted by time. Keep each `ride_id` in one contiguous block. A timestamp that goes backwards makes the on-screen clock go backwards.

One row is one straight chord. About 15–40 m (a few seconds of riding) follows a street well. Under about 5 m the extra rows are hard to see. Over about 80 m the film draws one straight line and interpolates speed, temperature, and the clock, so a corner inside that gap disappears. `distance_m` is the playback axis, in odometer metres. It can differ from the straight-line length of the chord. A row with `distance_m` 0 does not move the point, and because playback follows distance that row's time is skipped.

| column | meaning |
| --- | --- |
| `ride_id` | Ride key, for example `R1`. Several rides play in file order. |
| `time_start`, `time_end` | ISO-8601 with a numeric offset, for example `2026-01-18T09:00:00+01:00`. |
| `lat_start`, `lon_start` | WGS84 degrees, start of the chord. |
| `lat_end`, `lon_end` | WGS84 degrees, end of the chord. The trail is drawn from these. |
| `distance_m` | Odometer metres for this chord. |
| `duration_s` | Seconds. Rows with `is_pause` 1 are left out of the average speed. |
| `speed_kmh` | Speed for the color and the readout. |
| `temperatur_c` | Readout, the overview range, and the coldest point. |
| `street_or_landmark` | Street name in the bottom bar. The older spelling `steet_or_landmark` is still accepted. |
| `tourist_sight` | See below. |
| `is_pause` | `1` or `0`. |

Any other column is ignored.

`tourist_sight` is just a string. Any non-empty value is a sight, and that exact string is the on-screen label. There is no name list and no coordinate of its own: the pin is that row's `lat_end` / `lon_end`. Empty, missing, or the text `nan` is skipped. The same string is shown once, at its first row. A second spelling is a second sight.

A gap in the clock inside one `ride_id` is not played and does not grow a pause label. When the point crosses that vertex the clock jumps by the whole gap. `is_pause` only drops `duration_s` from the average. A visual hold exists only between two rides, when the next `time_start` minus the previous `time_end` is at least `MIN_PAUSE_GAP_S` in `ride_config.py` (10 minutes in the sample). A shorter gap only jumps the clock. During a hold the distance stays put, so the trail does not grow, the speed reads 0, and the clock shows the next ride's start. Holds of half an hour or less stay on screen for 1.2 s. Holds of three hours or more stay for 2.0 s.

### Metadata CSV

`rides_metadata.csv` has one row per `ride_id` and a `human_power_w` column. That number is the power readout for the whole ride. Other columns in this file are ignored.

### Map

The basemap is Esri World Gray Canvas, fetched with Contextily. The film keeps the Esri attribution on the frame. The first render needs a network connection.

## License

MIT. See [LICENSE](LICENSE).
