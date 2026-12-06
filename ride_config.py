"""Settings for one ride film.

Edit this file for another export. Paths, on-screen words, pacing, and the
display-only start/end offset live here. Map colors, the follow zoom, and the
trail fade stay in the animator.

The animator reads the two CSV files and does not rewrite them. The files
shipped here are a synthetic example.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "ride_segments.csv"
META_PATH = ROOT / "rides_metadata.csv"
OUTPUT_VIDEO = ROOT / "ride_clean_hud.mp4"

# None plays every ride_id in file order. A string such as "R2" plays one ride.
RIDE_ID = None

# Rough latitude of the route. Metres become Web Mercator with cos(latitude).
LATITUDE = 48.11
TIMEZONE = "Europe/Berlin"

# On-screen copy. DATE_LABEL None builds the day from the first timestamp.
TITLE = "Sample Ride · München"
DATE_LABEL = None
MONTHS = (
    "Januar", "Februar", "März", "April", "Mai", "Juni",
    "Juli", "August", "September", "Oktober", "November", "Dezember",
)
RIDE_WORD = "Fahrt"
RIDES_WORD = "Fahrten"
RANGE_WORD = "bis"
COLD_LINE = "kälteste Stelle"
STREET_CAPTION = "Straße"
POWER_CAPTION = "Eigenleistung"
START_LABEL = "Start"
END_LABEL = "Ziel"
PAUSE_WORD = "Pause"
FALLBACK_STREET = "München"

FPS = 30
INTRO_OVERVIEW_S = 2.6
INTRO_DIVE_S = 0.7
# Seconds spent moving along the whole route. Pauses, intro, and outro are extra.
MOVE_S = 16.1
OUTRO_S = 2.4
# Share of the outro used to ease the camera out, and to fade the end card in.
OUTRO_ZOOM_PORTION = 0.92
OUTRO_CARD_PORTION = 0.22

# Overview card. It finishes before the dive (the overview above is 2.6 s).
INFO_VISIBLE_S = 2.0
INFO_FADE_IN_S = 0.4
INFO_FADE_OUT_S = 0.3

# A visual hold only when the next ride starts at least this long after the last.
MIN_PAUSE_GAP_S = 10 * 60
# Clock gap -> seconds the point stands still on screen.
SHORT_PAUSE_S = 30 * 60
SHORT_HOLD_S = 1.2
LONG_PAUSE_S = 3 * 60 * 60
LONG_HOLD_S = 2.0
MID_HOLD_S = 1.6

# Leaving a hold: blue returns to the speed color, then a short glow and a small zoom-in.
DEPART_S = 0.35
DEPART_ZOOM = 0.025

# A landmark name starts at least this long after a hold. The pause wins.
CALLOUT_GAP_S = 0.9
CALL_BEFORE_S = 0.35
CALL_AFTER_S = 2.45

# Display only. The CSV coordinates are not moved.
# The sample starts and ends on the same point, so both ends share one drawn point.
ANON_M = 480.0
ANON_FADE_M = 260.0
ANON_LABEL_M = 260.0
TRAIL_HIDE_M = 55.0
BLOB_IN_S = 1.2
BLOB_OUT_S = 1.2
BLOB_SCALE = 2.8
