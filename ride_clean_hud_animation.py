#!/usr/bin/env python3
"""
Ride film from ride_segments.csv. Words, pacing, and paths live in ride_config.py.

The opening seconds show the whole route, with a short info card, then the
camera dives to the start. After that the point stays in the middle of the
frame. Between rides it holds, blue and still, and names the pause. Start and
end are drawn on the same large point, which shrinks into the moving rider.
The bottom bar says only the start or end label there. Only the last part of
the trail is colored. Each sight string is shown once, the same way. A short
outro keeps the large point and fades in the closing card.

Run from this directory:

    python ride_clean_hud_animation.py
    python ride_clean_hud_animation.py --schedule
    python ride_clean_hud_animation.py --preview
    python ride_clean_hud_animation.py --frames 90

Paths, on-screen words, and pacing live in ride_config.py. The flags override
the file paths. The first full render downloads map tiles and needs ffmpeg.

CSV contract
------------
The file is read and never rewritten. UTF-8, a header row, comma separator,
decimal point (not a decimal comma). Rows are not sorted: file order is the
playback order. Keep each ride_id in one contiguous block. A timestamp that
goes backwards makes the on-screen clock go backwards.

One row is one straight chord. About 15–40 m (a few seconds of riding) follows
a street well. Under about 5 m adds rows with no visible gain. Over about 80 m
the film draws one straight line and linearly interpolates speed, temperature,
and the clock across it, so a corner inside that gap disappears. A row with
distance_m 0 does not move the point. Playback follows distance, so that row's
time is skipped and the clock jumps at the vertex.

Required columns:

ride_id                 Ride key, for example R1. Several rides, in file order.
time_start, time_end    ISO-8601 with a numeric offset, e.g. 2026-12-03T08:31:00+01:00.
lat_start, lon_start    WGS84 degrees, start of the chord.
lat_end, lon_end        WGS84 degrees, end of the chord. The trail is drawn from these.
distance_m              Odometer metres for this chord. This is the playback axis,
                        not the straight-line length. cum_distance_m is ignored and
                        is per ride in the source file, not a day total.
duration_s              Seconds. Rows with is_pause 1 are left out of the average speed.
speed_kmh               Speed for the color and the readout.
temperatur_c            Readout, the overview range, and the coldest point.
street_or_landmark      Street name in the bottom bar. The older spelling
                        steet_or_landmark is still accepted.
tourist_sight           See below.
is_pause                1 or 0.

Any other column is ignored. cum_distance_m is not read.

tourist_sight is just a string. Any non-empty value is a sight, and that exact
string is the on-screen label. There is no name list and no coordinate of its
own: the pin is that row's lat_end / lon_end. Empty, missing, whitespace, or
the text "nan" is skipped. The same string is shown once, at its first row.
A second spelling is a second sight.

Time gaps inside one ride_id are not played and do not grow a pause label.
When the point crosses that vertex the clock jumps by the whole gap. is_pause
only drops duration_s from the average; it does not hold the picture. A visual
hold exists only between two ride_id blocks, when the next time_start minus
the previous time_end is at least MIN_PAUSE_GAP_S in ride_config.py. A shorter
gap only jumps the clock. During a hold the distance stays put, so the trail
does not grow, the speed is 0 (blue), and the clock shows the next ride's start.

rides_metadata.csv supplies human_power_w for each ride_id, one number for the
whole ride (the power readout). Other metadata columns are ignored.
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")

import contextily as ctx
import contextily.tile as ctx_tile
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyBboxPatch

import ride_config as cfg

ROOT = cfg.ROOT
CSV_PATH = cfg.CSV_PATH
META_PATH = cfg.META_PATH
RIDE_ID = cfg.RIDE_ID
OUTPUT_VIDEO = cfg.OUTPUT_VIDEO

FPS = cfg.FPS
INTRO_OVERVIEW_S = cfg.INTRO_OVERVIEW_S
INTRO_DIVE_S = cfg.INTRO_DIVE_S
INTRO_S = INTRO_OVERVIEW_S + INTRO_DIVE_S
MOVE_S = cfg.MOVE_S
OUTRO_S = cfg.OUTRO_S
ANON_M = cfg.ANON_M
ANON_FADE_M = cfg.ANON_FADE_M
ANON_LABEL_M = cfg.ANON_LABEL_M
TRAIL_HIDE_M = cfg.TRAIL_HIDE_M
BLOB_IN_S = cfg.BLOB_IN_S
BLOB_OUT_S = cfg.BLOB_OUT_S
BLOB_SCALE = cfg.BLOB_SCALE
DPI = 120
FIGSIZE = (16, 9)  # 1920×1080
WIDTH, HEIGHT = int(FIGSIZE[0] * DPI), int(FIGSIZE[1] * DPI)
ZOOM = 16
PAD_LAT = 0.022
PAD_LON = 0.046
# Follow camera: one width, a few percent with speed.
FOLLOW_M = 2900.0
FOLLOW_VARIATION = 0.05
OUTRO_GROUND_M = 5200.0
TRAIL_STRONG_M = 1200.0
TRAIL_GONE_M = 1550.0
CALL_BEFORE_S = cfg.CALL_BEFORE_S
CALL_AFTER_S = cfg.CALL_AFTER_S
ZONE = ZoneInfo(cfg.TIMEZONE)
COS_LAT = float(np.cos(np.deg2rad(cfg.LATITUDE)))

UA = "ride-film/1.0 (educational; geopandas matplotlib animation)"

NAVY = "#1B2A4A"
BLUE = "#2F6FED"
CYAN = "#22C1D6"
GREEN = "#3DCC84"
YELLOW = "#F0D15C"
MUTED = "#8E9BB3"
INK = "#1A2332"
CARD = "#FFFFFF"
SHADOW = "#9AABB8"
STOPS_KMH = np.array([0.0, 12.0, 24.0, 36.0])
STOPS_RGB = np.array([
    [0.184, 0.435, 0.929],
    [0.133, 0.757, 0.839],
    [0.239, 0.800, 0.518],
    [0.941, 0.820, 0.361],
])


def _font_family() -> str:
    """Prefer Avenir Next. Fall back to a family matplotlib can always load."""
    names = {font.name for font in fm.fontManager.ttflist}
    for candidate in ("Avenir Next", "Helvetica Neue", "Helvetica", "DejaVu Sans"):
        if candidate in names:
            return candidate
    return "DejaVu Sans"


FONT_FAMILY = _font_family()


def face(size: float, weight: str = "regular") -> fm.FontProperties:
    # "medium" is a real Avenir Next cut. DejaVu only has regular and bold.
    if weight == "medium" and FONT_FAMILY != "Avenir Next":
        weight = "regular"
    return fm.FontProperties(family=FONT_FAMILY, size=size, weight=weight)


def smooth(value: float) -> float:
    value = float(np.clip(value, 0.0, 1.0))
    return value * value * (3.0 - 2.0 * value)


def lerp(a: float, b: float, t: float) -> float:
    return (1.0 - t) * a + t * b


def km_label(meters: float) -> str:
    return f"{meters / 1000:.1f}".replace(".", ",")


def temp_label(value: float) -> str:
    tenths = int(round(float(value) * 10))
    sign = "−" if tenths < 0 else ""
    whole, frac = divmod(abs(tenths), 10)
    if frac == 0:
        return f"{sign}{whole}°C"
    return f"{sign}{whole},{frac}°C"


def shorten(text: object, limit: int = 28) -> str:
    raw = " ".join(str(text).split())
    if not raw or raw.lower() == "nan":
        return cfg.FALLBACK_STREET
    if len(raw) <= limit:
        return raw
    return raw[: limit - 1] + "…"


def speed_rgb(speed: np.ndarray | float) -> np.ndarray:
    values = np.asarray(speed, dtype=float)
    channels = [
        np.interp(values, STOPS_KMH, STOPS_RGB[:, channel])
        for channel in range(3)
    ]
    rgb = np.stack(channels, axis=-1)
    if np.ndim(speed) == 0:
        return rgb.reshape(3)
    return rgb


def load_track(csv_path: Path, ride_id: str | None, meta_path: Path) -> dict:
    if not csv_path.is_file():
        raise SystemExit(f"CSV not found: {csv_path}")
    if not meta_path.is_file():
        raise SystemExit(f"Metadata CSV not found: {meta_path}")
    df = pd.read_csv(csv_path)
    required = (
        "ride_id", "time_start", "time_end", "lat_start", "lon_start", "lat_end", "lon_end",
        "distance_m", "duration_s", "speed_kmh", "temperatur_c", "tourist_sight", "is_pause",
    )
    missing = [name for name in required if name not in df.columns]
    street_col = next(
        (name for name in ("street_or_landmark", "steet_or_landmark") if name in df.columns),
        None,
    )
    if street_col is None:
        missing.append("street_or_landmark")
    if missing:
        raise SystemExit(f"{csv_path.name} is missing columns: {', '.join(missing)}")
    if ride_id:
        df = df[df["ride_id"] == ride_id].copy()
    else:
        df = df.copy()
    if df.empty:
        known = ", ".join(pd.read_csv(csv_path, usecols=["ride_id"])["ride_id"].unique())
        raise SystemExit(f"No rows for ride_id={ride_id!r}. Present: {known}")
    df = df.dropna(subset=["lat_end", "lon_end"]).reset_index(drop=True)
    df["tourist_sight"] = df["tourist_sight"].fillna("").astype(str).str.strip()
    df.loc[df["tourist_sight"].str.lower() == "nan", "tourist_sight"] = ""
    df["street"] = df[street_col].map(lambda value: shorten(value, 32))
    df["distance_m"] = df["distance_m"].fillna(0.0)
    df["speed_kmh"] = df["speed_kmh"].fillna(0.0)
    df["temperatur_c"] = df["temperatur_c"].fillna(0.0)
    try:
        started = pd.to_datetime(df["time_start"], format="ISO8601")
        ended = pd.to_datetime(df["time_end"], format="ISO8601")
        if started.dt.tz is None or ended.dt.tz is None:
            raise ValueError("missing offset")
        df["t_start"] = started.map(lambda t: t.timestamp())
        df["t_end"] = ended.map(lambda t: t.timestamp())
    except (TypeError, ValueError) as exc:
        raise SystemExit(
            "time_start and time_end must be ISO-8601 with a numeric offset, "
            "for example 2026-01-18T09:00:00+01:00"
        ) from exc
    paused = df["is_pause"].fillna(0).astype(int).to_numpy() == 1
    moving_s = float(df.loc[~paused, "duration_s"].sum())

    meta = pd.read_csv(meta_path).set_index("ride_id")
    if "human_power_w" not in meta.columns:
        raise SystemExit(f"{meta_path.name} needs a human_power_w column, one value per ride_id")
    unknown = [ride for ride in df["ride_id"].unique() if ride not in meta.index]
    if unknown:
        raise SystemExit(f"{meta_path.name} has no row for: {', '.join(map(str, unknown))}")
    df["human_w"] = df["ride_id"].map(meta["human_power_w"]).astype(float)

    ends = gpd.GeoDataFrame(
        df, geometry=gpd.points_from_xy(df["lon_end"], df["lat_end"]), crs="EPSG:4326"
    ).to_crs(3857)
    start = gpd.GeoSeries(
        gpd.points_from_xy([df["lon_start"].iloc[0]], [df["lat_start"].iloc[0]]),
        crs="EPSG:4326",
    ).to_crs(3857)
    origin = float(df["t_start"].iloc[0])
    first_clock = pd.to_datetime(df["time_start"].iloc[0], format="ISO8601")
    if getattr(first_clock, "tzinfo", None) is not None:
        first_clock = first_clock.tz_convert(ZONE)
    date_label = cfg.DATE_LABEL or f"{int(first_clock.day)}. {cfg.MONTHS[int(first_clock.month) - 1]}"
    temp_min = float(df["temperatur_c"].min())
    temp_max = float(df["temperatur_c"].max())
    n_rides = int(df["ride_id"].nunique())

    def col(name: str, first):
        return np.concatenate([[first], df[name].to_numpy()])

    dist = np.concatenate([[0.0], np.cumsum(df["distance_m"].to_numpy())])
    x = np.concatenate([[float(start.x.iloc[0])], ends.geometry.x.to_numpy()])
    y = np.concatenate([[float(start.y.iloc[0])], ends.geometry.y.to_numpy()])
    speed = col("speed_kmh", df["speed_kmh"].iloc[0])
    anon_start_m, anon_end_m = _shift_ends(x, y, dist)

    pins = []
    seen_names: set[str] = set()
    for index, row in enumerate(df.itertuples(index=False)):
        name = row.tourist_sight
        if not name or name in seen_names:
            continue
        seen_names.add(name)
        pins.append({
            "name": name,
            "x": float(x[index + 1]),
            "y": float(y[index + 1]),
            "dist": float(dist[index + 1]),
        })

    cold_i = int(df["temperatur_c"].idxmin())
    cold_row = df.iloc[cold_i]
    cold_time = pd.to_datetime(cold_row["time_start"], format="ISO8601")
    total_m = float(dist[-1])
    seg_xy = np.stack([np.column_stack([x[:-1], y[:-1]]), np.column_stack([x[1:], y[1:]])], axis=1)
    effort = dist.copy()
    span_x = float(x.max() - x.min())
    span_y = float(y.max() - y.min())
    merc_w = max(span_x * 1.24, span_y * 1.24 * WIDTH / HEIGHT)
    pauses = _ride_pauses(df, dist)
    timeline, ride_span = _timeline(dist, effort, pauses)
    _schedule_callouts(pins, dist, effort, timeline, ride_span)
    return {
        "x": x,
        "y": y,
        "dist": dist,
        "speed": speed,
        "temp": col("temperatur_c", df["temperatur_c"].iloc[0]),
        "t_start": col("t_start", origin),
        "t_end": col("t_end", origin),
        "street": col("street", df["street"].iloc[0]),
        "human_w": col("human_w", df["human_w"].iloc[0]),
        "seg_xy": seg_xy,
        "seg_rgb": speed_rgb(speed[1:]),
        "seg_dist": dist[1:],
        "effort": effort,
        "total_m": total_m,
        "moving_s": moving_s,
        "avg_kmh": total_m / moving_s * 3.6 if moving_s else 0.0,
        "cold_temp": float(cold_row["temperatur_c"]),
        "cold_when": cold_time.strftime("%H:%M"),
        "date_label": date_label,
        "n_rides": n_rides,
        "temp_min": temp_min,
        "temp_max": temp_max,
        "fit_ground_m": merc_w * COS_LAT,
        "center_x": float((x.min() + x.max()) / 2),
        "center_y": float((y.min() + y.max()) / 2),
        "south": float(df["lat_end"].min()),
        "north": float(df["lat_end"].max()),
        "west": float(df["lon_end"].min()),
        "east": float(df["lon_end"].max()),
        "rides": " ".join(dict.fromkeys(df["ride_id"])),
        "n": len(df),
        "pins": pins,
        "pauses": pauses,
        "timeline": timeline,
        "ride_span": ride_span,
        "anon_start_m": anon_start_m,
        "anon_end_m": anon_end_m,
        "anon_apart_m": float(np.hypot(x[0] - x[-1], y[0] - y[-1]) * COS_LAT),
    }


def _fade_weight(along: float) -> float:
    if along >= ANON_FADE_M:
        return 0.0
    unit = 1.0 - along / ANON_FADE_M
    return unit * unit * (3.0 - 2.0 * unit)


def _chord(x: np.ndarray, y: np.ndarray, dist: np.ndarray, a: float, b: float) -> tuple[float, float]:
    """Heading along a longer stretch, not the next short kink."""
    i = int(np.argmin(np.abs(dist - a)))
    j = int(np.argmin(np.abs(dist - b)))
    if j == i:
        j = min(i + 1, len(dist) - 1)
    dx, dy = float(x[j] - x[i]), float(y[j] - y[i])
    norm = float(np.hypot(dx, dy)) or 1.0
    return dx / norm, dy / norm


def _ease_zone(x: np.ndarray, y: np.ndarray, dist: np.ndarray, anchor: int, far: int) -> None:
    """Pull the offset zone onto the chord. The real trail remains at the rejoin."""
    span = abs(float(dist[far] - dist[anchor])) or 1.0
    ax, ay = float(x[anchor]), float(y[anchor])
    bx, by = float(x[far]), float(y[far])
    lo, hi = sorted((anchor, far))
    for i in range(lo, hi + 1):
        along = abs(float(dist[i] - dist[anchor]))
        unit = min(1.0, along / ANON_FADE_M)
        keep = unit * unit * (3.0 - 2.0 * unit)
        t = along / span
        x[i] = (ax + (bx - ax) * t) * (1.0 - keep) + x[i] * keep
        y[i] = (ay + (by - ay) * t) * (1.0 - keep) + y[i] * keep


def _shift_ends(x: np.ndarray, y: np.ndarray, dist: np.ndarray) -> tuple[float, float]:
    """Draw start and end on one shared point off the real position, then ease back."""
    raw_x, raw_y = x.copy(), y.copy()
    total = float(dist[-1])
    scale = ANON_M / COS_LAT
    sdx, sdy = _chord(raw_x, raw_y, dist, 0.0, min(ANON_FADE_M, total))
    px, py = -sdy, sdx
    for i in range(len(dist)):
        weight = max(_fade_weight(float(dist[i])), _fade_weight(total - float(dist[i])))
        x[i] = raw_x[i] + px * scale * weight
        y[i] = raw_y[i] + py * scale * weight
    start_far = int(np.argmin(np.abs(dist - min(ANON_FADE_M, total))))
    end_far = int(np.argmin(np.abs(dist - max(0.0, total - ANON_FADE_M))))
    _ease_zone(x, y, dist, 0, start_far)
    _ease_zone(x, y, dist, len(dist) - 1, end_far)
    start_m = float(np.hypot(x[0] - raw_x[0], y[0] - raw_y[0]) * COS_LAT)
    end_m = float(np.hypot(x[-1] - raw_x[-1], y[-1] - raw_y[-1]) * COS_LAT)
    return start_m, end_m


def _gap_label(seconds: float) -> str:
    word = cfg.PAUSE_WORD
    minutes = seconds / 60.0
    if minutes < 90:
        return f"{word} · {int(round(minutes))} min"
    hours = minutes / 60.0
    if abs(hours - round(hours)) <= 0.2:
        return f"{word} · {int(round(hours))} h"
    half = round(hours * 2) / 2
    text = f"{half:.1f}".replace(".", ",")
    if text.endswith(",0"):
        text = text[:-2]
    return f"{word} · {text} h"


def _hold_for_gap(seconds: float) -> float:
    """Short stops stay brief. Multi-hour gaps get a slightly longer hold."""
    if seconds <= cfg.SHORT_PAUSE_S:
        return cfg.SHORT_HOLD_S
    if seconds >= cfg.LONG_PAUSE_S:
        return cfg.LONG_HOLD_S
    return cfg.MID_HOLD_S


def _ride_pauses(df: pd.DataFrame, dist: np.ndarray) -> list[dict]:
    """Hold where the next ride starts at least MIN_PAUSE_GAP_S later. The clock jumps either way."""
    groups = [group for _, group in df.groupby("ride_id", sort=False)]
    pauses = []
    for done, nxt in zip(groups, groups[1:]):
        gap = float(nxt["t_start"].iloc[0] - done["t_end"].iloc[-1])
        if gap < cfg.MIN_PAUSE_GAP_S:
            continue
        end_row = int(done.index[-1])
        pauses.append({
            "dist": float(dist[end_row + 1]),
            "gap_s": gap,
            "hold_s": _hold_for_gap(gap),
            "label": _gap_label(gap),
            "clock": float(nxt["t_start"].iloc[0]),
        })
    return pauses


def _timeline(dist: np.ndarray, effort: np.ndarray, pauses: list[dict]) -> tuple[list[dict], float]:
    total_e = float(effort[-1]) or 1.0
    pieces = []
    prev = 0.0
    clock = 0.0
    for pause in pauses:
        cut = float(np.interp(pause["dist"], dist, effort))
        dur = MOVE_S * max(0.0, cut - prev) / total_e
        pieces.append({"kind": "move", "e0": prev, "e1": cut, "t0": clock, "t1": clock + dur})
        clock += dur
        hold = float(pause["hold_s"])
        pieces.append({
            "kind": "pause", "t0": clock, "t1": clock + hold,
            "dist": pause["dist"], "label": pause["label"], "clock": pause["clock"], "e": cut,
        })
        clock += hold
        prev = cut
    dur = MOVE_S * max(0.0, total_e - prev) / total_e
    pieces.append({"kind": "move", "e0": prev, "e1": total_e, "t0": clock, "t1": clock + dur})
    return pieces, clock + dur


def _ride_time_at_dist(dist_now: float, dist: np.ndarray, effort: np.ndarray, pieces: list[dict]) -> float:
    """Seconds into the ride timeline (after the intro) when the playhead reaches dist_now."""
    effort_now = float(np.interp(dist_now, dist, effort))
    for piece in pieces:
        if piece["kind"] != "move":
            continue
        if piece["e0"] - 1e-6 <= effort_now <= piece["e1"] + 1e-6:
            span = piece["e1"] - piece["e0"]
            local = 0.0 if span <= 1e-9 else (effort_now - piece["e0"]) / span
            local = float(np.clip(local, 0.0, 1.0))
            return piece["t0"] + local * (piece["t1"] - piece["t0"])
    return float(pieces[-1]["t1"]) if pieces else 0.0


def _dist_at_ride_time(ride_t: float, dist: np.ndarray, effort: np.ndarray, pieces: list[dict]) -> float:
    for piece in pieces:
        if ride_t > piece["t1"] + 1e-9:
            continue
        if piece["kind"] == "pause":
            return float(piece["dist"])
        dur = piece["t1"] - piece["t0"]
        local = 0.0 if dur <= 1e-9 else float(np.clip((ride_t - piece["t0"]) / dur, 0.0, 1.0))
        span = piece["e1"] - piece["e0"]
        effort_now = piece["e0"] if span <= 1e-9 else piece["e0"] + local * span
        return float(np.interp(effort_now, effort, dist))
    return float(dist[-1])


def _schedule_callouts(pins: list[dict], dist: np.ndarray, effort: np.ndarray, pieces: list[dict], ride_span: float) -> None:
    """Keep a landmark off a pause and at least CALLOUT_GAP_S after the hold.

    A sight that sits before the pause is cut when the hold starts. A sight
    that would open too soon afterwards is delayed. If that delay leaves the
    name far from its pin, or leaves almost no time before the next hold or
    the end, the pause wins and the name is omitted.
    """
    pauses = [piece for piece in pieces if piece["kind"] == "pause"]
    for pin in pins:
        natural = _ride_time_at_dist(pin["dist"], dist, effort, pieces)
        pin["natural_s"] = natural
        pin["show_s"] = natural
        pin["cut_s"] = None
        pin["show"] = True
        pin["reason"] = ""
        fade_in = natural - CALL_BEFORE_S
        for pause in pauses:
            quiet_end = pause["t1"] + cfg.CALLOUT_GAP_S
            fade_out = pin["show_s"] + CALL_AFTER_S
            if pin["cut_s"] is not None:
                fade_out = min(fade_out, pin["cut_s"])
            if fade_out <= pause["t0"] + 1e-6:
                continue
            if fade_in >= quiet_end - 1e-6:
                continue
            if pin["natural_s"] <= pause["t0"] + 1e-3:
                pin["cut_s"] = pause["t0"]
                visible = pause["t0"] - (pin["natural_s"] - CALL_BEFORE_S)
                if visible < 0.28:
                    pin["show"] = False
                    pin["reason"] = "cut by pause"
                break
            next_block = ride_span
            for later in pauses:
                if later["t0"] > pause["t1"] + 1e-6:
                    next_block = later["t0"]
                    break
            visible = next_block - quiet_end
            if visible < 0.55:
                pin["show"] = False
                pin["reason"] = "no room after pause"
                break
            pin["show_s"] = quiet_end + CALL_BEFORE_S
            fade_in = quiet_end
            playhead = _dist_at_ride_time(pin["show_s"], dist, effort, pieces)
            if abs(playhead - pin["dist"]) > 1400.0:
                pin["show"] = False
                pin["reason"] = "past the place"
                break


def frame_for_dist(track: dict, dist_now: float) -> int:
    effort = float(np.interp(dist_now, track["dist"], track["effort"]))
    for piece in track["timeline"]:
        if piece["kind"] != "move":
            continue
        if piece["e0"] - 1e-6 <= effort <= piece["e1"] + 1e-6:
            span = piece["e1"] - piece["e0"]
            local = 0.0 if span <= 1e-9 else (effort - piece["e0"]) / span
            local = float(np.clip(local, 0.0, 1.0))
            moment = piece["t0"] + local * (piece["t1"] - piece["t0"])
            return int(round((INTRO_S + moment) * FPS))
    return int(round(INTRO_S * FPS))


def dwell_report(track: dict) -> None:
    print(
        f"Average {track['avg_kmh']:.1f} km/h, "
        f"start and end offset {track['anon_start_m']:.0f} m, apart {track['anon_apart_m']:.0f} m, "
        f"motion {MOVE_S:.1f} s + {len(track['pauses'])} pauses"
    )
    for pause in track["pauses"]:
        print(f"  {pause['label']:16} at {pause['dist']/1000:5.2f} km  hold {pause['hold_s']:.1f} s")
    for pin in track["pins"]:
        if pin["show"]:
            notes = []
            if abs(pin["show_s"] - pin["natural_s"]) > 0.05:
                notes.append(f"delayed {pin['show_s'] - pin['natural_s']:.2f} s")
            if pin["cut_s"] is not None:
                notes.append("ends at pause")
            note = "callout" + (f" ({', '.join(notes)})" if notes else "")
        else:
            note = f"omitted ({pin['reason']})"
        print(f"  {pin['name']:24} {pin['dist']/1000:5.2f} km  {note}")


def fetch_basemap(track: dict) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    west = track["west"] - PAD_LON
    east = track["east"] + PAD_LON
    south = track["south"] - PAD_LAT
    north = track["north"] + PAD_LAT
    ctx.set_cache_dir(str(ROOT / "cache" / "contextily"))
    ctx_tile.USER_AGENT = UA
    tiles = ctx.howmany(west, south, east, north, ZOOM, ll=True)
    print(f"Loading map, zoom {ZOOM}, {tiles} tiles ...", flush=True)
    image, extent = ctx.bounds2img(
        west, south, east, north,
        zoom=ZOOM,
        source=ctx.providers.Esri.WorldGrayCanvas,
        ll=True,
        n_connections=4,
        max_retries=3,
        timeout=30,
    )
    if image.shape[2] == 4:
        image = image[..., :3]
    image = np.ascontiguousarray(image)
    print(f"Map {image.shape[1]}×{image.shape[0]} px", flush=True)
    return image, tuple(float(v) for v in extent)


def add_snowflake(ax, cx: float, cy: float, radius: float) -> list:
    lines = []
    for arm in range(6):
        angle = np.deg2rad(-90 + arm * 60)
        tip_x = cx + radius * np.cos(angle)
        tip_y = cy + radius * np.sin(angle)
        lines.append(ax.plot([cx, tip_x], [cy, tip_y], color=BLUE, lw=2.6, solid_capstyle="round", zorder=6)[0])
        branch_x = cx + 0.56 * radius * np.cos(angle)
        branch_y = cy + 0.56 * radius * np.sin(angle)
        for delta in (-48, 48):
            branch = angle + np.deg2rad(delta)
            lines.append(ax.plot(
                [branch_x, branch_x + 0.30 * radius * np.cos(branch)],
                [branch_y, branch_y + 0.30 * radius * np.sin(branch)],
                color=BLUE, lw=2.1, solid_capstyle="round", zorder=6,
            )[0])
    return lines


def rounded(ax, x, y, w, h, radius, z, dy=0.0, color="white", alpha=1.0):
    patch = FancyBboxPatch(
        (x, y + dy), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=color, edgecolor="none", alpha=alpha, zorder=z,
    )
    ax.add_patch(patch)
    return patch


def build_figure(track: dict, mosaic, extent):
    plt.rcParams["font.family"] = FONT_FAMILY
    fig = plt.figure(figsize=FIGSIZE, dpi=DPI, facecolor="#E7E9ED")
    map_ax = fig.add_axes([0, 0, 1, 1], zorder=0)
    hud = fig.add_axes([0, 0, 1, 1], zorder=1)
    for ax in (map_ax, hud):
        ax.set_axis_off()
        ax.set_aspect("auto")
    hud.patch.set_alpha(0)
    map_ax.set_facecolor("#E7E9ED")

    left, right, bottom, top = extent
    image = map_ax.imshow(
        np.full((HEIGHT, WIDTH, 3), 231, dtype=np.uint8),
        extent=(left, right, bottom, top),
        origin="upper", interpolation="bilinear", zorder=1, aspect="auto",
    )
    full = LineCollection([], colors=(0, 0, 0, 0), linewidths=5.4, capstyle="round", joinstyle="round", zorder=3)
    casing = LineCollection([], colors=(1, 1, 1, 0), linewidths=8.4, capstyle="round", joinstyle="round", zorder=4)
    heat = LineCollection([], colors=(0, 0, 0, 0), linewidths=5.2, capstyle="round", joinstyle="round", zorder=5)
    map_ax.add_collection(full)
    map_ax.add_collection(casing)
    map_ax.add_collection(heat)

    ghosts = [
        map_ax.scatter([], [], s=size, c=CYAN, linewidths=0, zorder=6, alpha=alpha)
        for size, alpha in ((70, 0.10), (46, 0.16), (26, 0.22))
    ]
    glow_outer = map_ax.scatter([], [], s=2600, c=CYAN, linewidths=0, zorder=7, alpha=0.16)
    glow_mid = map_ax.scatter([], [], s=720, c=CYAN, linewidths=0, zorder=8, alpha=0.32)
    ring = map_ax.scatter([], [], s=240, c="white", edgecolors=CYAN, linewidths=2.8, zorder=9)
    core = map_ax.scatter([], [], s=78, c=CYAN, linewidths=0, zorder=10)

    margin = 56
    temp_w, temp_h = 292, 118
    temp_x, temp_y = margin, HEIGHT - margin - temp_h
    temp_shadow = rounded(hud, temp_x, temp_y, temp_w, temp_h, 28, z=3, dy=-7, color=SHADOW, alpha=0.22)
    temp_card = rounded(hud, temp_x, temp_y, temp_w, temp_h, 28, z=4, color=CARD)
    flakes = add_snowflake(hud, temp_x + 48, temp_y + 68, 16)
    temp_text = hud.text(
        temp_x + 86, temp_y + 70, "",
        fontproperties=face(34, "bold"), color=BLUE, va="center", zorder=8,
    )
    clock_text = hud.text(
        temp_x + 88, temp_y + 30, "",
        fontproperties=face(15, "medium"), color=MUTED, va="center", zorder=8,
    )

    speed_w, speed_h = 390, 176
    speed_x, speed_y = WIDTH - margin - speed_w, HEIGHT - margin - speed_h
    speed_shadow = rounded(hud, speed_x, speed_y, speed_w, speed_h, 28, z=3, dy=-7, color=SHADOW, alpha=0.22)
    speed_card = rounded(hud, speed_x, speed_y, speed_w, speed_h, 28, z=4, color=CARD)
    speed_num = hud.text(
        speed_x + 214, speed_y + 108, "",
        fontproperties=face(72, "bold"), color=BLUE, va="center", ha="right", zorder=8,
    )
    speed_unit = hud.text(
        speed_x + 230, speed_y + 92, "km/h",
        fontproperties=face(18, "medium"), color=MUTED, va="center", ha="left", zorder=8,
    )
    dist_text = hud.text(
        speed_x + 214, speed_y + 40, "",
        fontproperties=face(18, "bold"), color=INK, va="center", ha="right", zorder=8,
    )

    bar_h = 78
    bar_y = 36
    bar_w = WIDTH - 2 * margin
    bar_shadow = rounded(hud, margin, bar_y, bar_w, bar_h, 24, z=3, dy=-7, color=SHADOW, alpha=0.22)
    bar = rounded(hud, margin, bar_y, bar_w, bar_h, 24, z=4, color=CARD)
    street_caption = hud.text(
        margin + 32, bar_y + 52, cfg.STREET_CAPTION,
        fontproperties=face(12, "medium"), color=MUTED, va="center", zorder=8,
    )
    street_value = hud.text(
        margin + 32, bar_y + 24, "",
        fontproperties=face(22, "bold"), color=INK, va="center", ha="left", zorder=8,
    )
    power_caption = hud.text(
        margin + bar_w - 32, bar_y + 52, cfg.POWER_CAPTION,
        fontproperties=face(12, "medium"), color=MUTED, va="center", ha="right", zorder=8,
    )
    power_value = hud.text(
        margin + bar_w - 32, bar_y + 24, "",
        fontproperties=face(26, "bold"), color=INK, va="center", ha="right", zorder=8,
    )
    callout = hud.text(
        WIDTH / 2, HEIGHT * 0.665, "",
        ha="center", va="center",
        fontproperties=face(22, "bold"), color=INK, alpha=0, zorder=9,
        bbox=dict(boxstyle="round,pad=0.48", facecolor="white", edgecolor="#D7E6F5", linewidth=1.15),
    )
    pause_label = hud.text(
        WIDTH / 2, HEIGHT * 0.58, "",
        ha="center", va="bottom",
        fontproperties=face(18, "bold"), color=INK, alpha=0, zorder=9,
        bbox=dict(boxstyle="round,pad=0.42", facecolor="white", edgecolor="#E4E8EE", linewidth=1.0),
    )
    summary_w, summary_h = 760, 292
    summary_x = (WIDTH - summary_w) / 2
    summary_y = 148
    summary_shadow = rounded(hud, summary_x, summary_y, summary_w, summary_h, 32, z=5, dy=-8, color=SHADOW, alpha=0)
    summary_card = rounded(hud, summary_x, summary_y, summary_w, summary_h, 32, z=6, color=CARD, alpha=0)
    summary_lines = [
        hud.text(WIDTH / 2, summary_y + 242, track["date_label"], fontproperties=face(15, "medium"), color=MUTED, ha="center", va="center", alpha=0, zorder=8),
        hud.text(WIDTH / 2, summary_y + 186, "", fontproperties=face(46, "bold"), color=INK, ha="center", va="center", alpha=0, zorder=8),
        hud.text(WIDTH / 2, summary_y + 118, "", fontproperties=face(24, "bold"), color=GREEN, ha="center", va="center", alpha=0, zorder=8),
        hud.text(WIDTH / 2, summary_y + 58, "", fontproperties=face(18, "medium"), color=NAVY, ha="center", va="center", alpha=0, zorder=8),
    ]
    info_w, info_h = 700, 220
    info_x = (WIDTH - info_w) / 2
    info_y = 78
    info_shadow = rounded(hud, info_x, info_y, info_w, info_h, 32, z=5, dy=-8, color=SHADOW, alpha=0)
    info_card = rounded(hud, info_x, info_y, info_w, info_h, 32, z=6, color=CARD, alpha=0)
    ride_word = cfg.RIDE_WORD if track["n_rides"] == 1 else cfg.RIDES_WORD
    if abs(track["temp_max"] - track["temp_min"]) < 0.05:
        temp_range = temp_label(track["temp_min"])
    else:
        temp_range = f"{temp_label(track['temp_min'])} {cfg.RANGE_WORD} {temp_label(track['temp_max'])}"
    info_lines = [
        hud.text(WIDTH / 2, info_y + 172, cfg.TITLE, fontproperties=face(26, "bold"), color=INK, ha="center", va="center", alpha=0, zorder=8),
        hud.text(WIDTH / 2, info_y + 124, f"{track['date_label']}  ·  {km_label(track['total_m'])} km", fontproperties=face(18, "medium"), color=NAVY, ha="center", va="center", alpha=0, zorder=8),
        hud.text(WIDTH / 2, info_y + 84, f"{track['n_rides']} {ride_word}  ·  {temp_range}", fontproperties=face(17, "medium"), color=INK, ha="center", va="center", alpha=0, zorder=8),
        hud.text(WIDTH / 2, info_y + 44, f"{cfg.COLD_LINE}  {temp_label(track['cold_temp'])}", fontproperties=face(14, "medium"), color=MUTED, ha="center", va="center", alpha=0, zorder=8),
    ]
    hud.text(
        WIDTH - margin, bar_y + bar_h + 14, "© Esri, DeLorme, NAVTEQ",
        fontproperties=face(11, "regular"), color="#9AA4B2", ha="right", va="bottom", zorder=8,
    )
    hud.set_xlim(0, WIDTH)
    hud.set_ylim(0, HEIGHT)
    hud.autoscale(False)
    map_ax.autoscale(False)
    return fig, {
        "map_ax": map_ax,
        "hud": hud,
        "image": image,
        "mosaic": mosaic,
        "extent": extent,
        "full": full,
        "casing": casing,
        "heat": heat,
        "ghosts": ghosts,
        "glow_outer": glow_outer,
        "glow_mid": glow_mid,
        "ring": ring,
        "core": core,
        "temp_patches": (temp_shadow, temp_card),
        "flakes": flakes,
        "bar_patches": (bar_shadow, bar),
        "bar_texts": (street_caption, street_value, power_caption, power_value),
        "street": street_value,
        "power": power_value,
        "temp": temp_text,
        "clock": clock_text,
        "speed_num": speed_num,
        "speed_unit": speed_unit,
        "dist": dist_text,
        "speed_card": speed_card,
        "speed_shadow": speed_shadow,
        "callout": callout,
        "pause_label": pause_label,
        "summary_patches": (summary_shadow, summary_card),
        "summary_lines": summary_lines,
        "info_patches": (info_shadow, info_card),
        "info_lines": info_lines,
        "zoom_w": None,
        "outro_from": None,
        "snap": False,
    }


def crop_window(mosaic, extent, cx: float, cy: float, ground_w: float):
    """Window around (cx, cy). Off the tile the point stays centered on gray."""
    left, right, bottom, top = extent
    img_h, img_w = mosaic.shape[:2]
    merc_w = ground_w / COS_LAT
    merc_h = merc_w * (HEIGHT / WIDTH)
    xmin, xmax = cx - merc_w / 2, cx + merc_w / 2
    ymin, ymax = cy - merc_h / 2, cy + merc_h / 2
    col0 = (xmin - left) / (right - left) * img_w
    col1 = (xmax - left) / (right - left) * img_w
    row0 = (top - ymax) / (top - bottom) * img_h
    row1 = (top - ymin) / (top - bottom) * img_h
    c0, c1 = int(np.floor(col0)), int(np.ceil(col1))
    r0, r1 = int(np.floor(row0)), int(np.ceil(row1))
    view = np.empty((max(1, r1 - r0), max(1, c1 - c0), 3), dtype=np.uint8)
    view[:] = (231, 233, 237)
    src_c0, src_c1 = max(0, c0), min(img_w, c1)
    src_r0, src_r1 = max(0, r0), min(img_h, r1)
    if src_c1 > src_c0 and src_r1 > src_r0:
        view[src_r0 - r0:src_r1 - r0, src_c0 - c0:src_c1 - c0] = mosaic[src_r0:src_r1, src_c0:src_c1]
    return view, xmin, xmax, ymin, ymax


def sample(track: dict, dist_now: float) -> dict:
    dist = track["dist"]
    index = int(np.searchsorted(dist, dist_now, side="right"))
    index = min(max(index, 1), len(dist) - 1)
    span = dist[index] - dist[index - 1]
    weight = 1.0 if span <= 1e-6 else float(np.clip((dist_now - dist[index - 1]) / span, 0, 1))
    clock = track["t_start"][index] + weight * (track["t_end"][index] - track["t_start"][index])
    return {
        "x": (1 - weight) * track["x"][index - 1] + weight * track["x"][index],
        "y": (1 - weight) * track["y"][index - 1] + weight * track["y"][index],
        "speed": (1 - weight) * track["speed"][index - 1] + weight * track["speed"][index],
        "temp": (1 - weight) * track["temp"][index - 1] + weight * track["temp"][index],
        "clock": float(clock),
        "street": str(track["street"][index]),
        "human_w": float(track["human_w"][index]),
        "dist": dist_now,
    }


def _shot(**extra) -> dict:
    base = {
        "mode": "ride", "phase": "ride", "v": 0.0, "dist": 0.0,
        "outro": 0.0, "zoom_u": 0.0, "pause_a": 0.0, "pause_label": "",
        "pause_clock": None, "focus": 0.0, "blob": 0.0, "info": 0.0, "depart": 0.0,
    }
    base.update(extra)
    return base


def _info_alpha(t: float) -> float:
    """Overview card: fade in, hold, fade out, gone before the dive."""
    visible = min(cfg.INFO_VISIBLE_S, max(0.2, INTRO_OVERVIEW_S - 0.05))
    fade_in = min(cfg.INFO_FADE_IN_S, visible * 0.5)
    fade_out = min(cfg.INFO_FADE_OUT_S, visible * 0.4)
    if t <= 0.0 or t >= visible:
        return 0.0
    if t < fade_in:
        return smooth(t / fade_in) if fade_in else 1.0
    fade_at = visible - fade_out
    if t < fade_at or fade_out <= 0.0:
        return 1.0
    return 1.0 - smooth((t - fade_at) / fade_out)


def _blob_amount(ride_t: float, ride_span: float) -> float:
    """Large on the shared start and end point, then the normal riding point."""
    opening = 1.0 - smooth(min(1.0, ride_t / BLOB_IN_S)) if BLOB_IN_S else 0.0
    closing = 1.0 - smooth(min(1.0, max(0.0, ride_span - ride_t) / BLOB_OUT_S)) if BLOB_OUT_S else 0.0
    return max(opening, closing)


def _ride_shot(track: dict, ride_t: float) -> dict:
    pieces = track["timeline"]
    blob = _blob_amount(ride_t, track["ride_span"])
    for index, piece in enumerate(pieces):
        last = index == len(pieces) - 1
        if ride_t > piece["t1"] and not last:
            continue
        if piece["kind"] == "pause":
            elapsed = max(0.0, ride_t - piece["t0"])
            hold = max(1e-6, piece["t1"] - piece["t0"])
            fade_in = smooth(min(1.0, elapsed / 0.25))
            tail = min(0.15, hold * 0.35)
            remain = max(0.0, piece["t1"] - ride_t)
            fade_out = 1.0 if remain >= tail else smooth(remain / tail)
            return _shot(
                mode="pause", phase="pause", dist=piece["dist"],
                pause_a=fade_in * fade_out,
                pause_label=piece["label"], pause_clock=piece["clock"],
                focus=smooth(min(1.0, elapsed / 0.45)), blob=blob,
            )
        dur = piece["t1"] - piece["t0"]
        local = 0.0 if dur <= 1e-9 else float(np.clip((ride_t - piece["t0"]) / dur, 0.0, 1.0))
        span = piece["e1"] - piece["e0"]
        effort_now = piece["e0"] if span <= 1e-9 else piece["e0"] + local * span
        dist_now = float(np.interp(effort_now, track["effort"], track["dist"]))
        depart = 0.0
        if index > 0 and pieces[index - 1]["kind"] == "pause" and cfg.DEPART_S > 0:
            elapsed = max(0.0, ride_t - piece["t0"])
            depart = 1.0 - smooth(min(1.0, elapsed / cfg.DEPART_S))
        return _shot(
            mode="ride", phase="ride", v=local, dist=dist_now, blob=blob, depart=depart,
        )
    return _shot(dist=track["total_m"], blob=blob)


def scene(track: dict, frame: int) -> dict:
    total = INTRO_S + track["ride_span"] + OUTRO_S
    t = frame / FPS
    if frame >= FPS * total - 1:
        t = total
    if t < INTRO_OVERVIEW_S:
        return _shot(mode="intro", phase="overview", v=1.0, dist=0.0, blob=1.0, info=_info_alpha(t))
    if t < INTRO_S:
        v = smooth((t - INTRO_OVERVIEW_S) / INTRO_DIVE_S) if INTRO_DIVE_S else 1.0
        return _shot(mode="intro", phase="dive", v=v, dist=0.0, zoom_u=v, blob=1.0)
    if t < INTRO_S + track["ride_span"]:
        return _ride_shot(track, t - INTRO_S)
    raw = (t - INTRO_S - track["ride_span"]) / OUTRO_S if OUTRO_S else 1.0
    card = smooth(min(1.0, raw / cfg.OUTRO_CARD_PORTION)) if cfg.OUTRO_CARD_PORTION else 1.0
    zoom_u = smooth(min(1.0, raw / cfg.OUTRO_ZOOM_PORTION)) if cfg.OUTRO_ZOOM_PORTION else 1.0
    return _shot(mode="outro", phase="outro", v=card, dist=track["total_m"], outro=card, zoom_u=zoom_u, blob=1.0)


def public_street(track: dict, dist_now: float, street: str) -> str:
    if dist_now <= ANON_LABEL_M:
        return cfg.START_LABEL
    if track["total_m"] - dist_now <= ANON_LABEL_M:
        return cfg.END_LABEL
    return shorten(street, 36)


def _visible_segments(track: dict) -> np.ndarray:
    """The first and last metres stay under the large point."""
    seg_dist = track["seg_dist"]
    total = float(track["total_m"])
    return (seg_dist >= TRAIL_HIDE_M) & (total - seg_dist >= TRAIL_HIDE_M)


def paint_trail(artists, track: dict, dist_now: float, mode: str, outro: float, phase: str, intro_v: float) -> None:
    seg_dist = track["seg_dist"]
    empty = np.zeros((0, 2, 2))
    shown = _visible_segments(track)
    if mode == "intro":
        scale = 0.92 if phase == "overview" else 0.92 * (1.0 - intro_v)
        if scale < 0.04 or not np.any(shown):
            artists["full"].set_segments(empty)
        else:
            alpha = np.full(int(np.count_nonzero(shown)), scale)
            artists["full"].set_segments(track["seg_xy"][shown])
            artists["full"].set_colors(np.column_stack([track["seg_rgb"][shown], alpha]))
        artists["casing"].set_segments(empty)
        artists["heat"].set_segments(empty)
        return
    age = dist_now - seg_dist
    choose = shown & (seg_dist <= dist_now + 0.5) & (age >= 0.0) & (age <= TRAIL_GONE_M)
    if not np.any(choose):
        artists["casing"].set_segments(empty)
        artists["heat"].set_segments(empty)
    else:
        fade = np.clip((age[choose] - TRAIL_STRONG_M) / (TRAIL_GONE_M - TRAIL_STRONG_M), 0.0, 1.0)
        alpha = 0.98 * (1.0 - fade) ** 1.8
        rgb = track["seg_rgb"][choose]
        artists["casing"].set_segments(track["seg_xy"][choose])
        artists["heat"].set_segments(track["seg_xy"][choose])
        artists["casing"].set_colors(np.column_stack([np.ones_like(rgb), alpha * 0.85]))
        artists["heat"].set_colors(np.column_stack([rgb, alpha]))
    if mode == "outro" and np.any(shown):
        ghost = np.full(int(np.count_nonzero(shown)), 0.22 * outro)
        artists["full"].set_segments(track["seg_xy"][shown])
        artists["full"].set_colors(np.column_stack([track["seg_rgb"][shown], ghost]))
    else:
        artists["full"].set_segments(empty)


def point_rgb(speed: float, mode: str, depart: float) -> np.ndarray:
    """Blue while held, then a short blend back to the current speed color."""
    riding = speed_rgb(speed)
    if mode == "pause" or depart >= 1.0:
        return speed_rgb(0.0)
    if depart <= 0.0:
        return riding
    return speed_rgb(0.0) * depart + riding * (1.0 - depart)


def place_point(artists, track: dict, here: dict, frame: int, mode: str, blob: float, depart: float = 0.0) -> None:
    rgb = point_rgb(here["speed"], mode, depart)
    held = mode == "pause"
    pulse_amp = 0.035 if held else 0.07 + 0.09 * depart
    rate = 0.22 if held else 0.42 + 0.35 * depart
    pulse = 1.0 + pulse_amp * np.sin(frame * rate)
    scale = lerp(1.0, BLOB_SCALE, blob)
    area = scale * scale
    flash = 1.0 + (0.0 if held else 0.28 * depart)
    xy = np.array([[here["x"], here["y"]]])
    artists["glow_outer"].set_offsets(xy)
    artists["glow_mid"].set_offsets(xy)
    artists["ring"].set_offsets(xy)
    artists["core"].set_offsets(xy)
    artists["glow_outer"].set_facecolor(rgb)
    artists["glow_mid"].set_facecolor(rgb)
    artists["core"].set_facecolor(rgb)
    artists["ring"].set_edgecolor(rgb)
    if held:
        outer_a, mid_a = 0.30, 0.52
    else:
        outer_a = lerp(0.18, 0.55, depart)
        mid_a = lerp(0.38, 0.78, depart)
    artists["glow_outer"].set_alpha(outer_a)
    artists["glow_mid"].set_alpha(mid_a)
    artists["glow_outer"].set_sizes([(3400 if held else 2600) * pulse * area * flash])
    artists["glow_mid"].set_sizes([(980 if held else 720) * pulse * area * flash])
    artists["ring"].set_sizes([(300 if held else 240) * pulse * area])
    artists["core"].set_sizes([(96 if held else 78) * pulse * area])
    for ghost, back, alpha, size in zip(artists["ghosts"], (22, 48, 84), (0.34, 0.2, 0.1), (90, 58, 36)):
        if mode != "ride" or here["speed"] < 8:
            ghost.set_offsets(np.zeros((0, 2)))
            continue
        trail = sample(track, max(0.0, here["dist"] - back * (0.55 + here["speed"] / 28.0)))
        ghost.set_offsets([[trail["x"], trail["y"]]])
        ghost.set_facecolor(rgb)
        ghost.set_alpha(alpha)
        ghost.set_sizes([size])


def set_group_alpha(artists, alpha: float) -> None:
    for patch in (artists["speed_shadow"], artists["temp_patches"][0], artists["bar_patches"][0]):
        patch.set_alpha(0.22 * alpha)
    for patch in (artists["speed_card"], artists["temp_patches"][1], artists["bar_patches"][1]):
        patch.set_alpha(alpha)
    for text in (
        artists["speed_num"], artists["speed_unit"], artists["dist"],
        artists["temp"], artists["clock"], *artists["bar_texts"],
    ):
        text.set_alpha(alpha)
    for line in artists["flakes"]:
        line.set_alpha(alpha)


def active_callout(track: dict, frame: int) -> tuple[dict, float] | None:
    """One landmark label. It fades in before the pin and yields to a pause."""
    shown = None
    best = 1e9
    ride_t = frame / FPS - INTRO_S
    for pin in track["pins"]:
        if not pin.get("show", True):
            continue
        center = float(pin["show_s"])
        after = CALL_AFTER_S
        if pin.get("cut_s") is not None:
            after = min(after, float(pin["cut_s"]) - center)
        if after <= -CALL_BEFORE_S + 0.2:
            continue
        dt = ride_t - center
        if dt < -CALL_BEFORE_S or dt > after:
            continue
        if abs(dt) >= best:
            continue
        best = abs(dt)
        tail = min(0.4, max(0.12, max(0.05, after + CALL_BEFORE_S) * 0.35))
        if dt < 0:
            alpha = smooth((dt + CALL_BEFORE_S) / CALL_BEFORE_S) if CALL_BEFORE_S else 1.0
        else:
            alpha = 1.0
        if dt > after - tail:
            fade = smooth((after - dt) / tail) if tail else 0.0
            alpha *= fade
        shown = (pin, alpha)
    return shown


def draw(frame: int, track: dict, artists) -> None:
    shot = scene(track, frame)
    here = sample(track, shot["dist"])
    if shot["mode"] == "intro":
        start = sample(track, 0.0)
        if shot["phase"] == "overview":
            cx, cy = track["center_x"], track["center_y"]
            ground = track["fit_ground_m"]
        else:
            cx = lerp(track["center_x"], start["x"], shot["v"])
            cy = lerp(track["center_y"], start["y"], shot["v"])
            ground = lerp(track["fit_ground_m"], FOLLOW_M, shot["v"])
        artists["zoom_w"] = ground
    else:
        speed_u = float(np.clip(here["speed"] / 32.0, 0.0, 1.0))
        follow = FOLLOW_M * lerp(1.0 + FOLLOW_VARIATION, 1.0 - FOLLOW_VARIATION, speed_u)
        if shot["mode"] == "pause":
            target = lerp(follow, FOLLOW_M * 0.90, shot["focus"])
        elif shot["mode"] == "outro":
            if artists["outro_from"] is None:
                artists["outro_from"] = artists["zoom_w"] or follow
            target = lerp(artists["outro_from"], OUTRO_GROUND_M, shot["zoom_u"])
        else:
            target = follow
        if artists["snap"] or artists["zoom_w"] is None:
            artists["zoom_w"] = target
        else:
            artists["zoom_w"] = artists["zoom_w"] + (target - artists["zoom_w"]) * 0.05
        cx, cy = here["x"], here["y"]
        ground = artists["zoom_w"]
        # Applied on the frame, not the smoothed target, so the 0.35 s depart reads as a small zoom-in.
        if shot["mode"] == "ride" and shot["depart"] > 0.0:
            ground *= 1.0 - cfg.DEPART_ZOOM * shot["depart"]
    view, xmin, xmax, ymin, ymax = crop_window(artists["mosaic"], artists["extent"], cx, cy, ground)
    artists["image"].set_data(view)
    artists["image"].set_extent((xmin, xmax, ymin, ymax))
    artists["map_ax"].set_xlim(xmin, xmax)
    artists["map_ax"].set_ylim(ymin, ymax)
    paint_trail(artists, track, shot["dist"], shot["mode"], shot["outro"], shot["phase"], shot["v"])
    place_point(artists, track, here, frame, shot["mode"], shot["blob"], shot["depart"])

    if shot["mode"] == "pause":
        here["speed"] = 0.0
    rgb = point_rgb(here["speed"], shot["mode"], shot["depart"])
    if shot["mode"] == "intro" and shot["phase"] == "dive":
        hud_alpha = shot["v"]
    elif shot["mode"] == "intro":
        hud_alpha = 0.0
    else:
        hud_alpha = 1.0 - shot["outro"]
    set_group_alpha(artists, hud_alpha)
    artists["speed_num"].set_text(f"{here['speed']:.0f}")
    artists["speed_num"].set_color(rgb)
    artists["speed_num"].set_alpha(hud_alpha)
    artists["dist"].set_text(f"{km_label(here['dist'])} km")
    artists["street"].set_text(public_street(track, here["dist"], here["street"]))
    artists["power"].set_text(f"{here['human_w']:.0f} W")
    artists["temp"].set_text(temp_label(here["temp"]))
    clock = shot["pause_clock"] if shot["mode"] == "pause" and shot["pause_clock"] else here["clock"]
    artists["clock"].set_text(datetime.fromtimestamp(clock, ZONE).strftime("%H:%M:%S"))
    if shot["mode"] == "pause":
        artists["clock"].set_fontproperties(face(21, "bold"))
        artists["clock"].set_color(INK)
    else:
        artists["clock"].set_fontproperties(face(15, "medium"))
        artists["clock"].set_color(MUTED)
    artists["clock"].set_alpha(hud_alpha)

    pause_show = shot["pause_a"] if shot["mode"] in ("pause", "ride") else 0.0
    artists["pause_label"].set_text(shot["pause_label"] if pause_show > 0.03 else "")
    artists["pause_label"].set_alpha(pause_show)
    if pause_show > 0.03:
        px, py = artists["map_ax"].transData.transform((here["x"], here["y"]))
        artists["pause_label"].set_position((
            float(np.clip(px, 240, WIDTH - 240)),
            float(np.clip(py + 86, 170, HEIGHT - 200)),
        ))

    call = active_callout(track, frame) if shot["mode"] == "ride" and pause_show < 0.12 else None
    show = call[1] if call else 0.0
    pin = call[0] if call else None
    artists["callout"].set_text(pin["name"] if pin and show > 0.03 else "")
    artists["callout"].set_alpha(show)
    if pin is not None and show > 0.03:
        px, py = artists["map_ax"].transData.transform((pin["x"], pin["y"]))
        label_y = py + 92
        if label_y > HEIGHT - 210:
            label_y = py - 92
        artists["callout"].set_position((
            float(np.clip(px, 260, WIDTH - 260)),
            float(np.clip(label_y, 160, HEIGHT - 190)),
        ))

    summary_a = shot["outro"]
    for patch in artists["summary_patches"]:
        patch.set_alpha(summary_a if patch is artists["summary_patches"][1] else 0.2 * summary_a)
    lines = artists["summary_lines"]
    for line in lines:
        line.set_alpha(summary_a)
    lines[0].set_text(track["date_label"])
    lines[1].set_text(f"{km_label(track['total_m'])} km")
    lines[2].set_text(f"Ø  {track['avg_kmh']:.1f} km/h".replace(".", ","))
    lines[3].set_text(f"{cfg.COLD_LINE}   {temp_label(track['cold_temp'])}  ·  {track['cold_when']}")
    info_a = shot["info"]
    for patch in artists["info_patches"]:
        patch.set_alpha(info_a if patch is artists["info_patches"][1] else 0.20 * info_a)
    for line in artists["info_lines"]:
        line.set_alpha(info_a)
    artists["hud"].set_xlim(0, WIDTH)
    artists["hud"].set_ylim(0, HEIGHT)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a follow-camera film from a personal ride CSV.",
    )
    parser.add_argument("--csv", type=Path, default=CSV_PATH, help="Segment CSV")
    parser.add_argument("--meta", type=Path, default=META_PATH, help="Ride metadata CSV")
    parser.add_argument("--output", type=Path, default=OUTPUT_VIDEO, help="MP4 to write")
    parser.add_argument("--ride-id", default=RIDE_ID, help="One ride_id. Default: every ride, in file order")
    parser.add_argument("--schedule", action="store_true", help="Print pauses and sights, then exit")
    parser.add_argument("--preview", action="store_true", help="Write a few PNG frames and exit")
    parser.add_argument("--preview-dir", type=Path, default=ROOT / "preview")
    parser.add_argument("--frames", type=int, default=None, help="Render only the first N frames")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    track = load_track(args.csv, args.ride_id, args.meta)
    duration = INTRO_S + track["ride_span"] + OUTRO_S
    n_frames = int(round(FPS * duration))
    if args.frames is not None:
        if args.frames < 1:
            raise SystemExit("--frames must be at least 1")
        n_frames = min(n_frames, args.frames)
    print(
        f"{track['n']} points, rides {track['rides']} ({track['n_rides']}), "
        f"{track['date_label']}, {km_label(track['total_m'])} km, "
        f"{temp_label(track['temp_min'])} .. {temp_label(track['temp_max'])}, "
        f"{len(track['pins'])} sights, {n_frames} frames ({duration:.1f} s)",
        flush=True,
    )
    dwell_report(track)
    if args.schedule:
        return
    if not args.preview and shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is not on PATH. Install it, then run this script again.")
    mosaic, extent = fetch_basemap(track)
    fig, artists = build_figure(track, mosaic, extent)

    if args.preview:
        out = args.preview_dir
        out.mkdir(parents=True, exist_ok=True)
        full = int(round(FPS * duration))
        marks = [
            ("infofade", int(0.15 * FPS)),
            ("overview", int(1.0 * FPS)),
            ("infogone", int(2.3 * FPS)),
            ("start", int((INTRO_S + 0.12) * FPS)),
            ("folge", int((INTRO_S + 1.6) * FPS)),
        ]
        for piece in track["timeline"]:
            if piece["kind"] != "pause":
                continue
            slug = "".join(ch for ch in piece["label"] if ch.isalnum())[:12]
            marks.append((slug, int(round((INTRO_S + (piece["t0"] + piece["t1"]) / 2) * FPS))))
            marks.append((f"depart{slug}", int(round((INTRO_S + piece["t1"] + 0.15) * FPS))))
        marks.append(("ziel", int((INTRO_S + track["ride_span"] - 0.45) * FPS)))
        marks.append(("ziellabel", frame_for_dist(track, max(0.0, track["total_m"] - 110.0))))
        for pin in track["pins"]:
            if not pin.get("show", True):
                continue
            slug = "".join(ch for ch in pin["name"].lower() if ch.isalnum())[:18]
            marks.append((slug, int(round((INTRO_S + pin["show_s"]) * FPS))))
        marks.append(("finale", full - 6))
        artists["snap"] = True
        for name, frame in marks:
            frame = min(max(0, frame), full - 1)
            artists["zoom_w"] = None
            artists["outro_from"] = None
            draw(frame, track, artists)
            path = out / f"{name}_{frame}.png"
            fig.savefig(path, dpi=DPI, facecolor=fig.get_facecolor())
            print(f"Preview {path}", flush=True)
        plt.close(fig)
        return

    def animate(frame: int):
        draw(frame, track, artists)
        return []

    ani = animation.FuncAnimation(
        fig, animate, frames=n_frames, blit=False, interval=1000 / FPS, repeat=False
    )
    shown = n_frames / FPS
    print(f"Rendering video ({n_frames} frames, {shown:.1f} s) ...", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".part.mp4")

    def report(i, total):
        if i % 60 == 0 or i == total - 1:
            print(f"  Frame {i + 1}/{total}", flush=True)

    writer = animation.FFMpegWriter(fps=FPS, bitrate=7000, extra_args=["-pix_fmt", "yuv420p"])
    try:
        ani.save(str(tmp), writer=writer, dpi=DPI, progress_callback=report)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    plt.close(fig)
    tmp.replace(args.output)
    print(f"Done: {args.output}", flush=True)


if __name__ == "__main__":
    main()
