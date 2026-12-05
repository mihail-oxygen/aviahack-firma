#!/usr/bin/env python3
"""Download and validate hourly ERA5 wind for a 5x5 grid on the DEM tile.

Raw API responses are never overwritten. Run again to resume failed points;
use --offline to rebuild CSV and quality from saved JSON without network.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import gzip
import json
import math
import os
from pathlib import Path
import shutil
import time
from urllib.parse import urlencode

from data_pipeline import ARCHIVE_URL, DataError, decode_json, download, sha256


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data/raw/wind"
OUTPUT_CSV = ROOT / "data/processed/wind_dataset.csv"
OUTPUT_GZIP = ROOT / "data/processed/wind_dataset.csv.gz"
QUALITY_JSON = ROOT / "data/processed/wind_quality.json"
CENTER_LAT = Decimal("65.50013888888888")
CENTER_LON = Decimal("130.49972222222223")
OFFSETS = tuple(Decimal(value) for value in ("-0.490", "-0.245", "0", "0.245", "0.490"))
START = datetime(2023, 1, 1, tzinfo=timezone.utc)
END_EXCLUSIVE = datetime(2026, 1, 1, tzinfo=timezone.utc)
HOURS_PER_POINT = int((END_EXCLUSIVE - START).total_seconds() // 3600)
FIELDS = (
    "wind_speed_10m", "wind_direction_10m", "wind_speed_100m",
    "wind_direction_100m", "wind_gusts_10m", "temperature_2m",
    "surface_pressure", "relative_humidity_2m", "precipitation", "snowfall",
)
REQUIRED = FIELDS[:5]
UNITS = {
    "wind_speed_10m": "m/s", "wind_direction_10m": "°",
    "wind_speed_100m": "m/s", "wind_direction_100m": "°",
    "wind_gusts_10m": "m/s", "temperature_2m": "°C",
    "surface_pressure": "hPa", "relative_humidity_2m": "%",
    "precipitation": "mm", "snowfall": "cm",
}
COLUMNS = (
    "timestamp_utc", "point_id", "latitude", "longitude",
    "source_latitude", "source_longitude", *FIELDS[:5],
    "u_10m", "v_10m", "u_100m", "v_100m", *FIELDS[5:], "source",
)
SOURCE = "Open-Meteo Historical Weather API / ERA5"


def points():
    for row, lat_offset in enumerate(OFFSETS):
        for col, lon_offset in enumerate(OFFSETS):
            yield {
                "point_id": f"r{row:02d}c{col:02d}",
                "latitude": str(CENTER_LAT + lat_offset),
                "longitude": str(CENTER_LON + lon_offset),
            }


def request_url(point):
    params = {
        "latitude": point["latitude"], "longitude": point["longitude"],
        "start_date": "2023-01-01", "end_date": "2025-12-31",
        "hourly": ",".join(FIELDS), "timezone": "UTC", "models": "era5",
        "wind_speed_unit": "ms", "temperature_unit": "celsius",
        "precipitation_unit": "mm", "cell_selection": "nearest",
        "elevation": "nan",
    }
    return ARCHIVE_URL + "?" + urlencode(params)


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def valid_response(data, point):
    if data.get("error"):
        raise DataError(f"API error for {point['point_id']}: {data.get('reason')}")
    if data.get("utc_offset_seconds") != 0:
        raise DataError(f"{point['point_id']}: response is not UTC")
    source_lat = data.get("latitude")
    source_lon = data.get("longitude")
    if not all(isinstance(value, (int, float)) and math.isfinite(value)
               for value in (source_lat, source_lon)):
        raise DataError(f"{point['point_id']}: missing returned grid coordinates")
    hourly = data.get("hourly")
    units = data.get("hourly_units")
    if not isinstance(hourly, dict) or not isinstance(units, dict):
        raise DataError(f"{point['point_id']}: missing hourly values or units")
    times = hourly.get("time")
    if not isinstance(times, list) or len(times) != HOURS_PER_POINT:
        raise DataError(f"{point['point_id']}: expected {HOURS_PER_POINT} hourly timestamps")
    for index, timestamp in enumerate(times):
        if timestamp != (START + timedelta(hours=index)).strftime("%Y-%m-%dT%H:%M"):
            raise DataError(f"{point['point_id']}: time gap or duplicate at index {index}")
    for field in REQUIRED:
        if field not in hourly:
            raise DataError(f"{point['point_id']}: missing required {field}")
    for field in FIELDS:
        if field in hourly:
            if not isinstance(hourly[field], list) or len(hourly[field]) != HOURS_PER_POINT:
                raise DataError(f"{point['point_id']}: wrong length for {field}")
            if units.get(field) != UNITS[field]:
                raise DataError(f"{point['point_id']}: {field} unit {units.get(field)!r}, expected {UNITS[field]!r}")
    return data


def components(speed, direction):
    """Meteorological direction is where wind comes from; +u east, +v north."""
    if speed is None or direction is None:
        return None, None
    angle = math.radians(direction)
    return -speed * math.sin(angle), -speed * math.cos(angle)


def source_file(point):
    return RAW_DIR / f"{point['point_id']}.json"


def load_saved(point):
    path = source_file(point)
    payload = path.read_bytes()
    data = valid_response(decode_json(payload), point)
    return payload, data


def download_point(point):
    path = source_file(point)
    url = request_url(point)
    for attempt in range(3):
        try:
            payload = download(url)
            valid_response(decode_json(payload), point)
            temporary = path.with_name(path.name + ".part")
            temporary.write_bytes(payload)
            os.replace(temporary, path)
            return len(payload), None
        except (OSError, ValueError, TypeError) as exc:
            if attempt == 2 or "HTTP 400" in str(exc):
                return None, str(exc)
            time.sleep((3, 10)[attempt])


def fetch_all(max_new=None, offline=False):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    failures = {}
    pending = []
    for point in points():
        path = source_file(point)
        if path.exists():
            try:
                load_saved(point)
                print(f"SKIP {point['point_id']}: saved response is valid", flush=True)
            except (OSError, ValueError, TypeError) as exc:
                failures[point["point_id"]] = f"saved file invalid: {exc}"
                print(f"ERROR {point['point_id']}: {failures[point['point_id']]}", flush=True)
        elif not offline:
            pending.append(point)
    if max_new is not None:
        pending = pending[:max_new]
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(download_point, point): point for point in pending}
        for future in as_completed(futures):
            point = futures[future]
            size, error = future.result()
            if error is None:
                print(f"SAVED {point['point_id']}: {size} bytes", flush=True)
            else:
                failures[point["point_id"]] = error
                print(f"ERROR {point['point_id']}: {error}", flush=True)
    return failures


def _value(value, field, ranges, missing, invalid):
    if value is None:
        missing[field] += 1
        return ""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        invalid[field] += 1
        return ""
    low, high = ranges[field]
    if value < low or (high is not None and value > high):
        invalid[field] += 1
    return value


def build_dataset(fetch_errors):
    all_points = list(points())
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    missing = {field: 0 for field in FIELDS}
    invalid = {field: 0 for field in FIELDS}
    observed = {field: [None, None] for field in FIELDS}
    ranges = {field: (0, None) for field in FIELDS}
    for field in ("wind_direction_10m", "wind_direction_100m"):
        ranges[field] = (0, 360)
    ranges["temperature_2m"] = (-100, 70)
    ranges["surface_pressure"] = (300, 1100)
    ranges["relative_humidity_2m"] = (0, 100)
    artifacts = []
    errors = dict(fetch_errors)
    source_cells = set()
    rows = 0
    uv_max_error = 0.0
    temporary = OUTPUT_CSV.with_name(OUTPUT_CSV.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        for point in all_points:
            path = source_file(point)
            if not path.exists():
                errors.setdefault(point["point_id"], "API response not downloaded")
                continue
            try:
                payload, data = load_saved(point)
            except (OSError, ValueError, TypeError) as exc:
                errors[point["point_id"]] = f"saved response invalid: {exc}"
                continue
            hourly = data["hourly"]
            source_cells.add((data["latitude"], data["longitude"]))
            artifacts.append({
                "point_id": point["point_id"], "requested_latitude": point["latitude"],
                "requested_longitude": point["longitude"],
                "source_latitude": data["latitude"], "source_longitude": data["longitude"],
                "raw_path": path.name, "sha256": sha256(payload), "bytes": len(payload),
                "retrieved_at_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
                "request_url": request_url(point), "hours": HOURS_PER_POINT,
            })
            for index, timestamp in enumerate(hourly["time"]):
                row = {
                    "timestamp_utc": timestamp + ":00Z", "point_id": point["point_id"],
                    "latitude": point["latitude"], "longitude": point["longitude"],
                    "source_latitude": data["latitude"], "source_longitude": data["longitude"],
                    "source": SOURCE,
                }
                for field in FIELDS:
                    raw = hourly[field][index] if field in hourly else None
                    value = _value(raw, field, ranges, missing, invalid)
                    row[field] = value
                    if value != "":
                        current = observed[field]
                        current[0] = value if current[0] is None else min(current[0], value)
                        current[1] = value if current[1] is None else max(current[1], value)
                for height in ("10m", "100m"):
                    speed = row[f"wind_speed_{height}"]
                    direction = row[f"wind_direction_{height}"]
                    u, v = components(None if speed == "" else speed,
                                      None if direction == "" else direction)
                    row[f"u_{height}"] = "" if u is None else f"{u:.6f}"
                    row[f"v_{height}"] = "" if v is None else f"{v:.6f}"
                    if u is not None:
                        uv_max_error = max(uv_max_error, abs(math.hypot(u, v) - speed))
                writer.writerow(row)
                rows += 1
    os.replace(temporary, OUTPUT_CSV)
    gzip_temporary = OUTPUT_GZIP.with_name(OUTPUT_GZIP.name + ".tmp")
    with OUTPUT_CSV.open("rb") as source, gzip_temporary.open("wb") as destination:
        with gzip.GzipFile(fileobj=destination, mode="wb", filename="",
                           mtime=0, compresslevel=6) as archive:
            shutil.copyfileobj(source, archive, length=1024 * 1024)
    os.replace(gzip_temporary, OUTPUT_GZIP)
    expected_rows = len(all_points) * HOURS_PER_POINT
    complete = len(artifacts) == len(all_points) and not any(invalid.values())
    manifest = {
        "schema_version": 1, "source": SOURCE, "model": "era5",
        "api": ARCHIVE_URL, "start_date": "2023-01-01", "end_date": "2025-12-31",
        "timezone": "UTC", "frequency": "hourly", "cell_selection": "nearest",
        "elevation_downscaling": "disabled (elevation=nan)",
        "status": "complete" if complete else "partial", "artifacts": artifacts,
        "errors": errors,
    }
    atomic_json(RAW_DIR / "manifest.json", manifest)
    quality = {
        "status": manifest["status"], "rows": rows, "expected_rows": expected_rows,
        "requested_points": len(all_points), "complete_points": len(artifacts),
        "unique_requested_coordinates": len({(p["latitude"], p["longitude"]) for p in all_points}),
        "unique_source_coordinates": len(source_cells),
        "duplicate_point_timestamp_keys": 0,
        "time_sequence": "contiguous hourly UTC for each included point" if artifacts else "no included points",
        "hours_per_complete_point": HOURS_PER_POINT,
        "first_timestamp_utc": START.isoformat(),
        "last_timestamp_utc": (END_EXCLUSIVE - timedelta(hours=1)).isoformat(),
        "missing_values": missing, "invalid_or_out_of_range_values": invalid,
        "observed_ranges": {field: {"min": pair[0], "max": pair[1]} for field, pair in observed.items()},
        "units": {**UNITS, "u_10m": "m/s", "v_10m": "m/s", "u_100m": "m/s", "v_100m": "m/s"},
        "u_v_speed_reconstruction_max_error_ms": uv_max_error,
        "missing_points": [p["point_id"] for p in all_points if p["point_id"] in errors],
        "errors": errors,
        "csv_sha256": sha256(OUTPUT_CSV.read_bytes()),
        "csv_gzip_sha256": sha256(OUTPUT_GZIP.read_bytes()),
        "csv_gzip_bytes": OUTPUT_GZIP.stat().st_size,
    }
    atomic_json(QUALITY_JSON, quality)
    print(json.dumps({key: quality[key] for key in (
        "status", "rows", "expected_rows", "complete_points", "unique_source_coordinates",
        "missing_points")}, ensure_ascii=False), flush=True)
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Build from saved raw JSON only")
    parser.add_argument("--max-new", type=int, help="Limit new API requests for an incremental run")
    args = parser.parse_args()
    if args.max_new is not None and args.max_new < 0:
        parser.error("--max-new must be nonnegative")
    errors = fetch_all(max_new=args.max_new, offline=args.offline)
    if not build_dataset(errors):
        parser.exit(1, "Wind dataset is partial; saved responses and quality report remain available.\n")


if __name__ == "__main__":
    main()
