#!/usr/bin/env python3
"""Download public reference data and create explicitly synthetic requests (stdlib only)."""

import argparse
import csv
import hashlib
import io
import json
import math
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
LOCAL_ZONE = "Asia/Yakutsk"
FIELDS = {
    "temperature_2m": ("temperature_2m_c", "°C", -100, 70),
    "precipitation": ("precipitation_mm", "mm", 0, None),
    "snowfall": ("snowfall_cm", "cm", 0, None),
    "snow_depth": ("snow_depth_m", "m", 0, None),
    "wind_speed_10m": ("wind_speed_10m_ms", "m/s", 0, None),
    "wind_gusts_10m": ("wind_gusts_10m_ms", "m/s", 0, None),
    "relative_humidity_2m": ("relative_humidity_2m_pct", "%", 0, 100),
    "surface_pressure": ("surface_pressure_hpa", "hPa", 300, 1100),
}
WEATHER_COLUMNS = ["point_id", "time_local", "timezone"] + [v[0] for v in FIELDS.values()] + ["model", "source_id"]
SETTLEMENT_COLUMNS = ["settlement_id", "name", "latitude", "longitude", "place", "population", "coordinate_method", "source_url", "source_id"]
REQUEST_COLUMNS = ["request_id", "origin_id", "destination_id", "ready_at", "due_at", "mass_kg", "priority", "scenario", "seed"]
POINT_COLUMNS = ["point_id", "name", "latitude", "longitude"]
SYNTHETIC_SCENARIO = "synthetic_medical_or_marketplace"
MAX_RESPONSE_BYTES = 30 * 1024 * 1024


class DataError(ValueError):
    """Invalid input or an upstream response that cannot be trusted."""


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def atomic_bytes(path, payload):
    """Write a complete artifact without replacing a pre-existing user file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise DataError(f"Refusing to overwrite: {path}")
    # Exclusive creation also closes the race between the check and writing.
    with path.open("xb") as stream:
        try:
            stream.write(payload)
        except BaseException:
            stream.close()
            path.unlink(missing_ok=True)
            raise


def write_json(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def write_csv(path, columns, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n", extrasaction="raise")
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, stream.getvalue().encode("utf-8"))


def read_csv(path, columns):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != columns:
            raise DataError(f"{path}: expected columns {columns}, got {reader.fieldnames}")
        rows = list(reader)
    if not rows:
        raise DataError(f"{path}: empty CSV")
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise DataError(f"{path}: row width differs from header")
    return rows


def number(value, label, low=None, high=None):
    if isinstance(value, bool) or value is None or value == "":
        raise DataError(f"{label}: missing or invalid number")
    try:
        result = float(value)
    except (ValueError, TypeError) as exc:
        raise DataError(f"{label}: invalid number {value!r}") from exc
    if not math.isfinite(result) or (low is not None and result < low) or (high is not None and result > high):
        raise DataError(f"{label}: out-of-range number {value!r}")
    return result


def parse_points(path):
    rows = read_csv(path, POINT_COLUMNS)
    ids = set()
    for row in rows:
        point_id = row["point_id"]
        if not point_id or not all(c.isascii() and (c.isalnum() or c in "_-") for c in point_id):
            raise DataError("point_id must contain only ASCII letters, numbers, '_' or '-'")
        if point_id in ids or not row["name"].strip():
            raise DataError("Duplicate point_id or missing point name")
        ids.add(point_id)
        number(row["latitude"], "latitude", -90, 90)
        number(row["longitude"], "longitude", -180, 180)
    return rows


def download(url, body=None):
    request = Request(url, data=body, headers={"User-Agent": "public-reference-data-pipeline/1.0", "Accept": "application/json"})
    try:
        with urlopen(request, timeout=180) as response:
            payload = response.read(MAX_RESPONSE_BYTES + 1)
            if len(payload) > MAX_RESPONSE_BYTES:
                raise DataError("API response exceeded 30 MiB limit")
    except HTTPError as exc:
        raise DataError(f"HTTP {exc.code} from public API; no substitute data generated") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise DataError(f"Network failure: {exc}; no substitute data generated") from exc
    return payload


def decode_json(payload):
    try:
        result = json.loads(payload)
    except (ValueError, UnicodeDecodeError) as exc:
        raise DataError("API did not return valid JSON") from exc
    if not isinstance(result, dict):
        raise DataError("Expected JSON object")
    return result


def new_run_dir(path):
    path = Path(path)
    if path.exists():
        raise DataError(f"Output directory already exists; choose a fresh path: {path}")
    path.mkdir(parents=True)
    return path


def manifest_base(source):
    return {"schema_version": 1, "source": source, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "status": "in_progress", "artifacts": []}


def fetch_weather(args):
    points = parse_points(args.points)
    output = new_run_dir(args.output_dir)
    manifest = manifest_base("Open-Meteo Historical Weather API / ERA5")
    manifest.update({"attribution": "Weather data by Open-Meteo; ERA5 reanalysis by ECMWF / Copernicus", "license_url": "https://open-meteo.com/en/terms", "points": points, "year": 2025, "timezone": LOCAL_ZONE, "model": "era5"})
    try:
        for point in points:
            params = {"latitude": point["latitude"], "longitude": point["longitude"], "start_date": "2025-01-01", "end_date": "2025-12-31", "hourly": ",".join(FIELDS), "timezone": LOCAL_ZONE, "models": "era5", "temperature_unit": "celsius", "precipitation_unit": "mm", "wind_speed_unit": "ms"}
            url = ARCHIVE_URL + "?" + urlencode(params)
            payload = download(url)
            filename = point["point_id"] + ".json"
            atomic_bytes(output / filename, payload)
            manifest["artifacts"].append({"point_id": point["point_id"], "raw_path": filename, "sha256": sha256(payload), "request_url": url})
            weather_rows(decode_json(payload), point["point_id"], sha256(payload))
        manifest["status"] = "complete"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        raise
    finally:
        write_json(output / "manifest.json", manifest)
    print(json.dumps({"status": "complete", "points": len(points), "output_dir": str(output)}))


def weather_rows(data, point_id, source_id):
    if data.get("error"):
        raise DataError(f"Weather API error: {data.get('reason', 'unknown')}")
    if data.get("timezone") != LOCAL_ZONE or data.get("utc_offset_seconds") != 9 * 3600:
        raise DataError("Expected Asia/Yakutsk, UTC+09:00")
    hourly = data.get("hourly")
    units = data.get("hourly_units")
    if not isinstance(hourly, dict) or not isinstance(units, dict):
        raise DataError("Missing hourly data/units")
    expected_times = [(datetime(2025, 1, 1) + timedelta(hours=i)).isoformat(timespec="minutes") for i in range(8760)]
    if hourly.get("time") != expected_times or units.get("time") != "iso8601":
        raise DataError("Expected exactly 8760 ordered local hourly timestamps for 2025")
    for field, (_, unit, _, _) in FIELDS.items():
        if units.get(field) != unit:
            raise DataError(f"Unexpected unit for {field}: {units.get(field)!r}; expected {unit}")
        if not isinstance(hourly.get(field), list) or len(hourly[field]) != 8760:
            raise DataError(f"Invalid hourly length: {field}")
    rows = []
    for index, timestamp in enumerate(expected_times):
        row = {"point_id": point_id, "time_local": timestamp, "timezone": LOCAL_ZONE, "model": "era5", "source_id": source_id}
        for field, (column, _, low, high) in FIELDS.items():
            value = hourly[field][index]
            # Missing upstream values remain blank; validation reports them, never imputes.
            row[column] = "" if value is None else number(value, field, low, high)
        rows.append(row)
    return rows


def safe_artifact(base, filename):
    path = (base / filename).resolve()
    if path.parent != base.resolve():
        raise DataError("Raw artifact must be directly inside input directory")
    return path


def load_manifest(input_dir, source_prefix):
    base = Path(input_dir)
    manifest = decode_json((base / "manifest.json").read_bytes())
    if manifest.get("schema_version") != 1 or manifest.get("status") != "complete" or not str(manifest.get("source", "")).startswith(source_prefix):
        raise DataError("Only a complete version-1 manifest for the expected source can be normalized")
    if not isinstance(manifest.get("artifacts"), list) or not manifest["artifacts"]:
        raise DataError("Manifest contains no artifacts")
    return base, manifest


def load_artifact(base, artifact):
    payload = safe_artifact(base, artifact["raw_path"]).read_bytes()
    if sha256(payload) != artifact["sha256"]:
        raise DataError(f"SHA-256 mismatch: {artifact['raw_path']}")
    return decode_json(payload)


def normalize_weather(args):
    base, manifest = load_manifest(args.input_dir, "Open-Meteo")
    if manifest.get("model") != "era5" or manifest.get("year") != 2025 or manifest.get("timezone") != LOCAL_ZONE:
        raise DataError("Manifest must request ERA5, 2025, Asia/Yakutsk")
    artifacts = manifest["artifacts"]
    points = manifest.get("points", [])
    ids = [artifact["point_id"] for artifact in artifacts]
    if len(set(ids)) != len(ids) or set(ids) != {point["point_id"] for point in points}:
        raise DataError("Manifest points and artifacts differ or contain duplicates")
    rows = []
    for artifact in sorted(artifacts, key=lambda a: a["point_id"]):
        rows.extend(weather_rows(load_artifact(base, artifact), artifact["point_id"], artifact["sha256"]))
    write_csv(args.output, WEATHER_COLUMNS, rows)
    print(json.dumps({"rows": len(rows), "output": str(args.output)}))


def parse_bbox(text):
    try:
        values = [float(item) for item in text.split(",")]
    except ValueError as exc:
        raise DataError("bbox must be south,west,north,east") from exc
    if len(values) != 4:
        raise DataError("bbox must contain 4 numbers")
    south, west, north, east = values
    number(south, "south", -90, 90)
    number(north, "north", -90, 90)
    number(west, "west", -180, 180)
    number(east, "east", -180, 180)
    if south >= north or west >= east:
        raise DataError("bbox must satisfy south < north and west < east")
    return values


def fetch_settlements(args):
    bbox = parse_bbox(args.bbox) if args.bbox else None
    if args.osm_relation is not None and not 1 <= args.osm_relation < 3_600_000_000:
        raise DataError("osm-relation must be a positive OSM relation ID")
    area = f"area({3_600_000_000 + args.osm_relation})->.district;" if args.osm_relation else ""
    scope = "area.district" if args.osm_relation else ",".join(map(str, bbox))
    query = '[out:json][timeout:120];' + area + 'nwr["place"~"^(city|town|village|hamlet)$"]["name"](' + scope + ');out center tags;'
    output = new_run_dir(args.output_dir)
    manifest = manifest_base("OpenStreetMap via Overpass API")
    manifest.update({"bbox_south_west_north_east": bbox, "osm_relation": args.osm_relation, "attribution": "© OpenStreetMap contributors", "license_url": "https://www.openstreetmap.org/copyright", "query": query})
    try:
        payload = download(OVERPASS_URL, urlencode({"data": query}).encode("ascii"))
        atomic_bytes(output / "settlements.json", payload)
        manifest["artifacts"].append({"raw_path": "settlements.json", "sha256": sha256(payload), "request_url": OVERPASS_URL})
        settlements_rows(decode_json(payload), sha256(payload))
        manifest["status"] = "complete"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        raise
    finally:
        write_json(output / "manifest.json", manifest)
    print(json.dumps({"status": "complete", "output_dir": str(output)}))


def settlements_rows(data, source_id):
    if data.get("remark"):
        raise DataError(f"Overpass returned a potentially incomplete result: {data['remark']}")
    elements = data.get("elements")
    if not isinstance(elements, list) or not elements:
        raise DataError("Overpass returned no settlements")
    rows = []
    seen = set()
    for element in elements:
        if not isinstance(element, dict):
            raise DataError("OSM element must be an object")
        kind = element.get("type")
        osm_id = element.get("id")
        if kind not in {"node", "way", "relation"} or not isinstance(osm_id, int) or isinstance(osm_id, bool) or osm_id <= 0:
            raise DataError("Invalid OSM element type/id")
        sid = f"osm_{kind}_{osm_id}"
        if sid in seen:
            raise DataError(f"Duplicate OSM ID: {sid}")
        seen.add(sid)
        tags = element.get("tags", {})
        if not isinstance(tags, dict):
            raise DataError(f"Invalid tags for {sid}")
        name = tags.get("name:ru") or tags.get("name") or tags.get("name:en") or ""
        if not name or tags.get("place") not in {"city", "town", "village", "hamlet"}:
            raise DataError(f"Missing name/place for {sid}; raw response preserved")
        coords = element if kind == "node" else element.get("center", {})
        if not isinstance(coords, dict):
            raise DataError(f"Invalid coordinates for {sid}")
        latitude = number(coords.get("lat"), "latitude", -90, 90)
        longitude = number(coords.get("lon"), "longitude", -180, 180)
        population = tags.get("population", "")
        # A non-numeric OSM tag is preserved in raw JSON, not guessed in CSV.
        if population and (not isinstance(population, str) or not population.isascii() or not population.isdigit()):
            population = ""
        rows.append({"settlement_id": sid, "name": name, "latitude": latitude, "longitude": longitude, "place": tags["place"], "population": population, "coordinate_method": "node" if kind == "node" else "bbox_center", "source_url": f"https://www.openstreetmap.org/{kind}/{osm_id}", "source_id": source_id})
    return sorted(rows, key=lambda row: row["settlement_id"])


def normalize_settlements(args):
    base, manifest = load_manifest(args.input_dir, "OpenStreetMap")
    if len(manifest["artifacts"]) != 1:
        raise DataError("Expected exactly one OSM artifact")
    artifact = manifest["artifacts"][0]
    rows = settlements_rows(load_artifact(base, artifact), artifact["sha256"])
    write_csv(args.output, SETTLEMENT_COLUMNS, rows)
    print(json.dumps({"rows": len(rows), "output": str(args.output)}))


def request_rows(settlements, count, seed):
    ids = sorted(row["settlement_id"] for row in settlements)
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise DataError("Synthetic requests need at least two unique settlements")
    if not 1 <= count <= 1_000_000:
        raise DataError("count must be between 1 and 1000000")
    rng = random.Random(seed)
    start = datetime(2025, 1, 1, tzinfo=timezone(timedelta(hours=9)))
    rows = []
    for index in range(count):
        origin, destination = rng.sample(ids, 2)
        ready = start + timedelta(hours=rng.randrange(8760 - 24))
        due = ready + timedelta(hours=rng.choice([6, 12, 24]))
        rows.append({"request_id": f"synthetic_{index + 1:07d}", "origin_id": origin, "destination_id": destination, "ready_at": ready.isoformat(timespec="minutes"), "due_at": due.isoformat(timespec="minutes"), "mass_kg": f"{rng.randint(1, 50) / 10:.1f}", "priority": rng.choice(["normal", "high"]), "scenario": SYNTHETIC_SCENARIO, "seed": seed})
    return rows


def generate_requests(args):
    rows = read_csv(args.settlements, SETTLEMENT_COLUMNS)
    assert_valid("settlements", rows)
    generated = request_rows(rows, args.count, args.seed)
    write_csv(args.output, REQUEST_COLUMNS, generated)
    print(json.dumps({"rows": len(generated), "scenario": SYNTHETIC_SCENARIO, "seed": args.seed, "output": str(args.output)}))


def validate_rows(kind, rows):
    errors = []
    missing = {}
    keys = set()
    duplicates = 0
    optional = {"population"} if kind == "settlements" else {"snow_depth_m"} if kind == "weather" else set()
    points = {}
    for index, row in enumerate(rows, start=2):
        for column, value in row.items():
            if value is None or not str(value).strip():
                missing[column] = missing.get(column, 0) + 1
        key = (row["point_id"], row["time_local"]) if kind == "weather" else row["settlement_id"] if kind == "settlements" else row["request_id"]
        if key in keys:
            duplicates += 1
        keys.add(key)
        try:
            if kind == "weather":
                if row["timezone"] != LOCAL_ZONE or row["model"] != "era5":
                    raise DataError("Expected era5 / Asia/Yakutsk")
                timestamp = datetime.strptime(row["time_local"], "%Y-%m-%dT%H:%M")
                if timestamp.year != 2025 or timestamp.minute or row["time_local"] != timestamp.isoformat(timespec="minutes"):
                    raise DataError("Expected canonical YYYY-MM-DDTHH:00 local hour in 2025")
                points[row["point_id"]] = points.get(row["point_id"], 0) + 1
                for column, _, low, high in FIELDS.values():
                    if column == "snow_depth_m" and row[column] in {"", None}:
                        continue
                    number(row[column], column, low, high)
            elif kind == "settlements":
                number(row["latitude"], "latitude", -90, 90)
                number(row["longitude"], "longitude", -180, 180)
                if row["place"] not in {"city", "town", "village", "hamlet"} or row["coordinate_method"] not in {"node", "bbox_center", "nominatim_centroid"}:
                    raise DataError("Unexpected place/coordinate_method")
                if row["population"]:
                    population = number(row["population"], "population", 0)
                    if not population.is_integer():
                        raise DataError("population must be an integer")
                parts = row["settlement_id"].split("_")
                if len(parts) != 3 or parts[0] != "osm" or parts[1] not in {"node", "way", "relation"} or not parts[2].isdigit() or int(parts[2]) <= 0:
                    raise DataError("Invalid settlement_id")
                if row["source_url"] != f"https://www.openstreetmap.org/{parts[1]}/{parts[2]}":
                    raise DataError("source_url must match settlement_id")
            else:
                if row["scenario"] != SYNTHETIC_SCENARIO or not row["request_id"].startswith("synthetic_"):
                    raise DataError("Every request must be explicitly synthetic")
                if row["origin_id"] == row["destination_id"]:
                    raise DataError("Origin and destination must differ")
                ready, due = datetime.fromisoformat(row["ready_at"]), datetime.fromisoformat(row["due_at"])
                offset = timedelta(hours=9)
                if ready.utcoffset() != offset or due.utcoffset() != offset or ready.year != 2025 or due.year != 2025 or due <= ready:
                    raise DataError("Expected increasing 2025 timestamps with +09:00 offset")
                number(row["mass_kg"], "mass_kg", 0.1, 5)
                if row["priority"] not in {"normal", "high"}:
                    raise DataError("Invalid priority")
                int(row["seed"])
            if kind != "requests" and (len(row["source_id"]) != 64 or any(c not in "0123456789abcdef" for c in row["source_id"])):
                raise DataError("source_id must be raw JSON SHA-256")
        except (ValueError, TypeError, KeyError) as exc:
            if len(errors) < 20:
                errors.append(f"row {index}: {exc}")
    required_missing = {key: value for key, value in missing.items() if key not in optional}
    if required_missing:
        errors.append(f"Missing required values: {required_missing}")
    if duplicates:
        errors.append(f"Duplicate keys: {duplicates}")
    if kind == "weather" and any(count != 8760 for count in points.values()):
        errors.append(f"Expected 8760 rows per point: {points}")
    if not rows:
        errors.append("Empty dataset")
    warnings = ["snow_depth_m: unavailable_for_era5; missing values retained, no imputation"] if kind == "weather" and missing.get("snow_depth_m") else []
    return {"kind": kind, "rows": len(rows), "missing": missing, "duplicate_keys": duplicates, "valid": not errors, "errors": errors, "warnings": warnings, "units": {v[0]: v[1] for v in FIELDS.values()} if kind == "weather" else {"latitude": "degrees_north", "longitude": "degrees_east"} if kind == "settlements" else {"mass_kg": "kg", "ready_at": "ISO8601 +09:00", "due_at": "ISO8601 +09:00"}}


def assert_valid(kind, rows):
    report = validate_rows(kind, rows)
    if not report["valid"]:
        raise DataError("; ".join(report["errors"]))


def validate(args):
    columns = {"weather": WEATHER_COLUMNS, "settlements": SETTLEMENT_COLUMNS, "requests": REQUEST_COLUMNS}[args.kind]
    report = validate_rows(args.kind, read_csv(args.input, columns))
    if args.kind == "requests" and args.settlements:
        settlements = read_csv(args.settlements, SETTLEMENT_COLUMNS)
        assert_valid("settlements", settlements)
        ids = {row["settlement_id"] for row in settlements}
        if any(row["origin_id"] not in ids or row["destination_id"] not in ids for row in read_csv(args.input, columns)):
            report["errors"].append("Unknown settlement reference")
            report["valid"] = False
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["valid"]:
        raise DataError("CSV validation failed; see report above")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch-weather", help="Download 2025 ERA5 hourly JSON for explicit CSV points")
    fetch.add_argument("--points", required=True, type=Path)
    fetch.add_argument("--output-dir", required=True, type=Path)
    fetch.set_defaults(run=fetch_weather)
    fetch = commands.add_parser("fetch-settlements", help="Download OSM named settlements in explicit bbox")
    scope = fetch.add_mutually_exclusive_group(required=True)
    scope.add_argument("--bbox", help="south,west,north,east")
    scope.add_argument("--osm-relation", type=int, help="Select named settlements inside an OSM relation's Overpass area")
    fetch.add_argument("--output-dir", required=True, type=Path)
    fetch.set_defaults(run=fetch_settlements)
    for kind, function in [("weather", normalize_weather), ("settlements", normalize_settlements)]:
        normalize = commands.add_parser("normalize-" + kind)
        normalize.add_argument("--input-dir", required=True, type=Path)
        normalize.add_argument("--output", required=True, type=Path)
        normalize.set_defaults(run=function)
    generate = commands.add_parser("generate-requests", help="Create demo requests; no real demand is represented")
    generate.add_argument("--settlements", required=True, type=Path)
    generate.add_argument("--output", required=True, type=Path)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--count", type=int, default=500)
    generate.set_defaults(run=generate_requests)
    check = commands.add_parser("validate")
    check.add_argument("--kind", required=True, choices=["weather", "settlements", "requests"])
    check.add_argument("--input", required=True, type=Path)
    check.add_argument("--settlements", type=Path, help="Check request foreign keys against settlement IDs")
    check.set_defaults(run=validate)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (DataError, OSError, KeyError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
