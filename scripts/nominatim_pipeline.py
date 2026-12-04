#!/usr/bin/env python3
"""Explicit, cached Nominatim fallback; never invoked automatically after Overpass failure."""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

import data_pipeline as core

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"


def load_array(payload):
    try:
        value = json.loads(payload)
    except (ValueError, UnicodeDecodeError) as exc:
        raise core.DataError("Invalid Nominatim JSON") from exc
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise core.DataError("Expected Nominatim result array")
    return value


def fetch(args):
    output = Path(args.output)
    provenance_path = output.with_suffix(".provenance.json")
    if output.exists() or provenance_path.exists():
        raise core.DataError("Raw/provenance output exists; use cached response or choose a new path")
    if not args.query.strip():
        raise core.DataError("Query must explicitly name a public geographic object")
    params = {"q": args.query, "format": "jsonv2", "addressdetails": 1}
    if args.polygon:
        params["polygon_geojson"] = 1
    params["limit"] = 1 if args.polygon else 3
    url = NOMINATIM_URL + "?" + urlencode(params)
    provenance = {"url": url, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "status": "failed", "attribution": "© OpenStreetMap contributors", "license_url": "https://www.openstreetmap.org/copyright"}
    try:
        # Sequential invocations remain below the public service's one-request/sec cap.
        # Parallel invocations are prohibited by the documented calling contract.
        time.sleep(1.1)
        payload = core.download(url)
        core.atomic_bytes(output, payload)
        provenance.update({"http_status": 200, "sha256": core.sha256(payload), "bytes": len(payload)})
        load_array(payload)
        provenance["status"] = "complete"
    except Exception as exc:
        provenance["error"] = str(exc)
        raise
    finally:
        core.write_json(provenance_path, provenance)
    print(json.dumps({"status": "complete", "raw_path": str(output)}))


def cached_result(base, stem):
    raw = core.safe_artifact(base, stem + ".json")
    provenance = core.decode_json(core.safe_artifact(base, stem + ".provenance.json").read_bytes())
    payload = raw.read_bytes()
    if provenance.get("http_status") != 200 or provenance.get("status", "complete") != "complete":
        raise core.DataError(f"Not a successful cached response: {raw}")
    if provenance.get("sha256") != core.sha256(payload) or provenance.get("bytes") != len(payload):
        raise core.DataError(f"Raw hash/length mismatch: {raw}")
    if not str(provenance.get("url", "")).startswith(NOMINATIM_URL + "?"):
        raise core.DataError(f"Unexpected source URL: {raw}")
    result = load_array(payload)
    if len(result) != 1:
        raise core.DataError(f"Exactly one unambiguous geographic match required: {raw}, got {len(result)}")
    return result[0], provenance, raw


def inside_ring(lon, lat, ring):
    if not isinstance(ring, list) or len(ring) < 4 or ring[0] != ring[-1]:
        raise core.DataError("Invalid polygon ring")
    inside = False
    for first, second in zip(ring, ring[1:]):
        x1, y1 = first[:2]
        x2, y2 = second[:2]
        if abs(x2 - x1) > 180:
            raise core.DataError("Antimeridian polygons are not supported by this local-region check")
        # Treat boundary as contained; polygon holes below remain excluded.
        cross = (lon - x1) * (y2 - y1) - (lat - y1) * (x2 - x1)
        if abs(cross) < 1e-12 and min(x1, x2) <= lon <= max(x1, x2) and min(y1, y2) <= lat <= max(y1, y2):
            return True
        if (y1 > lat) != (y2 > lat) and lon < (x2 - x1) * (lat - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def inside_geometry(lon, lat, geometry):
    if not isinstance(geometry, dict) or geometry.get("type") not in {"Polygon", "MultiPolygon"}:
        raise core.DataError("District must contain a Polygon or MultiPolygon")
    polygons = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
    return any(polygon and inside_ring(lon, lat, polygon[0]) and not any(inside_ring(lon, lat, hole) for hole in polygon[1:]) for polygon in polygons)


def normalize(args):
    base = Path(args.input_dir)
    district, district_provenance, district_raw = cached_result(base, "nominatim_district")
    county = district.get("name")
    if not county:
        raise core.DataError("District response needs a name")
    ids = args.point_ids.split(",")
    if len(ids) != len(set(ids)) or not ids or any(not item or not all(c.isascii() and (c.isalnum() or c in "_-") for c in item) for item in ids):
        raise core.DataError("point-ids must be explicit, unique ASCII IDs, separated by commas")
    outputs = [args.output_settlements, args.output_points] + ([args.output_report] if args.output_report else [])
    if len({Path(path).resolve() for path in outputs}) != len(outputs) or any(Path(path).exists() for path in outputs):
        raise core.DataError("Outputs must be distinct, new files")
    settlements, points, evidence = [], [], []
    for point_id in ids:
        result, provenance, raw = cached_result(base, "nominatim_" + point_id)
        kind, osm_id = result.get("osm_type"), result.get("osm_id")
        place = result.get("type")
        if kind not in {"node", "way", "relation"} or not isinstance(osm_id, int) or isinstance(osm_id, bool) or osm_id <= 0 or place not in {"city", "town", "village", "hamlet"}:
            raise core.DataError(f"Invalid settlement identity/type: {point_id}")
        name = result.get("name")
        lat = core.number(result.get("lat"), "latitude", -90, 90)
        lon = core.number(result.get("lon"), "longitude", -180, 180)
        if not name or result.get("address", {}).get("county") != county or not inside_geometry(lon, lat, district.get("geojson")):
            raise core.DataError(f"Missing name or settlement outside district/county: {point_id}")
        sid = f"osm_{kind}_{osm_id}"
        settlements.append({"settlement_id": sid, "name": name, "latitude": result["lat"], "longitude": result["lon"], "place": place, "population": "", "coordinate_method": "nominatim_centroid", "source_url": f"https://www.openstreetmap.org/{kind}/{osm_id}", "source_id": provenance["sha256"]})
        points.append({"point_id": point_id, "name": name, "latitude": result["lat"], "longitude": result["lon"]})
        evidence.append({"settlement_id": sid, "point_id": point_id, "raw_path": str(raw), "request_url": provenance["url"], "sha256": provenance["sha256"], "inside_district_polygon": True, "address_county_matches": True})
    core.assert_valid("settlements", settlements)
    core.write_csv(args.output_settlements, core.SETTLEMENT_COLUMNS, settlements)
    core.write_csv(args.output_points, core.POINT_COLUMNS, points)
    if args.output_report:
        core.write_json(args.output_report, {"source": "OSM via Nominatim", "coverage": "Explicitly selected reference settlements, not a complete district census", "district_raw": str(district_raw), "district_sha256": district_provenance["sha256"], "district_name": county, "coordinate_method": "nominatim_centroid", "population": "Not returned; kept empty", "evidence": evidence})
    print(json.dumps({"rows": len(settlements), "status": "complete"}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch_parser = commands.add_parser("fetch", help="One explicit public geographic query; run sequentially")
    fetch_parser.add_argument("--query", required=True)
    fetch_parser.add_argument("--output", type=Path, required=True)
    fetch_parser.add_argument("--polygon", action="store_true", help="District boundary geometry, limit=1")
    fetch_parser.set_defaults(run=fetch)
    normalize_parser = commands.add_parser("normalize")
    normalize_parser.add_argument("--input-dir", type=Path, required=True)
    normalize_parser.add_argument("--point-ids", required=True, help="Explicit ordered comma-separated IDs matching nominatim_ID.json")
    normalize_parser.add_argument("--output-settlements", type=Path, required=True)
    normalize_parser.add_argument("--output-points", type=Path, required=True)
    normalize_parser.add_argument("--output-report", type=Path)
    normalize_parser.set_defaults(run=normalize)
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (core.DataError, OSError, KeyError, TypeError, IndexError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
