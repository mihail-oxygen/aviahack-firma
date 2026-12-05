"""Reproducible offline aggregation of a selected real Zenodo 10 Hz wind file."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import zipfile
import zlib
from urllib.request import Request, urlopen


ZENODO_URL = "https://zenodo.org/records/17988010/files/turbulence_dataset.zip?download=1"
ZENODO_BYTES = 271578444
DICTIONARY_URL = "https://zenodo.org/records/17988010/files/data_dictionary.csv?download=1"
DICTIONARY_MD5 = "64552ab964c9ca318c7caab6a50e08a4"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/high_frequency_wind"
PROCESSED = ROOT / "data/processed"
JST = timezone(timedelta(hours=9))
MEMBERS = (
    "raw/pole_ULSA_PRO/ULSA_PRO_10hz_select/pole_20251207_125156_125400-130959.csv",
    "raw/pole_ULSA_PRO/ULSA_PRO_10hz_select/pole_20251208_063023_063400-065059.csv",
    "raw/pole_ULSA_PRO/ULSA_PRO_10hz_select/pole_20251212_155012_155444-161429.csv",
)


class RemoteZipReader(io.RawIOBase):
    """Seekable HTTP Range reader; fetches only ZIP index and selected members."""

    def __init__(self, url: str = ZENODO_URL, size: int = ZENODO_BYTES):
        self.url = url
        self.size = size
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.position = (offset if whence == io.SEEK_SET else
                         self.position + offset if whence == io.SEEK_CUR else self.size + offset)
        if self.position < 0:
            raise ValueError("negative ZIP offset")
        return self.position

    def read(self, size: int = -1) -> bytes:
        if self.position >= self.size:
            return b""
        size = min(self.size - self.position, size if size >= 0 else self.size - self.position)
        if size == 0:
            return b""
        start = self.position
        end = start + size - 1
        request = Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urlopen(request, timeout=60) as response:
            if response.status != 206:
                raise OSError("server did not honor HTTP Range")
            data = response.read()
        if len(data) != size:
            raise OSError("incomplete HTTP Range response")
        self.position += len(data)
        return data


def _number(text: str, *, nonnegative: bool = False, maximum: float | None = None) -> float | None:
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if not math.isfinite(value) or (nonnegative and value < 0) or (maximum is not None and value > maximum):
        return None
    return value


def _round(value: float | None) -> float | None:
    return round(value, 4) if value is not None else None


def aggregate_rows(rows: list[dict[str, str]], segment_id: str) -> tuple[list[dict], dict]:
    """Aggregate actual valid 10 Hz samples by source-local second; never interpolate."""
    expected = {"ts", "valid", "winddir", "windspd", "windspd_head", "temp"}
    buckets: dict[datetime, dict] = defaultdict(lambda: {"total": 0, "speed": [], "head": [], "temp": []})
    qa = {"segment_id": segment_id, "raw_rows": 0, "valid_samples": 0,
          "invalid_flag_rows": 0, "missing_or_invalid_timestamp": 0,
          "duplicate_timestamps": 0, "nonmonotonic_timestamps": 0,
          "sampling_gaps_gt_0_2_s": 0, "maximum_sampling_gap_s": 0,
          "missing_values": {name: 0 for name in ("winddir", "windspd", "windspd_head", "temp")},
          "invalid_values": {name: 0 for name in ("winddir", "windspd", "windspd_head", "temp")},
          "missing_or_invalid_values": {name: 0 for name in ("winddir", "windspd", "windspd_head", "temp")},
          "observed_step_median_s": None}
    seen = set()
    previous = None
    steps = []
    for row in rows:
        if set(row) != expected:
            raise ValueError(f"{segment_id}: unexpected raw columns {set(row)}")
        qa["raw_rows"] += 1
        try:
            instant = datetime.fromisoformat(row["ts"])
            if instant.tzinfo is not None:
                raise ValueError("unexpected timezone in source timestamp")
        except (ValueError, TypeError):
            qa["missing_or_invalid_timestamp"] += 1
            continue
        if instant in seen:
            qa["duplicate_timestamps"] += 1
        seen.add(instant)
        if previous is not None:
            dt = (instant - previous).total_seconds()
            if dt < 0:
                qa["nonmonotonic_timestamps"] += 1
            elif dt > 0:
                steps.append(dt)
                if dt > 0.2:
                    qa["sampling_gaps_gt_0_2_s"] += 1
                    qa["maximum_sampling_gap_s"] = max(qa["maximum_sampling_gap_s"], dt)
        previous = instant
        bucket = buckets[instant.replace(microsecond=0)]
        bucket["total"] += 1
        values = {"winddir": _number(row["winddir"], nonnegative=True, maximum=360),
                  "windspd": _number(row["windspd"], nonnegative=True, maximum=100),
                  "windspd_head": _number(row["windspd_head"]),
                  "temp": _number(row["temp"])}
        for field, value in values.items():
            if value is None:
                qa["missing_or_invalid_values"][field] += 1
                category = "missing_values" if not row[field].strip() else "invalid_values"
                qa[category][field] += 1
        if row["valid"] != "1":
            qa["invalid_flag_rows"] += 1
            continue
        if values["windspd"] is None:
            continue
        qa["valid_samples"] += 1
        bucket["speed"].append(values["windspd"])
        if values["windspd_head"] is not None:
            bucket["head"].append(values["windspd_head"])
        if values["temp"] is not None:
            bucket["temp"].append(values["temp"])
    if not buckets:
        raise ValueError(f"{segment_id}: no parseable timestamps")
    qa["observed_step_median_s"] = _round(statistics.median(steps)) if steps else None
    qa["maximum_sampling_gap_s"] = _round(qa["maximum_sampling_gap_s"])
    start, end = min(buckets), max(buckets)
    qa["first_timestamp_local_jst_assumed"] = start.isoformat()
    qa["last_timestamp_local_jst_assumed"] = end.isoformat()
    output = []
    instant = start
    while instant <= end:
        bucket = buckets.get(instant, {"total": 0, "speed": [], "head": [], "temp": []})
        speed = bucket["speed"]
        output.append({
            "source": "zenodo:17988010", "segment_id": segment_id,
            "timestamp_local_jst": instant.isoformat(),
            "timestamp_utc_assuming_jst": instant.replace(tzinfo=JST).astimezone(timezone.utc).isoformat(),
            "raw_samples": bucket["total"], "valid_speed_samples": len(speed),
            "wind_speed_mean_ms": _round(statistics.mean(speed)) if speed else None,
            "wind_speed_std_ms": _round(statistics.pstdev(speed)) if speed else None,
            "wind_speed_min_ms": _round(min(speed)) if speed else None,
            "wind_speed_max_ms": _round(max(speed)) if speed else None,
            "headwind_sensor_axis_mean_ms": _round(statistics.mean(bucket["head"])) if bucket["head"] else None,
            "sonic_temperature_mean_c": _round(statistics.mean(bucket["temp"])) if bucket["temp"] else None,
        })
        instant += timedelta(seconds=1)
    qa["aggregate_seconds"] = len(output)
    qa["seconds_without_raw_samples"] = sum(row["raw_samples"] == 0 for row in output)
    qa["seconds_without_valid_speed"] = sum(row["valid_speed_samples"] == 0 for row in output)
    return output, qa


def window_variability(rows: list[dict], seconds: int) -> dict:
    """Describe complete contiguous windows of second means, within one segment."""
    ranges = []
    for start in range(len(rows) - seconds + 1):
        values = [row["wind_speed_mean_ms"] for row in rows[start:start + seconds]]
        if all(value is not None for value in values):
            ranges.append(max(values) - min(values))
    return {"duration_s": seconds, "complete_windows": len(ranges),
            "maximum_range_of_1s_mean_ms": _round(max(ranges)) if ranges else None,
            "mean_range_of_1s_mean_ms": _round(statistics.mean(ranges)) if ranges else None}


def process() -> None:
    manifest = json.loads((RAW / "manifest.json").read_text(encoding="utf-8"))
    segments = []
    checks = []
    for item in manifest["selected_raw_files"]:
        path = ROOT / item["local_file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"raw SHA-256 mismatch: {path}")
        with path.open(encoding="utf-8-sig", newline="") as source:
            rows, qa = aggregate_rows(list(csv.DictReader(source)), path.stem)
        segments.append(rows)
        qa["windows"] = {str(size): window_variability(rows, size) for size in (30, 400)}
        checks.append(qa)
    all_rows = [row for segment in segments for row in segment]
    speeds = [row["wind_speed_mean_ms"] for row in all_rows if row["wind_speed_mean_ms"] is not None]
    quality = {
        "status": "observed_10hz_pole_wind_aggregated_to_1s_location_unverified",
        "source": manifest["source"], "raw_sha256_verified": True,
        "source_frequency_hz_nominal": 10, "aggregate_interval_s": 1,
        "time_zone": "source strings lack offset; JST UTC+09 assumed from Zenodo record",
        "measurement_coordinates": None, "sensor_height_agl_m": None,
        "raw_rows": sum(q["raw_rows"] for q in checks),
        "valid_speed_samples": sum(q["valid_samples"] for q in checks),
        "aggregate_seconds": len(all_rows),
        "seconds_without_valid_speed": sum(q["seconds_without_valid_speed"] for q in checks),
        "duplicate_timestamps": sum(q["duplicate_timestamps"] for q in checks),
        "nonmonotonic_timestamps": sum(q["nonmonotonic_timestamps"] for q in checks),
        "invalid_flag_rows": sum(q["invalid_flag_rows"] for q in checks),
        "missing_values": {key: sum(q["missing_values"][key] for q in checks)
                           for key in checks[0]["missing_values"]},
        "invalid_values": {key: sum(q["invalid_values"][key] for q in checks)
                           for key in checks[0]["invalid_values"]},
        "missing_or_invalid_values": {key: sum(q["missing_or_invalid_values"][key] for q in checks)
                                      for key in checks[0]["missing_or_invalid_values"]},
        "wind_speed_1s_mean_range_ms": [_round(min(speeds)), _round(max(speeds))],
        "wind_speed_1s_mean_std_ms": _round(statistics.pstdev(speeds)),
        "segments": checks,
    }
    PROCESSED.mkdir(parents=True, exist_ok=True)
    output = PROCESSED / "high_frequency_wind_1s.csv"
    with output.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    quality["processed_csv_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    (PROCESSED / "high_frequency_wind_quality.json").write_text(
        json.dumps(quality, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output, len(all_rows), "seconds")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="list relevant remote ZIP members")
    parser.add_argument("--download", action="store_true", help="fetch only three selected raw CSV members")
    args = parser.parse_args()
    if args.list:
        with zipfile.ZipFile(RemoteZipReader()) as archive:
            for item in archive.infolist():
                if ("pole_ULSA_PRO" in item.filename and item.filename.lower().endswith(".csv")) or \
                        any(word in item.filename.lower() for word in ("readme", "dictionary", "metadata")):
                    print(item.filename, item.file_size, item.compress_size)
    if args.download:
        RAW.mkdir(parents=True, exist_ok=True)
        details = []
        with zipfile.ZipFile(RemoteZipReader()) as archive:
            for member in MEMBERS:
                info = archive.getinfo(member)
                target = RAW / Path(member).name
                if not target.exists():
                    with archive.open(info) as source, target.open("wb") as output:
                        for chunk in iter(lambda: source.read(1024 * 1024), b""):
                            output.write(chunk)
                digest = hashlib.sha256(target.read_bytes()).hexdigest()
                if target.stat().st_size != info.file_size:
                    raise ValueError(f"incomplete raw member: {target}")
                if zlib.crc32(target.read_bytes()) != info.CRC:
                    raise ValueError(f"ZIP CRC mismatch: {target}")
                details.append({"zip_member": member, "local_file": str(target.relative_to(ROOT)).replace("\\", "/"),
                                "bytes": info.file_size, "zip_crc32": f"{info.CRC:08x}", "sha256": digest})
                print(target.name, info.file_size, digest)
        dictionary = RAW / "data_dictionary.csv"
        if not dictionary.exists():
            with urlopen(DICTIONARY_URL, timeout=60) as response:
                dictionary.write_bytes(response.read())
        if hashlib.md5(dictionary.read_bytes()).hexdigest() != DICTIONARY_MD5:
            raise ValueError("dictionary MD5 mismatch")
        prior_manifest = RAW / "manifest.json"
        acquired = (json.loads(prior_manifest.read_text(encoding="utf-8")).get("retrieved_utc")
                    if prior_manifest.exists() else None)
        manifest = {"source": "Zenodo 10.5281/zenodo.17988010", "record_url": "https://zenodo.org/records/17988010",
                    "archive_url": ZENODO_URL, "archive_bytes": ZENODO_BYTES,
                    "retrieved_utc": acquired or datetime.now(timezone.utc).isoformat(),
                    "nominal_frequency_hz": 10, "wind_speed_unit": "m/s",
                    "measurement_coordinates": None, "sensor_height_agl_m": None,
                    "archive_md5_published_not_verified": "bbb7a3a49a1d9bd830e3c0318bf23296",
                    "download_method": "HTTP Range ZIP member extraction; full archive not downloaded",
                    "license": "CC-BY-4.0", "selected_raw_files": details,
                    "dictionary": {"local_file": str(dictionary.relative_to(ROOT)).replace("\\", "/"),
                                   "published_md5_verified": DICTIONARY_MD5,
                                   "sha256": hashlib.sha256(dictionary.read_bytes()).hexdigest()}}
        (RAW / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if not args.list and not args.download:
        process()


if __name__ == "__main__":
    main()
