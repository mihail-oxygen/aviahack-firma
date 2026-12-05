"""Download and validate the original long 1 Hz sonic-anemometer series.

The archive member is saved as small, restartable pieces of its original
DEFLATE stream. No weather values or missing seconds are synthesized.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import time
import zipfile
import zlib
from urllib.request import Request, urlopen

try:
    from .high_frequency_wind_pipeline import RemoteZipReader, ZENODO_BYTES, ZENODO_URL
except ImportError:
    from high_frequency_wind_pipeline import RemoteZipReader, ZENODO_BYTES, ZENODO_URL


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/high_frequency_wind_1hz"
OUT = ROOT / "data/processed/high_frequency_wind_1hz"
MEMBER = "raw/pole_ULSA_PRO/ULSA_PRO_1hz_20250114_20251207.csv"
PART_BYTES = 16 * 1024 * 1024
EMBARGO_ROWS = 400
ROWS_PER_FILE = 1_000_000
FIELDS = ("_time", "windspd_head", "temp", "winddir", "windspd")
OUTPUT_FIELDS = ("timestamp_utc", "segment_id", "wind_speed_ms",
                 "headwind_sensor_axis_ms", "sonic_temperature_c",
                 "wind_direction_sensor_deg")
SOURCE = "Koji Ito, Turbulence Dataset, DOI:10.5281/zenodo.17988010"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def member_location() -> dict:
    remote = RemoteZipReader()
    with zipfile.ZipFile(remote) as archive:
        info = archive.getinfo(MEMBER)
    if info.compress_type != zipfile.ZIP_DEFLATED:
        raise ValueError("unexpected ZIP compression method")
    remote.seek(info.header_offset)
    header = remote.read(30)
    if header[:4] != b"PK\x03\x04":
        raise ValueError("invalid ZIP local header")
    name_len, extra_len = struct.unpack_from("<HH", header, 26)
    offset = info.header_offset + 30 + name_len + extra_len
    return {"archive_url": ZENODO_URL, "archive_size_bytes": ZENODO_BYTES,
            "member": MEMBER, "compressed_offset": offset,
            "compressed_size_bytes": info.compress_size,
            "uncompressed_size_bytes": info.file_size, "member_crc32": info.CRC}


def download_parts(location: dict) -> list[Path]:
    RAW.mkdir(parents=True, exist_ok=True)
    size = location["compressed_size_bytes"]
    count = (size + PART_BYTES - 1) // PART_BYTES
    paths = []
    for index in range(count):
        begin = location["compressed_offset"] + index * PART_BYTES
        length = min(PART_BYTES, size - index * PART_BYTES)
        path = RAW / f"part-{index:03d}.deflate"
        paths.append(path)
        if path.exists() and path.stat().st_size == length:
            print(f"reuse {path.name} ({length} bytes)", flush=True)
            continue
        if path.exists():
            raise ValueError(f"{path}: existing part has unexpected size")
        for attempt in range(3):
            try:
                request = Request(ZENODO_URL, headers={
                    "Range": f"bytes={begin}-{begin + length - 1}"})
                with urlopen(request, timeout=120) as response:
                    if response.status != 206:
                        raise OSError("server ignored HTTP Range")
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {begin}-{begin + length - 1}/"):
                        raise OSError(f"unexpected Content-Range: {content_range}")
                    temp = path.with_suffix(".partial")
                    with temp.open("wb") as target:
                        while True:
                            block = response.read(1024 * 1024)
                            if not block:
                                break
                            target.write(block)
                if temp.stat().st_size != length:
                    raise OSError("incomplete part")
                temp.replace(path)
                print(f"downloaded {index + 1}/{count}: {path.name}", flush=True)
                break
            except Exception:
                temp = path.with_suffix(".partial")
                temp.unlink(missing_ok=True)
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
    return paths


def write_raw_manifest(location: dict, parts: list[Path]) -> None:
    manifest = {
        **location, "source": SOURCE, "license": "CC BY 4.0",
        "station_coordinates": None, "sensor_height_m": None,
        "original_sampling_hz": 1,
        "parts": [{"path": str(path.relative_to(ROOT)).replace("\\", "/"),
                   "size_bytes": path.stat().st_size, "sha256": sha256(path)}
                  for path in parts],
    }
    (RAW / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def local_parts() -> tuple[dict, list[Path]]:
    manifest = json.loads((RAW / "manifest.json").read_text(encoding="utf-8"))
    if manifest["member"] != MEMBER or manifest["archive_url"] != ZENODO_URL:
        raise ValueError("local manifest names another source")
    paths = []
    for entry in manifest["parts"]:
        path = ROOT / entry["path"]
        if not path.is_file() or path.stat().st_size != entry["size_bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"missing or changed saved source part: {path}")
        paths.append(path)
    if sum(path.stat().st_size for path in paths) != manifest["compressed_size_bytes"]:
        raise ValueError("saved source parts do not cover the original member")
    return manifest, paths


def iter_original_lines(parts: list[Path]):
    decoder = zlib.decompressobj(-15)
    pending = b""
    crc = 0
    uncompressed = 0
    for path in parts:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                data = decoder.decompress(block)
                crc = zlib.crc32(data, crc)
                uncompressed += len(data)
                pending += data
                lines = pending.split(b"\n")
                pending = lines.pop()
                for line in lines:
                    yield line.rstrip(b"\r").decode("utf-8-sig")
    tail = decoder.flush()
    if tail:
        crc = zlib.crc32(tail, crc)
        uncompressed += len(tail)
        pending += tail
    if pending:
        yield pending.rstrip(b"\r").decode("utf-8-sig")
    if not decoder.eof:
        raise ValueError("incomplete original DEFLATE stream")
    yield ("__integrity__", crc & 0xFFFFFFFF, uncompressed)


def iter_rows(parts: list[Path], location: dict):
    line_iter = iter_original_lines(parts)
    header = next(line_iter)
    if tuple(next(csv.reader([header]))) != FIELDS:
        raise ValueError(f"unexpected source header: {header}")
    for line in line_iter:
        if isinstance(line, tuple):
            if line[1] != location["member_crc32"] or line[2] != location["uncompressed_size_bytes"]:
                raise ValueError("original ZIP member CRC or uncompressed size differs")
            return
        row = next(csv.reader([line]))
        if len(row) != len(FIELDS):
            yield None
        else:
            yield dict(zip(FIELDS, row))


def parse_time(value: str) -> datetime | None:
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if result.tzinfo is None or result.utcoffset().total_seconds() != 0:
            return None
        return result
    except (ValueError, AttributeError):
        return None


def numeric(value: str, *, minimum: float | None = None,
            maximum: float | None = None) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or (minimum is not None and number < minimum) or (
            maximum is not None and number > maximum):
        return None
    return number


def first_pass(parts: list[Path], location: dict) -> dict:
    qa = {"raw_rows": 0, "unique_timestamp_rows": 0, "duplicate_timestamps": 0,
          "duplicate_timestamps_with_conflicting_values": 0,
          "nonmonotonic_timestamps": 0, "invalid_timestamp_or_row": 0,
          "gaps_over_one_second": 0, "missing_seconds_within_span": 0,
          "maximum_gap_seconds": 0, "segments": 0,
          "missing_or_invalid": {f: 0 for f in FIELDS[1:]},
          "sampling_intervals_seconds": Counter(), "wind_speed_bins_ms": Counter(),
          "first_timestamp_utc": None, "last_timestamp_utc": None}
    previous = None
    previous_row = None
    mean = m2 = 0.0
    valid_speed = 0
    low, high = math.inf, -math.inf
    for row in iter_rows(parts, location):
        qa["raw_rows"] += 1
        when = parse_time(row["_time"]) if row else None
        if when is None:
            qa["invalid_timestamp_or_row"] += 1
            continue
        if previous is not None:
            seconds = (when - previous).total_seconds()
            if seconds == 0:
                qa["duplicate_timestamps"] += 1
                if any(row[field] != previous_row[field] for field in FIELDS[1:]):
                    qa["duplicate_timestamps_with_conflicting_values"] += 1
                continue
            if seconds < 0:
                qa["nonmonotonic_timestamps"] += 1
                continue
            qa["sampling_intervals_seconds"][str(seconds)] += 1
            if seconds > 1:
                qa["gaps_over_one_second"] += 1
                qa["missing_seconds_within_span"] += max(0, math.ceil(seconds) - 1)
                qa["maximum_gap_seconds"] = max(qa["maximum_gap_seconds"], seconds)
                qa["segments"] += 1
        else:
            qa["first_timestamp_utc"] = when.isoformat().replace("+00:00", "Z")
            qa["segments"] = 1
        previous = when
        previous_row = row
        qa["last_timestamp_utc"] = when.isoformat().replace("+00:00", "Z")
        qa["unique_timestamp_rows"] += 1
        for field in FIELDS[1:]:
            value = numeric(row[field], minimum=0 if field == "windspd" else None,
                            maximum=360 if field == "winddir" else None)
            if value is None:
                qa["missing_or_invalid"][field] += 1
            if field == "windspd" and value is not None:
                valid_speed += 1
                delta = value - mean
                mean += delta / valid_speed
                m2 += delta * (value - mean)
                low, high = min(low, value), max(high, value)
                qa["wind_speed_bins_ms"][str(min(int(value), 30))] += 1
        if qa["raw_rows"] % 2_000_000 == 0:
            print(f"checked {qa['raw_rows']:,} raw rows", flush=True)
    if qa["nonmonotonic_timestamps"]:
        raise ValueError("source timestamps are not monotonic; chronological split would be invalid")
    qa["sampling_intervals_seconds"] = dict(qa["sampling_intervals_seconds"].most_common(20))
    qa["wind_speed_bins_ms"] = dict(sorted(qa["wind_speed_bins_ms"].items(), key=lambda p: int(p[0])))
    qa["wind_speed_valid_rows"] = valid_speed
    qa["wind_speed_min_ms"] = low if valid_speed else None
    qa["wind_speed_max_ms"] = high if valid_speed else None
    qa["wind_speed_mean_ms"] = mean if valid_speed else None
    qa["wind_speed_std_ms"] = math.sqrt(m2 / valid_speed) if valid_speed else None
    qa["source"] = SOURCE
    qa["license"] = "CC BY 4.0"
    qa["station_coordinates"] = None
    qa["sensor_height_m"] = None
    qa["source_frequency_hz"] = 1
    qa["timezone"] = "UTC (source timestamp Z)"
    qa["member_crc32_verified"] = True
    return qa


def split_for_index(index: int, total: int) -> str | None:
    a, b = int(total * 0.70), int(total * 0.85)
    if a - EMBARGO_ROWS <= index < a + EMBARGO_ROWS:
        return None
    if b - EMBARGO_ROWS <= index < b + EMBARGO_ROWS:
        return None
    return "train" if index < a else "validation" if index < b else "test"


def export(parts: list[Path], location: dict, qa: dict) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    total = qa["unique_timestamp_rows"]
    counts = Counter()
    files = []
    current_split = None
    stream = writer = raw_stream = None
    previous = None
    index = 0
    segment = 0
    bounds = {}
    def close_file():
        nonlocal stream, writer, raw_stream
        if stream is not None:
            stream.close()
            raw_stream.close()
            stream = writer = None
            raw_stream = None
    for row in iter_rows(parts, location):
        when = parse_time(row["_time"]) if row else None
        if when is None:
            continue
        if previous is not None and when <= previous:
            continue
        if previous is None or (when - previous).total_seconds() > 1:
            segment += 1
        previous = when
        split = split_for_index(index, total)
        index += 1
        if split is None:
            counts["embargo"] += 1
            close_file()
            current_split = None
            continue
        if split != current_split:
            segment += 1
            current_split = split
        if stream is None or counts[split] % ROWS_PER_FILE == 0:
            close_file()
            part_index = counts[split] // ROWS_PER_FILE
            path = OUT / f"{split}_{part_index:03d}.csv.gz"
            raw_stream = path.open("wb")
            compressed = gzip.GzipFile(filename="", mode="wb", fileobj=raw_stream,
                                       compresslevel=6, mtime=0)
            stream = io.TextIOWrapper(compressed, encoding="utf-8", newline="")
            writer = csv.writer(stream)
            writer.writerow(OUTPUT_FIELDS)
            files.append(path)
        values = [
            row["windspd"] if numeric(row["windspd"], minimum=0) is not None else "",
            row["windspd_head"] if numeric(row["windspd_head"]) is not None else "",
            row["temp"] if numeric(row["temp"]) is not None else "",
            row["winddir"] if numeric(row["winddir"], maximum=360) is not None else "",
        ]
        timestamp = when.isoformat().replace("+00:00", "Z")
        writer.writerow((timestamp, segment, *values))
        counts[split] += 1
        if split not in bounds:
            bounds[split] = {"first": timestamp}
        bounds[split]["last"] = timestamp
    close_file()
    if index != total:
        raise ValueError("two passes produced different row counts")
    result = {"source": SOURCE, "split_rule": "chronological 70/15/15 by unique source timestamp; 400-row embargo on each side of both boundaries",
              "counts": dict(counts), "bounds": bounds,
              "files": [{"path": str(path.relative_to(ROOT)).replace("\\", "/"),
                         "size_bytes": path.stat().st_size, "sha256": sha256(path)}
                        for path in files]}
    (OUT / "split_manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--quality-only", action="store_true",
                        help="refresh quality report without rewriting ML splits")
    parser.add_argument("--offline", action="store_true",
                        help="verify saved parts and rebuild outputs without network")
    args = parser.parse_args()
    if args.offline:
        location, parts = local_parts()
    else:
        location = member_location()
        parts = download_parts(location)
        write_raw_manifest(location, parts)
    if args.download_only:
        return
    qa = first_pass(parts, location)
    (OUT / "quality.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "quality.json").write_text(json.dumps(qa, indent=2) + "\n", encoding="utf-8")
    print(f"unique second timestamps: {qa['unique_timestamp_rows']:,}", flush=True)
    if args.quality_only:
        return
    splits = export(parts, location, qa)
    print(json.dumps(splits["counts"], indent=2), flush=True)


if __name__ == "__main__":
    main()
