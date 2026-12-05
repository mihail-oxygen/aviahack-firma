"""Reproducible, read-only audit of duplicate seconds and high wind values."""

from __future__ import annotations

from collections import Counter
import json

try:
    from . import high_frequency_wind_1hz_pipeline as pipeline
except ImportError:
    import high_frequency_wind_1hz_pipeline as pipeline


def audit(rows):
    sizes = Counter()
    duplicate_groups = conflicting_groups = conflicting_rows = 0
    varying_speed_groups = large_speed_spread_groups = 0
    examples = []
    high_values = []
    group = None
    previous = None
    pending_high = None

    def finish(current):
        nonlocal duplicate_groups, conflicting_groups, conflicting_rows
        nonlocal varying_speed_groups, large_speed_spread_groups, previous, pending_high
        if current is None:
            return
        count = current["rows"]
        sizes[str(min(count, 10))] += 1
        if count > 1:
            duplicate_groups += 1
        if current["conflicting_rows"]:
            conflicting_groups += 1
            conflicting_rows += current["conflicting_rows"]
            if len(examples) < 5:
                examples.append({
                    "timestamp_utc": current["timestamp"],
                    "rows": count,
                    "first_speed_ms": current["first_speed"],
                    "speed_min_ms": current["speed_min"],
                    "speed_max_ms": current["speed_max"],
                    "conflicting_rows": current["conflicting_rows"],
                })
        if current["speed_max"] > current["speed_min"]:
            varying_speed_groups += 1
            if current["speed_max"] - current["speed_min"] >= 1:
                large_speed_spread_groups += 1
        if pending_high is not None:
            pending_high["next_speed_ms"] = current["first_speed"]
            pending_high["next_gap_s"] = (
                pipeline.parse_time(current["timestamp"]) -
                pipeline.parse_time(pending_high["timestamp_utc"])
            ).total_seconds()
            pending_high = None
        if current["first_speed"] >= 30:
            item = {
                "timestamp_utc": current["timestamp"],
                "first_speed_ms": current["first_speed"],
                "same_second_rows": count,
                "same_second_speed_min_ms": current["speed_min"],
                "same_second_speed_max_ms": current["speed_max"],
                "previous_speed_ms": previous["first_speed"] if previous else None,
                "previous_gap_s": (
                    pipeline.parse_time(current["timestamp"]) -
                    pipeline.parse_time(previous["timestamp"])
                ).total_seconds() if previous else None,
                "next_speed_ms": None,
                "next_gap_s": None,
            }
            high_values.append(item)
            pending_high = item
        previous = current

    for row in rows:
        if not row:
            continue
        when = pipeline.parse_time(row["_time"])
        if when is None:
            continue
        timestamp = when.isoformat().replace("+00:00", "Z")
        speed = pipeline.numeric(row["windspd"], minimum=0)
        if group is None or group["timestamp"] != timestamp:
            finish(group)
            group = {"timestamp": timestamp, "first": row, "rows": 1,
                     "conflicting_rows": 0, "first_speed": speed,
                     "speed_min": speed, "speed_max": speed}
        else:
            group["rows"] += 1
            if any(row[field] != group["first"][field] for field in pipeline.FIELDS[1:]):
                group["conflicting_rows"] += 1
            if speed is not None:
                group["speed_min"] = min(group["speed_min"], speed)
                group["speed_max"] = max(group["speed_max"], speed)
    finish(group)
    return {
        "source": pipeline.SOURCE,
        "duplicate_group_count": duplicate_groups,
        "conflicting_group_count": conflicting_groups,
        "conflicting_duplicate_rows": conflicting_rows,
        "groups_with_varying_wind_speed": varying_speed_groups,
        "groups_with_speed_spread_ge_1_ms": large_speed_spread_groups,
        "group_size_histogram": dict(sorted(sizes.items(), key=lambda p: int(p[0]))),
        "group_size_10_means_10_or_more": True,
        "conflicting_examples": examples,
        "retained_speed_ge_30_ms": high_values,
        "interpretation": (
            "The original archive explicitly warns that duplicate timestamps may occur. "
            "Different readings share a one-second timestamp; the mechanism cannot be "
            "established from the released fields. High values are retained, not certified "
            "as meteorological gusts. Verify instrument diagnostics and raw logger metadata."
        ),
    }


def main():
    location, parts = pipeline.local_parts()
    result = audit(pipeline.iter_rows(parts, location))
    path = pipeline.OUT / "anomaly_audit.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items()
                      if key not in {"conflicting_examples", "retained_speed_ge_30_ms",
                                     "interpretation"}}, indent=2))
    print(f"retained speeds >=30 m/s: {len(result['retained_speed_ge_30_ms'])}")


if __name__ == "__main__":
    main()
