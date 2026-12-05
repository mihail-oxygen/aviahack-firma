"""Extend the baseline paired flight test to larger overlapping link/GNSS gaps."""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.compare_forecasts import (  # noqa: E402
    GAP_LENGTHS_M as BASELINE_GAPS_M,
    METHODS,
    METRICS,
    PHASES,
    ROUTES,
    run,
)

GAP_LENGTHS_M = (5000, 6500)
OUT = ROOT / "data/routes"
PROGRESS = OUT / ".large_outage_comparison_progress.json"
CSV_PATH = OUT / "large_outage_comparison.csv"
JSON_PATH = OUT / "large_outage_comparison.json"


def write_results(rows):
    expected = {
        (route, gap, phase, method)
        for route in ROUTES
        for gap in GAP_LENGTHS_M
        for phase in PHASES
        for method in METHODS
    }
    keys = {
        (row["route"], int(row["gap_m"]), int(row["phase_s"]), row["method"])
        for row in rows
    }
    if len(rows) != len(expected) or keys != expected:
        raise ValueError("Expected exactly one result for each of the 32 large-gap cases")
    rows.sort(
        key=lambda row: (
            list(ROUTES).index(row["route"]),
            GAP_LENGTHS_M.index(int(row["gap_m"])),
            PHASES.index(int(row["phase_s"])),
            METHODS.index(row["method"]),
        )
    )
    with CSV_PATH.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for method in METHODS:
        subset = [row for row in rows if row["method"] == method]
        summary[method] = {
            metric: float(np.mean([float(row[metric]) for row in subset]))
            for metric in METRICS
        }
        summary[method]["median_total_compute_s"] = float(
            statistics.median(float(row["total_compute_s"]) for row in subset)
        )
        summary[method]["median_prediction_compute_s"] = float(
            statistics.median(float(row["prediction_compute_s"]) for row in subset)
        )
        summary[method]["median_peak_python_memory_kib"] = float(
            statistics.median(float(row["peak_python_memory_kib"]) for row in subset)
        )

    scenario_summary = []
    for route in ROUTES:
        for gap in GAP_LENGTHS_M:
            for phase in PHASES:
                subset = [
                    row for row in rows
                    if row["route"] == route
                    and int(row["gap_m"]) == gap
                    and int(row["phase_s"]) == phase
                ]
                scenario_summary.append({
                    "route": route,
                    "cellular_no_link_width_m": gap,
                    "wind_phase_s": phase,
                    "methods": {
                        method: {
                            metric: float(np.mean([
                                float(row[metric]) for row in subset
                                if row["method"] == method
                            ]))
                            for metric in METRICS
                        }
                        for method in METHODS
                    },
                })

    selected = min(
        METHODS,
        key=lambda method: (
            summary[method]["mae_m"],
            summary[method]["rmse_m"],
            summary[method]["endpoint_error_m"],
        ),
    )
    report = {
        "scenario": (
            "Same routes, wind, noise, and control settings as the baseline test; "
            "larger overlapping cellular and GNSS outages"
        ),
        "flight_count": len(rows),
        "routes": list(ROUTES),
        "wind_phases_s": list(PHASES),
        "baseline_gap_widths_m": list(BASELINE_GAPS_M),
        "tested_cellular_no_link_widths_m": list(GAP_LENGTHS_M),
        "methods": list(METHODS),
        "selected_by": "lowest mean cross-track MAE; RMSE and endpoint error tie-breakers",
        "selected": selected,
        "summary": summary,
        "scenario_summary": scenario_summary,
        "limitations": [
            "The tested cellular no-link interval is gap_m wide; the GNSS blackout "
            "uses the baseline callback and is 200 m shorter.",
            "The new 1 Hz Ridge model is not included: its sensor-frame wind vectors "
            "are not calibrated to the simulator's ENU wind field.",
        ],
    }
    JSON_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    return report


def main(max_flights=None):
    OUT.mkdir(parents=True, exist_ok=True)
    cases = [
        (method, phase, gap, route)
        for route in ROUTES
        for gap in GAP_LENGTHS_M
        for phase in PHASES
        for method in METHODS
    ]
    expected_keys = {
        (route, gap, phase, method)
        for method, phase, gap, route in cases
    }
    rows = json.loads(PROGRESS.read_text(encoding="utf-8")) if PROGRESS.exists() else []
    completed = [
        (row["route"], int(row["gap_m"]), int(row["phase_s"]), row["method"])
        for row in rows
    ]
    if len(completed) != len(set(completed)) or not set(completed) <= expected_keys:
        raise ValueError(f"Invalid or duplicate experiment checkpoint: {PROGRESS}")

    newly_completed = 0
    for method, phase, gap, route in cases:
        key = (route, gap, phase, method)
        if key in completed:
            continue
        rows.append(run(method, phase, gap, route))
        completed.append(key)
        temporary = PROGRESS.with_suffix(PROGRESS.suffix + ".tmp")
        temporary.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        temporary.replace(PROGRESS)
        newly_completed += 1
        print(
            f"Completed {len(rows)}/{len(cases)}: {route}, no-link={gap} m, "
            f"phase={phase} s, {method}",
            flush=True,
        )
        if max_flights is not None and newly_completed >= max_flights and len(rows) < len(cases):
            return

    report = write_results(rows)
    PROGRESS.unlink(missing_ok=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-flights", type=int)
    args = parser.parse_args()
    if args.max_flights is not None and args.max_flights < 1:
        parser.error("--max-flights must be positive")
    main(args.max_flights)
