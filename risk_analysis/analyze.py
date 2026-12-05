"""Offline audit of published simulation evidence; no flight-risk probabilities."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from xml.sax.saxutils import escape


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUTCOMES = ("simulated_delivery_success", "preliminarily_cancelled_research_scenario",
            "simulated_critical_outcome", "not_evaluated")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def number(value: str, field: str, *, nonnegative: bool = True) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite number") from exc
    if not math.isfinite(result) or (nonnegative and result < 0):
        raise ValueError(f"{field} must be finite and {'nonnegative' if nonnegative else 'numeric'}")
    return result


def _rounded(value: float) -> float:
    return round(value, 3)


def analyze(document: dict) -> tuple[dict, list[dict], list[dict]]:
    if not isinstance(document, dict) or type(document.get("schema_version")) is not int or \
            document["schema_version"] != 1 or document.get("kind") != "offline_research_risk_register_not_flight_decision":
        raise ValueError("unexpected risk scenario schema")
    scenarios = document.get("scenarios")
    if not isinstance(scenarios, list) or [item.get("id") for item in scenarios] != \
            ["S0", "S1", "S2", "S3", "S4"]:
        raise ValueError("exactly S0-S4 in order are required")
    if document.get("comparison_design", {}).get("review_policy_status") != \
            "synthetic_assumption_for_research_triage_only":
        raise ValueError("review policy must be explicitly synthetic")
    snapshot = document["source_snapshot"]
    hashes = {}
    for label in ("route", "route_report", "legacy_lte_evaluation", "wind_only_stress"):
        info = snapshot[label]
        path = ROOT / info["path"]
        digest = sha256(path)
        if digest != info["sha256"]:
            raise ValueError(f"source hash mismatch: {path}")
        hashes[label] = digest

    route = read_csv(ROOT / snapshot["route"]["path"])
    report = json.loads((ROOT / snapshot["route_report"]["path"]).read_text(encoding="utf-8"))
    points = [tuple(number(row[key], key, nonnegative=False) for key in ("x_m", "y_m", "z_m"))
              for row in route]
    if len(points) < 2 or len(points) != report["waypoints"]:
        raise ValueError("route waypoint count mismatch")
    measured_length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    if abs(measured_length - report["length_m"]) > 0.01:
        raise ValueError("route geometry length differs from report")

    flights = read_csv(ROOT / snapshot["legacy_lte_evaluation"]["path"])
    if len(flights) != 5 or {int(row["signal_losses"]) for row in flights} != {1}:
        raise ValueError("expected five legacy LTE-loss rows")
    phases = [int(number(row["wind_phase_s"], "wind_phase_s")) for row in flights]
    if phases != [0, 60, 120, 180, 240]:
        raise ValueError("unexpected wind phase comparison")
    flight_km = {number(row["route_km"], "route_km") for row in flights}
    if len(flight_km) != 1:
        raise ValueError("flight rows use different route lengths")
    endpoint = [number(row["endpoint_error_m"], "endpoint_error_m") for row in flights]
    max_cross = [number(row["max_cross_track_m"], "max_cross_track_m") for row in flights]
    mean_abs_cross = [number(row["mean_abs_cross_track_m"], "mean_abs_cross_track_m") for row in flights]
    lte_metrics = {
        "status": "partial_historical_simulation_metrics_not_delivery_outcomes",
        "runs": 5, "wind_phases_s": phases,
        "reported_flight_route_km": next(iter(flight_km)),
        "route_length_difference_from_Astar_report_m": _rounded(measured_length - next(iter(flight_km)) * 1000),
        "mean_endpoint_error_m": _rounded(statistics.mean(endpoint)),
        "min_endpoint_error_m": _rounded(min(endpoint)),
        "max_endpoint_error_m": _rounded(max(endpoint)),
        "mean_abs_cross_track_m": _rounded(statistics.mean(mean_abs_cross)),
        "maximum_cross_track_m": _rounded(max(max_cross)),
        "delivery_successes": None, "critical_outcomes": None,
    }
    wind_rows = read_csv(ROOT / snapshot["wind_only_stress"]["path"])
    wind_only = {"status": "partial_wind_only_not_combined_S3",
                 "rows": len(wind_rows),
                 "core_wind_mps": sorted({number(r["core_wind_mps"], "core_wind_mps") for r in wind_rows}),
                 "maximum_cross_track_m": _rounded(max(number(r["max_cross_track_m"], "max_cross_track_m")
                                                       for r in wind_rows))}

    other = document["other_inputs"]
    coverage = json.loads((ROOT / other["coverage"]["path"]).read_text(encoding="utf-8"))
    wind_quality = json.loads((ROOT / other["historical_wind"]["path"]).read_text(encoding="utf-8"))
    energy = json.loads((ROOT / other["energy"]["path"]).read_text(encoding="utf-8"))
    economics = json.loads((ROOT / other["economics"]["path"]).read_text(encoding="utf-8"))
    if coverage.get("data_kind") != "synthetic" or wind_quality.get("rows") != 657600 or \
            energy.get("case_status") != "synthetic_assumption_not_flight_prediction" or \
            economics.get("currency") != "RUB":
        raise ValueError("context source status changed; review before reuse")
    source_hashes = {name: sha256(ROOT / item["path"]) for name, item in other.items()}
    conditional_extra = {name: raw["loss_per_failure_rub"]
                         for name, raw in economics["scenarios"].items()}

    registry = []
    result_rows = []
    fingerprint = hashlib.sha256((json.dumps(scenarios, sort_keys=True, ensure_ascii=False) +
                                  "".join(hashes.values())).encode("utf-8")).hexdigest()
    for scenario in scenarios:
        sid = scenario["id"]
        metric_status = lte_metrics["status"] if sid == "S1" else "not_evaluated"
        registry.append({"scenario_id": sid, "event": scenario["event"],
                         "possible_consequences": "; ".join(scenario["possible_consequences"]),
                         "available_data": "; ".join(scenario["available_data"]),
                         "simulator_capability": scenario["simulator_capability"],
                         "unmodeled_consequences": "; ".join(scenario["unmodeled_consequences"]),
                         "future_operator_measures": "; ".join(scenario["future_operator_measures"]),
                         "metric_status": metric_status,
                         "research_review_hold": scenario["research_review_hold"]})
        for arm in ("baseline", "risk_review"):
            status = ("preliminarily_cancelled_research_scenario"
                      if arm == "risk_review" and scenario["research_review_hold"] else "not_evaluated")
            result_rows.append({
                "arm": arm, "scenario_id": sid, "outcome_status": status,
                "metric_status": metric_status,
                "shared_input_sha256": fingerprint,
                "simulation_runs_with_partial_metrics": lte_metrics["runs"] if sid == "S1" else None,
                "mean_endpoint_error_m": lte_metrics["mean_endpoint_error_m"] if sid == "S1" else None,
                "maximum_cross_track_m": lte_metrics["maximum_cross_track_m"] if sid == "S1" else None,
                "successful_deliveries": None,
                "simulated_critical_outcomes": None,
                "delivery_disruption_observed": None,
                "cargo_loss_rub": None, "aircraft_loss_rub": None,
                "additional_expenses_rub": None,
            })
    counts = {arm: {category: sum(row["arm"] == arm and row["outcome_status"] == category
                                  for row in result_rows) for category in OUTCOMES}
              for arm in ("baseline", "risk_review")}
    if any(sum(categories.values()) != len(scenarios) for categories in counts.values()):
        raise AssertionError("outcome categories do not sum to scenarios")
    result = {
        "status": "offline_research_not_real_aircraft_risk_probability",
        "considered_scenarios_per_arm": len(scenarios),
        "category_counts": counts,
        "unverified_scenarios_per_arm": {
            arm: categories["not_evaluated"] + categories["preliminarily_cancelled_research_scenario"]
            for arm, categories in counts.items()},
        "comparison": {"shared_input_sha256": fingerprint,
                       "physical_outcome_difference_claim": None,
                       "interpretation": "same simulation evidence; research holds do not prove prevented accidents or successful delivery"},
        "existing_Astar_route": {"waypoints": len(points), "length_m": _rounded(measured_length),
                                 "local_crs": report["local_crs"],
                                 "start_requested_latlon": report["start_requested_latlon"],
                                 "goal_requested_latlon": report["goal_requested_latlon"]},
        "S1_legacy_LTE_metrics": lte_metrics,
        "S3_wind_only_context": wind_only,
        "conditional_economic_inputs_not_outcomes": {
            "additional_loss_per_failed_delivery_rub_assumed": conditional_extra,
            "cargo_value_rub": None, "aircraft_value_rub": None,
            "failure_probabilities": None, "expected_loss_rub": None,
            "not_added_to_economics_results": True,
        },
        "energy_context_not_this_route": {
            "status": energy["case_status"],
            "illustrative_difference_wh": energy["comparison"]["difference_without_minus_with_wh"],
            "cannot_infer_aircraft_loss_or_route_feasibility": True,
        },
        "source_sha256": {**hashes, **source_hashes},
        "rows": result_rows,
    }
    return result, registry, result_rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _charts(result: dict) -> None:
    counts = result["category_counts"]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="720" height="275" viewBox="0 0 720 275">',
             '<rect width="720" height="275" fill="#FAFEE8"/>',
             '<text x="20" y="27" font-size="17">Исходы пяти сценариев: доказательств доставки нет</text>']
    labels = [("Успех симуляции", "simulated_delivery_success"),
              ("Исследование отложено", "preliminarily_cancelled_research_scenario"),
              ("Критический исход", "simulated_critical_outcome"),
              ("Не проверено", "not_evaluated")]
    for i, (label, key) in enumerate(labels):
        y = 55 + i * 48
        b, a = counts["baseline"][key], counts["risk_review"][key]
        parts += [f'<text x="20" y="{y+14}" font-size="13">{escape(label)}</text>',
                  f'<rect x="250" y="{y}" width="{b*35}" height="16" fill="#819098"/>',
                  f'<text x="{260+b*35}" y="{y+13}" font-size="12">база {b}</text>',
                  f'<rect x="460" y="{y}" width="{a*35}" height="16" fill="#FF910F"/>',
                  f'<text x="{470+a*35}" y="{y+13}" font-size="12">анализ {a}</text>']
    parts.append('<text x="20" y="260" font-size="11">Отложенные исследования не равны предотвращённым авариям.</text></svg>')
    (HERE / "outcome_status.svg").write_text("\n".join(parts) + "\n", encoding="utf-8")

    flight_rows = read_csv(HERE / "source/flight_evaluation.csv")
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="780" height="310" viewBox="0 0 780 310">',
             '<rect width="780" height="310" fill="#FAFEE8"/>',
             '<text x="20" y="28" font-size="17">Историческая LTE-симуляция: ошибка конечной позиции, м</text>']
    for i, row in enumerate(flight_rows):
        y = 53 + i * 43
        value = float(row["endpoint_error_m"])
        parts += [f'<text x="20" y="{y+16}" font-size="13">фаза {escape(row["wind_phase_s"])} с</text>',
                  f'<rect x="130" y="{y}" width="{value/700*500:.1f}" height="22" fill="#FF910F"/>',
                  f'<text x="{140+value/700*500:.1f}" y="{y+16}" font-size="13">{value:.2f}</text>']
    parts.append('<text x="20" y="292" font-size="11">Ошибка позиции не является признаком успешной доставки или аварии.</text></svg>')
    (HERE / "lte_endpoint_error.svg").write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    document = json.loads((HERE / "scenarios.json").read_text(encoding="utf-8"))
    result, registry, rows = analyze(document)
    (HERE / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_csv(HERE / "risk_register.csv", registry)
    _write_csv(HERE / "results.csv", rows)
    _charts(result)
    print(HERE / "results.json")


if __name__ == "__main__":
    main()
