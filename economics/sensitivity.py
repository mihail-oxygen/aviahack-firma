"""One-factor-at-a-time sensitivity of the existing economic scenarios."""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP
import json
from pathlib import Path

try:
    from economics.calculator import (HERE, _number, calculate_scenario,
                                      calculate_all, scenarios_with_route_metrics)
except ModuleNotFoundError:  # direct script invocation from repository root
    from calculator import (HERE, _number, calculate_scenario,
                            calculate_all, scenarios_with_route_metrics)


FACTORS = (Decimal("0"), Decimal("0.5"), Decimal("0.75"),
           Decimal("1"), Decimal("1.25"), Decimal("1.5"), Decimal("2"))
PARAMETERS = (
    "flights_per_year", "route_saving_km", "prevented_failures_per_year",
    "loss_per_failure_rub", "investment_rub", "annual_support_rub",
)
UNITS = {"flights_per_year": "flights/year", "route_saving_km": "km",
         "prevented_failures_per_year": "failures/year",
         "loss_per_failure_rub": "RUB/failure", "investment_rub": "RUB",
         "annual_support_rub": "RUB/year"}


def minimum_failures(raw: dict[str, object], *, first_year: bool = False) -> int | None:
    """Smallest integer failure count for net >= 0 (or first-year effect >= 0)."""
    calculate_scenario(raw)  # validate all inputs with the original calculator
    zero = dict(raw)
    zero["prevented_failures_per_year"] = 0
    annual_without_failures = Decimal(str(calculate_scenario(zero)["annual_net_savings_rub"]))
    target = _number(raw["investment_rub"], "investment_rub") if first_year else Decimal(0)
    gap = target - annual_without_failures
    if gap <= 0:
        return 0
    loss = _number(raw["loss_per_failure_rub"], "loss_per_failure_rub")
    if loss == 0:
        return None
    needed = int((gap / loss).to_integral_value(rounding=ROUND_CEILING))
    return needed if needed <= raw["flights_per_year"] else None


def analyze(assumptions: dict[str, object], *, route_metrics: dict[str, object] | None = None,
            factors: tuple[Decimal, ...] = FACTORS) -> dict[str, object]:
    """Vary one input at a time; all other scenario assumptions stay fixed."""
    calculate_all(assumptions, route_metrics=route_metrics)
    if not factors or any(not isinstance(f, Decimal) or not f.is_finite() or f < 0 for f in factors):
        raise ValueError("factors must be nonempty finite nonnegative Decimals")
    scenarios = scenarios_with_route_metrics(assumptions, route_metrics)
    rows = []
    excluded = []
    thresholds = {}
    for name, baseline in scenarios.items():
        saving = _number(baseline["distance_before_km"], "distance_before_km") - _number(
            baseline["distance_after_km"], "distance_after_km")
        thresholds[name] = {
            "annual_operating_break_even_failures": minimum_failures(baseline),
            "first_year_payback_failures": minimum_failures(baseline, first_year=True),
        }
        for parameter in PARAMETERS:
            original = saving if parameter == "route_saving_km" else _number(baseline[parameter], parameter)
            for factor in factors:
                changed = dict(baseline)
                value = original * factor
                if parameter in ("flights_per_year", "prevented_failures_per_year"):
                    value = int(value.to_integral_value(rounding=ROUND_HALF_UP))
                if parameter == "flights_per_year":
                    baseline_flights = baseline["flights_per_year"]
                    # Preserve the assumed failures-per-flight ratio; floor to a whole event.
                    changed["prevented_failures_per_year"] = (
                        int(Decimal(baseline["prevented_failures_per_year"]) * value /
                            Decimal(baseline_flights)) if baseline_flights else 0)
                if parameter == "prevented_failures_per_year" and value > baseline["flights_per_year"]:
                    excluded.append({"scenario": name, "parameter": parameter,
                                     "factor": str(factor), "input_value": value,
                                     "reason": "prevented_failures_per_year exceeds flights_per_year"})
                    continue
                if parameter == "route_saving_km":
                    changed["distance_after_km"] = _number(baseline["distance_before_km"],
                                                          "distance_before_km") - value
                    if changed["distance_after_km"] < 0:
                        raise ValueError("route saving exceeds route length")
                else:
                    changed[parameter] = value
                result = calculate_scenario(changed)
                rows.append({"scenario": name, "parameter": parameter,
                             "factor": str(factor), "input_value": str(value),
                             "unit": UNITS[parameter],
                             "flights_per_year": changed["flights_per_year"],
                             "prevented_failures_per_year": changed["prevented_failures_per_year"],
                             **result})
    return {"schema_version": 1, "currency": "RUB",
            "method": "one_factor_at_a_time; independent hypothetical changes",
            "distance_source": "external_route_metrics" if route_metrics is not None else "synthetic_visualizer_routes",
            "factors": [str(f) for f in factors], "thresholds": thresholds,
            "excluded": excluded, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assumptions", type=Path, default=HERE / "assumptions.json")
    parser.add_argument("--route-metrics", type=Path)
    parser.add_argument("--output-json", type=Path, default=HERE / "sensitivity_results.json")
    parser.add_argument("--output-csv", type=Path, default=HERE / "sensitivity_results.csv")
    args = parser.parse_args()
    try:
        with args.assumptions.open(encoding="utf-8") as source:
            assumptions = json.load(source, parse_float=Decimal)
        route_metrics = None
        if args.route_metrics:
            with args.route_metrics.open(encoding="utf-8") as source:
                route_metrics = json.load(source, parse_float=Decimal)
        report = analyze(assumptions, route_metrics=route_metrics)
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with args.output_csv.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(report["rows"][0]))
            writer.writeheader()
            writer.writerows(report["rows"])
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(args.output_json)
    print(args.output_csv)


if __name__ == "__main__":
    main()
