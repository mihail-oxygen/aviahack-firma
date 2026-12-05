"""Deterministic scenario calculator; uses only the Python standard library."""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import json
from pathlib import Path
from typing import Mapping


HERE = Path(__file__).resolve().parent
INPUT_FIELDS = {
    "flights_per_year", "cargo_mass_kg", "rate_rub_per_kg_km",
    "distance_before_km", "distance_after_km", "affected_share",
    "variable_cost_share", "prevented_failures_per_year",
    "loss_per_failure_rub", "investment_rub", "annual_support_rub",
}
INTEGER_FIELDS = {"flights_per_year", "prevented_failures_per_year"}
SHARE_FIELDS = {"affected_share", "variable_cost_share"}
CENT = Decimal("0.01")


def _number(value: object, field: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"{field} must be a JSON number")
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"{field} must be a finite number") from exc
    if not number.is_finite():
        raise ValueError(f"{field} must be a finite number")
    return number


def _json_number(value: Decimal, precision: Decimal = CENT) -> int | float:
    rounded = value.quantize(precision, rounding=ROUND_HALF_UP)
    return int(rounded) if rounded == rounded.to_integral_value() else float(rounded)


def calculate_scenario(raw: Mapping[str, object]) -> dict[str, int | float | bool | None]:
    """Validate assumptions and calculate undiscounted ruble amounts."""
    if not isinstance(raw, Mapping):
        raise ValueError("scenario must be a JSON object")
    field_names = set(raw)
    missing = INPUT_FIELDS - field_names
    extra = field_names - INPUT_FIELDS
    if missing or extra:
        raise ValueError(f"scenario fields: missing={sorted(missing)}, unknown={sorted(extra)}")

    values = {name: _number(raw[name], name) for name in INPUT_FIELDS}
    for name, value in values.items():
        if value < 0:
            raise ValueError(f"{name} cannot be negative")
        if name in SHARE_FIELDS and value > 1:
            raise ValueError(f"{name} must be between 0 and 1")
        if name in INTEGER_FIELDS and (not isinstance(raw[name], int) or isinstance(raw[name], bool)):
            raise ValueError(f"{name} must be a nonnegative integer")

    if values["flights_per_year"] == 0 and values["prevented_failures_per_year"] != 0:
        raise ValueError("prevented_failures_per_year must be 0 when flights_per_year is 0")
    if values["prevented_failures_per_year"] > values["flights_per_year"]:
        raise ValueError("prevented_failures_per_year cannot exceed flights_per_year")

    v = values
    transport = (v["flights_per_year"] * v["cargo_mass_kg"] * v["rate_rub_per_kg_km"]
                 * (v["distance_before_km"] - v["distance_after_km"])
                 * v["affected_share"] * v["variable_cost_share"])
    avoided = v["prevented_failures_per_year"] * v["loss_per_failure_rub"]
    annual = transport + avoided - v["annual_support_rub"]
    payback = v["investment_rub"] / annual * 12 if annual > 0 else None
    return {
        "transport_savings_rub": _json_number(transport),
        "avoided_losses_rub": _json_number(avoided),
        "annual_net_savings_rub": _json_number(annual),
        "payback_possible": annual > 0,
        "payback_months": _json_number(payback) if payback is not None else None,
        "first_year_effect_rub": _json_number(annual - v["investment_rub"]),
        "three_year_effect_rub": _json_number(annual * 3 - v["investment_rub"]),
    }


def scenarios_with_route_metrics(
    assumptions: Mapping[str, object], route_metrics: Mapping[str, object] | None = None
) -> dict[str, dict[str, object]]:
    """Overlay measured scenario route lengths (metres), leaving assumptions untouched."""
    scenarios = assumptions["scenarios"]
    if route_metrics is None:
        return {name: dict(raw) for name, raw in scenarios.items()}
    if (not isinstance(route_metrics, Mapping) or
            type(route_metrics.get("schema_version")) is not int or
            route_metrics["schema_version"] != 1 or
            set(route_metrics) != {"schema_version", "scenarios"}):
        raise ValueError("route metrics need schema_version 1 and scenarios")
    supplied = route_metrics["scenarios"]
    if not isinstance(supplied, Mapping) or set(supplied) != set(scenarios):
        raise ValueError("route metrics must cover exactly the assumption scenarios")
    result = {}
    for name, raw in scenarios.items():
        metric = supplied[name]
        if not isinstance(metric, Mapping) or set(metric) != {"distance_before_m", "distance_after_m"}:
            raise ValueError(f"{name}: expected distance_before_m and distance_after_m")
        before = _number(metric["distance_before_m"], "distance_before_m")
        after = _number(metric["distance_after_m"], "distance_after_m")
        if before < 0 or after < 0:
            raise ValueError("route distances cannot be negative")
        result[name] = dict(raw)
        result[name]["distance_before_km"] = before / 1000
        result[name]["distance_after_km"] = after / 1000
    return result


def calculate_all(assumptions: Mapping[str, object], *,
                  route_metrics: Mapping[str, object] | None = None) -> dict[str, object]:
    if (not isinstance(assumptions, Mapping) or
            type(assumptions.get("schema_version")) is not int or
            assumptions["schema_version"] != 1):
        raise ValueError("assumptions need schema_version 1")
    if assumptions.get("currency") != "RUB":
        raise ValueError("currency must be RUB")
    scenarios = assumptions.get("scenarios")
    if not isinstance(scenarios, Mapping) or not scenarios:
        raise ValueError("scenarios must be a nonempty JSON object")
    if any(not isinstance(name, str) or not name for name in scenarios):
        raise ValueError("each scenario needs a nonempty name")
    return {
        "schema_version": 1,
        "currency": "RUB",
        "scenarios": {name: calculate_scenario(raw) for name, raw in
                      scenarios_with_route_metrics(assumptions, route_metrics).items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assumptions", type=Path, default=HERE / "assumptions.json")
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    parser.add_argument("--route-metrics", type=Path,
                        help="optional simulation route lengths, metres, per scenario (JSON)")
    args = parser.parse_args()
    try:
        with args.assumptions.open("r", encoding="utf-8") as source:
            assumptions = json.load(source, parse_float=Decimal)
        route_metrics = None
        if args.route_metrics:
            with args.route_metrics.open("r", encoding="utf-8") as source:
                route_metrics = json.load(source, parse_float=Decimal)
        results = calculate_all(assumptions, route_metrics=route_metrics)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(args.output)


if __name__ == "__main__":
    main()
