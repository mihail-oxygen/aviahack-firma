"""Offline, hypothetical energy comparison; never a flight-safety calculator."""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import gzip
import hashlib
import json
from pathlib import Path
from xml.sax.saxutils import escape


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
UNITS = {
    "nominal_energy_wh": "Wh", "usable_share": "fraction", "initial_soc_share": "fraction",
    "battery_temperature_c": "degC", "reference_battery_temperature_c": "degC",
    "temperature_derate_per_c": "1/degC", "cruise_power_w": "W",
    "auxiliary_power_w": "W", "weather_power_multiplier": "fraction",
    "with_firma_extra_energy_wh": "Wh",
}
SENSITIVITY_NAMES = (
    "nominal_energy_wh", "battery_temperature_c", "temperature_derate_per_c",
    "cruise_power_w", "weather_power_multiplier", "with_firma_extra_energy_wh",
)
CENT = Decimal("0.01")


def spec_number(spec: object, unit: str, *, negative_ok: bool = False) -> Decimal:
    """Require every illustrative number to retain its unit, provenance, and status."""
    if not isinstance(spec, dict) or set(spec) != {"value", "unit", "source", "status"}:
        raise ValueError("each assumption needs value, unit, source and status")
    if spec["unit"] != unit or spec["status"] != "synthetic_assumption":
        raise ValueError(f"assumption must have unit {unit} and status synthetic_assumption")
    if not isinstance(spec["source"], str) or not spec["source"].strip():
        raise ValueError("assumption source must be a nonempty description")
    value = spec["value"]
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError("assumption value must be a finite number")
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("assumption value must be a finite number") from exc
    if not result.is_finite() or (result < 0 and not negative_ok):
        raise ValueError("assumption value must be finite and nonnegative")
    return result


def _rounded(value: Decimal) -> int | float:
    value = value.quantize(CENT, rounding=ROUND_HALF_UP)
    return int(value) if value == value.to_integral_value() else float(value)


def calculate(document: dict, overrides: dict[str, Decimal] | None = None) -> dict:
    """Compute paired scenarios with shared aircraft, battery and weather parameters."""
    if not isinstance(document, dict) or type(document.get("schema_version")) is not int or \
            document["schema_version"] != 1 or \
            document.get("record_kind") != "synthetic_research_scenario_not_aircraft_specification":
        raise ValueError("expected synthetic research assumptions schema_version 1")
    settings = document.get("settings")
    if not isinstance(settings, dict) or set(settings) != set(UNITS) - {"with_firma_extra_energy_wh"}:
        raise ValueError("settings fields are incomplete or unknown")
    values = {name: spec_number(settings[name], unit,
                                negative_ok=name in ("battery_temperature_c", "reference_battery_temperature_c"))
              for name, unit in UNITS.items() if name != "with_firma_extra_energy_wh"}
    if overrides:
        if set(overrides) - set(SENSITIVITY_NAMES):
            raise ValueError("unknown sensitivity override")
        for name, value in overrides.items():
            if not isinstance(value, Decimal) or not value.is_finite() or \
                    (value < 0 and name != "battery_temperature_c"):
                raise ValueError("override must be a finite allowed Decimal")
            if name != "with_firma_extra_energy_wh":
                values[name] = value
    for name in ("usable_share", "initial_soc_share"):
        if values[name] > 1:
            raise ValueError(f"{name} must be <= 1")
    temperature_factor = max(Decimal(0), Decimal(1) - values["temperature_derate_per_c"] *
                             max(Decimal(0), values["reference_battery_temperature_c"] -
                                 values["battery_temperature_c"]))
    available = (values["nominal_energy_wh"] * values["usable_share"] *
                 values["initial_soc_share"] * temperature_factor)
    scenarios = document.get("scenarios")
    if not isinstance(scenarios, dict) or set(scenarios) != {"without_firma", "with_firma"}:
        raise ValueError("need without_firma and with_firma scenarios")
    case_results = {}
    raw_totals = {}
    for name, scenario in scenarios.items():
        if not isinstance(scenario, dict) or set(scenario) != {"cruise_intervals_min", "fixed_extra_energy_wh"}:
            raise ValueError(f"{name}: invalid scenario fields")
        intervals = scenario["cruise_intervals_min"]
        if not isinstance(intervals, list) or not intervals:
            raise ValueError("cruise_intervals_min must be a nonempty list")
        minutes = sum((spec_number(item, "min") for item in intervals), Decimal(0))
        extra = spec_number(scenario["fixed_extra_energy_wh"], "Wh")
        if name == "with_firma" and overrides and "with_firma_extra_energy_wh" in overrides:
            extra = overrides["with_firma_extra_energy_wh"]
        cruise = values["cruise_power_w"] * minutes / 60 * values["weather_power_multiplier"]
        auxiliary = values["auxiliary_power_w"] * minutes / 60
        total = cruise + auxiliary + extra
        raw_totals[name] = total
        case_results[name] = {
            "cruise_duration_min": _rounded(minutes), "cruise_energy_wh": _rounded(cruise),
            "auxiliary_energy_wh": _rounded(auxiliary), "fixed_extra_energy_wh": _rounded(extra),
            "total_energy_wh": _rounded(total), "total_energy_kwh": _rounded(total / 1000),
            "available_energy_wh_hypothetical": _rounded(available),
            "energy_minus_available_wh_hypothetical": _rounded(total - available),
        }
    difference = raw_totals["without_firma"] - raw_totals["with_firma"]
    relative = difference / raw_totals["without_firma"] * 100 if raw_totals["without_firma"] else None
    return {
        "case_status": "synthetic_assumption_not_flight_prediction",
        "battery_temperature_c_assumed": _rounded(values["battery_temperature_c"]),
        "temperature_factor_hypothetical": _rounded(temperature_factor),
        "available_energy_wh_hypothetical": _rounded(available),
        "scenarios": case_results,
        "comparison": {"difference_without_minus_with_wh": _rounded(difference),
                       "difference_without_minus_with_kwh": _rounded(difference / 1000),
                       "relative_reduction_percent": _rounded(relative) if relative is not None else None},
    }


def sensitivity(document: dict) -> list[dict]:
    """One factor at a time; variants remain explicitly synthetic."""
    variants = document.get("sensitivity_variants")
    if not isinstance(variants, dict) or set(variants) != set(SENSITIVITY_NAMES):
        raise ValueError("sensitivity variants are incomplete or unknown")
    rows = []
    for name in SENSITIVITY_NAMES:
        options = variants[name]
        if not isinstance(options, list) or not options:
            raise ValueError(f"{name}: options must be a nonempty list")
        for spec in options:
            value = spec_number(spec, UNITS[name], negative_ok=name == "battery_temperature_c")
            report = calculate(document, {name: value})
            rows.append({
                "status": "synthetic_assumption", "parameter": name,
                "value": str(value), "unit": UNITS[name],
                "without_firma_wh": report["scenarios"]["without_firma"]["total_energy_wh"],
                "with_firma_wh": report["scenarios"]["with_firma"]["total_energy_wh"],
                "difference_wh": report["comparison"]["difference_without_minus_with_wh"],
                "relative_reduction_percent": report["comparison"]["relative_reduction_percent"],
                "available_energy_wh_hypothetical": report["available_energy_wh_hypothetical"],
            })
    return rows


def source_context() -> dict:
    """Check published research and archived ERA5 without turning them into power data."""
    research = json.loads((ROOT / "data/research/dexaero_energy_sources.json").read_text(encoding="utf-8"))
    aircraft = next((item for item in research["aircraft"] if item["aircraft_model"] == "T-300-8E"), None)
    if aircraft is None or aircraft["battery"]["nominal_energy_wh"] is not None or \
            aircraft["flight_mode_power_w"]["level_cruise"] is not None or aircraft["route_energy_ready"]:
        raise ValueError("research profile changed: review energy assumptions before generation")
    quality = json.loads((ROOT / "data/processed/wind_quality.json").read_text(encoding="utf-8"))
    archive = ROOT / "data/processed/wind_dataset.csv.gz"
    digest = hashlib.sha256()
    with archive.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != quality["csv_gzip_sha256"]:
        raise ValueError("ERA5 archive SHA-256 differs from wind_quality.json")
    with gzip.open(archive, "rt", encoding="utf-8", newline="") as source:
        sample = next(csv.DictReader(source))
    return {
        "aircraft_model_context_only": "T-300-8E",
        "operator_claims": aircraft["operator_claims"],
        "manufacturer_claims": aircraft["manufacturer_claims"],
        "supplier_listing_claims": aircraft["supplier_listing_claims"],
        "published_battery_nominal_energy_wh": aircraft["battery"]["nominal_energy_wh"],
        "published_cruise_power_w": aircraft["flight_mode_power_w"]["level_cruise"],
        "source_disagreement": "cruise speed 155 vs 170 km/h; range 200 vs 140 km under different undisclosed conditions",
        "wind_dataset": {"source": "Open-Meteo ERA5 hourly reanalysis, not flight telemetry",
                         "rows": quality["rows"], "requested_points": quality["requested_points"],
                         "first_timestamp_utc": quality["first_timestamp_utc"],
                         "last_timestamp_utc": quality["last_timestamp_utc"],
                         "gzip_sha256_verified": True,
                         "sample_actual_era5_not_used_to_calibrate_power": {
                             key: sample[key] for key in ("timestamp_utc", "point_id", "wind_speed_100m", "temperature_2m")}},
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _bar_chart(rows: list[dict], path: Path) -> None:
    height = 50 + 25 * len(rows)
    scale = max(abs(float(row["difference_wh"])) for row in rows) or 1
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{height}" viewBox="0 0 900 {height}">',
             '<rect width="900" height="100%" fill="#FAFEE8"/>',
             '<text x="20" y="22" font-size="17">Сценарная чувствительность: без ФиРМа − с ФиРМа, Вт·ч</text>',
             f'<line x1="590" y1="35" x2="590" y2="{height-10}" stroke="#444"/>']
    for i, row in enumerate(rows):
        y = 52 + i * 25
        label = f'{row["parameter"]} = {row["value"]} {row["unit"]}'
        value = float(row["difference_wh"])
        width = abs(value) / scale * 260
        x = 590 if value >= 0 else 590 - width
        color = "#FF910F" if value >= 0 else "#485660"
        parts += [f'<text x="20" y="{y+12}" font-size="12">{escape(label)}</text>',
                  f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="15" fill="{color}"/>',
                  f'<text x="{610 if value >= 0 else 600}" y="{y+12}" font-size="12">{value:.0f}</text>']
    parts.append('</svg>')
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _temperature_chart(rows: list[dict], path: Path, battery_temperature_c: int | float) -> None:
    selected = [r for r in rows if r["parameter"] == "temperature_derate_per_c"]
    maximum = max(float(r["available_energy_wh_hypothetical"]) for r in selected) or 1
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="650" height="260" viewBox="0 0 650 260">',
             '<rect width="650" height="260" fill="#FAFEE8"/>',
             f'<text x="20" y="24" font-size="17">Сценарная доступная энергия при батарее {battery_temperature_c:g} °C</text>']
    for i, row in enumerate(selected):
        y = 60 + i * 58
        value = float(row["available_energy_wh_hypothetical"])
        parts += [f'<text x="20" y="{y+18}" font-size="13">k={escape(row["value"])} 1/°C</text>',
                  f'<rect x="170" y="{y}" width="{value / maximum * 360:.1f}" height="25" fill="#FF910F"/>',
                  f'<text x="545" y="{y+18}" font-size="13">{value:.0f} Wh</text>']
    parts.append('</svg>')
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assumptions", type=Path, default=HERE / "assumptions.json")
    args = parser.parse_args()
    try:
        document = json.loads(args.assumptions.read_text(encoding="utf-8"), parse_float=Decimal)
        report = calculate(document)
        report["source_context"] = source_context()
        report["simulation_input_status"] = (
            "No paired route durations or aircraft power logs published in main; "
            "colleague forecast branch reports lateral errors, not energy or extra path length")
        rows = sensitivity(document)
        (HERE / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _write_csv(HERE / "results.csv", [
            {"status": report["case_status"], "scenario": name, **values}
            for name, values in report["scenarios"].items()])
        _write_csv(HERE / "sensitivity_results.csv", rows)
        _bar_chart(rows, HERE / "sensitivity_chart.svg")
        _temperature_chart(rows, HERE / "temperature_chart.svg", report["battery_temperature_c_assumed"])
    except (OSError, ValueError, KeyError, StopIteration, json.JSONDecodeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(HERE / "results.json")


if __name__ == "__main__":
    main()
