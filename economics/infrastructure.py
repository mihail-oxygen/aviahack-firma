"""Independent, illustrative five-year infrastructure cost comparison."""

from __future__ import annotations

import csv
import json
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAPEX = ("site_setup_rub", "charging_equipment_rub", "grid_connection_rub", "other_capex_rub")
ANNUAL = ("site_lease_rub_per_year", "maintenance_rub_per_year", "other_opex_rub_per_year")
REQUIRED = CAPEX + ANNUAL + (
    "electricity_kwh_per_year", "electricity_rub_per_kwh", "personnel_fte",
    "personnel_rub_per_fte_year", "airport_service_rub_per_delivery",
)


def number(value: object, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise ValueError(f"{name}: expected a non-negative number")
    try:
        result = Decimal(str(value))
    except Exception as exc:
        raise ValueError(f"{name}: invalid number") from exc
    if not result.is_finite() or result < 0:
        raise ValueError(f"{name}: expected a finite non-negative number")
    return result


def calculate(data: dict) -> list[dict]:
    if data.get("cost_status") != "synthetic_scenario_assumptions_not_quotes":
        raise ValueError("cost_status must explicitly mark scenario assumptions")
    years = number(data["horizon_years"], "horizon_years")
    deliveries = number(data["deliveries_per_year"], "deliveries_per_year")
    if years != int(years) or years <= 0 or deliveries != int(deliveries) or deliveries <= 0:
        raise ValueError("horizon_years and deliveries_per_year must be positive integers")
    scenarios = data["scenarios"]
    if set(scenarios) != {"own_site", "airport", "customer_base"}:
        raise ValueError("Expected exactly three infrastructure scenarios")
    rows = []
    for key, scenario in scenarios.items():
        values = {field: number(scenario[field], f"{key}.{field}") for field in REQUIRED}
        capex = sum((values[field] for field in CAPEX), Decimal(0))
        electricity = values["electricity_kwh_per_year"] * values["electricity_rub_per_kwh"]
        personnel = values["personnel_fte"] * values["personnel_rub_per_fte_year"]
        annual = sum((values[field] for field in ANNUAL), electricity + personnel)
        annual += deliveries * values["airport_service_rub_per_delivery"]
        total = capex + years * annual
        rows.append({
            "scenario": key, "label": scenario["label"], "status": "synthetic_not_a_quote",
            "capex_rub": float(capex), "annual_lease_rub": float(values["site_lease_rub_per_year"]),
            "annual_electricity_rub": float(electricity), "annual_maintenance_rub": float(values["maintenance_rub_per_year"]),
            "annual_personnel_rub": float(personnel), "annual_other_rub": float(values["other_opex_rub_per_year"]),
            "annual_service_fees_rub": float(deliveries * values["airport_service_rub_per_delivery"]),
            "annual_opex_rub": float(annual), "five_year_tco_rub": float(total),
            "five_year_deliveries": int(years * deliveries),
            "infrastructure_rub_per_delivery": float(total / (years * deliveries)),
        })
    return rows


def svg_chart(rows: list[dict]) -> str:
    maximum = max(row["five_year_tco_rub"] for row in rows)
    bars = []
    for index, row in enumerate(rows):
        y = 87 + index * 75
        width = 440 * row["five_year_tco_rub"] / maximum
        label = f'{row["five_year_tco_rub"] / 1_000_000:.1f} млн руб.'
        bars.append(f'<text x="20" y="{y-12}" font-size="16">{row["label"]}</text>'
                    f'<rect x="20" y="{y}" width="{width:.1f}" height="25" fill="#FF910F"/>'
                    f'<text x="{width+30:.1f}" y="{y+19}" font-size="15">{label}</text>')
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="720" height="360" viewBox="0 0 720 360">'
            '<rect width="100%" height="100%" fill="#FAFEE8"/>'
            '<g font-family="Arial,sans-serif" fill="#283333">'
            '<text x="20" y="32" font-size="20" font-weight="bold">5 лет: условные затраты на инфраструктуру</text>'
            + ''.join(bars) + '<text x="20" y="338" font-size="13">Сценарные допущения; не КП и не допуск БАС</text></g></svg>')


def main() -> None:
    data = json.loads((HERE / "infrastructure_assumptions.json").read_text(encoding="utf-8"))
    rows = calculate(data)
    report = {
        "status": "illustrative_synthetic_comparison_not_operational_feasibility",
        "currency": "RUB", "horizon_years": data["horizon_years"],
        "deliveries_per_year": data["deliveries_per_year"],
        "source_prices_used_in_tco": False,
        "airfield_access_confirmed": False,
        "charger_compatibility_confirmed": False,
        "power_capacity_confirmed": False,
        "rows": rows,
    }
    (HERE / "infrastructure_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (HERE / "infrastructure_results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (HERE / "infrastructure_tco.svg").write_text(svg_chart(rows) + "\n", encoding="utf-8")
    for row in rows:
        print(f'{row["label"]}: {row["five_year_tco_rub"]:,.0f} RUB / 5 years')


if __name__ == "__main__":
    main()
