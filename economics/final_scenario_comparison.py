"""Reproduce an evidence-separated comparison of three conditional cost arms."""

from __future__ import annotations

import csv
from decimal import Decimal, ROUND_CEILING
import hashlib
import html
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
INPUTS = {
    "economic_assumptions": "economics/assumptions.json",
    "economic_results": "economics/results.json",
    "energy_assumptions": "energy/assumptions.json",
    "energy_results": "energy/results.json",
    "risk_results": "risk_analysis/results.json",
    "simulation_comparison": "data/processed/simulation_comparison/comparison.json",
    "simulation_handoff": "data/processed/simulation_comparison/energy_economics_handoff.json",
    "infrastructure_results": "economics/infrastructure_results.json",
    "additional_infrastructure_results": "economics/additional_infrastructure_results.json",
    "infrastructure_concept": "docs/INFRASTRUCTURE_CONCEPT.md",
    "comparison_assumptions": "economics/final_scenario_assumptions.json",
}
EXPERIMENT_CSV_FIELDS = (
    "experiment", "alignment", "metric", "unit", "without_firma",
    "with_forecast_addon", "difference_with_minus_without", "relative_difference_pct",
    "status", "source", "note",
)
ECONOMIC_CSV_FIELDS = (
    "case_id", "evidence_status", "scenario", "flights_per_year",
    "average_route_km_assumed", "transport_work_tkm_per_year",
    "flight_energy_kwh", "flight_electricity_rub_per_year",
    "annual_transport_rub", "infrastructure_capex_rub",
    "infrastructure_opex_rub_per_year", "infrastructure_electricity_rub_per_year_in_opex",
    "infrastructure_tco_5y_rub", "software_investment_rub",
    "software_support_rub_per_year", "annual_operating_rub",
    "five_year_known_cost_excluding_failure_rub",
    "known_cost_per_attempted_delivery_rub",
    "failed_delivery_probability_assumed", "additional_loss_per_failure_rub_assumed",
    "expected_damage_rub_per_year", "helicopter_dispatch_fraction_assumed",
    "helicopter_unit_cost_rub_assumed", "helicopter_rub_per_year",
    "five_year_total_conditional_rub", "successful_bas_deliveries_per_year_assumed",
    "cost_per_successful_bas_delivery_rub",
    "difference_vs_S2_5y_rub", "absolute_difference_vs_S2_5y_rub",
    "difference_vs_S2_pct", "annual_operating_difference_vs_S2_rub",
    "annual_operating_difference_vs_S2_pct", "transport_work_difference_vs_S2_tkm",
    "transport_work_difference_vs_S2_pct",
    "cost_per_success_difference_vs_S2_rub",
    "cost_per_success_difference_vs_S2_pct",
    "break_even_prevented_failures_5y_vs_S2",
    "break_even_probability_reduction_pp_vs_S2",
)


def d(value: object, name: str, *, minimum: Decimal = Decimal(0),
      maximum: Decimal | None = None) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"{name} must be a number")
    result = Decimal(str(value))
    if not result.is_finite() or result < minimum or (
            maximum is not None and result > maximum):
        raise ValueError(f"{name} outside allowed range")
    return result


def number(value: Decimal | None, places: str = "0.01") -> int | float | None:
    if value is None:
        return None
    rounded = value.quantize(Decimal(places))
    return int(rounded) if rounded == rounded.to_integral_value() else float(rounded)


def load_inputs(root: Path = ROOT) -> tuple[dict, dict]:
    loaded = {}
    hashes = {}
    for key, name in INPUTS.items():
        raw = (root / name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        if name.endswith(".json"):
            loaded[key] = json.loads(raw)
    if loaded["comparison_assumptions"]["schema_version"] != 1:
        raise ValueError("unexpected comparison assumptions schema")
    if loaded["economic_assumptions"]["currency"] != "RUB":
        raise ValueError("economic currency must be RUB")
    if not loaded["simulation_handoff"]["eligible_for_completed_delivery_comparison"] is False:
        raise ValueError("published route handoff no longer has the documented limitation")
    return loaded, hashes


def experimental_rows(source: dict) -> list[dict]:
    comparison = source["simulation_comparison"]
    rows = [{
        "experiment": "maintained_connectivity_S1",
        "alignment": "S1: no published paired flight experiment",
        "metric": "completed_delivery_comparison", "unit": None,
        "without_firma": None, "with_forecast_addon": None,
        "difference_with_minus_without": None, "relative_difference_pct": None,
        "status": "not_evaluated", "source": None,
        "note": "The 109.6/89.3 km routes are synthetic economics inputs, not experimental outcomes.",
    }]
    for experiment_id, experiment in comparison["experiments"].items():
        alignment = ("S2/S3 partial proxy: one 94.76 km pair with overlapping LTE/GNSS gaps"
                     if experiment_id == "existing_route_94km" else
                     "Separate GNSS-gap/forecast grid; not a completed S2/S3 delivery comparison")
        for item in experiment["metrics"]:
            before, after = item["without_firma"], item["with_firma"]
            relative = ((after - before) / before * 100
                        if before is not None and after is not None and before != 0
                        else None)
            rows.append({
                "experiment": experiment_id, "alignment": alignment,
                "metric": item["metric"], "unit": item["unit"],
                "without_firma": before, "with_forecast_addon": after,
                "difference_with_minus_without": item["difference"],
                "relative_difference_pct": round(relative, 4) if relative is not None else None,
                "status": item["status"],
                "source": "data/processed/simulation_comparison/comparison.json",
                "note": item.get("missing_reason") or item.get("aggregation"),
            })
    return rows


def validate_case(case: dict) -> None:
    if set(case["failure_probabilities"]) != {"S1", "S2", "S3"}:
        raise ValueError("probabilities must cover S1/S2/S3")
    for key, value in case["failure_probabilities"].items():
        d(value, f"{key} failure probability", maximum=Decimal(1))
    d(case["helicopter_dispatch_fraction"], "helicopter dispatch fraction",
      maximum=Decimal(1))
    d(case["helicopter_unit_cost_rub"], "helicopter unit cost")


def economic_row(source: dict, scenario: str, case: dict | None) -> dict:
    base = source["economic_assumptions"]["scenarios"][
        source["comparison_assumptions"]["economic_anchor_scenario"]]
    facility_name = source["comparison_assumptions"]["common_infrastructure_scenario"]
    facility = next(row for row in source["infrastructure_results"]["rows"]
                    if row["scenario"] == facility_name)
    horizon = d(source["comparison_assumptions"]["horizon_years"], "horizon")
    flights = d(base["flights_per_year"], "flights")
    mass = d(base["cargo_mass_kg"], "cargo mass")
    rate = d(base["rate_rub_per_kg_km"], "transport rate")
    direct = d(base["distance_after_km"], "direct distance")
    detour = d(base["distance_before_km"], "detour distance")
    affected = d(base["affected_share"], "affected share", maximum=Decimal(1))
    variable = d(base["variable_cost_share"], "variable share", maximum=Decimal(1))
    if flights <= 0 or horizon <= 0 or detour < direct:
        raise ValueError("incompatible economic anchor assumptions")
    route_extra = affected * (detour - direct) if scenario == "S1" else Decimal(0)
    average_route = direct + route_extra
    annual_transport = flights * mass * rate * (
        direct + route_extra * variable)
    work_tkm = flights * mass / 1000 * average_route
    facility_capex = d(facility["capex_rub"], "facility capex")
    facility_opex = d(facility["annual_opex_rub"], "facility opex")
    facility_electricity = d(facility["annual_electricity_rub"], "facility electricity")
    investment = d(base["investment_rub"], "software investment") if scenario == "S3" else Decimal(0)
    support = d(base["annual_support_rub"], "software support") if scenario == "S3" else Decimal(0)
    annual_operating = annual_transport + facility_opex + support
    known_five_year = facility_capex + investment + horizon * annual_operating
    loss_per_failure = d(base["loss_per_failure_rub"], "additional loss")
    probability = (d(case["failure_probabilities"][scenario], "failure probability",
                     maximum=Decimal(1)) if case is not None else None)
    helicopter_share = (d(case["helicopter_dispatch_fraction"], "helicopter share",
                          maximum=Decimal(1)) if case is not None else None)
    helicopter_unit = (d(case["helicopter_unit_cost_rub"], "helicopter cost")
                       if case is not None else None)
    expected_damage = flights * probability * loss_per_failure if probability is not None else None
    helicopter_annual = (flights * probability * helicopter_share * helicopter_unit
                         if probability is not None else None)
    five_year_total = (known_five_year + horizon * (expected_damage + helicopter_annual)
                       if probability is not None else None)
    successful_bas = flights * (1 - probability) if probability is not None else None
    per_success = (five_year_total / (horizon * successful_bas)
                   if successful_bas is not None and successful_bas > 0 else None)
    row = {
        "case_id": case["id"] if case else "unknown_actual_probabilities",
        "evidence_status": "conditional_synthetic" if case else "known_assumptions_unknown_outcomes",
        "scenario": scenario, "flights_per_year": number(flights, "1"),
        "average_route_km_assumed": number(average_route, "0.0001"),
        "transport_work_tkm_per_year": number(work_tkm, "0.0001"),
        "flight_energy_kwh": None, "flight_electricity_rub_per_year": None,
        "annual_transport_rub": number(annual_transport),
        "infrastructure_capex_rub": number(facility_capex),
        "infrastructure_opex_rub_per_year": number(facility_opex),
        "infrastructure_electricity_rub_per_year_in_opex": number(facility_electricity),
        "infrastructure_tco_5y_rub": number(facility_capex + horizon * facility_opex),
        "software_investment_rub": number(investment),
        "software_support_rub_per_year": number(support),
        "annual_operating_rub": number(annual_operating),
        "five_year_known_cost_excluding_failure_rub": number(known_five_year),
        "known_cost_per_attempted_delivery_rub": number(known_five_year / (horizon * flights)),
        "failed_delivery_probability_assumed": number(probability, "0.000001"),
        "additional_loss_per_failure_rub_assumed": number(loss_per_failure),
        "expected_damage_rub_per_year": number(expected_damage),
        "helicopter_dispatch_fraction_assumed": number(helicopter_share, "0.000001"),
        "helicopter_unit_cost_rub_assumed": number(helicopter_unit),
        "helicopter_rub_per_year": number(helicopter_annual),
        "five_year_total_conditional_rub": number(five_year_total),
        "successful_bas_deliveries_per_year_assumed": number(successful_bas, "0.0001"),
        "cost_per_successful_bas_delivery_rub": number(per_success),
        "difference_vs_S2_5y_rub": None,
        "absolute_difference_vs_S2_5y_rub": None,
        "difference_vs_S2_pct": None,
        "annual_operating_difference_vs_S2_rub": None,
        "annual_operating_difference_vs_S2_pct": None,
        "transport_work_difference_vs_S2_tkm": None,
        "transport_work_difference_vs_S2_pct": None,
        "cost_per_success_difference_vs_S2_rub": None,
        "cost_per_success_difference_vs_S2_pct": None,
        "break_even_prevented_failures_5y_vs_S2": None,
        "break_even_probability_reduction_pp_vs_S2": None,
    }
    return row


def economic_rows(source: dict) -> list[dict]:
    assumptions = source["comparison_assumptions"]
    cases = [None, *assumptions["conditional_cases"]]
    if len({case["id"] for case in cases if case}) != len(cases) - 1:
        raise ValueError("conditional case identifiers must be unique")
    rows = []
    for case in cases:
        if case is not None:
            validate_case(case)
        group = [economic_row(source, scenario, case) for scenario in ("S1", "S2", "S3")]
        reference = group[1]
        for row in group:
            metric = "five_year_total_conditional_rub" if case else "five_year_known_cost_excluding_failure_rub"
            baseline = Decimal(str(reference[metric]))
            difference = Decimal(str(row[metric])) - baseline
            row["difference_vs_S2_5y_rub"] = number(difference)
            row["absolute_difference_vs_S2_5y_rub"] = number(abs(difference))
            row["difference_vs_S2_pct"] = number(difference / baseline * 100, "0.0001")
            for value_field, delta_field, percent_field, precision in (
                ("annual_operating_rub", "annual_operating_difference_vs_S2_rub",
                 "annual_operating_difference_vs_S2_pct", "0.01"),
                ("transport_work_tkm_per_year", "transport_work_difference_vs_S2_tkm",
                 "transport_work_difference_vs_S2_pct", "0.0001"),
                ("cost_per_successful_bas_delivery_rub",
                 "cost_per_success_difference_vs_S2_rub",
                 "cost_per_success_difference_vs_S2_pct", "0.01"),
            ):
                if row[value_field] is None or reference[value_field] is None:
                    continue
                base_value = Decimal(str(reference[value_field]))
                delta_value = Decimal(str(row[value_field])) - base_value
                row[delta_field] = number(delta_value, precision)
                row[percent_field] = (
                    number(delta_value / base_value * 100, "0.0001")
                    if base_value else None)
        if case is not None:
            base = source["economic_assumptions"]["scenarios"][assumptions["economic_anchor_scenario"]]
            avoided_unit = (d(base["loss_per_failure_rub"], "loss") +
                            d(case["helicopter_dispatch_fraction"], "helicopter share") *
                            d(case["helicopter_unit_cost_rub"], "helicopter price"))
            software_extra = (Decimal(str(group[2]["five_year_known_cost_excluding_failure_rub"])) -
                              Decimal(str(group[1]["five_year_known_cost_excluding_failure_rub"])))
            if avoided_unit > 0:
                threshold = (software_extra / avoided_unit).to_integral_value(rounding=ROUND_CEILING)
                group[2]["break_even_prevented_failures_5y_vs_S2"] = int(threshold)
                flights = d(base["flights_per_year"], "flights")
                horizon = d(assumptions["horizon_years"], "horizon")
                group[2]["break_even_probability_reduction_pp_vs_S2"] = number(
                    software_extra / (horizon * flights * avoided_unit) * 100, "0.0001")
        rows.extend(group)
    return rows


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def svg_bar_chart(title: str, items: list[tuple[str, float, str]], path: Path) -> None:
    maximum = max(value for _, value, _ in items)
    width, height = 1080, 115 + len(items) * 56
    bars = []
    for index, (label, value, color) in enumerate(items):
        y = 78 + index * 56
        bar_width = round(610 * value / maximum)
        bars.append(f'<text x="20" y="{y + 22}" font-size="16">{html.escape(label)}</text>')
        bars.append(f'<rect x="300" y="{y}" width="{bar_width}" height="31" rx="4" fill="{color}"/>')
        bars.append(f'<text x="{310 + bar_width}" y="{y + 22}" font-size="15">{value / 1000000:.2f} млн ₽</text>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
           '<rect width="100%" height="100%" fill="#FAFEE8"/>'
           f'<text x="20" y="39" font-size="22" font-weight="bold">{html.escape(title)}</text>'
           '<text x="20" y="59" font-size="13">Условный расчёт; не подтверждённая себестоимость заказчика</text>'
           + "".join(bars) + "</svg>\n")
    path.write_text(svg, encoding="utf-8")


def format_rub(value: object) -> str:
    return "нет данных" if value is None else f"{float(value):,.0f}".replace(",", " ") + " ₽"


def markdown_report(source: dict, experiments: list[dict], economics: list[dict]) -> str:
    baseline = [row for row in economics if row["case_id"] == "unknown_actual_probabilities"]
    equal_risk = [row for row in economics if row["case_id"] == "equal_risk"]
    benefit = [row for row in economics if row["case_id"] == "hypothetical_product_reduction"]
    exp = {(row["experiment"], row["metric"]): row for row in experiments}
    route = exp[("existing_route_94km", "actual_path_horizontal_km")]
    time = exp[("existing_route_94km", "flight_time_s")]
    endpoint = exp[("existing_route_94km", "endpoint_error_m")]
    mae = exp[("paired_scenario_grid", "mean_abs_cross_track_m")]
    context = source["energy_results"]["scenarios"]
    lines = [
        "# Итоговое сравнение трёх экономических сценариев ФиРМа",
        "",
        "S1 — связь сохраняется ценой синтетического обхода; S2 — потеря связи без продукта; "
        "S3 — потеря связи с продуктом. Это **условные экономические названия**, а не три "
        "сопоставимых испытанных рейса. Продукт в сохранённой симуляции представлен лишь "
        "прогнозной добавкой persistence к базовому автопилоту. Обозначения S1–S3 "
        "здесь экономические и не совпадают с кодами S0–S4 в реестре risk_analysis/.",
        "",
        "## 1. Фактически сохранённые результаты программных экспериментов",
        "",
        "| Отдельный эксперимент | Без добавки | С добавкой | Вывод |",
        "| --- | ---: | ---: | --- |",
        "| S1, обход с сохранением LTE | нет парного опыта | нет парного опыта | Длины 109,6/89,3 км только синтетические входы экономики. |",
        f"| Маршрут 94,76 км, горизонтальная длина | {route['without_firma']:.3f} км | {route['with_forecast_addon']:.3f} км | Оба варианта не достигли цели с допуском 10 м. |",
        f"| Та же пара, модельное время | {time['without_firma']:.2f} с | {time['with_forecast_addon']:.2f} с | Разница 0,26 с не равна экономии успешной доставки. |",
        f"| Та же пара, конечная ошибка | {endpoint['without_firma']:.2f} м | {endpoint['with_forecast_addon']:.2f} м | С добавкой хуже на {endpoint['difference_with_minus_without']:.2f} м. |",
        f"| Отдельные 8 пар GNSS-условий, MAE | {mae['without_firma']:.2f} м | {mae['with_forecast_addon']:.2f} м | С добавкой хуже; длина и время здесь неизвестны. |",
        "",
        "Полная таблица показателей и причин отсутствия полей: "
        "[CSV](final_scenario_experiments.csv), [JSON](final_scenario_experiments.json). "
        "Пара 94,76 км и сетка из восьми условий относятся к **разным экспериментам**. "
        "Отдельный модуль риска не подтвердил число успешных доставок или вероятность потери БАС.",
        "",
        "Энергетический модуль **только на синтетических входах** даёт "
        f"{context['without_firma']['total_energy_kwh']:.2f} и "
        f"{context['with_firma']['total_energy_kwh']:.2f} кВт·ч за разные условные "
        "интервалы 70/60 мин. Он не использует эти два рейса, а тариф электроэнергии "
        "для полёта не подтверждён. Поэтому энергия и её стоимость для S1–S3 равны null. "
        "Инфраструктурные 200 000 ₽/год электроэнергии уже включены в OPEX базы и не начисляются повторно.",
        "",
        "## 2. Условные экономические сценарии и чувствительность",
        "",
        "Общие допущения: 500 попыток/год, груз 20 кг, ориентир 8 ₽/(кг·км), "
        "синтетические расстояния 109,6/89,3 км, 60% рейсов с обходом в S1 и "
        "50% переменных затрат. Для всех вариантов выбрана одна условная база заказчика: "
        "CAPEX 1,2 млн ₽, OPEX 2,3 млн ₽/год, TCO 12,7 млн ₽ за пять лет. "
        "Условная транспортная часть — 7,6312 млн ₽/год для S1 и "
        "7,144 млн ₽/год для S2/S3. "
        "Отдельный дополнительный гражданский объект не покупается; его 5 млн ₽ "
        "добавочных расходов из инфраструктурного исследования сюда не включены.",
        "",
        "| Вариант | Транспортная работа, т·км/год | OPEX, ₽/год | CAPEX базы, ₽ | 5 лет без неизвестных потерь, ₽ | Цена попытки, ₽ | Цена успешной доставки |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in baseline:
        lines.append(
            f"| {row['scenario']} | {row['transport_work_tkm_per_year']:.1f} | "
            f"{format_rub(row['annual_operating_rub'])} | "
            f"{format_rub(row['infrastructure_capex_rub'])} | "
            f"{format_rub(row['five_year_known_cost_excluding_failure_rub'])} | "
            f"{format_rub(row['known_cost_per_attempted_delivery_rub'])} | "
            "нет данных: вероятность срыва неизвестна |"
        )
    lines += [
        "",
        "В S3 дополнительно учтены 600 000 ₽ внедрения и 120 000 ₽/год поддержки. "
        "При **равном исходе** S3 дороже S2 на 1 200 000 ₽ за пять лет. "
        "Синтетическое сокращение обхода при S2 и S3 одинаково; оно не доказывает "
        "эффект программы. Реальная полная стоимость, ожидаемый ущерб, вертолётные "
        "расходы и стоимость успешной доставки без вероятностей остаются null.",
        "",
        "| Условный случай | S2: полные расходы за 5 лет | S3: полные расходы за 5 лет | S3 − S2 | Разница |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for case_id in ("equal_risk", "hypothetical_product_reduction",
                    "hypothetical_product_worse", "lower_helicopter_price",
                    "higher_helicopter_price", "no_helicopter_dispatch"):
        s2 = next(row for row in economics if row["case_id"] == case_id and row["scenario"] == "S2")
        s3 = next(row for row in economics if row["case_id"] == case_id and row["scenario"] == "S3")
        lines.append(
            f"| {case_id} | {format_rub(s2['five_year_total_conditional_rub'])} | "
            f"{format_rub(s3['five_year_total_conditional_rub'])} | "
            f"{format_rub(s3['difference_vs_S2_5y_rub'])} | "
            f"{s3['difference_vs_S2_pct']:+.2f}% |"
        )
    threshold = equal_risk[2]
    lines += [
        "",
        "В условном случае equal_risk взяты p=5% для всех трёх вариантов, "
        "вызов вертолёта после 50% срывов по **неподтверждённой** цене 200 000 ₽ "
        "и дополнительные потери 30 000 ₽ за срыв сверх уже учтённых расходов. "
        "Ожидаемый сценарный ущерб составляет 750 000 ₽/год и расходы на "
        "вертолёт 2 500 000 ₽/год на каждый вариант. Условная стоимость одной "
        f"успешной доставки БАС: S2 {format_rub(equal_risk[1]['cost_per_successful_bas_delivery_rub'])}, "
        f"S3 {format_rub(equal_risk[2]['cost_per_successful_bas_delivery_rub'])}. "
        f"При таких допущениях S3 должен предотвратить минимум "
        f"{threshold['break_even_prevented_failures_5y_vs_S2']} срывов за пять лет "
        f"(снижение p на {threshold['break_even_probability_reduction_pp_vs_S2']:.3f} п.п.) "
        "по сравнению с S2. Подтверждённой частоты срывов или такого эффекта нет. "
        "Варианты с изменённой вероятностью — анализ чувствительности, не прогноз.",
        "",
        "Формула ожидаемого ущерба: N × p × дополнительные потери; вертолёт отдельно: "
        "N × p × доля вызовов × цена вызова. Полные 5-летние расходы = CAPEX базы + "
        "CAPEX программы + 5 × (транспорт + OPEX базы + поддержка + ущерб + вертолёт). "
        "Стоимость успешной доставки в CSV/JSON делится на ожидаемые успешные "
        "доставки **самого БАС**; успех вертолёта не предполагается автоматически. "
        "Налогов, дисконтирования, покупки парка и ценности груза в расчёте нет. "
        "Если ориентир 8 ₽/(кг·км) уже включает расходы базы, их совместное "
        "применение завышает итог и требует пересмотра.",
        "",
        "[Условные расчёты CSV](final_scenario_economics.csv), "
        "[JSON с происхождением](final_scenario_economics.json), "
        "[допущения](final_scenario_assumptions.json), "
        "[график известных расходов](final_scenario_known_costs.svg), "
        "[график чувствительности](final_scenario_sensitivity.svg).",
        "",
        "Исходные файлы: [сохранённые симуляции](../data/processed/simulation_comparison/comparison.json), "
        "[запрет экономической подстановки неуспешной пары](../data/processed/simulation_comparison/energy_economics_handoff.json), "
        "[энергетический пример](../energy/results.json), "
        "[анализ риска](../risk_analysis/results.json), "
        "[инфраструктурный TCO](infrastructure_results.json) и "
        "[концепция инфраструктуры](../docs/INFRASTRUCTURE_CONCEPT.md). "
        "SHA-256 каждого входа сохранён в JSON сравнения.",
        "",
        "**Вывод:** опубликованные результаты не подтверждают экономическое или "
        "навигационное преимущество ФиРМа. Нужны сопоставимые успешные рейсы, "
        "энергетический профиль, тарифы, журнал срывов и договорные затраты.",
        "",
    ]
    return "\n".join(lines)


def build(root: Path = ROOT) -> tuple[dict, dict, str]:
    source, hashes = load_inputs(root)
    experiments = experimental_rows(source)
    economics = economic_rows(source)
    energy = source["energy_results"]
    experiment_payload = {
        "status": "saved_software_results_not_three_completed_delivery_arms",
        "source_sha256": hashes, "rows": experiments,
        "energy_context_not_joined_to_flights": {
            "status": energy["case_status"],
            "without_firma_kwh": energy["scenarios"]["without_firma"]["total_energy_kwh"],
            "with_firma_kwh": energy["scenarios"]["with_firma"]["total_energy_kwh"],
            "flight_electricity_tariff_rub_per_kwh": None,
        },
        "risk_context_not_a_probability": {
            "delivery_successes": source["risk_results"]["S1_legacy_LTE_metrics"]["delivery_successes"],
            "critical_outcomes": source["risk_results"]["S1_legacy_LTE_metrics"]["critical_outcomes"],
            "physical_outcome_difference_claim": source["risk_results"]["comparison"]["physical_outcome_difference_claim"],
        },
        "completed_delivery_eligible": source["simulation_handoff"]["eligible_for_completed_delivery_comparison"],
    }
    economic_payload = {
        "status": "synthetic_conditional_not_measured_effect",
        "source_sha256": hashes, "currency": "RUB",
        "rows": economics,
        "economic_baseline_result_not_added_as_extra_benefit":
            source["economic_results"]["scenarios"]["base"],
        "additional_site_tco_not_added_rub":
            source["additional_infrastructure_results"]["result"]["combined_five_year_tco_rub"],
        "definitions": {
            "annual_operating_rub": "transport + common facility OPEX + software support; excludes contingent damage and helicopter",
            "cost_per_successful_bas_delivery_rub": "conditional five-year total / (five years * planned annual BAS deliveries * (1-p))",
            "probability": "synthetic failed-delivery scenario input, never inferred from cross-track or endpoint error",
            "unknown": "JSON null; empty numeric CSV cell",
        },
    }
    return experiment_payload, economic_payload, markdown_report(source, experiments, economics)


def main() -> None:
    experiments, economics, report = build()
    save_json(HERE / "final_scenario_experiments.json", experiments)
    write_csv(HERE / "final_scenario_experiments.csv", EXPERIMENT_CSV_FIELDS, experiments["rows"])
    save_json(HERE / "final_scenario_economics.json", economics)
    write_csv(HERE / "final_scenario_economics.csv", ECONOMIC_CSV_FIELDS, economics["rows"])
    (HERE / "final_scenario_comparison.md").write_text(report, encoding="utf-8")
    baseline = [row for row in economics["rows"]
                if row["case_id"] == "unknown_actual_probabilities"]
    svg_bar_chart("Известные условные расходы за 5 лет без оценки срывов",
                  [(row["scenario"], row["five_year_known_cost_excluding_failure_rub"],
                    "#FF910F" if row["scenario"] == "S3" else "#507064")
                   for row in baseline], HERE / "final_scenario_known_costs.svg")
    sensitivity = [row for row in economics["rows"]
                   if row["case_id"] in {"equal_risk", "hypothetical_product_reduction"}
                   and row["scenario"] in {"S2", "S3"}]
    svg_bar_chart("Условная чувствительность к вероятности срыва",
                  [(row["case_id"] + " / " + row["scenario"],
                    row["five_year_total_conditional_rub"],
                    "#FF910F" if row["scenario"] == "S3" else "#507064")
                   for row in sensitivity], HERE / "final_scenario_sensitivity.svg")


if __name__ == "__main__":
    main()
