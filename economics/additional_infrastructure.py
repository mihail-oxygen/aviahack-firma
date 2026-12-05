"""Illustrative incremental infrastructure economics; no flight planning."""

from __future__ import annotations

import csv
import html
import json
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

HERE = Path(__file__).resolve().parent
ADDED_CAPEX = ("equipment_rub", "site_preparation_rub", "grid_connection_rub")
ADDED_OPEX = ("annual_lease_rub", "annual_electricity_rub", "annual_maintenance_rub", "annual_allocated_personnel_rub")


def nonnegative(value: object, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise ValueError(f"{name} must be a non-negative number")
    try:
        result = Decimal(str(value))
    except Exception as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not result.is_finite() or result < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return result


def calculate(data: dict, equipment_factor: object = 1, maintenance_factor: object = 1) -> dict:
    if data.get("status") != "synthetic_research_scenario_not_a_quote":
        raise ValueError("The research status must explicitly mark synthetic assumptions")
    years = nonnegative(data["horizon_years"], "horizon_years")
    if years <= 0 or years != int(years):
        raise ValueError("horizon_years must be a positive integer")
    base = data["base_customer_site"]
    added = data["additional_civilian_site"]
    fields = {name: nonnegative(added[name], name) for name in ADDED_CAPEX + ADDED_OPEX}
    base_capex = nonnegative(base["capex_rub"], "base capex")
    base_opex = nonnegative(base["annual_opex_rub"], "base opex")
    equipment_factor = nonnegative(equipment_factor, "equipment_factor")
    maintenance_factor = nonnegative(maintenance_factor, "maintenance_factor")
    availability = nonnegative(added["availability_fraction"], "availability_fraction")
    if availability > 1:
        raise ValueError("availability_fraction cannot exceed 1")
    planned = nonnegative(added["planned_incremental_critical_successes_per_year"], "planned successes")
    if planned != int(planned):
        raise ValueError("planned successes must be an integer")
    unit_value = nonnegative(added["net_value_per_incremental_success_rub"], "net value")

    added_capex = fields["equipment_rub"] * equipment_factor + sum(
        (fields[name] for name in ADDED_CAPEX if name != "equipment_rub"), Decimal(0)
    )
    added_opex = fields["annual_maintenance_rub"] * maintenance_factor + sum(
        (fields[name] for name in ADDED_OPEX if name != "annual_maintenance_rub"), Decimal(0)
    )
    added_tco = added_capex + years * added_opex
    base_tco = base_capex + years * base_opex
    expected_successes = years * planned * availability
    full_successes = years * planned
    lost_opportunity_rub = (full_successes - expected_successes) * unit_value
    benefit = expected_successes * unit_value
    actual_threshold = None if unit_value == 0 else int((added_tco / unit_value).to_integral_value(rounding=ROUND_CEILING))
    planned_threshold = None if actual_threshold is None or availability == 0 else int(
        (Decimal(actual_threshold) / (years * availability)).to_integral_value(rounding=ROUND_CEILING)
    )
    return {
        "status": "synthetic_not_operational_result",
        "base_capex_rub": float(base_capex), "base_annual_opex_rub": float(base_opex),
        "base_five_year_tco_rub": float(base_tco),
        "combined_capex_rub": float(base_capex + added_capex),
        "combined_annual_opex_rub": float(base_opex + added_opex),
        "combined_five_year_tco_rub": float(base_tco + added_tco),
        "added_capex_rub": float(added_capex), "added_annual_opex_rub": float(added_opex),
        "added_five_year_cost_rub": float(added_tco),
        "availability_fraction": float(availability),
        "planned_incremental_successes_per_year": int(planned),
        "expected_incremental_successes_five_years": float(expected_successes),
        "break_even_actual_incremental_successes_five_years": actual_threshold,
        "break_even_planned_incremental_successes_per_year_at_availability": planned_threshold,
        "modeled_incremental_value_five_years_rub": float(benefit),
        "modeled_net_incremental_effect_five_years_rub": float(benefit - added_tco),
        "modeled_lost_opportunity_from_unavailability_five_years_rub": float(lost_opportunity_rub),
    }


def sensitivity(data: dict) -> list[dict]:
    factors = data["sensitivity_multipliers"]
    if not factors:
        raise ValueError("sensitivity_multipliers cannot be empty")
    return [dict(equipment_factor=float(nonnegative(e, "equipment factor")),
                 maintenance_factor=float(nonnegative(m, "maintenance factor")),
                 **{key: calculate(data, e, m)[key] for key in (
                     "added_five_year_cost_rub", "break_even_actual_incremental_successes_five_years",
                     "modeled_net_incremental_effect_five_years_rub")})
            for e in factors for m in factors]


def cost_chart(result: dict) -> str:
    values = [("Только база заказчика", result["base_five_year_tco_rub"]),
              ("База + гражданский объект", result["combined_five_year_tco_rub"])]
    maximum = max(value for _, value in values)
    bars = "".join(
        f'<text x="20" y="{92+i*95}" font-size="17">{html.escape(name)}</text>'
        f'<rect x="20" y="{104+i*95}" width="{390*value/maximum:.1f}" height="28" fill="#FF910F"/>'
        f'<text x="{30+390*value/maximum:.1f}" y="{126+i*95}" font-size="16">{value/1e6:.1f} млн руб.</text>'
        for i, (name, value) in enumerate(values)
    )
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="700" height="320" viewBox="0 0 700 320">'
            '<rect width="100%" height="100%" fill="#FAFEE8"/><g fill="#273333" font-family="Arial,sans-serif">'
            '<text x="20" y="35" font-size="21">5 лет: инфраструктура, условный расчёт</text>' + bars +
            '<text x="20" y="295" font-size="13">Синтетические расходы; выгода от доставок не входит в TCO</text></g></svg>')


def sensitivity_chart(rows: list[dict]) -> str:
    cells = []
    for index, row in enumerate(rows):
        x = 170 + (index // 3) * 160
        y = 85 + (index % 3) * 62
        amount = row["added_five_year_cost_rub"] / 1e6
        cells.append(f'<rect x="{x}" y="{y}" width="150" height="54" fill="#FF910F" opacity="{0.35+0.65*amount/9:.2f}"/>'
                     f'<text x="{x+15}" y="{y+34}" font-size="17">{amount:.2f} млн</text>')
    labels = ''.join(f'<text x="{170+i*160}" y="70" font-size="14">Оборуд. ×{factor:g}</text>'
                     for i, factor in enumerate((0.5, 1, 1.5)))
    sides = ''.join(f'<text x="8" y="{118+i*62}" font-size="14">ТО ×{factor:g}</text>'
                    for i, factor in enumerate((0.5, 1, 1.5)))
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="680" height="330" viewBox="0 0 680 330">'
            '<rect width="100%" height="100%" fill="#FAFEE8"/><g fill="#273333" font-family="Arial,sans-serif">'
            '<text x="15" y="30" font-size="20">Добавочные затраты за 5 лет: чувствительность</text>'
            + labels + sides + ''.join(cells) + '<text x="15" y="310" font-size="13">Только условные множители стоимости оборудования и ТО</text></g></svg>')


def voronoi_diagram() -> str:
    """Diagram coordinates are arbitrary pixels, never geographic coordinates."""
    points = ((90, 90, "База заказчика"), (340, 80, "Доп. объект"))
    colors = ("#E3EACB", "#FCE4B6")
    tiles = []
    for x in range(0, 500, 10):
        for y in range(0, 320, 10):
            nearest = min(range(2), key=lambda i: (x+5-points[i][0])**2 + (y+5-points[i][1])**2)
            tiles.append(f'<rect x="{x}" y="{y}" width="10" height="10" fill="{colors[nearest]}"/>')
    markers = ''.join(f'<circle cx="{x}" cy="{y}" r="7" fill="#FF910F"/>'
                      f'<text x="{x+10}" y="{y-8}" font-size="13">{label}</text>'
                      for x, y, label in points)
    markers += '<circle cx="220" cy="260" r="7" fill="#273333"/><text x="230" y="250" font-size="13">Условный получатель</text>'
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="680" height="390" viewBox="0 0 680 390">'
            '<rect width="100%" height="100%" fill="#FAFEE8"/><g transform="translate(10 35)">'
            + ''.join(tiles) + markers + '</g><g fill="#273333" font-family="Arial,sans-serif">'
            '<text x="10" y="25" font-size="19">Абстрактный принцип ближайшего узла (Вороной)</text>'
            '<text x="10" y="378" font-size="13">Условные координаты на схеме; не карта достижимости или полётов</text></g></svg>')


def interactive_html(data: dict) -> str:
    initial = data["additional_civilian_site"]
    values = {**data["base_customer_site"], **initial, "horizon_years": data["horizon_years"]}
    config = json.dumps(values, ensure_ascii=False).replace("<", "\\u003c")
    return """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ФиРМа — сравнение инфраструктуры</title><style>
body{font:16px system-ui,sans-serif;background:#FAFEE8;color:#273333;max-width:920px;margin:2rem auto;padding:0 1rem}
label{display:block;margin:.7rem 0}input{width:12rem;padding:.3rem;margin-left:.5rem}section{background:white;padding:1rem 1.5rem;margin:1rem 0;border-radius:12px}
strong{color:#b75f00}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:1rem}output{font-weight:bold}
</style><h1>ФиРМа: дополнительный инфраструктурный объект</h1>
<p><strong>Условная экономическая модель.</strong> Доступ к площадке, зарядка и мощность не подтверждены. Показатель выгоды — допущение о дополнительной успешной критической доставке по сравнению с одной базой.</p>
<div class="grid"><section><h2>База заказчика</h2><div id="base"></div></section><section><h2>Дополнительный объект</h2><div id="added"></div></section></div>
<section><h2>Сравнение за пять лет</h2><div id="results" aria-live="polite"></div></section>
<p>Недоступность означает упущенную сценарную возможность, а не доказанный срыв или аварийный исход. Схема Вороного в отдельном SVG не содержит реальных координат.</p>
<script>
const defaults=__CONFIG__;
const fields=[['capex_rub','CAPEX базы, руб.','base'],['annual_opex_rub','OPEX базы, руб./год','base'],
['equipment_rub','Оборудование, руб.','added'],['site_preparation_rub','Подготовка, руб.','added'],
['grid_connection_rub','Подключение, руб.','added'],['annual_lease_rub','Аренда, руб./год','added'],
['annual_electricity_rub','Электроэнергия, руб./год','added'],['annual_maintenance_rub','ТО, руб./год','added'],
['annual_allocated_personnel_rub','Персонал, руб./год','added'],
['availability_fraction','Доступность, 0–1','added'],
['planned_incremental_critical_successes_per_year','Доп. успешные критические доставки/год','added'],
['net_value_per_incremental_success_rub','Чистая ценность одной доп. доставки, руб.','added']];
for(const [key,label,group] of fields){const wrap=document.createElement('label');wrap.textContent=label;
const input=document.createElement('input');input.type='number';input.min='0';input.step=key==='availability_fraction'?'0.01':'1';input.value=defaults[key];input.id=key;input.addEventListener('input',update);wrap.append(input);document.getElementById(group).append(wrap)}
const money=n=>new Intl.NumberFormat('ru-RU',{maximumFractionDigits:0}).format(n)+' ₽';
function update(){const v={};for(const [key] of fields){const input=document.getElementById(key);v[key]=input.value===''?NaN:Number(input.value)}
const out=document.getElementById('results');if(Object.values(v).some(x=>!Number.isFinite(x)||x<0)||v.availability_fraction>1||!Number.isInteger(v.planned_incremental_critical_successes_per_year)){
out.textContent='Проверьте значения: расходы неотрицательны, доступность от 0 до 1, число доставок целое.';return}
const cap=v.equipment_rub+v.site_preparation_rub+v.grid_connection_rub;
const annual=v.annual_lease_rub+v.annual_electricity_rub+v.annual_maintenance_rub+v.annual_allocated_personnel_rub;
const extra=cap+5*annual,base=v.capex_rub+5*v.annual_opex_rub;
const successes=5*v.planned_incremental_critical_successes_per_year*v.availability_fraction;
const actual=v.net_value_per_incremental_success_rub>0?Math.ceil(extra/v.net_value_per_incremental_success_rub):null;
const needed=actual!==null&&v.availability_fraction>0?Math.ceil(actual/(5*v.availability_fraction)):null;
const lost=5*v.planned_incremental_critical_successes_per_year*(1-v.availability_fraction)*v.net_value_per_incremental_success_rub;
out.innerHTML='<p>Только база: CAPEX '+money(v.capex_rub)+', OPEX/год '+money(v.annual_opex_rub)+', TCO '+money(base)+'</p>'+
'<p>База + объект: CAPEX '+money(v.capex_rub+cap)+', OPEX/год '+money(v.annual_opex_rub+annual)+', TCO '+money(base+extra)+'</p>'+
'<p>Дополнительные инфраструктурные расходы: '+money(extra)+'</p>'+
'<p>Порог: '+(actual===null?'не определён':actual+' фактически успешных критических доставок за 5 лет')+
'; запланировать не менее '+(needed===null?'не определено':needed+'/год при заданной доступности')+'</p>'+
'<p>Ожидаемые дополнительные успехи: '+successes.toFixed(1)+' за 5 лет; условный чистый эффект: '+money(successes*v.net_value_per_incremental_success_rub-extra)+'</p>'+
'<p>Упущенная сценарная возможность из-за недоступности: '+money(lost)+'</p>'}
update();
</script></html>""".replace("__CONFIG__", config)


def main() -> None:
    data = json.loads((HERE / "additional_infrastructure_assumptions.json").read_text(encoding="utf-8"))
    result = calculate(data)
    grid = sensitivity(data)
    report = {"assumption_status": data["status"], "result": result, "sensitivity": grid,
              "limitations": data["unconfirmed"]}
    (HERE / "additional_infrastructure_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (HERE / "additional_infrastructure_results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("scenario", "capex_rub", "annual_opex_rub", "five_year_tco_rub"))
        writer.writeheader()
        writer.writerow({"scenario": "customer_base", "capex_rub": result["base_capex_rub"],
                         "annual_opex_rub": result["base_annual_opex_rub"], "five_year_tco_rub": result["base_five_year_tco_rub"]})
        writer.writerow({"scenario": "customer_base_plus_civilian_site", "capex_rub": result["combined_capex_rub"],
                         "annual_opex_rub": result["combined_annual_opex_rub"], "five_year_tco_rub": result["combined_five_year_tco_rub"]})
    with (HERE / "additional_infrastructure_sensitivity.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=grid[0].keys())
        writer.writeheader()
        writer.writerows(grid)
    (HERE / "additional_infrastructure_cost.svg").write_text(cost_chart(result) + "\n", encoding="utf-8")
    (HERE / "additional_infrastructure_sensitivity.svg").write_text(sensitivity_chart(grid) + "\n", encoding="utf-8")
    (HERE / "additional_infrastructure_voronoi.svg").write_text(voronoi_diagram() + "\n", encoding="utf-8")
    (HERE / "additional_infrastructure_interactive.html").write_text(interactive_html(data) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
