# Загрузка и проверка данных

`data_pipeline.py` работает на Python 3.10+ без дополнительных библиотек. Скрипт не устанавливает программы. CSV — обычная таблица: первая строка содержит названия колонок, остальные строки содержат записи. Все файлы записываются в UTF-8. Исходные ответы сервиса остаются в JSON — это текстовый формат, который позволяет сохранить структуру ответа без потерь.

Применён проектный Skill [hack-backend](../.agents/skills/hack-backend/SKILL.md).

## Запуск в PowerShell

В текущей среде Python доступен по следующему пути:

```powershell
$taskPython = 'C:/Users/asus/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
& $taskPython scripts/data_pipeline.py --help
```

На другом компьютере с установленным Python вместо `& $taskPython` можно использовать `py -3` или `python`. Последовательность ниже показывает контракт команд; сама инструкция не означает, что загрузка уже выполнена. Данные и итоговые пути выбирает аналитик. Сетевые запросы требуют доступа к публичным API.

```powershell
& $taskPython scripts/data_pipeline.py fetch-settlements --osm-relation 1399817 --output-dir data/raw/osm
& $taskPython scripts/data_pipeline.py normalize-settlements --input-dir data/raw/osm --output data/processed/settlements.csv
& $taskPython scripts/data_pipeline.py validate --kind settlements --input data/processed/settlements.csv
& $taskPython scripts/data_pipeline.py fetch-weather --points data/processed/weather_points.csv --output-dir data/raw/weather
& $taskPython scripts/data_pipeline.py normalize-weather --input-dir data/raw/weather --output data/processed/weather.csv
& $taskPython scripts/data_pipeline.py validate --kind weather --input data/processed/weather.csv
& $taskPython scripts/data_pipeline.py generate-requests --settlements data/processed/settlements.csv --output data/synthetic/synthetic_requests.csv --seed 42 --count 500
& $taskPython scripts/data_pipeline.py validate --kind requests --input data/synthetic/synthetic_requests.csv --settlements data/processed/settlements.csv
```

`--osm-relation` выбирает область OpenStreetMap по её идентификатору. Вместо него можно передать `--bbox "60.5,124.5,62.1,130.4"` — прямоугольник в порядке юг, запад, север, восток. Прямоугольник может захватить соседние территории. Числа в примере bbox обозначают только формат, границы нужно подтвердить отдельно. Overpass использует производную область relation; она может отсутствовать или отставать от правок OSM. Учитываются именованные `city`, `town`, `village`, `hamlet`. Полнота OSM не гарантируется.

Перед загрузкой погоды нужно явно перечислить точки в CSV с **точным** порядком колонок:

```csv
point_id,name,latitude,longitude
```

Координаты должен подтвердить аналитик по источнику. `point_id` — уникальный идентификатор из латинских букв, цифр, `_` и `-`. Автоматического выбора региона или замены координат нет. Запрос отправляется отдельно для каждой строки таблицы.

## Контракты таблиц

| Таблица | Колонки в точном порядке |
| --- | --- |
| Погода | `point_id,time_local,timezone,temperature_2m_c,precipitation_mm,snowfall_cm,snow_depth_m,wind_speed_10m_ms,wind_gusts_10m_ms,relative_humidity_2m_pct,surface_pressure_hpa,model,source_id` |
| Населённые пункты | `settlement_id,name,latitude,longitude,place,population,coordinate_method,source_url,source_id` |
| Синтетические заявки | `request_id,origin_id,destination_id,ready_at,due_at,mass_kg,priority,scenario,seed` |

Погода загружается с `models=era5`, за 1 января — 31 декабря 2025 года, `timezone=Asia/Yakutsk`, ветер в м/с, температура в °C, осадки в мм. Каждый пункт должен иметь 8760 строк, одна строка на местный час. `time_local` содержит время без смещения, его пояс указан в отдельной колонке `timezone`. Якутск в 2025 году имеет постоянное смещение UTC+09:00. Снежный покров — метры, снегопад — сантиметры, влажность — проценты, давление у поверхности — гПа. Ответ API проверяется по единицам до преобразования. Погода — реанализ на сетке; координаты выбранной ячейки из ответа остаются в raw JSON и могут отличаться от запрошенных. Это не показания местной станции и не прогноз будущего полёта.

`settlement_id` имеет вид `osm_node_123`, `osm_way_123` или `osm_relation_123`. Для узлов используются их координаты; для площадных объектов `coordinate_method=bbox_center` означает центр ограничивающего прямоугольника, а не точную посадочную площадку. `population` может быть пустым: отсутствующие или нечисловые теги не заменяются догадками. Возраст тега численности не проверяется. Один населённый пункт иногда представлен несколькими OSM-объектами: проверка уникальности ID не устраняет такие смысловые дубли, их должен разобрать аналитик.

Проверка также принимает `coordinate_method=nominatim_centroid` для CSV, подготовленного аналитиком по сохранённому ответу OSM Nominatim. Это координаты геокодера, не центр bbox. Основной `data_pipeline.py` сам Nominatim не загружает; отдельный путь описан ниже.

Для воспроизводимого пути Nominatim предусмотрен отдельный `nominatim_pipeline.py`. Он запускается явно, без автоматического переключения после ошибки Overpass. Команды `fetch` выполняйте **последовательно**: скрипт ждёт 1.1 секунды перед запросом, но не координирует параллельные процессы. Не повторяйте загрузку уже сохранённых ответов; скрипт запрещает их перезапись. Передавайте только общедоступные названия мест, без персональных адресов.

```powershell
& $taskPython -B scripts/nominatim_pipeline.py fetch --query 'Khangalassky District, Russia' --polygon --output data/raw/geography/nominatim_district.json
& $taskPython -B scripts/nominatim_pipeline.py fetch --query 'Pokrovsk, Sakha, Russia' --output data/raw/geography/nominatim_pokrovsk.json
& $taskPython -B scripts/nominatim_pipeline.py fetch --query 'Mokhsogollokh, Russia' --output data/raw/geography/nominatim_mokhsogollokh.json
& $taskPython -B scripts/nominatim_pipeline.py fetch --query 'Bulgunnyakhtakh, Russia' --output data/raw/geography/nominatim_bulgunnyakhtakh.json
& $taskPython -B scripts/nominatim_pipeline.py fetch --query 'Tit-Ary, Khangalassky District, Russia' --output data/raw/geography/nominatim_tit_ary.json
& $taskPython -B scripts/nominatim_pipeline.py normalize --input-dir data/raw/geography --point-ids pokrovsk,mokhsogollokh,bulgunnyakhtakh,tit_ary --output-settlements data/processed/settlements_reproduced.csv --output-points data/processed/weather_points_reproduced.csv --output-report data/processed/geography_reproduced.json
```

Нормализация проверяет SHA-256 и длину исходных файлов по каждому `.provenance.json`, требует ровно одно совпадение по каждой именованной точке, совпадение `address.county` с названием района и попадание координат в сохранённую границу района. Поддержаны Polygon/MultiPolygon с исключением внутренних отверстий; для границ через меридиан ±180° проверка отказывает. Полученные таблицы сохраняют порядок `--point-ids` и точность координат исходных строк. Четыре выбранных пункта — небольшой набор опорных точек, а не полный перечень населённых пунктов улуса. Для ручных ранее сохранённых ответов поддержан формат provenance с `url`, `http_status=200`, `sha256`, `bytes`; новые загрузки также записывают явный статус и атрибуцию.

### Повторение готового набора без сети

Выполните из корня проекта. Новый временный каталог сохраняет существующие данные; четыре сравнения SHA-256 проверяют побайтовую повторяемость. Этот сценарий фактически выполнен оркестратором 4 декабря 2026 года, все четыре сравнения дали `True`.

```powershell
$replicaDir = Join-Path $env:TEMP ('yakutia-repro-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $replicaDir | Out-Null
& $taskPython -B scripts/nominatim_pipeline.py normalize --input-dir data/raw/geography --point-ids pokrovsk,mokhsogollokh,bulgunnyakhtakh,tit_ary --output-settlements (Join-Path $replicaDir 'settlements.csv') --output-points (Join-Path $replicaDir 'weather_points.csv') --output-report (Join-Path $replicaDir 'geography.json')
& $taskPython -B scripts/data_pipeline.py normalize-weather --input-dir data/raw/weather --output (Join-Path $replicaDir 'weather.csv')
& $taskPython -B scripts/data_pipeline.py generate-requests --settlements (Join-Path $replicaDir 'settlements.csv') --output (Join-Path $replicaDir 'requests.csv') --seed 42 --count 500
foreach ($name in @('settlements.csv','weather_points.csv','weather.csv','requests.csv')) {
    $canonical = if ($name -eq 'requests.csv') { Join-Path 'data/synthetic' $name } else { Join-Path 'data/processed' $name }
    (Get-FileHash -Algorithm SHA256 $canonical).Hash -eq (Get-FileHash -Algorithm SHA256 (Join-Path $replicaDir $name)).Hash
}
```

## Происхождение и ошибки

У каждой загрузки создаётся новый каталог с исходными JSON и `manifest.json`. Manifest содержит URL запроса (или Overpass-запрос), дату получения UTC, лицензию, SHA-256 каждого ответа и статус. SHA-256 — контрольная сумма: изменение исходного файла обнаруживается при нормализации. Колонка `source_id` содержит эту сумму и связывает строку CSV с raw JSON. Manifest и исходные файлы следует хранить вместе с CSV. Дата получения и статус обновлений живого сервиса могут различаться между загрузками; повторяемость преобразований обеспечивается сохранёнными исходными ответами.

`source_id` в этих CSV — SHA-256 конкретного raw JSON. Это отдельное пространство идентификаторов от справочника `data/sources.csv`, где R/D-идентификаторы обозначают записи реестра источников. Для перехода к реестру аналитик сопоставляет `source_id` с полем `sha256` соответствующего raw-артефакта в manifest/provenance, а затем с путём артефакта и записью источника; напрямую соединять эти таблицы по одноимённому полю нельзя.

Скрипт не перезаписывает существующие файлы и каталоги загрузки. Для повторного запуска выберите новый путь. Сбой сети, HTTP, неполный ответ Overpass или неверная схема дают ненулевой код завершения и сообщение `ERROR`. В каталоге загрузки остаётся manifest со статусом `failed`, нормализовать такую загрузку нельзя. Скрипт не подменяет сетевые ошибки синтетическими погодными данными. Автоматического переключения сервиса и повторных запросов нет. При HTTP-ошибке тело ответа не сохраняется; код ошибки сохраняется в manifest.

`normalize-weather` сохраняет пропущенные значения API пустыми, без заполнения средним. Команда `validate` выдаёт JSON-отчёт с количеством строк, пустыми значениями, дубликатами ключей, единицами и ошибками. Пропущенная численность допустима. Для модели ERA5 также допустимо пустое **только** поле `snow_depth_m`: оно недоступно для ERA5 согласно таблице возможностей Open-Meteo. Проверка сохраняет количество пропусков и выдаёт предупреждение `unavailable_for_era5`; значения не подставляются, модель не меняется. Фактическая полнота остальных полей от этого не улучшается. Пропуски остальных обязательных полей, неверные единицы, нечисловые или бесконечные числа, неверный год и дубликаты ключей делают проверку неуспешной. Заголовки колонок задают единицы CSV, но произвольный сторонний CSV с неправильно подписанными числами нельзя удостоверить без исходного ответа. Числовые проверки — базовые проверки физического смысла, а не авиационные пороги. Для заявок `--settlements` дополнительно проверяет, что пункты отправления и назначения существуют.

## Синтетические заявки

Это демонстрационные отправления, не реальные медицинские данные, не измеренный спрос и не доказательство экономической эффективности. Каждая строка имеет `request_id=synthetic_...` и `scenario=synthetic_medical_or_marketplace`. Персональных данных нет.

При неизменном наборе идентификаторов пунктов, `--seed`, `--count` и версии Python результат одинаков, даже если исходные пункты переставить местами. Идентификаторы сортируются перед генерацией. Алгоритм использует `random.Random(seed)`: случайно выбирает два разных пункта, час готовности в 2025 году, срок через 6, 12 или 24 часа, массу от 0.1 до 5.0 кг с шагом 0.1 кг и приоритет `normal`/`high`. Все эти распределения — допущения сценария, не статистика региона. Время заявок содержит явное смещение `+09:00`. Выбор последних часов года ограничен так, чтобы срок также оставался в 2025 году.

## Проверки и источники

Офлайн-тесты создают только временные файлы и подменяют сеть тестовыми ответами. Они проверяют преобразования и отказ при ошибках, но не доступность внешних сервисов:

```powershell
& $taskPython -m unittest discover -s scripts -p 'test_*.py' -v
```

- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api): поддерживаемые переменные и модель ERA5.
- [Условия Open-Meteo](https://open-meteo.com/en/terms): данные CC BY 4.0 с атрибуцией; бесплатный API предназначен для некоммерческого использования и имеет ограничения частоты.
- [OpenStreetMap copyright](https://www.openstreetmap.org/copyright): данные ODbL, обязательна атрибуция © OpenStreetMap contributors.
- [Overpass API](https://wiki.openstreetmap.org/wiki/Overpass_API): публичный сервис имеет собственные лимиты и может быть перегружен.

Условия проверены исследователем проекта 4 декабря 2026 года. Для коммерческого продукта нужно отдельно проверить применимость тарифов и лицензий.
