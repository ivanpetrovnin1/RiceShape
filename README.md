# RiceShape

Пользователь вводит площадь и длины осей контура зерна. RiceShape предварительно определяет сорт Cammeo или Osmancik и возвращает версию модели и ID запроса. Для окончательной сортировки нужна ручная проверка. Выбрал я вариант В.

[Паспорт выпуска и разбор ошибок](project_passport.md) · [Результаты по примерам](artifacts/report.json) · [Airflow](artifacts/airflow.json) · [MLflow](artifacts/runs.json) · [Проверка отката](artifacts/smoke.json)

## Запуск после клонирования

Команды рассчитаны на PowerShell, Git, Docker Desktop с Linux-контейнерами и Docker Compose v2. Ориентир для полного стенда - 8 ГБ ОЗУ, а также Python 3.12. Данные уже в Git.

```powershell
git clone https://github.com/ivanpetrovnin1/RiceShape.git
Set-Location RiceShape
$env:GIT_COMMIT = git rev-parse HEAD
if (git status --porcelain) { $env:GIT_COMMIT += "-dirty" }
$env:MODEL_VERSION = "v2"
docker compose up -d --build
docker compose ps -a
python -m rice_shape.check --smoke v2
```

Первая сборка и четыре запуска DAG занимают несколько минут. В каждом новом окне PowerShell повторите установку GIT_COMMIT из корня проекта перед командами Compose. Метка dirty означает незакоммиченные правки и не идентифицирует их содержимое. Настройки приведены в [.env.example](.env.example) - достаточно значений по умолчанию.

| Где проверить | Ожидаемый результат |
|---|---|
| [Airflow](http://127.0.0.1:8085) · логин и пароль airflow | DAG rice_shape в Grid. Успех v1, блокировка baseline, два успеха v2 |
| [MLflow](http://127.0.0.1:5050) | Experiments -> RiceShape -> параметры, метрики, report.json и модель. Models -> RiceShape -> связанный Run ID |
| [FastAPI](http://127.0.0.1:8000/docs) | После завершения model-init с кодом 0 доступен POST /predict |

Compose публикует MLflow на **5050**. Порт 5000 внутри сети контейнеров используется по адресу http://mlflow-service:5000. Отдельная локальная база Python описана ниже. Скриншоты [экспериментов](artifacts/mlflow_runs.png) и [реестра](artifacts/mlflow_registry.png) иллюстрируют интерфейс предыдущих запусков. Для сверки выпуска используйте идентификаторы из паспорта.

## Как устроен выпуск

[Данные UCI](https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik) сохранены в [rice.arff](data/rice.arff). [DAG](dags/rice_shape_dag.py) запускает [pipeline](rice_shape/pipeline.py) в отдельных процессах с общим идентификатором сборки.

| Шаг | Что происходит | Результат |
|---|---|---|
| prepare | Исключает из 3 810 строк 16 зёрен по ID из eval, считая с 1 после @DATA | prepared.json с 3 794 обучающими строками и проверками |
| evaluate | Обучает StandardScaler и LogisticRegression, проверяет прогнозы, записывает MLflow run | model.joblib и report.json с метриками, версиями и SHA-256 |
| validate | Требует Accuracy ≥ 0,8125 и отклонения 4/4 ошибочных входов | При нарушении порога ненулевой код и блокировка publish |
| publish | Повторяет проверку, сверяет хеш, регистрирует модель при включённом MLflow | Файл модели под именем SHA-256 и report.json в releases/имя_версии |

[Eval v1](eval/v1.jsonl) содержит 12 обычных и 4 пограничных примера (major от 182 до 190), по 8 зёрен каждого сорта. За точное совпадение даётся 1 балл. Четыре невалидных случая требуют 422 и не входят в Accuracy. Допустимы три ошибки из 16 при ручной перепроверке. [Конфигурация](configs/config.json) задаёт порог, признаки и seed 83.

| Версия | Признаки | Верно | Accuracy | Допуск |
|---|---|---:|---:|---|
| baseline | minor | 10/16 | 62,5% | нет |
| v1 | major | 14/16 | 87,5% | да |
| v2 | area, major, minor | 14/16 | 87,5% | да |

У v1 и v2 одинаковые ошибки. Малый специально подобранный набор проверяет регрессии, но не позволяет оценить качество на всей продукции. Поддерживаются только два сорта и масштаб измерений исходной выборки. Изображения сервис не принимает.

В Compose результаты лежат в `runtime/airflow/dag<номер>/<модель>`, выпуски в `runtime/airflow/releases`, статусы в `runtime/airflow/demo.json`. Повторный запуск стенда для того же коммита использует существующие демозапуски. Для нового эксперимента выберите Trigger DAG -> model -> v2. Для нового коммита обновите GIT_COMMIT и повторите сборку. Номера Registry и ID новых запусков отличаются от архивных. API читает выбранный выпуск при старте и проверяет его хеш. После нового publish той же версии выполните `docker compose restart api`.

## Проверка API

```powershell
$api = "http://127.0.0.1:8000"
Invoke-RestMethod "$api/health"
Invoke-RestMethod "$api/version"
$body = '{"area":15600,"major":205,"minor":99}'
Invoke-RestMethod "$api/predict" -Method Post -ContentType "application/json" -Body $body
```

GET /health возвращает `{"status":"ok"}`. GET /version возвращает version и sha256. Пример ответа POST /predict с новым request_id при каждом вызове (также в X-Request-ID):

```json
{"result":"Cammeo","version":"v2","request_id":"52275cd4cff94412a9810eeca986b4a0"}
```

Площадь area - целое число от 1 до 50 000 пикселей^2, оси в пикселях удовлетворяют 0 < minor ≤ major ≤ 400. [Схема](rice_shape/model.py) запрещает лишние поля, строки вместо чисел и бесконечности. Пустой запрос и нарушения схемы дают 422 без вызова модели, тело свыше 1024 байт даёт 413. Для POST с потоковой передачей без Content-Length предусмотрен 411.

## Локальный запуск без Docker

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m rice_shape.pipeline v2 --offline
& $py -m rice_shape.pipeline v1 --offline
& $py -m pytest -q tests/
& $py -m rice_shape.pipeline baseline --offline
$LASTEXITCODE
```

Для baseline ожидается `Quality gate failed` и код 1. В режиме --offline пропускаются MLflow и Registry. Результаты сохраняются в runtime, отдельно от стенда Airflow. Для локальной записи экспериментов уберите --offline. Из чистой копии без заданного GIT_COMMIT Python самостоятельно определяет коммит.

```powershell
& $py -m rice_shape.pipeline v1
& $py -m rice_shape.pipeline v2
& $py -m rice_shape.pipeline baseline
& $py -m mlflow ui --backend-store-uri sqlite:///runtime/mlflow.db --port 5000
```

Откройте [локальный MLflow](http://127.0.0.1:5000). Для запуска API освободите порт 8000, остановив Compose, если он работает. В том же терминале после Ctrl+C выполните следующие команды.

```powershell
$env:MODEL_VERSION = "v2"
& $py -m uvicorn rice_shape.api:app --host 127.0.0.1 --port 8000
```

[GitHub Actions](https://github.com/ivanpetrovnin1/RiceShape/actions) запускает [workflow](.github/workflows/ci.yml) при push и pull request. В задании check проверьте шаги установки, v2 --offline и pytest. Для воспроизведения CI локально достаточно установки зависимостей, v2 --offline и pytest. Без выпуска модели импорт API в тестах не пройдёт.

## Мониторинг

```powershell
Get-Content runtime/logs/requests.jsonl -Tail 5
python -m rice_shape.check --log runtime/logs/requests.jsonl
python -m rice_shape.check --log artifacts/requests.jsonl
```

Первая сводка относится к текущему Compose, вторая к контрольному выпуску. При локальном запуске путь по умолчанию - runtime/requests.jsonl. P95 вычисляется по ближайшему рангу для всех запросов, среднее inference только для вызовов модели. Условия расследования и правила сбора меток описаны в [паспорте](project_passport.md). Доступ к сервисам ограничен localhost.

<a id="rollback"></a>
## Откат и возврат

Если v2 деградировала, проверьте v1 на той же размеченной партии. При успешной проверке переключите только API. Команда smoke проверяет доступность, версию, идентификаторы, хеш выпуска Compose и все 20 случаев. При ошибке можно проверить логи.

```powershell
$env:MODEL_VERSION = "v1"
docker compose up -d --no-deps api
python -m rice_shape.check --smoke v1
```

После исправления и повторной проверки v2 верните основной выпуск.

```powershell
$env:MODEL_VERSION = "v2"
docker compose up -d --no-deps api
python -m rice_shape.check --smoke v2
```

## Диагностика

| Симптом | Действие |
|---|---|
| Docker Engine недоступен | Запустить Docker Desktop и проверить docker info |
| Compose требует GIT_COMMIT | В текущей консоли повторить установку переменной из раздела запуска |
| API недоступен | Проверить `docker compose ps -a` и `docker compose logs --tail 80 model-init airflow-scheduler api` |
| Красный validate | Для baseline это ожидаемо. Для v2 проверить accuracy, rejected и версии данных в report.json |
| Ошибка хеша или нет report.json | Проверить MODEL_VERSION и успешный publish. Повторить DAG и пересоздать API |
| Порт занят | Остановить другой локальный экземпляр приложения или стенда |

Остановка докера - `docker compose down`. 
