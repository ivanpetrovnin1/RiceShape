FROM apache/airflow:2.10.5-python3.12 AS airflow
WORKDIR /project
COPY requirements.txt .
# Airflow uses SQLAlchemy 1.x, the training pipeline uses 2.x.
RUN python -m venv /home/airflow/ml && \
    /home/airflow/ml/bin/pip install --no-cache-dir -r requirements.txt

FROM python:3.12-slim AS base
WORKDIR /project
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY rice_shape/*.py rice_shape/
COPY data/rice.arff data/
COPY eval/v1.jsonl eval/
COPY configs/config.json configs/

FROM base AS api
RUN python -m rice_shape.pipeline v1 --offline && python -m rice_shape.pipeline v2 --offline
CMD ["uvicorn", "rice_shape.api:app", "--host", "0.0.0.0"]
