import json
import os
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import joblib
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel

from rice_shape.model import Grain, predict
from rice_shape.pipeline import digest, runtime, validate

app = FastAPI(
    title="RiceShape",
    description="""
Определение сорта риса по форме зерна. Откройте **POST /predict → Try it out → Execute**.

В Docker Compose доступны [Airflow](http://127.0.0.1:8085/dags/rice_shape/grid)
и [MLflow](http://127.0.0.1:5050). Для входа в Airflow по умолчанию используйте
`airflow` / `airflow`. При первом старте обучение занимает несколько минут.
У baseline ожидается ошибка на шаге validate. В реестр проходят v1 и v2.
""",
)
version = os.getenv("MODEL_VERSION", "v2")
if version not in ("v1", "v2"):
    raise ValueError("Unknown MODEL_VERSION")
folder = runtime / "releases" / version
report = json.loads((folder / "report.json").read_text())
validate(report)
path = folder / report["sha256"]
if digest(path) != report["sha256"]:
    raise ValueError("Invalid model checksum")
model = joblib.load(path)
log_file = Path(os.getenv("LOG_FILE", "runtime/requests.jsonl"))
log_file.parent.mkdir(parents=True, exist_ok=True)


class Prediction(BaseModel):
    result: str
    version: str
    request_id: str


@app.middleware("http")
async def log_request(request: Request, call_next):
    start = perf_counter()
    request.state.request_id = uuid4().hex
    size = request.headers.get("content-length")
    if size is None and request.method == "POST" and "transfer-encoding" in request.headers:
        response = JSONResponse({"detail": "Content-Length required"}, 411)
    elif size is not None and (not size.isdecimal() or len(size) > 5 or int(size) > 1024):
        response = JSONResponse({"detail": "Request too large"}, 413)
    else:
        try:
            response = await call_next(request)
        except Exception:
            response = JSONResponse({"detail": "Prediction unavailable"}, 500)
    response.headers["X-Request-ID"] = request.state.request_id
    entry = dict(
        time=datetime.now(timezone.utc).isoformat(),
        request_id=request.state.request_id, version=version,
        sha256=report["sha256"], status=response.status_code,
        bytes=int(size) if size and size.isdecimal() and len(size) <= 5 else None,
        result=getattr(request.state, "result", None),
        inference_ms=getattr(request.state, "inference_ms", None),
        duration_ms=round(1000 * (perf_counter() - start), 3),
    )
    with log_file.open("a") as file:
        print(json.dumps(entry), file=file)
    return response


@app.exception_handler(RequestValidationError)
async def invalid(request: Request, error):
    return JSONResponse({"detail": "Check area, major and minor",
                         "request_id": request.state.request_id}, 422)


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/version")
def get_version():
    return {"version": version, "sha256": report["sha256"]}


@app.post("/predict")
def infer(grain: Grain, request: Request) -> Prediction:
    start = perf_counter()
    result = predict(model, grain, version)
    request.state.inference_ms = round(1000 * (perf_counter() - start), 3)
    request.state.result = result
    return Prediction(result=result, version=version, request_id=request.state.request_id)
