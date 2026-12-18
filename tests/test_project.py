from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from rice_shape.api import app
from rice_shape.pipeline import validate

client = TestClient(app)


def test_status():
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/version").json()["version"] in ("v1", "v2")


def test_predict():
    response = client.post("/predict", json=dict(area=15600, major=205, minor=99))
    assert response.status_code == 200
    assert response.json()["result"] == "Cammeo"
    assert response.json()["request_id"] == response.headers["X-Request-ID"]


def test_invalid():
    with patch("rice_shape.api.predict") as model:
        assert client.post("/predict").status_code == 422
        assert client.post("/predict", json={"area": "<script>", "major": 200, "minor": 80}).status_code == 422
        assert client.post("/predict", content="x" * 1025).status_code == 413
        model.assert_not_called()


def test_quality_gate():
    validate({"accuracy": 13 / 16, "rejected": 4})
    with pytest.raises(ValueError):
        validate({"accuracy": 12 / 16, "rejected": 4})
    with pytest.raises(ValueError):
        validate({"accuracy": 1.0, "rejected": 3})


def test_log_summary():
    from rice_shape.check import summary

    log = (
        '{"status":200,"duration_ms":3,"inference_ms":1}\n'
        '{"status":422,"duration_ms":5,"inference_ms":null}\n'
    )
    assert summary(log.splitlines()) == dict(requests=2, statuses={200: 1, 422: 1},
                                            p95_ms=5, mean_inference_ms=1)
