"""Run eval against the service or summarize its JSONL log."""
import argparse
import json
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import mean
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def request(path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request("http://127.0.0.1:8000/" + path, data, {"Content-Type": "application/json"})
    try:
        response = urlopen(req, timeout=5)
    except HTTPError as exc:
        response = exc
    with response:
        return response.status, json.load(response), response.headers["X-Request-ID"]


def smoke(version):
    for attempt in range(30):
        try:
            if request("health")[:2] == (200, {"status": "ok"}):
                break
        except (URLError, ConnectionError, TimeoutError):
            pass
        sleep(1)
    else:
        raise RuntimeError("API unavailable")
    status, info, _ = request("version")
    if status != 200 or info["version"] != version:
        raise RuntimeError(info)
    report = Path("runtime/airflow/releases") / version / "report.json"
    if report.exists() and json.loads(report.read_text())["sha256"] != info["sha256"]:
        raise RuntimeError("Unexpected release hash")
    errors = []
    rejected = valid = 0
    for line in Path("eval/v1.jsonl").read_text().splitlines():
        case = json.loads(line)
        status, body, rid = request("predict", case["input"])
        if not rid or body.get("request_id") != rid:
            raise RuntimeError("Request ID mismatch")
        if case["category"] == "invalid":
            if status != case["expected"]:
                raise RuntimeError(case["id"])
            rejected += 1
        else:
            if status != 200 or body["version"] != version:
                raise RuntimeError(case["id"])
            valid += 1
            if body["result"] != case["expected"]:
                errors.append(case["id"])
    accuracy = 1 - len(errors) / valid
    threshold = json.loads(Path("configs/config.json").read_text())["accuracy"]
    if valid != 16 or rejected != 4 or accuracy < threshold:
        raise RuntimeError("API quality gate failed")
    return dict(**info, health="ok", accuracy=accuracy, errors=errors, rejected=rejected)


def summary(lines):
    rows = [json.loads(line) for line in lines if line.strip()]
    durations = sorted(r["duration_ms"] for r in rows)
    inference = [r["inference_ms"] for r in rows if r["inference_ms"] is not None]
    return dict(requests=len(rows), statuses=dict(Counter(r["status"] for r in rows)),
                p95_ms=durations[ceil(.95 * len(rows)) - 1] if rows else None,
                mean_inference_ms=round(mean(inference), 3) if inference else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    option = parser.add_mutually_exclusive_group(required=True)
    option.add_argument("--smoke", choices=["v1", "v2"])
    option.add_argument("--log", type=Path)
    args = parser.parse_args()
    print(json.dumps(smoke(args.smoke) if args.smoke else summary(args.log.read_text().splitlines()), indent=2))
