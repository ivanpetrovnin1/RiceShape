"""Cross-check the archived release without loading any model binaries."""
import json
from pathlib import Path


def test_release_evidence():
    artifacts = Path("artifacts")
    passport = Path("project_passport.md").read_text(encoding="utf-8")
    runs = json.loads((artifacts / "runs.json").read_text())
    report = json.loads((artifacts / "report.json").read_text())
    smoke = json.loads((artifacts / "smoke.json").read_text())
    jobs = json.loads((artifacts / "airflow.json").read_text())
    logs = [json.loads(row) for row in (artifacts / "requests.jsonl").read_text().splitlines()]

    assert [r["model"] for r in runs] == ["v1", "baseline", "v2", "v2"]
    assert report["commit"] in passport
    for run, job in zip(runs, jobs, strict=True):
        assert run["run_id"] in passport
        assert run["model"] == job["model"]
        for key in ("commit", "data_sha", "eval_sha", "threshold"):
            assert run[key] == report[key]
        passed = run["accuracy"] >= run["threshold"] and run["rejected"] == 4
        assert passed == (job["tasks"]["publish"] == "success")
        assert passed == (run["registry"] is not None)

    for key in ("sha256", "run_id", "registry", "accuracy"):
        assert runs[-1][key] == report[key]
    assert [s["version"] for s in smoke] == ["v2", "v1", "v2"]
    hashes = {r["model"]: r["sha256"] for r in runs if r["registry"]}
    assert len({row["request_id"] for row in logs}) == len(logs)
    for check in smoke:
        assert check["sha256"] == hashes[check["version"]]
        assert check["rejected"] == 4
        assert check["accuracy"] >= report["threshold"]
        assert any(row["sha256"] == check["sha256"] and row["result"] for row in logs)
    for row in logs:
        assert row["sha256"] == hashes[row["version"]]
