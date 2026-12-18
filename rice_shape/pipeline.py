import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import joblib
from pydantic import ValidationError
from sklearn.metrics import accuracy_score, confusion_matrix

from rice_shape.model import Grain, config, get_features, get_model, predict

data = Path("data/rice.arff")
evaluation = Path("eval/v1.jsonl")
runtime = Path("runtime")


def get_commit() -> str:
    if os.getenv("GIT_COMMIT"):
        return os.environ["GIT_COMMIT"]
    if not Path(".git").exists() or not shutil.which("git"):
        return "local"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output(["git", "status", "--porcelain"])
    return commit + ("-dirty" if changes else "")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=4))
    temp.replace(path)


def prepare(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    cases = [json.loads(line) for line in evaluation.read_text().splitlines()]
    excluded = {case["id"] for case in cases}
    rows = data.read_text().split("@DATA")[1].strip().splitlines()
    train = []
    for i, row in enumerate(rows, 1):
        if i not in excluded:
            area, _, major, minor, *_, label = row.split(",")
            grain = Grain(area=int(area), major=float(major), minor=float(minor))
            train.append([grain.model_dump(), label])
    if len(train) != 3794 or len(excluded) != 20:
        raise ValueError("Check data and eval v1")
    save(folder / "prepared.json", dict(train=train, cases=cases))


def evaluate(folder: Path, name: str) -> dict:
    dataset = json.loads((folder / "prepared.json").read_text())
    features, labels = zip(*[
        (get_features(Grain(**row), name), label) for row, label in dataset["train"]
    ])
    model = get_model().fit(features, labels)
    joblib.dump(model, folder / "model.joblib")
    expected, predicted, invalid = [], [], []
    for case in dataset["cases"]:
        try:
            result = predict(model, Grain(**case["input"]), name)
        except ValidationError:
            result = 422
        case["result"] = result
        if case["category"] == "invalid":
            invalid.append(result == case["expected"])
        else:
            predicted.append(str(result))
            expected.append(case["expected"])
    report = dict(
        model=name, features=config[name], seed=config["seed"],
        accuracy=accuracy_score(expected, predicted), rejected=sum(invalid),
        matrix=confusion_matrix(expected, predicted, labels=["Cammeo", "Osmancik"]).tolist(),
        cases=dataset["cases"], python=platform.python_version(),
        packages={p: version(p) for p in ["scikit-learn", "numpy", "scipy", "joblib", "pydantic"]},
        commit=get_commit(),
        data_sha=digest(data), eval_sha=digest(evaluation),
        sha256=digest(folder / "model.joblib"), threshold=config["accuracy"],
    )
    save(folder / "report.json", report)
    return report


def validate(report: dict) -> None:
    if report["accuracy"] < config["accuracy"] or report["rejected"] != 4:
        raise ValueError("Quality gate failed")


def tracking():
    import mlflow

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///runtime/mlflow.db"))
    mlflow.set_experiment("RiceShape")
    return mlflow


def log_run(folder: Path, report: dict) -> None:
    mlflow = tracking()
    with mlflow.start_run(run_name=report["model"]) as run:
        mlflow.set_tags(dict(commit=report["commit"], eval_sha=report["eval_sha"],
                             data_sha=report["data_sha"]))
        mlflow.log_params(dict(features=report["features"], seed=config["seed"],
                               scaler="StandardScaler", max_iter=500, C=1,
                               threshold=config["accuracy"], command="python -m rice_shape.pipeline " + report["model"]))
        mlflow.log_metrics(dict(accuracy=report["accuracy"], rejected=report["rejected"]))
        mlflow.log_artifact(str(folder / "report.json"))
        mlflow.sklearn.log_model(joblib.load(folder / "model.joblib"), "model",
                                 pip_requirements="requirements.txt")
        report["run_id"] = run.info.run_id
        print("MLflow run ID:", run.info.run_id)
        save(folder / "report.json", report)


def publish(folder: Path, report: dict, track: bool) -> None:
    validate(report)
    if digest(folder / "model.joblib") != report["sha256"]:
        raise ValueError("Model changed")
    if track:
        mlflow = tracking()
        run_id = report["run_id"]
        registered = mlflow.register_model(f"runs:/{run_id}/model", "RiceShape")
        report.update(run_id=run_id, registry=registered.version)
    target = runtime / "releases" / report["model"]
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(folder / "model.joblib", target / report["sha256"])
    save(target / "report.json", report)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["baseline", "v1", "v2"])
    parser.add_argument("--step", choices=["prepare", "evaluate", "validate", "publish"])
    parser.add_argument("--build", default=uuid4().hex)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if not args.build.isalnum():
        parser.error("Invalid build id")
    folder = runtime / args.build / args.name
    print(folder)
    if args.step in (None, "prepare"):
        prepare(folder)
    if args.step in (None, "evaluate"):
        report = evaluate(folder, args.name)
        print(report["accuracy"], report["matrix"])
        if not args.offline:
            log_run(folder, report)
    if args.step != "prepare":
        report = json.loads((folder / "report.json").read_text())
        if args.step in (None, "validate"):
            validate(report)
        if args.step in (None, "publish"):
            publish(folder, report, not args.offline)


if __name__ == "__main__":
    main()
