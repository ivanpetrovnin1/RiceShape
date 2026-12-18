from datetime import datetime, timezone

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.bash import BashOperator

with DAG(
    "rice_shape",
    start_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    is_paused_upon_creation=False,
    catchup=False,
    max_active_runs=1,
    params={"model": Param("v2", enum=["baseline", "v1", "v2"])},
) as dag:
    tasks = []
    for step in ("prepare", "evaluate", "validate", "publish"):
        tasks.append(BashOperator(
            task_id=step,
            cwd="/project",
            bash_command=(
                '/home/airflow/ml/bin/python -m rice_shape.pipeline "$MODEL" '
                f'--step {step} --build "$BUILD"'
            ),
            append_env=True,
            env={"MODEL": "{{ params.model }}", "BUILD": "dag{{ dag_run.id }}"},
        ))
    tasks[0] >> tasks[1] >> tasks[2] >> tasks[3]


if __name__ == "__main__":
    import json
    import os
    import sys
    from pathlib import Path
    from time import sleep

    from airflow.api.common.trigger_dag import trigger_dag
    from airflow.models import DagModel, DagRun

    def demo_run(index, name):
        commit = os.environ["GIT_COMMIT"]
        run_id = f"manual__demo_{index}_{name}_{commit}"
        for _ in range(120):
            entry = DagModel.get_current(dag.dag_id)
            if entry and entry.is_active:
                break
            sleep(2)
        else:
            raise RuntimeError("Scheduler did not load rice_shape")

        if not DagRun.find(dag_id=dag.dag_id, run_id=run_id):
            if entry.is_paused:
                entry.set_is_paused(is_paused=False)
            trigger_dag(dag.dag_id, run_id=run_id, conf={"model": name})
        for _ in range(600):
            run, = DagRun.find(dag_id=dag.dag_id, run_id=run_id)
            if run.state in ("success", "failed"):
                return run
            sleep(2)
        raise TimeoutError(run_id)

    demo = "--demo" in sys.argv
    results = []
    models = ("v1", "baseline", "v2", "v2") if demo else ("v2", "baseline", "v2")
    for index, name in enumerate(models, 1):
        run = demo_run(index, name) if demo else dag.test(run_conf={"model": name})
        states = {task.task_id: task.state for task in run.get_task_instances()}
        results.append(dict(model=name, run=run.run_id, state=run.state, tasks=states))
        if name == "baseline":
            assert states["validate"] == "failed" and states["publish"] == "upstream_failed"
        else:
            assert run.state == "success" and states["publish"] == "success"
    output = "runtime/demo.json" if demo else "artifacts/airflow.json"
    Path(output).write_text(json.dumps(results, indent=4))
