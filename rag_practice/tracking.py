import time

from mlflow import MlflowClient
from mlflow.entities import Metric, Param
from mlflow.exceptions import MlflowException

from rag_practice.config import MLFLOW_EXPERIMENT, PROJECT_DIR, RagError
from rag_practice.evaluation import JUDGE_PROMPT
from rag_practice.providers import provider_call


def log_evaluation(report: dict, tracking_uri: str | None = None) -> str:
    if report["status"] != "complete" or report["metrics"] is None:
        raise RagError("MLflow принимает только полные прогоны оценки.")
    notebook_dir = PROJECT_DIR / "notebooks"
    local_db = notebook_dir / "mlflow.db"
    if tracking_uri is None:
        notebook_dir.mkdir(exist_ok=True)
    uri = tracking_uri or f"sqlite:///{local_db.as_posix()}"
    artifact_location = None
    if tracking_uri is None:
        artifact_location = (notebook_dir / "mlruns" / MLFLOW_EXPERIMENT).as_uri()
    with provider_call("Не удалось сохранить оценку в MLflow"):
        client = MlflowClient(tracking_uri=uri)
        experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT)
        if experiment is None:
            try:
                experiment_id = client.create_experiment(MLFLOW_EXPERIMENT, artifact_location)
            except MlflowException as error:
                if error.error_code != "RESOURCE_ALREADY_EXISTS":
                    raise
                experiment_id = client.get_experiment_by_name(MLFLOW_EXPERIMENT).experiment_id
        else:
            experiment_id = experiment.experiment_id
        run = client.create_run(experiment_id, run_name="GPT-4o-mini_hybrid_rag")
        run_id = run.info.run_id
        try:
            client.log_dict(run_id, report, "answers.json")
            client.log_text(run_id, JUDGE_PROMPT, "judge_prompt.txt")
            timestamp = int(time.time() * 1000)
            client.log_batch(
                run_id,
                metrics=[Metric(key, value, timestamp, 0) for key, value in report["metrics"].items()],
                params=[Param(key, str(value)) for key, value in report["params"].items()],
            )
        except Exception:
            client.set_terminated(run_id, status="FAILED")
            raise
        client.set_terminated(run_id, status="FINISHED")
    return run_id
