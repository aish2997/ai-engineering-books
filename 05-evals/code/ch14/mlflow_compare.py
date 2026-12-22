"""The model comparison from compare_models.py, logged with MLflow's GenAI evaluation.

Needs `pip install mlflow` (see ch14/requirements.txt). Run with
`python -m ch14.mlflow_compare`, then `mlflow ui --backend-store-uri sqlite:///mlflow.db`
to browse the runs.
"""

from __future__ import annotations

from pathlib import Path

import mlflow
from mlflow.entities import Feedback
from mlflow.genai.scorers import scorer

from evalkit import load_cases

from .models import FINETUNE, FRONTIER, SMALL_BASE, make_task
from .scorers import _pairs

DATA = Path(__file__).parent / "data"


@scorer
def med_recall(outputs: dict, expectations: dict) -> Feedback:
    want, got = _pairs(expectations["medications"]), _pairs(outputs["medications"])
    missing = sorted(want - got)
    return Feedback(value=len(want & got) / len(want), rationale=f"missing {missing}" if missing else "all found")


@scorer
def note_correct(outputs: dict, expectations: dict) -> bool:
    return _pairs(expectations["medications"]) == _pairs(outputs["medications"])


@scorer
def cost_usd(outputs: dict) -> float:
    return outputs["cost_usd"]


def main() -> None:
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("journa-model-choice")
    data = [
        {"inputs": {"transcript": c.input}, "expectations": c.expected, "tags": {"slice": c.tags[0]}}
        for c in load_cases(DATA / "test.jsonl")
    ]
    run_ids = {}
    for spec in (FRONTIER, SMALL_BASE, FINETUNE):
        with mlflow.start_run(run_name=spec.name):
            mlflow.log_params({"model": spec.name, "hosting": spec.hosting})
            result = mlflow.genai.evaluate(
                data=data,
                predict_fn=make_task(spec),
                scorers=[med_recall, note_correct, cost_usd],
            )
        run_ids[spec.name] = result.run_id
        print(spec.name, {k: round(float(v), 4) for k, v in sorted(result.metrics.items())})

    # Paired comparison of two logged runs (experimental in MLflow 3.18).
    diff = mlflow.genai.compare_evaluations(
        candidate_run_id=run_ids[FINETUNE.name],
        baseline_run_id=run_ids[FRONTIER.name],
    )
    columns = ["scorer", "n_paired", "baseline_mean", "candidate_mean", "diff", "ci_low", "ci_high"]
    print(diff.summary()[columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
