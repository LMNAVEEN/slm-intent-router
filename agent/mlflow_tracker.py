"""
MLflow inference tracker.

Logs every query the agent handles as a separate MLflow run so you can
visualize routing patterns, latency trends, and confidence distributions
on the MLflow dashboard (mlflow ui).

Experiment: "slm-intent-router"
One run  = one user query
"""
import os
import mlflow

EXPERIMENT_NAME = "slm-intent-router"

# SQLite backend -- required by MLflow 3.x (file-based store is deprecated).
# Path resolved from project root so it works regardless of calling script's CWD.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DB_PATH = os.path.join(_PROJECT_ROOT, "mlflow.db").replace("\\", "/")
TRACKING_URI = f"sqlite:///{_DB_PATH}"

mlflow.set_tracking_uri(TRACKING_URI)


def log_query(query: str, result: dict) -> None:
    """
    Log one agent invocation to MLflow.
    Called after agent.invoke() returns in app.py.
    """
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run():
        # -- Parameters (categorical / text) ---------------------------------
        # Truncated to 500 chars -- MLflow param values have a 500-char limit
        mlflow.log_param("query", query[:500])
        mlflow.log_param("route", result.get("route", "unknown"))

        # -- Metrics (numeric, plottable over time in dashboard) -------------
        mlflow.log_metric("router_latency_ms", result.get("router_latency_ms", 0.0))

        # One metric per class so you can plot confidence trends per route
        for label, conf in result.get("logits", {}).items():
            mlflow.log_metric(f"confidence_{label}", conf)

        # -- Tags (searchable/filterable in the dashboard) -------------------
        mlflow.set_tag("route", result.get("route", "unknown"))
