"""Log every model to MLflow, then promote the final one unless the current champion is better.

    python track.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import mlflow
import pandas as pd
from mlflow.exceptions import MlflowException

from backtest import FINAL, compare_models
from model import LANE_SHRINKAGE, OUTLIER_LOG_ERROR, SHOCK_SIZE, RateModel
from predict import load_all

REGISTRY_NAME = "freight-rate"
METRICS = {"MAPE %": "mape", "MAE $": "mae", "bias %": "bias"}


class ServedModel(mlflow.pyfunc.PythonModel):
    """Makes RateModel loadable from the MLflow registry."""

    def __init__(self, model: RateModel):
        self.model = model

    def predict(self, context, model_input: pd.DataFrame, params=None):
        return self.model.predict(model_input)


def champion_mape(client: mlflow.MlflowClient) -> float:
    try:
        version = client.get_model_version_by_alias(REGISTRY_NAME, "champion")
    except MlflowException:  # nothing registered yet
        return float("inf")
    return client.get_run(version.run_id).data.metrics["mape"]


def main() -> None:
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("freight-rate")
    client = mlflow.MlflowClient()
    scores, _ = compare_models()

    for name, windows in scores.groupby("model", sort=False):
        with mlflow.start_run(run_name=name):
            mlflow.log_metrics({key: windows[column].mean() for column, key in METRICS.items()})
            for _, row in windows.iterrows():
                mlflow.log_metric(f"mape_{row['window']}", row["MAPE %"])
            if name != FINAL:
                continue

            mlflow.log_params({"lane_shrinkage": LANE_SHRINKAGE, "shock_size": SHOCK_SIZE,
                               "outlier_log_error": OUTLIER_LOG_ERROR})
            train, _ = load_all()
            mape, best = windows["MAPE %"].mean(), champion_mape(client)
            info = mlflow.pyfunc.log_model(name="model", python_model=ServedModel(RateModel().fit(train)),
                                           code_paths=["model.py"], registered_model_name=REGISTRY_NAME)
            if mape <= best:
                client.set_registered_model_alias(REGISTRY_NAME, "champion", info.registered_model_version)
                print(f"Version {info.registered_model_version} is the new champion ({mape:.2f}%)")
            else:
                print(f"Version {info.registered_model_version} kept aside: {mape:.2f}% vs {best:.2f}%")


if __name__ == "__main__":
    main()
