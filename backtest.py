"""Rolling-origin validation: always train on the past, score the next two months."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from model import DELIVERY, PICKUP, RateModel, add_features, load, market_shock

FOLDS = ["2025-05-01", "2025-07-01", "2025-09-01"]  # first day of each test window
RESULTS = Path(__file__).parent / "results"
FINAL = "Ridge + lanes (final)"


class WithoutLanes(RateModel):
    """The final model without its last step."""

    def fit(self, loads):
        super().fit(loads)
        self.lane_effect_ = self.lane_effect_ * 0
        return self


class WithoutLanesOrJumps(WithoutLanes):
    """Also ignores the market index jumps."""

    def _prepare(self, loads):
        return super()._prepare(loads.assign(market_shock=0.0))


class Boosting:
    """Comparison model: gradient boosting on every feature, time included."""

    def __init__(self, extra=()):
        self.features = ["distance", "weight", *PICKUP, *DELIVERY, "reefer", "flatbed", "market_index", "market_shock", "quarter_end", "trend", *extra]

    def _prepare(self, loads):
        data = add_features(loads)
        return data.assign(reefer=data["equipment"] == "Reefer", flatbed=data["equipment"] == "Flatbed")[self.features]

    def fit(self, loads):
        self.model = HistGradientBoostingRegressor(
            max_iter=600, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, random_state=0
        ).fit(self._prepare(loads), np.log(loads["posted_rate"] / loads["distance"]))
        return self

    def predict(self, loads):
        return np.exp(self.model.predict(self._prepare(loads))) * loads["distance"]


MODELS = {
    FINAL: RateModel,
    "Without lanes": WithoutLanes,
    "Without lanes or market jumps": WithoutLanesOrJumps,
    "Boosting": Boosting,
    "Boosting + quote_signal": lambda: Boosting(["quote_signal"]),
}


def score(loads, predicted, clean):
    """MAPE and MAE on uncorrupted rates, plus MAE on every row."""
    error = (loads["posted_rate"] - predicted).abs()
    return {
        "MAPE %": 100 * (error / loads["posted_rate"])[clean].mean(),
        "MAE $": error[clean].mean(),
        "MAE $ (all rows)": error.mean(),
        "bias %": 100 * (predicted / loads["posted_rate"] - 1)[clean].mean(),
    }


def windows():
    """Yield each test window as (name, past loads, test loads, uncorrupted rows)."""
    train = load("train_test.csv")
    train["market_shock"] = market_shock(train)
    # One shared definition of "corrupted", so every model is scored on the same rows.
    clean = ~RateModel().fit(train).outliers_
    for start in map(pd.Timestamp, FOLDS):
        # Recompute the shocks so nothing after the test window is used.
        known = train[train["date"] < start + pd.DateOffset(months=2)].copy()
        known["market_shock"] = market_shock(known)
        name = f"{start:%b}-{start + pd.DateOffset(months=1):%b}"
        yield name, known[known["date"] < start], known[known["date"] >= start], clean


def compare_models() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scores of every model, and the final model's prediction for every test load."""
    rows, predictions = [], []
    for window, past, test, clean in windows():
        for name, build in MODELS.items():
            model = build()
            # Comparison models get the cleaned rows; the final model cleans its own.
            fit_rows = past if isinstance(model, RateModel) else past[clean[past.index]]
            predicted = model.fit(fit_rows).predict(test)
            rows.append({"model": name, "window": window, **score(test, predicted, clean[test.index])})
            if name == FINAL:
                predictions.append(test[["load_id", "date", "distance", "equipment", "posted_rate"]].assign(
                    predicted_rate=predicted.round(2), corrupted=~clean[test.index]))
    return pd.DataFrame(rows), pd.concat(predictions)


def score_hidden_cities() -> pd.DataFrame:
    """12% of validation loads touch a city absent from training. Reproduce that:
    hide 8 cities at a time, then score only the loads that touch them."""
    rows = []
    for window, past, test, clean in windows():
        cities = np.random.default_rng(0).permutation(sorted(past["pickup"].unique()))
        for hidden in np.array_split(cities, 8):
            touches = lambda d: d["pickup"].isin(hidden) | d["delivery"].isin(hidden)
            part = test[touches(test)]
            predicted = RateModel().fit(past[~touches(past)]).predict(part)
            rows.append({"window": window, **score(part, predicted, clean[part.index])})
    return pd.DataFrame(rows).groupby("window", sort=False).mean()


def main() -> None:
    results, predictions = compare_models()
    RESULTS.mkdir(exist_ok=True)
    results.to_csv(RESULTS / "backtest_scores.csv", index=False)
    predictions.to_csv(RESULTS / "backtest_predictions.csv", index=False)

    print(results.round(2).to_string(index=False))
    print("\nAverage over the three windows")
    print(results.groupby("model", sort=False).mean(numeric_only=True).round(2).to_string())
    print("\nFinal model, loads touching a city hidden from training")
    print(score_hidden_cities().round(2).to_string())


if __name__ == "__main__":
    main()
