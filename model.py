"""Freight rate model: data cleaning, features and the estimator."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer

DATA = Path(__file__).parent / "data"
TREND_START = pd.Timestamp("2025-01-01")
PICKUP = ["pickup_lat", "pickup_lon"]
DELIVERY = ["delivery_lat", "delivery_lon"]

# A corrupted rate is off by a factor of 2 or more. Ordinary loads stay within 10%
# of the model, so any cut-off between the two groups selects the same rows.
OUTLIER_LOG_ERROR = 0.4

# Daily market index changes beyond the usual weekday pattern: three exceed 0.1,
# all others stay far below this limit.
SHOCK_SIZE = 0.06

# A lane's average error is shrunk towards 0 as if it had this many extra loads with
# no error. It is the ratio of load noise to lane variation: (1.43% / 0.90%) squared.
LANE_SHRINKAGE = 2.5


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, parse_dates=["date"])


def quarter_end_ramp(date: pd.Series) -> pd.Series:
    """0 outside Mar/Jun/Sep/Dec; rises from 0 to 1 through those months."""
    progress = date.dt.day / date.dt.days_in_month
    return progress.where(date.dt.month % 3 == 0, 0.0)


def market_shock(loads: pd.DataFrame) -> pd.Series:
    """Running total of the sudden jumps in the market index, for each load.

    Rates react more to these jumps than to ordinary moves of the index. Only the
    index itself is used, so this also works on unlabeled loads. Pass a continuous
    history: the total starts at 0 on the first day.
    """
    change = loads.groupby("date")["market_index"].mean().diff()
    surprise = change - change.groupby(change.index.dayofweek).transform("median")
    total = surprise.where(surprise.abs() > SHOCK_SIZE, 0.0).cumsum()
    return loads["date"].map(total)


def add_features(loads: pd.DataFrame) -> pd.DataFrame:
    """Clean the inputs and add the time features.

    quote_signal is deliberately never used (see README).
    """
    out = loads.copy()
    out["weight"] = out["weight"].abs()  # negative weights are sign errors
    daily_market = out.groupby("date")["market_index"].transform("mean")
    out["market_index"] = out["market_index"].fillna(daily_market)
    out["quarter_end"] = quarter_end_ramp(out["date"])
    out["trend"] = (out["date"] - TREND_START).dt.days / 365
    return out


class RateModel:
    """Predicts log(rate per mile) in two steps. Loads need a market_shock column.

    1. A ridge regression, with smooth curves for distance, weight and location. Unlike
       tree models, it can extend a trend into months it has not seen.
    2. Each lane (pickup to delivery) gets its own small adjustment. A lane that is
       absent from training gets none.
    """

    def fit(self, loads: pd.DataFrame) -> "RateModel":
        self.weight_median_ = loads["weight"].abs().median()
        data = self._prepare(loads)
        target = np.log(loads["posted_rate"] / loads["distance"])

        # Fit, drop corrupted rates, refit. The second pass uses cleaner estimates.
        keep = pd.Series(True, index=loads.index)
        for _ in range(2):
            self._fit_ridge(data[keep], target[keep])
            error = target - self._predict_ridge(data)
            keep = error.abs() < OUTLIER_LOG_ERROR
        self.outliers_ = ~keep

        self._fit_ridge(data[keep], target[keep])
        residual = target[keep] - self._predict_ridge(data[keep])
        lanes = residual.groupby([loads["pickup"], loads["delivery"]])
        self.lane_effect_ = lanes.sum() / (lanes.count() + LANE_SHRINKAGE)
        return self

    def predict(self, loads: pd.DataFrame) -> np.ndarray:
        data = self._prepare(loads)
        lanes = pd.MultiIndex.from_frame(loads[["pickup", "delivery"]])
        lane_effect = self.lane_effect_.reindex(lanes).fillna(0.0).to_numpy()
        log_rpm = self._predict_ridge(data) + lane_effect
        return np.exp(log_rpm) * data["distance"].to_numpy()

    def _prepare(self, loads: pd.DataFrame) -> pd.DataFrame:
        data = add_features(loads)
        data["weight"] = data["weight"].fillna(self.weight_median_)
        data["log_distance"] = np.log(data["distance"])
        return data

    def _fit_ridge(self, data: pd.DataFrame, target: pd.Series) -> None:
        self.splines_ = [
            (cols, SplineTransformer(6, extrapolation="linear").fit(data[cols]))
            for cols in (["log_distance"], ["weight"], PICKUP, DELIVERY)
        ]
        self.ridge_ = Ridge(alpha=0.01).fit(self._design(data), target)

    def _predict_ridge(self, data: pd.DataFrame) -> np.ndarray:
        return self.ridge_.predict(self._design(data))

    def _design(self, data: pd.DataFrame) -> np.ndarray:
        equipment = np.column_stack([data["equipment"] == e for e in ("Reefer", "Flatbed")]).astype(float)
        quarter_end = data[["quarter_end"]].to_numpy()
        return np.hstack([
            *(spline.transform(data[cols]) for cols, spline in self.splines_),
            equipment,
            equipment * data[["log_distance"]].to_numpy(),
            quarter_end,
            equipment * quarter_end,
            data[["market_index", "market_shock", "trend"]].to_numpy(),
        ])
