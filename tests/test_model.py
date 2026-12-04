import numpy as np
import pandas as pd
import pytest

from model import RateModel, quarter_end_ramp
from monitoring import failed_checks, monthly_checks
from predict import load_all


@pytest.fixture(scope="module")
def data():
    return load_all()


@pytest.fixture(scope="module")
def model(data):
    """Trained on January to August only, so September and October are unseen."""
    train, _ = data
    return RateModel().fit(train[train["date"] < "2025-09-01"])


def test_quarter_end_ramp():
    dates = pd.Series(pd.to_datetime(["2025-11-30", "2025-12-31", "2026-01-01"]))
    assert quarter_end_ramp(dates).tolist() == [0.0, 1.0, 0.0]


def test_market_jumps_are_found(data):
    shock = pd.concat(data).groupby("date")["market_shock"].first()
    jumps = shock.index[shock.diff().abs() > 0]
    assert [f"{day:%m-%d}" for day in jumps] == ["04-16", "07-25", "10-03"]


def test_error_on_unseen_months(data, model):
    train, _ = data
    test = train[train["date"] >= "2025-09-01"]
    # The median ignores the 1.4% of corrupted rates.
    error = (model.predict(test) / test["posted_rate"] - 1).abs().median()
    assert error < 0.013


def test_quote_signal_is_ignored(data, model):
    _, validation = data
    expected = model.predict(validation)
    np.testing.assert_allclose(model.predict(validation.assign(quote_signal=99.0)), expected)


def test_new_cities_get_a_price(data, model):
    _, validation = data
    new = validation[~validation["pickup"].isin(data[0]["pickup"])]
    rate_per_mile = model.predict(new) / new["distance"]
    assert rate_per_mile.between(1.5, 4).all()


def test_monitoring_catches_quote_signal(data, model):
    failed = failed_checks(monthly_checks(model, pd.concat(data, ignore_index=True)))
    months = failed.index[failed["quote_signal correlation"]].tolist()
    assert months == [4, 5, 7, 8, 10, 11, 12]
