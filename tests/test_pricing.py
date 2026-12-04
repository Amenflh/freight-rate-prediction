import numpy as np
import pandas as pd
import pytest

from pricing import COLUMNS, Pricer


@pytest.fixture(scope="module")
def pricer():
    return Pricer()


def test_matches_submitted_december_prices(pricer):
    chart = pd.read_csv("december_predictions.csv")
    np.testing.assert_allclose(pricer.price(chart), chart["predicted_rate"], atol=0.01)


def test_bad_rows_are_explained(pricer):
    good = ["Lexington", "Fort Wayne", 360, "Dry Van", 32000, "2025-12-01"]
    rows = [good, ["Paris", *good[1:]], [*good[:2], "far", *good[3:]], [*good[:5], "2031-01-01"], [*good[:4], None, good[5]]]
    problems = pricer.problems(pd.DataFrame(rows, columns=COLUMNS))
    assert problems.tolist() == ["", "unknown pickup city", "distance must be above 0", "date must be in 2025", ""]


def test_steps_end_at_the_price(pricer):
    load = dict(zip(COLUMNS, ["Chicago", "Dallas", 930, "Reefer", 40000, pd.Timestamp("2025-11-20")]))
    assert pricer.steps(load).iloc[-1] == pytest.approx(pricer.price(pd.DataFrame([load]))[0])
