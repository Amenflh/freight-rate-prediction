"""Monthly data checks, to run whenever new loads arrive.

The reference is January to March. A check fails when a month differs from it by more
than the limit. Run this file to print the table.
"""
import pandas as pd

from model import RateModel
from predict import load_all

REFERENCE_MONTHS = [1, 2, 3]
LIMITS = {
    "quote_signal correlation": 0.5,
    "New cities %": 1.0,
    "Negative weights %": 0.5,
    "Missing weights %": 0.5,
    "Missing market index %": 0.5,
}


def monthly_checks(model: RateModel, loads: pd.DataFrame) -> pd.DataFrame:
    """One row per month, one column per check. Works without knowing the real rates."""
    known_cities = set(loads.loc[loads["date"].dt.month.isin(REFERENCE_MONTHS), "pickup"])
    data = loads.assign(
        rate_per_mile=model.predict(loads) / loads["distance"],
        new_city=~(loads["pickup"].isin(known_cities) & loads["delivery"].isin(known_cities)),
    )
    return pd.DataFrame({
        month: {
            "quote_signal correlation": group["quote_signal"].corr(group["rate_per_mile"]),
            "New cities %": 100 * group["new_city"].mean(),
            "Negative weights %": 100 * (group["weight"] < 0).mean(),
            "Missing weights %": 100 * group["weight"].isna().mean(),
            "Missing market index %": 100 * group["market_index"].isna().mean(),
        }
        for month, group in data.groupby(data["date"].dt.month)
    }).T


def failed_checks(checks: pd.DataFrame) -> pd.DataFrame:
    """True where a month is too far from the reference months."""
    return (checks - checks.loc[REFERENCE_MONTHS].mean()).abs() > pd.Series(LIMITS)


def main() -> None:
    train, validation = load_all()
    checks = monthly_checks(RateModel().fit(train), pd.concat([train, validation], ignore_index=True))
    failed = failed_checks(checks)
    print(checks.round(2).astype(str).where(~failed, checks.round(2).astype(str) + " !").to_string())


if __name__ == "__main__":
    main()
