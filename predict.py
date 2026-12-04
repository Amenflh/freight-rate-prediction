"""Train on all labeled loads and write both prediction files."""
import pandas as pd

from model import DATA, RateModel, load, market_shock


def load_all() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both files, with market shocks computed over the whole year."""
    train, validation = load("train_test.csv"), load("validation.csv")
    loads = pd.concat([train, validation], ignore_index=True)
    shock = market_shock(loads).to_numpy()
    return train.assign(market_shock=shock[:len(train)]), validation.assign(market_shock=shock[len(train):])


def december_inputs(train: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    """Add the columns the chart file lacks: coordinates and market data."""
    chart = load("december_chart_inputs.csv")
    coords = train.drop_duplicates("pickup").set_index("pickup")[["pickup_lat", "pickup_lon"]]
    for side in ("pickup", "delivery"):
        chart[f"{side}_lat"] = chart[side].map(coords["pickup_lat"])
        chart[f"{side}_lon"] = chart[side].map(coords["pickup_lon"])
    # The validation loads carry the market data for each December day.
    daily = validation.groupby("date")[["market_index", "market_shock"]].mean()
    return chart.join(daily, on="date")


def main() -> None:
    train, validation = load_all()
    model = RateModel().fit(train)
    print(f"Trained on {len(train):,} loads, {model.outliers_.sum()} corrupted rates removed")

    predictions = pd.Series(model.predict(validation), index=validation["load_id"])
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    template["predicted_rate"] = template["load_id"].map(predictions).round(2)
    template.to_csv("validation_predictions.csv", index=False)

    december = december_inputs(train, validation)
    chart = pd.read_csv(DATA / "december_chart_inputs.csv")
    chart["predicted_rate"] = model.predict(december).round(2)
    chart.to_csv("december_predictions.csv", index=False)
    print("Wrote validation_predictions.csv and december_predictions.csv")


if __name__ == "__main__":
    main()
