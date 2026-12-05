"""Draw the two findings that shaped the model (saved in report/)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from model import RateModel
from predict import load_all

COLOR, MUTED = "#064A56", "#455A60"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9DAFB3", "figure.dpi": 180})


def quote_signal_figure(model, train, validation):
    """Correlation with the model's rate per mile, which exists for unlabeled months too."""
    loads = pd.concat([train, validation], ignore_index=True)
    loads["rpm"] = model.predict(loads) / loads["distance"]
    corr = pd.Series({m: g["quote_signal"].corr(g["rpm"]) for m, g in loads.groupby(loads["date"].dt.month)})
    print("quote_signal correlation by month\n", corr.round(2).to_string())

    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    ax.bar(range(12), corr, color=COLOR, width=0.6)
    ax.axhline(0, color="#9DAFB3", linewidth=0.8)
    ax.axvline(9.5, color="#9DAFB3", linewidth=0.8, linestyle=":")
    ax.text(10.6, 0.9, "to\npredict", ha="center", color=MUTED, fontsize=9)
    ax.set(ylim=(-1.25, 1.25), ylabel="Correlation")
    ax.set_xticks(range(12), pd.date_range("2025-01-01", periods=12, freq="MS").strftime("%b"), fontsize=8.5)
    fig.savefig("report/quote_signal.png", bbox_inches="tight")


def rate_level_figure(model, train):
    """Actual rate vs. the same load priced on 1 January at the same market index."""
    clean = train[~model.outliers_]
    baseline = model.predict(clean.assign(date=pd.Timestamp("2025-01-01"),
                                          market_index=clean["market_index"].fillna(clean["market_index"].mean())))
    level = 100 * ((clean["posted_rate"] / baseline).groupby(clean["date"]).mean() - 1)

    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    for month in (3, 6, 9):
        start = pd.Timestamp(2025, month, 1)
        ax.axvspan(start, start + pd.offsets.MonthBegin(1), color=COLOR, alpha=0.08, linewidth=0)
        ax.text(start + pd.DateOffset(days=15), 11.6, f"{start:%b}", ha="center", color=MUTED, fontsize=9)
    ax.plot(level.index, level, color=COLOR, linewidth=1.8)
    ax.set(ylim=(-1, 13), ylabel="Change since 1 Jan (%)")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    ax.tick_params(axis="x", labelsize=8.5)
    ax.grid(axis="y", color="#D9E2E4", linewidth=0.8)
    fig.savefig("report/rate_level.png", bbox_inches="tight")


def main() -> None:
    train, validation = load_all()
    model = RateModel().fit(train)
    quote_signal_figure(model, train, validation)
    rate_level_figure(model, train)


if __name__ == "__main__":
    main()
