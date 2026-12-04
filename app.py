"""Interactive presentation of the project. Run with: streamlit run app.py"""
from datetime import date
from html import escape

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from backtest import FINAL, RESULTS
from monitoring import LIMITS, failed_checks, monthly_checks
from pricing import COLUMNS, EQUIPMENT, Pricer

GREEN, GRAY, ORANGE, INK = "#006B54", "#A9B5B8", "#D9540B", "#455A60"
MONTHS = list(pd.date_range("2025-01-01", periods=12, freq="MS").strftime("%b"))
SIGN_CSS = """<style>
.sign{background:#006B54;color:#fff;border-radius:14px;padding:7px;max-width:620px}
.sign>div{border:3px solid #fff;border-radius:9px;padding:20px 26px 16px}
.sign .row{display:flex;justify-content:space-between;align-items:baseline;gap:24px;
  font-weight:700;font-size:clamp(1.5rem,4.2vw,2.5rem);line-height:1.25}
.sign .from{font-size:1.05rem;font-weight:600}
</style>"""

st.set_page_config(page_title="Freight rate prediction", page_icon=":material/local_shipping:", layout="wide")


@st.cache_resource(show_spinner="Training the model")
def get_pricer() -> Pricer:
    return Pricer()


@st.cache_data
def get_backtest() -> tuple[pd.DataFrame, pd.DataFrame]:
    tests = pd.read_csv(RESULTS / "backtest_predictions.csv", parse_dates=["date"])
    tests["error"] = 100 * (tests["predicted_rate"] / tests["posted_rate"] - 1)
    return pd.read_csv(RESULTS / "backtest_scores.csv"), tests


def price_margin(pickup: str, delivery: str) -> float:
    """Relative error that 90% of test prices stayed under."""
    _, tests = get_backtest()
    margin = tests.loc[~tests["corrupted"], "error"].abs().quantile(0.9) / 100
    # Lanes without history had errors 15% larger in the hidden-city test.
    return margin if (pickup, delivery) in get_pricer().model.lane_effect_.index else margin * 1.15


def lane_map(pickup: str, delivery: str) -> alt.LayerChart:
    cities = get_pricer().cities.reset_index()
    ends = cities[cities["city"].isin([pickup, delivery])]
    x = alt.X("lon:Q", axis=None, scale=alt.Scale(zero=False, padding=45))
    y = alt.Y("lat:Q", axis=None, scale=alt.Scale(zero=False, padding=20))
    dots = alt.Chart(cities).mark_circle(size=45, color=GRAY, opacity=1).encode(x, y, tooltip=alt.Tooltip("city:N", title="City"))
    lane = alt.Chart(ends).mark_line(color=GREEN, strokeWidth=3).encode(x, y)
    marks = alt.Chart(ends).mark_circle(size=140, color=GREEN, opacity=1).encode(x, y, tooltip=alt.Tooltip("city:N", title="City"))
    names = alt.Chart(ends).mark_text(dy=-14, fontSize=13, fontWeight=600, color="#1D2B2F").encode(x, y, text="city:N")
    return (dots + lane + marks + names).properties(height=270)


def price_chart(steps: pd.Series) -> alt.LayerChart:
    bars = pd.DataFrame({"step": steps.index, "end": steps.values, "start": steps.shift(fill_value=0).values})
    bars["change"] = bars["end"] - bars["start"]
    bars = bars[(bars["change"].abs() >= 0.5) | (bars["start"] == 0)]
    bars["label"] = [f"${c:,.0f}" if i == 0 else f"{'+' if c >= 0 else '−'}${abs(c):,.0f}" for i, c in enumerate(bars["change"])]
    bars["right"] = bars[["start", "end"]].max(axis=1)
    base = alt.Chart(bars).encode(alt.Y("step:N", sort=None, title=None, axis=alt.Axis(labelLimit=260, labelFontSize=13, ticks=False, domain=False)))
    bar = base.mark_bar(height=22).encode(
        alt.X("start:Q", axis=None, scale=alt.Scale(domain=[0, bars["right"].max() * 1.12])), alt.X2("end:Q"),
        color=alt.condition("datum.change < 0", alt.value(ORANGE), alt.value(GREEN)),
        tooltip=[alt.Tooltip("step:N", title="Step"), alt.Tooltip("label:N", title="Effect"), alt.Tooltip("end:Q", title="Price so far", format="$,.0f")])
    text = base.mark_text(align="left", dx=6, fontSize=13, color=INK).encode(alt.X("right:Q"), text="label:N")
    return (bar + text).properties(height=38 * len(bars))


def day_chart(prices: pd.Series, day: pd.Timestamp) -> alt.LayerChart:
    data = prices.rename_axis("date").reset_index(name="price")
    x = alt.X("date:T", title=None, axis=alt.Axis(format="%d %b", tickCount=6))
    y = alt.Y("price:Q", title="Rate ($)", scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=5))
    tooltip = [alt.Tooltip("date:T", title="Date", format="%A %d %B"), alt.Tooltip("price:Q", title="Rate", format="$,.0f")]
    line = alt.Chart(data).mark_line(color=GREEN, strokeWidth=2).encode(x, y)
    hover = alt.Chart(data).mark_circle(size=250, opacity=0).encode(x, y, tooltip=tooltip)
    chosen = alt.Chart(data[data["date"] == day]).mark_circle(size=130, color=ORANGE, opacity=1).encode(x, y, tooltip=tooltip)
    return (line + hover + chosen).properties(height=230)


def page_price():
    pricer = get_pricer()
    cities = list(pricer.cities.index)
    st.title("What will this load cost?")

    left, right = st.columns([1, 2], gap="large")
    with left:
        pickup = st.selectbox("Pickup", cities, index=cities.index("Lexington"))
        delivery = st.selectbox("Delivery", cities, index=cities.index("Fort Wayne"))
        if pickup == delivery:
            st.info("Choose two different cities to see a price.")
            return
        distance = st.number_input("Distance (miles)", 70, 3500, pricer.usual_distance(pickup, delivery), key=f"{pickup}-{delivery}")
        equipment = st.selectbox("Equipment", EQUIPMENT)
        weight = st.slider("Weight (lb)", 5_000, 47_500, 32_000, 500)
        day = pd.Timestamp(st.date_input("Pickup date", date(2025, 12, 15), date(2025, 11, 1), date(2025, 12, 31)))
        quote = st.number_input("Quote to check ($, optional)", min_value=1, value=None, placeholder="For example 900")

    load = dict(zip(COLUMNS, [pickup, delivery, distance, equipment, weight, day]))
    steps = pricer.steps(load)
    rate = steps.iloc[-1]
    margin = price_margin(pickup, delivery)
    low, high = rate * (1 - margin), rate * (1 + margin)
    with right:
        st.html(f"""{SIGN_CSS}<div class="sign"><div><div class="from">From {escape(pickup)}</div>
            <div class="row"><span>{escape(delivery)}</span><span>{distance:,}&nbsp;mi</span></div>
            <div class="row"><span>Rate</span><span>${rate:,.0f}</span></div></div></div>""")
        st.write(f"Nine loads out of ten like this one should cost between **\\${low:,.0f}** and **\\${high:,.0f}**.")
        if quote:
            gap = f"\\${abs(quote - rate):,.0f} {'above' if quote > rate else 'below'} the expected rate"
            if quote > high:
                st.warning(f"This quote is high: {gap}.")
            elif quote < low:
                st.warning(f"This quote is unusually low: {gap}.")
            else:
                st.success("This quote is in the normal range.")
        st.altair_chart(lane_map(pickup, delivery))

    st.subheader("How the price adds up")
    st.altair_chart(price_chart(steps))
    st.caption("The first bar is a dry van of typical weight on 1 January. Each bar below adds one detail of your load. Orange lowers the price.")

    st.subheader("Is another day cheaper?")
    prices = pricer.by_day(load, "2025-11-01", "2025-12-31")
    nearby = prices[day - pd.DateOffset(days=3):day + pd.DateOffset(days=3)]
    saving = rate - nearby.min()
    if saving >= 5:
        st.write(f"Within three days of your date, {nearby.idxmin():%A %d %B} is the cheapest. It saves about \\${saving:,.0f}.")
    else:
        st.write("No. Moving the pickup by up to three days would save less than \$5.")
    st.altair_chart(day_chart(prices, day))
    st.caption("The orange dot is your date.")


def page_file():
    pricer = get_pricer()
    st.title("Price many loads at once")
    st.write("Upload a CSV file with one load per row. You get the same file back with a price for each load.")
    example = pricer.validation[COLUMNS].head(20).assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d"))
    st.download_button("Download an example file", example.to_csv(index=False), "loads.csv", "text/csv", icon=":material/download:")
    uploaded = st.file_uploader("CSV file", type="csv")
    if uploaded is None:
        return
    try:
        loads = pd.read_csv(uploaded)
    except (ValueError, UnicodeDecodeError):
        st.error("This file could not be read. Save it as a CSV file with UTF-8 text and upload it again.")
        return
    missing = [column for column in COLUMNS if column not in loads]
    if missing:
        st.error(f"Add the missing columns and upload the file again: {', '.join(missing)}.")
        return

    loads["problem"] = pricer.problems(loads)
    priced = loads["problem"] == ""
    loads["predicted_rate"] = np.nan
    if priced.any():
        loads.loc[priced, "predicted_rate"] = pricer.price(loads[priced]).round(2)
    st.write(f"**{priced.sum():,} of {len(loads):,} loads priced**, for a total of \\${loads['predicted_rate'].sum():,.0f}.")
    if not priced.all():
        st.warning(f"{(~priced).sum():,} loads have no price. The problem column says what to fix.")
    st.dataframe(loads, hide_index=True, column_config={"predicted_rate": st.column_config.NumberColumn(format="dollar")})
    st.download_button("Download the prices", loads.to_csv(index=False), "priced_loads.csv", "text/csv", type="primary", icon=":material/download:")


def page_results():
    scores, tests = get_backtest()
    tests = tests[~tests["corrupted"]]
    average = scores.groupby("model")["MAPE %"].mean()
    within = (tests["error"].abs() < 3).mean()
    st.title(f"The price is off by {average[FINAL]:.1f}% on average")
    st.write(f"The model was trained on past months and tested on the next two, three times. {within:.0%} of the "
             f"{len(tests):,} test prices were within 3% of the real one. Corrupted rates, 1.4% of loads, are left out.")

    st.subheader("What each idea brought")
    st.write("Average error of each version of the model. Lower is better.")
    names = {"Boosting + quote_signal": "Boosting with quote_signal", "Boosting": "Boosting alone",
             "Without lanes or market jumps": "Ridge", "Without lanes": "+ market jumps", FINAL: "+ lane levels (final)"}
    ideas = average.rename(names).loc[list(names.values())].rename_axis("model").reset_index(name="error")
    ideas["label"] = ideas["error"].map("{:.2f}%".format)
    base = alt.Chart(ideas).encode(
        alt.Y("model:N", sort=None, title=None, axis=alt.Axis(labelLimit=260, labelFontSize=13, ticks=False, domain=False)),
        alt.X("error:Q", axis=None, scale=alt.Scale(domain=[0, 2.8])))
    bar = base.mark_bar(height=22, cornerRadiusEnd=4).encode(
        color=alt.condition(alt.datum.model == names[FINAL], alt.value(GREEN), alt.value(GRAY)),
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("error:Q", title="Error (%)", format=".2f")])
    st.altair_chart((bar + base.mark_text(align="left", dx=6, fontSize=13, color=INK).encode(text="label:N")).properties(height=210))

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Predicted and real prices")
        points = tests.sample(2000, random_state=0)
        limit = [0, float(points["posted_rate"].max())]
        scatter = alt.Chart(points).mark_circle(size=28, color=GREEN, opacity=0.35).encode(
            alt.X("posted_rate:Q", title="Real rate ($)", scale=alt.Scale(domain=limit)),
            alt.Y("predicted_rate:Q", title="Predicted rate ($)", scale=alt.Scale(domain=limit)),
            tooltip=[alt.Tooltip("load_id:N", title="Load"), alt.Tooltip("posted_rate:Q", title="Real", format="$,.0f"),
                     alt.Tooltip("predicted_rate:Q", title="Predicted", format="$,.0f")])
        st.altair_chart(scatter.properties(height=320))
        st.caption("2,000 test loads picked at random.")
    with right:
        st.subheader("Size of the errors")
        counts, edges = np.histogram(tests["error"].clip(-6, 6), bins=np.arange(-6, 6.5, 0.5))
        shares = pd.DataFrame({"from": edges[:-1], "to": edges[1:], "share": counts / len(tests)})
        histogram = alt.Chart(shares).mark_bar(color=GREEN, stroke="white", strokeWidth=1).encode(
            alt.X("from:Q", title="Error (%): below 0, the model was too low", bin="binned"), alt.X2("to:Q"),
            alt.Y("share:Q", title="Share of loads", axis=alt.Axis(format="%")),
            tooltip=[alt.Tooltip("from:Q", title="From (%)"), alt.Tooltip("to:Q", title="To (%)"), alt.Tooltip("share:Q", title="Share", format=".1%")])
        st.altair_chart(histogram.properties(height=320))


def page_findings():
    st.title("Four findings shaped the model")
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("quote_signal is a trap")
        st.write("It follows the rate in some months and reverses in others. In November and December, the months to predict, it tells nothing. The model ignores it.")
        st.image("report/quote_signal.png", caption="Correlation between quote_signal and the predicted rate per mile")
    with right:
        st.subheader("Rates climb at the end of each quarter")
        st.write("They rise through March, June and September, then drop back on the first day of the next month. December should do the same.")
        st.image("report/rate_level.png", caption="Rate for a comparable load, without market index effects")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("The market index jumped three times")
        st.write("On 16 April, 25 July and 3 October. Rates react more to these jumps than to its ordinary moves.")
        market = get_pricer().market["market_index"].rolling(7, center=True).mean().dropna().reset_index()
        line = alt.Chart(market).mark_line(color=GREEN, strokeWidth=2).encode(
            alt.X("date:T", title=None, axis=alt.Axis(format="%b", tickCount="month")), alt.Y("market_index:Q", title="Market index", scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("date:T", title="Date", format="%d %B"), alt.Tooltip("market_index:Q", title="Index", format=".2f")])
        jumps = alt.Chart(pd.DataFrame({"date": pd.to_datetime(["2025-04-16", "2025-07-25", "2025-10-03"])})).mark_rule(color=ORANGE, strokeDash=[4, 4], strokeWidth=1.5).encode(x="date:T")
        st.altair_chart((line + jumps).properties(height=250))
        st.caption("7-day average. Dashed lines mark the jumps.")
    with right:
        st.subheader("Each lane has its own level")
        st.write("Some city pairs are always cheaper or dearer than similar ones. These are the ten largest adjustments.")
        effect = 100 * np.expm1(get_pricer().model.lane_effect_)
        top = effect.loc[effect.abs().nlargest(10).index].sort_values().reset_index(name="effect")
        top["lane"] = top["pickup"] + " to " + top["delivery"]
        st.altair_chart(alt.Chart(top).mark_bar(height=16).encode(
            alt.X("effect:Q", title="Adjustment (%)"), alt.Y("lane:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
            color=alt.condition("datum.effect < 0", alt.value(ORANGE), alt.value(GREEN)),
            tooltip=[alt.Tooltip("lane:N", title="Lane"), alt.Tooltip("effect:Q", title="Adjustment (%)", format="+.1f")]).properties(height=280))


def page_monitoring():
    pricer = get_pricer()
    checks = monthly_checks(pricer.model, pricer.loads)
    failed = failed_checks(checks)
    st.title("Is the new data still safe to use?")
    first = failed.index[failed["quote_signal correlation"]][0]
    st.write(f"Each month is compared with January to March. These checks need no real rates, so they work on the day new loads arrive. "
             f"They would have flagged quote_signal in {pd.Timestamp(2025, first, 1):%B}, its first bad month.")
    checks.index = failed.index = MONTHS
    marked = checks.map("{:.2f}".format).replace("-0.00", "0.00").where(~failed, lambda t: "⚠ " + t)
    st.dataframe(marked.style.apply(lambda _: np.where(failed, "background-color:#FBE3D6;color:#7A2E05;font-weight:600", ""), axis=None),
                 height=457)
    st.caption("⚠ marks a change above the limit: " + ", ".join(f"{name} {limit:g}" for name, limit in LIMITS.items()) + ".")

    st.subheader("Error of the model, month by month")
    _, tests = get_backtest()
    tests = tests[~tests["corrupted"]]
    monthly = tests["error"].abs().groupby(tests["date"].dt.strftime("%b"), sort=False).mean().rename_axis("month").reset_index()
    st.altair_chart(alt.Chart(monthly).mark_line(color=GREEN, strokeWidth=2, point=alt.OverlayMarkDef(size=70, color=GREEN)).encode(
        alt.X("month:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)), alt.Y("error:Q", title="Average error (%)", scale=alt.Scale(domain=[0, 2])),
        tooltip=[alt.Tooltip("month:N", title="Month"), alt.Tooltip("error:Q", title="Error (%)", format=".2f")]).properties(height=220))
    st.caption("Measured on months the model had not seen.")


st.navigation([
    st.Page(page_price, title="Price a load", icon=":material/local_shipping:", default=True),
    st.Page(page_file, title="Price a file", icon=":material/upload_file:", url_path="file"),
    st.Page(page_results, title="Results", icon=":material/target:", url_path="results"),
    st.Page(page_findings, title="Findings", icon=":material/search:", url_path="findings"),
    st.Page(page_monitoring, title="Monitoring", icon=":material/monitoring:", url_path="monitoring"),
], position="top").run()
