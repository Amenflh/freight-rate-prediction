# Freight rate prediction

Predicts the posted rate of 12,000 loads from November and December 2025, after training on 48,000 loads from January to October.

In backtests on two-month windows, the average error is **1.2%** of the rate, excluding the 1.4% of loads whose recorded rate is corrupted.

## Run it

Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python predict.py              # writes validation_predictions.csv and december_predictions.csv
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

## See the results

```bash
pip install -r requirements-app.txt
streamlit run app.py
```

The app prices one load or a whole file, checks a quote, and shows the test results, the data findings and the monthly data checks.

## Follow the model over time

```bash
python backtest.py             # validation results
python monitoring.py           # monthly data checks
python track.py                # log every model to MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db
python -m pytest               # tests, also run on GitHub at each push
```

`track.py` registers the newly trained model. It becomes the "champion" unless the current one has a lower test error.

## Files

| File | Content |
|---|---|
| `model.py` | Cleaning, features and the model |
| `predict.py` | Trains on all labeled loads and writes the predictions |
| `backtest.py` | Time-based validation and model comparison |
| `explore.py` | Figures used in the report |
| `app.py` | Interactive presentation |
| `pricing.py` | Prices new loads from city names |
| `monitoring.py` | Monthly checks on new data |
| `track.py` | MLflow tracking and model registry |
| `score.py` | Provided checker, unchanged |
| `report/report.pdf` | Report with the December chart |

## Main decisions

- **Validation follows time.** The loads to predict come after the training data, so each test trains on the past and scores the next two months.
- **`quote_signal` is not used.** It tracks the rate almost perfectly in some months, is reversed in others, and carries no information in November and December.
- **Rates climb in the last month of each quarter**, then drop back. December is such a month, so the model has a feature for it.
- **Sudden jumps in `market_index` get their own feature.** There are three, and rates react to them more than to ordinary moves of the index.
- **A ridge regression handles time**, because tree models cannot extend a trend past the training dates. Smooth curves describe the effect of distance, weight and location.
- **Each lane has its own small adjustment.** Some city pairs are always slightly cheaper or dearer than similar ones. Lanes with few loads get a smaller adjustment, and new lanes get none.
