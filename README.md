# Electricity Consumption Prediction System

A modular, end-to-end machine learning project that estimates the next hour's household electricity consumption in kWh from the UCI Individual Household Electric Power Consumption time series. It compares Linear Regression, Random Forest, and XGBoost using chronological validation, then serves the selected trained model in a Streamlit dashboard.

## Problem Statement

Given minute-level household measurements and historical electricity usage, predict the energy consumed during the next hour. The prediction is made at the end of the latest observed hour. Calendar fields for the forecast hour are known in advance; all consumption features use values observed no later than the current hour.

## Dataset

The project uses the official [UCI Individual Household Electric Power Consumption dataset](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption). It contains about 2.07 million one-minute readings from one household in Sceaux, France, from December 2006 through November 2010. The archive is licensed CC BY 4.0; cite Georges Hebrail and Alice Berard, UCI Machine Learning Repository, DOI [10.24432/C58K54](https://doi.org/10.24432/C58K54).

The training script attempts to download the official archive automatically. If that is unavailable, download the ZIP from the UCI page, extract `household_power_consumption.txt`, and put that file in `dataset/`.

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, XGBoost, Streamlit, and Joblib. No deep learning or neural networks are used.

## Preprocessing

- Reads only the timestamp fields and `Global_active_power` from the semicolon-delimited source; `?` is treated as missing.
- Converts dates in `dd/mm/yyyy` format and power readings to numeric values.
- Removes malformed timestamps, duplicate timestamps, negative or implausible (>20 kW) active-power readings, and rows without active power.
- Resamples valid one-minute kW readings to the hourly mean. Approximate hourly energy is `mean power (kW) x 1 hour`, numerically yielding kWh.
- Reindexes the hourly series and interpolates gaps of up to three hours by time. Remaining missing hours are removed before feature generation.

## Feature Engineering

Each row predicts consumption at $t+1$ using the forecast hour's hour, day, day of week, month, and weekend indicator; consumption lags at 1, 2, 24, and 168 hours; and trailing rolling means over 3 and 24 hours. Rolling windows include the current observed hour and never include the next-hour target. The target is the observed kWh shifted one hour forward.

## Algorithms and Evaluation

- Linear Regression (standardized feature pipeline).
- Random Forest Regressor (grid search over feature subsampling and leaf size).
- XGBoost Regressor (grid search over tree count and depth).

The supervised observations remain in chronological order: the first 70% is the training block, the next 15% is validation, and the final 15% is held out for testing. Hyperparameters for the tree models are selected with three-fold `TimeSeriesSplit` within the training block. The best algorithm is selected by validation MAE. MAE, MSE, RMSE, and R² are reported for each model on validation; the selected model is evaluated once on the final test block. No performance figures are fabricated; they appear only after a successful run on the UCI data.

Results from the included UCI run (kWh error metrics):

| Model | Validation MAE | Validation MSE | Validation RMSE | Validation R² |
|---|---:|---:|---:|---:|
| XGBoost | 0.3729 | 0.2887 | 0.5373 | 0.6364 |
| Random Forest | 0.3750 | 0.2954 | 0.5435 | 0.6280 |
| Linear Regression | 0.4271 | 0.3545 | 0.5954 | 0.5536 |

XGBoost was selected by validation MAE. Its single held-out final-test evaluation was MAE 0.3273, MSE 0.2203, RMSE 0.4693, and R² 0.5621. Full precision and run metadata are stored in `outputs/training_report.json`.

Training writes separate model files, a selected `best_model.joblib`, metadata, CSV comparisons and predictions, EDA charts, and a JSON report. Graph-specific observations are generated from the observed data in `outputs/graphs/eda_observations.md`.

## Installation

From the project directory in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use the venv interpreter directly with `\.venv\Scripts\python.exe` for the commands below.

## Execution

Train, download the dataset if necessary, create evaluation results, and generate graphs:

```powershell
python train.py
```

To skip the automatic download and use a dataset already placed in `dataset/`:

```powershell
python train.py --no-download
```

Launch the dashboard after training:

```powershell
python -m streamlit run app.py
```

Run the leakage and feature-alignment regression tests:

```powershell
python -m unittest discover -s tests -v
```

If the automatic download fails, download and extract the UCI ZIP into `dataset/`, then rerun the training command. The expected raw path is `dataset/household_power_consumption.txt`.

## Dashboard

The Streamlit app includes a household overview, historical analysis, model comparison, and a real next-hour forecast from the saved model. It does not show a prediction if the dataset or trained artifacts are missing.

## Public Deployment

The dashboard can be deployed from a GitHub repository to [Streamlit Community Cloud](https://share.streamlit.io/), using `app.py` as the entrypoint. Include the UCI-derived deployment assets selected in `.gitignore`; the raw UCI text file, `.venv`, and `data/` household readings remain excluded. After pushing the repository, create an app in Community Cloud, select the repository's branch and `app.py`, and deploy. Community Cloud will install dependencies from `requirements.txt`.

## Using Your Own Household Data

Open **My Household** in the dashboard. You can upload a CSV, paste CSV rows, or add hourly readings one at a time. Use one row per hour, with consumption measured in kWh and these exact headers:

```csv
timestamp,consumption_kwh
```

Timestamps must be on the hour (for example `2026-01-15 14:00`). Short gaps of up to three hours are interpolated; longer gaps remain missing so they cannot silently shift lag features. Corrections at an existing timestamp replace that reading. The form requires at least 500 valid hourly readings before training; several months are recommended for a more representative personal model.

Choose **Train or retrain my household models** to compare the same three algorithms on your data with chronological splits. On a local run, the personalized model is saved under `models/household/` and readings under `data/household_hourly.csv`; both are excluded by `.gitignore`. On Community Cloud, both stay in the current browser session only and are never written to shared server files or exposed to other visitors. Download your readings before closing the session. This personal model does not replace the UCI demo model. After training, the page displays the next-hour forecast from your latest complete 168-hour history.

## Screenshots

Screenshots can be added here after launching the dashboard, for example `![Home dashboard](outputs/screenshots/home.png)`. They are intentionally not included as placeholders.

## Project Structure

```text
.
├── dataset/
├── notebooks/
├── src/
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── evaluation.py
│   ├── feature_engineering.py
│   ├── household_data.py
│   └── model_training.py
├── tests/
│   ├── test_feature_engineering.py
│   ├── test_household_data.py
│   └── test_household_app.py
├── models/
├── outputs/graphs/
├── app.py
├── train.py
├── requirements.txt
└── README.md
```

## Future Improvements

- Add prediction intervals and rolling-origin backtesting.
- Compare against seasonal naive baselines and tune the missing-hour interpolation policy.
- Add configurable forecast horizons and user-supplied data validation.
- Track model versions, data provenance, and drift in a repeatable deployment workflow.