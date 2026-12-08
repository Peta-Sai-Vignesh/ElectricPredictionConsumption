"""Streamlit dashboard for trained electricity consumption models."""

from __future__ import annotations

import io
import os
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.data_preprocessing import RAW_FILENAME, load_hourly_consumption
from src.feature_engineering import create_latest_prediction_row, create_supervised_data
from src.household_data import (
    is_public_cloud_request,
    load_saved_household_readings,
    merge_household_readings,
    normalize_household_readings,
    save_household_readings,
)
from src.model_training import train_and_compare

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
GRAPH_DIR = OUTPUT_DIR / "graphs"
HOUSEHOLD_DATA_PATH = ROOT / "data" / "household_hourly.csv"
HOUSEHOLD_MODEL_DIR = MODEL_DIR / "household"
HOUSEHOLD_COMPARISON_PATH = OUTPUT_DIR / "household_model_comparison.csv"
MIN_HOUSEHOLD_HOURS = 500

st.set_page_config(page_title="Electricity Consumption | Forecasting", page_icon="⚡", layout="wide")
IS_PUBLIC_CLOUD = is_public_cloud_request(
    st.context.url, os.environ.get("IS_STREAMLIT_CLOUD")
)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; letter-spacing: 0; }
    .block-container { padding-top: 2rem; max-width: 1440px; }
    .hero { border-left: 5px solid #e76f51; padding: 0.15rem 0 0.15rem 1rem; margin-bottom: 1.2rem; }
    .hero p { color: #53636b; margin: 0; }
    [data-testid="stMetric"] { background: #f2f6f4; border: 1px solid #dce5df; border-radius: 6px; padding: 14px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_hourly() -> pd.Series:
    csv_path = OUTPUT_DIR / "hourly_consumption.csv"
    if csv_path.exists():
        frame = pd.read_csv(csv_path, parse_dates=["timestamp"], index_col="timestamp")
        series = frame.iloc[:, 0].astype(float)
        series.name = "consumption_kwh"
        return series
    return load_hourly_consumption(ROOT / "dataset" / RAW_FILENAME)[0]


@st.cache_resource(show_spinner=False)
def load_artifacts() -> tuple[object, dict]:
    model_path = MODEL_DIR / "best_model.joblib"
    metadata_path = MODEL_DIR / "model_metadata.joblib"
    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("Trained artifacts are missing. Run `python train.py` first.")
    return joblib.load(model_path), joblib.load(metadata_path)


def store_household_readings(incoming: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    existing = st.session_state["household_hourly"]
    combined, summary = merge_household_readings(existing, incoming)
    if not IS_PUBLIC_CLOUD:
        save_household_readings(combined, HOUSEHOLD_DATA_PATH)
    st.session_state["household_hourly"] = combined
    return combined, summary


def show_consumption_trend(series: pd.Series, title: str) -> None:
    figure, axis = plt.subplots(figsize=(12, 3.8))
    series.plot(ax=axis, color="#2a7f72", linewidth=0.9)
    axis.set(title=title, ylabel="kWh", xlabel="")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    st.pyplot(
        figure,
        width="stretch",
        alt=f"{title}, electricity consumption in kWh over time",
    )
    plt.close(figure)


st.title("Electricity Consumption Prediction System")
st.markdown(
    '<div class="hero"><p>Explore household energy patterns and forecast the next hour from the selected history.</p></div>',
    unsafe_allow_html=True,
)

page = st.sidebar.radio(
    "Workspace",
    ["Home Dashboard", "Historical Analysis", "Model Comparison", "Electricity Prediction", "My Household"],
    key="workspace_nav",
)
st.sidebar.caption(
    "Household readings stay in this browser session"
    if page == "My Household" and IS_PUBLIC_CLOUD
    else "Your household readings are stored locally"
    if page == "My Household"
    else "UCI Individual Household Electric Power Consumption"
)

try:
    hourly = load_hourly()
except Exception as error:
    if page != "My Household":
        st.error(f"Dataset is unavailable: {error}")
        st.info("Place the official household_power_consumption.txt file in dataset/, then run python train.py.")
        st.stop()
    hourly = pd.Series(dtype=float, name="consumption_kwh")

try:
    best_model, metadata = load_artifacts()
except Exception as error:
    if page != "My Household":
        st.warning(str(error))
        st.stop()
    best_model, metadata = None, {}

if page == "Home Dashboard":
    st.subheader("Household overview")
    first, second = st.columns(2)
    first.metric("Hourly average", f"{hourly.mean():.3f} kWh")
    second.metric("Maximum hour", f"{hourly.max():.3f} kWh")
    third, fourth = st.columns(2)
    third.metric("Observed hours", f"{len(hourly):,}")
    fourth.metric("Selected model", metadata["best_model_name"])
    st.caption(f"Coverage: {hourly.index.min():%d %b %Y} to {hourly.index.max():%d %b %Y} · hourly mean power is used as approximate kWh.")
    st.subheader("Consumption timeline")
    show_consumption_trend(hourly.resample("D").mean(), "Daily mean electricity consumption")
    st.subheader("Validation performance")
    comparison_path = OUTPUT_DIR / "model_comparison.csv"
    if comparison_path.exists():
        st.dataframe(
            pd.read_csv(comparison_path).set_index("model"),
            width="stretch",
            alt="Validation errors and R2 scores for the three forecasting models",
        )
    st.caption("The final test set is held out from model selection; its metrics are available in outputs/training_report.json.")

elif page == "Historical Analysis":
    st.subheader("Historical analysis")
    tabs = st.tabs(["Trend", "Hourly", "Daily", "Monthly", "Distribution", "Correlation", "High / low"])
    graph_files = [
        "consumption_over_time.png", "hourly_pattern.png", "daily_pattern.png",
        "monthly_pattern.png", "consumption_distribution.png", "correlation_heatmap.png",
        "high_low_periods.png",
    ]
    graph_alts = {
        "consumption_over_time.png": "Daily electricity consumption from December 2006 through November 2010",
        "hourly_pattern.png": "Average household consumption by hour, with evening usage highest",
        "daily_pattern.png": "Average household consumption across weekdays",
        "monthly_pattern.png": "Average household consumption by calendar month",
        "consumption_distribution.png": "Distribution of observed hourly household consumption",
        "correlation_heatmap.png": "Correlations between hourly consumption and calendar features",
        "high_low_periods.png": "Mean hourly consumption highlighting high and low periods",
    }
    for tab, filename in zip(tabs, graph_files):
        with tab:
            path = GRAPH_DIR / filename
            if path.exists():
                st.image(str(path), width="stretch", alt=graph_alts[filename])
            else:
                st.info("Run python train.py to generate this analysis from the UCI dataset.")
    observations_path = GRAPH_DIR / "eda_observations.md"
    if observations_path.exists():
        with st.expander("What the graphs show"):
            st.markdown(observations_path.read_text(encoding="utf-8"))

elif page == "Model Comparison":
    st.subheader("Model comparison")
    comparison_path = OUTPUT_DIR / "model_comparison.csv"
    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path).set_index("model")
        st.dataframe(
            comparison.style.format("{:.4f}"),
            width="stretch",
            alt="Validation MAE, MSE, RMSE, and R2 for each model",
        )
        st.markdown(f"**{metadata['best_model_name']} · final test set**")
        test_metrics = metadata["final_test_metrics"]
        metric_columns = st.columns(4)
        for column, metric_name in zip(metric_columns, ["MAE", "MSE", "RMSE", "R2"]):
            column.metric(metric_name, f"{test_metrics[metric_name]:.4f}")
        graph_path = GRAPH_DIR / "model_comparison.png"
        if graph_path.exists():
            st.image(str(graph_path), width="stretch")
        prediction_path = GRAPH_DIR / "validation_actual_vs_predicted.png"
        if prediction_path.exists():
            st.image(str(prediction_path), width="stretch")
        test_plot = GRAPH_DIR / "best_model_test_actual_vs_predicted.png"
        if test_plot.exists():
            st.image(str(test_plot), width="stretch")
        st.caption(f"Chosen using validation MAE: {metadata['best_model_name']}. Final test metrics were calculated once on the held-out final period.")
    else:
        st.info("Model comparison is not available yet. Run python train.py.")

elif page == "My Household":
    st.subheader("Your household readings")
    if IS_PUBLIC_CLOUD:
        st.caption(
            "Add hourly energy readings in kWh. On this public app, your readings stay only in this browser session and are not written to shared server files. Download them before closing the session."
        )
    else:
        st.caption(
            "Add hourly energy readings in kWh. Your readings and personalized models are stored locally and are not used to replace the UCI demo model."
        )
    if "household_hourly" not in st.session_state:
        if IS_PUBLIC_CLOUD:
            st.session_state["household_hourly"] = pd.Series(
                dtype=float, name="consumption_kwh"
            )
        else:
            try:
                st.session_state["household_hourly"] = load_saved_household_readings(
                    HOUSEHOLD_DATA_PATH
                )
            except Exception as error:
                st.error(f"Could not load the saved household file: {error}")
                st.stop()

    input_method = st.segmented_control(
        "Add household history",
        ["Upload CSV", "Paste CSV", "Single reading"],
        default="Upload CSV",
        key="household_input_mode",
    )

    if input_method == "Upload CSV":
        uploaded_file = st.file_uploader(
            "Upload hourly readings CSV",
            type="csv",
            max_upload_size=25,
            key="household_csv_upload",
            help="CSV columns must be timestamp and consumption_kwh, with one row per hour.",
        )
        if uploaded_file is not None:
            try:
                incoming, import_summary = normalize_household_readings(pd.read_csv(uploaded_file))
                st.caption(
                    f"Valid rows: {import_summary['valid_hourly_readings']:,} · "
                    f"interpolated short gaps: {import_summary['short_hour_gaps_interpolated']:,} · "
                    f"long gaps kept missing: {import_summary['long_gap_hours_left_missing']:,}"
                )
                preview = incoming.tail(8).to_frame()
                st.dataframe(
                    preview,
                    width="stretch",
                    alt="Preview of the latest uploaded hourly household readings",
                )
                if st.button("Add uploaded readings", key="merge_household_upload", type="primary"):
                    household_series, _ = store_household_readings(incoming)
                    destination = "this browser session" if IS_PUBLIC_CLOUD else "locally"
                    st.success(
                        f"Added {household_series.count():,} valid hourly readings {destination}."
                    )
            except Exception as error:
                st.error(f"Could not read this household CSV: {error}")

    elif input_method == "Paste CSV":
        st.caption("Paste one hourly reading per row. Required headers: timestamp, consumption_kwh.")
        with st.form("paste_household_csv"):
            pasted_csv = st.text_area(
                "Household readings CSV",
                height=180,
                placeholder="timestamp,consumption_kwh",
                key="pasted_household_csv",
            )
            paste_submitted = st.form_submit_button("Add pasted readings", type="primary")
        if paste_submitted:
            try:
                if not pasted_csv.strip():
                    raise ValueError("Paste at least one timestamp and kWh reading.")
                incoming, import_summary = normalize_household_readings(
                    pd.read_csv(io.StringIO(pasted_csv))
                )
                household_series, _ = store_household_readings(incoming)
                destination = "this browser session" if IS_PUBLIC_CLOUD else "locally"
                st.success(
                    f"Added readings. {household_series.count():,} valid hourly readings are available in {destination}; "
                    f"{import_summary['invalid_rows_removed']:,} invalid input rows were skipped."
                )
            except Exception as error:
                st.error(f"Could not add the pasted readings: {error}")

    else:
        latest_timestamp = st.session_state["household_hourly"].last_valid_index()
        default_timestamp = (
            latest_timestamp + timedelta(hours=1)
            if latest_timestamp is not None
            else datetime.now().replace(minute=0, second=0, microsecond=0)
        )
        with st.form("manual_household_reading"):
            timestamp_column, consumption_column = st.columns(2, vertical_alignment="bottom")
            with timestamp_column:
                reading_timestamp = st.datetime_input(
                    "Reading hour",
                    value=default_timestamp,
                    step=3600,
                    format="YYYY-MM-DD",
                    key="manual_household_timestamp",
                )
            with consumption_column:
                reading_kwh = st.number_input(
                    "Consumption (kWh)",
                    min_value=0.0,
                    max_value=1000.0,
                    value=0.0,
                    step=0.01,
                    key="manual_household_kwh",
                )
            reading_submitted = st.form_submit_button("Add hourly reading", type="primary")
        if reading_submitted:
            try:
                if reading_timestamp is None:
                    raise ValueError("Choose the hour for this reading.")
                incoming, _ = normalize_household_readings(
                    pd.DataFrame(
                        [{"timestamp": reading_timestamp, "consumption_kwh": reading_kwh}]
                    )
                )
                household_series, _ = store_household_readings(incoming)
                destination = "this browser session" if IS_PUBLIC_CLOUD else "locally"
                st.success(
                    f"Reading added {destination}. Total valid hours: {household_series.count():,}."
                )
            except Exception as error:
                st.error(f"Could not save this reading: {error}")

    household_series = st.session_state["household_hourly"]
    if not household_series.empty:
        st.subheader("Saved history")
        metric_columns = st.columns(3)
        metric_columns[0].metric("Valid hourly readings", f"{household_series.count():,}")
        metric_columns[1].metric("Average hourly energy", f"{household_series.mean():.3f} kWh")
        metric_columns[2].metric(
            "Latest reading", f"{household_series.last_valid_index():%Y-%m-%d %H:%M}"
        )
        st.dataframe(
            household_series.tail(24).to_frame(),
            width="stretch",
            alt="The latest 24 saved household consumption readings in kWh",
        )
        st.download_button(
            "Download household history",
            household_series.to_frame().to_csv(index_label="timestamp"),
            file_name="household_hourly_readings.csv",
            mime="text/csv",
            key="download_household_history",
        )
    else:
        st.info("Upload a CSV, paste hourly rows, or add readings one at a time to begin.")

    valid_hours = int(household_series.count())
    if valid_hours < MIN_HOUSEHOLD_HOURS:
        st.info(
            f"Add at least {MIN_HOUSEHOLD_HOURS:,} valid hourly readings before training. "
            "A few months of household history is preferable for a useful forecast."
        )
    elif st.button("Train or retrain my household models", type="primary", key="train_household_models"):
        try:
            household_features, household_target, household_target_times = create_supervised_data(
                household_series
            )
            with st.spinner("Training and validating household models in chronological order..."):
                fitted_models, validation_metrics, details = train_and_compare(
                    household_features,
                    household_target,
                    household_target_times,
                    HOUSEHOLD_MODEL_DIR,
                    persist_artifacts=not IS_PUBLIC_CLOUD,
                )
            household_metadata = details["metadata"]
            household_metadata["trained_through_timestamp"] = str(household_series.last_valid_index())
            if IS_PUBLIC_CLOUD:
                st.session_state["household_model"] = fitted_models["best"]
                st.session_state["household_model_metadata"] = household_metadata
                st.session_state["household_model_comparison"] = validation_metrics
            else:
                joblib.dump(household_metadata, HOUSEHOLD_MODEL_DIR / "model_metadata.joblib")
                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                validation_metrics.to_csv(HOUSEHOLD_COMPARISON_PATH, index=False)
            st.success(
                f"Personalized models trained. Best validation model: "
                f"{household_metadata['best_model_name']}."
            )
        except Exception as error:
            st.error(f"Household model training failed: {error}")

    if IS_PUBLIC_CLOUD:
        household_model = st.session_state.get("household_model")
        household_metadata = st.session_state.get("household_model_metadata")
        household_comparison = st.session_state.get("household_model_comparison")
    else:
        household_model_path = HOUSEHOLD_MODEL_DIR / "best_model.joblib"
        household_metadata_path = HOUSEHOLD_MODEL_DIR / "model_metadata.joblib"
        household_model = (
            joblib.load(household_model_path) if household_model_path.exists() else None
        )
        household_metadata = (
            joblib.load(household_metadata_path) if household_metadata_path.exists() else None
        )
        household_comparison = (
            pd.read_csv(HOUSEHOLD_COMPARISON_PATH)
            if HOUSEHOLD_COMPARISON_PATH.exists()
            else None
        )

    if household_model is not None and household_metadata is not None:
        trained_through = household_metadata.get("trained_through_timestamp")
        current_latest = str(household_series.last_valid_index())
        if trained_through != current_latest:
            st.warning("Your readings changed after the last training run. Retrain for the freshest household forecast.")
        if household_comparison is not None:
            st.subheader("Household model comparison")
            st.dataframe(
                household_comparison.set_index("model"),
                width="stretch",
                alt="Validation metrics for models trained on your household readings",
            )
        st.markdown(f"**{household_metadata['best_model_name']} · final test set**")
        household_test_metrics = household_metadata["final_test_metrics"]
        test_metric_columns = st.columns(4)
        for column, metric_name in zip(test_metric_columns, ["MAE", "MSE", "RMSE", "R2"]):
            column.metric(metric_name, f"{household_test_metrics[metric_name]:.4f}")
        try:
            personal_features, prediction_timestamp = create_latest_prediction_row(household_series)
            personal_prediction = float(household_model.predict(personal_features)[0])
            st.subheader("Your next-hour forecast")
            prediction_columns = st.columns(3)
            prediction_columns[0].metric("Predicted consumption", f"{personal_prediction:.3f} kWh")
            prediction_columns[1].metric("Forecast hour", prediction_timestamp.strftime("%Y-%m-%d %H:%M"))
            prediction_columns[2].metric("Model", household_metadata["best_model_name"])
        except Exception as error:
            available = "available" if IS_PUBLIC_CLOUD else "saved"
            st.info(f"Personalized model is {available}, but a forecast is unavailable: {error}")

else:
    st.subheader("Next-hour forecast")
    st.write("Forecast the hour immediately after the latest observed hourly record.")
    try:
        feature_row, prediction_time = create_latest_prediction_row(hourly)
        prediction = float(best_model.predict(feature_row)[0])
        left, right = st.columns([1, 1])
        left.metric("Predicted electricity consumption", f"{prediction:.3f} kWh")
        right.metric("Prediction timestamp", prediction_time.strftime("%d %b %Y, %H:%M"))
        st.caption(f"Model used: {metadata['best_model_name']} · Latest observation: {hourly.index[-1]:%d %b %Y, %H:%M}")
        show_consumption_trend(hourly.tail(48), "Latest 48 hourly observations")
    except Exception as error:
        st.error(f"Could not create a real next-hour forecast: {error}")