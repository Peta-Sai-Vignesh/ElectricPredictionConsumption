"""Run preprocessing, exploratory analysis, training, and final evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from src.data_preprocessing import RAW_FILENAME, download_dataset, load_hourly_consumption
from src.eda import generate_eda
from src.evaluation import save_actual_vs_predicted, save_model_comparison
from src.feature_engineering import create_supervised_data
from src.model_training import train_and_compare

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-download", action="store_true", help="Do not attempt the official UCI download."
    )
    args = parser.parse_args()
    dataset_path = ROOT / "dataset" / RAW_FILENAME
    graph_dir = ROOT / "outputs" / "graphs"

    if not dataset_path.exists() and not args.no_download:
        print("Dataset not found; attempting to download the official UCI archive...")
        try:
            dataset_path = download_dataset(dataset_path.parent)
        except Exception as error:
            raise SystemExit(
                f"Automatic download failed: {error}\n"
                f"Download {RAW_FILENAME} from https://archive.ics.uci.edu/static/public/235/"
                "individual+household+electric+power+consumption.zip, extract it, and place the .txt file in dataset/."
            ) from error

    hourly, preprocessing_summary = load_hourly_consumption(dataset_path)
    (ROOT / "outputs").mkdir(parents=True, exist_ok=True)
    hourly.to_csv(ROOT / "outputs" / "hourly_consumption.csv", index_label="timestamp")
    observations = generate_eda(hourly, graph_dir)
    features, target, target_times = create_supervised_data(hourly)
    models, validation_metrics, details = train_and_compare(
        features, target, target_times, ROOT / "models"
    )
    del models

    split = details["split"]
    best_key = details["metadata"]["best_model_key"]
    best_validation_prediction = details["validation_predictions"][best_key]
    save_model_comparison(validation_metrics, graph_dir)
    save_actual_vs_predicted(
        split["y_validation"].set_axis(split["validation_times"]),
        {key: value for key, value in details["validation_predictions"].items()},
        split["y_test"].set_axis(split["test_times"]),
        details["test_predictions"],
        graph_dir,
    )
    report = {
        "preprocessing": preprocessing_summary,
        "dataset_start": str(hourly.index.min()),
        "dataset_end": str(hourly.index.max()),
        "hourly_mean_kwh": float(hourly.mean()),
        "hourly_max_kwh": float(hourly.max()),
        "validation_metrics": validation_metrics.to_dict(orient="records"),
        "best_model": details["metadata"]["best_model_name"],
        "final_test_metrics": details["metadata"]["final_test_metrics"],
        "split_sizes": details["metadata"]["split_sizes"],
        "tuning_parameters": details["metadata"]["tuning_parameters"],
        "eda_observations": observations,
    }
    (ROOT / "outputs" / "training_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    joblib.dump(
        {"preprocessing": preprocessing_summary, "hourly_start": str(hourly.index.min()), "hourly_end": str(hourly.index.max())},
        ROOT / "models" / "dataset_metadata.joblib",
    )
    print("\nValidation comparison (lower MAE/RMSE is better):")
    print(validation_metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nBest model by validation MAE: {details['metadata']['best_model_name']}")
    print("Final test metrics (evaluated once for the selected model):")
    print(json.dumps(details["metadata"]["final_test_metrics"], indent=2))
    print(f"\nTraining complete. Report: {ROOT / 'outputs' / 'training_report.json'}")


if __name__ == "__main__":
    main()