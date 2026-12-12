"""Train, calibrate, evaluate, and report a reproducible experiment."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from calibrated_probability.calibration import PlattScaler
from calibrated_probability.data import load_dataset, split_dataset
from calibrated_probability.evaluation import evaluate_probabilities
from calibrated_probability.reporting import save_comparison_plot, write_report


def positive_class_probabilities(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Return probabilities for the model's positive class (label 1)."""
    positive_index = np.flatnonzero(model.classes_ == 1)
    if positive_index.size != 1:
        raise ValueError("The fitted model must contain the positive class label 1.")
    return model.predict_proba(features)[:, positive_index[0]]


def run_experiment(
    output_dir: str | Path = "outputs",
    random_state: int = 42,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Run the experiment and save metrics, predictions, charts, and report."""
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1.")

    features, target = load_dataset()
    splits = split_dataset(features, target, random_state=random_state)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    models: dict[str, Pipeline] = {
        "Logistic Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=2000, random_state=random_state)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=2,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    all_predictions: dict[str, dict[str, np.ndarray]] = {}
    metric_rows: list[dict[str, float | str]] = []
    test_predictions = pd.DataFrame(
        {
            "actual_malignant": splits.y_test.to_numpy(),
        },
        index=splits.y_test.index,
    )

    for model_name, model in models.items():
        model.fit(splits.X_train, splits.y_train)
        calibration_probabilities = positive_class_probabilities(
            model, splits.X_calibration
        )
        test_probabilities = positive_class_probabilities(model, splits.X_test)
        calibrator = PlattScaler().fit(
            calibration_probabilities,
            splits.y_calibration.to_numpy(),
        )
        calibrated_probabilities = calibrator.predict(test_probabilities)

        variants = {
            "Uncalibrated": test_probabilities,
            "Calibrated": calibrated_probabilities,
        }
        all_predictions[model_name] = variants
        for variant, probabilities in variants.items():
            metric_rows.append(
                {
                    "model": model_name,
                    "probability_estimate": variant,
                    **evaluate_probabilities(splits.y_test, probabilities, n_bins=n_bins),
                }
            )
            test_predictions[
                f"{model_name.lower().replace(' ', '_')}_{variant.lower()}_probability"
            ] = probabilities

    metrics = pd.DataFrame(metric_rows).set_index(["model", "probability_estimate"])
    metrics.index.names = ["model", "probability_estimate"]
    metrics.to_csv(output_path / "metrics.csv")
    test_predictions.to_csv(output_path / "test_predictions.csv", index_label="row_id")
    save_comparison_plot(
        splits.y_test.to_numpy(),
        all_predictions,
        metrics,
        output_path / "calibration_comparison.png",
        n_bins=n_bins,
    )
    write_report(
        metrics,
        output_path / "report.md",
        split_sizes={
            "train": len(splits.y_train),
            "calibration": len(splits.y_calibration),
            "test": len(splits.y_test),
        },
        missing_values=int(features.isna().sum().sum()),
        n_features=features.shape[1],
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and compare calibrated breast cancer risk classifiers."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for metrics, predictions, chart, and report (default: outputs).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for splitting and model training (default: 42).",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=10,
        help="Number of probability bins for ECE and reliability diagrams (default: 10).",
    )
    args = parser.parse_args()

    metrics = run_experiment(args.output_dir, random_state=args.seed, n_bins=args.bins)
    print(metrics.to_string(float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved experiment outputs to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
