"""Generation of visual comparisons and a results-backed experiment report."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve


def save_comparison_plot(
    outcomes: np.ndarray,
    predictions: dict[str, dict[str, np.ndarray]],
    metrics: pd.DataFrame,
    output_path: Path,
    n_bins: int,
) -> None:
    """Save reliability curves, score distributions, and ECE comparisons."""
    figure, (reliability_axis, distribution_axis, ece_axis) = plt.subplots(
        1, 3, figsize=(18, 5.5), constrained_layout=True
    )
    colors = {"Logistic Regression": "#2474b5", "Random Forest": "#e47727"}

    reliability_axis.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
    for model_name, variants in predictions.items():
        for variant, probabilities in variants.items():
            fraction_positive, mean_predicted = calibration_curve(
                outcomes,
                probabilities,
                n_bins=n_bins,
                strategy="uniform",
            )
            reliability_axis.plot(
                mean_predicted,
                fraction_positive,
                marker="o",
                color=colors[model_name],
                linestyle="-" if variant == "Calibrated" else ":",
                label=f"{model_name} ({variant.lower()})",
            )
    reliability_axis.set(
        title="Reliability diagram",
        xlabel="Mean predicted probability",
        ylabel="Observed fraction positive",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    reliability_axis.legend(fontsize=8, loc="best")
    reliability_axis.grid(alpha=0.2)

    for model_name, variants in predictions.items():
        for variant, probabilities in variants.items():
            distribution_axis.hist(
                probabilities,
                bins=np.linspace(0, 1, 21),
                alpha=0.35,
                density=True,
                color=colors[model_name],
                histtype="stepfilled" if variant == "Calibrated" else "step",
                linewidth=1.5,
                label=f"{model_name} ({variant.lower()})",
            )
    distribution_axis.set(
        title="Test-set probability distributions",
        xlabel="Predicted probability of malignancy",
        ylabel="Density",
        xlim=(0, 1),
    )
    distribution_axis.legend(fontsize=8, loc="best")
    distribution_axis.grid(alpha=0.2)

    model_names = list(predictions)
    positions = np.arange(len(model_names))
    width = 0.34
    raw_ece = [metrics.loc[(name, "Uncalibrated"), "ece"] for name in model_names]
    calibrated_ece = [metrics.loc[(name, "Calibrated"), "ece"] for name in model_names]
    ece_axis.bar(positions - width / 2, raw_ece, width, label="Uncalibrated", color="#777777")
    ece_axis.bar(
        positions + width / 2,
        calibrated_ece,
        width,
        label="Calibrated",
        color="#43a47a",
    )
    ece_axis.set(
        title="Expected calibration error (lower is better)",
        ylabel="ECE",
        xticks=positions,
        xticklabels=model_names,
    )
    ece_axis.legend(fontsize=8)
    ece_axis.grid(axis="y", alpha=0.2)

    figure.suptitle("Breast cancer risk probability calibration", fontsize=15)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def write_report(
    metrics: pd.DataFrame,
    output_path: Path,
    split_sizes: dict[str, int],
    missing_values: int,
    n_features: int,
) -> None:
    """Write a concise report whose measurements come from this experiment."""
    lines = [
        "# Calibrated probability experiment",
        "",
        "## Dataset and method",
        "",
        "The Wisconsin Diagnostic Breast Cancer dataset bundled with scikit-learn "
        "was used. The positive outcome is **malignant**. The dataset contains "
        f"{sum(split_sizes.values()):,} observations and "
        f"{n_features:,} numeric features. The source data has "
        f"{missing_values:,} missing feature values; median imputation is included "
        "in each model's preprocessing pipeline and is fitted on training data only.",
        "",
        f"Stratified split sizes: {split_sizes['train']:,} train, "
        f"{split_sizes['calibration']:,} calibration, and "
        f"{split_sizes['test']:,} test observations. Logistic Regression and "
        "Random Forest were fit on the training partition. Separate Platt sigmoid "
        "scalers were fit only on the calibration partition; all reported metrics "
        "below are measured on the untouched test partition.",
        "",
        "## Held-out results",
        "",
        "| Model | Probability estimate | Accuracy @ 0.5 | ROC-AUC | Brier (lower better) | "
        "Log loss (lower better) | ECE (lower better) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for (model_name, variant), row in metrics.iterrows():
        lines.append(
            f"| {model_name} | {variant} | {row['accuracy_at_0.5']:.3f} | "
            f"{row['roc_auc']:.3f} | {row['brier_score']:.3f} | "
            f"{row['log_loss']:.3f} | {row['ece']:.3f} |"
        )

    lines.extend(["", "## Findings", ""])
    for model_name in metrics.index.get_level_values("model").unique():
        raw = metrics.loc[(model_name, "Uncalibrated")]
        calibrated = metrics.loc[(model_name, "Calibrated")]
        ece_change = raw["ece"] - calibrated["ece"]
        brier_change = raw["brier_score"] - calibrated["brier_score"]
        if ece_change > 0:
            ece_summary = f"ECE fell by {ece_change:.3f}"
        elif ece_change < 0:
            ece_summary = f"ECE rose by {abs(ece_change):.3f}"
        else:
            ece_summary = "ECE was unchanged"
        brier_direction = "improved" if brier_change > 0 else "worsened or was unchanged"
        lines.append(
            f"- **{model_name}:** {ece_summary} after calibration; Brier score "
            f"{brier_direction} ({raw['brier_score']:.3f} to "
            f"{calibrated['brier_score']:.3f}). ROC-AUC changed from "
            f"{raw['roc_auc']:.3f} to {calibrated['roc_auc']:.3f}."
        )
    lines.extend(
        [
            "",
            "Calibration is not guaranteed to improve every metric on a finite "
            "test sample. Sigmoid calibration is a monotonic transformation, so "
            "ranking (ROC-AUC) is generally preserved while the probability scale "
            "is adjusted. Accuracy at a fixed 0.5 threshold can change.",
            "",
            "## Why calibrated probabilities matter",
            "",
            "A risk estimate of 0.20 should correspond to roughly one positive "
            "outcome in five comparable cases. Reliable probabilities help teams "
            "set decision thresholds according to the costs of false positives "
            "and false negatives, estimate expected workload or loss, and compare "
            "risk across populations. A calibrated score does not establish "
            "causality or clinical suitability; deployment requires external "
            "validation, monitoring, and domain review.",
            "",
            "## Visualizations",
            "",
            "See `calibration_comparison.png` for held-out reliability curves, "
            "probability distributions, and ECE comparisons. Points closer to the "
            "diagonal in the reliability diagram indicate better calibration.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")
