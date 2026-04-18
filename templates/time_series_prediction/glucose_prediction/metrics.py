"""
metrics.py - Evaluation metrics for glucose prediction.

Comprehensive evaluation metrics combining standard regression measures
(MSE / RMSE / MAE / MAPE / R^2 / correlation) with clinical glucose
metrics: Time-In-Range (TIR) at hypo / normal / hyper thresholds,
clinically-accurate prediction percentage (within 15% or 15 mg/dL), and a
simplified Clarke Error Grid Zone-A / Zone-B analysis.

Key Classes:
    GlucoseMetrics                - Stateful metric accumulator + summary.

Key Functions:
    evaluate_patient_predictions  - Per-patient metric computation.
    aggregate_patient_metrics     - Mean / std / median across patients.

Dependencies:
    torch, numpy, scikit-learn, matplotlib
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from flockit_logger import get_logger

logger = get_logger(__name__)


class GlucoseMetrics:
    """
    Comprehensive metrics for glucose prediction evaluation.

    This class provides various metrics commonly used in glucose prediction
    including clinical metrics and standard regression metrics.
    """

    def __init__(self):
        """Initialize the metrics calculator."""
        self.reset()

    def reset(self) -> None:
        """Reset all stored predictions and targets."""
        self.predictions = []
        self.targets = []

    def update(self, predictions: torch.Tensor, targets: torch.Tensor) -> None:
        """
        Update the metrics with new predictions and targets.

        Args:
            predictions: Model predictions
            targets: Ground truth targets
        """
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.detach().cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.detach().cpu().numpy()

        predictions = predictions.flatten()
        targets = targets.flatten()

        self.predictions.extend(predictions)
        self.targets.extend(targets)

    def compute_basic_metrics(self) -> dict[str, float]:
        """
        Compute basic regression metrics.

        Returns:
            Dictionary containing basic metrics
        """
        if not self.predictions or not self.targets:
            logger.warning("No predictions or targets available for metric computation")
            return {}

        preds = np.array(self.predictions)
        targets = np.array(self.targets)

        metrics = {
            'mse': mean_squared_error(targets, preds),
            'rmse': np.sqrt(mean_squared_error(targets, preds)),
            'mae': mean_absolute_error(targets, preds),
            'mape': self._compute_mape(targets, preds),
            'r2': r2_score(targets, preds),
            'correlation': np.corrcoef(targets, preds)[0, 1] if len(targets) > 1 else 0.0
        }

        return metrics

    def compute_clinical_metrics(self) -> dict[str, float]:
        """
        Compute glucose-specific clinical metrics.

        Returns:
            Dictionary containing clinical metrics
        """
        if not self.predictions or not self.targets:
            logger.warning("No predictions or targets available for clinical metric computation")
            return {}

        preds = np.array(self.predictions)
        targets = np.array(self.targets)

        # Clinical glucose ranges (mg/dL)
        hypoglycemic_threshold = 70
        normal_low = 70
        normal_high = 140
        hyperglycemic_threshold = 180

        # Time in Range (TIR) - percentage of values in normal range
        tir_actual = np.mean((targets >= normal_low) & (targets <= normal_high)) * 100
        tir_predicted = np.mean((preds >= normal_low) & (preds <= normal_high)) * 100

        # Time in hypoglycemia
        tir_hypo_actual = np.mean(targets < hypoglycemic_threshold) * 100
        tir_hypo_predicted = np.mean(preds < hypoglycemic_threshold) * 100

        # Time in hyperglycemia
        tir_hyper_actual = np.mean(targets > hyperglycemic_threshold) * 100
        tir_hyper_predicted = np.mean(preds > hyperglycemic_threshold) * 100

        # Clinically Accurate Predictions
        # Prediction is clinically accurate if error is within 15% or 15mg/dL
        valid_mask = targets != 0
        if np.any(valid_mask):
            relative_error = np.where(
                valid_mask,
                np.abs((preds - targets) / targets) * 100,
                np.inf,
            )
        else:
            relative_error = np.full_like(targets, np.inf, dtype=np.float64)
        absolute_error = np.abs(preds - targets)
        clinically_accurate = np.mean(
            (relative_error <= 15) | (absolute_error <= 15)
        ) * 100

        # Clarke Error Grid Analysis (simplified)
        clarke_a, clarke_b = self._clarke_error_grid_analysis(targets, preds)

        clinical_metrics = {
            'tir_actual': tir_actual,
            'tir_predicted': tir_predicted,
            'tir_difference': abs(tir_actual - tir_predicted),
            'tir_hypo_actual': tir_hypo_actual,
            'tir_hypo_predicted': tir_hypo_predicted,
            'tir_hyper_actual': tir_hyper_actual,
            'tir_hyper_predicted': tir_hyper_predicted,
            'clinically_accurate_percent': clinically_accurate,
            'clarke_a_percent': clarke_a * 100,
            'clarke_a_b_percent': (clarke_a + clarke_b) * 100
        }

        return clinical_metrics

    def compute_all_metrics(self) -> dict[str, float]:
        """
        Compute all available metrics.

        Returns:
            Dictionary containing all metrics
        """
        basic_metrics = self.compute_basic_metrics()
        clinical_metrics = self.compute_clinical_metrics()

        all_metrics = {**basic_metrics, **clinical_metrics}
        return all_metrics

    def _compute_mape(self, targets: np.ndarray, predictions: np.ndarray) -> float:
        """
        Compute Mean Absolute Percentage Error.

        Args:
            targets: Ground truth values
            predictions: Predicted values

        Returns:
            MAPE value
        """
        # Avoid division by zero
        mask = targets != 0
        if not mask.any():
            return float('inf')

        return np.mean(np.abs((targets[mask] - predictions[mask]) / targets[mask])) * 100

    def _clarke_error_grid_analysis(self, targets: np.ndarray, predictions: np.ndarray) -> tuple[float, float]:
        """
        Simplified Clarke Error Grid Analysis.

        Args:
            targets: Ground truth values
            predictions: Predicted values

        Returns:
            Tuple of (zone_a_percentage, zone_b_percentage)
        """
        zone_a = 0
        zone_b = 0
        total = len(targets)

        for i in range(total):
            ref, pred = targets[i], predictions[i]

            # Zone A: Clinically acceptable
            if (ref <= 70 and pred <= 70) or \
               (ref >= 180 and pred >= 180) or \
               (abs(pred - ref) <= 0.2 * ref):
                zone_a += 1
            # Zone B: Benign errors
            elif (ref <= 70 and pred <= 180) or \
                 (ref >= 180 and pred >= 70) or \
                 (abs(pred - ref) <= 0.3 * ref):
                zone_b += 1

        return zone_a / total, zone_b / total

    def plot_predictions_vs_targets(self, save_path: str | None = None) -> None:
        """
        Create a scatter plot of predictions vs targets.

        Args:
            save_path: Optional path to save the plot
        """
        if not self.predictions or not self.targets:
            logger.warning("No data available for plotting")
            return

        preds = np.array(self.predictions)
        targets = np.array(self.targets)

        plt.figure(figsize=(10, 8))
        plt.scatter(targets, preds, alpha=0.6, s=20)

        min_val = min(min(targets), min(preds))
        max_val = max(max(targets), max(preds))
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')

        # Add clinical zones
        plt.axhline(y=70, color='orange', linestyle=':', alpha=0.7, label='Hypoglycemia Threshold')
        plt.axhline(y=180, color='red', linestyle=':', alpha=0.7, label='Hyperglycemia Threshold')
        plt.axvline(x=70, color='orange', linestyle=':', alpha=0.7)
        plt.axvline(x=180, color='red', linestyle=':', alpha=0.7)

        plt.xlabel('Actual Glucose (mg/dL)')
        plt.ylabel('Predicted Glucose (mg/dL)')
        plt.title('Glucose Prediction: Actual vs Predicted')
        plt.legend()
        plt.grid(True, alpha=0.3)

        metrics = self.compute_basic_metrics()
        metrics_text = f"RMSE: {metrics.get('rmse', 0):.2f}\nMAE: {metrics.get('mae', 0):.2f}\nR²: {metrics.get('r2', 0):.3f}"
        plt.text(0.05, 0.95, metrics_text, transform=plt.gca().transAxes,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")

        plt.close()

    def print_summary(self) -> None:
        """Log a comprehensive summary of all metrics."""
        if not self.predictions or not self.targets:
            logger.warning("No data available for summary")
            return

        all_metrics = self.compute_all_metrics()

        logger.info("=" * 60)
        logger.info("GLUCOSE PREDICTION METRICS SUMMARY")
        logger.info("=" * 60)
        logger.info("Basic Regression Metrics: RMSE=%.4f, MAE=%.4f, MAPE=%.2f%%, R²=%.4f, Correlation=%.4f",
                    all_metrics.get("rmse", 0), all_metrics.get("mae", 0), all_metrics.get("mape", 0),
                    all_metrics.get("r2", 0), all_metrics.get("correlation", 0))
        logger.info("Clinical Metrics: TIR(actual)=%.1f%%, TIR(pred)=%.1f%%, TIR diff=%.1f%%, "
                    "Clinically accurate=%.1f%%, Clarke A=%.1f%%, Clarke A+B=%.1f%%",
                    all_metrics.get("tir_actual", 0), all_metrics.get("tir_predicted", 0),
                    all_metrics.get("tir_difference", 0), all_metrics.get("clinically_accurate_percent", 0),
                    all_metrics.get("clarke_a_percent", 0), all_metrics.get("clarke_a_b_percent", 0))
        logger.info("Hypoglycemia: actual=%.1f%%, predicted=%.1f%%",
                    all_metrics.get("tir_hypo_actual", 0), all_metrics.get("tir_hypo_predicted", 0))
        logger.info("Hyperglycemia: actual=%.1f%%, predicted=%.1f%%",
                    all_metrics.get("tir_hyper_actual", 0), all_metrics.get("tir_hyper_predicted", 0))
        logger.info("Dataset: %d samples, actual range %.1f-%.1f, predicted range %.1f-%.1f",
                    len(self.predictions), np.min(self.targets), np.max(self.targets),
                    np.min(self.predictions), np.max(self.predictions))
        logger.info("=" * 60)


def evaluate_patient_predictions(
    predictions_dict: dict[str, np.ndarray],
    targets_dict: dict[str, np.ndarray]
) -> dict[str, dict[str, float]]:
    """
    Evaluate predictions for multiple patients.

    Args:
        predictions_dict: Dictionary mapping patient IDs to predictions
        targets_dict: Dictionary mapping patient IDs to targets

    Returns:
        Dictionary mapping patient IDs to their metrics
    """
    patient_metrics = {}

    for patient_id in predictions_dict:
        if patient_id not in targets_dict:
            continue

        metrics_calculator = GlucoseMetrics()
        metrics_calculator.update(predictions_dict[patient_id], targets_dict[patient_id])

        patient_metrics[patient_id] = metrics_calculator.compute_all_metrics()

    return patient_metrics


def aggregate_patient_metrics(patient_metrics: dict[str, dict[str, float]]) -> dict[str, float]:
    """
    Aggregate metrics across all patients.

    Args:
        patient_metrics: Dictionary mapping patient IDs to their metrics

    Returns:
        Dictionary with aggregated metrics
    """
    if not patient_metrics:
        return {}

    metric_names = set()
    for metrics in patient_metrics.values():
        metric_names.update(metrics.keys())

    aggregated = {}
    for metric_name in metric_names:
        values = [metrics.get(metric_name, 0) for metrics in patient_metrics.values()
                 if metric_name in metrics]
        if values:
            aggregated[f"{metric_name}_mean"] = np.mean(values)
            aggregated[f"{metric_name}_std"] = np.std(values)
            aggregated[f"{metric_name}_median"] = np.median(values)

    return aggregated
