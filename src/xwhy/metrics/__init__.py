"""Metrics module for explanation quality, fidelity, and stability."""

from xwhy.metrics.graph import (
    attribution_accuracy,
    attribution_consistency,
    attribution_distribution_shift,
    attribution_faithfulness,
    attribution_fidelity,
    attribution_stability,
)
from xwhy.metrics.image import ImageCoverageMetrics
from xwhy.metrics.regression import RegressionMetricResult, RegressionMetrics
from xwhy.metrics.text import calculate_stability_score, calculate_token_auc

__all__: list[str] = [
    "ImageCoverageMetrics",
    "RegressionMetricResult",
    "RegressionMetrics",
    "attribution_accuracy",
    "attribution_consistency",
    "attribution_distribution_shift",
    "attribution_faithfulness",
    "attribution_fidelity",
    "attribution_stability",
    "calculate_stability_score",
    "calculate_token_auc",
]
