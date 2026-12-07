"""Unit tests for tabular explainer implementation."""

import re
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from xwhy.core.config import TabularConfig
from xwhy.distance.types import DistanceType
from xwhy.explainers.tabular import TabularExplainer
from xwhy.models.tabular.adapter import TabularModelAdapter
from xwhy.surrogate.types import SurrogateType


@pytest.fixture
def mock_model() -> MagicMock:
    """Provide a mock model fixture with a predict method."""
    model = MagicMock()
    model.predict.return_value = np.array([0, 1, 0, 1, 0])
    return model


def test_tabular_explainer_init_invalid_mode(mock_model: MagicMock) -> None:
    """Ensure ValueError is raised when mode is invalid."""
    with pytest.raises(
        ValueError, match=re.escape("mode must be 'classification' or 'regression'.")
    ):
        TabularExplainer(model=mock_model, mode="invalid_mode")  # type: ignore[arg-type]


def test_tabular_explainer_init_with_custom_config(
    mock_model: MagicMock,
) -> None:
    """Verify initialization when a custom TabularConfig is provided."""
    config = TabularConfig(mode="regression", num_perturbations=10)
    explainer = TabularExplainer(model=mock_model, config=config)

    assert explainer.config == config
    assert isinstance(explainer.state.model, TabularModelAdapter)
    assert explainer.state.model.model == mock_model


@patch("xwhy.explainers.tabular.logger")
@patch("xwhy.explainers.tabular.calculate_distance")
@patch("xwhy.explainers.tabular.SurrogateTrainer")
@patch("xwhy.explainers.tabular.SurrogateFactory")
@patch("xwhy.explainers.tabular.RegressionMetrics")
@patch("xwhy.explainers.tabular.TabularXWhyResult")
def test_tabular_explainer_explain_classification_and_best_surrogate(
    mock_result_cls: MagicMock,
    mock_metrics_cls: MagicMock,
    mock_factory: MagicMock,
    mock_trainer: MagicMock,
    mock_calc_dist: MagicMock,
    mock_logger: MagicMock,
    mock_model: MagicMock,
) -> None:
    """Verify explain execution in classification mode with surrogate search.

    Tests normalization warning, bincount prediction aggregation, find_best
    surrogate search, classification y_pred thresholding, fidelity plot,
    and non-linear surrogate warnings.
    """
    mock_calc_dist.return_value = 0.1
    mock_trainer.find_best.return_value = (SurrogateType.LIME, 0.95)
    mock_trainer.compute_weights.return_value = np.array([1.0, 1.0])

    mock_surrogate = MagicMock()
    mock_surrogate.coefficients.return_value = np.array([0.1, 0.2])
    mock_surrogate.predict.return_value = np.array([0.3, 0.7])
    mock_factory.create.return_value = mock_surrogate

    explainer = TabularExplainer(
        model=mock_model,
        mode="classification",
        num_perturbations=2,
        num_distribution_samples=5,
        use_best_surrogate=True,
        validate_normalization=True,
    )

    unnormalized_instance = np.array([10.0, 10.0])
    feature_names = ["feat1", "feat2"]

    result = explainer.explain(
        instance=unnormalized_instance,
        feature_names=feature_names,
        fidelity_plot=True,
    )

    # Verify both warnings were triggered (Surrogate & Unnormalized)
    assert mock_logger.warning.call_count == 2

    mock_logger.warning.assert_any_call(
        "Using a non-linear surrogate model or enabling 'use_best_surrogate' "
        "can replace a black-box model with another complex model, "
        "sacrificing local interpretability. The scientific community highly "
        "recommends utilizing simple linear models (e.g., LIME, OLS) to guarantee "
        "transparent and additive feature attributions."
    )

    mock_logger.warning.assert_any_call(
        "Instance appears not normalized. Ensure you pass standardized data."
    )

    # Verify surrogate search and plot triggering
    mock_trainer.find_best.assert_called_once()
    mock_result_cls.assert_called_once()
    mock_result_cls.return_value.plot.assert_called_once_with(show=True)
    assert result == mock_result_cls.return_value


@patch("xwhy.explainers.tabular.logger")
def test_tabular_explainer_nonlinear_surrogate_warning(
    mock_logger: MagicMock,
    mock_model: MagicMock,
) -> None:
    """Verify warning is logged when explicitly using a non-linear surrogate."""
    _ = TabularExplainer(
        model=mock_model,
        mode="classification",
        surrogate_type=SurrogateType.RANDOMFOREST,
        use_best_surrogate=False,
    )

    mock_logger.warning.assert_called_once_with(
        "Using a non-linear surrogate model or enabling 'use_best_surrogate' "
        "can replace a black-box model with another complex model, "
        "sacrificing local interpretability. The scientific community highly "
        "recommends utilizing simple linear models (e.g., LIME, OLS) to guarantee "
        "transparent and additive feature attributions."
    )


@patch("xwhy.explainers.tabular.logger")
@patch("xwhy.explainers.tabular.calculate_distance")
@patch("xwhy.explainers.tabular.SurrogateTrainer")
@patch("xwhy.explainers.tabular.SurrogateFactory")
@patch("xwhy.explainers.tabular.RegressionMetrics")
@patch("xwhy.explainers.tabular.TabularXWhyResult")
def test_tabular_explainer_explain_regression_and_default_surrogate(
    mock_result_cls: MagicMock,
    mock_metrics_cls: MagicMock,
    mock_factory: MagicMock,
    mock_trainer: MagicMock,
    mock_calc_dist: MagicMock,
    mock_logger: MagicMock,
    mock_model: MagicMock,
) -> None:
    """Verify explain execution in regression mode with default surrogate.

    Tests normalized instance check, regression prediction aggregation, skipping
    find_best search, regression y_pred flattening, and missing feature names.
    """
    mock_model.predict.return_value = np.array([1.5, 2.5])
    mock_calc_dist.return_value = 0.2
    mock_trainer.compute_weights.return_value = np.array([1.0, 1.0])

    mock_surrogate = MagicMock()
    mock_surrogate.coefficients.return_value = np.array([0.5, -0.5])
    mock_surrogate.predict.return_value = np.array([1.2, 2.4])
    mock_factory.create.return_value = mock_surrogate

    explainer = TabularExplainer(
        model=mock_model,
        mode="regression",
        num_perturbations=2,
        num_distribution_samples=5,
        use_best_surrogate=False,
        validate_normalization=True,
    )

    normalized_instance = np.array([1.0, 2.0])

    result = explainer.explain(
        instance=normalized_instance,
        feature_names=None,
        fidelity_plot=False,
    )

    # Verify warning and surrogate search are skipped
    mock_logger.warning.assert_not_called()
    mock_trainer.find_best.assert_not_called()

    # Verify result creation and plot not rendered
    mock_result_cls.assert_called_once()
    mock_result_cls.return_value.plot.assert_not_called()
    assert result == mock_result_cls.return_value


@patch("xwhy.explainers.tabular.SurrogateTrainer")
@patch("xwhy.explainers.tabular.SurrogateFactory")
@patch("xwhy.explainers.tabular.RegressionMetrics")
@patch("xwhy.explainers.tabular.calculate_distance")
def test_tabular_explain_filters_non_finite_distances(
    mock_calc_dist: MagicMock,
    mock_metrics: MagicMock,
    mock_factory: MagicMock,
    mock_trainer: MagicMock,
) -> None:
    """Filter non-finite distances and train only on valid rows."""
    model = MagicMock()
    model.predict.return_value = np.array([0, 1, 0])

    explainer = TabularExplainer(
        model=model,
        num_perturbations=3,
        num_distribution_samples=5,
        use_best_surrogate=False,
        seed=42,
        validate_normalization=False,
        min_valid_ratio=0.5,
    )

    # Per-feature distances summed per perturbation (2 features):
    # pert0: 0.5+0.5=1.0 (finite), pert1: inf+0.5=inf, pert2: 1.5+1.5=3.0
    mock_calc_dist.side_effect = [0.5, 0.5, np.inf, 0.5, 1.5, 1.5] * 10

    mock_trainer.compute_weights.return_value = np.ones(2)
    mock_surrogate = MagicMock()
    mock_surrogate.coefficients.return_value = np.array([0.1, 0.2])
    mock_surrogate.predict.return_value = np.array([0.5, 0.6])
    mock_factory.create.return_value = mock_surrogate
    mock_metrics.calculate.return_value = MagicMock()

    instance = np.array([0.1, -0.2])
    result = explainer.explain(instance)

    distances = result.raw_data["distances"]
    assert len(distances) == 2
    assert np.all(np.isfinite(distances))
    assert np.allclose(sorted(distances), [1.0, 3.0])


@patch("xwhy.explainers.tabular.SurrogateTrainer")
@patch("xwhy.explainers.tabular.SurrogateFactory")
@patch("xwhy.explainers.tabular.RegressionMetrics")
@patch("xwhy.explainers.tabular.calculate_distance")
def test_tabular_explain_raises_when_all_distances_non_finite(
    mock_calc_dist: MagicMock,
    mock_metrics: MagicMock,
    mock_factory: MagicMock,
    mock_trainer: MagicMock,
) -> None:
    """Raise ValueError when every perturbation distance is non-finite."""
    model = MagicMock()
    model.predict.return_value = np.array([0, 1, 0])

    explainer = TabularExplainer(
        model=model,
        num_perturbations=2,
        num_distribution_samples=3,
        use_best_surrogate=False,
        seed=42,
        validate_normalization=False,
        min_valid_ratio=0.5,
    )

    mock_calc_dist.return_value = np.inf

    instance = np.array([0.0, 0.0])
    with pytest.raises(
        ValueError,
        match=re.escape("All perturbations failed (0 valid distances)"),
    ):
        explainer.explain(instance)


@patch("xwhy.explainers.tabular.SurrogateTrainer")
@patch("xwhy.explainers.tabular.SurrogateFactory")
@patch("xwhy.explainers.tabular.RegressionMetrics")
@patch("xwhy.explainers.tabular.calculate_distance")
@patch("xwhy.explainers.tabular.logger")
def test_tabular_explain_warns_on_low_valid_ratio(
    mock_logger: MagicMock,
    mock_calc_dist: MagicMock,
    mock_metrics: MagicMock,
    mock_factory: MagicMock,
    mock_trainer: MagicMock,
) -> None:
    """Log a warning when valid_ratio is below ``min_valid_ratio``."""
    model = MagicMock()
    model.predict.return_value = np.array([0, 1, 0])

    explainer = TabularExplainer(
        model=model,
        num_perturbations=3,
        num_distribution_samples=5,
        use_best_surrogate=False,
        seed=42,
        validate_normalization=False,
        min_valid_ratio=0.5,
    )

    # 1 finite of 3: pert0 finite, pert1+2 non-finite
    # 2 features each: f,f | inf,inf | inf,inf
    mock_calc_dist.side_effect = [0.5, 0.5, np.inf, np.inf, np.nan, np.nan] * 5

    mock_trainer.compute_weights.return_value = np.ones(1)
    mock_surrogate = MagicMock()
    mock_surrogate.coefficients.return_value = np.array([0.1, 0.2])
    mock_surrogate.predict.return_value = np.array([0.5])
    mock_factory.create.return_value = mock_surrogate
    mock_metrics.calculate.return_value = MagicMock()

    result = explainer.explain(np.array([0.1, -0.2]))
    assert len(result.raw_data["distances"]) == 1

    warning_calls = [str(c) for c in mock_logger.warning.call_args_list]
    assert any("Low valid perturbation ratio" in c for c in warning_calls)


@patch("xwhy.explainers.tabular.SurrogateTrainer")
@patch("xwhy.explainers.tabular.SurrogateFactory")
@patch("xwhy.explainers.tabular.RegressionMetrics")
@patch("xwhy.explainers.tabular.calculate_distance")
def test_tabular_explain_includes_p_values(
    mock_calc_dist: MagicMock,
    mock_metrics: MagicMock,
    mock_factory: MagicMock,
    mock_trainer: MagicMock,
) -> None:
    """Store per-feature p-values when return_p_value is enabled."""
    model = MagicMock()
    model.predict.return_value = np.array([0, 1, 0])

    explainer = TabularExplainer(
        model=model,
        num_perturbations=2,
        num_distribution_samples=3,
        use_best_surrogate=False,
        seed=42,
        validate_normalization=False,
        return_p_value=True,
        n_bootstrap=10,
    )

    mock_calc_dist.return_value = (0.05, 0.5)
    mock_trainer.compute_weights.return_value = np.ones(2)
    mock_surrogate = MagicMock()
    mock_surrogate.coefficients.return_value = np.array([0.1, 0.2])
    mock_surrogate.predict.return_value = np.array([0.5, 0.6])
    mock_factory.create.return_value = mock_surrogate
    mock_metrics.calculate.return_value = MagicMock()

    result = explainer.explain(np.array([0.1, -0.2]))

    assert "p_values" in result.raw_data
    p_vals = result.raw_data["p_values"]
    assert p_vals.shape == (2, 2)
    assert np.allclose(p_vals, 0.05)
    assert mock_calc_dist.call_args.kwargs["return_p_value"] is True


@patch("xwhy.explainers.tabular.SurrogateTrainer")
@patch("xwhy.explainers.tabular.SurrogateFactory")
@patch("xwhy.explainers.tabular.RegressionMetrics")
@patch("xwhy.explainers.tabular.calculate_distance")
def test_tabular_explain_tuple_distance_without_p_value_matrix(
    mock_calc_dist: MagicMock,
    mock_metrics: MagicMock,
    mock_factory: MagicMock,
    mock_trainer: MagicMock,
) -> None:
    """Unpack tuple distances when return_p_value is False.

    Covers the branch where ``isinstance(res, tuple)`` is True but
    ``p_values_matrix`` is None, so the inner assignment is skipped.
    """
    model = MagicMock()
    model.predict.return_value = np.array([0, 1, 0])

    explainer = TabularExplainer(
        model=model,
        num_perturbations=2,
        num_distribution_samples=3,
        use_best_surrogate=False,
        seed=42,
        validate_normalization=False,
        return_p_value=False,
    )

    # calculate_distance still returns a tuple even though p-values are off
    mock_calc_dist.return_value = (0.05, 0.5)
    mock_trainer.compute_weights.return_value = np.ones(2)
    mock_surrogate = MagicMock()
    mock_surrogate.coefficients.return_value = np.array([0.1, 0.2])
    mock_surrogate.predict.return_value = np.array([0.5, 0.6])
    mock_factory.create.return_value = mock_surrogate
    mock_metrics.calculate.return_value = MagicMock()

    result = explainer.explain(np.array([0.1, -0.2]))

    assert "p_values" not in result.raw_data
    # 2 features summed => distance per perturbation is 0.5 + 0.5 = 1.0
    assert np.allclose(result.raw_data["distances"], 1.0)


def test_tabular_explain_invalid_instance_shape_or_empty_raises(
    mock_model: MagicMock,
) -> None:
    """Raise ValueError when instance is empty or not 1D."""
    explainer = TabularExplainer(
        model=mock_model,
        num_perturbations=2,
        num_distribution_samples=3,
        use_best_surrogate=False,
        validate_normalization=False,
    )

    with pytest.raises(
        ValueError,
        match=re.escape("Instance must be a non-empty 1D array of features."),
    ):
        explainer.explain(np.array([]))

    with pytest.raises(
        ValueError,
        match=re.escape("Instance must be a non-empty 1D array of features."),
    ):
        explainer.explain(np.ones((2, 2)))


def test_tabular_explain_uninitialized_model_raises(
    mock_model: MagicMock,
) -> None:
    """Raise RuntimeError when state.model is None."""
    explainer = TabularExplainer(
        model=mock_model,
        num_perturbations=2,
        num_distribution_samples=3,
        use_best_surrogate=False,
        validate_normalization=False,
    )
    explainer.state.model = None

    with pytest.raises(
        RuntimeError, match=re.escape("Tabular model is not initialized.")
    ):
        explainer.explain(np.array([0.1, -0.2]))


@patch("xwhy.explainers.tabular.SurrogateTrainer")
@patch("xwhy.explainers.tabular.SurrogateFactory")
@patch("xwhy.explainers.tabular.RegressionMetrics")
@patch("xwhy.explainers.tabular.calculate_distance")
def test_tabular_explain_empty_predictions_and_negative_labels_filtered(
    mock_calc_dist: MagicMock,
    mock_metrics: MagicMock,
    mock_factory: MagicMock,
    mock_trainer: MagicMock,
) -> None:
    """Filter rows with empty predictions or negative class labels."""
    model = MagicMock()
    model.predict.side_effect = [
        np.array([]),
        np.array([-1, -1]),
        np.array([1, 1]),
    ]

    explainer = TabularExplainer(
        model=model,
        mode="classification",
        num_perturbations=3,
        num_distribution_samples=2,
        use_best_surrogate=False,
        seed=42,
        validate_normalization=False,
        min_valid_ratio=0.1,
        return_p_value=True,
        n_bootstrap=10,
    )

    mock_calc_dist.return_value = (0.05, 0.5)
    mock_trainer.compute_weights.return_value = np.ones(1)
    mock_surrogate = MagicMock()
    mock_surrogate.coefficients.return_value = np.array([0.1, 0.2])
    mock_surrogate.predict.return_value = np.array([1.0])
    mock_factory.create.return_value = mock_surrogate
    mock_metrics.calculate.return_value = MagicMock()

    result = explainer.explain(np.array([0.1, -0.2]), feature_names=("f1", "f2"))

    assert len(result.raw_data["y_target"]) == 1
    assert result.raw_data["y_target"][0] == pytest.approx(1.0)
    assert result.raw_data["p_values"].shape == (1, 2)
    assert np.allclose(result.raw_data["p_values"], 0.05)
    assert result.feature_list == ["f1", "f2"]


def test_tabular_explain_non_positive_sample_counts_raises(
    mock_model: MagicMock,
) -> None:
    """Raise ValueError when sample counts are non-positive."""
    explainer = TabularExplainer(
        model=mock_model,
        num_perturbations=2,
        num_distribution_samples=3,
        use_best_surrogate=False,
        validate_normalization=False,
    )
    explainer.config = SimpleNamespace(  # type: ignore[assignment]
        num_perturbations=0,
        num_distribution_samples=3,
        validate_normalization=False,
        local_noise=0.05,
        perturbation_noise=0.4,
        min_valid_ratio=0.5,
        use_best_surrogate=False,
        surrogate_type=SurrogateType.LIME,
        distance_type=DistanceType.WASSERSTEIN,
        seed=42,
        kernel_width=0.2,
        epsilon=1.0,
        ridge_alpha=1.0,
        mode="classification",
        return_p_value=False,
        n_bootstrap=1000,
    )

    with pytest.raises(
        ValueError,
        match=re.escape(
            "num_perturbations and num_distribution_samples must be positive."
        ),
    ):
        explainer.explain(np.array([0.1, -0.2]))


@patch("xwhy.explainers.tabular.SurrogateTrainer")
@patch("xwhy.explainers.tabular.SurrogateFactory")
@patch("xwhy.explainers.tabular.RegressionMetrics")
@patch("xwhy.explainers.tabular.calculate_distance")
def test_tabular_explain_empty_predictions_without_p_value_matrix(
    mock_calc_dist: MagicMock,
    mock_metrics: MagicMock,
    mock_factory: MagicMock,
    mock_trainer: MagicMock,
) -> None:
    """Skip p_values_matrix assignment when return_p_value is False and preds empty."""
    model = MagicMock()
    model.predict.side_effect = [
        np.array([]),
        np.array([1, 1]),
    ]

    explainer = TabularExplainer(
        model=model,
        mode="classification",
        num_perturbations=2,
        num_distribution_samples=2,
        use_best_surrogate=False,
        seed=42,
        validate_normalization=False,
        min_valid_ratio=0.1,
        return_p_value=False,
    )

    mock_calc_dist.return_value = 0.5
    mock_trainer.compute_weights.return_value = np.ones(1)
    mock_surrogate = MagicMock()
    mock_surrogate.coefficients.return_value = np.array([0.1, 0.2])
    mock_surrogate.predict.return_value = np.array([1.0])
    mock_factory.create.return_value = mock_surrogate
    mock_metrics.calculate.return_value = MagicMock()

    result = explainer.explain(np.array([0.1, -0.2]))

    assert "p_values" not in result.raw_data
    assert len(result.raw_data["y_target"]) == 1
    assert result.raw_data["y_target"][0] == pytest.approx(1.0)
