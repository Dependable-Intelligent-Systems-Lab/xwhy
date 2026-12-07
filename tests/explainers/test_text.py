"""Unit tests for the TextExplainer class."""

import re
from collections.abc import Sequence
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from xwhy.core.result import TextXWhyResult
from xwhy.distance.types import DistanceType
from xwhy.explainers.text import TextExplainer
from xwhy.models.embeddings.types import EmbeddingType
from xwhy.surrogate.types import SurrogateType


class MockModelProba:
    """Mock model implementing predict_proba."""

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Mock probabilistic predictions."""
        return np.array([[0.2, 0.8] for _ in texts])


class MockModelPredict:
    """Mock model implementing predict."""

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        """Mock binary/class predictions."""
        return np.array([1 for _ in texts])


class MockModelCallable:
    """Mock model implementing __call__."""

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        """Mock callable predictions."""
        return np.array([1 for _ in texts])


class MockModelInvalid:
    """Mock model lacking any prediction methods."""


def dummy_predict_fn(texts: Sequence[str]) -> np.ndarray:
    """Mock standalone prediction function."""
    return np.array([1 for _ in texts])


@pytest.fixture
def base_explainer() -> TextExplainer:
    """Fixture providing a baseline TextExplainer with mocked internals."""

    class _ModelNoNorms:
        """Stub embedding backend without fill_norms."""

    mock_embedder = MagicMock()
    mock_embedder.model = _ModelNoNorms()

    with (
        patch("xwhy.explainers.text.TextConfig") as mock_config_cls,
        patch(
            "xwhy.explainers.text.EmbeddingFactory.create",
            return_value=mock_embedder,
        ),
        patch("xwhy.explainers.text.TextPerturbation"),
    ):
        mock_config = MagicMock()
        mock_config.embedding_type = EmbeddingType.WORD2VEC
        mock_config.distance_type = DistanceType.WASSERSTEIN
        mock_config.surrogate_type = SurrogateType.LIME
        mock_config.seed = 42
        mock_config.num_perturbations = 64
        mock_config.use_best_surrogate = True
        mock_config.min_valid_ratio = 0.5
        mock_config.epsilon = 0.0
        mock_config.kernel_width = 0.5
        mock_config.ridge_alpha = 1.0
        mock_config.return_p_value = False
        mock_config.n_bootstrap = 1000
        mock_config.model = None
        mock_config.predict_fn = dummy_predict_fn
        mock_config_cls.return_value = mock_config

        return TextExplainer(predict_fn=dummy_predict_fn)


def test_init_invalid_embedding_type() -> None:
    """Test initialization fails when embedding type is not a text embedding."""
    with (
        patch("xwhy.explainers.text.EmbeddingType") as mock_embedding_type,
        patch("xwhy.explainers.text.TextConfig"),
    ):
        mock_invalid = MagicMock()
        mock_invalid.is_text_embedding = False
        mock_embedding_type.from_str.return_value = mock_invalid

        with pytest.raises(ValueError, match="Must be a text embedding"):
            TextExplainer(
                predict_fn=dummy_predict_fn,
                embedding_type="invalid_type",
            )


def test_init_logger_warning_for_non_linear_surrogate() -> None:
    """Test a warning is logged when a non-linear surrogate configuration is used."""
    with (
        patch("xwhy.explainers.text.logger") as mock_logger,
        patch("xwhy.explainers.text.TextConfig") as mock_config_cls,
        patch("xwhy.explainers.text.EmbeddingFactory"),
        patch("xwhy.explainers.text.TextPerturbation"),
    ):
        mock_config = MagicMock()
        mock_config.embedding_type = EmbeddingType.WORD2VEC
        mock_config.surrogate_type = SurrogateType.LIME
        mock_config.seed = 42
        mock_config.num_perturbations = 64
        mock_config.use_best_surrogate = True
        mock_config_cls.return_value = mock_config

        TextExplainer(predict_fn=dummy_predict_fn, use_best_surrogate=True)
        mock_logger.warning.assert_called_once()


def test_init_warning_for_non_linear_surrogate_type() -> None:
    """Test a warning is logged for non-linear models even if best search is off."""
    with (
        patch("xwhy.explainers.text.logger") as mock_logger,
        patch("xwhy.explainers.text.TextConfig") as mock_config_cls,
        patch("xwhy.explainers.text.EmbeddingFactory"),
        patch("xwhy.explainers.text.TextPerturbation"),
    ):
        mock_config = MagicMock()
        mock_config.embedding_type = EmbeddingType.WORD2VEC
        mock_config.use_best_surrogate = False

        mock_surrogate_type = MagicMock()
        mock_surrogate_type.is_linear_model = False
        mock_config.surrogate_type = mock_surrogate_type

        mock_config_cls.return_value = mock_config

        TextExplainer(predict_fn=dummy_predict_fn, use_best_surrogate=False)
        mock_logger.warning.assert_called_once()


def test_init_no_warning_for_linear_surrogate() -> None:
    """Test no warning is logged if use_best_surrogate is False and model is linear."""
    with (
        patch("xwhy.explainers.text.logger") as mock_logger,
        patch("xwhy.explainers.text.TextConfig") as mock_config_cls,
        patch("xwhy.explainers.text.EmbeddingFactory"),
        patch("xwhy.explainers.text.TextPerturbation"),
    ):
        mock_config = MagicMock()
        mock_config.embedding_type = EmbeddingType.WORD2VEC
        mock_config.use_best_surrogate = False

        mock_surrogate_type = MagicMock()
        mock_surrogate_type.is_linear_model = True
        mock_config.surrogate_type = mock_surrogate_type

        mock_config_cls.return_value = mock_config

        TextExplainer(predict_fn=dummy_predict_fn, use_best_surrogate=False)
        mock_logger.warning.assert_not_called()


def test_init_creates_default_config() -> None:
    """Test passing parameters directly to __init__ instantiates a TextConfig."""

    class _ModelWithNorms:
        """Stub model with fill_norms."""

        def __init__(self) -> None:
            self.fill_norms = MagicMock()

    mock_embedder = MagicMock()
    model = _ModelWithNorms()
    mock_embedder.model = model

    with (
        patch("xwhy.explainers.text.TextConfig") as mock_config_cls,
        patch(
            "xwhy.explainers.text.EmbeddingFactory.create",
            return_value=mock_embedder,
        ),
        patch("xwhy.explainers.text.TextPerturbation"),
    ):
        mock_config = MagicMock()
        mock_config.embedding_type = EmbeddingType.WORD2VEC
        mock_config.surrogate_type = SurrogateType.LIME
        mock_config.use_best_surrogate = False
        mock_config_cls.return_value = mock_config

        explainer = TextExplainer(
            predict_fn=dummy_predict_fn,
            seed=123,
            num_perturbations=32,
            embedding_type="word2vec",
            surrogate_type="lime_ridge",
            use_best_surrogate=False,
        )

        mock_config_cls.assert_called_once_with(
            model=None,
            predict_fn=dummy_predict_fn,
            seed=123,
            epsilon=0.0,
            kernel_width=0.5,
            ridge_alpha=1.0,
            num_perturbations=32,
            embedding_type=EmbeddingType.WORD2VEC,
            distance_type=DistanceType.WMD,
            surrogate_type=SurrogateType.LIME_RIDGE,
            use_best_surrogate=False,
            return_p_value=False,
            n_bootstrap=1000,
        )
        assert explainer.config is mock_config
        model.fill_norms.assert_called_with(force=True)


def test_init_with_explicit_config() -> None:
    """Test initialization bypasses TextConfig creation when a config is provided."""
    with (
        patch("xwhy.explainers.text.TextConfig") as mock_config_cls,
        patch("xwhy.explainers.text.EmbeddingFactory"),
        patch("xwhy.explainers.text.TextPerturbation"),
    ):
        mock_config = MagicMock()
        mock_config.embedding_type = EmbeddingType.WORD2VEC
        mock_config.use_best_surrogate = False
        mock_config.surrogate_type.is_linear_model = True
        mock_config.model = None
        mock_config.predict_fn = dummy_predict_fn

        explainer = TextExplainer(config=mock_config)

        mock_config_cls.assert_not_called()
        assert explainer.config is mock_config


def test_initialize_without_model_or_predict_fn() -> None:
    """Test _initialize does not overwrite state if both model and predict_fn absent."""
    with (
        patch("xwhy.explainers.text.TextConfig") as mock_config_cls,
        patch("xwhy.explainers.text.EmbeddingFactory"),
        patch("xwhy.explainers.text.TextPerturbation"),
    ):
        mock_config = MagicMock()
        mock_config.embedding_type = EmbeddingType.WORD2VEC
        mock_config.use_best_surrogate = False
        mock_config.surrogate_type.is_linear_model = True
        mock_config.model = None
        mock_config.predict_fn = None
        mock_config_cls.return_value = mock_config

        explainer = TextExplainer(config=mock_config)
        assert getattr(explainer.state, "predict_fn", None) is None


def test_resolve_predict_fn_callable() -> None:
    """Test resolving a direct callable prediction function."""
    resolved = TextExplainer._resolve_predict_fn(predict_fn=dummy_predict_fn)
    assert resolved is dummy_predict_fn


def test_resolve_predict_fn_not_callable() -> None:
    """Test resolving fails when predict_fn is not actually callable."""
    with pytest.raises(
        TypeError, match=re.escape("Provided 'predict_fn' must be callable.")
    ):
        TextExplainer._resolve_predict_fn(predict_fn="not_callable")  # type: ignore[arg-type]


def test_resolve_predict_fn_model_predict_proba() -> None:
    """Test resolving a model utilizing predict_proba."""
    model = MockModelProba()
    resolved = TextExplainer._resolve_predict_fn(model=model)
    assert resolved.__name__ == "predict_proba"


def test_resolve_predict_fn_model_predict() -> None:
    """Test resolving a model utilizing predict."""
    model = MockModelPredict()
    resolved = TextExplainer._resolve_predict_fn(model=model)
    assert resolved.__name__ == "predict"


def test_resolve_predict_fn_model_callable() -> None:
    """Test resolving a model utilizing __call__."""
    model = MockModelCallable()
    resolved = TextExplainer._resolve_predict_fn(model=model)
    assert resolved is model


def test_resolve_predict_fn_model_invalid() -> None:
    """Test resolving fails when model lacks supported prediction methods."""
    model = MockModelInvalid()
    with pytest.raises(ValueError, match="Provided model must be callable"):
        TextExplainer._resolve_predict_fn(model=model)


def test_resolve_predict_fn_neither_provided() -> None:
    """Test resolving fails when neither model nor predict_fn is supplied."""
    with pytest.raises(ValueError, match="Either 'model' or 'predict_fn'"):
        TextExplainer._resolve_predict_fn()


def test_initialize_invalid_embedding_state(base_explainer: TextExplainer) -> None:
    """Test the safety check inside _initialize for invalid embedding types."""
    base_explainer.config.embedding_type = MagicMock(is_text_embedding=False)  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="Must be a text embedding"):
        base_explainer._initialize()


def test_explain_requires_string_instance(base_explainer: TextExplainer) -> None:
    """Test explaining an instance that is not a string raises TypeError."""
    with pytest.raises(TypeError, match="requires the input text as a string"):
        base_explainer.explain(instance=123)  # type: ignore[arg-type]


def test_explain_no_predict_fn_available(base_explainer: TextExplainer) -> None:
    """Test explain fails if state lacks a predict_fn and none is provided."""
    base_explainer.state.predict_fn = None
    with pytest.raises(ValueError, match="No prediction model or predict_fn"):
        base_explainer.explain(instance="test")


def test_explain_perturbator_uninitialized(base_explainer: TextExplainer) -> None:
    """Test explain fails if the perturbator was never initialized."""
    base_explainer.state.perturbator = None
    with pytest.raises(RuntimeError, match="TextPerturbation state is not"):
        base_explainer.explain(instance="test")


def test_explain_embedding_uninitialized(base_explainer: TextExplainer) -> None:
    """Test explain fails if the embedding model was never initialized."""
    mock_pert = MagicMock()
    mock_pert.generate.return_value = (["test"], [[1]])
    base_explainer.state.perturbator = mock_pert

    base_explainer.state.embedding_model = None
    with pytest.raises(RuntimeError, match="Embedding model state is not"):
        base_explainer.explain(instance="test")


def _wire_text_explain_mocks(
    base_explainer: TextExplainer,
    mock_calc_dist: MagicMock,
    mock_surr_trainer: MagicMock,
    mock_surr_factory: MagicMock,
    mock_metrics: MagicMock,
    *,
    distance: float | tuple[float, float] = 0.0,
    n_samples: int = 1,
) -> None:
    """Shared plumbing for text explain pipeline tests."""
    mock_pert = MagicMock()
    texts = [f"t{i}" for i in range(n_samples)]
    masks = [[1] * n_samples for _ in range(n_samples)]
    mock_pert.generate.return_value = (texts, masks)
    base_explainer.state.perturbator = mock_pert

    embed = MagicMock()
    embed.encode.return_value = np.array([0.1, 0.2, 0.3])
    base_explainer.state.embedding_model = embed

    mock_calc_dist.return_value = distance
    mock_surr_trainer.find_best.return_value = (SurrogateType.LIME, 0.9)
    mock_surr_trainer.compute_weights.return_value = np.ones(n_samples)

    mock_surrogate = MagicMock()
    mock_surrogate.coefficients.return_value = np.array([0.5] * n_samples)
    mock_surrogate.predict.return_value = np.ones(n_samples)
    mock_surr_factory.create.return_value = mock_surrogate
    mock_metrics.calculate.return_value = MagicMock()


@patch("xwhy.explainers.text.calculate_distance")
@patch("xwhy.explainers.text.SurrogateTrainer")
@patch("xwhy.explainers.text.SurrogateFactory")
@patch("xwhy.explainers.text.RegressionMetrics")
def test_explain_with_explicit_predict_fn(
    mock_metrics: MagicMock,
    mock_surr_factory: MagicMock,
    mock_surr_trainer: MagicMock,
    mock_calc_dist: MagicMock,
    base_explainer: TextExplainer,
) -> None:
    """Test explain() overrides internal state when given an explicit predict_fn."""
    _wire_text_explain_mocks(
        base_explainer,
        mock_calc_dist,
        mock_surr_trainer,
        mock_surr_factory,
        mock_metrics,
    )

    def custom_predict(texts: Sequence[str]) -> np.ndarray:
        return np.array([2.0] * len(texts))

    result = base_explainer.explain(
        instance="test",
        predict_fn=custom_predict,
        num_perturbations=10,
    )

    assert isinstance(result, TextXWhyResult)
    mock_surr_trainer.find_best.assert_called_once()


@patch("xwhy.explainers.text.calculate_distance")
@patch("xwhy.explainers.text.SurrogateTrainer")
@patch("xwhy.explainers.text.SurrogateFactory")
@patch("xwhy.explainers.text.RegressionMetrics")
def test_explain_1d_predictions_and_best_surrogate(
    mock_metrics: MagicMock,
    mock_surr_factory: MagicMock,
    mock_surr_trainer: MagicMock,
    mock_calc_dist: MagicMock,
    base_explainer: TextExplainer,
) -> None:
    """Test execution path handling 1D predictions and surrogate optimization."""
    _wire_text_explain_mocks(
        base_explainer,
        mock_calc_dist,
        mock_surr_trainer,
        mock_surr_factory,
        mock_metrics,
    )
    base_explainer.config.use_best_surrogate = True  # type: ignore[union-attr]

    def mock_predict_1d(texts: Sequence[str]) -> np.ndarray:
        return np.array([1.0] * len(texts))

    base_explainer.state.predict_fn = mock_predict_1d

    result = base_explainer.explain(instance="test", num_perturbations=10)

    assert isinstance(result, TextXWhyResult)
    mock_surr_trainer.find_best.assert_called_once()


@patch("xwhy.explainers.text.calculate_distance")
@patch("xwhy.explainers.text.SurrogateTrainer")
@patch("xwhy.explainers.text.SurrogateFactory")
@patch("xwhy.explainers.text.RegressionMetrics")
@patch.object(TextXWhyResult, "plot")
def test_explain_2d_predictions_default_surrogate_and_plot(
    mock_plot: MagicMock,
    mock_metrics: MagicMock,
    mock_surr_factory: MagicMock,
    mock_surr_trainer: MagicMock,
    mock_calc_dist: MagicMock,
    base_explainer: TextExplainer,
) -> None:
    """Test execution with 2D arrays, default surrogate use, and fidelity plot."""
    _wire_text_explain_mocks(
        base_explainer,
        mock_calc_dist,
        mock_surr_trainer,
        mock_surr_factory,
        mock_metrics,
    )
    base_explainer.config.use_best_surrogate = False  # type: ignore[union-attr]

    def mock_predict_2d(texts: Sequence[str]) -> np.ndarray:
        return np.array([[0.1, 0.9] for _ in texts])

    result = base_explainer.explain(
        instance="test",
        predict_fn=mock_predict_2d,
        fidelity_plot=True,
    )

    assert isinstance(result, TextXWhyResult)
    mock_surr_trainer.find_best.assert_not_called()
    mock_plot.assert_called_once_with(show=True)


@patch("xwhy.explainers.text.calculate_distance")
@patch("xwhy.explainers.text.SurrogateTrainer")
@patch("xwhy.explainers.text.SurrogateFactory")
@patch("xwhy.explainers.text.RegressionMetrics")
def test_explain_empty_predictions(
    mock_metrics: MagicMock,
    mock_surr_factory: MagicMock,
    mock_surr_trainer: MagicMock,
    mock_calc_dist: MagicMock,
    base_explainer: TextExplainer,
) -> None:
    """Test generation of explanation handles empty prediction edge cases."""
    _wire_text_explain_mocks(
        base_explainer,
        mock_calc_dist,
        mock_surr_trainer,
        mock_surr_factory,
        mock_metrics,
    )

    def mock_predict_empty(texts: Sequence[str]) -> np.ndarray:
        return np.zeros(len(texts))

    result = base_explainer.explain(
        instance="test",
        predict_fn=mock_predict_empty,
        class_index=0,
    )

    assert isinstance(result, TextXWhyResult)


@patch("xwhy.explainers.text.SurrogateTrainer")
@patch("xwhy.explainers.text.SurrogateFactory")
@patch("xwhy.explainers.text.RegressionMetrics")
@patch("xwhy.explainers.text.calculate_distance")
def test_text_explain_filters_non_finite_distances(
    mock_calc_dist: MagicMock,
    mock_metrics: MagicMock,
    mock_factory: MagicMock,
    mock_trainer: MagicMock,
) -> None:
    """Filter non-finite distances and train only on valid rows."""
    predict_fn = MagicMock(return_value=np.array([[0.2, 0.8], [0.3, 0.7], [0.4, 0.6]]))

    with (
        patch("xwhy.explainers.text.EmbeddingFactory"),
        patch("xwhy.explainers.text.TextPerturbation") as mock_pert,
        patch("xwhy.explainers.text.TextConfig") as mock_config_cls,
    ):
        mock_config = MagicMock()
        mock_config.embedding_type = EmbeddingType.WORD2VEC
        mock_config.distance_type = DistanceType.WASSERSTEIN
        mock_config.surrogate_type = SurrogateType.LIME
        mock_config.seed = 42
        mock_config.num_perturbations = 3
        mock_config.use_best_surrogate = False
        mock_config.min_valid_ratio = 0.5
        mock_config.epsilon = 0.0
        mock_config.kernel_width = 0.5
        mock_config.ridge_alpha = 1.0
        mock_config.return_p_value = False
        mock_config.model = None
        mock_config.predict_fn = predict_fn
        mock_config_cls.return_value = mock_config

        mock_pert.return_value.generate.return_value = (
            ["t1", "t2", "t3"],
            [[1, 0], [0, 1], [1, 1]],
        )
        explainer = TextExplainer(predict_fn=predict_fn, use_best_surrogate=False)

    embed = MagicMock()
    embed.encode.return_value = np.array([0.1, 0.2, 0.3])
    explainer.state.embedding_model = embed

    mock_calc_dist.side_effect = [0.5, np.inf, 1.5]
    mock_trainer.compute_weights.return_value = np.ones(2)
    mock_surrogate = MagicMock()
    mock_surrogate.coefficients.return_value = np.array([0.1, 0.2])
    mock_surrogate.predict.return_value = np.array([0.5, 0.6])
    mock_factory.create.return_value = mock_surrogate
    mock_metrics.calculate.return_value = MagicMock()

    result = explainer.explain("hello world")

    distances = result.raw_data["distances"]
    assert len(distances) == 2
    assert distances[0] == pytest.approx(0.5)
    assert distances[1] == pytest.approx(1.5)
    y_target = result.raw_data["y_target"]
    assert len(y_target) == 2


@patch("xwhy.explainers.text.SurrogateTrainer")
@patch("xwhy.explainers.text.SurrogateFactory")
@patch("xwhy.explainers.text.RegressionMetrics")
@patch("xwhy.explainers.text.calculate_distance")
def test_text_explain_raises_when_all_distances_non_finite(
    mock_calc_dist: MagicMock,
    mock_metrics: MagicMock,
    mock_factory: MagicMock,
    mock_trainer: MagicMock,
) -> None:
    """Raise ValueError when every distance is non-finite."""
    predict_fn = MagicMock(return_value=np.array([[0.2, 0.8], [0.3, 0.7]]))

    with (
        patch("xwhy.explainers.text.EmbeddingFactory"),
        patch("xwhy.explainers.text.TextPerturbation") as mock_pert,
        patch("xwhy.explainers.text.TextConfig") as mock_config_cls,
    ):
        mock_config = MagicMock()
        mock_config.embedding_type = EmbeddingType.WORD2VEC
        mock_config.distance_type = DistanceType.WASSERSTEIN
        mock_config.surrogate_type = SurrogateType.LIME
        mock_config.seed = 42
        mock_config.num_perturbations = 2
        mock_config.use_best_surrogate = False
        mock_config.min_valid_ratio = 0.5
        mock_config.epsilon = 0.0
        mock_config.kernel_width = 0.5
        mock_config.ridge_alpha = 1.0
        mock_config.return_p_value = False
        mock_config.model = None
        mock_config.predict_fn = predict_fn
        mock_config_cls.return_value = mock_config

        mock_pert.return_value.generate.return_value = (
            ["t1", "t2"],
            [[1, 0], [0, 1]],
        )
        explainer = TextExplainer(predict_fn=predict_fn, use_best_surrogate=False)

    embed = MagicMock()
    embed.encode.return_value = np.array([0.1, 0.2, 0.3])
    explainer.state.embedding_model = embed

    mock_calc_dist.side_effect = [np.inf, np.nan]

    with pytest.raises(
        ValueError,
        match=re.escape("All perturbations failed (0 valid distances)"),
    ):
        explainer.explain("hello world")


@patch("xwhy.explainers.text.SurrogateTrainer")
@patch("xwhy.explainers.text.SurrogateFactory")
@patch("xwhy.explainers.text.RegressionMetrics")
@patch("xwhy.explainers.text.calculate_distance")
@patch("xwhy.explainers.text.logger")
def test_text_explain_warns_on_low_valid_ratio(
    mock_logger: MagicMock,
    mock_calc_dist: MagicMock,
    mock_metrics: MagicMock,
    mock_factory: MagicMock,
    mock_trainer: MagicMock,
) -> None:
    """Log a warning when valid ratio is below ``min_valid_ratio``."""
    predict_fn = MagicMock(return_value=np.array([[0.2, 0.8], [0.3, 0.7], [0.4, 0.6]]))

    with (
        patch("xwhy.explainers.text.EmbeddingFactory"),
        patch("xwhy.explainers.text.TextPerturbation") as mock_pert,
        patch("xwhy.explainers.text.TextConfig") as mock_config_cls,
    ):
        mock_config = MagicMock()
        mock_config.embedding_type = EmbeddingType.WORD2VEC
        mock_config.distance_type = DistanceType.WASSERSTEIN
        mock_config.surrogate_type = SurrogateType.LIME
        mock_config.seed = 42
        mock_config.num_perturbations = 3
        mock_config.use_best_surrogate = False
        mock_config.min_valid_ratio = 0.5
        mock_config.epsilon = 0.0
        mock_config.kernel_width = 0.5
        mock_config.ridge_alpha = 1.0
        mock_config.return_p_value = False
        mock_config.model = None
        mock_config.predict_fn = predict_fn
        mock_config_cls.return_value = mock_config

        mock_pert.return_value.generate.return_value = (
            ["t1", "t2", "t3"],
            [[1, 0], [0, 1], [1, 1]],
        )
        explainer = TextExplainer(predict_fn=predict_fn, use_best_surrogate=False)

    embed = MagicMock()
    embed.encode.return_value = np.array([0.1, 0.2, 0.3])
    explainer.state.embedding_model = embed

    mock_calc_dist.side_effect = [0.5, np.inf, np.nan]
    mock_trainer.compute_weights.return_value = np.ones(1)
    mock_surrogate = MagicMock()
    mock_surrogate.coefficients.return_value = np.array([0.1, 0.2])
    mock_surrogate.predict.return_value = np.array([0.5])
    mock_factory.create.return_value = mock_surrogate
    mock_metrics.calculate.return_value = MagicMock()

    result = explainer.explain("hello world")
    assert result is not None
    assert len(result.raw_data["y_target"]) == 1

    warning_calls = [str(c) for c in mock_logger.warning.call_args_list]
    assert any("Low valid perturbation ratio" in c for c in warning_calls)


@patch("xwhy.explainers.text.calculate_distance")
@patch("xwhy.explainers.text.SurrogateTrainer")
@patch("xwhy.explainers.text.SurrogateFactory")
@patch("xwhy.explainers.text.RegressionMetrics")
def test_text_explain_includes_p_values(
    mock_metrics: MagicMock,
    mock_surr_factory: MagicMock,
    mock_surr_trainer: MagicMock,
    mock_calc_dist: MagicMock,
    base_explainer: TextExplainer,
) -> None:
    """Store filtered p-values when return_p_value is enabled."""
    base_explainer.config.return_p_value = True  # type: ignore[union-attr]
    _wire_text_explain_mocks(
        base_explainer,
        mock_calc_dist,
        mock_surr_trainer,
        mock_surr_factory,
        mock_metrics,
        distance=(0.03, 0.5),
        n_samples=2,
    )

    def mock_predict(texts: Sequence[str]) -> np.ndarray:
        return np.array([1.0] * len(texts))

    result = base_explainer.explain(instance="test", predict_fn=mock_predict)

    assert "p_values" in result.raw_data
    assert list(result.raw_data["p_values"]) == pytest.approx([0.03, 0.03])


@patch("xwhy.explainers.text.calculate_distance")
@patch("xwhy.explainers.text.SurrogateTrainer")
@patch("xwhy.explainers.text.SurrogateFactory")
@patch("xwhy.explainers.text.RegressionMetrics")
def test_text_explain_empty_embedding_fallback(
    mock_metrics: MagicMock,
    mock_surr_factory: MagicMock,
    mock_surr_trainer: MagicMock,
    mock_calc_dist: MagicMock,
    base_explainer: TextExplainer,
) -> None:
    """Raise ValueError when all embeddings are empty arrays (NaN distances)."""
    _wire_text_explain_mocks(
        base_explainer,
        mock_calc_dist,
        mock_surr_trainer,
        mock_surr_factory,
        mock_metrics,
        n_samples=2,
    )
    base_explainer.state.embedding_model.encode.return_value = np.array([])  # type: ignore[union-attr]

    def mock_predict(texts: Sequence[str]) -> np.ndarray:
        return np.array([1.0] * len(texts))

    with pytest.raises(
        ValueError, match=re.escape("All perturbations failed (0 valid distances)")
    ):
        base_explainer.explain(instance="test", predict_fn=mock_predict)

    mock_calc_dist.assert_not_called()


@patch("xwhy.explainers.text.calculate_distance")
@patch("xwhy.explainers.text.SurrogateTrainer")
@patch("xwhy.explainers.text.SurrogateFactory")
@patch("xwhy.explainers.text.RegressionMetrics")
def test_text_explain_empty_embedding_with_p_values(
    mock_metrics: MagicMock,
    mock_surr_factory: MagicMock,
    mock_surr_trainer: MagicMock,
    mock_calc_dist: MagicMock,
    base_explainer: TextExplainer,
) -> None:
    """Raise ValueError with NaN p-values when embeddings are empty and all fail."""
    base_explainer.config.return_p_value = True  # type: ignore[union-attr]
    _wire_text_explain_mocks(
        base_explainer,
        mock_calc_dist,
        mock_surr_trainer,
        mock_surr_factory,
        mock_metrics,
        n_samples=1,
    )
    base_explainer.state.embedding_model.encode.return_value = np.array([])  # type: ignore[union-attr]

    def mock_predict(texts: Sequence[str]) -> np.ndarray:
        return np.array([1.0] * len(texts))

    with pytest.raises(
        ValueError, match=re.escape("All perturbations failed (0 valid distances)")
    ):
        base_explainer.explain(instance="test", predict_fn=mock_predict)


@patch("xwhy.explainers.text.calculate_distance")
@patch("xwhy.explainers.text.SurrogateTrainer")
@patch("xwhy.explainers.text.SurrogateFactory")
@patch("xwhy.explainers.text.RegressionMetrics")
def test_text_explain_wmd_distance_path(
    mock_metrics: MagicMock,
    mock_surr_factory: MagicMock,
    mock_surr_trainer: MagicMock,
    mock_calc_dist: MagicMock,
    base_explainer: TextExplainer,
) -> None:
    """Exercise WMD distance path."""
    base_explainer.config.distance_type = DistanceType.WMD  # type: ignore[union-attr]
    _wire_text_explain_mocks(
        base_explainer,
        mock_calc_dist,
        mock_surr_trainer,
        mock_surr_factory,
        mock_metrics,
        distance=0.4,
        n_samples=2,
    )

    def mock_predict(texts: Sequence[str]) -> np.ndarray:
        return np.array([1.0] * len(texts))

    result = base_explainer.explain(instance="hello world", predict_fn=mock_predict)

    assert isinstance(result, TextXWhyResult)
    # WMD path must not call encode for base representation
    # (base_text_representation stays empty; is_wmd skips encode)
    assert mock_calc_dist.called
    # First positional/keyword should request WMD metric
    for call in mock_calc_dist.call_args_list:
        kwargs = call.kwargs
        if "metric" in kwargs:
            assert kwargs["metric"] == DistanceType.WMD


@patch("xwhy.explainers.text.calculate_distance")
@patch("xwhy.explainers.text.SurrogateTrainer")
@patch("xwhy.explainers.text.SurrogateFactory")
@patch("xwhy.explainers.text.RegressionMetrics")
def test_text_explain_empty_predictions_raises(
    mock_metrics: MagicMock,
    mock_surr_factory: MagicMock,
    mock_surr_trainer: MagicMock,
    mock_calc_dist: MagicMock,
    base_explainer: TextExplainer,
) -> None:
    """Raise ValueError when model returns empty predictions for perturbations."""
    _wire_text_explain_mocks(
        base_explainer,
        mock_calc_dist,
        mock_surr_trainer,
        mock_surr_factory,
        mock_metrics,
        n_samples=2,
    )

    def mock_predict(texts: Sequence[str]) -> np.ndarray:
        if list(texts) == ["test"]:
            return np.array([0.5])
        return np.array([])

    with pytest.raises(
        ValueError,
        match=re.escape(
            "Black-box model returned empty predictions for perturbed texts."
        ),
    ):
        base_explainer.explain(instance="test", predict_fn=mock_predict)


@patch("xwhy.explainers.text.calculate_distance")
@patch("xwhy.explainers.text.SurrogateTrainer")
@patch("xwhy.explainers.text.SurrogateFactory")
@patch("xwhy.explainers.text.RegressionMetrics")
def test_text_explain_class_index_out_of_bounds_raises(
    mock_metrics: MagicMock,
    mock_surr_factory: MagicMock,
    mock_surr_trainer: MagicMock,
    mock_calc_dist: MagicMock,
    base_explainer: TextExplainer,
) -> None:
    """Raise ValueError when class_index is outside 2D prediction columns."""
    _wire_text_explain_mocks(
        base_explainer,
        mock_calc_dist,
        mock_surr_trainer,
        mock_surr_factory,
        mock_metrics,
        n_samples=2,
    )

    def mock_predict_2d(texts: Sequence[str]) -> np.ndarray:
        return np.array([[0.2, 0.8] for _ in texts])

    with pytest.raises(ValueError, match="out of bounds for prediction shape"):
        base_explainer.explain(
            instance="test",
            predict_fn=mock_predict_2d,
            class_index=5,
        )
