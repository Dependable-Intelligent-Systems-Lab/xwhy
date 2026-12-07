"""Tabular explainer implementation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from xwhy.core.config import TabularConfig
from xwhy.core.explainer import BaseExplainer
from xwhy.core.result import TabularXWhyResult
from xwhy.core.states import TabularState
from xwhy.distance.calculator import calculate_distance
from xwhy.distance.types import DistanceType
from xwhy.logger import logger
from xwhy.metrics.regression import RegressionMetrics
from xwhy.models.tabular.adapter import TabularModelAdapter
from xwhy.surrogate.factory import SurrogateFactory
from xwhy.surrogate.trainer import SurrogateTrainer
from xwhy.surrogate.types import SurrogateType


class TabularExplainer(BaseExplainer):
    """Explainer for Tabular models utilizing the SMILE algorithm.

    This explainer preserves exact Wasserstein LIME mechanics while
    integrating with the broader framework architectures.
    """

    def __init__(
        self,
        model: Any,  # noqa: ANN401
        config: TabularConfig | None = None,
        mode: Literal["classification", "regression"] = "classification",
        num_perturbations: int = 500,
        num_distribution_samples: int = 100,
        local_noise: float = 0.05,
        perturbation_noise: float = 0.4,
        seed: int = 42,
        epsilon: float = 1.0,
        kernel_width: float = 0.2,
        ridge_alpha: float = 1.0,
        min_valid_ratio: float = 0.5,
        distance_type: str | DistanceType = DistanceType.WASSERSTEIN,
        surrogate_type: str | SurrogateType = SurrogateType.LIME,
        use_best_surrogate: bool = True,
        device: str = "cpu",
        validate_normalization: bool = True,
        return_p_value: bool = False,
        n_bootstrap: int = 1000,
    ) -> None:
        """Initialize the Tabular explainer.

        Args:
            model: Trained black-box model with a `predict` method.
            config: Optional configuration object.
            mode: Task type ("classification" or "regression").
            num_perturbations: Number of LIME samples generated.
            num_distribution_samples: Samples per feature distribution.
            local_noise: Noise scale for the local instance neighborhood.
            perturbation_noise: Noise scale for perturbation distributions.
            seed: Random seed for reproducibility.
            epsilon: Numerical stability constant.
            kernel_width: Kernel width for similarity weights.
            ridge_alpha: Ridge regularization strength.
            min_valid_ratio: Minimum proportion of valid (non-NaN/non-infinite)
                perturbation evaluations required for reliable surrogate training.
            distance_type: Distance metric definition.
            surrogate_type: Default surrogate method name.
            use_best_surrogate: Automatically search for the best surrogate.
            seed: Random seed for reproducibility.
            device: Device type name.
            validate_normalization: Whether to warn if the input appears not
                to be normalized.
            return_p_value: Whether to compute statistical significance
                (p-values) for computed distances using bootstrap sampling.
            n_bootstrap: Number of bootstrap iterations for p-value estimation.

        Raises:
            ValueError: If mode is invalid or distance configuration fails.

        """
        distance_type = DistanceType.from_str(distance_type)
        surrogate_type = SurrogateType.from_str(surrogate_type)

        if mode not in ("classification", "regression"):
            raise ValueError("mode must be 'classification' or 'regression'.")

        if config is None:
            config = TabularConfig(
                mode=mode,
                num_perturbations=num_perturbations,
                num_distribution_samples=num_distribution_samples,
                local_noise=local_noise,
                perturbation_noise=perturbation_noise,
                seed=seed,
                epsilon=epsilon,
                kernel_width=kernel_width,
                ridge_alpha=ridge_alpha,
                min_valid_ratio=min_valid_ratio,
                distance_type=distance_type,
                surrogate_type=surrogate_type,
                use_best_surrogate=use_best_surrogate,
                device=device,
                validate_normalization=validate_normalization,
                return_p_value=return_p_value,
                n_bootstrap=n_bootstrap,
            )

        if (
            getattr(config, "use_best_surrogate", True)
            or not config.surrogate_type.is_linear_model  # type: ignore[attr-defined]
        ):
            logger.warning(
                "Using a non-linear surrogate model or enabling 'use_best_surrogate' "
                "can replace a black-box model with another complex model, "
                "sacrificing local interpretability. The scientific community highly "
                "recommends utilizing simple linear models (e.g., LIME, OLS) to "
                "guarantee transparent and additive feature attributions."
            )

        super().__init__(config)
        self.state = TabularState()
        self.state.model = TabularModelAdapter(
            model=model, device=getattr(config, "device", "cpu")
        )

        self._rng = np.random.default_rng(self.config.seed)  # type: ignore[union-attr]

    def _generate_instance_distribution(
        self, instance: np.ndarray, num_features: int, noise: float, samples: int
    ) -> np.ndarray:
        """Create local Gaussian distributions for each feature.

        Args:
            instance: Target instance to explain.
            num_features: Number of features.
            noise: Variance parameter for normal distribution.
            samples: Number of observations per distribution.

        Returns:
            np.ndarray: Matrix of the local distribution.

        """
        distribution = np.zeros((samples, num_features))
        for i in range(num_features):
            distribution[:, i] = instance[i] + self._rng.normal(0, noise, samples)
        return distribution

    def explain(
        self,
        instance: np.ndarray | Sequence[Any],
        feature_names: Sequence[str] | None = None,
        fidelity_plot: bool = False,
        **kwargs: Any,  # noqa: ANN401
    ) -> TabularXWhyResult:
        """Generate an explanation using the specified distance algorithm.

        Args:
            instance: Target instance array of shape [n_features].
            feature_names: Optional sequence specifying column names.
            fidelity_plot: Rendering fidelity scatter plot.
            **kwargs: Additional parameters.

        Returns:
            TabularXWhyResult: The structured outcome containing weights,
                distances, and surrogate coefficients.

        Raises:
            ValueError: If the instance is empty or not 1D, if configuration
                sample counts are invalid, or if all perturbations fail.
            RuntimeError: If the tabular model is not initialized.

        """
        cfg: TabularConfig = self.config  # type: ignore[assignment]
        instance_arr = np.asarray(instance, dtype=np.float64)

        if instance_arr.ndim != 1 or instance_arr.size == 0:
            raise ValueError("Instance must be a non-empty 1D array of features.")

        if cfg.num_perturbations <= 0 or cfg.num_distribution_samples <= 0:
            raise ValueError(
                "num_perturbations and num_distribution_samples must be positive."
            )

        if self.state.model is None:
            raise RuntimeError("Tabular model is not initialized.")

        if cfg.validate_normalization and np.abs(np.mean(instance_arr)) > 5.0:
            logger.warning(
                "Instance appears not normalized. Ensure you pass standardized data."
            )

        num_features = len(instance_arr)

        # 1. Generate base perturbation samples
        x_matrix = self._rng.normal(0, 1, size=(cfg.num_perturbations, num_features))

        # 2. Local distribution around original instance
        instance_dist = self._generate_instance_distribution(
            instance=instance_arr,
            num_features=num_features,
            noise=cfg.local_noise,
            samples=cfg.num_distribution_samples,
        )

        y_target = np.zeros((cfg.num_perturbations,))
        distances = np.zeros((cfg.num_perturbations,))

        return_p_val = getattr(cfg, "return_p_value", False)
        n_bootstrap = getattr(cfg, "n_bootstrap", 1000)

        p_values_matrix = (
            np.zeros((cfg.num_perturbations, num_features)) if return_p_val else None
        )

        logger.info(
            "Computing distances for %d perturbations...", cfg.num_perturbations
        )

        # 3. Main Loop
        for idx, sample in enumerate(x_matrix):
            sample_dist = self._generate_instance_distribution(
                instance=sample,
                num_features=num_features,
                noise=cfg.perturbation_noise,
                samples=cfg.num_distribution_samples,
            )

            preds = np.asarray(self.state.model.predict(sample_dist))
            if preds.size == 0:
                y_target[idx] = float("nan")
                distances[idx] = float("nan")
                if p_values_matrix is not None:
                    p_values_matrix[idx, :] = float("nan")
                continue

            if cfg.mode == "classification":
                int_preds = preds.astype(int).ravel()
                if np.any(int_preds < 0):
                    y_target[idx] = float("nan")
                else:
                    y_target[idx] = float(np.bincount(int_preds).argmax())
            else:
                y_target[idx] = float(np.mean(preds))

            # ==============================
            # Compute distance (per feature)
            # ==============================
            dist_total = 0.0
            for j in range(num_features):
                res = calculate_distance(
                    metric=cfg.distance_type,
                    source=instance_dist[:, j],
                    target=sample_dist[:, j],
                    return_p_value=return_p_val,
                    n_bootstrap=n_bootstrap,
                )

                if isinstance(res, tuple):
                    p_val, dist_val = res
                    if p_values_matrix is not None:
                        p_values_matrix[idx, j] = p_val
                else:
                    dist_val = res

                dist_total += float(dist_val)

            distances[idx] = dist_total

        # ---------------------------------------------------------
        # Distance Validation & Filtering setup:
        # Convert distances to numpy array and drop non-finite (inf/NaN) values.
        # ---------------------------------------------------------
        logger.info("Validating perturbation distances...")
        distances_raw = np.array(distances, dtype=float)

        # Identify valid (non-infinite, non-NaN) distances
        valid_mask = np.isfinite(distances_raw) & np.isfinite(y_target)
        valid_count = int(np.sum(valid_mask))
        total_count = len(valid_mask)
        valid_ratio = valid_count / total_count

        # Check validity threshold and warn if insufficient
        min_valid_ratio = cfg.min_valid_ratio

        if valid_count == 0:
            error_msg = (
                "All perturbations failed (0 valid distances). Cannot fit the "
                "surrogate model with an empty dataset. Aborting explanation."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)
        if valid_ratio < min_valid_ratio:
            logger.warning(
                "Low valid perturbation ratio. Only %.1f%% succeeded (%d/%d). "
                "Training surrogate model with reduced sample size, which may "
                "lead to unstable explanations.",
                valid_ratio * 100,
                valid_count,
                total_count,
            )

        # Filter arrays to drop failed evaluations cleanly
        valid_indices = np.where(valid_mask)[0]
        distances_valid = distances_raw[valid_mask]

        masks_as_arrays: list[np.ndarray] = [
            np.array(x_matrix[i], dtype=float) for i in valid_indices
        ]
        x_valid = np.vstack(masks_as_arrays)
        y_valid = np.asarray(y_target)[valid_mask]

        # Surrogate Training via Framework
        if cfg.use_best_surrogate:
            logger.info("Searching for optimal surrogate model...")
            method, score = SurrogateTrainer.find_best(
                x=x_valid,
                y=y_valid,
                distances=distances_valid,
                seed=cfg.seed,
                kernel_width=cfg.kernel_width,
                epsilon=cfg.epsilon,
                ridge_alpha=cfg.ridge_alpha,
                normalize_distances=False,
            )
            logger.info(
                "Optimization complete. Selected surrogate model:"
                " '%s' (Best Score: %.4f)",
                method.value,
                score,
            )
        else:
            method = cfg.surrogate_type  # type: ignore[assignment]
            logger.info("Skipping surrogate search. Using default: '%s'", method.value)

        weights = SurrogateTrainer.compute_weights(
            method=method,
            distances=distances_valid,
            kernel_width=cfg.kernel_width,
            epsilon=cfg.epsilon,
            normalize_distances=False,
        )

        logger.info("Training surrogate model (%s)...", method.value)
        surrogate = SurrogateFactory.create(
            method=method,
            seed=cfg.seed,
            ridge_alpha=cfg.ridge_alpha,
        )
        surrogate.fit(x_valid, y_valid, weights)

        coeffs = surrogate.coefficients()
        y_pred_valid = surrogate.predict(x_valid)

        metrics = RegressionMetrics.calculate(
            y_true=y_valid,
            y_pred=y_pred_valid,
            weights=weights,
            num_features=len(coeffs),
        )

        if cfg.mode == "classification":
            y_pred_valid = np.round(y_pred_valid).astype(int).flatten()
        else:
            y_pred_valid = y_pred_valid.flatten()

        raw_data: dict[str, Any] = {
            "x_matrix": x_valid,
            "y_target": y_valid,
            "y_pred": y_pred_valid,
            "weights": weights,
            "distances": distances_valid,
            "surrogate_method": method,
        }

        if p_values_matrix is not None:
            raw_data["p_values"] = p_values_matrix[valid_mask]

        result = TabularXWhyResult(
            coefficients=coeffs,
            metrics=metrics,
            raw_data=raw_data,
            instance=instance_arr,
            feature_list=list(feature_names) if feature_names is not None else [],
            base_values=0.0,
        )

        if fidelity_plot:
            logger.info("Rendering fidelity plot as requested...")
            result.plot(show=True)

        return result
