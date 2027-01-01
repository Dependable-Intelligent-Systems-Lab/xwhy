"""Graph and SMILES explainer implementation following xwhy conventions."""

from __future__ import annotations

import contextlib
import dataclasses
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from xwhy.core.config import GraphConfig, ModelAdapterConfig
from xwhy.core.explainer import BaseExplainer
from xwhy.core.result import GraphXWhyResult
from xwhy.core.states import GraphState
from xwhy.core.types import BatchFormat
from xwhy.distance.graph import calculate_spectral_distances
from xwhy.distance.types import DistanceType
from xwhy.logger import logger
from xwhy.metrics.regression import RegressionMetricResult, RegressionMetrics
from xwhy.models.graph.adapters.batch_builders import (
    BatchBuilderLike,
    GraphInputSpec,
)
from xwhy.models.graph.adapters.instance import (
    AdaptedInstance,
    adapt_instance_to_graph,
)
from xwhy.models.graph.adapters.models import (
    BaseGraphModelAdapter,
    _coerce_input_spec,
    _resolve_model_adapter,
    _with_device_fallback,
)
from xwhy.perturbation.graph import perturb_graph_edges, perturb_graph_nodes
from xwhy.surrogate.factory import SurrogateFactory
from xwhy.surrogate.trainer import SurrogateTrainer
from xwhy.surrogate.types import SurrogateType
from xwhy.utils.graph import clone_isolated_graph

InputSpecLike = GraphInputSpec | BatchFormat | Mapping[str, Any]


class GraphExplainer(BaseExplainer):
    """Explainer for graph and SMILES prediction models across GNN backends.

    Delegates input normalization to ``InstanceAdapter`` and model execution to
    ``BaseGraphModelAdapter`` instances resolved from ``GraphConfig.model_adapter``
    (including declarative input specs, custom batch builders, and subclasses).
    """

    def __init__(
        self,
        config: GraphConfig | None = None,
        model: Any | None = None,  # noqa: ANN401
        instance: Any | None = None,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        """Initialize the Graph explainer.

        Args:
            config: Optional ``GraphConfig`` instance.
            model: Optional model instance, callable, or ``BaseGraphModelAdapter``.
            instance: Optional target input instance (graph, SMILES, Mol, etc.).
            **kwargs: Optional configuration overrides passed to ``GraphConfig``.

        Raises:
            ValueError: If ``config.distance_type`` is not a graph metric.

        """
        if config is None:
            config_kwargs: dict[str, Any] = dict(kwargs)
            if model is not None:
                config_kwargs["model"] = model
            if instance is not None:
                config_kwargs["instance"] = instance
            config = GraphConfig(**config_kwargs)

        distance_type = DistanceType.from_str(config.distance_type)
        if not distance_type.is_graph_metric:
            raise ValueError(
                f"Unsupported distance_type '{distance_type.value}' for GraphExplainer."
            )

        super().__init__(config)
        cfg = self._cfg()
        self.state = GraphState(device=str(cfg.device))
        self._initialize(model=model)

    def _cfg(self) -> GraphConfig:
        """Return typed ``GraphConfig`` instance bound to this explainer.

        Returns:
            GraphConfig: Active explainer configuration.

        """
        return self.config  # type: ignore[return-value]

    def _adapter_cfg(self) -> ModelAdapterConfig:
        """Return the consolidated ``ModelAdapterConfig`` from ``config``.

        Returns:
            ModelAdapterConfig: Synchronized model adapter settings.

        """
        cfg = self._cfg()
        resolver = getattr(cfg, "resolved_model_adapter", None)
        if callable(resolver):
            resolved = resolver()
            if isinstance(resolved, ModelAdapterConfig):
                return resolved
        return cfg.model_adapter

    def _build_or_update_adapter(
        self,
        target_model: Any,  # noqa: ANN401
        input_spec: InputSpecLike | None = None,
        batch_builder: BatchBuilderLike | None = None,
    ) -> BaseGraphModelAdapter:
        """Resolve a ``BaseGraphModelAdapter`` and apply optional spec/builder.

        Args:
            target_model: Model instance, callable, or existing adapter.
            input_spec: Optional per-call ``GraphInputSpec``, format literal, or
                mapping override.
            batch_builder: Optional per-call ``GraphBatchBuilder`` or callable.

        Returns:
            BaseGraphModelAdapter: Configured adapter ready for inference.

        Raises:
            ValueError: If ``input_spec`` contains an unsupported batch format.

        """
        cfg = self._cfg()
        adapter = _resolve_model_adapter(target_model, cfg)
        adapter_cfg = self._adapter_cfg()

        if input_spec is not None:
            adapter.input_spec = _coerce_input_spec(input_spec, device=adapter.device)
        elif (
            adapter_cfg.input_spec is not None
            and adapter.input_spec == GraphInputSpec()
        ):
            adapter.input_spec = _coerce_input_spec(
                adapter_cfg.input_spec, device=adapter.device
            )
        elif adapter.input_spec.device is None and adapter.device is not None:
            adapter.input_spec = _with_device_fallback(
                adapter.input_spec, adapter.device
            )

        if batch_builder is not None:
            adapter.batch_builder = batch_builder
        if adapter.builder_name is None and adapter_cfg.builder_name is not None:
            adapter.builder_name = adapter_cfg.builder_name

        return adapter

    def _initialize(self, model: Any | None = None) -> None:  # noqa: ANN401
        """Initialize runtime state resources for graph explanation.

        Args:
            model: Optional model override; falls back to ``config.model``.

        """
        cfg = self._cfg()
        target_model = model if model is not None else cfg.model
        self.state.model = (
            self._build_or_update_adapter(target_model)
            if target_model is not None
            else None
        )

    @staticmethod
    def _sanitize_1d(values: Any, fallback: float = 0.0) -> np.ndarray:  # noqa: ANN401
        """Convert input into a finite 1-D ``float64`` NumPy array.

        Args:
            values: Array-like input values.
            fallback: Replacement value for NaN or infinite entries.

        Returns:
            np.ndarray: Sanitized 1-D ``float64`` array.

        """
        arr = np.asarray(values, dtype=np.float64).ravel()
        if arr.size == 0:
            return np.empty(0, dtype=np.float64)
        return np.nan_to_num(arr, nan=fallback, posinf=fallback, neginf=fallback)

    @staticmethod
    def _sanitize_2d(masks: Any) -> np.ndarray:  # noqa: ANN401
        """Convert perturbation masks into a finite 2-D ``float64`` matrix.

        Args:
            masks: 1-D or 2-D mask array-like input.

        Returns:
            np.ndarray: Sanitized 2-D ``float64`` array.

        """
        arr = np.asarray(masks, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.size == 0:
            return np.empty((0, 0), dtype=np.float64)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    def _resolve_adapted_instance(
        self,
        instance: Any | None = None,  # noqa: ANN401
    ) -> AdaptedInstance:
        """Resolve an input instance into a normalized ``AdaptedInstance``.

        Args:
            instance: Target graph, SMILES string, RDKit molecule,
                ``AdaptedInstance``, or ``GraphsTuple`` container; falls back
                to ``config.instance``.

        Returns:
            AdaptedInstance: Normalized graph container with provenance and
                atom/bond mapping metadata.

        Raises:
            ValueError: If no instance is provided or adaptation fails.
            TypeError: If the instance type is unsupported.
            ImportError: If RDKit is required for molecular inputs and missing.

        """
        cfg = self._cfg()
        raw_instance = instance if instance is not None else cfg.instance
        if raw_instance is None:
            raise ValueError("'instance' must be provided to GraphExplainer.")
        if isinstance(raw_instance, AdaptedInstance):
            return raw_instance
        if isinstance(raw_instance, nx.Graph):
            embedded = raw_instance.graph.get("adapted_instance")
            if isinstance(embedded, AdaptedInstance):
                return embedded
        return adapt_instance_to_graph(raw_instance, config=cfg)

    def _resolve_graph(self, instance: Any | None = None) -> nx.Graph:  # noqa: ANN401
        """Resolve and normalize an input instance into an ``nx.Graph``.

        Args:
            instance: Optional input override; falls back to ``config.instance``.

        Returns:
            nx.Graph: Normalized NetworkX graph associated with the input.

        Raises:
            ValueError: If no instance is provided.
            TypeError: If the instance type is unsupported.
            ImportError: If RDKit is required for molecular inputs and missing.

        """
        if isinstance(instance, nx.Graph):
            return instance
        return self._resolve_adapted_instance(instance).graph

    def _empty_result(
        self,
        method: SurrogateType,
        num_features: int,
        graph: nx.Graph | None,
        explain_type: str,
    ) -> GraphXWhyResult:
        """Build a zero-initialized ``GraphXWhyResult`` for degenerate inputs.

        Args:
            method: Surrogate type used to initialize the empty surrogate.
            num_features: Number of node or edge features.
            graph: Associated NetworkX graph, if available.
            explain_type: Explanation granularity (``"node"`` or ``"edge"``).

        Returns:
            GraphXWhyResult: Zero-initialized explanation result.

        """
        cfg = self._cfg()
        coeff = np.zeros(max(0, num_features), dtype=np.float64)
        odds = np.ones_like(coeff, dtype=np.float64)
        top_features = np.empty(0, dtype=int)
        bounded = np.zeros_like(coeff, dtype=np.float64)
        surrogate = SurrogateFactory.create(
            method=method,
            seed=int(cfg.seed),
            ridge_alpha=float(cfg.ridge_alpha),
        )
        empty_metrics = RegressionMetrics.calculate(
            y_true=np.zeros(1, dtype=np.float64),
            y_pred=np.zeros(1, dtype=np.float64),
            weights=np.ones(1, dtype=np.float64),
            num_features=max(1, num_features),
        )
        return GraphXWhyResult(
            coefficients=coeff,
            metrics=empty_metrics,
            raw_data={
                "x_matrix": np.empty((0, max(0, num_features)), dtype=np.float64),
                "y_target": np.empty(0, dtype=np.float64),
                "y_pred": np.empty(0, dtype=np.float64),
                "weights": np.empty(0, dtype=np.float64),
                "distances": np.empty(0, dtype=np.float64),
                "surrogate_method": method,
                "spectral_sign_reduction": cfg.spectral_sign_reduction,
            },
            odds=odds,
            top_features=top_features,
            bounded_coefficients=bounded,
            surrogate=surrogate,
            graph=graph,
            explain_type=explain_type,
        )

    def _generate_perturbations(
        self,
        num_features: int,
        num_perturb: int,
    ) -> np.ndarray:
        """Generate deterministic binary perturbation masks.

        Args:
            num_features: Number of nodes or edges to mask.
            num_perturb: Total number of perturbation samples to generate.

        Returns:
            np.ndarray: Binary mask matrix of shape ``(num_perturb, num_features)``.

        """
        cfg = self._cfg()
        rng = np.random.default_rng(seed=int(cfg.seed))
        keep_prob = 0.8 if cfg.perturbation_mode == "soft" else 0.5
        n_samples = max(0, int(num_perturb))
        masks = rng.binomial(1, keep_prob, size=(n_samples, num_features)).astype(int)
        if n_samples > 0:
            masks[0] = np.ones(num_features, dtype=int)
        return masks

    def _score_perturbed_graphs(
        self,
        input_graph: nx.Graph,
        perturbations: np.ndarray,
        explain_type: Literal["node", "edge"],
        target_class_idx: int | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Perturb graphs, compute distances, and score predictions via adapter.

        Args:
            input_graph: Reference NetworkX graph.
            perturbations: Binary perturbation masks of shape ``(N, F)``.
            explain_type: Granularity to perturb (``"node"`` or ``"edge"``).
            target_class_idx: Optional explicit class index override.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: Aligned ``(valid_masks,
                predictions, distances)`` arrays.

        Raises:
            RuntimeError: If the model adapter is not initialized.

        """
        cfg = self._cfg()
        adapter_cfg = self._adapter_cfg()
        perturb_arr = np.asarray(perturbations, dtype=int)
        if perturb_arr.ndim != 2 or perturb_arr.shape[0] == 0:
            return (
                np.empty((0, 0), dtype=int),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )

        n_samples, n_features = perturb_arr.shape
        ones_row = np.ones(n_features, dtype=int)
        base_graph = clone_isolated_graph(input_graph)

        valid_masks_list: list[np.ndarray] = []
        valid_graphs: list[nx.Graph] = []
        dist_values = np.empty(n_samples, dtype=np.float64)
        valid_count = 0
        dropped_empty_count = 0

        for idx in range(n_samples):
            mask = perturb_arr[idx]
            p_graph = (
                perturb_graph_nodes(base_graph, mask, mode=cfg.perturbation_mode)
                if explain_type == "node"
                else perturb_graph_edges(base_graph, mask, mode=cfg.perturbation_mode)
            )
            if p_graph.number_of_nodes() == 0 or p_graph.number_of_edges() == 0:
                dropped_empty_count += 1
                continue

            if cfg.perturbation_mode == "soft":
                dist_score = float(np.mean(mask != ones_row))
            else:
                _, dist_score = calculate_spectral_distances(
                    base_graph,
                    p_graph,
                    metric=cfg.distance_type,
                    target_idx=cfg.spectral_target_idx,
                    sign_reduction=cfg.spectral_sign_reduction,
                )

            valid_masks_list.append(mask)
            valid_graphs.append(p_graph)
            dist_values[valid_count] = dist_score
            valid_count += 1

        if dropped_empty_count > 0 and cfg.perturbation_mode == "hard":
            logger.debug(
                f"Hard perturbation ({explain_type}): filtered out "
                f"{dropped_empty_count}/{n_samples} empty (0-node or 0-edge) "
                f"graphs; {valid_count} valid remain."
            )

        if valid_count == 0:
            logger.warning(
                f"Hard perturbation ({explain_type}) left 0 valid non-empty graphs out "
                f"of {n_samples} masks; returning empty aligned arrays."
            )
            return (
                np.empty((0, n_features), dtype=int),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )

        if valid_count == 1:
            logger.warning(
                f"Only 1 valid perturbed graph remained ({explain_type}, mode="
                f"{cfg.perturbation_mode}); surrogate fitting may have low "
                "sample diversity."
            )

        ref_positions = [
            i for i, m in enumerate(valid_masks_list) if np.array_equal(m, ones_row)
        ]
        ref_idx = ref_positions[0] if ref_positions else None

        adapter = self.state.model
        if adapter is None:
            raise RuntimeError("Graph model adapter is not initialized.")

        resolved_class = (
            target_class_idx
            if target_class_idx is not None
            else adapter_cfg.target_class_idx
        )
        predictions = np.asarray(
            adapter.predict(
                valid_graphs,
                target_class_idx=resolved_class,
                reference_idx=ref_idx,
            ),
            dtype=np.float64,
        ).ravel()

        valid_masks = np.vstack(valid_masks_list)
        distances = dist_values[:valid_count].copy()
        min_len = min(len(valid_masks), len(predictions), len(distances))
        if not (len(valid_masks) == len(predictions) == len(distances)):
            logger.warning(
                "Aligning output lengths to minimum valid count (%d): "
                "masks=%d, preds=%d, dists=%d.",
                min_len,
                len(valid_masks),
                len(predictions),
                len(distances),
            )
        return valid_masks[:min_len], predictions[:min_len], distances[:min_len]

    def _select_surrogate(
        self,
        valid_masks: np.ndarray,
        predictions: np.ndarray,
        distances: np.ndarray,
        log_search: bool,
    ) -> SurrogateType:
        """Select the surrogate method deterministically from config and scores.

        Args:
            valid_masks: Valid perturbation mask matrix.
            predictions: Model prediction vector for valid graphs.
            distances: Distance vector relative to the reference graph.
            log_search: Whether to emit an info log message when searching for a
                surrogate.

        Returns:
            SurrogateType: Selected surrogate model type.

        """
        cfg = self._cfg()
        base_method = SurrogateType.from_str(cfg.surrogate_type)
        x_2d = self._sanitize_2d(valid_masks)
        y_1d = self._sanitize_1d(predictions)
        d_1d = self._sanitize_1d(distances)

        if bool(cfg.find_best_linear_surrogate):
            if log_search:
                logger.info("Searching for optimal interpretable linear surrogate...")
            selected, _ = SurrogateTrainer.find_best_linear(
                x=x_2d,
                y=y_1d,
                distances=d_1d,
                seed=int(cfg.seed),
                kernel_width=float(cfg.kernel_width),
                epsilon=float(cfg.epsilon),
                ridge_alpha=float(cfg.ridge_alpha),
                normalize_distances=False,
            )
            return selected

        if bool(cfg.use_best_surrogate):
            if log_search:
                logger.info("Searching for optimal surrogate model...")
            selected, _ = SurrogateTrainer.find_best(
                x=x_2d,
                y=y_1d,
                distances=d_1d,
                seed=int(cfg.seed),
                kernel_width=float(cfg.kernel_width),
                epsilon=float(cfg.epsilon),
                ridge_alpha=float(cfg.ridge_alpha),
                normalize_distances=False,
            )
            return selected

        return base_method

    def _fit_coefficients(
        self,
        method: SurrogateType,
        x_2d: np.ndarray,
        y_1d: np.ndarray,
        distances_1d: np.ndarray,
    ) -> tuple[Any, np.ndarray, np.ndarray]:
        """Compute weights and fit the surrogate model.

        Args:
            method: Surrogate method to instantiate and fit.
            x_2d: Sanitized 2-D perturbation feature matrix.
            y_1d: Sanitized 1-D target prediction vector.
            distances_1d: Sanitized 1-D distance vector.

        Returns:
            tuple[Any, np.ndarray, np.ndarray]: Tuple of ``(surrogate, coeff,
                weights)``.

        """
        cfg = self._cfg()
        n_samples, n_features = x_2d.shape
        kw = (
            float(cfg.kernel_width)
            if math.isfinite(float(cfg.kernel_width))
            and float(cfg.kernel_width) > 1e-12
            else 0.25
        )
        eps = (
            float(cfg.epsilon)
            if math.isfinite(float(cfg.epsilon)) and float(cfg.epsilon) >= 0.0
            else 0.0
        )

        weights = self._sanitize_1d(
            SurrogateTrainer.compute_weights(
                method=method,
                distances=distances_1d,
                kernel_width=kw,
                epsilon=eps,
                normalize_distances=False,
            ),
            fallback=1.0,
        )
        if weights.size != n_samples or float(np.sum(np.abs(weights))) <= 1e-15:
            weights = np.ones(n_samples, dtype=np.float64)

        surrogate = SurrogateFactory.create(
            method=method,
            seed=int(cfg.seed),
            ridge_alpha=float(cfg.ridge_alpha),
        )
        if float(np.ptp(y_1d)) <= 1e-15:
            with contextlib.suppress(Exception):
                surrogate.fit(x_2d, y_1d, weights)

            return surrogate, np.zeros(n_features, dtype=np.float64), weights

        try:
            surrogate.fit(x_2d, y_1d, weights)
            coeff = self._sanitize_1d(surrogate.coefficients())
            if coeff.size == n_features:
                return surrogate, coeff, weights
        except Exception as exc:
            logger.warning(
                "Surrogate fit failed for '%s' (%s); falling back to %s.",
                method.value,
                exc,
                SurrogateType.LIME_RIDGE.value,
            )

        fallback = SurrogateFactory.create(
            method=SurrogateType.LIME_RIDGE,
            seed=int(cfg.seed),
            ridge_alpha=float(cfg.ridge_alpha),
        )
        fallback.fit(x_2d, y_1d, weights)
        fb_coeff = self._sanitize_1d(fallback.coefficients())
        if fb_coeff.size != n_features:
            fb_coeff = np.zeros(n_features, dtype=np.float64)
        return fallback, fb_coeff, weights

    @classmethod
    def _sparsify_top_k(cls, coeff: np.ndarray, top_k: int | None) -> np.ndarray:
        """Keep the top-k largest-magnitude coefficients and zero the rest.

        Args:
            coeff: 1-D attribution coefficient array.
            top_k: Maximum number of coefficients to retain, or ``None``.

        Returns:
            np.ndarray: Sparsified coefficient array.

        """
        arr = cls._sanitize_1d(coeff).copy()
        if top_k is None or arr.size == 0:
            return arr
        k_val = min(int(top_k), arr.size)
        if k_val <= 0:
            return np.zeros_like(arr)
        if k_val >= arr.size:
            return arr
        keep_idx = np.argpartition(np.abs(arr), -k_val)[-k_val:]
        mask = np.zeros(arr.shape, dtype=bool)
        mask[keep_idx] = True
        arr[~mask] = 0.0
        return arr

    def _export_fidelity_csv(
        self,
        metrics: RegressionMetricResult,
        explain_type: str,
        method_name: str,
        num_perturbations: int,
    ) -> None:
        """Export fidelity metrics CSV when ``output_dir`` is configured.

        Args:
            metrics: Computed regression fidelity metrics.
            explain_type: Granularity explained (``"node"`` or ``"edge"``).
            method_name: Surrogate method identifier.
            num_perturbations: Number of requested perturbations.

        """
        cfg = self._cfg()
        rows: list[dict[str, str]] = [
            {
                "Category": "Configuration",
                "Parameter / Metric": "explain_type",
                "Value": explain_type,
            },
            {
                "Category": "Configuration",
                "Parameter / Metric": "num_perturbations",
                "Value": str(num_perturbations),
            },
            {
                "Category": "Configuration",
                "Parameter / Metric": "num_top_features",
                "Value": str(cfg.num_top_features),
            },
            {
                "Category": "Configuration",
                "Parameter / Metric": "distance_type",
                "Value": str(cfg.distance_type),
            },
            {
                "Category": "Configuration",
                "Parameter / Metric": "surrogate_type",
                "Value": method_name,
            },
        ]
        for key, val in dataclasses.asdict(metrics).items():
            rows.append(
                {
                    "Category": "Fidelity Metric",
                    "Parameter / Metric": key,
                    "Value": f"{val:.6f}" if isinstance(val, float) else str(val),
                }
            )
        out_path = Path(cfg.output_dir) / f"graph_{explain_type}_fidelity_report.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8")
        logger.info(f"Fidelity matrix report CSV successfully exported to: {out_path}")

    def _explain_single(
        self,
        graph: nx.Graph,
        explain_type: Literal["node", "edge"],
        num_perturbations: int | None,
        calculate_fidelity: bool,
        target_class_idx: int | None,
    ) -> GraphXWhyResult:
        """Run explanation for a single granularity (``"node"`` or ``"edge"``).

        Args:
            graph: Normalized target NetworkX graph.
            explain_type: Granularity to explain.
            num_perturbations: Optional perturbation count override.
            calculate_fidelity: Whether to compute fidelity metrics and CSV report.
            target_class_idx: Optional target class index override.

        Returns:
            GraphXWhyResult: Explanation result for the requested granularity.

        """
        cfg = self._cfg()
        num_features = (
            graph.number_of_nodes()
            if explain_type == "node"
            else graph.number_of_edges()
        )
        default_method = SurrogateType.from_str(cfg.surrogate_type)

        if num_features <= 0:
            return self._empty_result(
                method=default_method,
                num_features=0,
                graph=graph,
                explain_type=explain_type,
            )

        n_perturb = (
            int(num_perturbations)
            if num_perturbations is not None
            else int(cfg.num_perturbations)
        )
        masks = self._generate_perturbations(
            num_features=num_features, num_perturb=n_perturb
        )
        valid_masks, predictions, distances = self._score_perturbed_graphs(
            input_graph=graph,
            perturbations=masks,
            explain_type=explain_type,
            target_class_idx=target_class_idx,
        )

        if valid_masks.shape[0] == 0:
            logger.warning(
                f"No valid perturbed graphs remained for explain_type='{explain_type}'."
            )
            return self._empty_result(
                method=default_method,
                num_features=num_features,
                graph=graph,
                explain_type=explain_type,
            )

        method = self._select_surrogate(
            valid_masks=valid_masks,
            predictions=predictions,
            distances=distances,
            log_search=calculate_fidelity,
        )
        x_2d = self._sanitize_2d(valid_masks)
        y_1d = self._sanitize_1d(predictions)
        d_1d = self._sanitize_1d(distances)

        surrogate, coeff, weights = self._fit_coefficients(
            method=method,
            x_2d=x_2d,
            y_1d=y_1d,
            distances_1d=d_1d,
        )
        self.state.surrogate = surrogate

        odds = np.exp(np.clip(coeff, -500.0, 500.0))
        top_k_feat = min(int(cfg.num_top_features), coeff.size)
        top_features = (
            np.argsort(np.abs(coeff))[-top_k_feat:]
            if top_k_feat > 0
            else np.empty(0, dtype=int)
        )

        abs_coeff = np.abs(coeff)
        max_abs = float(np.max(abs_coeff)) if abs_coeff.size > 0 else 0.0
        if max_abs <= 1e-15 or not math.isfinite(max_abs):
            bounded = np.zeros_like(coeff, dtype=np.float64)
        else:
            bounded = self._sanitize_1d(
                normalize(abs_coeff[:, np.newaxis], axis=0, norm="max").ravel()
            )

        sparsity_k = cfg.sparsity_top_k
        if sparsity_k is not None:
            coeff = self._sparsify_top_k(coeff, sparsity_k)
            bounded = self._sparsify_top_k(bounded, sparsity_k)

        y_pred = self._sanitize_1d(surrogate.predict(x_2d))
        metrics = RegressionMetrics.calculate(
            y_true=y_1d,
            y_pred=y_pred,
            weights=weights,
            num_features=len(coeff),
        )
        if calculate_fidelity:
            self._export_fidelity_csv(
                metrics=metrics,
                explain_type=explain_type,
                method_name=method.value,
                num_perturbations=n_perturb,
            )

        return GraphXWhyResult(
            coefficients=coeff,
            metrics=metrics,
            raw_data={
                "x_matrix": x_2d,
                "y_target": y_1d,
                "y_pred": y_pred,
                "weights": weights,
                "distances": d_1d,
                "surrogate_method": method,
                "spectral_sign_reduction": cfg.spectral_sign_reduction,
            },
            odds=odds,
            top_features=top_features,
            bounded_coefficients=bounded,
            surrogate=surrogate,
            graph=graph,
            explain_type=explain_type,
        )

    def explain(
        self,
        instance: Any | None = None,  # noqa: ANN401
        model: Any | None = None,  # noqa: ANN401
        explain_mode: Literal["both", "node", "edge"] | None = None,
        num_perturbations: int | None = None,
        calculate_fidelity: bool = True,
        target_class_idx: int | None = None,
        input_spec: InputSpecLike | None = None,
        batch_builder: BatchBuilderLike | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> GraphXWhyResult:
        """Generate an explanation for a graph or SMILES instance.

        Args:
            instance: Target graph, SMILES string, RDKit molecule,
                ``AdaptedInstance``, or container; falls back to
                ``config.instance`` when ``None``.
            model: Optional model override for this explanation call.
            explain_mode: Optional mode override (``"both"``, ``"node"``, or
                ``"edge"``); defaults to ``config.explain_mode``.
            num_perturbations: Optional override for number of perturbations.
            calculate_fidelity: Whether to compute fidelity metrics and CSV report.
            target_class_idx: Optional target class index for multi-class outputs.
            input_spec: Optional per-call ``GraphInputSpec``, format literal, or
                mapping override.
            batch_builder: Optional per-call ``GraphBatchBuilder`` or callable.
            **kwargs: Additional keyword arguments for compatibility.

        Returns:
            GraphXWhyResult: Structured explanation result (with ``edge_result``
            populated when ``mode == "both"``).

        Raises:
            ValueError: If ``explain_mode`` is invalid or no instance is
                available from ``instance`` or ``config.instance``.

        """
        del kwargs
        cfg = self._cfg()
        mode: Literal["both", "node", "edge"] = (
            explain_mode if explain_mode is not None else cfg.explain_mode
        )
        if mode not in ("both", "node", "edge"):
            raise ValueError("explain_mode must be 'both', 'node', or 'edge'.")

        raw_instance = instance if instance is not None else cfg.instance
        if raw_instance is None:
            raise ValueError("'instance' must be provided to GraphExplainer.")

        adapted: AdaptedInstance | None = None
        if isinstance(raw_instance, AdaptedInstance):
            adapted = raw_instance
            graph = adapted.graph
        elif isinstance(raw_instance, nx.Graph):
            graph = raw_instance
            embedded = graph.graph.get("adapted_instance")
            if isinstance(embedded, AdaptedInstance):
                adapted = embedded
        else:
            adapted = self._resolve_adapted_instance(raw_instance)
            graph = adapted.graph

        self.state.graph = graph

        target_model = (
            model
            if model is not None
            else (self.state.model if self.state.model is not None else cfg.model)
        )
        if target_model is not None:
            self.state.model = self._build_or_update_adapter(
                target_model=target_model,
                input_spec=input_spec,
                batch_builder=batch_builder,
            )

        graph_meta = (
            graph.graph if isinstance(getattr(graph, "graph", None), dict) else {}
        )
        provenance_data: dict[str, Any] = {}
        graph_smiles = graph_meta.get("smiles")
        mapping_smiles: Any = None
        if adapted is not None:
            provenance_data["adapted_instance"] = adapted
            mapping = getattr(adapted, "mapping", None)
            mapping_smiles = getattr(mapping, "smiles", None)

        if (
            isinstance(raw_instance, nx.Graph)
            and isinstance(graph_smiles, str)
            and graph_smiles.strip()
        ):
            smiles: Any = graph_smiles
        else:
            smiles = (
                mapping_smiles
                if (isinstance(mapping_smiles, str) and mapping_smiles.strip())
                else graph_smiles
            )

        if isinstance(smiles, str) and smiles.strip():
            provenance_data["smiles"] = smiles.strip()

        if mode == "both":
            node_res = self._explain_single(
                graph=graph,
                explain_type="node",
                num_perturbations=num_perturbations,
                calculate_fidelity=calculate_fidelity,
                target_class_idx=target_class_idx,
            )
            edge_res = self._explain_single(
                graph=graph,
                explain_type="edge",
                num_perturbations=num_perturbations,
                calculate_fidelity=calculate_fidelity,
                target_class_idx=target_class_idx,
            )
            merged_raw = {
                **(node_res.raw_data if isinstance(node_res.raw_data, dict) else {}),
                **provenance_data,
                "edge_raw_data": edge_res.raw_data,
            }
            return GraphXWhyResult(
                coefficients=node_res.coefficients,
                metrics=node_res.metrics,
                raw_data=merged_raw,
                base_values=node_res.base_values,
                odds=node_res.odds,
                top_features=node_res.top_features,
                bounded_coefficients=node_res.bounded_coefficients,
                surrogate=node_res.surrogate,
                graph=graph,
                explain_type="both",
                edge_result=edge_res,
            )

        single_res = self._explain_single(
            graph=graph,
            explain_type=mode,
            num_perturbations=num_perturbations,
            calculate_fidelity=calculate_fidelity,
            target_class_idx=target_class_idx,
        )
        if provenance_data:
            base_raw = (
                single_res.raw_data if isinstance(single_res.raw_data, dict) else {}
            )
            single_res.raw_data = {**base_raw, **provenance_data}
        return single_res
