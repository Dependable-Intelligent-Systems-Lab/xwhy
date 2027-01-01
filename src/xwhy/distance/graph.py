"""Graph statistical and spectral distance computations."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Literal

import networkx as nx
import numpy as np
import scipy.linalg as la
from scipy.spatial.distance import cosine

from xwhy.distance.calculator import _DISTANCE_MAP, calculate_distance
from xwhy.distance.spectral_utils import cdf_dist, normalize_eigenv
from xwhy.distance.types import DistanceType
from xwhy.utils.graph import _is_multigraph


def validate_graph_distance_type(metric: str | DistanceType) -> DistanceType:
    """Validate that a distance metric is supported for graph comparisons.

    Args:
        metric: Distance metric enum or string identifier.

    Returns:
        Validated ``DistanceType`` instance.

    Raises:
        ValueError: If the metric is not valid for graph inputs.

    """
    metric_type = DistanceType.from_str(metric)
    is_graph_metric = getattr(metric_type, "is_graph_metric", None)
    if is_graph_metric is False or metric_type == DistanceType.WMD:
        raise ValueError(
            f"DistanceType '{metric_type.value}' is not valid for graph inputs."
        )
    return metric_type


class _GraphDistanceStrategy(ABC):
    """Strategy interface for computing 1-D graph distance metrics."""

    @abstractmethod
    def compute_1d(self, source: np.ndarray, target: np.ndarray) -> float:
        """Compute a non-negative finite distance between two 1-D arrays.

        Args:
            source: First 1-D numeric array.
            target: Second 1-D numeric array.

        Returns:
            Non-negative finite distance value.

        """


class _SafeCosineGraphStrategy(_GraphDistanceStrategy):
    """Zero-norm-safe cosine distance strategy for graph vectors."""

    def compute_1d(self, source: np.ndarray, target: np.ndarray) -> float:
        """Compute cosine distance with guards for empty or zero-norm vectors."""
        src = np.asarray(source, dtype=np.float64).ravel()
        tgt = np.asarray(target, dtype=np.float64).ravel()
        if src.size == 0 or tgt.size == 0:
            return 0.0

        norm_src = float(np.linalg.norm(src))
        norm_tgt = float(np.linalg.norm(tgt))
        eps = 1e-12
        if norm_src <= eps and norm_tgt <= eps:
            return 0.0
        if norm_src <= eps or norm_tgt <= eps:
            return 1.0

        if src.shape != tgt.shape:
            min_len = min(src.size, tgt.size)
            src = src[:min_len]
            tgt = tgt[:min_len]

        dist = float(cosine(src, tgt))
        return max(0.0, dist) if math.isfinite(dist) else 0.0


class _EcdfSquaredGraphStrategy(_GraphDistanceStrategy):
    """Squared ECDF difference strategy for Cramer-von Mises on graphs."""

    def compute_1d(self, source: np.ndarray, target: np.ndarray) -> float:
        """Compute integrated squared ECDF difference between two 1-D samples."""
        src = np.asarray(source, dtype=np.float64).ravel()
        tgt = np.asarray(target, dtype=np.float64).ravel()
        if src.size == 0 or tgt.size == 0:
            return 0.0

        grid = np.sort(np.concatenate([src, tgt]))
        widths = np.diff(grid)
        if widths.size == 0:
            return 0.0

        cdf_src = np.searchsorted(np.sort(src), grid, side="right") / float(src.size)
        cdf_tgt = np.searchsorted(np.sort(tgt), grid, side="right") / float(tgt.size)
        diffs_sq = (cdf_src[:-1] - cdf_tgt[:-1]) ** 2
        value = float(np.sum(diffs_sq * np.maximum(widths, 0.0)))
        return max(0.0, value) if math.isfinite(value) else 0.0


class _AndersonDarlingGraphStrategy(_GraphDistanceStrategy):
    """Variance-guarded two-sample Anderson-Darling strategy for graphs."""

    def compute_1d(self, source: np.ndarray, target: np.ndarray) -> float:
        """Compute a numerically guarded Anderson-Darling statistic."""
        src = np.asarray(source, dtype=np.float64).ravel()
        tgt = np.asarray(target, dtype=np.float64).ravel()
        n_src, n_tgt = src.size, tgt.size
        if n_src == 0 or n_tgt == 0:
            return 0.0

        combined = np.sort(np.concatenate([src, tgt]))
        widths = np.diff(combined)
        mask = widths > 0.0
        if not np.any(mask):
            return 0.0

        n_total = float(n_src + n_tgt)
        cdf_src = np.searchsorted(np.sort(src), combined, side="right") / float(n_src)
        cdf_tgt = np.searchsorted(np.sort(tgt), combined, side="right") / float(n_tgt)
        pooled_cdf = (n_src * cdf_src + n_tgt * cdf_tgt) / n_total

        denom = np.maximum(
            pooled_cdf[:-1] * (1.0 - pooled_cdf[:-1]) * n_total,
            1e-12,
        )
        num = (cdf_src[:-1][mask] - cdf_tgt[:-1][mask]) ** 2
        stat = float(np.sum((num / denom[mask]) * widths[mask]))
        return max(0.0, stat) if math.isfinite(stat) else 0.0


class _RouterFallbackGraphStrategy(_GraphDistanceStrategy):
    """Adapter delegating remaining graph metrics to xwhy's distance map."""

    def __init__(self, metric: DistanceType) -> None:
        """Initialize strategy for a given graph-compatible metric."""
        self._metric = metric

    def compute_1d(self, source: np.ndarray, target: np.ndarray) -> float:
        """Compute metric via existing 1-D implementation when available."""
        distance_cls = _DISTANCE_MAP.get(self._metric)
        if distance_cls is None:
            return 0.0
        calculator = distance_cls()
        compute_1d = getattr(calculator, "_compute_1d", None)
        if not callable(compute_1d):
            return 0.0
        try:
            value = float(compute_1d(source, target))
        except Exception:
            return 0.0
        return max(0.0, value) if math.isfinite(value) else 0.0


def _resolve_graph_distance_strategy(
    metric: DistanceType,
) -> _GraphDistanceStrategy:
    """Resolve the graph-safe distance strategy for a validated metric."""
    strategies: dict[DistanceType, _GraphDistanceStrategy] = {
        DistanceType.COSINE: _SafeCosineGraphStrategy(),
        DistanceType.CRAMER_VON_MISES: _EcdfSquaredGraphStrategy(),
        DistanceType.ANDERSON_DARLING: _AndersonDarlingGraphStrategy(),
    }
    return strategies.get(metric, _RouterFallbackGraphStrategy(metric))


class GraphDistance:
    """Computes spectral, feature, and edge-weight distances between NetworkX graphs."""

    def __init__(self, target_idx: int = 4) -> None:
        """Initialize the graph distance calculator.

        Args:
            target_idx: Default eigenvector index used for spectral comparisons.

        """
        self.target_idx = target_idx
        self._eigenpair_cache: dict[
            tuple[int, int, bool, bool], list[tuple[float, np.ndarray]]
        ] = {}

    def _to_float_array(self, value: Any) -> np.ndarray:  # noqa: ANN401
        """Convert tensors or sequences into a clean float64 NumPy array.

        Args:
            value: Input array, tensor, or sequence to convert.

        Returns:
            np.ndarray: Finite float64 NumPy array.

        """
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        elif hasattr(value, "numpy") and callable(value.numpy):
            value = value.numpy()
        arr = np.asarray(value, dtype=np.float64)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    def _get_laplacian_eigenpairs(
        self, graph: nx.Graph
    ) -> list[tuple[float, np.ndarray]]:
        """Compute Laplacian eigenpairs for directed or undirected graphs.

        Dynamically routes to the appropriate linear algebra solver based on
        graph symmetry to avoid solver errors or imaginary artifacts.

        Args:
            graph: NetworkX graph to decompose.

        Returns:
            list[tuple[float, np.ndarray]]: Sorted (eigenvalue, eigenvector) pairs.

        """
        n_nodes = graph.number_of_nodes()
        if n_nodes <= 0:
            return [(0.0, np.zeros(0, dtype=np.float64))]
        if n_nodes == 1:
            return [(0.0, np.ones(1, dtype=np.float64))]

        # Convert to dense adjacency matrix safely across Graph, DiGraph, and MultiGraph
        adj = self._to_float_array(nx.adjacency_matrix(graph).todense())

        # Out-degree is standard for directed graph Laplacians (axis=1 handles both)
        degrees = np.asarray(adj.sum(axis=1), dtype=np.float64).ravel()
        laplacian = np.diag(degrees) - adj

        if graph.is_directed() or _is_multigraph(graph):
            # Directed and multi graphs have asymmetric Laplacians and require la.eig
            eigenvals, eigenvecs = la.eig(laplacian)
        else:
            # Undirected graphs have symmetric Laplacians and use eigh
            sym_laplacian = 0.5 * (laplacian + laplacian.T)
            eigenvals, eigenvecs = la.eigh(sym_laplacian, check_finite=False)

        eig_vals_real = self._to_float_array(np.asarray(eigenvals).real)
        eig_vecs_real = self._to_float_array(np.asarray(eigenvecs).real)

        # Coerce to real numbers to drop negligible imaginary rounding artifacts
        # and sort ascending by eigenvalue
        pairs = [
            (
                float(eig_vals_real[i]),
                np.asarray(eig_vecs_real[:, i], dtype=np.float64).ravel(),
            )
            for i in range(len(eig_vals_real))
        ]
        return sorted(pairs, key=lambda pair: pair[0])

    def _get_cached_eigenpairs(self, graph: nx.Graph) -> list[tuple[float, np.ndarray]]:
        """Return cached Laplacian eigenpairs when graph signature is unchanged.

        Args:
            graph: NetworkX graph to retrieve eigenpairs for.

        Returns:
            list[tuple[float, np.ndarray]]: Sorted (eigenvalue, eigenvector) pairs.

        """
        cache_key = (
            graph.number_of_nodes(),
            graph.number_of_edges(),
            graph.is_directed(),
            _is_multigraph(graph),
        )
        if cache_key not in self._eigenpair_cache:
            self._eigenpair_cache[cache_key] = self._get_laplacian_eigenpairs(graph)
        return self._eigenpair_cache[cache_key]

    def _prepare_signed_eigenvector(self, vec: np.ndarray, sign: int) -> np.ndarray:
        """Apply sign orientation, sort, and normalize an eigenvector.

        Args:
            vec: 1-D eigenvector array.
            sign: Sign multiplier (1 or -1).

        Returns:
            np.ndarray: Normalized 1-D float64 vector.

        """
        signed = sign * self._to_float_array(vec).ravel()
        sorted_vec = np.sort(signed)
        return self._to_float_array(normalize_eigenv(sorted_vec)).ravel()

    def _extract_node_features(
        self, graph: nx.Graph, feature_key: str = "x"
    ) -> np.ndarray:
        """Extract node features from a graph into a 2-D float64 array.

        Args:
            graph: NetworkX graph containing node attributes.
            feature_key: Node attribute dictionary key holding features.

        Returns:
            np.ndarray: 2-D array of shape (num_nodes, num_features) or empty array.

        """
        features = [
            self._to_float_array(data.get(feature_key, [])).ravel()
            for _, data in graph.nodes(data=True)
        ]
        valid_features = [feat for feat in features if feat.size > 0]
        if not valid_features:
            return np.empty((0, 0), dtype=np.float64)
        return np.vstack(valid_features)

    def _extract_weighted_adjacency(
        self, graph: nx.Graph, weight_key: str = "weight"
    ) -> np.ndarray:
        """Extract a dense weighted adjacency matrix as a float64 array.

        Args:
            graph: NetworkX graph to extract adjacency from.
            weight_key: Edge attribute key used for edge weights.

        Returns:
            np.ndarray: Dense float64 adjacency matrix.

        """
        # np.asarray ensures a standard numpy array rather than a np.matrix
        return self._to_float_array(
            nx.adjacency_matrix(graph, weight=weight_key).todense()
        )

    def _compute_unequal_1d_fallback(
        self,
        metric: str | DistanceType,
        source: np.ndarray,
        target: np.ndarray,
    ) -> float:
        """Compute distance for 1-D vectors with different lengths safely.

        Args:
            metric: Distance metric identifier or ``DistanceType``.
            source: Cleaned 1-D source array.
            target: Cleaned 1-D target array.

        Returns:
            float: Non-negative finite distance value.

        """
        metric_type = validate_graph_distance_type(metric)
        src = source.ravel()
        tgt = target.ravel()
        if src.size == 0 and tgt.size == 0:
            return 0.0
        if src.size == 0:
            src = np.zeros(1, dtype=np.float64)
        if tgt.size == 0:
            tgt = np.zeros(1, dtype=np.float64)

        strategy = _resolve_graph_distance_strategy(metric_type)
        val = strategy.compute_1d(src, tgt)
        if math.isfinite(val):
            return max(0.0, float(val))

        cdf_val = float(cdf_dist(src, tgt))
        return max(0.0, cdf_val) if math.isfinite(cdf_val) else 0.0

    def _call_router_distance(
        self,
        metric: str | DistanceType,
        source: np.ndarray,
        target: np.ndarray,
        mode: str = "latent",
    ) -> float:
        """Delegate numeric distance computation with graph validation and guards.

        Args:
            metric: Distance metric identifier or ``DistanceType``.
            source: Source NumPy array.
            target: Target NumPy array.
            mode: Distance computation mode (e.g., ``"latent"`` or ``"spatial"``).

        Returns:
            float: Non-negative finite distance value.

        """
        metric_type = validate_graph_distance_type(metric)
        src_clean = self._to_float_array(source)
        tgt_clean = self._to_float_array(target)

        if (
            src_clean.ndim == 1
            and tgt_clean.ndim == 1
            and src_clean.shape != tgt_clean.shape
        ):
            return self._compute_unequal_1d_fallback(metric_type, src_clean, tgt_clean)

        if metric_type == DistanceType.COSINE:
            val = _SafeCosineGraphStrategy().compute_1d(src_clean, tgt_clean)
            return max(0.0, float(val)) if math.isfinite(val) else 0.0

        raw_val = calculate_distance(
            metric_type, source=src_clean, target=tgt_clean, mode=mode
        )
        if isinstance(raw_val, tuple):
            raw_val = raw_val[1]
        val = float(raw_val)
        return max(0.0, val) if math.isfinite(val) else 0.0

    def compute_spectral_distance(
        self,
        graph_i: nx.Graph,
        graph_j: nx.Graph,
        metric: str | DistanceType = DistanceType.WASSERSTEIN,
        target_idx: int | None = None,
        sign_reduction: Literal["min", "max"] = "min",
    ) -> tuple[float, float]:
        """Compute sign-invariant baseline CDF and metric spectral distances.

        Args:
            graph_i: Baseline NetworkX graph.
            graph_j: Comparison NetworkX graph.
            metric: Distance metric identifier or ``DistanceType``.
            target_idx: Optional eigenvector index override.
            sign_reduction: Reduction across eigenvector sign orientations
                (``"min"`` or ``"max"``). Defaults to ``"min"``.

        Returns:
            tuple[float, float]: Reduced baseline CDF distance and reduced metric
            spectral distance across eigenvector sign orientations.

        """
        metric_type = validate_graph_distance_type(metric)
        if sign_reduction not in ("min", "max"):
            raise ValueError("sign_reduction must be 'min' or 'max'.")

        idx = self.target_idx if target_idx is None else target_idx
        eigenpairs_i = self._get_cached_eigenpairs(graph_i)
        eigenpairs_j = self._get_laplacian_eigenpairs(graph_j)

        safe_idx_i = max(0, min(int(idx), len(eigenpairs_i) - 1))
        safe_idx_j = max(0, min(int(idx), len(eigenpairs_j) - 1))

        vec_i = eigenpairs_i[safe_idx_i][1]
        vec_j = eigenpairs_j[safe_idx_j][1]

        # Eigenvectors can be validly flipped (+v or -v), so evaluate both signs
        variants_i = [
            self._prepare_signed_eigenvector(vec_i, 1),
            self._prepare_signed_eigenvector(vec_i, -1),
        ]
        variants_j = [
            self._prepare_signed_eigenvector(vec_j, 1),
            self._prepare_signed_eigenvector(vec_j, -1),
        ]

        metric_dists: list[float] = []
        cdf_dists: list[float] = []

        for vi in variants_i:
            for vj in variants_j:
                metric_dists.append(
                    self._call_router_distance(metric_type, vi, vj, mode="latent")
                )
                cdf_dists.append(float(cdf_dist(vi, vj)))

        reducer = min if sign_reduction == "min" else max
        reduced_metric = reducer(metric_dists) if metric_dists else 0.0
        reduced_cdf = reducer(cdf_dists) if cdf_dists else 0.0

        return (
            float(reduced_cdf) if math.isfinite(reduced_cdf) else 0.0,
            float(reduced_metric) if math.isfinite(reduced_metric) else 0.0,
        )

    def compute_feature_distance(
        self,
        graph_i: nx.Graph,
        graph_j: nx.Graph,
        metric: str | DistanceType = DistanceType.WASSERSTEIN,
        feature_key: str = "x",
        mode: str = "latent",
    ) -> float:
        """Compute distance between node feature arrays of two graphs.

        Args:
            graph_i: First NetworkX graph.
            graph_j: Second NetworkX graph.
            metric: Distance metric identifier or ``DistanceType``.
            feature_key: Node attribute key storing feature vectors.
            mode: Distance computation mode passed to ``calculate_distance``.

        Returns:
            float: Feature distance value, or ``float("inf")`` if features are absent.

        """
        validate_graph_distance_type(metric)
        features_i = self._extract_node_features(graph_i, feature_key=feature_key)
        features_j = self._extract_node_features(graph_j, feature_key=feature_key)

        if features_i.size == 0 or features_j.size == 0:
            return float("inf")

        return self._call_router_distance(metric, features_i, features_j, mode=mode)

    def compute_edge_weight_distance(
        self,
        graph_i: nx.Graph,
        graph_j: nx.Graph,
        metric: str | DistanceType = DistanceType.WASSERSTEIN,
        weight_key: str = "weight",
        mode: str = "latent",
    ) -> float:
        """Compute distance between weighted adjacency matrices of two graphs.

        Args:
            graph_i: First NetworkX graph.
            graph_j: Second NetworkX graph.
            metric: Distance metric identifier or ``DistanceType``.
            weight_key: Edge attribute key storing edge weights.
            mode: Distance computation mode passed to ``calculate_distance``.

        Returns:
            float: Edge-weight distance value.

        """
        validate_graph_distance_type(metric)
        weights_i = self._extract_weighted_adjacency(graph_i, weight_key=weight_key)
        weights_j = self._extract_weighted_adjacency(graph_j, weight_key=weight_key)
        return self._call_router_distance(metric, weights_i, weights_j, mode=mode)


_DEFAULT_GRAPH_DISTANCE = GraphDistance()


def calculate_spectral_distances(
    graph_i: nx.Graph,
    graph_j: nx.Graph,
    metric: str | DistanceType = DistanceType.WASSERSTEIN,
    target_idx: int = 4,
    sign_reduction: Literal["min", "max"] = "min",
) -> tuple[float, float]:
    """Compute baseline CDF and metric spectral distances between two graphs.

    Args:
        graph_i: Baseline NetworkX graph.
        graph_j: Comparison NetworkX graph.
        metric: Distance metric identifier or ``DistanceType``.
        target_idx: Eigenvector index to compare.
        sign_reduction: Reduction across eigenvector sign orientations
            (``"min"`` or ``"max"``). Defaults to ``"min"``.

    Returns:
        tuple[float, float]: Reduced baseline CDF distance and reduced metric distance.

    """
    return _DEFAULT_GRAPH_DISTANCE.compute_spectral_distance(
        graph_i=graph_i,
        graph_j=graph_j,
        metric=metric,
        target_idx=target_idx,
        sign_reduction=sign_reduction,
    )


def calculate_feature_distances(
    graph_i: nx.Graph,
    graph_j: nx.Graph,
    metric: str | DistanceType = DistanceType.WASSERSTEIN,
    feature_key: str = "x",
    mode: str = "latent",
) -> float:
    """Compute node feature distance between two graphs.

    Args:
        graph_i: First NetworkX graph.
        graph_j: Second NetworkX graph.
        metric: Distance metric identifier or ``DistanceType``.
        feature_key: Node attribute key storing feature vectors.
        mode: Distance computation mode passed to ``calculate_distance``.

    Returns:
        float: Feature distance value, or ``float("inf")`` if features are absent.

    """
    return _DEFAULT_GRAPH_DISTANCE.compute_feature_distance(
        graph_i=graph_i,
        graph_j=graph_j,
        metric=metric,
        feature_key=feature_key,
        mode=mode,
    )


def calculate_edge_weight_distances(
    graph_i: nx.Graph,
    graph_j: nx.Graph,
    metric: str | DistanceType = DistanceType.WASSERSTEIN,
    weight_key: str = "weight",
    mode: str = "latent",
) -> float:
    """Compute edge weight distance between two graphs.

    Args:
        graph_i: First NetworkX graph.
        graph_j: Second NetworkX graph.
        metric: Distance metric identifier or ``DistanceType``.
        weight_key: Edge attribute key storing edge weights.
        mode: Distance computation mode passed to ``calculate_distance``.

    Returns:
        float: Edge-weight distance value.

    """
    return _DEFAULT_GRAPH_DISTANCE.compute_edge_weight_distance(
        graph_i=graph_i,
        graph_j=graph_j,
        metric=metric,
        weight_key=weight_key,
        mode=mode,
    )
