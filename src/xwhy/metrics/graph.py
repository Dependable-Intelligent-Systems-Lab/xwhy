"""Graph explanation evaluation metrics for ``GraphXWhyResult`` objects.

This module provides standalone, result-driven evaluation functions for graph
explanations without modifying ``GraphExplainer`` or bloating ``GraphConfig``:

- ``attribution_accuracy``: Evaluates node and/or edge attribution alignment
  against ground-truth motif masks (``ATT AUROC``, ``ATT F1``, ``ATT ACC``,
  ``Global ROC-AUC``, and ``Global AP``).
- ``attribution_faithfulness``: Evaluates correlation (e.g., Kendall's tau /
  PARC, Pearson, or Spearman) between model competence and attribution quality.
- ``attribution_consistency``: Evaluates attribution stability and variance across
  repeated runs with different random seeds.
- ``attribution_stability``: Evaluates attribution similarity (e.g., Jaccard)
  under structural graph perturbations such as node or edge additions.
- ``attribution_fidelity``: Summarizes surrogate goodness-of-fit metrics (such
  as weighted R-squared) across explanation results.
- ``attribution_distribution_shift``: Measures feature or structural deviations
  induced by graph perturbations.
- ``sensitivity_analysis``: Evaluates surrogate fidelity across perturbation
  counts, distance metrics, and surrogate models.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import re
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import networkx as nx
import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from scipy.stats import kendalltau, pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)

from xwhy.core.result import GraphXWhyResult
from xwhy.distance.graph import (
    calculate_edge_weight_distances,
    calculate_feature_distances,
)
from xwhy.logger import logger
from xwhy.models.graph.adapters.instance import adapt_instance_to_graph
from xwhy.models.graph.adapters.models import _resolve_model_adapter
from xwhy.models.graph.graph import _coerce_graphs_to_nx
from xwhy.perturbation.graph import perturb_graph_nodes
from xwhy.plots.graph import (
    plot_attribution_consistency_variance,
    plot_attribution_distribution_shift,
    plot_attribution_fidelity,
    plot_attribution_stability_jaccard,
    plot_faithfulness_comparison,
    plot_structural_perturbation_preview,
)
from xwhy.utils.graph import (
    _is_directed,
    _is_multigraph,
    is_graphs_tuple_like,
    reduce_attribution,
    set_random_seed,
)

AdditionMode = Literal["node", "edge", "both"]
CorrelationMethod = Literal["kendall", "pearson", "spearman"]
PerturbationMode = Literal["soft", "hard"]

DISTRIBUTION_SHIFT_COLUMNS: list[str] = [
    "Metric",
    "Distance (Shift)",
    "Graphs Evaluated",
]
FAITHFULNESS_REPORT_COLUMNS: list[str] = [
    "Technique",
    "Correlation Method",
    "ATT Faithfulness",
    "Mean Model AUC",
    "Mean Explainer AUC",
    "Samples Evaluated",
]
FIDELITY_REPORT_COLUMNS: list[str] = [
    "Metric",
    "Score",
    "Std",
    "Graphs Evaluated",
]
GtExtractorFn = Callable[[Any, str, int], list[np.ndarray]]
EdgeIndexResolverFn = Callable[[nx.Graph, Any], np.ndarray | None]

_FIDELITY_KEYS: tuple[str, ...] = (
    "weighted_r2",
    "Weighted R-squared (R²ω)",
    "Weighted R-squared",
    "r2",
    "R2",
    "fidelity",
    "score",
)
_FIDELITY_ATTRS: tuple[str, ...] = ("weighted_r2", "r2", "fidelity", "score")
_FIDELITY_PATTERN = re.compile(
    r"weighted.?r.?squared|r²ω|weighted_r2|\br2\b|fidelity",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _FaithfulnessSweepOutput:
    """Container holding results and metadata from a faithfulness sweep.

    Attributes:
        results: Explanation results generated across perturbation steps.
        gt_nodes: Ground-truth node motif annotations aligned with ``results``.
        gt_edges: Ground-truth edge motif annotations aligned with ``results``.
        graphs: Perturbed NetworkX graphs aligned with ``results``.
        model_aucs: 1-D array of model AUROC values for each sweep step.
        label_source: Source tag describing the labels used for batch AUROC.
        fallback_used: Whether full-split fallback (``all_graphs``) was used.

    """

    results: list[GraphXWhyResult]
    gt_nodes: list[Any]
    gt_edges: list[Any]
    graphs: list[nx.Graph | None]
    model_aucs: np.ndarray
    label_source: str
    fallback_used: bool


def _validate_plot_values(
    source: pd.DataFrame | Sequence[float] | np.ndarray,
    *,
    metric_name: str,
    columns: Sequence[str] | None = None,
    min_finite: int = 1,
) -> int:
    """Validate that plotting inputs contain at least ``min_finite`` finite entries.

    Args:
        source: DataFrame of vectors or 1-D sequence/array of scalar scores.
        metric_name: Human-readable metric name used in error messages.
        columns: Required column names when ``source`` is a ``DataFrame``.
        min_finite: Minimum number of finite rows (DataFrame) or values
            (sequence/array) required before plotting.

    Returns:
        int: Count of valid finite rows or scalar values.

    Raises:
        ValueError: If required columns are missing or finite count is below
            ``min_finite``.

    """
    if min_finite < 1:
        raise ValueError(f"'min_finite' must be >= 1, got {min_finite}.")

    if isinstance(source, pd.DataFrame):
        target_cols = list(columns) if columns is not None else list(source.columns)
        if source.empty or not target_cols:
            raise ValueError(
                f"Cannot plot {metric_name}: input DataFrame or column list is empty."
            )
        missing = [col for col in target_cols if col not in source.columns]
        if missing:
            raise ValueError(
                f"Cannot plot {metric_name}: missing required columns {missing}."
            )
        values = source[target_cols].to_numpy(dtype=np.float64)
        finite_count = int(np.sum(np.all(np.isfinite(values), axis=1)))
    else:
        values = np.asarray(source, dtype=np.float64).ravel()
        finite_count = int(np.sum(np.isfinite(values)))

    if finite_count < min_finite:
        raise ValueError(
            f"Cannot plot {metric_name}: fewer than {min_finite} finite "
            f"entries available (got {finite_count})."
        )
    return finite_count


def _is_proper_motif_mask(mask: np.ndarray, expected_len: int) -> bool:
    """Validate whether a mask is a non-trivial binary motif annotation.

    Checks that the array is strictly 1-D, matches ``expected_len``, and
    contains at least one positive and at least one negative entry so that
    binary ranking and classification metrics remain well-defined.

    Args:
        mask: Candidate binary motif mask array.
        expected_len: Expected number of elements (nodes or edges) in the
            evaluated graph.

    Returns:
        bool: ``True`` if ``mask`` is a 1-D array of length ``expected_len``
        (with ``expected_len > 1``) and satisfies
        ``0 < np.sum(mask > 0) < expected_len``; otherwise ``False``.

    Note:
        All-zero masks and full-graph (all-positive) masks are rejected
        because they represent degenerate ground-truth annotations.

    """
    if mask.ndim != 1 or mask.size != expected_len or expected_len <= 1:
        return False
    pos_count = int(np.sum(mask > 0))
    return 0 < pos_count < expected_len


def _compute_union_mask(
    gt_fragments: Sequence[np.ndarray],
    expected_len: int,
) -> np.ndarray | None:
    """Compute the explicit element-wise union of ground-truth motif masks.

    Args:
        gt_fragments: Sequence of 1-D binary ground-truth motif masks.
        expected_len: Expected number of nodes or edges in the graph.

    Returns:
        np.ndarray | None: Union binary mask of shape ``(expected_len,)`` if
        valid and non-trivial; otherwise ``None``.

    """
    if not gt_fragments:
        return None
    stacked = np.vstack([np.asarray(frag, dtype=int).ravel() for frag in gt_fragments])
    union_mask = (np.max(stacked, axis=0) > 0).astype(int)
    return union_mask if _is_proper_motif_mask(union_mask, expected_len) else None


def _safe_nanmean_col(arr: np.ndarray, col_idx: int) -> float:
    """Compute column-wise nanmean without emitting empty-slice warnings.

    Args:
        arr: 2-D numeric array of per-graph metric rows.
        col_idx: Zero-based column index to average.

    Returns:
        float: Mean of finite values in ``arr[:, col_idx]``, or ``nan`` if
        the column has no finite entries.

    """
    if arr.size == 0 or arr.ndim != 2 or arr.shape[1] <= col_idx:
        return float("nan")
    col = arr[:, col_idx]
    if not np.any(np.isfinite(col)):
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return float(np.nanmean(col))


def _split_graphs_tuple_to_dicts(
    gt: Any,  # noqa: ANN401
) -> list[dict[str, np.ndarray | None]]:
    """Split a batched ``GraphsTuple`` into per-graph attribute dictionaries.

    Uses ``gt.n_node`` and ``gt.n_edge`` to slice batched ``nodes`` and
    ``edges`` arrays into individual per-graph entries. Safely handles cases
    where ``nodes`` or ``edges`` are ``None`` or empty.

    Args:
        gt: A batched ``GraphsTuple``-like object exposing ``n_node``,
            ``n_edge``, and optional ``nodes`` / ``edges`` attributes.

    Returns:
        list[dict[str, np.ndarray | None]]: A list of dictionaries with length
        equal to ``len(gt.n_node)``. Each dictionary maps ``"nodes"`` and
        ``"edges"`` to float NumPy arrays or ``None``.

    """
    n_node = np.asarray(gt.n_node, dtype=int).ravel()
    n_edge = np.asarray(gt.n_edge, dtype=int).ravel()
    num_graphs = len(n_node)

    raw_nodes = getattr(gt, "nodes", None)
    if hasattr(raw_nodes, "numpy"):
        raw_nodes = raw_nodes.numpy()  # type: ignore[union-attr]
    nodes_arr = None if raw_nodes is None else np.asarray(raw_nodes, dtype=float)

    raw_edges = getattr(gt, "edges", None)
    if hasattr(raw_edges, "numpy"):
        raw_edges = raw_edges.numpy()  # type: ignore[union-attr]
    edges_arr = None if raw_edges is None else np.asarray(raw_edges, dtype=float)

    if (
        nodes_arr is not None
        and nodes_arr.size > 0
        and len(nodes_arr) == int(np.sum(n_node))
    ):
        node_splits = list(np.split(nodes_arr, np.cumsum(n_node[:-1]), axis=0))
    else:
        node_splits = [None] * num_graphs  # type: ignore[list-item]

    if (
        edges_arr is not None
        and edges_arr.size > 0
        and len(edges_arr) == int(np.sum(n_edge))
    ):
        edge_splits = list(np.split(edges_arr, np.cumsum(n_edge[:-1]), axis=0))
    else:
        edge_splits = [None] * num_graphs  # type: ignore[list-item]

    return [
        {"nodes": node_splits[i], "edges": edge_splits[i]} for i in range(num_graphs)
    ]


def _unpack_ground_truth_graphs(att_test: Any) -> list[Any]:  # noqa: ANN401
    """Unpack ground-truth attribution containers into a per-graph list.

    Checks ``is_graphs_tuple_like`` before ``isinstance(..., tuple)`` because
    ``GraphsTuple`` is typically a ``namedtuple`` subclass of ``tuple``.

    Args:
        att_test: Ground-truth container (e.g., ``exp.att_test``). May be
            ``None``, a batched ``GraphsTuple``, or a Python ``list``/``tuple``
            of per-graph objects.

    Returns:
        list[Any]: Unpacked per-graph ground-truth dictionaries, fragment
        lists, or raw entries. Returns an empty list if unsupported.

    """
    if att_test is None:
        return []

    if is_graphs_tuple_like(att_test):
        return _split_graphs_tuple_to_dicts(att_test)

    if isinstance(att_test, (list, tuple)):
        unpacked: list[Any] = []
        for item in att_test:
            if is_graphs_tuple_like(item):
                split_items = _split_graphs_tuple_to_dicts(item)
                unpacked.append(
                    split_items[0] if len(split_items) == 1 else split_items
                )
            elif isinstance(item, (list, tuple)) and any(
                is_graphs_tuple_like(sub) for sub in item
            ):
                normalized_subs: list[Any] = []
                for sub in item:
                    if is_graphs_tuple_like(sub):
                        s_items = _split_graphs_tuple_to_dicts(sub)
                        normalized_subs.append(
                            s_items[0] if len(s_items) == 1 else s_items
                        )
                    else:
                        normalized_subs.append(sub)
                unpacked.append(normalized_subs)
            else:
                unpacked.append(item)
        return unpacked

    return []


def _extract_fragments_from_array(
    raw_val: Any,  # noqa: ANN401
    expected_len: int,
) -> list[np.ndarray]:
    """Extract valid 1-D binary motif masks from a numeric array or sequence.

    Supports multi-motif 2-D matrices of shape ``(expected_len, K)`` or
    ``(K, expected_len)``, flattened concatenated arrays of length
    ``K * expected_len``, and single 1-D/reducible arrays.

    Args:
        raw_val: Raw numeric array, tensor-like object (with ``.numpy()``),
            or sequence representing node or edge ground-truth values.
        expected_len: Expected number of nodes or edges in the target graph.

    Returns:
        list[np.ndarray]: Unique, non-trivial 1-D binary integer arrays of
        shape ``(expected_len,)``. Returns an empty list if invalid.

    """
    if raw_val is None:
        return []
    if hasattr(raw_val, "numpy"):
        raw_val = raw_val.numpy()

    arr: np.ndarray | None = None
    with contextlib.suppress(TypeError, ValueError):
        arr = np.asarray(raw_val, dtype=float)

    if arr is None or arr.size == 0 or not np.issubdtype(arr.dtype, np.number):
        return []

    fragments: list[np.ndarray] = []

    if arr.ndim == 2 and arr.shape[0] == expected_len and arr.shape[1] > 1:
        for col_idx in range(arr.shape[1]):
            frag = (arr[:, col_idx] > 0).astype(int)
            if _is_proper_motif_mask(frag, expected_len):
                fragments.append(frag)
    elif arr.ndim == 2 and arr.shape[1] == expected_len and arr.shape[0] > 1:
        for row_idx in range(arr.shape[0]):
            frag = (arr[row_idx, :] > 0).astype(int)
            if _is_proper_motif_mask(frag, expected_len):
                fragments.append(frag)
    elif arr.size > expected_len and arr.size % expected_len == 0:
        num_frags = arr.size // expected_len
        reshaped = arr.ravel().reshape(num_frags, expected_len)
        for row_idx in range(num_frags):
            frag = (reshaped[row_idx, :] > 0).astype(int)
            if _is_proper_motif_mask(frag, expected_len):
                fragments.append(frag)

    reduced = (reduce_attribution(arr, expected_len) > 0).astype(int)
    if _is_proper_motif_mask(reduced, expected_len) and not any(
        np.array_equal(reduced, existing) for existing in fragments
    ):
        fragments.append(reduced)

    return fragments


def _extract_gt_fragments(
    att_item: Any,  # noqa: ANN401
    attr_key: str,
    expected_len: int,
) -> list[np.ndarray]:
    """Extract valid 1-D binary motif masks from a ground-truth item.

    Recursively unwraps ``GraphsTuple``-like objects, dictionaries, objects
    with attribute ``attr_key``, and nested sequences to locate numeric
    annotation arrays for the requested modality.

    Args:
        att_item: Single graph's ground-truth item (dict, ``GraphsTuple``,
            nested list/tuple of fragment containers, or raw array).
        attr_key: Target modality key (``"nodes"`` or ``"edges"``).
        expected_len: Expected number of nodes or edges in the graph.

    Returns:
        list[np.ndarray]: Valid 1-D binary integer motif masks of shape
        ``(expected_len,)``. Returns an empty list if none are valid.

    """
    if expected_len <= 1 or att_item is None:
        return []

    if is_graphs_tuple_like(att_item):
        split_items = _split_graphs_tuple_to_dicts(att_item)
        if not split_items:
            return []
        target: Any = split_items[0] if len(split_items) == 1 else split_items
        return _extract_gt_fragments(target, attr_key, expected_len)

    if isinstance(att_item, dict):
        if attr_key not in att_item or att_item[attr_key] is None:
            return []
        return _extract_gt_fragments(att_item[attr_key], attr_key, expected_len)

    if hasattr(att_item, attr_key) and not callable(getattr(att_item, attr_key)):
        return _extract_gt_fragments(
            getattr(att_item, attr_key), attr_key, expected_len
        )

    if isinstance(att_item, (list, tuple)):
        has_nested_containers = any(
            isinstance(sub, (dict, list, tuple)) or is_graphs_tuple_like(sub)
            for sub in att_item
        )
        if has_nested_containers:
            sub_fragments: list[np.ndarray] = []
            for sub in att_item:
                if isinstance(sub, (dict, list, tuple)) or is_graphs_tuple_like(sub):
                    sub_fragments.extend(
                        _extract_gt_fragments(sub, attr_key, expected_len)
                    )
            if len(sub_fragments) > 1:
                union_mask = _compute_union_mask(sub_fragments, expected_len)
                if union_mask is not None and not any(
                    np.array_equal(union_mask, existing) for existing in sub_fragments
                ):
                    sub_fragments.append(union_mask)
            return sub_fragments

    return _extract_fragments_from_array(att_item, expected_len)


def _compute_binary_attribution_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """Calculate per-graph binary attribution alignment metrics.

    Min-max normalizes ``y_score`` to ``[0, 1]``, computes ``ATT AUROC``,
    fixed-threshold metrics at ``0.5`` (``ATT F1@0.5``, ``ATT ACC@0.5``), and
    per-graph threshold-optimized metrics (``ATT F1``, ``ATT ACC``).

    Args:
        y_true: Binary or positive-indicator ground-truth mask for one graph.
        y_score: Continuous attribution scores aligned with ``y_true``.
            Non-finite values are replaced with ``0.0``.

    Returns:
        tuple[float, float, float, float, float]: A 5-tuple containing
        ``(ATT AUROC, ATT F1, ATT ACC, ATT F1@0.5, ATT ACC@0.5)``.
        Returns all ``nan`` values if inputs are empty or mismatched.

    """
    y_true_bin = (np.asarray(y_true).flatten() > 0).astype(int)
    scores = np.nan_to_num(
        np.asarray(y_score, dtype=float).flatten(),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    if len(y_true_bin) == 0 or len(y_true_bin) != len(scores):
        return (
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
        )

    s_min, s_max = float(np.min(scores)), float(np.max(scores))
    if s_max > s_min:
        norm_scores = (scores - s_min) / (s_max - s_min)
    else:
        norm_scores = np.zeros_like(scores)

    if len(np.unique(y_true_bin)) > 1:
        auroc = float(roc_auc_score(y_true_bin, norm_scores))
    else:
        auroc = 1.0 if np.all(y_true_bin == 1) else 0.5

    # Fixed-threshold metrics (no oracle threshold leakage)
    y_pred_fixed = (norm_scores >= 0.5).astype(int)
    f1_fixed = float(f1_score(y_true_bin, y_pred_fixed, zero_division=0))
    acc_fixed = float(accuracy_score(y_true_bin, y_pred_fixed))

    # Threshold-optimized metrics (kept for backward comparability)
    k_pos = int(np.sum(y_true_bin))
    if 0 < k_pos < len(norm_scores):
        top_k_thresh = float(np.partition(norm_scores, -k_pos)[-k_pos])
        thresholds = np.unique(
            np.concatenate([np.linspace(0.1, 0.9, 9), [0.5, top_k_thresh]])
        )
    else:
        thresholds = np.array([0.5])

    best_f1 = -1.0
    best_acc = 0.0
    for thresh in thresholds:
        y_pred_bin = (
            (norm_scores >= thresh).astype(int)
            if thresh > 0.0
            else (norm_scores > 0.0).astype(int)
        )
        curr_f1 = float(f1_score(y_true_bin, y_pred_bin, zero_division=0))
        if curr_f1 > best_f1:
            best_f1 = curr_f1
            best_acc = float(accuracy_score(y_true_bin, y_pred_bin))

    return auroc, best_f1, best_acc, f1_fixed, acc_fixed


def _compute_best_fragment_metrics(
    gt_fragments: Sequence[np.ndarray],
    pred_scores: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """Select the best attribution metrics across multiple motif fragments.

    Evaluates ``_compute_binary_attribution_metrics`` against each candidate
    ground-truth motif fragment and returns the tuple achieving the highest
    ``ATT AUROC`` (falling back to ``ATT F1`` when AUROC is ``NaN``).

    Args:
        gt_fragments: Sequence of 1-D binary ground-truth motif masks.
        pred_scores: 1-D array of predicted attribution importance scores.

    Returns:
        tuple[float, float, float, float, float]: Best-scoring 5-tuple
        ``(ATT AUROC, ATT F1, ATT ACC, ATT F1@0.5, ATT ACC@0.5)``.

    """
    if not gt_fragments:
        return (
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
        )

    best_tuple = (
        float("nan"),
        float("nan"),
        float("nan"),
        float("nan"),
        float("nan"),
    )
    best_key = -float("inf")

    for frag in gt_fragments:
        metrics = _compute_binary_attribution_metrics(frag, pred_scores)
        score_key = metrics[0] if not np.isnan(metrics[0]) else metrics[1]
        if score_key > best_key:
            best_key = score_key
            best_tuple = metrics

    return best_tuple


def _collapse_multigraph_preserving_direction(graph: nx.Graph) -> nx.Graph:
    """Collapse a multigraph to a simple graph while preserving directionality."""
    if isinstance(graph, nx.MultiDiGraph):
        return nx.DiGraph(graph)
    if isinstance(graph, nx.MultiGraph):
        return nx.Graph(graph)
    return graph


def _normalize_to_nx_graph(item: Any) -> nx.Graph | None:  # noqa: ANN401
    """Normalize a graph or instance container into a NetworkX graph.

    Preserves graph directionality while collapsing parallel multigraph edges
    into simple ``nx.Graph`` or ``nx.DiGraph`` instances. Coerces
    ``GraphsTuple`` containers via ``_coerce_graphs_to_nx`` and adapts
    arbitrary model inputs through ``adapt_instance_to_graph``.

    Args:
        item: Input graph or domain instance (e.g., ``nx.Graph``,
            ``nx.DiGraph``, ``GraphsTuple``, or raw instance object).

    Returns:
        nx.Graph | None: Normalized NetworkX graph instance, or ``None`` if
        ``item`` is ``None`` or cannot be converted.

    """
    if item is None:
        return None
    if _is_multigraph(item):
        return _collapse_multigraph_preserving_direction(item)
    if isinstance(item, nx.Graph):
        return item
    if is_graphs_tuple_like(item):
        coerced = _coerce_graphs_to_nx(item)
        if not coerced:
            return None
        first = coerced[0]
        if _is_multigraph(first):
            return _collapse_multigraph_preserving_direction(first)
        return first if isinstance(first, nx.Graph) else None
    adapted = adapt_instance_to_graph(item)
    graph_obj = getattr(adapted, "graph", adapted)
    if _is_multigraph(graph_obj):
        return _collapse_multigraph_preserving_direction(graph_obj)
    return graph_obj if isinstance(graph_obj, nx.Graph) else None


def _align_per_graph_gt(gt_arg: Any, count: int) -> list[Any]:  # noqa: ANN401
    """Align a ground-truth argument into a per-graph list of fixed length.

    Handles ``None``, batched ``GraphsTuple`` objects, sequences already
    matching ``count``, and single shared ground-truth objects by expanding
    or padding them to length ``count``.

    Args:
        gt_arg: Ground-truth container or object supplied by the caller.
        count: Number of ``GraphXWhyResult`` items to align against.

    Returns:
        list[Any]: A list of length ``count`` containing one ground-truth
        entry (or ``None``) per result item.

    """
    if gt_arg is None:
        return [None] * count
    if is_graphs_tuple_like(gt_arg):
        split_dicts = _split_graphs_tuple_to_dicts(gt_arg)
        if len(split_dicts) == count:
            return split_dicts
        if len(split_dicts) == 1:
            return [split_dicts[0]] * count
        warnings.warn(
            f"Ground-truth GraphsTuple length ({len(split_dicts)}) does not "
            f"match result count ({count}); truncating or padding with None.",
            UserWarning,
            stacklevel=2,
        )
        return (split_dicts + [None] * count)[:count]
    if (
        isinstance(gt_arg, Sequence)
        and not isinstance(gt_arg, (str, bytes))
        and len(gt_arg) == count
    ):
        return list(gt_arg)
    return [gt_arg] * count


def _build_summary_row(
    target_name: str,
    per_graph_metrics: list[tuple[float, float, float, float, float]],
    global_true: list[int],
    global_pred: list[float],
) -> dict[str, Any]:
    """Build a summary metric dictionary for a single target modality.

    Args:
        target_name: Display label for the modality (``"Node"`` or ``"Edge"``).
        per_graph_metrics: List of per-graph 5-tuples
            ``(AUROC, F1, ACC, F1@0.5, ACC@0.5)``.
        global_true: Flattened pooled binary ground-truth labels.
        global_pred: Flattened pooled predicted attribution scores.

    Returns:
        dict[str, Any]: Summary row dictionary for the output DataFrame.

    """
    arr_m = np.asarray(per_graph_metrics, dtype=float)
    arr_t = (np.asarray(global_true, dtype=int) > 0).astype(int)
    arr_p = np.asarray(global_pred, dtype=float)

    return {
        "Target": target_name,
        "ATT AUROC": _safe_nanmean_col(arr_m, 0),
        "ATT F1": _safe_nanmean_col(arr_m, 1),
        "ATT ACC": _safe_nanmean_col(arr_m, 2),
        "ATT F1@0.5": _safe_nanmean_col(arr_m, 3),
        "ATT ACC@0.5": _safe_nanmean_col(arr_m, 4),
        "Global ROC-AUC": (
            float(roc_auc_score(arr_t, arr_p))
            if len(arr_t) > 0 and len(np.unique(arr_t)) > 1
            else float("nan")
        ),
        "Global AP": (
            float(average_precision_score(arr_t, arr_p))
            if len(arr_t) > 0 and np.sum(arr_t) > 0
            else float("nan")
        ),
        "Graphs Evaluated": len(per_graph_metrics),
    }


def _normalize_explain_mode(res: GraphXWhyResult) -> str:
    """Normalize ``explain_type`` on a ``GraphXWhyResult`` instance.

    Args:
        res: Explanation result object exposing ``explain_type``.

    Returns:
        str: Lowercased, stripped mode string; defaults to ``"node"`` when
        missing or empty.

    """
    raw_mode = getattr(res, "explain_type", None)
    if raw_mode is None:
        return "node"
    value = raw_mode.value if hasattr(raw_mode, "value") else str(raw_mode)
    normalized = value.strip().lower()
    return normalized if normalized else "node"


def _select_modality_result(
    res: GraphXWhyResult,
    modality: str,
) -> GraphXWhyResult | None:
    """Select the result container matching the requested modality.

    Args:
        res: Primary ``GraphXWhyResult`` object.
        modality: Target modality (``"node"`` or ``"edge"``).

    Returns:
        GraphXWhyResult | None: Result object to read coefficients from, or
        ``None`` if the result does not apply to ``modality``.

    """
    explain_mode = _normalize_explain_mode(res)
    if modality == "node":
        return None if explain_mode == "edge" else res

    edge_res = getattr(res, "edge_result", None)
    if edge_res is not None:
        return edge_res  # type: ignore[no-any-return]
    return res if explain_mode == "edge" else None


def _align_resolved_edge_scores(
    resolved_scores: np.ndarray,
    expected_len: int,
    graph_idx: int,
) -> np.ndarray | None:
    """Align edge scores returned by ``edge_index_resolver`` without reordering.

    Args:
        resolved_scores: 1-D or higher array of resolved edge scores.
        expected_len: Expected number of edges in the target graph.
        graph_idx: Graph index used for diagnostic logging.

    Returns:
        np.ndarray | None: Aligned 1-D ``float64`` scores of shape
        ``(expected_len,)``, or ``None`` if the length cannot be safely aligned.

    """
    scores = np.abs(np.asarray(resolved_scores, dtype=np.float64))
    if scores.size == 0:
        return None

    if scores.ndim == 1 and scores.size == expected_len:
        return scores

    if scores.ndim == 2 and expected_len in scores.shape:
        reduced = reduce_attribution(scores, expected_len)
        return reduced if reduced.size == expected_len else None

    logger.warning(
        "Skipping graph %d edge accuracy: edge_index_resolver returned shape %s "
        "(size=%d), expected %d edges; avoiding reduce_attribution reordering.",
        graph_idx,
        scores.shape,
        scores.size,
        expected_len,
    )
    return None


def _evaluate_modality(
    results_list: Sequence[GraphXWhyResult],
    nx_graphs: Sequence[nx.Graph | None],
    per_graph_gt: Sequence[Any],
    *,
    modality: str,
    gt_extractor: GtExtractorFn | None = None,
    edge_index_resolver: EdgeIndexResolverFn | None = None,
) -> tuple[list[tuple[float, float, float, float, float]], list[int], list[float]]:
    """Evaluate attribution accuracy for a single modality.

    Keeps per-graph metrics and pooled global arrays aligned so every evaluated
    graph contributes to both ``metrics_list`` and ``global_true`` /
    ``global_pred``.

    Args:
        results_list: Sequence of ``GraphXWhyResult`` objects.
        nx_graphs: Sequence of normalized ``nx.Graph`` objects (or ``None``).
        per_graph_gt: Per-graph ground-truth entries aligned with results.
        modality: Target modality (``"node"`` or ``"edge"``).
        gt_extractor: Optional custom callable ``(gt_item, attr_key, expected_len)``
            returning valid binary motif masks.
        edge_index_resolver: Optional custom callable ``(graph, target_res)``
            returning edge attribution scores aligned with ``graph.edges()``.

    Returns:
        tuple[list[tuple[float, float, float, float, float]], list[int], list[float]]:
        Per-graph metric 5-tuples, pooled binary labels, and pooled scores.

    """
    attr_key = "nodes" if modality == "node" else "edges"
    extract_fn = gt_extractor if gt_extractor is not None else _extract_gt_fragments

    metrics_list: list[tuple[float, float, float, float, float]] = []
    global_true: list[int] = []
    global_pred: list[float] = []

    for idx, res in enumerate(results_list):
        gt_item = per_graph_gt[idx] if idx < len(per_graph_gt) else None
        if gt_item is None:
            continue

        target_res = _select_modality_result(res, modality)
        if target_res is None:
            continue

        graph = nx_graphs[idx] if idx < len(nx_graphs) else None
        pred_scores = np.abs(np.asarray(target_res.coefficients, dtype=float).flatten())
        if pred_scores.size == 0:
            continue

        expected_len = (
            (graph.number_of_nodes() if modality == "node" else graph.number_of_edges())
            if graph is not None
            else pred_scores.size
        )
        if expected_len <= 1:
            continue

        resolver_used = False
        if modality == "edge" and edge_index_resolver is not None and graph is not None:
            resolved_scores = edge_index_resolver(graph, target_res)
            if resolved_scores is not None:
                resolver_used = True
                aligned_resolved = _align_resolved_edge_scores(
                    resolved_scores=resolved_scores,
                    expected_len=expected_len,
                    graph_idx=idx,
                )
                if aligned_resolved is None:
                    continue
                pred_scores = aligned_resolved

        gt_fragments = extract_fn(gt_item, attr_key, expected_len)
        if not gt_fragments:
            continue

        gt_union = _compute_union_mask(gt_fragments, expected_len)
        if gt_union is None:
            continue

        if resolver_used:
            aligned_scores = pred_scores
        else:
            aligned_scores = (
                pred_scores
                if pred_scores.size == expected_len
                else reduce_attribution(pred_scores, expected_len)
            )
        if aligned_scores.size != expected_len:
            continue

        best_metrics = _compute_best_fragment_metrics(gt_fragments, aligned_scores)
        if not np.any(np.isfinite(best_metrics)):
            continue

        metrics_list.append(best_metrics)
        global_true.extend(gt_union.tolist())
        global_pred.extend(aligned_scores.tolist())

    return metrics_list, global_true, global_pred


def attribution_accuracy(
    result: GraphXWhyResult | Sequence[GraphXWhyResult],
    gt_nodes: Any | None = None,  # noqa: ANN401
    gt_edges: Any | None = None,  # noqa: ANN401
    *args: Any,  # noqa: ANN401
    **kwargs: Any,  # noqa: ANN401
) -> pd.DataFrame:
    """Compute attribution accuracy metrics for provided ground-truth masks.

    Args:
        result: A ``GraphXWhyResult`` or sequence of ``GraphXWhyResult`` objects.
        gt_nodes: Optional ground-truth node mask(s) or per-graph sequence.
        gt_edges: Optional ground-truth edge mask(s) or per-graph sequence.
        *args: Optional positional ground-truth arguments ``(gt_nodes, gt_edges)``.
        **kwargs: Optional keyword arguments:
            - ``config`` / ``seed`` / ``random_seed``: Seed configuration.
            - ``graphs``: Optional graph(s) normalized to ``nx.Graph``.
            - ``gt_extractor``: Optional custom ground-truth mask extractor.
            - ``edge_index_resolver``: Optional custom edge score resolver.
            - ``save_path``: Optional CSV output path.

    Returns:
        pd.DataFrame: Summary DataFrame of attribution accuracy metrics.

    Raises:
        ValueError: If ``result`` is empty or no valid ground-truth masks match.

    """
    results_list = (
        list(result)
        if isinstance(result, Sequence) and not isinstance(result, (str, bytes))
        else [result]
    )
    if not results_list:
        raise ValueError("'result' must contain at least one GraphXWhyResult.")

    resolved_gt_nodes = (
        gt_nodes
        if gt_nodes is not None
        else (
            args[0] if len(args) > 0 else kwargs.get("gt_nodes", kwargs.get("node_gt"))
        )
    )
    resolved_gt_edges = (
        gt_edges
        if gt_edges is not None
        else (
            args[1] if len(args) > 1 else kwargs.get("gt_edges", kwargs.get("edge_gt"))
        )
    )

    config_obj = kwargs.get("config")
    seed_from_config = (
        getattr(config_obj, "seed", getattr(config_obj, "random_seed", None))
        if config_obj is not None
        else None
    )
    seed = int(
        kwargs.get(
            "seed",
            kwargs.get(
                "random_seed",
                seed_from_config if seed_from_config is not None else 42,
            ),
        )
    )
    set_random_seed(seed)

    count = len(results_list)
    per_graph_gt_nodes = _align_per_graph_gt(resolved_gt_nodes, count)
    per_graph_gt_edges = _align_per_graph_gt(resolved_gt_edges, count)

    graphs_arg = kwargs.get("graphs")
    aligned_graphs = (
        _align_per_graph_gt(graphs_arg, count)
        if graphs_arg is not None
        else [None] * count
    )
    nx_graphs = [
        _normalize_to_nx_graph(
            aligned_graphs[idx]
            if aligned_graphs[idx] is not None
            else getattr(res, "graph", None)
        )
        for idx, res in enumerate(results_list)
    ]

    gt_extractor: GtExtractorFn | None = kwargs.get("gt_extractor")
    edge_index_resolver: EdgeIndexResolverFn | None = kwargs.get("edge_index_resolver")

    rows: list[dict[str, Any]] = []

    if resolved_gt_nodes is not None:
        node_metrics, global_true_n, global_pred_n = _evaluate_modality(
            results_list,
            nx_graphs,
            per_graph_gt_nodes,
            modality="node",
            gt_extractor=gt_extractor,
        )
        if node_metrics:
            rows.append(
                _build_summary_row("Node", node_metrics, global_true_n, global_pred_n)
            )

    if resolved_gt_edges is not None:
        edge_metrics, global_true_e, global_pred_e = _evaluate_modality(
            results_list,
            nx_graphs,
            per_graph_gt_edges,
            modality="edge",
            gt_extractor=gt_extractor,
            edge_index_resolver=edge_index_resolver,
        )
        if edge_metrics:
            rows.append(
                _build_summary_row("Edge", edge_metrics, global_true_e, global_pred_e)
            )

    if not rows:
        raise ValueError(
            "No valid ground-truth masks matched the provided GraphXWhyResult objects."
        )

    df_out = pd.DataFrame(rows)
    save_path = kwargs.get("save_path")
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(out_path, index=False, encoding="utf-8")

    return df_out


def _validate_correlation_method(method: str) -> CorrelationMethod:
    """Validate and normalize the correlation method name.

    Args:
        method: Candidate correlation method identifier.

    Returns:
        CorrelationMethod: Normalized lowercase correlation method.

    Raises:
        ValueError: If ``method`` is not supported.

    """
    normalized = method.strip().lower()
    if normalized not in ("kendall", "pearson", "spearman"):
        raise ValueError(
            f"Invalid correlation_method: '{method}'. "
            "Expected 'kendall', 'pearson', or 'spearman'."
        )
    return normalized  # type: ignore[return-value]


def _extract_result_vector(
    res: GraphXWhyResult,
    graph: nx.Graph | None,
    *,
    modality: Literal["node", "edge"],
) -> np.ndarray:
    """Extract a clean 1-D attribution vector from a ``GraphXWhyResult``.

    Args:
        res: Explanation result object.
        graph: Optional normalized graph used to determine expected length.
        modality: Target modality (``"node"`` or ``"edge"``).

    Returns:
        np.ndarray: 1-D float64 attribution vector with non-finite values zeroed.

    """
    explain_mode = str(getattr(res, "explain_type", "node")).strip().lower()
    if modality == "node":
        if explain_mode == "edge":
            return np.zeros(0, dtype=np.float64)
        target_res = res
        expected_len = graph.number_of_nodes() if graph is not None else 0
    else:
        target_res = (
            res.edge_result  # type: ignore[assignment]
            if getattr(res, "edge_result", None) is not None
            else (res if explain_mode == "edge" else None)
        )
        if target_res is None:
            return np.zeros(0, dtype=np.float64)
        expected_len = graph.number_of_edges() if graph is not None else 0

    raw_coeffs = np.asarray(
        getattr(target_res, "coefficients", np.zeros(0)),
        dtype=np.float64,
    ).ravel()
    if raw_coeffs.size == 0:
        return np.zeros(0, dtype=np.float64)

    target_len = expected_len if expected_len > 0 else raw_coeffs.size
    vec = (
        raw_coeffs
        if raw_coeffs.size == target_len
        else reduce_attribution(raw_coeffs, target_len).astype(np.float64).ravel()
    )
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def _compute_vector_correlation(
    vec_a: np.ndarray,
    vec_b: np.ndarray,
    method: CorrelationMethod = "kendall",
) -> float:
    """Compute correlation between two attribution vectors.

    Args:
        vec_a: First 1-D attribution vector.
        vec_b: Second 1-D attribution vector.
        method: Correlation metric (``"kendall"``, ``"pearson"``, or
            ``"spearman"``).

    Returns:
        float: Correlation coefficient, or ``0.0`` when undefined.

    """
    a = np.asarray(vec_a, dtype=np.float64).ravel()
    b = np.asarray(vec_b, dtype=np.float64).ravel()

    min_len = min(len(a), len(b))
    if min_len < 2:
        return 0.0

    a = a[:min_len]
    b = b[:min_len]
    valid_mask = np.isfinite(a) & np.isfinite(b)
    a = a[valid_mask]
    b = b[valid_mask]

    if len(a) < 2:
        return 0.0

    if float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return 0.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if method == "kendall":
            corr_val, _ = kendalltau(a, b)
        elif method == "pearson":
            corr_val, _ = pearsonr(a, b)
        else:
            corr_val, _ = spearmanr(a, b)

    return float(corr_val) if (corr_val is not None and np.isfinite(corr_val)) else 0.0


def _aggregate_variance_vectors(
    var_vectors: Sequence[np.ndarray],
) -> np.ndarray | None:
    """Pad variable-length per-graph variance vectors and compute elementwise mean."""
    valid_vecs = [
        np.asarray(vec, dtype=np.float64).ravel()
        for vec in var_vectors
        if vec is not None and np.asarray(vec).size > 0
    ]
    if not valid_vecs:
        return None

    max_len = max(len(vec) for vec in valid_vecs)
    padded = np.full((len(valid_vecs), max_len), np.nan, dtype=np.float64)
    for row_idx, vec in enumerate(valid_vecs):
        padded[row_idx, : len(vec)] = vec

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean_vec = np.nanmean(padded, axis=0)

    return np.nan_to_num(mean_vec, nan=0.0, posinf=0.0, neginf=0.0)


def _score_and_variance_vectors(
    run_vecs: Sequence[np.ndarray],
    correlation_method: CorrelationMethod,
) -> tuple[float | None, np.ndarray | None]:
    """Compute mean score against the first run and variance across runs.

    Args:
        run_vecs: Sequence of 1-D attribution vectors from repeated runs.
        correlation_method: Correlation metric used for pairwise comparison.

    Returns:
        tuple[float | None, np.ndarray | None]: Mean consistency score and
        elementwise variance vector.

    """
    if len(run_vecs) < 2:
        return None, None
    base_vec = run_vecs[0]
    pair_scores = [
        _compute_vector_correlation(base_vec, cand_vec, method=correlation_method)
        for cand_vec in run_vecs[1:]
    ]
    common_len = min(len(v) for v in run_vecs)
    trimmed = np.vstack([v[:common_len] for v in run_vecs])
    ddof = 1 if len(run_vecs) > 1 else 0
    var_vec = np.var(trimmed, axis=0, ddof=ddof)
    mean_score = float(np.mean(pair_scores)) if pair_scores else None
    return mean_score, var_vec


def _build_run_explainer(
    explainer: Any,  # noqa: ANN401
    run_seed: int,
    base_config: Any,  # noqa: ANN401
) -> Any:  # noqa: ANN401
    """Create a seed-updated explainer without mutating frozen configs.

    Args:
        explainer: Base explainer instance.
        run_seed: Deterministic seed for the current run.
        base_config: Optional configuration override.

    Returns:
        Any: Explainer instance configured with ``run_seed``.

    """
    cfg_source = (
        base_config if base_config is not None else getattr(explainer, "config", None)
    )
    if cfg_source is None or not hasattr(cfg_source, "model_copy"):
        return explainer

    copied_cfg = cfg_source.model_copy(update={"seed": run_seed})
    explainer_cls = type(explainer)
    try:
        model_ref = getattr(explainer, "model", None)
        if model_ref is not None:
            return explainer_cls(config=copied_cfg, model=model_ref)
        return explainer_cls(config=copied_cfg)
    except (TypeError, ValueError, AttributeError, RuntimeError) as exc:
        logger.warning(
            "Failed to reinitialize explainer with seed=%d (config_type=%s): %s; "
            "falling back to existing explainer instance.",
            run_seed,
            type(cfg_source).__name__,
            exc,
        )
        return explainer


def _resolve_num_perturbations(
    base_config: Any,  # noqa: ANN401
    kwargs: dict[str, Any],
) -> int | None:
    """Resolve perturbation count from kwargs or config without mutation.

    Args:
        base_config: Optional runtime configuration object.
        kwargs: Keyword arguments passed to ``attribution_consistency``.

    Returns:
        int | None: Perturbation count if available.

    """
    for key in ("num_perturbations", "num_perturb"):
        if key in kwargs and kwargs[key] is not None:
            return int(kwargs[key])
    if base_config is not None:
        for attr in ("num_perturbations", "num_perturb"):
            val = getattr(base_config, attr, None)
            if val is not None:
                return int(val)
    return None


def _execute_repeated_runs(
    explainer: Any,  # noqa: ANN401
    graph: nx.Graph,
    model: Any,  # noqa: ANN401
    num_runs: int,
    base_seed: int,
    base_config: Any,  # noqa: ANN401
    kwargs: dict[str, Any],
) -> list[GraphXWhyResult]:
    """Execute explanation across ``num_runs`` distinct seeds for one graph.

    Args:
        explainer: Explainer instance supporting ``explain``.
        graph: Target NetworkX graph.
        model: Optional model override.
        num_runs: Number of independent seed executions.
        base_seed: Starting seed for run ``0``.
        base_config: Optional configuration object.
        kwargs: Additional keyword arguments.

    Returns:
        list[GraphXWhyResult]: Ordered results for each seed execution.

    Raises:
        AttributeError: If ``explainer`` does not expose a callable ``explain``.

    """
    if not callable(getattr(explainer, "explain", None)):
        raise AttributeError(
            "Explainer instance must provide a callable 'explain' method."
        )

    run_results: list[GraphXWhyResult] = []
    explain_kwargs: dict[str, Any] = {
        "explain_mode": kwargs.get(
            "explain_mode",
            getattr(base_config, "explain_mode", "both"),
        ),
        "calculate_fidelity": False,
    }
    num_perturb = _resolve_num_perturbations(base_config, kwargs)
    if num_perturb is not None:
        explain_kwargs["num_perturbations"] = num_perturb
    if model is not None:
        explain_kwargs["model"] = model

    fallback_logged = False
    for run_idx in range(num_runs):
        run_seed = int(base_seed) + run_idx * 10
        set_random_seed(run_seed)

        run_explainer = _build_run_explainer(explainer, run_seed, base_config)
        if run_explainer is explainer and not fallback_logged:
            logger.warning(
                "Reusing base explainer across consistency runs (seed_step=%d); "
                "verify config cloning if seed isolation is required.",
                run_seed,
            )
            fallback_logged = True

        run_results.append(run_explainer.explain(instance=graph, **explain_kwargs))

    return run_results


def _graph_structure_key(graph: nx.Graph | None, fallback_idx: int) -> tuple[Any, ...]:
    """Build a structural grouping key for pre-computed graph runs.

    Args:
        graph: Optional NetworkX graph.
        fallback_idx: Index fallback when ``graph`` is ``None``.

    Returns:
        tuple[Any, ...]: Directedness-aware structural signature including
        multigraph edge keys when present.

    """
    if graph is None:
        return ("idx", fallback_idx)

    is_directed = graph.is_directed()
    is_multi = graph.is_multigraph()

    if is_multi:
        edges = tuple(
            sorted(
                (
                    (str(u), str(v), str(key))
                    if is_directed
                    else (*sorted((str(u), str(v))), str(key))
                )
                for u, v, key in graph.edges(keys=True)
            )
        )
    else:
        edges = tuple(
            sorted(
                (str(u), str(v)) if is_directed else tuple(sorted((str(u), str(v))))
                for u, v in graph.edges()
            )
        )

    return ("graph", is_directed, is_multi, graph.number_of_nodes(), edges)


def _group_runs_by_graph(
    results: Sequence[GraphXWhyResult],
    nx_graphs: Sequence[nx.Graph | None],
) -> list[tuple[nx.Graph | None, list[GraphXWhyResult]]]:
    """Group pre-computed ``GraphXWhyResult`` runs by graph structure.

    Args:
        results: Sequence of explanation results.
        nx_graphs: Normalized graphs aligned with ``results``.

    Returns:
        list[tuple[nx.Graph | None, list[GraphXWhyResult]]]: Grouped runs per graph.

    """
    grouped: list[tuple[nx.Graph | None, list[GraphXWhyResult]]] = []
    index_by_key: dict[tuple[Any, ...], int] = {}

    for idx, res in enumerate(results):
        graph = nx_graphs[idx] if idx < len(nx_graphs) else None
        effective_graph = (
            graph
            if graph is not None
            else _normalize_to_nx_graph(getattr(res, "graph", None))
        )
        key = _graph_structure_key(effective_graph, idx)

        if key not in index_by_key:
            index_by_key[key] = len(grouped)
            grouped.append((effective_graph, [res]))
        else:
            grouped[index_by_key[key]][1].append(res)

    return grouped


def _evaluate_grouped_modality(
    grouped_runs: Sequence[tuple[nx.Graph | None, Sequence[GraphXWhyResult]]],
    *,
    modality: Literal["node", "edge"],
    correlation_method: CorrelationMethod,
    min_runs: int,
) -> tuple[list[float], list[np.ndarray]]:
    """Evaluate per-graph consistency scores and variances for one modality.

    Args:
        grouped_runs: Sequence of ``(graph, run_results)`` pairs.
        modality: Target modality (``"node"`` or ``"edge"``).
        correlation_method: Correlation metric used for pairwise scoring.
        min_runs: Minimum number of valid runs required per graph.

    Returns:
        tuple[list[float], list[np.ndarray]]: Per-graph consistency scores and
        elementwise variance vectors.

    """
    scores: list[float] = []
    variances: list[np.ndarray] = []
    min_elements = 2 if modality == "node" else 1

    for graph, run_results in grouped_runs:
        if graph is not None:
            elem_count = (
                graph.number_of_nodes()
                if modality == "node"
                else graph.number_of_edges()
            )
            if elem_count < min_elements:
                continue

        run_vecs = [
            vec
            for res in run_results
            if (vec := _extract_result_vector(res, graph, modality=modality)).size
            >= min_elements
        ]
        if len(run_vecs) < min_runs:
            continue

        graph_score, var_vec = _score_and_variance_vectors(run_vecs, correlation_method)
        if graph_score is not None and (
            modality == "node" or min(len(v) for v in run_vecs) >= 2
        ):
            scores.append(graph_score)
        if var_vec is not None:
            variances.append(var_vec)

    if len(scores) != len(variances):
        logger.info(
            "Consistency modality '%s': evaluated correlation on %d graphs "
            "(vectors with length >= 2), while variance aggregated %d graphs "
            "(including single-element edge graphs).",
            modality,
            len(scores),
            len(variances),
        )

    return scores, variances


def _resolve_label_part(value: Any, fallback: str) -> str:  # noqa: ANN401
    """Extract a clean string label from a config attribute or enum."""
    if value is None:
        return fallback
    raw = value.value if hasattr(value, "value") else str(value)
    cleaned = raw.strip()
    return cleaned if cleaned else fallback


def _render_consistency_plot(
    node_scores: Sequence[float],
    edge_scores: Sequence[float],
    node_vars: Sequence[np.ndarray],
    edge_vars: Sequence[np.ndarray],
    *,
    num_runs: int,
    show_plot: bool,
    config_obj: Any,  # noqa: ANN401
    kwargs: dict[str, Any],
) -> None:
    """Render side-by-side node and edge consistency variance plot when available."""
    mean_node_vars = _aggregate_variance_vectors(node_vars)
    mean_edge_vars = _aggregate_variance_vectors(edge_vars)
    if mean_node_vars is None or not node_scores:
        logger.warning(
            "Skipping consistency variance plot: missing finite node scores "
            "or node variance vectors."
        )
        return

    explainer_obj = kwargs.get("explainer")
    effective_cfg = (
        config_obj if config_obj is not None else getattr(explainer_obj, "config", None)
    )

    run_dir_raw = kwargs.get("run_dir")
    save_path_raw = kwargs.get("save_path")
    if run_dir_raw is not None:
        target_dir = Path(run_dir_raw)
    elif save_path_raw is not None:
        target_dir = Path(save_path_raw).parent
    elif getattr(effective_cfg, "output_dir", None) is not None:
        target_dir = Path(str(effective_cfg.output_dir))  # type: ignore[union-attr]
    else:
        target_dir = Path(".")

    dataset_name = _resolve_label_part(
        kwargs.get("dataset_name", getattr(effective_cfg, "dataset_name", None)),
        "graph",
    )
    model_type = _resolve_label_part(
        kwargs.get(
            "model_type",
            getattr(
                effective_cfg,
                "graph_model_type",
                getattr(effective_cfg, "model_type", None),
            ),
        ),
        "model",
    )
    num_perturb = int(
        kwargs.get(
            "num_perturbations",
            getattr(
                effective_cfg,
                "num_perturbations",
                getattr(effective_cfg, "num_perturb", 0),
            ),
        )
    )

    plot_attribution_consistency_variance(
        node_variances=mean_node_vars,  # type: ignore[arg-type]
        consistency_score=float(np.mean(node_scores)),
        file_prefix=f"{dataset_name}_{model_type}",
        run_dir=target_dir,
        edge_variances=mean_edge_vars,  # type: ignore[arg-type]
        edge_consistency_score=(float(np.mean(edge_scores)) if edge_scores else None),
        num_runs=num_runs,
        num_perturb=num_perturb,
        show_plot=show_plot,
    )


def attribution_consistency(
    result: GraphXWhyResult | Sequence[GraphXWhyResult],
    consistency_num_runs: int = 5,
    show_plot: bool = False,
    *args: Any,  # noqa: ANN401
    **kwargs: Any,  # noqa: ANN401
) -> pd.DataFrame:
    """Evaluate attribution consistency across ``consistency_num_runs`` seeds.

    Args:
        result: A ``GraphXWhyResult`` or sequence of ``GraphXWhyResult`` objects.
        consistency_num_runs: Number of repeated seed runs per graph (minimum ``2``).
        show_plot: Whether to display the variance plot interactively.
        *args: Ignored positional extras for signature compatibility.
        **kwargs: Optional keyword arguments including ``correlation_method``,
            ``explainer``, ``model``, ``graphs``, ``config``, ``seed``,
            ``run_dir``, and ``save_path``.

    Returns:
        pd.DataFrame: Summary DataFrame with ``Metric``, ``Score``, and
        ``Graphs Evaluated``.

    Raises:
        ValueError: If inputs are invalid or no valid runs exist.

    """
    del args
    num_runs = int(consistency_num_runs)
    if num_runs < 2:
        raise ValueError(
            f"'consistency_num_runs' must be at least 2, got {consistency_num_runs}."
        )

    results_list = (
        list(result)
        if isinstance(result, Sequence) and not isinstance(result, (str, bytes))
        else [result]
    )
    if not results_list:
        raise ValueError("'result' must contain at least one GraphXWhyResult.")

    correlation_method = _validate_correlation_method(
        str(kwargs.get("correlation_method", "pearson"))
    )

    config_obj = kwargs.get("config")
    seed_from_config = (
        getattr(config_obj, "seed", getattr(config_obj, "random_seed", None))
        if config_obj is not None
        else None
    )
    base_seed = int(
        kwargs.get(
            "seed",
            kwargs.get(
                "random_seed",
                seed_from_config if seed_from_config is not None else 42,
            ),
        )
    )
    set_random_seed(base_seed)

    graphs_arg = kwargs.get("graphs")
    if (
        isinstance(graphs_arg, Sequence)
        and not isinstance(graphs_arg, (str, bytes))
        and len(graphs_arg) == len(results_list)
    ):
        raw_graphs = list(graphs_arg)
    elif graphs_arg is not None:
        raw_graphs = [graphs_arg] * len(results_list)
    else:
        raw_graphs = [None] * len(results_list)

    nx_graphs = [
        _normalize_to_nx_graph(
            raw_graphs[idx]
            if raw_graphs[idx] is not None
            else getattr(res, "graph", None)
        )
        for idx, res in enumerate(results_list)
    ]

    explainer_obj = kwargs.get("explainer")
    if explainer_obj is not None:
        grouped_runs: list[tuple[nx.Graph | None, list[GraphXWhyResult]]] = []
        for idx, _res in enumerate(results_list):
            target_graph = nx_graphs[idx]
            if target_graph is None:
                continue
            run_res_list = _execute_repeated_runs(
                explainer=explainer_obj,
                graph=target_graph,
                model=kwargs.get("model"),
                num_runs=num_runs,
                base_seed=base_seed,
                base_config=config_obj,
                kwargs=kwargs,
            )
            grouped_runs.append((target_graph, run_res_list))
    else:
        grouped_runs = _group_runs_by_graph(results_list, nx_graphs)

    node_scores, node_vars = _evaluate_grouped_modality(
        grouped_runs,
        modality="node",
        correlation_method=correlation_method,
        min_runs=num_runs,
    )
    edge_scores, edge_vars = _evaluate_grouped_modality(
        grouped_runs,
        modality="edge",
        correlation_method=correlation_method,
        min_runs=num_runs,
    )

    _validate_plot_values(
        [*node_scores, *edge_scores],
        metric_name="attribution consistency",
        min_finite=1,
    )

    _render_consistency_plot(
        node_scores=node_scores,
        edge_scores=edge_scores,
        node_vars=node_vars,
        edge_vars=edge_vars,
        num_runs=num_runs,
        show_plot=bool(show_plot),
        config_obj=config_obj,
        kwargs=kwargs,
    )

    rows: list[dict[str, Any]] = []
    if node_scores:
        rows.append(
            {
                "Metric": f"Node Consistency ({correlation_method})",
                "Score": float(np.mean(node_scores)),
                "Graphs Evaluated": len(node_scores),
            }
        )
    if edge_scores:
        rows.append(
            {
                "Metric": f"Edge Consistency ({correlation_method})",
                "Score": float(np.mean(edge_scores)),
                "Graphs Evaluated": len(edge_scores),
            }
        )

    if not rows:
        raise ValueError(
            f"No valid repeated GraphXWhyResult runs (at least {num_runs} per graph) "
            "found to compute attribution consistency."
        )

    df_out = pd.DataFrame(rows)
    save_path = kwargs.get("save_path")
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(out_path, index=False, encoding="utf-8")

    return df_out


def _validate_addition_mode(mode: str) -> AdditionMode:
    """Validate and normalize the structural addition mode.

    Args:
        mode: Candidate addition mode identifier.

    Returns:
        AdditionMode: Normalized mode (``"node"``, ``"edge"``, or ``"both"``).

    Raises:
        ValueError: If ``mode`` is not one of the supported values.

    """
    normalized = mode.strip().lower()
    if normalized not in ("node", "edge", "both"):
        raise ValueError(
            f"Invalid stability_addition_mode: '{mode}'. "
            "Expected 'node', 'edge', or 'both'."
        )
    return normalized  # type: ignore[return-value]


def _infer_feature_template(
    graph: nx.Graph,
    modality: Literal["node", "edge"],
) -> np.ndarray:
    """Infer a zero-valued ``float32`` feature tensor matching ``graph``.

    Args:
        graph: Target NetworkX graph instance.
        modality: Target element kind (``"node"`` or ``"edge"``).

    Returns:
        np.ndarray: Zero-filled ``float32`` array matching existing features.

    """
    if modality == "node":
        for _, attr_dict in graph.nodes(data=True):
            feat = attr_dict.get("features")
            if feat is not None:
                arr = np.asarray(feat)
                if arr.size > 0:
                    return np.zeros(arr.shape, dtype=np.float32)
        return np.zeros((1,), dtype=np.float32)

    for edge_entry in graph.edges(data=True):
        attr_dict = edge_entry[-1] if isinstance(edge_entry[-1], dict) else {}
        feat = attr_dict.get("features")
        if feat is not None:
            arr = np.asarray(feat)
            if arr.size > 0:
                return np.zeros(arr.shape, dtype=np.float32)
    return np.zeros((1,), dtype=np.float32)


def _next_edge_key_and_index(graph: nx.Graph) -> tuple[int, int]:
    """Return unique ``(key, index)`` integers for a newly added edge.

    Args:
        graph: Target NetworkX graph instance.

    Returns:
        tuple[int, int]: Next available multigraph edge key and ``"index"`` attr.

    """
    max_idx = -1
    has_index_attr = False
    for edge_entry in graph.edges(data=True):
        attr_dict = edge_entry[-1] if isinstance(edge_entry[-1], dict) else {}
        if "index" in attr_dict and attr_dict["index"] is not None:
            has_index_attr = True
            with contextlib.suppress(TypeError, ValueError):
                max_idx = max(max_idx, int(attr_dict["index"]))

    next_index = max_idx + 1 if has_index_attr else graph.number_of_edges()

    max_key = -1
    if _is_multigraph(graph):
        for edge_entry in graph.edges(keys=True):
            if len(edge_entry) >= 3:
                with contextlib.suppress(TypeError, ValueError):
                    max_key = max(max_key, int(edge_entry[2]))
        next_key = max(max_key + 1, next_index)
    else:
        next_key = next_index

    return next_key, next_index


def _add_edge_with_metadata(
    graph: nx.Graph,
    u: Any,  # noqa: ANN401
    v: Any,  # noqa: ANN401
    edge_feat: np.ndarray,
) -> None:
    """Add an edge to ``graph`` with consistent metadata and multigraph keys."""
    next_key, next_index = _next_edge_key_and_index(graph)
    if _is_multigraph(graph):
        graph.add_edge(u, v, key=next_key, features=edge_feat, index=next_index)
    else:
        graph.add_edge(u, v, features=edge_feat, index=next_index)


def _collect_existing_edge_pairs(graph: nx.Graph) -> set[Any]:
    """Collect non-self edge endpoints respecting directedness.

    Args:
        graph: Target NetworkX graph instance.

    Returns:
        set[Any]: Set of ``(u, v)`` tuples for directed graphs or
        ``frozenset({u, v})`` for undirected graphs.

    """
    if _is_directed(graph):
        return {(u, v) for u, v in graph.edges(data=False) if u != v}
    return {
        frozenset((edge[0], edge[1]))
        for edge in graph.edges(data=False)
        if edge[0] != edge[1]
    }


def _pick_missing_edge_pair(
    graph: nx.Graph,
    rng: np.random.Generator,
) -> tuple[Any, Any] | None:
    """Select an eligible non-self ``(u, v)`` pair for edge addition.

    Args:
        graph: Target NetworkX graph instance.
        rng: Deterministic NumPy generator for this step.

    Returns:
        tuple[Any, Any] | None: Candidate pair, or ``None`` when no new
        simple/directed edge can be added.

    """
    nodes = list(graph.nodes())
    if len(nodes) < 2:
        return None

    is_directed = _is_directed(graph)
    existing_pairs = _collect_existing_edge_pairs(graph)

    if is_directed:
        missing_pairs = [
            (u, v)
            for u in nodes
            for v in nodes
            if u != v and (u, v) not in existing_pairs
        ]
    else:
        missing_pairs = [
            (nodes[i], nodes[j])
            for i in range(len(nodes))
            for j in range(i + 1, len(nodes))
            if frozenset((nodes[i], nodes[j])) not in existing_pairs
        ]

    if missing_pairs:
        return missing_pairs[int(rng.integers(0, len(missing_pairs)))]

    if not _is_multigraph(graph):
        return None

    candidate_pairs = (
        [(u, v) for u in nodes for v in nodes if u != v]
        if is_directed
        else [
            (nodes[i], nodes[j])
            for i in range(len(nodes))
            for j in range(i + 1, len(nodes))
        ]
    )
    if not candidate_pairs:
        return None
    return candidate_pairs[int(rng.integers(0, len(candidate_pairs)))]


def _add_random_node(graph: nx.Graph, rng: np.random.Generator) -> nx.Graph:
    """Return a copy of ``graph`` with one new node and an incident edge.

    Args:
        graph: Original NetworkX graph instance.
        rng: Deterministic NumPy generator for this step.

    Returns:
        nx.Graph: Perturbed copy with one added node.

    """
    perturbed = copy.deepcopy(graph)
    existing_nodes = list(perturbed.nodes())

    all_int_nodes = all(
        isinstance(n, (int, np.integer)) and not isinstance(n, bool)
        for n in existing_nodes
    )
    if all_int_nodes:
        candidate_id: Any = 0
        while candidate_id in perturbed:
            candidate_id = int(candidate_id) + 1
    else:
        suffix = 0
        candidate_id = f"perturbed_node_{suffix}"
        while candidate_id in perturbed:
            suffix += 1
            candidate_id = f"perturbed_node_{suffix}"

    node_template = _infer_feature_template(perturbed, "node")
    node_feat = rng.normal(0.0, 0.05, size=node_template.shape).astype(np.float32)
    perturbed.add_node(candidate_id, features=node_feat)

    if existing_nodes:
        anchor_node = existing_nodes[int(rng.integers(0, len(existing_nodes)))]
        edge_template = _infer_feature_template(perturbed, "edge")
        edge_feat = rng.normal(0.0, 0.05, size=edge_template.shape).astype(np.float32)
        if _is_directed(perturbed) and int(rng.integers(0, 2)) == 1:
            _add_edge_with_metadata(perturbed, candidate_id, anchor_node, edge_feat)
        else:
            _add_edge_with_metadata(perturbed, anchor_node, candidate_id, edge_feat)

    return perturbed


def _perturb_saturated_edge_features(
    graph: nx.Graph,
    rng: np.random.Generator,
    sigma: float = 0.05,
) -> bool:
    """Apply subtle Gaussian noise to existing edge features on a full graph.

    Args:
        graph: Target NetworkX graph that has no available new edge slots.
        rng: Deterministic NumPy generator for this perturbation step.
        sigma: Standard deviation of Gaussian noise added to edge features.

    Returns:
        bool: ``True`` if at least one edge's feature array was perturbed,
        otherwise ``False``.

    """
    is_multi = _is_multigraph(graph)
    edges = (
        list(graph.edges(keys=True, data=True))
        if is_multi
        else list(graph.edges(data=True))
    )
    updated = False

    for edge_entry in edges:
        attr_dict = edge_entry[-1] if isinstance(edge_entry[-1], dict) else {}
        feat = attr_dict.get("features")
        if feat is None:
            continue
        feat_arr = np.asarray(feat, dtype=np.float32)
        if feat_arr.size == 0:
            continue
        noise = rng.normal(0.0, sigma, size=feat_arr.shape).astype(np.float32)
        attr_dict["features"] = feat_arr + noise
        updated = True

    return updated


def _add_random_edge(graph: nx.Graph, rng: np.random.Generator) -> nx.Graph:
    """Return a copy of ``graph`` with one new edge or fallback perturbation.

    Args:
        graph: Original NetworkX graph instance.
        rng: Deterministic NumPy generator for this step.

    Returns:
        nx.Graph: Perturbed copy with one added edge, or feature-perturbed
        copy when the graph is saturated.

    """
    perturbed = copy.deepcopy(graph)
    if perturbed.number_of_nodes() < 2:
        return _add_random_node(perturbed, rng)

    is_multi = _is_multigraph(perturbed)
    is_dir = _is_directed(perturbed)
    self_loops_count = int(nx.number_of_selfloops(perturbed))
    pair = _pick_missing_edge_pair(perturbed, rng)
    if pair is None:
        feat_perturbed = _perturb_saturated_edge_features(perturbed, rng)
        logger.warning(
            "Stability edge addition skipped: graph is saturated "
            "(directed=%s, multigraph=%s, self_loops=%d, nodes=%d, edges=%d, "
            "edge_feature_fallback=%s).",
            is_dir,
            is_multi,
            self_loops_count,
            perturbed.number_of_nodes(),
            perturbed.number_of_edges(),
            feat_perturbed,
        )
        return perturbed

    edge_template = _infer_feature_template(perturbed, "edge")
    edge_feat = rng.normal(0.0, 0.05, size=edge_template.shape).astype(np.float32)
    if is_multi:
        logger.info(
            "Stability edge addition on multigraph: adding parallel edge %s "
            "(self_loops=%d, edges_before=%d).",
            pair,
            self_loops_count,
            perturbed.number_of_edges(),
        )
    _add_edge_with_metadata(perturbed, pair[0], pair[1], edge_feat)
    return perturbed


def _resolve_active_modalities(
    graph: nx.Graph,
    res: GraphXWhyResult,
) -> tuple[bool, bool]:
    """Determine which modalities have valid attribution vectors for ``graph``.

    Args:
        graph: Normalized NetworkX graph.
        res: Explanation result associated with ``graph``.

    Returns:
        tuple[bool, bool]: ``(has_node, has_edge)`` availability flags.

    """
    node_vec = _extract_result_vector(res, graph, modality="node")
    edge_vec = _extract_result_vector(res, graph, modality="edge")
    has_node = graph.number_of_nodes() >= 2 and node_vec.size >= 2
    has_edge = graph.number_of_edges() >= 2 and edge_vec.size >= 2
    return has_node, has_edge


def _compute_jaccard_stability(
    original_scores: np.ndarray,
    perturbed_scores: np.ndarray,
    top_k_ratio: float = 0.25,
) -> float:
    """Compute Jaccard similarity between top-k original and perturbed scores.

    Args:
        original_scores: 1-D attribution scores on the baseline graph.
        perturbed_scores: 1-D attribution scores after structural perturbation.
        top_k_ratio: Fraction of shared elements included in each top-k set.

    Returns:
        float: Jaccard similarity score in ``[0.0, 1.0]``.

    """
    orig_arr = np.nan_to_num(
        np.asarray(original_scores, dtype=np.float64).ravel(),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    pert_arr = np.nan_to_num(
        np.asarray(perturbed_scores, dtype=np.float64).ravel(),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    shared_len = min(len(orig_arr), len(pert_arr))
    if shared_len <= 0:
        return 1.0 if (len(orig_arr) == 0 and len(pert_arr) == 0) else 0.0

    k = max(1, min(shared_len, int(np.ceil(shared_len * top_k_ratio))))
    orig_top = set(np.argsort(np.abs(orig_arr[:shared_len]))[-k:].tolist())
    pert_top = set(np.argsort(np.abs(pert_arr[:shared_len]))[-k:].tolist())

    union_set = orig_top | pert_top
    if not union_set:
        return 1.0
    return float(len(orig_top & pert_top)) / float(len(union_set))


def _explain_with_seed(
    explainer: Any,  # noqa: ANN401
    graph: nx.Graph,
    model: Any,  # noqa: ANN401
    step_seed: int,
    base_config: Any,  # noqa: ANN401
    kwargs: dict[str, Any],
) -> GraphXWhyResult:
    """Run explanation on ``graph`` under ``step_seed`` without config mutation.

    Args:
        explainer: Explainer instance supporting ``explain``.
        graph: Perturbed target graph.
        model: Optional model override.
        step_seed: Deterministic seed for this perturbation step.
        base_config: Runtime configuration object.
        kwargs: Extra keyword arguments forwarded from ``attribution_stability``.

    Returns:
        GraphXWhyResult: Explanation output on ``graph``.

    """
    set_random_seed(step_seed)
    run_explainer = _build_run_explainer(explainer, step_seed, base_config)
    explain_kwargs: dict[str, Any] = {
        "explain_mode": kwargs.get(
            "explain_mode",
            getattr(base_config, "explain_mode", "both"),
        ),
        "calculate_fidelity": False,
    }
    num_perturb = _resolve_num_perturbations(base_config, kwargs)
    if num_perturb is not None:
        explain_kwargs["num_perturbations"] = num_perturb
    if model is not None:
        explain_kwargs["model"] = model
    return run_explainer.explain(instance=graph, **explain_kwargs)  # type: ignore[no-any-return]


def _maybe_plot_perturbation_preview(
    original_graph: nx.Graph,
    modified_graph: nx.Graph,
    *,
    graph_idx: int,
    step_idx: int,
    file_prefix: str,
    target_dir: Path,
    show_plot: bool,
) -> None:
    """Save perturbation preview SVG for the first two steps of graph 0.

    Args:
        original_graph: Unperturbed baseline graph.
        modified_graph: Graph after structural addition.
        graph_idx: Index of the evaluated graph.
        step_idx: Perturbation step index.
        file_prefix: Output filename prefix.
        target_dir: Destination directory.
        show_plot: Whether to render interactively.

    """
    if graph_idx == 0 and step_idx in (0, 1):
        plot_structural_perturbation_preview(
            original_graph=original_graph,
            modified_graph=modified_graph,
            file_prefix=file_prefix,
            run_dir=target_dir,
            step_idx=step_idx,
            show_plot=show_plot,
        )


def _evaluate_graph_stability(
    graph: nx.Graph,
    base_result: GraphXWhyResult,
    *,
    explainer: Any,  # noqa: ANN401
    model: Any,  # noqa: ANN401
    num_perturbations: int,
    addition_mode: AdditionMode,
    top_k_ratio: float,
    base_seed: int,
    graph_idx: int,
    base_config: Any,  # noqa: ANN401
    target_dir: Path,
    file_prefix: str,
    show_plot: bool,
    kwargs: dict[str, Any],
) -> tuple[float | None, float | None]:
    """Evaluate node and edge Jaccard stability for a single graph.

    Args:
        graph: Baseline NetworkX graph.
        base_result: Baseline ``GraphXWhyResult`` for ``graph``.
        explainer: Explainer instance used to re-explain perturbed graphs.
        model: Optional model override.
        num_perturbations: Number of structural additions to evaluate.
        addition_mode: Mode controlling node, edge, or alternating additions.
        top_k_ratio: Top-k ratio passed to ``_compute_jaccard_stability``.
        base_seed: Base experiment seed.
        graph_idx: Index of ``graph`` in the evaluation batch.
        base_config: Runtime configuration object.
        target_dir: Output directory for perturbation preview plots.
        file_prefix: Prefix for saved plot filenames.
        show_plot: Whether to display plots interactively.
        kwargs: Extra keyword arguments forwarded to ``_explain_with_seed``.

    Returns:
        tuple[float | None, float | None]: Mean node and edge Jaccard scores.

    """
    orig_node_vec = _extract_result_vector(base_result, graph, modality="node")
    orig_edge_vec = _extract_result_vector(base_result, graph, modality="edge")
    has_node, has_edge = _resolve_active_modalities(graph, base_result)
    if not has_node and not has_edge:
        return None, None

    node_step_scores: list[float] = []
    edge_step_scores: list[float] = []

    for p_idx in range(num_perturbations):
        step_seed = int(base_seed) + graph_idx * 1000 + p_idx
        set_random_seed(step_seed)
        step_rng = np.random.default_rng(seed=step_seed)

        if addition_mode == "node":
            modified_graph = _add_random_node(graph, step_rng)
        elif addition_mode == "edge":
            modified_graph = _add_random_edge(graph, step_rng)
        else:
            modified_graph = (
                _add_random_node(graph, step_rng)
                if p_idx % 2 == 0
                else _add_random_edge(graph, step_rng)
            )

        _maybe_plot_perturbation_preview(
            original_graph=graph,
            modified_graph=modified_graph,
            graph_idx=graph_idx,
            step_idx=p_idx,
            file_prefix=file_prefix,
            target_dir=target_dir,
            show_plot=show_plot,
        )

        pert_res = _explain_with_seed(
            explainer=explainer,
            graph=modified_graph,
            model=model,
            step_seed=step_seed,
            base_config=base_config,
            kwargs=kwargs,
        )
        pert_has_node, pert_has_edge = _resolve_active_modalities(
            modified_graph, pert_res
        )

        if has_node and pert_has_node:
            pert_node_vec = _extract_result_vector(
                pert_res, modified_graph, modality="node"
            )
            node_step_scores.append(
                _compute_jaccard_stability(
                    orig_node_vec, pert_node_vec, top_k_ratio=top_k_ratio
                )
            )

        if has_edge and pert_has_edge:
            pert_edge_vec = _extract_result_vector(
                pert_res, modified_graph, modality="edge"
            )
            edge_step_scores.append(
                _compute_jaccard_stability(
                    orig_edge_vec, pert_edge_vec, top_k_ratio=top_k_ratio
                )
            )

    node_score = float(np.mean(node_step_scores)) if node_step_scores else None
    edge_score = float(np.mean(edge_step_scores)) if edge_step_scores else None
    return node_score, edge_score


def attribution_stability(
    result: GraphXWhyResult | Sequence[GraphXWhyResult],
    stability_num_perturbations: int = 4,
    top_k_ratio: float = 0.25,
    show_plot: bool = False,
    *args: Any,  # noqa: ANN401
    **kwargs: Any,  # noqa: ANN401
) -> pd.DataFrame:
    """Evaluate attribution stability via Jaccard similarity after additions.

    Args:
        result: A ``GraphXWhyResult`` or sequence of ``GraphXWhyResult`` objects
            representing baseline explanations on the original graphs.
        stability_num_perturbations: Dedicated number of structural additions per
            graph (minimum ``1``).
        top_k_ratio: Fraction of shared elements included in top-k Jaccard sets.
        show_plot: Whether to display generated stability/perturbation plots.
        *args: Ignored positional extras for signature compatibility.
        **kwargs: Optional keyword arguments including ``explainer``, ``model``,
            ``graphs``, ``stability_addition_mode``, ``config``, ``seed``,
            ``run_dir``, and ``save_path``.

    Returns:
        pd.DataFrame: Summary DataFrame of node/edge Jaccard stability scores.

    Raises:
        ValueError: If inputs are invalid, ``explainer`` is missing, or no
            stability scores can be computed.

    """
    del args
    num_perturbations = int(stability_num_perturbations)
    if num_perturbations < 1:
        raise ValueError(
            "'stability_num_perturbations' must be at least 1, "
            f"got {stability_num_perturbations}."
        )
    if not (0.0 < top_k_ratio <= 1.0):
        raise ValueError(f"'top_k_ratio' must be in (0.0, 1.0], got {top_k_ratio}.")

    results_list = (
        list(result)
        if isinstance(result, Sequence) and not isinstance(result, (str, bytes))
        else [result]
    )
    if not results_list:
        raise ValueError("'result' must contain at least one GraphXWhyResult.")

    explainer_obj = kwargs.get("explainer")
    if explainer_obj is None:
        raise ValueError(
            "'explainer' is required in attribution_stability to evaluate "
            "attributions on structurally perturbed graphs."
        )

    config_obj = kwargs.get("config")
    effective_cfg = (
        config_obj if config_obj is not None else getattr(explainer_obj, "config", None)
    )
    seed_from_config = (
        getattr(effective_cfg, "seed", getattr(effective_cfg, "random_seed", None))
        if effective_cfg is not None
        else None
    )
    base_seed = int(
        kwargs.get(
            "seed",
            kwargs.get(
                "random_seed",
                seed_from_config if seed_from_config is not None else 42,
            ),
        )
    )
    set_random_seed(base_seed)

    raw_mode = kwargs.get(
        "stability_addition_mode",
        getattr(effective_cfg, "stability_addition_mode", "both"),
    )
    addition_mode = _validate_addition_mode(str(raw_mode))

    graphs_arg = kwargs.get("graphs")
    if (
        isinstance(graphs_arg, Sequence)
        and not isinstance(graphs_arg, (str, bytes))
        and len(graphs_arg) == len(results_list)
    ):
        raw_graphs = list(graphs_arg)
    elif graphs_arg is not None:
        raw_graphs = [graphs_arg] * len(results_list)
    else:
        raw_graphs = [None] * len(results_list)

    nx_graphs = [
        _normalize_to_nx_graph(
            raw_graphs[idx] if raw_graphs[idx] is not None else res.graph
        )
        for idx, res in enumerate(results_list)
    ]

    run_dir_raw = kwargs.get("run_dir")
    save_path_raw = kwargs.get("save_path")
    if run_dir_raw is not None:
        target_dir = Path(run_dir_raw)
    elif save_path_raw is not None:
        target_dir = Path(save_path_raw).parent
    elif getattr(effective_cfg, "output_dir", None) is not None:
        target_dir = Path(str(effective_cfg.output_dir))  # type: ignore[union-attr]
    else:
        target_dir = Path(".")

    dataset_name = _resolve_label_part(
        kwargs.get("dataset_name", getattr(effective_cfg, "dataset_name", None)),
        "graph",
    )
    model_type = _resolve_label_part(
        kwargs.get(
            "model_type",
            getattr(
                effective_cfg,
                "graph_model_type",
                getattr(effective_cfg, "model_type", None),
            ),
        ),
        "model",
    )
    file_prefix = f"{dataset_name}_{model_type}"

    node_jaccard_per_graph: list[float] = []
    edge_jaccard_per_graph: list[float] = []

    for graph_idx, res in enumerate(results_list):
        graph = nx_graphs[graph_idx]
        if graph is None:
            continue

        node_score, edge_score = _evaluate_graph_stability(
            graph=graph,
            base_result=res,
            explainer=explainer_obj,
            model=kwargs.get("model"),
            num_perturbations=num_perturbations,
            addition_mode=addition_mode,
            top_k_ratio=top_k_ratio,
            base_seed=base_seed,
            graph_idx=graph_idx,
            base_config=effective_cfg,
            target_dir=target_dir,
            file_prefix=file_prefix,
            show_plot=bool(show_plot),
            kwargs=kwargs,
        )
        if node_score is not None:
            node_jaccard_per_graph.append(node_score)
        if edge_score is not None:
            edge_jaccard_per_graph.append(edge_score)

    if not node_jaccard_per_graph and not edge_jaccard_per_graph:
        raise ValueError("No valid graphs found to evaluate attribution stability.")

    logger.debug(
        "Per-graph node Jaccard stability (%s, n=%d): %s",
        file_prefix,
        len(node_jaccard_per_graph),
        [round(score, 4) for score in node_jaccard_per_graph],
    )
    logger.debug(
        "Per-graph edge Jaccard stability (%s, n=%d): %s",
        file_prefix,
        len(edge_jaccard_per_graph),
        [round(score, 4) for score in edge_jaccard_per_graph],
    )

    combined_stability_scores = [*node_jaccard_per_graph, *edge_jaccard_per_graph]
    _validate_plot_values(
        combined_stability_scores,
        metric_name="attribution stability",
        min_finite=1,
    )

    plot_attribution_stability_jaccard(
        node_jaccard_scores=node_jaccard_per_graph,
        edge_jaccard_scores=edge_jaccard_per_graph,
        file_prefix=file_prefix,
        run_dir=target_dir,
        num_perturbations=num_perturbations,
        show_plot=bool(show_plot),
    )

    rows: list[dict[str, Any]] = []
    if node_jaccard_per_graph:
        rows.append(
            {
                "Metric": "Node Stability (jaccard)",
                "Score": float(np.mean(node_jaccard_per_graph)),
                "Graphs Evaluated": len(node_jaccard_per_graph),
            }
        )
    if edge_jaccard_per_graph:
        rows.append(
            {
                "Metric": "Edge Stability (jaccard)",
                "Score": float(np.mean(edge_jaccard_per_graph)),
                "Graphs Evaluated": len(edge_jaccard_per_graph),
            }
        )

    df_out = pd.DataFrame(rows)
    if save_path_raw is not None:
        out_path = Path(save_path_raw)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(out_path, index=False, encoding="utf-8")

    return df_out


def _validate_perturbation_mode(mode: str) -> PerturbationMode:
    """Validate and normalize the node perturbation mode.

    Args:
        mode: Candidate perturbation mode identifier.

    Returns:
        PerturbationMode: Normalized mode (``"soft"`` or ``"hard"``).

    Raises:
        ValueError: If ``mode`` is not ``"soft"`` or ``"hard"``.

    """
    normalized = mode.strip().lower()
    if normalized not in ("soft", "hard"):
        raise ValueError(
            f"Invalid perturbation_mode: '{mode}'. Expected 'soft' or 'hard'."
        )
    return normalized  # type: ignore[return-value]


def _iter_candidate_node_indices(top_nodes: Any) -> Iterable[Any]:  # noqa: ANN401
    """Yield flat candidate node indices from heterogeneous ``top_features`` values.

    Args:
        top_nodes: Raw ``top_features`` attribute from a ``GraphXWhyResult``.

    Returns:
        Iterable[Any]: Sequence or generator of candidate index values.

    Raises:
        None: Non-iterable inputs yield nothing.

    """
    if top_nodes is None:
        return ()
    if isinstance(top_nodes, dict):
        return list(top_nodes.keys())
    if isinstance(top_nodes, (set, frozenset, tuple, list)):
        return list(top_nodes)
    if isinstance(top_nodes, np.ndarray):
        if top_nodes.ndim == 0:
            item = top_nodes.item()
            return _iter_candidate_node_indices(item) if item is not top_nodes else ()
        return top_nodes.ravel().tolist()
    if isinstance(top_nodes, (int, np.integer)) and not isinstance(top_nodes, bool):
        return (int(top_nodes),)
    return ()


def _build_top_node_mask(
    num_nodes: int,
    top_nodes: Any,  # noqa: ANN401
    *,
    fallback_all_nodes: bool = True,
) -> np.ndarray:
    """Build a safe binary node mask of shape ``(num_nodes,)`` from ``top_nodes``.

    Args:
        num_nodes: Total number of nodes in the target graph.
        top_nodes: Indices or container representing important nodes.
        fallback_all_nodes: When ``True``, selects all nodes if no valid
            indices are found in ``top_nodes``; otherwise returns an all-zero
            mask.

    Returns:
        np.ndarray: Binary integer mask of shape ``(num_nodes,)``.

    Raises:
        ValueError: If ``num_nodes`` is negative.

    """
    if num_nodes < 0:
        raise ValueError(f"'num_nodes' must be non-negative, got {num_nodes}.")
    mask = np.zeros(num_nodes, dtype=int)
    if num_nodes == 0:
        return mask

    for raw_idx in _iter_candidate_node_indices(top_nodes):
        if isinstance(raw_idx, bool):
            continue
        with contextlib.suppress(TypeError, ValueError):
            idx_int = int(raw_idx)
            if 0 <= idx_int < num_nodes:
                mask[idx_int] = 1

    if not np.any(mask > 0):
        logger.warning(
            "No valid indices found in top_features for graph with %d nodes; "
            "fallback_all_nodes=%s.",
            num_nodes,
            fallback_all_nodes,
        )
        if fallback_all_nodes:
            mask[:] = 1
    return mask


def _resolve_distance_metric(
    config_obj: Any,  # noqa: ANN401
    kwargs: dict[str, Any],
) -> tuple[Any, str]:
    """Resolve distance metric object and human-readable label.

    Args:
        config_obj: Optional configuration object containing ``distance_type``.
        kwargs: Keyword arguments forwarded to ``attribution_distribution_shift``.

    Returns:
        tuple[Any, str]: Pair of ``(metric_object, lowercase_label)``.

    Raises:
        None: Falls back to ``"wasserstein"`` when unset.

    """
    raw_metric = kwargs.get(
        "distance_type",
        getattr(config_obj, "distance_type", "wasserstein"),
    )
    label = (
        raw_metric.value.lower()
        if hasattr(raw_metric, "value")
        else str(raw_metric).lower()
    )
    return raw_metric, label


def _resolve_graphs_for_results(
    results_list: Sequence[GraphXWhyResult],
    graphs_arg: Any,  # noqa: ANN401
) -> list[nx.Graph | None]:
    """Normalize input graphs to align one-to-one with ``results_list``.

    Args:
        results_list: Non-empty sequence of baseline explanation results.
        graphs_arg: Optional graph or sequence of graphs supplied by caller.

    Returns:
        list[nx.Graph | None]: Normalized NetworkX graphs matching ``results_list``.

    Raises:
        ValueError: If ``graphs_arg`` is a sequence whose length does not match
            ``results_list``.

    """
    expected_len = len(results_list)
    if graphs_arg is None:
        raw_graphs: list[Any] = [None] * expected_len
    elif isinstance(graphs_arg, Sequence) and not isinstance(graphs_arg, (str, bytes)):
        if len(graphs_arg) != expected_len:
            raise ValueError(
                f"'graphs' length ({len(graphs_arg)}) must match 'result' "
                f"length ({expected_len})."
            )
        raw_graphs = list(graphs_arg)
    else:
        raw_graphs = [graphs_arg] * expected_len

    return [
        _normalize_to_nx_graph(
            raw_graphs[idx] if raw_graphs[idx] is not None else res.graph
        )
        for idx, res in enumerate(results_list)
    ]


def _resolve_target_dir(
    effective_cfg: Any,  # noqa: ANN401
    run_dir_raw: Any,  # noqa: ANN401
    save_path_raw: Any,  # noqa: ANN401
) -> Path:
    """Resolve the output directory for distribution shift artifacts.

    Args:
        effective_cfg: Effective runtime configuration object.
        run_dir_raw: Explicit ``run_dir`` override if provided.
        save_path_raw: Explicit ``save_path`` CSV override if provided.

    Returns:
        Path: Target directory where plots are written.

    Raises:
        None: Defaults to current working directory when no path is provided.

    """
    if run_dir_raw is not None:
        return Path(run_dir_raw)
    if save_path_raw is not None:
        return Path(save_path_raw).parent
    if getattr(effective_cfg, "output_dir", None) is not None:
        return Path(str(effective_cfg.output_dir))
    return Path(".")


def _compute_node_feature_shift(
    graph: nx.Graph,
    res: GraphXWhyResult,
    distance_metric: Any,  # noqa: ANN401
    perturbation_mode: PerturbationMode,
    graph_idx: int = -1,
) -> float:
    """Compute node feature distribution shift for a single graph explanation.

    Args:
        graph: Normalized baseline NetworkX graph.
        res: Baseline explanation result for ``graph``.
        distance_metric: Distance metric passed to ``calculate_feature_distances``.
        perturbation_mode: Node perturbation mode (``"soft"`` or ``"hard"``).
        graph_idx: Optional graph index used for diagnostic logging.

    Returns:
        float: Finite distance score, or ``float("nan")`` if unavailable.

    Raises:
        ValueError: If ``perturbation_mode`` is invalid.

    """
    mode = _validate_perturbation_mode(perturbation_mode)
    n_nodes = graph.number_of_nodes()
    if n_nodes <= 0:
        logger.debug("Skipping node shift at graph %d: graph has no nodes.", graph_idx)
        return float("nan")

    top_nodes = getattr(res, "top_features", None)
    node_mask = _build_top_node_mask(n_nodes, top_nodes)

    indexed_base = nx.convert_node_labels_to_integers(
        graph, first_label=0, ordering="default"
    )
    p_graph_nodes = perturb_graph_nodes(
        input_graph=indexed_base,
        perturbation_mask=node_mask,
        mode=mode,
    )
    if p_graph_nodes.number_of_nodes() == 0:
        logger.warning(
            "Skipping node shift at graph %d: perturbed graph is empty.", graph_idx
        )
        return float("nan")

    dist_val = calculate_feature_distances(
        graph_i=indexed_base,
        graph_j=p_graph_nodes,
        metric=distance_metric,
        feature_key="features",
        mode="latent",
    )
    if not np.isfinite(dist_val):
        logger.warning(
            "Non-finite node feature distance (%s) at graph %d; excluding.",
            dist_val,
            graph_idx,
        )
        return float("nan")
    return float(dist_val)


def _assign_edge_weights(
    graph: nx.Graph,
    edge_weights: Sequence[float] | np.ndarray | None,
    default_weight: float = 1.0,
) -> nx.Graph:
    """Return a deep copy of ``graph`` with ``'weight'`` set across edges.

    Args:
        graph: Source NetworkX graph instance.
        edge_weights: Optional sequence or array of per-edge weights.
        default_weight: Fallback edge weight when missing or non-finite.

    Returns:
        nx.Graph: Deep-copied graph with ``"weight"`` assigned on every edge.

    Raises:
        None: Non-finite entries fall back to ``default_weight``.

    """
    weighted_graph = copy.deepcopy(graph)
    is_multi = _is_multigraph(weighted_graph)
    ordered_edges = (
        list(weighted_graph.edges(keys=True, data=False))
        if is_multi
        else list(weighted_graph.edges(data=False))
    )
    weights_arr = (
        np.asarray(edge_weights, dtype=np.float64).ravel()
        if edge_weights is not None
        else None
    )

    for e_idx, edge in enumerate(ordered_edges):
        if weights_arr is not None and e_idx < len(weights_arr):
            val = float(weights_arr[e_idx])
            w_val = val if np.isfinite(val) else float(default_weight)
        else:
            w_val = float(default_weight)

        if is_multi:
            u, v, key = edge[:3]
            weighted_graph.edges[u, v, key]["weight"] = w_val
        else:
            u, v = edge[:2]
            weighted_graph.edges[u, v]["weight"] = w_val

    return weighted_graph


def _compute_edge_structural_deviation(
    graph: nx.Graph,
    res: GraphXWhyResult,
    distance_metric: Any,  # noqa: ANN401
    graph_idx: int = -1,
) -> float:
    """Compute edge weight structural deviation for a single graph explanation.

    Args:
        graph: Normalized baseline NetworkX graph.
        res: Baseline explanation result containing ``edge_result``.
        distance_metric: Distance metric passed to ``calculate_edge_weight_distances``.
        graph_idx: Optional graph index used for diagnostic logging.

    Returns:
        float: Finite distance score, or ``float("nan")`` if unavailable.

    Raises:
        None: Non-finite distances or empty edge sets return ``NaN``.

    """
    if graph.number_of_edges() <= 0:
        logger.debug("Skipping edge deviation at graph %d: no edges.", graph_idx)
        return float("nan")

    edge_vec = _extract_result_vector(res, graph, modality="edge")
    if edge_vec.size == 0:
        logger.debug(
            "Edge attribution vector empty at graph %d; using default weights.",
            graph_idx,
        )
    bounded_coeffs = np.clip(np.abs(edge_vec), 0.0, 1.0) if edge_vec.size > 0 else None
    p_graph_edges = _assign_edge_weights(
        graph=graph,
        edge_weights=bounded_coeffs,
        default_weight=0.0,
    )
    baseline_graph = _assign_edge_weights(
        graph=graph,
        edge_weights=None,
        default_weight=1.0,
    )
    dist_val = calculate_edge_weight_distances(
        graph_i=baseline_graph,
        graph_j=p_graph_edges,
        metric=distance_metric,
        weight_key="weight",
        mode="latent",
    )
    if not np.isfinite(dist_val):
        logger.warning(
            "Non-finite edge structural distance (%s) at graph %d; excluding.",
            dist_val,
            graph_idx,
        )
        return float("nan")
    return float(dist_val)


def attribution_distribution_shift(
    result: GraphXWhyResult | Sequence[GraphXWhyResult],
    show_plot: bool = False,
    *args: Any,  # noqa: ANN401
    **kwargs: Any,  # noqa: ANN401
) -> pd.DataFrame:
    """Evaluate feature distribution shifts and edge structural deviations.

    Args:
        result: A ``GraphXWhyResult`` or non-empty sequence of results.
        show_plot: Whether to display the distribution shift plot interactively.
        *args: Ignored positional extras for signature compatibility.
        **kwargs: Optional overrides including ``explainer``, ``graphs``,
            ``config``, ``seed`` / ``random_seed``, ``perturbation_mode``,
            ``distance_type``, ``dataset_name``, ``model_type``, ``run_dir``,
            and ``save_path``.

    Returns:
        pd.DataFrame: Summary DataFrame with ``Metric``, ``Distance (Shift)``,
        and ``Graphs Evaluated``.

    Raises:
        ValueError: If ``result`` is empty, ``graphs`` length mismatches,
            ``perturbation_mode`` is invalid, or no valid shift scores are
            computed.

    """
    del args
    results_list = (
        list(result)
        if isinstance(result, Sequence) and not isinstance(result, (str, bytes))
        else [result]
    )
    if not results_list:
        raise ValueError("'result' must contain at least one GraphXWhyResult.")

    explainer_obj = kwargs.get("explainer")
    config_obj = kwargs.get("config")
    effective_cfg = (
        config_obj if config_obj is not None else getattr(explainer_obj, "config", None)
    )

    seed_from_config = (
        getattr(effective_cfg, "seed", getattr(effective_cfg, "random_seed", None))
        if effective_cfg is not None
        else None
    )
    base_seed = int(
        kwargs.get(
            "seed",
            kwargs.get(
                "random_seed",
                seed_from_config if seed_from_config is not None else 42,
            ),
        )
    )
    set_random_seed(base_seed)

    perturbation_mode = _validate_perturbation_mode(
        str(
            kwargs.get(
                "perturbation_mode",
                getattr(effective_cfg, "perturbation_mode", "soft"),
            )
        )
    )
    distance_metric, distance_label = _resolve_distance_metric(effective_cfg, kwargs)
    nx_graphs = _resolve_graphs_for_results(results_list, kwargs.get("graphs"))

    node_shifts: list[float] = []
    edge_shifts: list[float] = []

    for idx, res in enumerate(results_list):
        graph = nx_graphs[idx]
        if graph is None:
            logger.debug("Skipping graph %d: normalized graph is None.", idx)
            continue

        explain_mode = str(getattr(res, "explain_type", "both"))
        if explain_mode in ("node", "both"):
            try:
                n_dist = _compute_node_feature_shift(
                    graph=graph,
                    res=res,
                    distance_metric=distance_metric,
                    perturbation_mode=perturbation_mode,
                    graph_idx=idx,
                )
            except Exception as exc:
                logger.warning(
                    "Node distribution shift error at graph %d: %s", idx, exc
                )
                n_dist = float("nan")
            if np.isfinite(n_dist):
                node_shifts.append(n_dist)

        if explain_mode in ("edge", "both"):
            if getattr(res, "edge_result", None) is None:
                logger.debug(
                    "Skipping edge deviation at graph %d: edge_result is None.", idx
                )
            else:
                try:
                    e_dist = _compute_edge_structural_deviation(
                        graph=graph,
                        res=res,
                        distance_metric=distance_metric,
                        graph_idx=idx,
                    )
                except Exception as exc:
                    logger.warning(
                        "Edge distribution shift error at graph %d: %s", idx, exc
                    )
                    e_dist = float("nan")
                if np.isfinite(e_dist):
                    edge_shifts.append(e_dist)

    if not node_shifts and not edge_shifts:
        raise ValueError(
            "No valid graphs found to evaluate attribution distribution shift."
        )

    save_path_raw = kwargs.get("save_path")
    target_dir = _resolve_target_dir(
        effective_cfg=effective_cfg,
        run_dir_raw=kwargs.get("run_dir"),
        save_path_raw=save_path_raw,
    )

    dataset_name = _resolve_label_part(
        kwargs.get("dataset_name", getattr(effective_cfg, "dataset_name", None)),
        "graph",
    )
    model_type = _resolve_label_part(
        kwargs.get(
            "model_type",
            getattr(
                effective_cfg,
                "graph_model_type",
                getattr(effective_cfg, "model_type", None),
            ),
        ),
        "model",
    )

    _validate_plot_values(
        [*node_shifts, *edge_shifts],
        metric_name="attribution distribution shift",
        min_finite=1,
    )

    plot_attribution_distribution_shift(
        node_shifts=node_shifts,
        edge_shifts=edge_shifts,
        file_prefix=f"{dataset_name}_{model_type}",
        run_dir=target_dir,
        distance_type=distance_label,
        show_plot=bool(show_plot),
    )

    summary_rows: list[dict[str, Any]] = []
    if node_shifts:
        summary_rows.append(
            {
                "Metric": "Average Node Feature Shift",
                "Distance (Shift)": float(np.mean(node_shifts)),
                "Graphs Evaluated": len(node_shifts),
            }
        )
    if edge_shifts:
        summary_rows.append(
            {
                "Metric": "Average Edge Structural Deviation",
                "Distance (Shift)": float(np.mean(edge_shifts)),
                "Graphs Evaluated": len(edge_shifts),
            }
        )

    df_out = pd.DataFrame(summary_rows, columns=DISTRIBUTION_SHIFT_COLUMNS)
    if save_path_raw is not None:
        out_path = Path(save_path_raw)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(out_path, index=False, encoding="utf-8")

    return df_out


def _to_finite_float(raw_val: Any) -> float:  # noqa: ANN401
    """Convert a numeric scalar (excluding booleans) to a finite float.

    Args:
        raw_val: Candidate scalar value to convert.

    Returns:
        float: Finite float value, or ``float("nan")`` if invalid/non-finite.

    Raises:
        None: Invalid conversions return ``NaN``.

    """
    if raw_val is None or isinstance(raw_val, bool):
        return float("nan")
    if not isinstance(raw_val, (int, float, np.number)):
        return float("nan")
    with contextlib.suppress(TypeError, ValueError):
        val = float(raw_val)
        if np.isfinite(val):
            return val
    return float("nan")


def _last_finite_from_series(series: pd.Series) -> float:
    """Return the last finite numeric value in ``series``, or ``NaN``."""
    for raw_val in reversed(series.tolist()):
        val = _to_finite_float(raw_val)
        if np.isfinite(val):
            return val
    return float("nan")


def _extract_r2_from_metrics_container(metrics_obj: Any) -> float:  # noqa: ANN401
    """Extract a validated R-squared or fidelity score from ``res.metrics``.

    Args:
        metrics_obj: Metrics container (scalar, dict, DataFrame, or object).

    Returns:
        float: Finite fidelity score, or ``float("nan")`` if no explicit
            fidelity field is present.

    Raises:
        None: Missing or malformed containers return ``NaN``.

    """
    if metrics_obj is None:
        return float("nan")

    scalar_val = _to_finite_float(metrics_obj)
    if np.isfinite(scalar_val):
        return scalar_val

    if isinstance(metrics_obj, dict):
        lowered = {
            str(k).strip().lower(): v
            for k, v in metrics_obj.items()
            if not isinstance(k, bool)
        }
        for key in _FIDELITY_KEYS:
            val = _to_finite_float(lowered.get(key.strip().lower()))
            if np.isfinite(val):
                return val
        return float("nan")

    if isinstance(metrics_obj, pd.DataFrame) and not metrics_obj.empty:
        lower_cols = {str(c).strip().lower(): c for c in metrics_obj.columns}
        for key in _FIDELITY_KEYS:
            col_name = lower_cols.get(key.strip().lower())
            if col_name is not None:
                series = metrics_obj[col_name]
                if isinstance(series, pd.Series) and not series.empty:
                    val = _last_finite_from_series(series)
                    if np.isfinite(val):
                        return val

        for col in metrics_obj.columns:
            if not _FIDELITY_PATTERN.search(str(col)):
                continue
            series = metrics_obj[col]
            if isinstance(series, pd.Series) and not series.empty:
                val = _last_finite_from_series(series)
                if np.isfinite(val):
                    return val

        for col in metrics_obj.columns:
            col_series = metrics_obj[col].astype(str)
            mask = col_series.str.contains(_FIDELITY_PATTERN, na=False)
            if not mask.any():
                continue
            for row_idx in reversed(metrics_obj.index[mask].tolist()):
                for other_col in metrics_obj.columns:
                    if other_col == col:
                        continue
                    cell_val = metrics_obj.loc[row_idx, other_col]
                    if isinstance(cell_val, pd.Series):
                        val = _last_finite_from_series(cell_val)
                    else:
                        val = _to_finite_float(cell_val)
                    if np.isfinite(val):
                        return val
        return float("nan")

    for attr_name in _FIDELITY_ATTRS:
        if hasattr(metrics_obj, attr_name):
            val = _to_finite_float(getattr(metrics_obj, attr_name))
            if np.isfinite(val):
                return val

    return float("nan")


def _resolve_graphs_for_fidelity(
    results_list: Sequence[GraphXWhyResult],
    graphs_arg: Any,  # noqa: ANN401
) -> list[nx.Graph | None]:
    """Normalize input graphs to align one-to-one with ``results_list``.

    Args:
        results_list: Non-empty sequence of baseline explanation results.
        graphs_arg: Optional graph or sequence of graphs supplied by caller.

    Returns:
        list[nx.Graph | None]: Normalized NetworkX graphs matching ``results_list``.

    Raises:
        ValueError: If ``graphs_arg`` is a sequence whose length mismatches
            ``results_list``.

    """
    expected_len = len(results_list)
    if graphs_arg is None:
        raw_graphs: list[Any] = [None] * expected_len
    elif isinstance(graphs_arg, Sequence) and not isinstance(graphs_arg, (str, bytes)):
        if len(graphs_arg) != expected_len:
            raise ValueError(
                f"'graphs' length ({len(graphs_arg)}) must match 'result' "
                f"length ({expected_len})."
            )
        raw_graphs = list(graphs_arg)
    else:
        raw_graphs = [graphs_arg] * expected_len

    return [
        _normalize_to_nx_graph(
            raw_graphs[idx] if raw_graphs[idx] is not None else res.graph
        )
        for idx, res in enumerate(results_list)
    ]


def _collect_modality_fidelities(
    results_list: Sequence[GraphXWhyResult],
    nx_graphs: Sequence[nx.Graph | None],
    *,
    modality: Literal["node", "edge"],
) -> list[float]:
    """Collect finite per-graph fidelity scores for ``'node'`` or ``'edge'``.

    Args:
        results_list: Sequence of baseline explanation results.
        nx_graphs: Normalized NetworkX graphs aligned with ``results_list``.
        modality: Target attribution modality (``"node"`` or ``"edge"``).

    Returns:
        list[float]: Finite fidelity scores collected across eligible graphs.

    Raises:
        ValueError: If ``modality`` is not ``"node"`` or ``"edge"``.

    """
    if modality not in ("node", "edge"):
        raise ValueError(f"Invalid modality '{modality}'. Expected 'node' or 'edge'.")

    scores: list[float] = []
    for idx, res in enumerate(results_list):
        graph = nx_graphs[idx] if idx < len(nx_graphs) else None
        explain_mode = str(getattr(res, "explain_type", "both"))

        if modality == "node":
            if explain_mode == "edge":
                continue
            if graph is not None and graph.number_of_nodes() <= 0:
                logger.debug("Skipping node fidelity at graph %d: no nodes.", idx)
                continue
            target_res: Any = res
        else:
            if explain_mode == "node":
                continue
            if graph is not None and graph.number_of_edges() <= 0:
                logger.debug("Skipping edge fidelity at graph %d: no edges.", idx)
                continue
            target_res = getattr(res, "edge_result", None)
            if target_res is None:
                logger.debug(
                    "Skipping edge fidelity at graph %d: edge_result is None.", idx
                )
                continue

        score = _extract_r2_from_metrics_container(getattr(target_res, "metrics", None))
        if np.isfinite(score):
            scores.append(score)
        else:
            logger.debug(
                "Skipping %s fidelity at graph %d: missing or non-finite R2.",
                modality,
                idx,
            )

    return scores


def _build_fidelity_rows(
    node_fidelities: Sequence[float],
    edge_fidelities: Sequence[float],
) -> list[dict[str, Any]]:
    """Build per-modality and pooled average rows for fidelity summary.

    Args:
        node_fidelities: Finite per-graph node fidelity scores.
        edge_fidelities: Finite per-graph edge fidelity scores.

    Returns:
        list[dict[str, Any]]: Summary row dictionaries conforming to
            ``FIDELITY_REPORT_COLUMNS``.

    Raises:
        None: Empty inputs return an empty list.

    """
    rows: list[dict[str, Any]] = []
    if node_fidelities:
        node_arr = np.asarray(node_fidelities, dtype=np.float64)
        rows.append(
            {
                "Metric": "Node Fidelity",
                "Score": float(np.mean(node_arr)),
                "Std": float(np.std(node_arr)),
                "Graphs Evaluated": int(node_arr.size),
            }
        )
    if edge_fidelities:
        edge_arr = np.asarray(edge_fidelities, dtype=np.float64)
        rows.append(
            {
                "Metric": "Edge Fidelity",
                "Score": float(np.mean(edge_arr)),
                "Std": float(np.std(edge_arr)),
                "Graphs Evaluated": int(edge_arr.size),
            }
        )
    if node_fidelities and edge_fidelities:
        combined = np.concatenate(
            [
                np.asarray(node_fidelities, dtype=np.float64),
                np.asarray(edge_fidelities, dtype=np.float64),
            ]
        )
        rows.append(
            {
                "Metric": "Average Fidelity",
                "Score": float(np.mean(combined)),
                "Std": float(np.std(combined)),
                "Graphs Evaluated": int(combined.size),
            }
        )
    return rows


def _export_per_graph_fidelity_reports(
    results_list: Sequence[GraphXWhyResult],
    output_dir: Path,
    file_prefix: str,
    *,
    num_perturbations: int = 0,
    num_top_features: int = 10,
    distance_label: str = "wasserstein",
) -> None:
    """Export per-graph node and edge fidelity CSV reports in detailed format."""
    output_dir.mkdir(parents=True, exist_ok=True)

    metric_keys = (
        "weighted_mse",
        "weighted_mae",
        "weighted_r2",
        "weighted_adj_r2",
        "mean_loss",
        "mean_l1_loss",
        "mean_l2_loss",
        "weighted_l1_norm",
        "weighted_l2_norm",
    )

    for idx, res in enumerate(results_list):
        for modality, res_obj in (
            ("node", res),
            ("edge", getattr(res, "edge_result", None)),
        ):
            if res_obj is None:
                continue

            raw_data = getattr(res_obj, "raw_data", None) or {}
            surrogate_raw = (
                raw_data.get("surrogate_method") if isinstance(raw_data, dict) else None
            )
            surrogate_type = (
                surrogate_raw.value  # type: ignore[union-attr]
                if hasattr(surrogate_raw, "value")
                else (str(surrogate_raw) if surrogate_raw is not None else "unknown")
            )

            rows: list[dict[str, str]] = [
                {
                    "Category": "Configuration",
                    "Parameter / Metric": "explain_type",
                    "Value": modality,
                },
                {
                    "Category": "Configuration",
                    "Parameter / Metric": "num_perturbations",
                    "Value": str(num_perturbations),
                },
                {
                    "Category": "Configuration",
                    "Parameter / Metric": "num_top_features",
                    "Value": str(num_top_features),
                },
                {
                    "Category": "Configuration",
                    "Parameter / Metric": "distance_type",
                    "Value": distance_label,
                },
                {
                    "Category": "Configuration",
                    "Parameter / Metric": "surrogate_type",
                    "Value": surrogate_type,
                },
            ]

            metrics_obj = getattr(res_obj, "metrics", None)
            if dataclasses.is_dataclass(metrics_obj) and not isinstance(
                metrics_obj, type
            ):
                metric_items = dataclasses.asdict(metrics_obj).items()
            elif isinstance(metrics_obj, dict):
                metric_items = metrics_obj.items()
            else:
                metric_items = [  # type: ignore[assignment]
                    (k, getattr(metrics_obj, k))
                    for k in metric_keys
                    if metrics_obj is not None and hasattr(metrics_obj, k)
                ]

            for key, val in metric_items:
                if isinstance(val, bool):
                    formatted = str(val)
                elif isinstance(val, (int, float, np.number)):
                    num_val = float(val)
                    formatted = f"{num_val:.6f}" if np.isfinite(num_val) else "nan"
                else:
                    formatted = str(val)

                rows.append(
                    {
                        "Category": "Fidelity Metric",
                        "Parameter / Metric": str(key),
                        "Value": formatted,
                    }
                )

            out_path = (
                output_dir
                / f"{file_prefix}_graph_{idx:02d}_{modality}_fidelity_report.csv"
            )
            pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8")


def attribution_fidelity(
    result: GraphXWhyResult | Sequence[GraphXWhyResult],
    show_plot: bool = False,
    *args: Any,  # noqa: ANN401
    **kwargs: Any,  # noqa: ANN401
) -> pd.DataFrame:
    """Summarize surrogate attribution fidelity across explanation results.

    Args:
        result: A ``GraphXWhyResult`` or non-empty sequence of results.
        show_plot: Whether to display the fidelity summary plot interactively.
        *args: Ignored positional extras for signature compatibility.
        **kwargs: Optional overrides including ``explainer``, ``graphs``,
            ``config``, ``seed`` / ``random_seed``, ``dataset_name``,
            ``model_type``, ``num_perturbations``, ``run_dir``, and
            ``save_path``.

    Returns:
        pd.DataFrame: Summary DataFrame with ``Metric``, ``Score``, ``Std``,
        and ``Graphs Evaluated``.

    Raises:
        ValueError: If ``result`` is empty, ``graphs`` length mismatches, or no
            valid fidelity scores are found.

    """
    del args
    results_list = (
        list(result)
        if isinstance(result, Sequence) and not isinstance(result, (str, bytes))
        else [result]
    )
    if not results_list:
        raise ValueError("'result' must contain at least one GraphXWhyResult.")

    explainer_obj = kwargs.get("explainer")
    config_obj = kwargs.get("config")
    effective_cfg = (
        config_obj if config_obj is not None else getattr(explainer_obj, "config", None)
    )

    seed_from_config = (
        getattr(effective_cfg, "seed", getattr(effective_cfg, "random_seed", None))
        if effective_cfg is not None
        else None
    )
    base_seed = int(
        kwargs.get(
            "seed",
            kwargs.get(
                "random_seed",
                seed_from_config if seed_from_config is not None else 42,
            ),
        )
    )
    set_random_seed(base_seed)

    nx_graphs = _resolve_graphs_for_fidelity(results_list, kwargs.get("graphs"))

    node_fidelities = _collect_modality_fidelities(
        results_list, nx_graphs, modality="node"
    )
    edge_fidelities = _collect_modality_fidelities(
        results_list, nx_graphs, modality="edge"
    )

    rows = _build_fidelity_rows(node_fidelities, edge_fidelities)
    if not rows:
        raise ValueError(
            "No valid fidelity scores found in GraphXWhyResult objects. "
            "Ensure 'calculate_fidelity=True' was used during explain()."
        )

    save_path_raw = kwargs.get("save_path")
    target_dir = _resolve_target_dir(
        effective_cfg=effective_cfg,
        run_dir_raw=kwargs.get("run_dir"),
        save_path_raw=save_path_raw,
    )

    dataset_name = _resolve_label_part(
        kwargs.get("dataset_name", getattr(effective_cfg, "dataset_name", None)),
        "graph",
    )
    model_type = _resolve_label_part(
        kwargs.get(
            "model_type",
            getattr(
                effective_cfg,
                "graph_model_type",
                getattr(effective_cfg, "model_type", None),
            ),
        ),
        "model",
    )
    num_perturb = int(
        kwargs.get(
            "num_perturbations",
            getattr(effective_cfg, "num_perturbations", 0),
        )
    )

    _validate_plot_values(
        [*node_fidelities, *edge_fidelities],
        metric_name="attribution fidelity",
        min_finite=1,
    )

    plot_attribution_fidelity(
        node_fidelity_scores=node_fidelities,
        edge_fidelity_scores=edge_fidelities,
        file_prefix=f"{dataset_name}_{model_type}",
        run_dir=target_dir,
        num_perturb=num_perturb,
        show_plot=bool(show_plot),
    )

    df_out = pd.DataFrame(rows, columns=FIDELITY_REPORT_COLUMNS)
    if save_path_raw is not None:
        out_path = Path(save_path_raw)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(out_path, index=False, encoding="utf-8")

    export_per_graph = bool(kwargs.get("export_per_graph_fidelity", True))
    if export_per_graph:
        per_graph_raw = kwargs.get("per_graph_fidelity_dir")
        per_graph_dir = (
            Path(per_graph_raw)
            if per_graph_raw is not None
            else target_dir / "fidelity_per_graph"
        )
        raw_distance = kwargs.get(
            "distance_type",
            getattr(effective_cfg, "distance_type", "wasserstein"),
        )
        distance_label = (
            raw_distance.value.lower()
            if hasattr(raw_distance, "value")
            else str(raw_distance).lower()
        )
        _export_per_graph_fidelity_reports(
            results_list=results_list,
            output_dir=per_graph_dir,
            file_prefix=f"{dataset_name}_{model_type}",
            num_perturbations=num_perturb,
            num_top_features=int(
                kwargs.get(
                    "num_top_features",
                    getattr(effective_cfg, "num_top_features", 10),
                )
            ),
            distance_label=distance_label,
        )

    return df_out


def _safe_finite_mean(values: np.ndarray) -> float:
    """Compute mean over finite entries, returning ``0.0`` when none exist."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    finite_vals = arr[np.isfinite(arr)]
    return float(np.mean(finite_vals)) if finite_vals.size > 0 else 0.0


def _perturb_nx_graph_features(
    graph: nx.Graph,
    sigma: float,
    rng: np.random.Generator,
) -> nx.Graph:
    """Return a copy of ``graph`` with Gaussian noise ``sigma`` on features."""
    perturbed = copy.deepcopy(graph)
    if sigma <= 1e-12:
        return perturbed

    for _, attr_dict in perturbed.nodes(data=True):
        if "features" in attr_dict and attr_dict["features"] is not None:
            feat_arr = np.asarray(attr_dict["features"], dtype=np.float32)
            noise = rng.normal(0.0, sigma, size=feat_arr.shape).astype(np.float32)  # type: ignore[attr-defined]
            attr_dict["features"] = feat_arr + noise

    edge_entries = (
        list(perturbed.edges(keys=True, data=True))
        if _is_multigraph(perturbed)
        else list(perturbed.edges(data=True))
    )
    for edge_entry in edge_entries:
        attr_dict = edge_entry[-1]
        if "features" in attr_dict and attr_dict["features"] is not None:
            feat_arr = np.asarray(attr_dict["features"], dtype=np.float32)
            noise = rng.normal(0.0, sigma * 0.5, size=feat_arr.shape).astype(np.float32)  # type: ignore[attr-defined]
            attr_dict["features"] = feat_arr + noise

    return perturbed


def _predict_nx_graphs(
    model: Any,  # noqa: ANN401
    graphs: Sequence[nx.Graph],
    config: Any | None = None,  # noqa: ANN401
) -> np.ndarray:
    """Invoke model inference over ``nx.Graph`` inputs via ``BaseGraphModelAdapter``."""
    graph_list = [g for g in graphs if isinstance(g, nx.Graph)]
    if not graph_list:
        return np.empty(0, dtype=np.float64)

    adapter = _resolve_model_adapter(model=model, config=config)
    preds = adapter.predict(graph_list)
    return np.asarray(preds, dtype=np.float64)


def _has_valid_modality_gt(
    results_list: Sequence[GraphXWhyResult],
    nx_graphs: Sequence[nx.Graph | None],
    per_graph_gt: Sequence[Any],
    *,
    modality: Literal["node", "edge"],
) -> bool:
    """Return True if at least one graph has valid non-trivial GT for ``modality``."""
    attr_key = "nodes" if modality == "node" else "edges"
    for idx, res in enumerate(results_list):
        gt_item = per_graph_gt[idx] if idx < len(per_graph_gt) else None
        if gt_item is None:
            continue

        graph = nx_graphs[idx] if idx < len(nx_graphs) else None
        explain_mode = str(getattr(res, "explain_type", "node"))

        if modality == "node":
            if explain_mode == "edge":
                continue
            target_res = res
            expected_len = (
                graph.number_of_nodes()
                if graph is not None
                else np.asarray(getattr(target_res, "coefficients", [])).size
            )
        else:
            target_res = (
                res.edge_result  # type: ignore[assignment]
                if getattr(res, "edge_result", None) is not None
                else (res if explain_mode == "edge" else None)
            )
            if target_res is None:
                continue
            expected_len = (
                graph.number_of_edges()
                if graph is not None
                else np.asarray(getattr(target_res, "coefficients", [])).size
            )

        if expected_len <= 1:
            continue

        if _extract_gt_fragments(gt_item, attr_key, expected_len):
            return True

    return False


def _normalize_labels_1d(
    y_true: Any,  # noqa: ANN401
    expected_len: int,
) -> np.ndarray:
    """Normalize 1-D or one-hot 2-D class labels into a 1-D integer array.

    Args:
        y_true: Ground-truth labels as a 1-D sequence or 2-D one-hot matrix.
        expected_len: Expected number of label entries; when positive, a
            length mismatch raises ``ValueError``.

    Returns:
        np.ndarray: 1-D integer label array of length ``expected_len``.

    Raises:
        ValueError: If ``expected_len`` is positive and ``y_true`` length does
            not match it.

    """
    y_raw = np.asarray(y_true)
    if y_raw.ndim == 2 and y_raw.shape[1] > 1:
        row_sums = np.sum(y_raw > 0, axis=1)
        flat = (
            np.argmax(y_raw, axis=1).astype(int).ravel()
            if np.all(row_sums == 1)
            else y_raw.ravel().astype(int)
        )
    else:
        flat = y_raw.ravel().astype(int)

    if expected_len > 0 and flat.size != expected_len:
        raise ValueError(
            f"'y_true' length ({flat.size}) must match expected length "
            f"({expected_len})."
        )
    return flat


def _compute_batch_auroc(
    y_true_sub: np.ndarray,
    y_pred_sub: np.ndarray,
) -> float:
    """Compute predictive AUROC for a binary or multiclass graph batch."""
    y_true_flat = np.asarray(y_true_sub).ravel().astype(int)
    unique_classes = np.unique(y_true_flat)
    if unique_classes.size < 2 or y_pred_sub.size == 0:
        return float("nan")

    if y_pred_sub.ndim == 2 and y_pred_sub.shape[1] > 1:
        row_sums = np.sum(y_pred_sub, axis=1)
        probs = (
            np.asarray(y_pred_sub, dtype=np.float64)
            if np.allclose(row_sums, 1.0, atol=1e-3)
            else softmax(np.asarray(y_pred_sub, dtype=np.float64), axis=1)
        )
        num_cols = probs.shape[1]
        if unique_classes.size == 2 and num_cols == 2:
            pos_cls = int(unique_classes[-1])
            binary_target = (y_true_flat == pos_cls).astype(int)
            with contextlib.suppress(ValueError):
                return float(roc_auc_score(binary_target, probs[:, pos_cls]))
            return float("nan")

        if int(np.max(unique_classes)) < num_cols:
            with contextlib.suppress(ValueError):
                return float(
                    roc_auc_score(
                        y_true_flat,
                        probs,
                        multi_class="ovr",
                        labels=unique_classes,
                    )
                )
        return float("nan")

    probs_1d = np.asarray(y_pred_sub, dtype=np.float64).ravel()
    if probs_1d.shape[0] != y_true_flat.shape[0]:
        return float("nan")
    if float(np.min(probs_1d)) < 0.0 or float(np.max(probs_1d)) > 1.0:
        probs_1d = expit(probs_1d)
    with contextlib.suppress(ValueError):
        return float(roc_auc_score(y_true_flat, probs_1d))
    return float("nan")


def _pick_sweep_anchor_index(
    results_list: Sequence[GraphXWhyResult],
    nx_graphs: Sequence[nx.Graph | None],
    per_graph_gt_nodes: Sequence[Any],
    per_graph_gt_edges: Sequence[Any],
) -> int:
    """Select the first valid graph index containing a node or edge motif.

    Args:
        results_list: Sequence of baseline explanation results.
        nx_graphs: Normalized NetworkX graphs aligned with ``results_list``.
        per_graph_gt_nodes: Per-graph node ground-truth motif annotations.
        per_graph_gt_edges: Per-graph edge ground-truth motif annotations.

    Returns:
        int: Index of the first graph with a valid node or edge motif, or ``0``
            if no motif is detected.

    Raises:
        None: Falls back to index ``0`` when no motif matches.

    """
    for idx, (_, graph) in enumerate(zip(results_list, nx_graphs, strict=False)):
        if graph is None:
            continue
        gt_node = per_graph_gt_nodes[idx] if idx < len(per_graph_gt_nodes) else None
        gt_edge = per_graph_gt_edges[idx] if idx < len(per_graph_gt_edges) else None
        has_nodes = gt_node is not None and bool(
            _extract_gt_fragments(gt_node, "nodes", graph.number_of_nodes())
        )
        has_edges = gt_edge is not None and bool(
            _extract_gt_fragments(gt_edge, "edges", graph.number_of_edges())
        )
        if has_nodes or has_edges:
            return idx
    return 0


def _align_sweep_labels(
    y_true: Any,  # noqa: ANN401
    expected_len: int,
    sample_indices: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray:
    """Align ``y_true`` to ``expected_len`` for full-dataset or subset sweeps."""
    flat = _normalize_labels_1d(y_true, expected_len=0)
    if flat.size == expected_len:
        return flat

    if sample_indices is not None:
        idx_arr = np.asarray(sample_indices, dtype=int).ravel()
        if (
            idx_arr.size == expected_len
            and idx_arr.size > 0
            and int(np.min(idx_arr)) >= 0
            and int(np.max(idx_arr)) < flat.size
        ):
            return flat[idx_arr]  # type: ignore[no-any-return]

    raise ValueError(
        f"'y_true' length ({flat.size}) must match expected length "
        f"({expected_len}), or valid 'sample_indices' must be provided."
    )


def _validate_sample_indices(
    sample_indices: Sequence[int] | np.ndarray,
    expected_len: int,
    pool_len: int,
) -> np.ndarray:
    """Validate subset sample indices for bounds, length, and uniqueness.

    Args:
        sample_indices: Sequence or NumPy array of indices into ``y_true``.
        expected_len: Required number of selected subset samples.
        pool_len: Total number of available samples in the full split.

    Returns:
        np.ndarray: 1-D integer array of validated sample indices.

    Raises:
        ValueError: If indices are non-integer/boolean, empty, mismatched in
            length, out of bounds, or contain duplicates.

    """
    raw_arr = np.asarray(sample_indices)
    if raw_arr.dtype == bool or not np.issubdtype(raw_arr.dtype, np.integer):
        raise ValueError("'sample_indices' must contain integer indices.")

    idx_arr = raw_arr.astype(np.int64, copy=False).ravel()
    if idx_arr.size != expected_len or idx_arr.size == 0:
        raise ValueError(
            f"'sample_indices' length ({idx_arr.size}) must match expected "
            f"subset length ({expected_len}) and be non-empty."
        )
    if int(np.min(idx_arr)) < 0 or int(np.max(idx_arr)) >= pool_len:
        raise ValueError(
            f"'sample_indices' out of bounds for label pool of length {pool_len}."
        )
    if np.unique(idx_arr).size != idx_arr.size:
        raise ValueError("'sample_indices' must not contain duplicate indices.")
    return idx_arr


def _resolve_sweep_eval_labels_and_graphs(
    y_true: Any,  # noqa: ANN401
    valid_graphs: Sequence[nx.Graph],
    sample_indices: Sequence[int] | np.ndarray | None,
    all_graphs: Sequence[nx.Graph] | None,
    *,
    allow_full_split_fallback: bool = True,
) -> tuple[np.ndarray | None, Sequence[nx.Graph], str]:
    """Resolve labels, evaluation graphs, and source label for batch AUROC.

    Args:
        y_true: Ground-truth labels as a 1-D sequence or one-hot 2-D array.
        valid_graphs: Non-``None`` NetworkX graphs from the evaluated subset.
        sample_indices: Optional subset indices for slicing full-split labels.
        all_graphs: Optional full-split graphs used for class-diversity fallback.
        allow_full_split_fallback: Whether falling back to ``all_graphs`` is
            permitted when the subset has fewer than two classes.

    Returns:
        tuple[np.ndarray | None, Sequence[nx.Graph], str]: ``(eval_labels,
        eval_graphs, source_tag)`` where ``source_tag`` is one of ``"none"``,
        ``"subset"``, ``"all_graphs_fallback"``, or ``"subset_single_class"``.

    Raises:
        ValueError: If ``sample_indices`` is invalid, or if ``y_true`` cannot
            be aligned with ``valid_graphs``.

    """
    if y_true is None or not valid_graphs:
        logger.warning(
            "Faithfulness sweep has no labels or valid graphs; batch AUROC "
            "values will be NaN."
        )
        return None, valid_graphs, "none"

    y_raw = np.asarray(y_true)
    if y_raw.ndim == 2 and y_raw.shape[1] > 1:
        row_sums = np.sum(y_raw > 0, axis=1)
        if not np.all(row_sums == 1):
            y_subset = _align_sweep_labels(
                y_true=y_true,
                expected_len=len(valid_graphs),
                sample_indices=None,
            )
        else:
            y_subset = _align_sweep_labels(
                y_true=y_true,
                expected_len=len(valid_graphs),
                sample_indices=sample_indices,
            )
    else:
        y_full_check = _normalize_labels_1d(y_true, expected_len=0)
        if sample_indices is not None and y_full_check.size != len(valid_graphs):
            idx_arr = _validate_sample_indices(
                sample_indices=sample_indices,
                expected_len=len(valid_graphs),
                pool_len=y_full_check.size,
            )
            y_subset = y_full_check[idx_arr]
        else:
            y_subset = _align_sweep_labels(
                y_true=y_true,
                expected_len=len(valid_graphs),
                sample_indices=sample_indices,
            )

    if np.unique(y_subset).size >= 2:
        return y_subset, valid_graphs, "subset"

    y_full = _normalize_labels_1d(y_true, expected_len=0)
    all_graphs_len = len(all_graphs) if all_graphs is not None else 0
    has_aligned_all_graphs = all_graphs is not None and all_graphs_len == y_full.size

    if (
        allow_full_split_fallback
        and has_aligned_all_graphs
        and np.unique(y_full).size >= 2
    ):
        logger.warning(
            "Faithfulness fallback active: subset labels have <2 classes, so "
            "model AUROC is computed on all_graphs (%d samples) while "
            "explainer AUROC stays on anchor_graph. Expect potential domain-"
            "mismatch bias or negative correlations.",
            all_graphs_len,
        )
        return y_full, all_graphs, "all_graphs_fallback"  # type: ignore[return-value]

    logger.warning(
        "Faithfulness sweep labels are single-class (allow_fallback=%s, "
        "all_graphs_available=%s, all_graphs_len=%d, y_full_len=%d); "
        "batch AUROC values will be NaN.",
        allow_full_split_fallback,
        all_graphs is not None,
        all_graphs_len,
        y_full.size,
    )
    return y_subset, valid_graphs, "subset_single_class"


def _resolve_noise_schedule(
    count: int,
    noise_max: float,
    noise_levels: Sequence[float] | None,
) -> np.ndarray:
    """Validate and build the non-negative Gaussian noise schedule."""
    if noise_levels is not None:
        schedule = np.asarray(noise_levels, dtype=np.float64).ravel()
        if schedule.size != count:
            raise ValueError(
                f"'noise_levels' length ({schedule.size}) must match 'result' "
                f"length ({count})."
            )
        if not np.all(np.isfinite(schedule)) or float(np.min(schedule)) < 0.0:
            raise ValueError("'noise_levels' must contain finite non-negative values.")
        return schedule

    safe_max = max(0.0, float(noise_max))
    if not np.isfinite(safe_max):
        raise ValueError("'noise_max' must be finite.")
    return np.linspace(0.0, safe_max, count, dtype=np.float64)


def _build_faithfulness_sweep(
    explainer: Any,  # noqa: ANN401
    model: Any,  # noqa: ANN401
    results_list: Sequence[GraphXWhyResult],
    nx_graphs: Sequence[nx.Graph | None],
    per_graph_gt_nodes: Sequence[Any],
    per_graph_gt_edges: Sequence[Any],
    y_true: Any,  # noqa: ANN401
    base_seed: int,
    config: Any | None,  # noqa: ANN401
    *,
    num_perturbations: int,
    noise_max: float = 0.80,
    noise_levels: Sequence[float] | None = None,
    sample_indices: Sequence[int] | np.ndarray | None = None,
    all_graphs: Sequence[nx.Graph] | None = None,
    allow_full_split_fallback: bool = True,
) -> _FaithfulnessSweepOutput:
    """Generate a deterministic competence-varying faithfulness sweep.

    Args:
        explainer: Explainer object exposing ``explain(...)``.
        model: Model or adapter used for batch probability/logit inference.
        results_list: Baseline explanation results defining sweep length.
        nx_graphs: Normalized graphs aligned with ``results_list``.
        per_graph_gt_nodes: Per-graph node ground-truth annotations.
        per_graph_gt_edges: Per-graph edge ground-truth annotations.
        y_true: Ground-truth class labels for batch AUROC evaluation.
        base_seed: Base random seed for deterministic perturbation schedules.
        config: Optional runtime configuration passed to model inference.
        num_perturbations: Perturbation budget passed to ``explainer.explain``.
        noise_max: Upper bound when ``noise_levels`` is not provided.
        noise_levels: Optional explicit sequence of non-negative noise levels.
        sample_indices: Optional subset indices for slicing ``y_true``.
        all_graphs: Optional full-split graphs for class-diversity fallback.
        allow_full_split_fallback: Controls whether ``all_graphs`` fallback is
            allowed when the subset is single-class.

    Returns:
        _FaithfulnessSweepOutput: Structured sweep outputs including aligned
        results, ground-truth masks, perturbed graphs, model AUROCs, label
        source tag, and fallback indicator.

    Raises:
        ValueError: If no valid anchor graph exists or ``noise_levels`` is
            invalid.

    """
    count = len(results_list)
    anchor_idx = _pick_sweep_anchor_index(
        results_list,
        nx_graphs,
        per_graph_gt_nodes,
        per_graph_gt_edges,
    )
    anchor_graph = nx_graphs[anchor_idx] if anchor_idx < len(nx_graphs) else None
    if anchor_graph is None:
        raise ValueError(
            "Cannot build faithfulness sweep without a valid anchor graph."
        )

    anchor_gt_node = (
        per_graph_gt_nodes[anchor_idx] if anchor_idx < len(per_graph_gt_nodes) else None
    )
    anchor_gt_edge = (
        per_graph_gt_edges[anchor_idx] if anchor_idx < len(per_graph_gt_edges) else None
    )
    schedule = _resolve_noise_schedule(count, noise_max, noise_levels)

    valid_graphs = [g for g in nx_graphs if g is not None]
    eval_y, eval_graphs, label_source = _resolve_sweep_eval_labels_and_graphs(
        y_true=y_true,
        valid_graphs=valid_graphs,
        sample_indices=sample_indices,
        all_graphs=all_graphs,
        allow_full_split_fallback=allow_full_split_fallback,
    )
    has_valid_eval_labels = (
        eval_y is not None
        and len(eval_y) == len(eval_graphs)
        and np.unique(eval_y).size >= 2
    )
    fallback_used = label_source == "all_graphs_fallback"

    sweep_results: list[GraphXWhyResult] = []
    sweep_gt_nodes: list[Any] = []
    sweep_gt_edges: list[Any] = []
    sweep_graphs: list[nx.Graph | None] = []
    sweep_model_aucs: list[float] = []

    for step_idx, sigma in enumerate(schedule):
        anchor_rng = np.random.default_rng(seed=base_seed + step_idx * 2)
        eval_rng = np.random.default_rng(seed=base_seed + step_idx * 2 + 1)
        noisy_anchor = _perturb_nx_graph_features(
            anchor_graph, sigma=float(sigma), rng=anchor_rng
        )

        if has_valid_eval_labels and eval_y is not None:
            eval_batch = [
                _perturb_nx_graph_features(g, sigma=float(sigma), rng=eval_rng)
                for g in eval_graphs
            ]
            preds = _predict_nx_graphs(model, eval_batch, config=config)
            m_auc = _compute_batch_auroc(eval_y, preds)
        else:
            m_auc = float("nan")

        res = explainer.explain(
            instance=noisy_anchor,
            model=model,
            explain_mode="both",
            num_perturbations=num_perturbations,
            calculate_fidelity=False,
        )

        sweep_results.append(res)
        sweep_gt_nodes.append(anchor_gt_node)
        sweep_gt_edges.append(anchor_gt_edge)
        sweep_graphs.append(noisy_anchor)
        sweep_model_aucs.append(m_auc)

    model_auc_arr = np.asarray(sweep_model_aucs, dtype=np.float64)
    finite_mask = np.isfinite(model_auc_arr)
    auc_std = float(np.std(model_auc_arr[finite_mask])) if np.any(finite_mask) else 0.0
    logger.info(
        "Sweep complete (source=%s, n_steps=%d, finite_aucs=%d, model_auc_std=%.4f).",
        label_source,
        count,
        int(np.sum(finite_mask)),
        auc_std,
    )
    return _FaithfulnessSweepOutput(
        results=sweep_results,
        gt_nodes=sweep_gt_nodes,
        gt_edges=sweep_gt_edges,
        graphs=sweep_graphs,
        model_aucs=model_auc_arr,
        label_source=label_source,
        fallback_used=fallback_used,
    )


def _compute_paired_correlation(
    model_aucs: np.ndarray,
    explainer_aucs: np.ndarray,
    method: CorrelationMethod = "kendall",
) -> tuple[float, int]:
    """Compute correlation over finite paired values and return ``(score, n_pairs)``."""
    m_arr = np.asarray(model_aucs, dtype=np.float64).ravel()
    e_arr = np.asarray(explainer_aucs, dtype=np.float64).ravel()
    min_len = min(m_arr.size, e_arr.size)
    if min_len < 2:
        return 0.0, int(min_len)

    pair_mask = np.isfinite(m_arr[:min_len]) & np.isfinite(e_arr[:min_len])
    m_valid = m_arr[:min_len][pair_mask]
    e_valid = e_arr[:min_len][pair_mask]

    if m_valid.size < 2:
        return 0.0, int(m_valid.size)

    return _compute_vector_correlation(m_valid, e_valid, method=method), int(
        m_valid.size
    )


def _per_graph_explainer_aurocs(
    results_list: Sequence[GraphXWhyResult],
    nx_graphs: Sequence[nx.Graph | None],
    per_graph_gt: Sequence[Any],
    *,
    modality: Literal["node", "edge"],
) -> np.ndarray:
    """Compute per-graph ``ATT AUROC`` for ``'node'`` or ``'edge'`` when GT exists."""
    attr_key = "nodes" if modality == "node" else "edges"
    aurocs = np.full(len(results_list), np.nan, dtype=np.float64)

    for idx, res in enumerate(results_list):
        gt_item = per_graph_gt[idx] if idx < len(per_graph_gt) else None
        if gt_item is None:
            continue

        target_res = _select_modality_result(res, modality)
        if target_res is None:
            continue

        graph = nx_graphs[idx] if idx < len(nx_graphs) else None
        pred_scores = np.abs(
            np.asarray(getattr(target_res, "coefficients", []), dtype=float).ravel()
        )
        if pred_scores.size == 0:
            continue

        expected_len = (
            (graph.number_of_nodes() if modality == "node" else graph.number_of_edges())
            if graph is not None
            else pred_scores.size
        )
        if expected_len <= 1:
            continue

        gt_fragments = _extract_gt_fragments(gt_item, attr_key, expected_len)
        if not gt_fragments:
            continue

        aligned_scores = (
            pred_scores
            if pred_scores.size == expected_len
            else reduce_attribution(pred_scores, expected_len)
        )
        if aligned_scores.size != expected_len:
            continue

        auroc_val, _, _, _, _ = _compute_best_fragment_metrics(
            gt_fragments, aligned_scores
        )
        aurocs[idx] = auroc_val

    return aurocs


def _merge_baseline_vectors(
    df_vectors: pd.DataFrame,
    baseline_vectors: Mapping[str, Sequence[float] | np.ndarray] | pd.DataFrame | None,
    *,
    compare_baselines: bool,
) -> pd.DataFrame:
    """Merge optional baseline AUROC vectors into ``df_vectors``.

    Args:
        df_vectors: Base DataFrame containing ``AUC`` and Graph-SMILE columns.
        baseline_vectors: Mapping or DataFrame of baseline ``*_AUC`` vectors.
        compare_baselines: Whether baseline comparison is enabled.

    Returns:
        pd.DataFrame: Original DataFrame when disabled, or a copy with aligned
        baseline columns appended.

    Raises:
        ValueError: If ``baseline_vectors`` has an unsupported type when enabled.

    """
    if not compare_baselines or baseline_vectors is None:
        return df_vectors

    if isinstance(baseline_vectors, pd.DataFrame):
        items = [
            (str(col), baseline_vectors[col].to_numpy())
            for col in baseline_vectors.columns
        ]
    elif isinstance(baseline_vectors, Mapping):
        items = [(str(col), vals) for col, vals in baseline_vectors.items()]
    else:
        raise ValueError(
            "'baseline_vectors' must be a Mapping or pd.DataFrame, "
            f"got {type(baseline_vectors).__name__}."
        )

    merged = df_vectors.copy()
    target_len = len(merged)
    reserved = set(merged.columns)

    for raw_name, raw_vals in items:
        col_name = raw_name.strip()
        if not col_name or col_name in reserved:
            continue
        arr = np.asarray(raw_vals, dtype=np.float64).ravel()
        if arr.size == 0:
            continue
        if arr.size < target_len:
            padded = np.full(target_len, np.nan, dtype=np.float64)
            padded[: arr.size] = arr
            aligned = padded
        elif arr.size > target_len:
            logger.warning(
                "Baseline column '%s' length (%d) exceeds sweep length (%d); "
                "truncating.",
                col_name,
                arr.size,
                target_len,
            )
            aligned = arr[:target_len]
        else:
            aligned = arr
        merged[col_name] = aligned

    return merged


def _append_baseline_faithfulness_rows(
    df_vectors: pd.DataFrame,
    model_auc_arr: np.ndarray,
    tracked_columns: Sequence[tuple[str, str]],
    correlation_method: CorrelationMethod,
    summary_rows: list[dict[str, Any]],
) -> None:
    """Compute and append faithfulness summary rows for merged baseline columns.

    Args:
        df_vectors: DataFrame containing ``AUC``, Graph-SMILE, and baseline columns.
        model_auc_arr: 1-D array of model AUROC sweep values.
        tracked_columns: Sequence of ``(label, column_name)`` for Graph-SMILE.
        correlation_method: Correlation method used for faithfulness scoring.
        summary_rows: Mutable list of summary dictionaries updated in place.

    Returns:
        None: Mutates ``summary_rows`` in place.

    Raises:
        None: Columns with fewer than 2 finite paired values are skipped.

    """
    core_cols = {"AUC", *(col for _, col in tracked_columns)}
    for col in df_vectors.columns:
        if col in core_cols:
            continue
        base_auc_arr = df_vectors[col].to_numpy(dtype=np.float64)
        pair_mask = np.isfinite(model_auc_arr) & np.isfinite(base_auc_arr)
        if int(np.sum(pair_mask)) < 2:
            logger.warning(
                "Skipping faithfulness correlation for baseline '%s': fewer than "
                "2 finite paired points with AUC.",
                col,
            )
            continue
        corr_score, valid_pairs = _compute_paired_correlation(
            model_auc_arr, base_auc_arr, method=correlation_method
        )
        label = col.removesuffix("_AUC").replace("_", " ")
        summary_rows.append(
            {
                "Technique": label,
                "Correlation Method": correlation_method,
                "ATT Faithfulness": corr_score,
                "Mean Model AUC": _safe_finite_mean(model_auc_arr[pair_mask]),
                "Mean Explainer AUC": _safe_finite_mean(base_auc_arr[pair_mask]),
                "Samples Evaluated": valid_pairs,
            }
        )


def attribution_faithfulness(
    result: GraphXWhyResult | Sequence[GraphXWhyResult],
    gt_nodes: Any | None = None,  # noqa: ANN401
    gt_edges: Any | None = None,  # noqa: ANN401
    *args: Any,  # noqa: ANN401
    **kwargs: Any,  # noqa: ANN401
) -> pd.DataFrame:
    """Evaluate Attribution Faithfulness between model and attribution AUROC.

    Args:
        result: A ``GraphXWhyResult`` or non-empty sequence of results.
        gt_nodes: Optional ground-truth node mask(s) or per-graph sequence.
        gt_edges: Optional ground-truth edge mask(s) or per-graph sequence.
        *args: Optional positional ``(gt_nodes, gt_edges)`` arguments.
        **kwargs: Optional configuration overrides including ``model_scores``,
            ``model``, ``y_true``, ``explainer``, ``auto_sweep``,
            ``allow_full_split_fallback``, ``noise_max``, ``noise_levels``,
            ``sample_indices``, ``all_graphs``, ``correlation_method``,
            ``graphs``, ``config``, ``seed`` / ``random_seed``, ``run_dir``,
            ``dataset_name``, ``model_type``, ``show_plot``, and ``save_path``.

    Returns:
        pd.DataFrame: Summary DataFrame with ``FAITHFULNESS_REPORT_COLUMNS``.

    Raises:
        ValueError: If inputs are invalid, GT is missing, model AUROC is
            undefined/single-class, or paired samples are insufficient.

    """
    results_list = (
        list(result)
        if isinstance(result, Sequence) and not isinstance(result, (str, bytes))
        else [result]
    )
    if not results_list:
        raise ValueError("'result' must contain at least one GraphXWhyResult.")

    resolved_gt_nodes = (
        gt_nodes
        if gt_nodes is not None
        else (
            args[0] if len(args) > 0 else kwargs.get("gt_nodes", kwargs.get("node_gt"))
        )
    )
    resolved_gt_edges = (
        gt_edges
        if gt_edges is not None
        else (
            args[1] if len(args) > 1 else kwargs.get("gt_edges", kwargs.get("edge_gt"))
        )
    )

    correlation_method = _validate_correlation_method(
        str(kwargs.get("correlation_method", "pearson"))
    )

    explainer_obj = kwargs.get("explainer")
    config_obj = kwargs.get("config")
    effective_cfg = (
        config_obj if config_obj is not None else getattr(explainer_obj, "config", None)
    )
    seed_from_config = (
        getattr(effective_cfg, "seed", getattr(effective_cfg, "random_seed", None))
        if effective_cfg is not None
        else None
    )
    base_seed = int(
        kwargs.get(
            "seed",
            kwargs.get(
                "random_seed",
                seed_from_config if seed_from_config is not None else 42,
            ),
        )
    )
    set_random_seed(base_seed)

    count = len(results_list)
    per_graph_gt_nodes = _align_per_graph_gt(resolved_gt_nodes, count)
    per_graph_gt_edges = _align_per_graph_gt(resolved_gt_edges, count)

    graphs_arg = kwargs.get("graphs")
    if isinstance(graphs_arg, Sequence) and not isinstance(graphs_arg, (str, bytes)):
        if len(graphs_arg) != count:
            raise ValueError(
                f"'graphs' length ({len(graphs_arg)}) must match 'result' "
                f"length ({count})."
            )
        aligned_graphs = list(graphs_arg)
    elif graphs_arg is not None:
        aligned_graphs = [graphs_arg] * count
    else:
        aligned_graphs = [None] * count

    nx_graphs = [
        _normalize_to_nx_graph(
            aligned_graphs[idx] if aligned_graphs[idx] is not None else res.graph
        )
        for idx, res in enumerate(results_list)
    ]

    has_node_gt = resolved_gt_nodes is not None and _has_valid_modality_gt(
        results_list, nx_graphs, per_graph_gt_nodes, modality="node"
    )
    has_edge_gt = (
        resolved_gt_edges is not None
        and resolved_gt_edges is not resolved_gt_nodes
        and _has_valid_modality_gt(
            results_list, nx_graphs, per_graph_gt_edges, modality="edge"
        )
    )

    if not has_node_gt and not has_edge_gt:
        raise ValueError(
            "No valid ground-truth motif masks found for nodes or edges to "
            "compute attribution faithfulness."
        )

    raw_model_scores = kwargs.get("model_scores", kwargs.get("model_aucs"))
    model_obj = kwargs.get("model")
    y_true_obj = kwargs.get("y_true")
    auto_sweep = bool(kwargs.get("auto_sweep", True))
    allow_fallback = bool(kwargs.get("allow_full_split_fallback", True))
    noise_max = float(kwargs.get("noise_max", 0.80))
    num_perturbations = int(
        kwargs.get(
            "num_perturbations",
            getattr(effective_cfg, "num_perturbations", 0),
        )
    )

    sweep_output: _FaithfulnessSweepOutput | None = None
    if raw_model_scores is not None:
        model_auc_arr = np.asarray(raw_model_scores, dtype=np.float64).ravel()
        if model_auc_arr.size != count:
            raise ValueError(
                f"'model_scores' length ({model_auc_arr.size}) must match "
                f"'result' length ({count})."
            )
    elif (
        auto_sweep
        and explainer_obj is not None
        and hasattr(explainer_obj, "explain")
        and model_obj is not None
        and y_true_obj is not None
    ):
        sweep_output = _build_faithfulness_sweep(
            explainer=explainer_obj,
            model=model_obj,
            results_list=results_list,
            nx_graphs=nx_graphs,
            per_graph_gt_nodes=per_graph_gt_nodes,
            per_graph_gt_edges=per_graph_gt_edges,
            y_true=y_true_obj,
            base_seed=base_seed,
            config=effective_cfg,
            num_perturbations=num_perturbations,
            noise_max=noise_max,
            noise_levels=kwargs.get("noise_levels"),
            sample_indices=kwargs.get("sample_indices"),
            all_graphs=kwargs.get("all_graphs"),
            allow_full_split_fallback=allow_fallback,
        )
        results_list = sweep_output.results
        per_graph_gt_nodes = sweep_output.gt_nodes
        per_graph_gt_edges = sweep_output.gt_edges
        nx_graphs = sweep_output.graphs
        model_auc_arr = sweep_output.model_aucs
    else:
        raise ValueError(
            "Provide 'model_scores', or 'model', 'y_true', and 'explainer' "
            "with auto_sweep=True to compute attribution faithfulness."
        )

    finite_model_count = int(np.sum(np.isfinite(model_auc_arr)))
    if finite_model_count < 2:
        raise ValueError(
            "Cannot compute attribution faithfulness: model AUROC has fewer than "
            "2 finite values (likely a single-class subset in y_true). Pass "
            "'all_graphs' with allow_full_split_fallback=True, supply finite "
            "'model_scores', or evaluate on a class-diverse split."
        )

    fallback_used = False
    if sweep_output is not None:
        fallback_used = sweep_output.fallback_used
    elif results_list:
        first_metrics = getattr(results_list[0], "metrics", None)
        if isinstance(first_metrics, dict):
            fallback_used = bool(first_metrics.get("faithfulness_fallback_used", False))

    if fallback_used:
        logger.warning(
            "Reporting ATT Faithfulness computed with all_graphs_fallback; "
            "verify cross-split alignment before publishing."
        )

    vector_dict: dict[str, np.ndarray] = {"AUC": model_auc_arr}
    tracked_columns: list[tuple[str, str]] = []

    if has_node_gt:
        node_aurocs = _per_graph_explainer_aurocs(
            results_list, nx_graphs, per_graph_gt_nodes, modality="node"
        )
        valid_node_pairs = int(
            np.sum(np.isfinite(node_aurocs) & np.isfinite(model_auc_arr))
        )
        if valid_node_pairs >= 2:
            vector_dict["GS_Node_AUC"] = node_aurocs
            tracked_columns.append(("Graph-SMILE (Node)", "GS_Node_AUC"))

    if has_edge_gt:
        edge_aurocs = _per_graph_explainer_aurocs(
            results_list, nx_graphs, per_graph_gt_edges, modality="edge"
        )
        valid_edge_pairs = int(
            np.sum(np.isfinite(edge_aurocs) & np.isfinite(model_auc_arr))
        )
        if valid_edge_pairs >= 2:
            vector_dict["GS_Edge_AUC"] = edge_aurocs
            tracked_columns.append(("Graph-SMILE (Edge)", "GS_Edge_AUC"))

    if not tracked_columns:
        raise ValueError(
            "Insufficient valid paired (model AUC, attribution AUROC) samples "
            "to compute attribution faithfulness."
        )

    df_vectors = pd.DataFrame(vector_dict)
    summary_rows: list[dict[str, Any]] = []
    for label, col_name in tracked_columns:
        expl_auc_arr = df_vectors[col_name].to_numpy(dtype=np.float64)
        corr_score, valid_pairs = _compute_paired_correlation(
            model_auc_arr, expl_auc_arr, method=correlation_method
        )
        pair_mask = np.isfinite(model_auc_arr) & np.isfinite(expl_auc_arr)
        summary_rows.append(
            {
                "Technique": label,
                "Correlation Method": correlation_method,
                "ATT Faithfulness": corr_score,
                "Mean Model AUC": _safe_finite_mean(
                    model_auc_arr[pair_mask] if np.any(pair_mask) else model_auc_arr
                ),
                "Mean Explainer AUC": _safe_finite_mean(
                    expl_auc_arr[pair_mask] if np.any(pair_mask) else expl_auc_arr
                ),
                "Samples Evaluated": valid_pairs,
            }
        )

    run_dir_raw = kwargs.get("run_dir")
    save_path_raw = kwargs.get("save_path")
    if run_dir_raw is not None:
        target_dir = Path(run_dir_raw)
    elif save_path_raw is not None:
        target_dir = Path(save_path_raw).parent
    elif getattr(effective_cfg, "output_dir", None) is not None:
        target_dir = Path(str(effective_cfg.output_dir))  # type: ignore[union-attr]
    else:
        target_dir = Path(".")

    dataset_name = _resolve_label_part(
        kwargs.get("dataset_name", getattr(effective_cfg, "dataset_name", None)),
        "graph",
    )
    model_type = _resolve_label_part(
        kwargs.get(
            "model_type",
            getattr(
                effective_cfg,
                "graph_model_type",
                getattr(effective_cfg, "model_type", None),
            ),
        ),
        "model",
    )

    compare_baselines = bool(kwargs.get("compare_baselines", False))
    baseline_vectors = kwargs.get("baseline_vectors")
    df_vectors = _merge_baseline_vectors(
        df_vectors=df_vectors,
        baseline_vectors=baseline_vectors,
        compare_baselines=compare_baselines,
    )

    if compare_baselines:
        _append_baseline_faithfulness_rows(
            df_vectors=df_vectors,
            model_auc_arr=model_auc_arr,
            tracked_columns=tracked_columns,
            correlation_method=correlation_method,
            summary_rows=summary_rows,
        )

    core_plot_cols = ["AUC", *(col for _, col in tracked_columns)]
    _validate_plot_values(
        df_vectors,
        metric_name="faithfulness comparison",
        columns=core_plot_cols,
        min_finite=2,
    )
    if compare_baselines:
        for col in df_vectors.columns:
            if col not in core_plot_cols:
                _validate_plot_values(
                    df_vectors[col].to_numpy(dtype=np.float64),
                    metric_name=f"faithfulness baseline '{col}'",
                    min_finite=1,
                )

    plot_faithfulness_comparison(
        df_vectors=df_vectors,
        run_dir=target_dir,
        file_prefix=f"{dataset_name}_{model_type}",
        correlation_method=correlation_method,
        show_plot=bool(kwargs.get("show_plot", False)),
    )

    df_out = pd.DataFrame(summary_rows, columns=FAITHFULNESS_REPORT_COLUMNS)
    if save_path_raw is not None:
        out_path = Path(save_path_raw)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(out_path, index=False, encoding="utf-8")

    return df_out
