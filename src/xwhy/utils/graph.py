"""General graph data cloning and target label profiling utilities."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib
import os
import random
from collections.abc import Sequence
from typing import Any

import networkx as nx
import numpy as np

from xwhy.logger import logger


def _try_import_module(module_name: str) -> Any | None:  # noqa: ANN401
    """Safely import an optional module, returning ``None`` if unavailable."""
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def derive_deterministic_seed(base_seed: int, namespace: str) -> int:
    """Derive a stable 32-bit seed from ``base_seed`` and ``namespace``."""
    digest = hashlib.blake2b(
        f"{int(base_seed)}:{namespace}".encode(),
        digest_size=4,
    ).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def set_random_seed(
    seed: int,
    *,
    enable_tf_determinism: bool = True,
) -> np.random.Generator:
    """Set random seeds across Python, NumPy (legacy & Generator), and DL backends.

    Args:
        seed: Integer random seed value.
        enable_tf_determinism: If ``True``, attempt to enable TensorFlow op
            determinism when supported by the installed runtime.

    Returns:
        np.random.Generator: Seeded NumPy random generator instance.

    """
    seed_int = int(seed) % (2**32)
    os.environ["PYTHONHASHSEED"] = str(seed_int)

    random.seed(seed_int)
    np.random.seed(seed_int)  # noqa: NPY002
    rng = np.random.default_rng(seed_int)

    tf_mod = _try_import_module("tensorflow")
    if tf_mod is not None:
        if hasattr(tf_mod, "random"):
            tf_mod.random.set_seed(seed_int)
        if enable_tf_determinism:
            config_exp = getattr(getattr(tf_mod, "config", None), "experimental", None)
            enable_det = getattr(config_exp, "enable_op_determinism", None)
            if callable(enable_det):
                with contextlib.suppress(Exception):
                    enable_det()

    torch_mod = _try_import_module("torch")
    if torch_mod is not None:
        torch_mod.manual_seed(seed_int)
        if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
            torch_mod.cuda.manual_seed_all(seed_int)
        backends = getattr(torch_mod, "backends", None)
        cudnn = getattr(backends, "cudnn", None)
        if cudnn is not None:
            cudnn.deterministic = True
            cudnn.benchmark = False

    return rng


# ============================================================================
# Dataset Profiling Functions
# ============================================================================


def is_regression_task(labels: Sequence[Any] | np.ndarray) -> bool:
    """Determine whether target labels represent a continuous regression task.

    Args:
        labels: Sequence or NumPy array of target values.

    Returns:
        bool: ``True`` if labels represent continuous regression targets, ``False``
            otherwise.

    """
    arr = np.asarray(labels)
    if arr.size == 0 or not np.issubdtype(arr.dtype, np.floating):
        return False

    valid_vals = arr[~np.isnan(arr)]
    if valid_vals.size == 0:
        return False

    unique_vals = np.unique(valid_vals)
    has_fractional_values = not np.all(np.isclose(unique_vals, np.round(unique_vals)))
    return bool(has_fractional_values or unique_vals.size > 20)


def check_class_distribution(
    labels: Sequence[Any] | np.ndarray,
) -> dict[Any, int] | dict[str, float]:
    """Analyze and log label distribution for classification or regression tasks.

    Args:
        labels: Sequence or NumPy array containing target labels.

    Returns:
        dict[Any, int] | dict[str, float]: Class count mapping or regression summary
            stats.

    """
    arr = np.asarray(labels)
    if arr.size == 0:
        logger.warning("Labels array is empty.")
        return {}

    # 1. Continuous Regression Task
    if is_regression_task(arr):
        stats: dict[str, float] = {
            "count": float(arr.size),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }
        logger.info(
            "Dataset Profile (Regression) -> Count: %d | "
            "Mean: %.4f | Range: [%.4f, %.4f]",
            int(stats["count"]),
            stats["mean"],
            stats["min"],
            stats["max"],
        )
        return stats

    # 2. Classification Task (Binary or Multi-class)
    flat_arr = arr.ravel()
    if np.issubdtype(flat_arr.dtype, np.floating) and np.all(
        np.isclose(flat_arr, np.round(flat_arr))
    ):
        flat_arr = np.round(flat_arr).astype(int)

    unique_classes, counts = np.unique(flat_arr, return_counts=True)
    distribution: dict[Any, int] = {
        (int(cls) if isinstance(cls, (int, np.integer)) else cls): int(cnt)
        for cls, cnt in zip(unique_classes, counts, strict=False)
    }

    dist_str = " | ".join([f"Class {cls}: {cnt}" for cls, cnt in distribution.items()])
    logger.info("Dataset Profile (Classification) -> %s", dist_str)

    return distribution


# ============================================================================
# Framework-Agnostic Graph Data Cloning Utilities
# ============================================================================


def is_graphs_tuple_like(obj: Any) -> bool:  # noqa: ANN401
    """Return ``True`` if ``obj`` behaves like a ``graph_nets`` ``GraphsTuple``.

    Args:
        obj: Candidate object to inspect.

    Returns:
        bool: ``True`` if ``obj`` is a non-sequence/non-graph object exposing
            ``n_node`` and ``n_edge`` attributes.

    """
    return (
        obj is not None
        and not isinstance(obj, (nx.Graph, dict, list, tuple, str, bytes))
        and hasattr(obj, "n_node")
        and hasattr(obj, "n_edge")
    )


def _clone_array_or_tensor(value: Any) -> Any:  # noqa: ANN401
    """Create an isolated copy of a NumPy array, tensor, or Python object.

    Args:
        value: Object, array, or tensor to clone.

    Returns:
        Any: Detached copy of the input value.

    """
    if value is None:
        return None
    if hasattr(value, "numpy") and callable(value.numpy):
        return np.array(value.numpy(), copy=True)
    if isinstance(value, np.ndarray):
        return np.array(value, copy=True)
    return copy.deepcopy(value)


def clone_graph_data(graph_container: Any) -> Any:  # noqa: ANN401
    """Create an isolated deep copy of a graph container without ``graph_nets``.

    Supports ``nx.Graph`` instances, sequences of graphs, dictionaries, and
    namedtuple-style graph containers (such as ``GraphsTuple``).

    Args:
        graph_container: Input graph or batched graph container to clone.

    Returns:
        Any: Detached deep copy with identical structure and array contents.

    """
    if graph_container is None:
        return None

    if isinstance(graph_container, nx.Graph):
        return copy.deepcopy(graph_container)

    if hasattr(graph_container, "_fields") and hasattr(graph_container, "_replace"):
        cloned_fields = {
            field_name: _clone_array_or_tensor(getattr(graph_container, field_name))
            for field_name in graph_container._fields
        }
        return graph_container._replace(**cloned_fields)

    if isinstance(graph_container, dict):
        return {k: clone_graph_data(v) for k, v in graph_container.items()}

    if isinstance(graph_container, (list, tuple)):
        cloned_items = [clone_graph_data(item) for item in graph_container]
        return type(graph_container)(cloned_items)

    return _clone_array_or_tensor(graph_container)


def to_contiguous_int_graph(graph: nx.Graph) -> tuple[nx.Graph, dict[Any, int]]:
    """Convert a graph to contiguous ``0..N-1`` integer nodes and return mapping.

    Preserves multigraph edge keys and node/edge attributes across any graph
    topology (undirected, directed, multigraph, or subgraph).

    Args:
        graph: Input NetworkX graph instance.

    Returns:
        tuple[nx.Graph, dict[Any, int]]: Graph with contiguous integer node
            labels ``0..N-1`` and a dictionary mapping original node IDs to new
            integer IDs.

    """
    if graph.number_of_nodes() == 0:
        return graph.copy(), {}

    node_list = list(graph.nodes())
    mapping: dict[Any, int] = {old_node: idx for idx, old_node in enumerate(node_list)}

    is_already_contiguous = all(
        isinstance(n, (int, np.integer)) and not isinstance(n, bool) and int(n) == idx
        for idx, n in enumerate(node_list)
    )
    if is_already_contiguous:
        return copy.deepcopy(graph), mapping

    relabeled = nx.relabel_nodes(graph, mapping, copy=True)
    return relabeled, mapping


def clone_isolated_graph(input_graph: nx.Graph) -> nx.Graph:
    """Return a deep-copied graph without shared feature arrays or cached attrs.

    Args:
        input_graph: Source NetworkX graph to copy and isolate.

    Returns:
        nx.Graph: Detached copy with isolated node and edge feature arrays.

    """
    cloned = copy.deepcopy(input_graph)
    if hasattr(cloned, "_cached_eigenpairs"):
        with contextlib.suppress(AttributeError):
            delattr(cloned, "_cached_eigenpairs")

    for _, node_data in cloned.nodes(data=True):
        if "features" in node_data and node_data["features"] is not None:
            node_data["features"] = np.array(node_data["features"], copy=True)

    if _is_multigraph(cloned):
        for _, _, _, edge_data in cloned.edges(keys=True, data=True):
            if "features" in edge_data and edge_data["features"] is not None:
                edge_data["features"] = np.array(edge_data["features"], copy=True)
    else:
        for _, _, edge_data in cloned.edges(data=True):
            if "features" in edge_data and edge_data["features"] is not None:
                edge_data["features"] = np.array(edge_data["features"], copy=True)

    return cloned


def reduce_attribution(
    values: Sequence[float] | np.ndarray | None,
    expected_len: int,
) -> np.ndarray:
    """Reduce a raw attribution tensor to a 1-D vector of length ``expected_len``.

    Normalizes ground-truth or predicted attribution arrays across single-motif
    and multi-fragment datasets (such as ``logic7`` and ``logic8``) by taking
    the element-wise maximum across motif fragments.

    Args:
        values: Raw attribution sequence or NumPy array for nodes or edges.
        expected_len: Target 1-D vector length (total nodes or edges in graph).

    Returns:
        np.ndarray: 1-D array of dtype ``float64`` with exact shape ``(expected_len,)``.

    """
    if expected_len <= 0:
        return np.zeros(0, dtype=np.float64)

    if values is None:
        return np.zeros(expected_len, dtype=np.float64)

    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return np.zeros(expected_len, dtype=np.float64)

    # Case 1: Already a 1-D vector of the exact expected length.
    if arr.ndim == 1 and arr.size == expected_len:
        return arr

    # Case 2: 2-D multi-fragment ground truth of shape (expected_len, k).
    if arr.ndim == 2 and arr.shape[0] == expected_len:
        return np.max(arr, axis=1)

    # Case 3: Transposed 2-D multi-fragment array of shape (k, expected_len).
    if arr.ndim == 2 and arr.shape[1] == expected_len:
        return np.max(arr, axis=0)

    # Case 4: Flattened multi-fragment vector of length (expected_len * k).
    flat = arr.ravel()
    if flat.size % expected_len == 0:
        num_fragments = flat.size // expected_len
        return np.max(flat.reshape(expected_len, num_fragments), axis=1)

    # Case 5: Fallback — pad with zeros or truncate to expected_len.
    output = np.zeros(expected_len, dtype=np.float64)
    valid_count = min(flat.size, expected_len)
    output[:valid_count] = flat[:valid_count]
    return output


def _is_directed(graph: nx.Graph) -> bool:
    """Return whether ``graph`` is directed using NetworkX's API."""
    is_dir_fn = getattr(graph, "is_directed", None)
    if callable(is_dir_fn):
        return bool(is_dir_fn())
    return isinstance(graph, (nx.DiGraph, nx.MultiDiGraph))


def _is_multigraph(graph: nx.Graph) -> bool:
    """Return whether ``graph`` supports parallel edges using NetworkX's API."""
    is_multi_fn = getattr(graph, "is_multigraph", None)
    if callable(is_multi_fn):
        return bool(is_multi_fn())
    return isinstance(graph, (nx.MultiGraph, nx.MultiDiGraph))
