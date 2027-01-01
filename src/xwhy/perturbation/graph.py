"""Graph perturbation helpers for node and edge modifications."""

from __future__ import annotations

from typing import Any, Literal

import networkx as nx
import numpy as np

from xwhy.utils.graph import (
    _is_multigraph,
    clone_isolated_graph,
    to_contiguous_int_graph,
)


def _get_ordered_edges(graph: nx.Graph) -> list[tuple[Any, ...]]:
    """Return a deterministic list of edge tuples for any NetworkX graph type.

    Args:
        graph: Input ``nx.Graph``, ``nx.DiGraph``, ``nx.MultiGraph``, or
            ``nx.MultiDiGraph``.

    Returns:
        list[tuple[Any, ...]]: Ordered list of edge tuples (``(u, v, key)`` for
            multigraphs, ``(u, v)`` otherwise).

    """
    if _is_multigraph(graph):
        return list(graph.edges(keys=True, data=False))
    return list(graph.edges(data=False))


def _remove_edge_by_spec(graph: nx.Graph, edge_spec: tuple[Any, ...]) -> None:
    """Remove a single edge specified by ``_get_ordered_edges`` from ``graph``.

    Args:
        graph: Target NetworkX graph mutated in place.
        edge_spec: Edge tuple returned by ``_get_ordered_edges``.

    """
    if _is_multigraph(graph):
        u, v, key = edge_spec[:3]
        if graph.has_edge(u, v, key=key):
            graph.remove_edge(u, v, key=key)
    else:
        u, v = edge_spec[:2]
        if graph.has_edge(u, v):
            graph.remove_edge(u, v)


def _remove_node_by_spec(graph: nx.Graph, node_id: Any) -> None:  # noqa: ANN401
    """Remove a single node safely from ``graph`` if present.

    Args:
        graph: Target NetworkX graph mutated in place.
        node_id: Node identifier to remove.

    """
    if graph.has_node(node_id):
        graph.remove_node(node_id)


def perturb_graph_edges(
    input_graph: nx.Graph,
    perturbation_mask: np.ndarray,
    mode: Literal["soft", "hard"] = "soft",
) -> nx.Graph:
    """Perturb edges of a NetworkX graph according to a binary NumPy mask.

    Args:
        input_graph: Original NetworkX graph.
        perturbation_mask: 1-D binary NumPy array (``1`` = keep, ``0`` = drop/zero)
            with length equal to ``input_graph.number_of_edges()``.
        mode: Perturbation strategy, ``"soft"`` to zero edge features or ``"hard"``
            to remove edges.

    Returns:
        nx.Graph: New isolated ``nx.Graph`` with the requested edge perturbation
            applied.

    """
    mask_arr = np.asarray(perturbation_mask).ravel()
    perturbed = clone_isolated_graph(input_graph)
    edge_list = _get_ordered_edges(perturbed)

    # Hard Mode: remove in descending index order to preserve remaining edge indices
    if mode == "hard":
        zero_indices = np.flatnonzero(mask_arr == 0)
        for idx in sorted((int(i) for i in zero_indices), reverse=True):
            if 0 <= idx < len(edge_list):
                _remove_edge_by_spec(perturbed, edge_list[idx])
        return perturbed

    # Soft Mode: Zero features, keep topology
    drop_indices = np.flatnonzero(mask_arr == 0)
    for idx in drop_indices:  # type: ignore[assignment]
        idx_int = int(idx)
        if idx_int < 0 or idx_int >= len(edge_list):
            continue
        edge = edge_list[idx_int]
        if _is_multigraph(perturbed):
            u, v, key = edge[:3]
            data = perturbed.edges[u, v, key]
        else:
            u, v = edge[:2]
            data = perturbed.edges[u, v]

        if "features" in data:
            feat_arr = np.asarray(data["features"])
            data["features"] = np.zeros(feat_arr.shape, dtype=np.float32)

    return perturbed


def perturb_graph_nodes(
    input_graph: nx.Graph,
    perturbation_mask: np.ndarray,
    mode: Literal["soft", "hard"] = "soft",
) -> nx.Graph:
    """Perturb nodes of a NetworkX graph according to a binary NumPy mask.

    Args:
        input_graph: Original NetworkX graph.
        perturbation_mask: 1-D binary NumPy array (``1`` = keep, ``0`` = drop/zero)
            with length equal to ``input_graph.number_of_nodes()``.
        mode: Perturbation strategy, ``"soft"`` to zero node features or ``"hard"``
            to remove nodes.

    Returns:
        nx.Graph: New isolated ``nx.Graph`` with the requested node perturbation
            applied.

    """
    mask_arr = np.asarray(perturbation_mask).ravel()
    perturbed = clone_isolated_graph(input_graph)
    node_list = list(perturbed.nodes())

    # Hard Mode
    if mode == "hard":
        drop_indices = np.flatnonzero(mask_arr == 0)
        for idx in drop_indices:
            idx_int = int(idx)
            if 0 <= idx_int < len(node_list):
                _remove_node_by_spec(perturbed, node_list[idx_int])
        contiguous_graph, _ = to_contiguous_int_graph(perturbed)
        return contiguous_graph

    # Soft Mode: Zero features, keep topology
    drop_indices = np.flatnonzero(mask_arr == 0)
    for idx in drop_indices:
        idx_int = int(idx)
        if idx_int < 0 or idx_int >= len(node_list):
            continue
        data = perturbed.nodes[node_list[idx_int]]
        if "features" in data:
            feat_arr = np.asarray(data["features"])
            data["features"] = np.zeros(feat_arr.shape, dtype=np.float32)

    return perturbed
