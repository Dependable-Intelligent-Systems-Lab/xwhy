"""Graph container coercion and conversion helpers for graph models."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import networkx as nx
import numpy as np

from xwhy.utils.graph import is_graphs_tuple_like, to_contiguous_int_graph


def _coerce_graphs_to_nx(graph_container: Any) -> list[nx.Graph]:  # noqa: ANN401
    """Convert a graph collection into a list of ``nx.Graph`` instances.

    Accepts an existing sequence of ``nx.Graph`` objects or a batched
    ``GraphsTuple``-like container without leaking ``graph_nets`` calls into
    metric functions.

    Args:
        graph_container: Sequence of ``nx.Graph`` instances or batched graph tuple.

    Returns:
        list[nx.Graph]: List of ``nx.Graph`` instances.

    Raises:
        TypeError: If ``graph_container`` cannot be converted to ``nx.Graph`` items.

    """
    if graph_container is None:
        return []

    if isinstance(graph_container, (list, tuple)) and not is_graphs_tuple_like(
        graph_container
    ):
        graphs: list[nx.Graph] = []
        for item in graph_container:
            if not isinstance(item, nx.Graph):
                raise TypeError(
                    f"Expected nx.Graph element in sequence, got {type(item).__name__}."
                )
            graphs.append(item)
        return graphs

    if is_graphs_tuple_like(graph_container):
        import graph_nets

        return list(graph_nets.utils_np.graphs_tuple_to_networkxs(graph_container))

    raise TypeError(
        f"Unsupported graph container type: {type(graph_container).__name__}."
    )


def nx_graphs_to_graphs_tuple(
    graphs: Sequence[Any],
    as_tf: bool = False,
) -> Any:  # noqa: ANN401
    """Convert a sequence of ``nx.Graph`` objects (or legacy dicts) to a graph tuple.

    Centralizes graph-to-``GraphsTuple`` conversion and optional ``globals``
    initialization so evaluation functions do not import or call ``graph_nets``
    directly.

    Args:
        graphs: Sequence of ``nx.Graph`` instances or per-graph data dicts.
        as_tf: If ``True``, return a TensorFlow ``GraphsTuple`` via ``utils_tf``;
            otherwise return a NumPy ``GraphsTuple`` via ``utils_np``.

    Returns:
        Any: Batched ``GraphsTuple`` (NumPy or TensorFlow depending on ``as_tf``).

    """
    import graph_nets

    items = list(graphs)
    if items and isinstance(items[0], dict):
        if as_tf:
            return graph_nets.utils_tf.data_dicts_to_graphs_tuple(items)
        return graph_nets.utils_np.data_dicts_to_graphs_tuple(items)

    contiguous_graphs = [
        to_contiguous_int_graph(g)[0] if isinstance(g, nx.Graph) else g for g in items
    ]
    graphs_tuple = graph_nets.utils_np.networkxs_to_graphs_tuple(contiguous_graphs)

    if graphs_tuple.globals is None or graphs_tuple.globals.size == 0:
        num_graphs = int(graphs_tuple.n_graph.shape[0])
        graphs_tuple = graphs_tuple._replace(
            globals=np.zeros((num_graphs, 1), dtype=np.float32)
        )

    if as_tf:
        dicts = graph_nets.utils_np.graphs_tuple_to_data_dicts(graphs_tuple)
        return graph_nets.utils_tf.data_dicts_to_graphs_tuple(dicts)

    return graphs_tuple
