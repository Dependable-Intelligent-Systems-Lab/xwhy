"""Declarative input specifications and batch builders for graph models."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import networkx as nx
import numpy as np

from xwhy.core.types import BatchFormat
from xwhy.models.graph.graph import nx_graphs_to_graphs_tuple
from xwhy.utils.graph import _is_multigraph, _try_import_module


@dataclass(frozen=True)
class GraphInputSpec:
    """Declarative input contract describing how graphs should be collated.

    Attributes:
        format: Target batch representation expected by the model.
        include_edge_attr: Whether to extract edge feature tensors from graphs.
        add_self_loops: Whether to add self-loops to adjacency or edge indices.
        directed: Whether to preserve directed edge orientation in ``edge_index``.
        node_feature_key: Node attribute dictionary key holding feature vectors.
        edge_feature_key: Edge attribute dictionary key holding feature vectors.
        device: Optional device override for built tensors.
        extra: Optional builder-specific configuration options.

    """

    format: BatchFormat = "dense"
    include_edge_attr: bool = False
    add_self_loops: bool = True
    directed: bool = False
    node_feature_key: str = "features"
    edge_feature_key: str = "features"
    device: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Normalize ``extra`` to a defensive shallow copy."""
        object.__setattr__(self, "extra", dict(self.extra))


@runtime_checkable
class GraphBatchBuilder(Protocol):
    """Protocol for converting NetworkX graph batches into model payloads."""

    def build(
        self,
        graphs: Sequence[nx.Graph],
        spec: GraphInputSpec,
        device: Any,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        """Build a model-ready batch payload from ``graphs``.

        Args:
            graphs: Non-empty sequence of NetworkX graphs.
            spec: Declarative input specification.
            device: Resolved runtime device object or identifier.

        Returns:
            Any: Collation payload (dict, tensor tuple, PyG Batch, or GraphsTuple).

        """


BatchBuilderLike = (
    GraphBatchBuilder | Callable[[Sequence[nx.Graph], GraphInputSpec, Any], Any]
)


def _extract_node_feature_matrix(
    graph: nx.Graph,
    feature_key: str,
) -> tuple[list[Any], np.ndarray]:
    """Extract ordered node IDs and a 2-D ``float32`` node feature matrix.

    Args:
        graph: Input NetworkX graph.
        feature_key: Node attribute key containing feature vectors.

    Returns:
        tuple[list[Any], np.ndarray]: Node IDs and matrix of shape ``(N, D)``.

    """
    node_ids = list(graph.nodes())
    n_nodes = len(node_ids)
    if n_nodes == 0:
        return [], np.zeros((0, 1), dtype=np.float32)

    vectors: list[np.ndarray] = []
    max_dim = 1
    for nid in node_ids:
        raw_feat = graph.nodes[nid].get(feature_key)
        if raw_feat is None:
            raw_feat = graph.nodes[nid].get("features", [0.0])
        vec = np.asarray(raw_feat, dtype=np.float32).ravel()
        if vec.size == 0:
            vec = np.zeros((1,), dtype=np.float32)
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
        vectors.append(vec)
        max_dim = max(max_dim, int(vec.size))

    matrix = np.zeros((n_nodes, max_dim), dtype=np.float32)
    for row_idx, vec in enumerate(vectors):
        matrix[row_idx, : vec.size] = vec
    return node_ids, matrix


def _edge_data_to_vector(data: Mapping[str, Any], feature_key: str) -> np.ndarray:
    """Convert an edge attribute mapping into a finite 1-D ``float32`` vector.

    Args:
        data: Edge attribute dictionary.
        feature_key: Preferred key for edge feature arrays.

    Returns:
        np.ndarray: 1-D ``float32`` feature vector.

    """
    raw = data.get(feature_key)
    if raw is None:
        raw = data.get("features")
    if raw is None and "weight" in data:
        raw = [data["weight"]]
    if raw is None:
        raw = [1.0]
    vec = np.asarray(raw, dtype=np.float32).ravel()
    if vec.size == 0:
        vec = np.ones((1,), dtype=np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def _extract_edges_and_features(
    graph: nx.Graph,
    node_to_local: Mapping[Any, int],
    spec: GraphInputSpec,
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Extract local integer edge pairs and aligned ``float32`` edge attributes.

    Args:
        graph: Input NetworkX graph.
        node_to_local: Mapping from graph node ID to contiguous ``0..N-1`` index.
        spec: Declarative input specification controlling direction and attributes.

    Returns:
        tuple[list[tuple[int, int]], np.ndarray]: Edge index pairs and feature
            array of shape ``(E, F)``.

    """
    pairs: list[tuple[int, int]] = []
    raw_attrs: list[np.ndarray] = []
    max_dim = 1

    if _is_multigraph(graph):
        edge_iter = (
            (u, v, data) for u, v, _, data in graph.edges(keys=True, data=True)
        )
    else:
        edge_iter = ((u, v, data) for u, v, data in graph.edges(data=True))

    for u, v, data in edge_iter:
        if u not in node_to_local or v not in node_to_local:
            continue
        lu = node_to_local[u]
        lv = node_to_local[v]
        attr_vec = (
            _edge_data_to_vector(data, spec.edge_feature_key)
            if spec.include_edge_attr
            else np.ones((1,), dtype=np.float32)
        )

        pairs.append((lu, lv))
        raw_attrs.append(attr_vec)
        max_dim = max(max_dim, int(attr_vec.size))

        if not spec.directed and not graph.is_directed() and lu != lv:
            pairs.append((lv, lu))
            raw_attrs.append(attr_vec.copy())

    if spec.add_self_loops:
        for idx in range(len(node_to_local)):
            pairs.append((idx, idx))
            raw_attrs.append(np.ones((max_dim,), dtype=np.float32))

    if not pairs:
        return [], np.zeros((0, max_dim), dtype=np.float32)

    edge_attr = np.zeros((len(pairs), max_dim), dtype=np.float32)
    for row_idx, vec in enumerate(raw_attrs):
        edge_attr[row_idx, : vec.size] = vec
    return pairs, edge_attr


def _resolve_torch_device(torch_mod: Any, device: Any) -> Any:  # noqa: ANN401
    """Convert ``device`` into a ``torch.device`` when ``torch`` is available.

    Args:
        torch_mod: Imported ``torch`` module.
        device: Target device object, string, or ``None``.

    Returns:
        Any: Resolved ``torch.device``.

    """
    if device is None:
        return torch_mod.device("cpu")
    if isinstance(device, torch_mod.device):
        return device
    return torch_mod.device(str(device))


class DenseBatchBuilder:
    """Build padded dense tensors (``x``, ``batch``, ``x_dense``, ``adj``, ``mask``)."""

    def build(
        self,
        graphs: Sequence[nx.Graph],
        spec: GraphInputSpec,
        device: Any,  # noqa: ANN401
    ) -> dict[str, Any]:
        """Collate ``graphs`` into dense padded and flat PyTorch tensors.

        Args:
            graphs: Sequence of NetworkX graphs.
            spec: Declarative input specification.
            device: Target runtime device.

        Returns:
            dict[str, Any]: Payload dictionary containing ``x``, ``batch``,
                ``x_dense``, ``adj``, ``mask``, ``edge_index``, ``edge_attr``,
                and ``graphs``.

        Raises:
            ImportError: If ``torch`` is not installed.
            ValueError: If ``graphs`` is empty.

        """
        if not graphs:
            raise ValueError("Cannot build batch from an empty graph sequence.")

        torch_mod = _try_import_module("torch")
        if torch_mod is None:
            raise ImportError("PyTorch is required for DenseBatchBuilder.")

        target_device = _resolve_torch_device(torch_mod, spec.device or device)
        batch_size_g = len(graphs)
        node_counts: list[int] = []
        per_graph_feats: list[np.ndarray] = []
        per_graph_adj: list[np.ndarray] = []
        node_id_maps: list[dict[Any, int]] = []
        max_feat_dim = 1

        for graph in graphs:
            node_ids, feat_mat = _extract_node_feature_matrix(
                graph, spec.node_feature_key
            )
            n_real = len(node_ids)
            node_counts.append(max(1, n_real))
            node_id_maps.append({nid: idx for idx, nid in enumerate(node_ids)})

            if n_real > 0:
                max_feat_dim = max(max_feat_dim, int(feat_mat.shape[1]))
                per_graph_feats.append(feat_mat)

                graph_meta = graph.graph if isinstance(graph.graph, dict) else {}
                raw_adj = graph_meta.get("adj")
                if raw_adj is not None and np.asarray(raw_adj).shape == (
                    n_real,
                    n_real,
                ):
                    adj_mat = np.asarray(raw_adj, dtype=np.float32).copy()
                else:
                    adj_mat = nx.to_numpy_array(
                        graph, nodelist=node_ids, dtype=np.float32
                    )
                if spec.add_self_loops:
                    np.fill_diagonal(adj_mat, np.maximum(np.diag(adj_mat), 1.0))
                per_graph_adj.append(adj_mat)
            else:
                per_graph_feats.append(np.zeros((1, 1), dtype=np.float32))
                per_graph_adj.append(np.ones((1, 1), dtype=np.float32))

        max_n = max(max(a.shape[0], 1) for a in per_graph_adj)
        x_dense = np.zeros((batch_size_g, max_n, max_feat_dim), dtype=np.float32)
        adj_padded = np.zeros((batch_size_g, max_n, max_n), dtype=np.float32)
        mask_padded = np.zeros((batch_size_g, max_n), dtype=np.float32)
        aligned_flat: list[np.ndarray] = []

        edge_index_parts: list[np.ndarray] = []
        edge_attr_parts: list[np.ndarray] = []
        node_offset = 0
        max_edge_dim = 1

        edge_records: list[tuple[list[tuple[int, int]], np.ndarray, int]] = []
        for graph, node_map in zip(graphs, node_id_maps, strict=False):
            pairs, e_attr = _extract_edges_and_features(graph, node_map, spec)
            max_edge_dim = max(max_edge_dim, int(e_attr.shape[1]))
            edge_records.append((pairs, e_attr, max(1, graph.number_of_nodes())))

        for idx, (graph, feat_mat, adj_mat, (pairs, e_attr, span)) in enumerate(
            zip(graphs, per_graph_feats, per_graph_adj, edge_records, strict=False)
        ):
            n_real = graph.number_of_nodes()
            aligned = np.zeros((feat_mat.shape[0], max_feat_dim), dtype=np.float32)
            copy_dim = min(int(feat_mat.shape[1]), max_feat_dim)
            aligned[:, :copy_dim] = feat_mat[:, :copy_dim]
            aligned_flat.append(aligned)

            if n_real > 0:
                n_i = min(n_real, aligned.shape[0], adj_mat.shape[0], max_n)
                n_j = min(
                    n_real,
                    adj_mat.shape[1] if adj_mat.ndim == 2 else n_i,
                    max_n,
                )
                x_dense[idx, :n_i, :max_feat_dim] = aligned[:n_i, :max_feat_dim]
                adj_padded[idx, :n_i, :n_j] = adj_mat[:n_i, :n_j]
                mask_padded[idx, :n_i] = 1.0

            if pairs:
                arr_pairs = np.asarray(pairs, dtype=np.int64) + node_offset
                edge_index_parts.append(arr_pairs.T)
                aligned_e = np.zeros((e_attr.shape[0], max_edge_dim), dtype=np.float32)
                copy_e_dim = min(int(e_attr.shape[1]), max_edge_dim)
                aligned_e[:, :copy_e_dim] = e_attr[:, :copy_e_dim]
                edge_attr_parts.append(aligned_e)
            node_offset += span

        edge_index_np = (
            np.concatenate(edge_index_parts, axis=1)
            if edge_index_parts
            else np.zeros((2, 0), dtype=np.int64)
        )
        edge_attr_np = (
            np.concatenate(edge_attr_parts, axis=0)
            if edge_attr_parts
            else np.zeros((0, max_edge_dim), dtype=np.float32)
        )

        return {
            "x": torch_mod.as_tensor(
                np.concatenate(aligned_flat, axis=0),
                dtype=torch_mod.float32,
                device=target_device,
            ),
            "batch": torch_mod.as_tensor(
                np.repeat(np.arange(batch_size_g), node_counts),
                dtype=torch_mod.long,
                device=target_device,
            ),
            "edge_index": torch_mod.as_tensor(
                edge_index_np, dtype=torch_mod.long, device=target_device
            ),
            "edge_attr": torch_mod.as_tensor(
                edge_attr_np, dtype=torch_mod.float32, device=target_device
            ),
            "x_dense": torch_mod.as_tensor(
                x_dense, dtype=torch_mod.float32, device=target_device
            ),
            "adj": torch_mod.as_tensor(
                adj_padded, dtype=torch_mod.float32, device=target_device
            ),
            "mask": torch_mod.as_tensor(
                mask_padded, dtype=torch_mod.float32, device=target_device
            ),
            "graphs": list(graphs),
        }


class EdgeTensorBatchBuilder:
    """Build flat COO tensors (``x``, ``edge_index``, ``edge_attr``, ``batch``)."""

    def __init__(self) -> None:
        """Initialize the edge-tensor batch builder."""
        self._dense_builder = DenseBatchBuilder()

    def build(
        self,
        graphs: Sequence[nx.Graph],
        spec: GraphInputSpec,
        device: Any,  # noqa: ANN401
    ) -> dict[str, Any]:
        """Build COO edge-aware tensors suitable for MPNN, GAT, and GIN models.

        Args:
            graphs: Sequence of NetworkX graphs.
            spec: Declarative input specification.
            device: Target runtime device.

        Returns:
            dict[str, Any]: Dictionary containing ``x``, ``edge_index``,
                ``edge_attr``, ``batch``, and ``graphs``.

        Raises:
            ValueError: If ``graphs`` is empty.

        """
        payload = self._dense_builder.build(graphs=graphs, spec=spec, device=device)
        return {
            "x": payload["x"],
            "edge_index": payload["edge_index"],
            "edge_attr": payload["edge_attr"],
            "batch": payload["batch"],
            "graphs": payload["graphs"],
        }


class PyGBatchBuilder:
    """Builds a ``torch_geometric.data.Batch`` when PyG is installed."""

    def __init__(self) -> None:
        """Initialize the PyG batch builder with edge-tensor fallback."""
        self._fallback = EdgeTensorBatchBuilder()

    def build(
        self,
        graphs: Sequence[nx.Graph],
        spec: GraphInputSpec,
        device: Any,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        """Build a PyG ``Batch`` object or fall back to COO tensor payload.

        Args:
            graphs: Sequence of NetworkX graphs.
            spec: Declarative input specification.
            device: Target runtime device.

        Returns:
            Any: ``torch_geometric.data.Batch`` if available, else tensor dict.

        Raises:
            ValueError: If ``graphs`` is empty.

        """
        if not graphs:
            raise ValueError("Cannot build PyG batch from an empty graph sequence.")

        pyg_data_mod = _try_import_module("torch_geometric.data")
        torch_mod = _try_import_module("torch")
        if pyg_data_mod is None or torch_mod is None:
            return self._fallback.build(graphs=graphs, spec=spec, device=device)

        data_cls = getattr(pyg_data_mod, "Data", None)
        batch_cls = getattr(pyg_data_mod, "Batch", None)
        if data_cls is None or batch_cls is None:
            return self._fallback.build(graphs=graphs, spec=spec, device=device)

        target_device = _resolve_torch_device(torch_mod, spec.device or device)
        data_list: list[Any] = []
        for graph in graphs:
            node_ids, feat_mat = _extract_node_feature_matrix(
                graph, spec.node_feature_key
            )
            node_map = {nid: idx for idx, nid in enumerate(node_ids)}
            pairs, edge_attr = _extract_edges_and_features(graph, node_map, spec)
            edge_index = (
                np.asarray(pairs, dtype=np.int64).T
                if pairs
                else np.zeros((2, 0), dtype=np.int64)
            )
            item = data_cls(
                x=torch_mod.as_tensor(feat_mat, dtype=torch_mod.float32),
                edge_index=torch_mod.as_tensor(edge_index, dtype=torch_mod.long),
                edge_attr=(
                    torch_mod.as_tensor(edge_attr, dtype=torch_mod.float32)
                    if spec.include_edge_attr
                    else None
                ),
            )
            data_list.append(item)

        batch = batch_cls.from_data_list(data_list)
        return batch.to(target_device)


class NetworkXBatchBuilder:
    """Pass-through builder returning a list of NetworkX graphs."""

    def build(
        self,
        graphs: Sequence[nx.Graph],
        spec: GraphInputSpec,
        device: Any,  # noqa: ANN401
    ) -> list[nx.Graph]:
        """Return a shallow list copy of ``graphs``.

        Args:
            graphs: Sequence of NetworkX graphs.
            spec: Declarative input specification (unused).
            device: Target runtime device (unused).

        Returns:
            list[nx.Graph]: List of NetworkX graphs.

        """
        del spec, device
        return list(graphs)


class GraphsTupleBatchBuilder:
    """Builder converting NetworkX graphs into a ``jraph``/``graph_nets`` tuple."""

    def build(
        self,
        graphs: Sequence[nx.Graph],
        spec: GraphInputSpec,
        device: Any,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        """Convert ``graphs`` to a ``GraphsTuple``.

        Args:
            graphs: Sequence of NetworkX graphs.
            spec: Declarative input specification (unused).
            device: Target runtime device (unused).

        Returns:
            Any: Converted ``GraphsTuple`` container.

        Raises:
            ValueError: If ``graphs`` is empty.

        """
        del spec, device
        if not graphs:
            raise ValueError("Cannot build GraphsTuple from an empty sequence.")
        return nx_graphs_to_graphs_tuple(graphs, as_tf=False)


class BatchBuilderRegistry:
    """Registry mapping format names, builder names, or model classes to builders."""

    def __init__(self) -> None:
        """Initialize the registry with built-in format and named builders."""
        self._format_builders: dict[str, BatchBuilderLike] = {
            "dense": DenseBatchBuilder(),
            "edge_tensors": EdgeTensorBatchBuilder(),
            "pyg_batch": PyGBatchBuilder(),
            "nx": NetworkXBatchBuilder(),
            "graphs_tuple": GraphsTupleBatchBuilder(),
        }
        self._named_builders: dict[str, BatchBuilderLike] = dict(self._format_builders)
        self._model_builders: dict[type[Any], BatchBuilderLike] = {}

    def register_format(self, fmt: str, builder: BatchBuilderLike) -> None:
        """Register or overwrite a batch builder for a format name.

        Args:
            fmt: Format identifier string.
            builder: Builder instance or callable.

        """
        normalized = fmt.strip().lower()
        self._format_builders[normalized] = builder
        self._named_builders.setdefault(normalized, builder)

    def register_name(self, name: str, builder: BatchBuilderLike) -> None:
        """Register or overwrite a named batch builder for ``builder_name`` lookups.

        Args:
            name: Unique builder identifier.
            builder: Builder instance or callable.

        """
        normalized = name.strip().lower()
        if not normalized:
            raise ValueError("Builder name must be a non-empty string.")
        self._named_builders[normalized] = builder

    def resolve_name(self, name: str) -> BatchBuilderLike:
        """Resolve a batch builder registered under ``name``.

        Args:
            name: Registered builder identifier.

        Returns:
            BatchBuilderLike: Registered builder or callable.

        Raises:
            KeyError: If ``name`` is not registered.

        """
        normalized = name.strip().lower()
        if normalized in self._named_builders:
            return self._named_builders[normalized]
        raise KeyError(
            f"Unknown batch builder name '{name}'. Available names: "
            f"{sorted(self._named_builders.keys())}."
        )

    def register_model_type(
        self,
        model_type: type[Any],
        builder: BatchBuilderLike,
    ) -> None:
        """Register a batch builder for a specific model class or hierarchy.

        Args:
            model_type: Target model class.
            builder: Builder instance or callable.

        """
        self._model_builders[model_type] = builder

    def resolve(
        self,
        model: Any,  # noqa: ANN401
        spec: GraphInputSpec,
        builder_name: str | None = None,
    ) -> BatchBuilderLike:
        """Resolve the most specific batch builder for model, name, and spec.

        Args:
            model: Target model object.
            spec: Declarative input specification.
            builder_name: Optional named builder identifier from config.

        Returns:
            BatchBuilderLike: Selected batch builder or callable.

        Raises:
            KeyError: If ``builder_name`` or ``spec.format`` is unknown.

        """
        if model is not None:
            for cls in type(model).__mro__:
                if cls in self._model_builders:
                    return self._model_builders[cls]

        if builder_name is not None and builder_name.strip():
            return self.resolve_name(builder_name)

        fmt = spec.format.strip().lower()
        if fmt in self._format_builders:
            return self._format_builders[fmt]

        raise KeyError(
            f"Unknown batch format '{spec.format}'. Available formats: "
            f"{sorted(self._format_builders.keys())}."
        )


DEFAULT_BATCH_BUILDERS = BatchBuilderRegistry()


def invoke_batch_builder(
    builder: BatchBuilderLike,
    graphs: Sequence[nx.Graph],
    spec: GraphInputSpec,
    device: Any,  # noqa: ANN401
) -> Any:  # noqa: ANN401
    """Invoke either a ``GraphBatchBuilder`` instance or a builder callable.

    Args:
        builder: Builder object or callable.
        graphs: Sequence of NetworkX graphs.
        spec: Declarative input specification.
        device: Target runtime device.

    Returns:
        Any: Built batch payload.

    Raises:
        TypeError: If ``builder`` does not expose a callable ``build`` method
            and is not directly callable.

    """
    build_fn = getattr(builder, "build", None)
    if callable(build_fn):
        return build_fn(graphs=graphs, spec=spec, device=device)
    if callable(builder):
        return builder(graphs, spec, device)
    raise TypeError(
        f"Expected a GraphBatchBuilder or callable, got {type(builder).__name__}."
    )
