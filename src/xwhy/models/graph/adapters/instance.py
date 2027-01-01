"""Input instance adaptation, molecular parsing, and mapping metadata."""

from __future__ import annotations

import copy
import importlib
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np

from xwhy.models.graph.graph import _coerce_graphs_to_nx
from xwhy.utils.graph import (
    _is_multigraph,
    is_graphs_tuple_like,
    to_contiguous_int_graph,
)

EdgeKey = tuple[Any, ...]


def get_rdkit_module() -> Any | None:  # noqa: ANN401
    """Lazily import ``rdkit`` and return ``None`` when unavailable.

    Returns:
        Any | None: Imported ``rdkit`` module if installed, or ``None``.

    """
    try:
        return importlib.import_module("rdkit")
    except ImportError:
        return None


def require_rdkit_chem() -> Any:  # noqa: ANN401
    """Return ``rdkit.Chem`` or raise ``ImportError`` when RDKit is missing.

    Returns:
        Any: Imported ``rdkit.Chem`` module.

    Raises:
        ImportError: If ``rdkit`` is not installed in the environment.

    """
    if get_rdkit_module() is None:
        raise ImportError(
            "RDKit is an optional dependency required only for SMILES/molecular "
            "parsing or visualization. Install it with `uv add rdkit`."
        )
    return importlib.import_module("rdkit.Chem")


@dataclass
class InstanceMapping:
    """Bidirectional mapping metadata between graph elements and source entities.

    Attributes:
        source_type: Origin kind of the adapted input (e.g., ``"nx_graph"``,
            ``"smiles"``, ``"rdkit_mol"``, or ``"graphs_tuple"``).
        smiles: Optional SMILES string associated with a molecular input.
        atom_to_node: Mapping from source atom index to normalized graph node ID.
        node_to_atom: Mapping from normalized graph node ID to source atom index.
        bond_to_edge: Mapping from source bond index to graph edge key.
        edge_to_bond: Mapping from graph edge key to source bond index.
        node_count: Number of nodes in the adapted graph.
        edge_count: Number of edges in the adapted graph.

    """

    source_type: str = "unknown"
    smiles: str | None = None
    atom_to_node: dict[int, Any] = field(default_factory=dict)
    node_to_atom: dict[Any, int] = field(default_factory=dict)
    bond_to_edge: dict[int, EdgeKey] = field(default_factory=dict)
    edge_to_bond: dict[EdgeKey, int] = field(default_factory=dict)
    node_count: int = 0
    edge_count: int = 0

    def sync_counts(self, graph: nx.Graph) -> None:
        """Synchronize stored node and edge counts with ``graph``.

        Args:
            graph: Target NetworkX graph instance.

        """
        self.node_count = int(graph.number_of_nodes())
        self.edge_count = int(graph.number_of_edges())


@dataclass
class AdaptedInstance:
    """Standardized graph container produced from a raw input instance.

    Attributes:
        graph: Normalized NetworkX graph used for explanation and distance steps.
        mapping: Bidirectional element mapping and provenance metadata.
        raw_instance: Original input object passed into the adapter.

    """

    graph: nx.Graph
    mapping: InstanceMapping = field(default_factory=InstanceMapping)
    raw_instance: Any = None

    def __post_init__(self) -> None:
        """Populate default source type and synchronize element counts."""
        if self.mapping.source_type == "unknown":
            self.mapping.source_type = type(self.graph).__name__
        self.mapping.sync_counts(self.graph)

    @property
    def num_nodes(self) -> int:
        """Return the number of nodes in ``graph``.

        Returns:
            int: Node count of ``self.graph``.

        """
        return int(self.graph.number_of_nodes())

    @property
    def num_edges(self) -> int:
        """Return the number of edges in ``graph``.

        Returns:
            int: Edge count of ``self.graph``.

        """
        return int(self.graph.number_of_edges())


class MoleculeGraphAdapter:
    """Adapter converting SMILES strings or RDKit molecules into ``nx.Graph``."""

    def __init__(self, include_explicit_hs: bool = False) -> None:
        """Initialize the molecular graph adapter.

        Args:
            include_explicit_hs: If ``True``, add explicit hydrogen atoms via
                ``Chem.AddHs`` before building the graph. Defaults to ``False``.

        """
        self.include_explicit_hs = bool(include_explicit_hs)

    def from_smiles(self, smiles: str) -> Any:  # noqa: ANN401
        """Validate and parse a SMILES string into an RDKit molecule object.

        Args:
            smiles: Input SMILES string representation.

        Returns:
            Any: Parsed RDKit molecule object.

        Raises:
            ImportError: If RDKit is not installed.
            ValueError: If ``smiles`` is empty, non-string, or invalid.

        """
        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError("SMILES string must be a non-empty string.")

        chem = require_rdkit_chem()
        mol = chem.MolFromSmiles(smiles.strip())
        if mol is None:
            raise ValueError(f"Invalid SMILES string: '{smiles}'.")

        return mol

    @staticmethod
    def _bond_order_value(bond: Any, chem_mod: Any) -> float:  # noqa: ANN401
        """Map an RDKit bond type to a numeric bond order float.

        Args:
            bond: RDKit bond instance.
            chem_mod: Imported ``rdkit.Chem`` module.

        Returns:
            float: Numeric bond order representation.

        """
        bond_type = bond.GetBondType()
        single_t = getattr(chem_mod.BondType, "SINGLE", None)
        double_t = getattr(chem_mod.BondType, "DOUBLE", None)
        triple_t = getattr(chem_mod.BondType, "TRIPLE", None)
        aromatic_t = getattr(chem_mod.BondType, "AROMATIC", None)

        if bond_type == single_t:
            return 1.0
        if bond_type == aromatic_t:
            return 1.5
        if bond_type == double_t:
            return 2.0
        if bond_type == triple_t:
            return 3.0
        return float(bond.GetBondTypeAsDouble())

    def _build_node_feature(self, atom: Any) -> dict[str, Any]:  # noqa: ANN401
        """Build node feature array and metadata attributes for an atom.

        Args:
            atom: RDKit atom instance.

        Returns:
            dict[str, Any]: Node attribute dictionary with ``"features"`` and metadata.

        """
        atom_idx = int(atom.GetIdx())
        atomic_num = int(atom.GetAtomicNum())
        symbol = atom.GetSymbol() if hasattr(atom, "GetSymbol") else str(atomic_num)
        is_aromatic = bool(atom.GetIsAromatic())
        formal_charge = (
            float(atom.GetFormalCharge()) if hasattr(atom, "GetFormalCharge") else 0.0
        )
        degree = float(atom.GetDegree()) if hasattr(atom, "GetDegree") else 0.0

        node_feat = np.array(
            [
                float(atomic_num),
                1.0 if is_aromatic else 0.0,
                formal_charge,
                degree,
            ],
            dtype=np.float32,
        )
        return {
            "features": node_feat,
            "atomic_num": atomic_num,
            "symbol": symbol,
            "is_aromatic": is_aromatic,
            "atom_idx": atom_idx,
        }

    def _build_edge_feature(self, bond: Any, chem_mod: Any) -> dict[str, Any]:  # noqa: ANN401
        """Build edge feature array, weight, and metadata attributes for a bond.

        Args:
            bond: RDKit bond instance.
            chem_mod: Imported ``rdkit.Chem`` module.

        Returns:
            dict[str, Any]: Edge attribute dictionary with ``"features"`` and metadata.

        """
        bond_idx = int(bond.GetIdx())
        bond_order = self._bond_order_value(bond, chem_mod)
        is_aromatic = bool(bond.GetIsAromatic())
        is_in_ring = bool(bond.IsInRing()) if hasattr(bond, "IsInRing") else False
        bond_type_name = str(bond.GetBondType())

        edge_feat = np.array(
            [
                bond_order,
                1.0 if is_aromatic else 0.0,
                1.0 if is_in_ring else 0.0,
            ],
            dtype=np.float32,
        )
        return {
            "features": edge_feat,
            "weight": bond_order,
            "bond_type": bond_type_name,
            "bond_order": bond_order,
            "is_aromatic": is_aromatic,
            "is_in_ring": is_in_ring,
            "bond_idx": bond_idx,
        }

    def mol_to_adapted_instance(
        self,
        mol: Any,  # noqa: ANN401
        smiles: str | None = None,
        source_type: str = "rdkit_mol",
        raw_instance: Any = None,  # noqa: ANN401
    ) -> AdaptedInstance:
        """Convert an RDKit ``Mol`` into an ``AdaptedInstance`` with mappings.

        Args:
            mol: Valid RDKit ``Chem.Mol`` object.
            smiles: Optional SMILES string to record in ``InstanceMapping``.
            source_type: Provenance label (``"smiles"`` or ``"rdkit_mol"``).
            raw_instance: Original input object before adaptation.

        Returns:
            AdaptedInstance: Adapted instance wrapping the built ``nx.Graph``.

        Raises:
            ImportError: If RDKit is not installed.
            ValueError: If ``mol`` is ``None``.

        """
        if mol is None:
            raise ValueError("Cannot adapt a None RDKit molecule.")

        chem = require_rdkit_chem()
        work_mol = chem.AddHs(mol) if self.include_explicit_hs else mol

        resolved_smiles = smiles
        if resolved_smiles is None:
            try:
                resolved_smiles = chem.MolToSmiles(work_mol)
            except Exception:
                resolved_smiles = None

        graph = nx.Graph(smiles=resolved_smiles)
        atom_to_node: dict[int, Any] = {}
        node_to_atom: dict[Any, int] = {}
        bond_to_edge: dict[int, EdgeKey] = {}
        edge_to_bond: dict[EdgeKey, int] = {}

        for atom in work_mol.GetAtoms():
            atom_idx = int(atom.GetIdx())
            graph.add_node(atom_idx, **self._build_node_feature(atom))
            atom_to_node[atom_idx] = atom_idx
            node_to_atom[atom_idx] = atom_idx

        for bond in work_mol.GetBonds():
            bond_idx = int(bond.GetIdx())
            u = int(bond.GetBeginAtomIdx())
            v = int(bond.GetEndAtomIdx())
            graph.add_edge(u, v, **self._build_edge_feature(bond, chem))
            edge_key: EdgeKey = (u, v)
            bond_to_edge[bond_idx] = edge_key
            edge_to_bond[edge_key] = bond_idx

        mapping = InstanceMapping(
            source_type=source_type,
            smiles=resolved_smiles,
            atom_to_node=atom_to_node,
            node_to_atom=node_to_atom,
            bond_to_edge=bond_to_edge,
            edge_to_bond=edge_to_bond,
        )
        mapping.sync_counts(graph)

        return AdaptedInstance(
            graph=graph,
            mapping=mapping,
            raw_instance=raw_instance if raw_instance is not None else mol,
        )

    def smiles_to_adapted_instance(self, smiles: str) -> AdaptedInstance:
        """Parse a SMILES string and convert it into an ``AdaptedInstance``.

        Args:
            smiles: Input SMILES string.

        Returns:
            AdaptedInstance: Adapted instance with graph, mappings, and SMILES.

        Raises:
            ImportError: If RDKit is not installed.
            ValueError: If ``smiles`` is empty or invalid.

        """
        mol = self.from_smiles(smiles)
        return self.mol_to_adapted_instance(
            mol=mol,
            smiles=smiles.strip(),
            source_type="smiles",
            raw_instance=smiles,
        )

    def from_smiles_to_nx(self, smiles: str) -> nx.Graph:
        """Parse a SMILES string directly into a NetworkX ``nx.Graph``.

        Args:
            smiles: Input SMILES string.

        Returns:
            nx.Graph: Resulting NetworkX graph.

        Raises:
            ImportError: If RDKit is not installed.
            ValueError: If ``smiles`` is empty or invalid.

        """
        return self.smiles_to_adapted_instance(smiles).graph

    def mol_to_nx(self, mol: Any) -> nx.Graph:  # noqa: ANN401
        """Convert an RDKit ``Chem.Mol`` directly into a NetworkX ``nx.Graph``.

        Args:
            mol: Valid RDKit ``Chem.Mol`` object.

        Returns:
            nx.Graph: Resulting NetworkX graph.

        Raises:
            ImportError: If RDKit is not installed.
            ValueError: If ``mol`` is ``None``.

        """
        return self.mol_to_adapted_instance(mol=mol).graph


def _ensure_default_graph_features(graph: nx.Graph) -> nx.Graph:
    """Ensure every node and edge in ``graph`` has a float32 ``features`` array.

    Args:
        graph: Input NetworkX graph instance.

    Returns:
        nx.Graph: Deep-copied graph with ``float32`` ``features`` on all elements.

    """
    ensured = copy.deepcopy(graph)

    for _, node_data in ensured.nodes(data=True):
        raw_feat = node_data.get("features")
        ensured_feat = (
            np.zeros((1,), dtype=np.float32)
            if raw_feat is None
            else np.asarray(raw_feat, dtype=np.float32)
        )
        node_data["features"] = ensured_feat

    if _is_multigraph(ensured):
        edge_data_iter = (data for _, _, _, data in ensured.edges(keys=True, data=True))
    else:
        edge_data_iter = (data for _, _, data in ensured.edges(data=True))

    for edge_data in edge_data_iter:
        raw_feat = edge_data.get("features")
        ensured_feat = (
            np.zeros((1,), dtype=np.float32)
            if raw_feat is None
            else np.asarray(raw_feat, dtype=np.float32)
        )
        edge_data["features"] = ensured_feat

    return ensured


def _is_rdkit_mol_like(obj: Any) -> bool:  # noqa: ANN401
    """Return ``True`` if ``obj`` represents an RDKit molecule instance.

    Args:
        obj: Candidate object to inspect.

    Returns:
        bool: ``True`` if ``obj`` is an RDKit ``Mol`` or exposes atom/bond APIs.

    """
    if obj is None or isinstance(obj, (nx.Graph, dict, list, tuple, str, bytes)):
        return False
    rdkit_mod = get_rdkit_module()
    if rdkit_mod is not None:
        chem_mod = getattr(rdkit_mod, "Chem", None)
        mol_cls = getattr(chem_mod, "Mol", None) if chem_mod is not None else None
        if isinstance(mol_cls, type) and isinstance(obj, mol_cls):
            return True
    return hasattr(obj, "GetAtoms") and hasattr(obj, "GetBonds")


class InstanceAdapter:
    """Normalize heterogeneous inputs into ``AdaptedInstance`` objects."""

    def __init__(self, include_explicit_hs: bool = False) -> None:
        """Initialize the instance adapter.

        Args:
            include_explicit_hs: Passed to ``MoleculeGraphAdapter`` when adapting
                SMILES strings or RDKit molecules. Defaults to ``False``.

        """
        self.molecule_adapter = MoleculeGraphAdapter(
            include_explicit_hs=include_explicit_hs
        )

    @staticmethod
    def _remap_atom_mappings(
        mapping: InstanceMapping,
        old_to_new: dict[Any, int],
    ) -> None:
        """Remap atom-node dictionaries in place after node relabeling.

        Args:
            mapping: Target ``InstanceMapping`` to update.
            old_to_new: Mapping from previous node IDs to new integer node IDs.

        """
        if not mapping.atom_to_node:
            return
        remapped_atom_to_node: dict[int, int] = {}
        remapped_node_to_atom: dict[int, int] = {}
        for atom_idx, old_node in mapping.atom_to_node.items():
            if old_node in old_to_new:
                new_node = int(old_to_new[old_node])
                remapped_atom_to_node[int(atom_idx)] = new_node
                remapped_node_to_atom[new_node] = int(atom_idx)
        mapping.atom_to_node = remapped_atom_to_node
        mapping.node_to_atom = remapped_node_to_atom

    @staticmethod
    def _clone_mapping_for_graph(
        mapping: InstanceMapping | None,
        graph: nx.Graph,
        source_type: str,
    ) -> InstanceMapping:
        """Clone an ``InstanceMapping`` and clear stale edge mappings if needed.

        Args:
            mapping: Optional existing ``InstanceMapping`` instance.
            graph: Target ``nx.Graph`` that will be finalized.
            source_type: Provenance label for the adapted instance.

        Returns:
            InstanceMapping: Safe copied mapping synchronized for ``graph``.

        """
        if mapping is None:
            return InstanceMapping(source_type=source_type)

        graph_edges = set(
            graph.edges(keys=True) if _is_multigraph(graph) else graph.edges()
        )
        edge_map_valid = (
            bool(mapping.bond_to_edge)
            and len(mapping.bond_to_edge) == graph.number_of_edges()
            and all(
                edge_key in graph_edges for edge_key in mapping.bond_to_edge.values()
            )
        )

        return InstanceMapping(
            source_type=source_type,
            smiles=mapping.smiles,
            atom_to_node=dict(mapping.atom_to_node),
            node_to_atom=dict(mapping.node_to_atom),
            bond_to_edge=dict(mapping.bond_to_edge) if edge_map_valid else {},
            edge_to_bond=dict(mapping.edge_to_bond) if edge_map_valid else {},
        )

    def _finalize_graph(
        self,
        graph: nx.Graph,
        mapping: InstanceMapping | None = None,
        source_type: str = "nx_graph",
        raw_instance: Any = None,  # noqa: ANN401
    ) -> AdaptedInstance:
        """Normalize node IDs, ensure default features, and synchronize mapping.

        Args:
            graph: Graph instance to normalize.
            mapping: Optional existing ``InstanceMapping``.
            source_type: Provenance label for the adapted instance.
            raw_instance: Original input object.

        Returns:
            AdaptedInstance: Finalized instance with normalized graph and metadata.

        """
        featured_graph = _ensure_default_graph_features(graph)
        contiguous_graph, old_to_new = to_contiguous_int_graph(featured_graph)

        active_mapping = (
            mapping if mapping is not None else InstanceMapping(source_type=source_type)
        )
        active_mapping.source_type = source_type
        self._remap_atom_mappings(active_mapping, old_to_new)
        active_mapping.sync_counts(contiguous_graph)

        return AdaptedInstance(
            graph=contiguous_graph,
            mapping=active_mapping,
            raw_instance=raw_instance,
        )

    def adapt(
        self,
        instance: Any,  # noqa: ANN401
        graph_idx: int | None = None,
    ) -> AdaptedInstance:
        """Adapt a graph, SMILES string, molecule, or graph container.

        Args:
            instance: Input object (``AdaptedInstance``, ``nx.Graph``, SMILES
                ``str``, RDKit ``Mol``, or ``GraphsTuple``-like container).
            graph_idx: Optional index when ``instance`` holds multiple graphs.

        Returns:
            AdaptedInstance: Normalized graph container.

        Raises:
            TypeError: If ``instance`` has an unsupported type.
            ValueError: If a graph container cannot produce any ``nx.Graph``.
            ImportError: If RDKit is required for SMILES/molecule inputs and missing.

        """
        if isinstance(instance, AdaptedInstance):
            safe_mapping = self._clone_mapping_for_graph(
                mapping=instance.mapping,
                graph=instance.graph,
                source_type=instance.mapping.source_type,
            )
            return self._finalize_graph(
                graph=instance.graph,
                mapping=safe_mapping,
                source_type=instance.mapping.source_type,
                raw_instance=(
                    instance.raw_instance
                    if instance.raw_instance is not None
                    else instance
                ),
            )

        if isinstance(instance, nx.Graph):
            return self._finalize_graph(
                graph=instance,
                mapping=InstanceMapping(source_type="nx_graph"),
                source_type="nx_graph",
                raw_instance=instance,
            )

        if isinstance(instance, str):
            adapted_mol = self.molecule_adapter.smiles_to_adapted_instance(instance)
            return self._finalize_graph(
                graph=adapted_mol.graph,
                mapping=adapted_mol.mapping,
                source_type="smiles",
                raw_instance=instance,
            )

        if _is_rdkit_mol_like(instance):
            adapted_mol = self.molecule_adapter.mol_to_adapted_instance(
                mol=instance,
                source_type="rdkit_mol",
                raw_instance=instance,
            )
            return self._finalize_graph(
                graph=adapted_mol.graph,
                mapping=adapted_mol.mapping,
                source_type="rdkit_mol",
                raw_instance=instance,
            )

        if is_graphs_tuple_like(instance):
            coerced_list = list(_coerce_graphs_to_nx(instance))
            if not coerced_list:
                raise ValueError(
                    "GraphsTuple-like input could not be converted into any nx.Graph."
                )
            selected_idx = 0 if graph_idx is None else int(graph_idx)
            selected_idx = max(0, min(selected_idx, len(coerced_list) - 1))
            return self._finalize_graph(
                graph=coerced_list[selected_idx],
                mapping=InstanceMapping(source_type="graphs_tuple"),
                source_type="graphs_tuple",
                raw_instance=instance,
            )

        raise TypeError(
            f"Unsupported instance type '{type(instance).__name__}'. "
            "Expected nx.Graph, SMILES str, RDKit Mol, AdaptedInstance, or GraphsTuple."
        )


def adapt_instance_to_graph(
    instance: Any,  # noqa: ANN401
    config: Any | None = None,  # noqa: ANN401
    graph_idx: int | None = None,
) -> AdaptedInstance:
    """Adapt any supported ``instance`` into an ``AdaptedInstance`` using ``config``.

    Args:
        instance: Target input instance.
        config: Optional runtime configuration object.
        graph_idx: Optional graph index override; falls back to
            ``config.reference_graph_idx`` when ``None``.

    Returns:
        AdaptedInstance: Normalized graph and mapping metadata.

    Raises:
        TypeError: If ``instance`` has an unsupported type.
        ValueError: If adaptation fails.
        ImportError: If RDKit is required and missing.

    """
    include_hs = bool(getattr(config, "include_explicit_hs", False))
    resolved_idx = (
        graph_idx
        if graph_idx is not None
        else getattr(config, "reference_graph_idx", None)
    )
    adapter = InstanceAdapter(include_explicit_hs=include_hs)
    return adapter.adapt(instance=instance, graph_idx=resolved_idx)
