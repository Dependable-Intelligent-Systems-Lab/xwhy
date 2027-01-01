"""Graph model and instance adapters for PyTorch, Graph Nets, and callables."""

from __future__ import annotations

from xwhy.models.graph.adapters.instance import (
    AdaptedInstance,
    InstanceAdapter,
    InstanceMapping,
    MoleculeGraphAdapter,
    adapt_instance_to_graph,
    get_rdkit_module,
    require_rdkit_chem,
)
from xwhy.models.graph.adapters.models import (
    BaseGraphModelAdapter,
    CallableModelAdapter,
    GraphNetsModelAdapter,
    PyTorchModelAdapter,
    _resolve_model_adapter,
)

__all__ = [
    "AdaptedInstance",
    "BaseGraphModelAdapter",
    "CallableModelAdapter",
    "GraphNetsModelAdapter",
    "InstanceAdapter",
    "InstanceMapping",
    "MoleculeGraphAdapter",
    "PyTorchModelAdapter",
    "_resolve_model_adapter",
    "adapt_instance_to_graph",
    "get_rdkit_module",
    "require_rdkit_chem",
]
