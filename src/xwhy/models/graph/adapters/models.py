"""Graph model adapters for PyTorch, Graph Nets, and custom callables."""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, get_args

import networkx as nx
import numpy as np

from xwhy.core.types import BatchFormat
from xwhy.models.graph.adapters.batch_builders import (
    DEFAULT_BATCH_BUILDERS,
    BatchBuilderLike,
    DenseBatchBuilder,
    EdgeTensorBatchBuilder,
    GraphBatchBuilder,
    GraphInputSpec,
    GraphsTupleBatchBuilder,
    NetworkXBatchBuilder,
    PyGBatchBuilder,
    invoke_batch_builder,
)
from xwhy.models.graph.graph import nx_graphs_to_graphs_tuple
from xwhy.utils.graph import _try_import_module

if TYPE_CHECKING:
    pass

_DEFAULT_INFERENCE_BATCH_SIZE: int = 64

_PREDICTION_DICT_KEYS: tuple[str, ...] = (
    "predictions",
    "logits",
    "probs",
    "probabilities",
    "scores",
    "outputs",
    "globals",
    "y_pred",
)

_VALID_BATCH_FORMATS: frozenset[str] = frozenset(get_args(BatchFormat))

AdapterFactory = Callable[[Any, Any], "BaseGraphModelAdapter"]


def _to_numpy_array(value: Any) -> np.ndarray:  # noqa: ANN401
    """Convert a tensor, graph output, or array-like value into a NumPy array.

    Args:
        value: Input tensor, array, or object exposing ``detach``/``numpy``.

    Returns:
        np.ndarray: NumPy array representation of ``value``.

    """
    detach_fn = getattr(value, "detach", None)
    if callable(detach_fn):
        value = detach_fn()
        cpu_fn = getattr(value, "cpu", None)
        if callable(cpu_fn):
            value = cpu_fn()
        numpy_fn = getattr(value, "numpy", None)
        if callable(numpy_fn):
            value = numpy_fn()
    else:
        numpy_fn = getattr(value, "numpy", None)
        if callable(numpy_fn):
            value = numpy_fn()
    return np.asarray(value)


def _extract_prediction_array(
    raw_output: Any,  # noqa: ANN401
    output_key: str | None = None,
) -> np.ndarray:
    """Extract a numeric prediction array from dict, sequence, or tensor outputs.

    Args:
        raw_output: Raw model or adapter output value.
        output_key: Optional explicit dictionary key to read when ``raw_output``
            is a mapping.

    Returns:
        np.ndarray: Float64 NumPy array representing model predictions.

    Raises:
        KeyError: If ``output_key`` is specified but missing or ``None`` in a dict.
        ValueError: If a container output is a string/bytes or has no usable values.

    """
    if raw_output is None:
        return np.empty(0, dtype=np.float64)

    if isinstance(raw_output, Mapping):
        if output_key is not None:
            if output_key not in raw_output or raw_output[output_key] is None:
                available = list(raw_output.keys())
                raise KeyError(
                    f"Requested prediction_output_key '{output_key}' not found "
                    f"in model output; available keys: {available}."
                )
            return _extract_prediction_array(raw_output[output_key], output_key=None)

        for key in _PREDICTION_DICT_KEYS:
            if key in raw_output and raw_output[key] is not None:
                extracted = _extract_prediction_array(raw_output[key], output_key=None)
                if extracted.size > 0:
                    return extracted

        for val in raw_output.values():
            if val is None or isinstance(val, (str, bytes)):
                continue
            try:
                extracted = _extract_prediction_array(val, output_key=None)
                if extracted.size > 0:
                    return extracted
            except (TypeError, ValueError):
                continue
        raise ValueError(
            "Model dict output has no usable prediction values; "
            f"available keys: {list(raw_output.keys())}."
        )

    globals_val = getattr(raw_output, "globals", None)
    if globals_val is not None:
        globals_arr = _to_numpy_array(globals_val)
        if globals_arr.size > 0:
            return np.asarray(globals_arr, dtype=np.float64)

    if isinstance(raw_output, (tuple, list)):
        for item in raw_output:
            if item is None or isinstance(item, (str, bytes)):
                continue
            try:
                extracted = _extract_prediction_array(item, output_key=None)
                if extracted.size > 0:
                    return extracted
            except (TypeError, ValueError):
                continue
        raise ValueError("Model sequence output contains no valid prediction values.")

    if isinstance(raw_output, (str, bytes)):
        raise ValueError("Model output cannot be a raw string or bytes.")

    arr = _to_numpy_array(raw_output)
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    return np.asarray(arr, dtype=np.float64)


def _is_oom_error(exc: BaseException, torch_mod: Any | None = None) -> bool:  # noqa: ANN401
    """Check whether an exception indicates a CPU, CUDA, or TF out-of-memory error.

    Args:
        exc: Caught exception instance.
        torch_mod: Optional imported ``torch`` module used to check CUDA OOM.

    Returns:
        bool: ``True`` if the exception represents an out-of-memory condition.

    """
    if isinstance(exc, MemoryError):
        return True

    if torch_mod is not None:
        cuda_mod = getattr(torch_mod, "cuda", None)
        out_of_mem_cls = getattr(cuda_mod, "OutOfMemoryError", None)
        if isinstance(out_of_mem_cls, type) and isinstance(exc, out_of_mem_cls):
            return True

    tf_mod = _try_import_module("tensorflow")
    if tf_mod is not None:
        tf_errors = getattr(tf_mod, "errors", None)
        resource_exhausted_cls = getattr(tf_errors, "ResourceExhaustedError", None)
        if isinstance(resource_exhausted_cls, type) and isinstance(
            exc, resource_exhausted_cls
        ):
            return True

    msg = str(exc).lower()
    return "out of memory" in msg or "oom" in msg or "resource exhausted" in msg


def _accepts_positional_arg_count(callable_obj: Any, count: int) -> bool:  # noqa: ANN401
    """Check whether ``callable_obj`` can accept ``count`` positional arguments.

    Args:
        callable_obj: Target callable or module to inspect.
        count: Desired positional argument count.

    Returns:
        bool: ``True`` if inspection succeeds and ``count`` fits, else ``False``.

    """
    target: Any = callable_obj
    forward_fn = getattr(callable_obj, "forward", None)
    if callable(forward_fn) and not isinstance(callable_obj, type):
        target = forward_fn

    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return False

    positional_params = [
        param
        for param in sig.parameters.values()
        if param.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    has_var_positional = any(
        param.kind == inspect.Parameter.VAR_POSITIONAL
        for param in sig.parameters.values()
    )
    if has_var_positional:
        return True

    required_count = sum(
        1 for param in positional_params if param.default is inspect.Parameter.empty
    )
    return required_count <= count <= len(positional_params)


def _with_device_fallback(spec: GraphInputSpec, device: str | None) -> GraphInputSpec:
    """Return ``spec`` with ``device`` populated when ``spec.device`` is ``None``.

    Args:
        spec: Existing ``GraphInputSpec`` instance.
        device: Optional fallback device identifier.

    Returns:
        GraphInputSpec: Spec with resolved device metadata.

    """
    if spec.device is not None or device is None:
        return spec
    return GraphInputSpec(
        format=spec.format,
        include_edge_attr=spec.include_edge_attr,
        add_self_loops=spec.add_self_loops,
        directed=spec.directed,
        node_feature_key=spec.node_feature_key,
        edge_feature_key=spec.edge_feature_key,
        device=device,
        extra=dict(spec.extra),
    )


def _coerce_input_spec(
    spec: GraphInputSpec | BatchFormat | Mapping[str, Any] | None,
    device: str | None = None,
) -> GraphInputSpec:
    """Coerce a spec instance, format literal, or mapping into ``GraphInputSpec``.

    Args:
        spec: Existing ``GraphInputSpec``, ``BatchFormat`` string, dict, or ``None``.
        device: Optional fallback device when ``spec.device`` is unset.

    Returns:
        GraphInputSpec: Normalized input specification.

    Raises:
        ValueError: If ``spec`` is a string not in ``_VALID_BATCH_FORMATS``.

    """
    if isinstance(spec, GraphInputSpec):
        return _with_device_fallback(spec, device=device)

    if isinstance(spec, str):
        normalized = spec.strip().lower()
        if normalized not in _VALID_BATCH_FORMATS:
            raise ValueError(
                f"Invalid input_spec format '{spec}'. Expected one of "
                f"{sorted(_VALID_BATCH_FORMATS)}."
            )
        return GraphInputSpec(format=normalized, device=device)  # type: ignore[arg-type]

    if isinstance(spec, Mapping):
        kwargs = dict(spec)
        if "device" not in kwargs or kwargs["device"] is None:
            kwargs["device"] = device
        return GraphInputSpec(**kwargs)

    return GraphInputSpec(device=device)


def _get_model_adapter_config_cls() -> type[Any]:
    """Lazily import ``ModelAdapterConfig`` to avoid circular imports."""
    from xwhy.core.config import ModelAdapterConfig

    return ModelAdapterConfig


def _extract_adapter_config(config: Any) -> Any:  # noqa: ANN401
    """Extract a normalized ``ModelAdapterConfig`` from ``config``.

    Args:
        config: Configuration object or mapping.

    Returns:
        ModelAdapterConfig: Consolidated adapter configuration.

    """
    config_cls = _get_model_adapter_config_cls()
    if isinstance(config, config_cls):
        return config

    resolver = getattr(config, "resolved_model_adapter", None)
    if callable(resolver):
        resolved = resolver()
        if isinstance(resolved, config_cls):
            return resolved

    nested = getattr(config, "model_adapter", None)
    if isinstance(nested, config_cls):
        return nested
    if isinstance(nested, Mapping):
        return config_cls(**dict(nested))
    return config_cls()


class BaseGraphModelAdapter(ABC):
    """Abstract base adapter that decouples graph model backends from explainers."""

    def __init__(
        self,
        model: Any,  # noqa: ANN401
        batch_size: int | None = None,
        output_key: str | None = None,
        reference_idx: int | None = None,
        device: str | None = None,
        input_spec: GraphInputSpec | BatchFormat | Mapping[str, Any] | None = None,
        batch_builder: BatchBuilderLike | None = None,
        builder_name: str | None = None,
    ) -> None:
        """Initialize the graph model adapter.

        Args:
            model: Underlying graph model instance or prediction callable.
            batch_size: Optional positive inference batch size override.
            output_key: Optional dictionary key for mapping-based model outputs.
            reference_idx: Optional index of the reference graph used to infer
                the target class when ``target_class_idx`` is ``None``.
            device: Optional target execution device such as ``"cpu"`` or ``"cuda"``.
            input_spec: Optional ``GraphInputSpec``, ``BatchFormat``, or mapping.
            batch_builder: Optional custom ``GraphBatchBuilder`` or callable.
            builder_name: Optional registered batch-builder name.

        Raises:
            ValueError: If ``batch_size`` is provided and ``<= 0``.

        """
        if batch_size is not None and int(batch_size) <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        self.model = model
        self.batch_size = int(batch_size) if batch_size is not None else None
        self.output_key = output_key
        self.reference_idx = reference_idx
        self.device = device
        self.input_spec: GraphInputSpec = _coerce_input_spec(input_spec, device=device)
        self.batch_builder: BatchBuilderLike | None = batch_builder
        self.builder_name: str | None = builder_name

    def build_batch(self, graphs: Sequence[nx.Graph]) -> Any:  # noqa: ANN401
        """Collate ``graphs`` according to builder, name, model hook, or spec.

        Args:
            graphs: Non-empty sequence of NetworkX graphs.

        Returns:
            Any: Model-ready batch payload.

        """
        if self.batch_builder is not None:
            return invoke_batch_builder(
                builder=self.batch_builder,
                graphs=graphs,
                spec=self.input_spec,
                device=self.device,
            )

        model_builder = getattr(self.model, "build_batch", None)
        if callable(model_builder):
            built = model_builder(graphs)
            if isinstance(built, Mapping):
                return dict(built)
            return {"batch_payload": built, "graphs": list(graphs)}

        resolved = DEFAULT_BATCH_BUILDERS.resolve(
            model=self.model,
            spec=self.input_spec,
            builder_name=self.builder_name,
        )
        return invoke_batch_builder(
            builder=resolved,
            graphs=graphs,
            spec=self.input_spec,
            device=self.device,
        )

    def _forward_payload(self, payload: Any) -> Any:  # noqa: ANN401
        """Execute a collated payload on ``self.model`` (Level-3 extension hook).

        Args:
            payload: Payload returned by :meth:`build_batch`.

        Returns:
            Any: Raw model output before array extraction.

        """
        predict_graphs_fn = getattr(self.model, "predict_graphs", None)
        if (
            callable(predict_graphs_fn)
            and isinstance(payload, Mapping)
            and "graphs" in payload
        ):
            return predict_graphs_fn(payload["graphs"])

        if isinstance(payload, Mapping):
            if "batch_payload" in payload:
                return self.model(payload["batch_payload"])
            if all(k in payload for k in ("x_dense", "adj", "mask")) and (
                _accepts_positional_arg_count(self.model, 3)
            ):
                return self.model(payload["x_dense"], payload["adj"], payload["mask"])
            if all(k in payload for k in ("x", "batch")) and (
                _accepts_positional_arg_count(self.model, 2)
            ):
                return self.model(payload["x"], payload["batch"])
            if "graphs" in payload:
                return self.model(payload["graphs"])

        return self.model(payload)

    @abstractmethod
    def _predict_batch_raw(self, graphs: Sequence[nx.Graph]) -> np.ndarray:
        """Run raw model inference on a sequence of NetworkX graphs.

        Args:
            graphs: Non-empty sequence of NetworkX graphs to evaluate.

        Returns:
            np.ndarray: Raw prediction array of shape ``(N,)`` or ``(N, C)``.

        Raises:
            NotImplementedError: Always raised by the abstract base class.

        """
        raise NotImplementedError

    @staticmethod
    def _resolve_class_column(
        preds_arr: np.ndarray,
        target_class_idx: int | None = None,
        reference_idx: int | None = None,
    ) -> int:
        """Resolve the target class column index for a 2-D prediction array.

        Args:
            preds_arr: 2-D prediction array of shape ``(N, C)`` with ``C > 1``.
            target_class_idx: Explicit target class index if provided.
            reference_idx: Optional reference row index used to select ``argmax``
                when ``target_class_idx`` is ``None``.

        Returns:
            int: Clamped class column index in ``[0, C - 1]``.

        """
        num_classes = int(preds_arr.shape[1])
        if target_class_idx is not None:
            return max(0, min(int(target_class_idx), num_classes - 1))

        row_idx = 0 if reference_idx is None else int(reference_idx)
        row_idx = max(0, min(row_idx, int(preds_arr.shape[0]) - 1))
        return int(np.argmax(preds_arr[row_idx]))

    @staticmethod
    def _normalize_predictions(
        raw_preds: Any,  # noqa: ANN401
        target_class_idx: int | None = None,
        output_key: str | None = None,
        reference_idx: int | None = None,
    ) -> np.ndarray:
        """Normalize raw model predictions into a 1-D ``float64`` NumPy array.

        Args:
            raw_preds: Raw prediction output from a model or adapter.
            target_class_idx: Optional target class index for multi-class outputs.
            output_key: Optional dictionary key for extracting predictions.
            reference_idx: Optional index of the unperturbed reference graph.

        Returns:
            np.ndarray: 1-D ``float64`` prediction array of length ``N``.

        """
        extracted = _extract_prediction_array(raw_preds, output_key=output_key)
        preds_arr = np.asarray(extracted, dtype=np.float64)
        if preds_arr.size == 0:
            return np.empty(0, dtype=np.float64)

        if preds_arr.ndim > 1 and preds_arr.shape[1] > 1:
            col_idx = BaseGraphModelAdapter._resolve_class_column(
                preds_arr=preds_arr,
                target_class_idx=target_class_idx,
                reference_idx=reference_idx,
            )
            return preds_arr[:, col_idx].ravel()

        return preds_arr.ravel()

    def _predict_chunk_with_oom_guard(
        self,
        chunk_graphs: Sequence[nx.Graph],
        initial_chunk_size: int,
    ) -> np.ndarray:
        """Evaluate a graph chunk and halve batch size automatically on OOM errors.

        Args:
            chunk_graphs: Sequence of NetworkX graphs in the current chunk.
            initial_chunk_size: Starting sub-batch size for inference.

        Returns:
            np.ndarray: Combined raw predictions for ``chunk_graphs``.

        Raises:
            Exception: Re-raises non-OOM errors or OOM errors at chunk size ``1``.

        """
        torch_mod = _try_import_module("torch")
        current_size = max(1, int(initial_chunk_size))

        while True:
            try:
                if len(chunk_graphs) <= current_size:
                    return np.asarray(self._predict_batch_raw(chunk_graphs))

                sub_chunks: list[np.ndarray] = []
                for start in range(0, len(chunk_graphs), current_size):
                    sub_batch = chunk_graphs[start : start + current_size]
                    sub_chunks.append(np.asarray(self._predict_batch_raw(sub_batch)))
                return (
                    sub_chunks[0]
                    if len(sub_chunks) == 1
                    else np.concatenate(sub_chunks, axis=0)
                )
            except Exception as exc:
                if current_size <= 1 or not _is_oom_error(exc, torch_mod):
                    raise
                current_size = max(1, current_size // 2)
                cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod else None
                if (
                    cuda_mod is not None
                    and callable(getattr(cuda_mod, "is_available", None))
                    and cuda_mod.is_available()
                ):
                    empty_cache = getattr(cuda_mod, "empty_cache", None)
                    if callable(empty_cache):
                        empty_cache()

    def predict(
        self,
        graphs: Sequence[nx.Graph],
        target_class_idx: int | None = None,
        reference_idx: int | None = None,
    ) -> np.ndarray:
        """Predict scalar target values for a sequence of NetworkX graphs.

        Args:
            graphs: Sequence of NetworkX graphs to score.
            target_class_idx: Optional class index for multi-class outputs.
            reference_idx: Optional index of the reference graph in ``graphs``.

        Returns:
            np.ndarray: 1-D ``float64`` array of scores with one value per graph.

        """
        num_graphs = len(graphs)
        if num_graphs == 0:
            return np.empty(0, dtype=np.float64)

        effective_ref_idx = (
            reference_idx if reference_idx is not None else self.reference_idx
        )
        step = (
            _DEFAULT_INFERENCE_BATCH_SIZE
            if self.batch_size is None
            else max(1, int(self.batch_size))
        )
        chunks: list[np.ndarray] = []

        for start in range(0, num_graphs, step):
            batch_graphs = graphs[start : start + step]
            raw_chunk = self._predict_chunk_with_oom_guard(
                chunk_graphs=batch_graphs,
                initial_chunk_size=step,
            )
            arr_chunk = np.asarray(raw_chunk)
            if arr_chunk.ndim == 0:
                arr_chunk = arr_chunk.reshape(1)
            chunks.append(arr_chunk)

        combined_raw = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
        return self._normalize_predictions(
            combined_raw,
            target_class_idx=target_class_idx,
            output_key=self.output_key,
            reference_idx=effective_ref_idx,
        )


class GraphNetsModelAdapter(BaseGraphModelAdapter):
    """Adapter for ``graph_nets`` and TensorFlow/Sonnet graph models."""

    def __init__(
        self,
        model: Any,  # noqa: ANN401
        batch_size: int | None = None,
        output_key: str | None = None,
        reference_idx: int | None = None,
        device: str | None = None,
        input_spec: GraphInputSpec | BatchFormat | Mapping[str, Any] | None = None,
        batch_builder: BatchBuilderLike | None = None,
        builder_name: str | None = None,
    ) -> None:
        """Initialize the GraphNets adapter with ``graphs_tuple`` default spec.

        Args:
            model: GraphNets or TensorFlow model instance.
            batch_size: Optional positive inference batch size override.
            output_key: Optional output dictionary key.
            reference_idx: Optional reference graph index.
            device: Optional target execution device.
            input_spec: Optional input specification override.
            batch_builder: Optional custom batch builder.
            builder_name: Optional registered batch-builder name.

        """
        resolved_spec = (
            GraphInputSpec(format="graphs_tuple", device=device)
            if input_spec is None
            else _coerce_input_spec(input_spec, device=device)
        )
        super().__init__(
            model=model,
            batch_size=batch_size,
            output_key=output_key,
            reference_idx=reference_idx,
            device=device,
            input_spec=resolved_spec,
            batch_builder=batch_builder,
            builder_name=builder_name,
        )

    def _predict_batch_raw(self, graphs: Sequence[nx.Graph]) -> np.ndarray:
        """Convert NetworkX graphs to a ``GraphsTuple`` and run model inference.

        Args:
            graphs: Non-empty sequence of NetworkX graphs.

        Returns:
            np.ndarray: Extracted prediction array from the model output.

        """
        payload = self.build_batch(graphs)
        graphs_tuple = (
            payload
            if not isinstance(payload, Mapping)
            else payload.get(
                "batch_payload", nx_graphs_to_graphs_tuple(graphs, as_tf=False)
            )
        )
        predict_fn = getattr(self.model, "predict", None)
        raw_out = (
            predict_fn(graphs_tuple)
            if callable(predict_fn)
            else self._forward_payload(graphs_tuple)
        )
        return _extract_prediction_array(raw_out, output_key=self.output_key)


class PyTorchModelAdapter(BaseGraphModelAdapter):
    """Adapter for PyTorch, dense adjacency GNNs, MPNN/GAT, and PyG models."""

    def __init__(
        self,
        model: Any,  # noqa: ANN401
        batch_size: int | None = None,
        output_key: str | None = None,
        reference_idx: int | None = None,
        device: str | None = None,
        input_spec: GraphInputSpec | BatchFormat | Mapping[str, Any] | None = None,
        batch_builder: BatchBuilderLike | None = None,
        builder_name: str | None = None,
    ) -> None:
        """Initialize the PyTorch model adapter.

        Args:
            model: PyTorch ``nn.Module`` instance.
            batch_size: Optional positive inference batch size override.
            output_key: Optional output dictionary key.
            reference_idx: Optional reference graph index.
            device: Optional target execution device.
            input_spec: Optional input specification override.
            batch_builder: Optional custom batch builder.
            builder_name: Optional registered batch-builder name.

        """
        super().__init__(
            model=model,
            batch_size=batch_size,
            output_key=output_key,
            reference_idx=reference_idx,
            device=device,
            input_spec=input_spec,
            batch_builder=batch_builder,
            builder_name=builder_name,
        )
        self._prepared_device: Any = None

    def _resolve_device(self, torch_mod: Any) -> Any:  # noqa: ANN401
        """Resolve the target PyTorch device for inference.

        Args:
            torch_mod: Imported ``torch`` module.

        Returns:
            Any: Resolved ``torch.device`` instance.

        """
        if self.device is not None:
            return torch_mod.device(self.device)
        cuda_mod = getattr(torch_mod, "cuda", None)
        is_available = getattr(cuda_mod, "is_available", None)
        if cuda_mod is not None and callable(is_available) and is_available():
            return torch_mod.device("cuda")
        return torch_mod.device("cpu")

    def _prepare_model_for_eval(self, torch_mod: Any) -> Any:  # noqa: ANN401
        """Move model to target device once and put it into evaluation mode.

        Args:
            torch_mod: Imported ``torch`` module.

        Returns:
            Any: Resolved ``torch.device`` instance.

        """
        target_device = self._resolve_device(torch_mod)
        if self._prepared_device != target_device:
            to_fn = getattr(self.model, "to", None)
            if callable(to_fn):
                self.model = to_fn(target_device)
            self._prepared_device = target_device

        eval_fn = getattr(self.model, "eval", None)
        if callable(eval_fn):
            eval_fn()
        return target_device

    def _build_pytorch_inputs(
        self,
        graphs: Sequence[nx.Graph],
        torch_mod: Any,  # noqa: ANN401
        target_device: Any,  # noqa: ANN401
    ) -> dict[str, Any]:
        """Build PyG-style, edge-aware COO, and dense padded tensors from graphs.

        Args:
            graphs: Non-empty sequence of NetworkX graphs.
            torch_mod: Imported ``torch`` module.
            target_device: Target ``torch.device`` for created tensors.

        Returns:
            dict[str, Any]: Payload mapping for model execution.

        """
        del torch_mod, target_device
        built = self.build_batch(graphs)
        if isinstance(built, dict):
            return built
        if isinstance(built, Mapping):
            return dict(built)
        return {"batch_payload": built, "graphs": list(graphs)}

    def _predict_batch_raw(self, graphs: Sequence[nx.Graph]) -> np.ndarray:
        """Run PyTorch model inference under ``torch.no_grad()``.

        Args:
            graphs: Non-empty sequence of NetworkX graphs.

        Returns:
            np.ndarray: Extracted prediction array from the model output.

        Raises:
            ImportError: If ``torch`` is not installed in the environment.

        """
        torch_mod = _try_import_module("torch")
        if torch_mod is None:
            raise ImportError(
                "PyTorch is required to run PyTorchModelAdapter. "
                "Install it with `pip install torch`."
            )

        target_device = self._prepare_model_for_eval(torch_mod)
        batch_payload = self._build_pytorch_inputs(graphs, torch_mod, target_device)

        with torch_mod.no_grad():
            raw_out = self._forward_payload(batch_payload)

        return _extract_prediction_array(raw_out, output_key=self.output_key)


class CallableModelAdapter(BaseGraphModelAdapter):
    """Adapter for user-supplied prediction callables or functions."""

    def _predict_batch_raw(self, graphs: Sequence[nx.Graph]) -> np.ndarray:
        """Invoke a custom prediction callable on a batch or per graph.

        Args:
            graphs: Non-empty sequence of NetworkX graphs.

        Returns:
            np.ndarray: Combined prediction array across ``graphs``.

        Raises:
            TypeError: If ``self.model`` is not callable.

        """
        if not callable(self.model):
            raise TypeError(
                f"Expected a callable model for CallableModelAdapter, "
                f"got {type(self.model).__name__}."
            )

        model_fn: Callable[[Any], Any] = self.model
        if _accepts_positional_arg_count(model_fn, 1):
            payload = (
                self.build_batch(graphs)
                if (self.batch_builder is not None or self.builder_name is not None)
                else graphs
            )
            raw_out = model_fn(payload)
            return _extract_prediction_array(raw_out, output_key=self.output_key)

        per_graph_arrays: list[np.ndarray] = []
        for graph in graphs:
            arr = np.atleast_1d(
                _extract_prediction_array(model_fn(graph), output_key=self.output_key)
            )
            if arr.size > 0:
                per_graph_arrays.append(arr)
        if not per_graph_arrays:
            return np.empty(0, dtype=np.float64)
        return np.concatenate(per_graph_arrays, axis=0)


class AdapterRegistry:
    """Registry mapping model classes to custom ``BaseGraphModelAdapter`` factories."""

    def __init__(self) -> None:
        """Initialize an empty adapter factory registry."""
        self._factories: dict[type[Any], AdapterFactory] = {}

    def register(self, model_type: type[Any], factory: AdapterFactory) -> None:
        """Register an adapter factory for ``model_type``.

        Args:
            model_type: Model class or base class.
            factory: Callable ``(model, config) -> BaseGraphModelAdapter``.

        """
        self._factories[model_type] = factory

    def resolve(self, model: Any, config: Any) -> BaseGraphModelAdapter | None:  # noqa: ANN401
        """Resolve a registered adapter for ``model`` if one exists.

        Args:
            model: Target model instance.
            config: Runtime configuration object.

        Returns:
            BaseGraphModelAdapter | None: Adapter instance or ``None``.

        """
        if model is None:
            return None
        for cls in type(model).__mro__:
            factory = self._factories.get(cls)
            if factory is not None:
                return factory(model, config)
        return None


DEFAULT_ADAPTER_REGISTRY = AdapterRegistry()


def _resolve_model_adapter(model: Any, config: Any) -> BaseGraphModelAdapter:  # noqa: ANN401
    """Resolve or infer a concrete ``BaseGraphModelAdapter`` for ``model``.

    Args:
        model: Model instance, callable, or existing ``BaseGraphModelAdapter``.
        config: Runtime configuration object carrying ``model_adapter`` and ``device``.

    Returns:
        BaseGraphModelAdapter: Concrete adapter instance wrapping ``model``.

    Raises:
        TypeError: If ``model`` cannot be matched to any supported adapter.

    """
    adapter_cfg = _extract_adapter_config(config)
    config_device = getattr(config, "device", None)
    resolved_device = str(config_device) if config_device is not None else None

    if isinstance(model, BaseGraphModelAdapter):
        if model.batch_size is None and adapter_cfg.batch_size is not None:
            model.batch_size = int(adapter_cfg.batch_size)
        if model.output_key is None and adapter_cfg.output_key is not None:
            model.output_key = adapter_cfg.output_key
        if model.reference_idx is None and adapter_cfg.reference_idx is not None:
            model.reference_idx = int(adapter_cfg.reference_idx)
        if model.device is None and resolved_device is not None:
            model.device = resolved_device
        if adapter_cfg.input_spec is not None and model.input_spec == GraphInputSpec():
            model.input_spec = _coerce_input_spec(
                adapter_cfg.input_spec, device=model.device
            )
        elif model.input_spec.device is None and model.device is not None:
            model.input_spec = _with_device_fallback(model.input_spec, model.device)
        if model.builder_name is None and adapter_cfg.builder_name is not None:
            model.builder_name = adapter_cfg.builder_name
        return model

    registered = DEFAULT_ADAPTER_REGISTRY.resolve(model=model, config=config)
    if registered is not None:
        return registered

    torch_mod = _try_import_module("torch")
    nn_mod = getattr(torch_mod, "nn", None) if torch_mod is not None else None
    module_cls = getattr(nn_mod, "Module", None) if nn_mod is not None else None
    is_torch_module = isinstance(module_cls, type) and isinstance(model, module_cls)

    if is_torch_module:
        return PyTorchModelAdapter(
            model=model,
            batch_size=adapter_cfg.batch_size,
            output_key=adapter_cfg.output_key,
            reference_idx=adapter_cfg.reference_idx,
            device=resolved_device,
            input_spec=adapter_cfg.input_spec,
            builder_name=adapter_cfg.builder_name,
        )

    has_tf_or_gn_attrs = hasattr(model, "_modules") or hasattr(model, "variables")
    if callable(model) and not has_tf_or_gn_attrs:
        return CallableModelAdapter(
            model=model,
            batch_size=adapter_cfg.batch_size,
            output_key=adapter_cfg.output_key,
            reference_idx=adapter_cfg.reference_idx,
            device=resolved_device,
            input_spec=adapter_cfg.input_spec,
            builder_name=adapter_cfg.builder_name,
        )

    if callable(getattr(model, "predict", None)) or hasattr(model, "graphs"):
        return GraphNetsModelAdapter(
            model=model,
            batch_size=adapter_cfg.batch_size,
            output_key=adapter_cfg.output_key,
            reference_idx=adapter_cfg.reference_idx,
            device=resolved_device,
            input_spec=adapter_cfg.input_spec,
            builder_name=adapter_cfg.builder_name,
        )

    raise TypeError(
        f"Cannot resolve a BaseGraphModelAdapter for model of type "
        f"'{type(model).__name__}'. Wrap it in a BaseGraphModelAdapter subclass, "
        "CallableModelAdapter, or register a factory in DEFAULT_ADAPTER_REGISTRY."
    )


__all__ = [
    "DEFAULT_ADAPTER_REGISTRY",
    "DEFAULT_BATCH_BUILDERS",
    "AdapterFactory",
    "AdapterRegistry",
    "BaseGraphModelAdapter",
    "BatchBuilderLike",
    "CallableModelAdapter",
    "DenseBatchBuilder",
    "EdgeTensorBatchBuilder",
    "GraphBatchBuilder",
    "GraphInputSpec",
    "GraphNetsModelAdapter",
    "GraphsTupleBatchBuilder",
    "NetworkXBatchBuilder",
    "PyGBatchBuilder",
    "PyTorchModelAdapter",
    "_extract_prediction_array",
    "_is_oom_error",
    "_resolve_model_adapter",
    "_to_numpy_array",
]
