"""Graph topology, attribution, evaluation, and structural plots."""

from __future__ import annotations

import contextlib
import io
import math
import re
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import ScalarFormatter
from PIL import Image
from scipy.ndimage import gaussian_filter

from xwhy.core.result import GraphXWhyResult
from xwhy.logger import logger
from xwhy.models.graph.adapters.instance import (
    AdaptedInstance,
    InstanceMapping,
    MoleculeGraphAdapter,
    get_rdkit_module,
    require_rdkit_chem,
)
from xwhy.utils.graph import (
    _is_directed,
    _is_multigraph,
    is_regression_task,
    reduce_attribution,
)

__all__ = [
    "plot_attribution_consistency_variance",
    "plot_attribution_distribution_shift",
    "plot_attribution_fidelity",
    "plot_attribution_stability_jaccard",
    "plot_chemical_explanation",
    "plot_faithfulness_comparison",
    "plot_graphs_by_class",
    "plot_graphs_by_prediction_accuracy",
    "plot_networkx_graphs",
    "plot_structural_explainability",
    "plot_structural_perturbation_preview",
    "visualize_graph_explainability",
    "visualize_ground_truth_vs_prediction",
]

EdgeKey = tuple[Any, ...]

_CHEM_SMILES_TOKEN_RE = re.compile(
    r"\[[^\]]+\]"
    r"|Cl|Br|Si|Se|Te"
    r"|%[0-9]{2}"
    r"|[BCNOPSFIbcnops]"
    r"|[0-9]"
    r"|[=#:/\\.-]"
    r"|[()]"
    r"|\S"
)


@dataclass(frozen=True)
class _ChemicalPlotContext:
    """Validated molecular context resolved from a ``GraphXWhyResult``.

    Attributes:
        mol: RDKit molecule with 2-D conformer coordinates.
        smiles: Normalized SMILES string associated with the molecule.
        graph: Collapsed NetworkX graph representation.
        mapping: Optional instance mapping linking atoms to graph nodes.
        atom_scores: Sanitized 1-D array of atom attribution weights.
        bond_scores: Sanitized 1-D array of bond attribution weights.

    """

    mol: Any
    smiles: str
    graph: nx.Graph
    mapping: InstanceMapping | None
    atom_scores: np.ndarray
    bond_scores: np.ndarray


@dataclass
class _ChemicalTokenScore:
    """Aligned SMILES token, category, and attribution weight.

    Attributes:
        token: Raw SMILES token string.
        kind: Token category (``"atom"``, ``"bond"``, ``"ring"``, ``"branch"``,
            or ``"other"``).
        score: Attribution weight aligned to the token.
        atom_idx: Optional score/node index when the token maps to an atom.
        mol_atom_idx: Optional RDKit atom index in ``ctx.mol`` space.

    """

    token: str
    kind: str
    score: float = 0.0
    atom_idx: int | None = None
    mol_atom_idx: int | None = None


def _edge_draw_style_kwargs(graph: nx.Graph) -> dict[str, Any]:
    """Build direction-aware NetworkX edge kwargs to avoid LineCollection warnings.

    Args:
        graph: Target NetworkX graph instance.

    Returns:
        dict[str, Any]: Keyword arguments for ``nx.draw_networkx_edges``.

    """
    is_directed = graph.is_directed()
    if is_directed:
        return {
            "arrows": True,
            "arrowstyle": "-|>",
            "arrowsize": 12,
            "connectionstyle": "arc3, rad=0.15",
        }
    return {"arrows": False}


def _get_ordered_nodes_and_edges(graph: nx.Graph) -> tuple[list[Any], list[EdgeKey]]:
    """Return deterministic ordered nodes and edge tuples for a NetworkX graph.

    Args:
        graph: Input NetworkX graph instance.

    Returns:
        tuple[list[Any], list[EdgeKey]]: Ordered node list and edge key list.

    """
    ordered_nodes = list(graph.nodes())
    if _is_multigraph(graph):
        ordered_edges = list(graph.edges(keys=True, data=False))
    else:
        ordered_edges = list(graph.edges(data=False))
    return ordered_nodes, ordered_edges


def _sanitize_viz_weights(
    weights: Sequence[float] | None,
    expected_len: int,
    fallback_val: float = 0.0,
) -> np.ndarray | None:
    """Convert weights into a finite 1-D ``float64`` array of ``expected_len``.

    Args:
        weights: Optional sequence of numeric weights.
        expected_len: Expected length matching graph nodes or edges.
        fallback_val: Value used for non-finite entries or missing elements.

    Returns:
        np.ndarray | None: Aligned 1-D array or ``None`` when unavailable.

    """
    if weights is None or expected_len <= 0:
        return None
    arr = np.asarray(weights, dtype=np.float64).ravel()
    if arr.size == 0:
        return None
    clean = np.nan_to_num(
        arr,
        nan=fallback_val,
        posinf=fallback_val,
        neginf=fallback_val,
    )
    if clean.size == expected_len:
        return clean
    aligned = np.full(expected_len, fallback_val, dtype=np.float64)
    copy_len = min(clean.size, expected_len)
    aligned[:copy_len] = clean[:copy_len]
    return aligned


def _normalize_viz_scores(
    values: np.ndarray,
    constant_fill: float = 0.5,
) -> np.ndarray:
    """Normalize 1-D scores safely into ``[0.0, 1.0]``.

    Args:
        values: Input numeric score array.
        constant_fill: Fill value when all scores are constant or non-finite.

    Returns:
        np.ndarray: Normalized 1-D ``float64`` array in ``[0.0, 1.0]``.

    """
    arr = np.nan_to_num(
        np.asarray(values, dtype=np.float64).ravel(),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    v_min = float(np.min(arr))
    v_max = float(np.max(arr))
    span = v_max - v_min
    if not math.isfinite(span) or span <= 1e-12:
        return np.full(arr.shape, float(constant_fill), dtype=np.float64)
    normed = (arr - v_min) / span
    return np.clip(np.nan_to_num(normed, nan=constant_fill), 0.0, 1.0)


def _compute_shifted_color_bounds(values: np.ndarray) -> tuple[float, float]:
    """Compute ``(vmin, vmax)`` with a slight lower margin so zero stays visible.

    Args:
        values: Sanitized 1-D array of node or edge weights.

    Returns:
        tuple[float, float]: Lower and upper colormap bounds.

    """
    v_min = float(np.min(values))
    v_max = float(np.max(values))
    span = v_max - v_min
    if not math.isfinite(span) or span <= 1e-12:
        v_min = 0.0
        v_max = 1.0
        span = 1.0
    return v_min - 0.2 * abs(span), v_max


def _save_and_finalize_figure(
    fig: Any,  # noqa: ANN401
    save_path: str | Path | None = None,
    show_plot: bool = True,
    log_message: str | None = None,
) -> None:
    """Save a Matplotlib figure to disk and show or close it.

    Args:
        fig: Matplotlib figure instance to export and finalize.
        save_path: Optional output file path.
        show_plot: If ``True``, display the figure interactively; otherwise close it.
        log_message: Optional log text emitted after saving.

    """
    if save_path is not None:
        out_path = Path(save_path)
        if str(out_path.parent) not in ("", "."):
            out_path.parent.mkdir(parents=True, exist_ok=True)
        ext = out_path.suffix.lstrip(".").lower()
        fmt = ext if ext else "svg"
        fig.savefig(str(out_path), format=fmt, bbox_inches="tight")
        if log_message:
            logger.info(log_message)

    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def _append_path_suffix(save_path: str | Path, suffix: str) -> str:
    """Insert a filename suffix before the file extension.

    Args:
        save_path: Base output file path.
        suffix: Suffix appended to the stem (e.g., ``"_class_0"``).

    Returns:
        str: Formatted file path string.

    """
    path_obj = Path(save_path)
    if path_obj.suffix:
        return str(path_obj.with_name(f"{path_obj.stem}{suffix}{path_obj.suffix}"))
    return f"{save_path}{suffix}"


def _coerce_integer_labels(labels: Sequence[int | float]) -> np.ndarray:
    """Convert whole-valued float labels into integer labels when applicable.

    Args:
        labels: Sequence of numeric class labels.

    Returns:
        np.ndarray: 1-D label array.

    """
    arr = np.asarray(labels).ravel()
    if np.issubdtype(arr.dtype, np.floating) and np.all(np.isclose(arr, np.round(arr))):
        return np.round(arr).astype(int)
    return arr


def _group_prediction_quadrants(
    graphs: Sequence[nx.Graph],
    true_arr: np.ndarray,
    preds_arr: np.ndarray,
    threshold: float,
) -> tuple[dict[str, list[nx.Graph]], list[tuple[str, str, str]]]:
    """Group graphs into binary confusion quadrants or multi-class correctness groups.

    Args:
        graphs: Sequence of input NetworkX graphs.
        true_arr: 1-D ground-truth label array.
        preds_arr: Raw model prediction array.
        threshold: Decision threshold for binary score predictions.

    Returns:
        tuple[dict[str, list[nx.Graph]], list[tuple[str, str, str]]]: Grouped
            graphs and ordered ``(key, hex_color, display_name)`` specs.

    """
    unique_classes = np.unique(true_arr)
    is_binary = len(unique_classes) <= 2 and (
        preds_arr.ndim == 1 or preds_arr.shape[1] == 1
    )

    if is_binary:
        binary_preds = (preds_arr.ravel() >= threshold).astype(int)
        quadrants: dict[str, list[nx.Graph]] = {
            "false_positives": [],
            "false_negatives": [],
            "true_negatives": [],
            "true_positives": [],
        }
        for graph, true_val, pred_val in zip(
            graphs, true_arr, binary_preds, strict=False
        ):
            if true_val != pred_val:
                bucket = "false_positives" if true_val == 0 else "false_negatives"
            else:
                bucket = "true_negatives" if true_val == 0 else "true_positives"
            quadrants[bucket].append(graph)

        logger.info(
            "FP (Wrong 0): %d | FN (Wrong 1): %d | TN (Correct 0): %d "
            "| TP (Correct 1): %d",
            len(quadrants["false_positives"]),
            len(quadrants["false_negatives"]),
            len(quadrants["true_negatives"]),
            len(quadrants["true_positives"]),
        )
        specs = [
            ("false_positives", "#ff8080", "False Positive"),
            ("false_negatives", "#00bfff", "False Negative"),
            ("true_negatives", "#00e600", "True Negative"),
            ("true_positives", "#e600ac", "True Positive"),
        ]
        return quadrants, specs

    discrete_preds = (
        np.argmax(preds_arr, axis=1).ravel()
        if (preds_arr.ndim > 1 and preds_arr.shape[1] > 1)
        else (preds_arr.ravel() >= threshold).astype(int)
    )
    quadrants = {"incorrect": [], "correct": []}
    for graph, true_val, pred_val in zip(
        graphs, true_arr, discrete_preds, strict=False
    ):
        bucket = "correct" if true_val == pred_val else "incorrect"
        quadrants[bucket].append(graph)

    logger.info(
        "Correct: %d | Incorrect: %d",
        len(quadrants["correct"]),
        len(quadrants["incorrect"]),
    )
    specs = [
        ("incorrect", "#ff8080", "Incorrect Prediction"),
        ("correct", "#00e600", "Correct Prediction"),
    ]
    return quadrants, specs


def _plot_multi_panel_bars(
    panels: list[tuple[str, np.ndarray, str]],
    x_label: str,
    y_label: str,
    suptitle: str,
    label_prefix: str,
    save_path: Path,
    show_plot: bool,
    log_message: str,
    y_limits: tuple[float, float] | None = None,
    mean_fmt: str = ".3f",
    legend_loc: str = "lower right",
    auto_scale_small: bool = False,
    sci_y_axis: bool = False,
) -> None:
    """Render and save a horizontal multi-panel bar chart with mean reference lines.

    Args:
        panels: List of ``(panel_title, score_array, hex_color)`` tuples.
        x_label: Horizontal axis label.
        y_label: Vertical axis label.
        suptitle: Overall figure title.
        label_prefix: Formatted dataset/model header for each subplot.
        save_path: Output SVG file path.
        show_plot: If ``True``, display the figure interactively.
        log_message: Log message emitted upon saving.
        y_limits: Optional fixed ``(ymin, ymax)`` range.
        mean_fmt: Format specifier for the mean dashed line label.
        legend_loc: Legend placement string.
        auto_scale_small: Tighten y-axis for small-magnitude values when ``True``.
        sci_y_axis: Format y-axis ticks in scientific notation when ``True``.

    """
    fig, axes = plt.subplots(1, len(panels), figsize=(7.5 * len(panels), 5))
    axes_list = list(np.atleast_1d(axes).ravel())

    for ax, (title_text, scores_arr, bar_color) in zip(axes_list, panels, strict=False):
        scores_arr = np.asarray(scores_arr, dtype=np.float64).ravel()
        graph_ids = np.arange(len(scores_arr))
        mean_val = float(np.mean(scores_arr)) if scores_arr.size else 0.0

        ax.bar(graph_ids, scores_arr, width=0.7, color=bar_color, edgecolor="none")

        effective_fmt = (
            ".2e" if (sci_y_axis and 0.0 < abs(mean_val) < 1e-3) else mean_fmt
        )
        ax.axhline(
            mean_val,
            color="#222222",
            linestyle="--",
            linewidth=1.2,
            label=f"Mean: {format(mean_val, effective_fmt)}",
        )

        if y_limits is not None:
            ax.set_ylim(y_limits[0], y_limits[1])
        elif scores_arr.size:
            min_val = float(np.min(scores_arr))
            max_val = float(np.max(scores_arr))
            span = max_val - min_val
            if auto_scale_small and max(abs(min_val), abs(max_val)) < 1e-3:
                pad = max(span * 0.15, max(abs(max_val) * 0.15, 1e-16))
                low = 0.0 if min_val >= 0.0 else min_val - pad
                ax.set_ylim(low, max_val + pad)
            else:
                ax.set_ylim(min(-0.1, min_val - 0.05), max(1.05, max_val + 0.05))

        if sci_y_axis:
            formatter = ScalarFormatter(useMathText=True)
            formatter.set_scientific(True)
            formatter.set_powerlimits((-3, 3))
            with contextlib.suppress(AttributeError):
                ax.yaxis.set_major_formatter(formatter)

        ax.set_xlabel(x_label, fontsize=11)
        ax.set_ylabel(y_label, fontsize=11)
        ax.set_title(f"{title_text}\n{label_prefix}", fontsize=12, pad=10)
        ax.legend(loc=legend_loc, frameon=True)
        ax.grid(False)

    fig.suptitle(suptitle, fontsize=13, y=1.02)
    plt.tight_layout()

    _save_and_finalize_figure(
        fig=fig,
        save_path=save_path,
        show_plot=show_plot,
        log_message=log_message,
    )


def visualize_ground_truth_vs_prediction(
    graph: nx.Graph,
    pos: dict[Any, Any],
    gt_nodes: Sequence[float] | None = None,
    gt_edges: Sequence[float] | None = None,
    pred_nodes: Sequence[float] | None = None,
    pred_edges: Sequence[float] | None = None,
    caption: str = "Ground Truth Motif vs SMILE Prediction",
    show_plot: bool = True,
    save_path: str | Path | None = None,
) -> None:
    """Plot a side-by-side comparison of ground-truth motifs and predicted weights.

    Args:
        graph: Target NetworkX graph structure.
        pos: Pre-computed node coordinate mapping.
        gt_nodes: Ground-truth node attribution weights.
        gt_edges: Ground-truth edge attribution weights.
        pred_nodes: Predicted node attribution weights.
        pred_edges: Predicted edge attribution weights.
        caption: Overall figure title.
        show_plot: If ``True``, display the plot interactively.
        save_path: Optional file path to save the figure.

    """
    fig, (ax_gt, ax_pred) = plt.subplots(1, 2, figsize=(22, 8))

    node_list, ordered_edges = _get_ordered_nodes_and_edges(graph)
    n_nodes = len(node_list)
    n_edges = len(ordered_edges)
    edge_style = _edge_draw_style_kwargs(graph)

    gt_n_arr = reduce_attribution(gt_nodes, n_nodes)
    gt_e_arr = reduce_attribution(gt_edges, n_edges)

    gt_node_colors = ["#ff3333" if v > 0 else "#b0c4de" for v in gt_n_arr]
    gt_node_sizes = [550 if v > 0 else 300 for v in gt_n_arr]

    has_explicit_gt_edges = bool(np.any(gt_e_arr > 0))
    node_to_gt = {n: bool(gt_n_arr[i] > 0) for i, n in enumerate(node_list)}

    gt_edge_colors: list[str] = []
    gt_edge_widths: list[float] = []
    for e_idx, edge in enumerate(ordered_edges):
        u, v = edge[:2]
        is_motif_edge = (
            bool(gt_e_arr[e_idx] > 0)
            if has_explicit_gt_edges
            else bool(node_to_gt.get(u, False) and node_to_gt.get(v, False))
        )
        gt_edge_colors.append("#ff3333" if is_motif_edge else "#888888")
        gt_edge_widths.append(4.0 if is_motif_edge else 1.5)

    if n_nodes > 0:
        nx.draw_networkx_nodes(
            graph,
            pos,
            nodelist=node_list,
            node_color=gt_node_colors,
            node_size=gt_node_sizes,
            ax=ax_gt,
        )
    if n_edges > 0:
        nx.draw_networkx_edges(
            graph,
            pos,
            edgelist=ordered_edges,
            edge_color=gt_edge_colors,
            width=gt_edge_widths,
            ax=ax_gt,
            **edge_style,
        )
    if n_nodes > 0:
        nx.draw_networkx_labels(
            graph,
            pos,
            labels={n: n for n in node_list},
            ax=ax_gt,
            font_color="black",
            font_size=9,
        )
    ax_gt.set_title("Ground Truth Motif (Highlighted in Red)", fontsize=15)
    ax_gt.axis("off")

    # Right subplot: Predicted Attribution
    clean_pred_nodes = _sanitize_viz_weights(pred_nodes, n_nodes)
    if clean_pred_nodes is not None and n_nodes > 0:
        norm_p_n = _normalize_viz_scores(clean_pred_nodes, constant_fill=0.5)
        node_sizes = 250.0 + (norm_p_n * 350.0)
        nx.draw_networkx_nodes(
            graph,
            pos,
            nodelist=node_list,
            node_color=norm_p_n,
            cmap=plt.cm.Oranges,
            node_size=node_sizes,
            vmin=-0.2,
            vmax=1.0,
            ax=ax_pred,
        )
        sm_node = plt.cm.ScalarMappable(
            cmap=plt.cm.Oranges,
            norm=plt.Normalize(vmin=-0.2, vmax=1.0),  # type: ignore[attr-defined]
        )
        sm_node._A = []  # type: ignore[attr-defined]
        cbar_node = fig.colorbar(sm_node, ax=ax_pred, pad=0.04, shrink=0.7)
        cbar_node.set_label("Node Importance (SMILE)", fontsize=11)
    elif n_nodes > 0:
        nx.draw_networkx_nodes(
            graph,
            pos,
            nodelist=node_list,
            node_color="#b0c4de",
            node_size=300,
            ax=ax_pred,
        )

    clean_pred_edges = _sanitize_viz_weights(pred_edges, n_edges)
    if clean_pred_edges is not None and n_edges > 0:
        norm_p_e = _normalize_viz_scores(clean_pred_edges, constant_fill=0.5)
        edge_widths = 1.0 + (norm_p_e * 3.5)
        nx.draw_networkx_edges(
            graph,
            pos,
            edgelist=ordered_edges,
            edge_color=norm_p_e,
            edge_cmap=plt.cm.Blues,
            edge_vmin=-0.2,
            edge_vmax=1.0,
            width=edge_widths,
            ax=ax_pred,
            **edge_style,
        )
        sm_edge = plt.cm.ScalarMappable(
            cmap=plt.cm.Blues,
            norm=plt.Normalize(vmin=-0.2, vmax=1.0),  # type: ignore[attr-defined]
        )
        sm_edge._A = []  # type: ignore[attr-defined]
        cbar_edge = fig.colorbar(sm_edge, ax=ax_pred, pad=0.08, shrink=0.7)
        cbar_edge.set_label("Edge Importance (SMILE)", fontsize=11)
    elif n_edges > 0:
        nx.draw_networkx_edges(
            graph,
            pos,
            edgelist=ordered_edges,
            edge_color="#888888",
            width=1.5,
            ax=ax_pred,
            **edge_style,
        )

    if n_nodes > 0:
        nx.draw_networkx_labels(
            graph,
            pos,
            labels={n: n for n in node_list},
            ax=ax_pred,
            font_color="black",
            font_size=9,
        )
    ax_pred.set_title("SMILE Attribution Heatmap", fontsize=15)
    ax_pred.axis("off")

    fig.suptitle(caption, fontsize=17)
    plt.tight_layout()

    _save_and_finalize_figure(
        fig=fig,
        save_path=save_path,
        show_plot=show_plot,
        log_message=f"Ground truth comparison visualization saved to: {save_path}",
    )


def plot_networkx_graphs(
    graphs: Iterable[nx.Graph],
    num_cols: int = 8,
    node_color: str = "#ff8080",
    caption: str = "Graph",
    show_plot: bool = True,
    save_path: str | Path | None = None,
) -> None:
    """Plot a collection of NetworkX graphs across a grid layout.

    Args:
        graphs: Iterable of NetworkX graph instances to render.
        num_cols: Maximum number of subplot columns per row.
        node_color: Node color string or hex code.
        caption: Title prefix used for each graph subplot.
        show_plot: If ``True``, display the plot interactively.
        save_path: Optional file path to save the figure.

    """
    graphs_list = list(graphs)
    num_graphs = len(graphs_list)
    if num_graphs == 0:
        return

    safe_cols = max(1, int(num_cols))
    actual_cols = min(safe_cols, num_graphs)
    num_rows = math.ceil(num_graphs / actual_cols)

    fig, axes = plt.subplots(
        nrows=num_rows,
        ncols=actual_cols,
        figsize=(3.75 * actual_cols, 5 * num_rows),
    )

    if num_graphs == 1:
        axes_flat = [axes]
    elif isinstance(axes, np.ndarray):
        axes_flat = axes.flatten()  # type: ignore[assignment]
    else:
        axes_flat = [axes]

    for idx, (graph, ax) in enumerate(zip(graphs_list, axes_flat, strict=False)):
        ordered_nodes, ordered_edges = _get_ordered_nodes_and_edges(graph)
        pos_grid = nx.spring_layout(graph, seed=idx) if ordered_nodes else {}
        edge_style = _edge_draw_style_kwargs(graph)

        if ordered_nodes:
            nx.draw_networkx_nodes(
                graph,
                pos=pos_grid,
                nodelist=ordered_nodes,
                node_color=node_color,
                node_size=300,
                ax=ax,
            )
            nx.draw_networkx_labels(
                graph,
                pos=pos_grid,
                labels={n: n for n in ordered_nodes},
                font_size=9,
                ax=ax,
            )
        if ordered_edges:
            nx.draw_networkx_edges(
                graph,
                pos=pos_grid,
                edgelist=ordered_edges,
                ax=ax,
                **edge_style,
            )
        ax.axis("off")
        ax.set_title(f"{caption} {idx}", fontsize=12)

    for ax in axes_flat[num_graphs:]:
        ax.axis("off")

    plt.tight_layout()

    _save_and_finalize_figure(
        fig=fig,
        save_path=save_path,
        show_plot=show_plot,
        log_message=f"Graph layout visualization saved to: {save_path}",
    )


def visualize_graph_explainability(
    graph: nx.Graph,
    pos: dict[Any, Any],
    node_weights: Sequence[float] | None = None,
    edge_weights: Sequence[float] | None = None,
    caption: str | None = None,
    compare_original: bool = False,
    show_plot: bool = True,
    save_path: str | Path | None = None,
) -> None:
    """Visualize graph attribution weights using node and edge color maps.

    Args:
        graph: Target NetworkX graph to visualize.
        pos: Dictionary mapping node IDs to 2-D positions.
        node_weights: Optional node importance weights.
        edge_weights: Optional edge importance weights.
        caption: Optional figure or subplot title override.
        compare_original: Show unweighted graph alongside explanation when ``True``.
        show_plot: If ``True``, display the plot interactively.
        save_path: Optional file path to save the figure.

    """
    g_viz = graph.copy()
    ordered_nodes, ordered_edges = _get_ordered_nodes_and_edges(g_viz)
    n_nodes = len(ordered_nodes)
    n_edges = len(ordered_edges)
    edge_style = _edge_draw_style_kwargs(g_viz)

    if compare_original:
        fig, axs = plt.subplots(1, 2, figsize=(20, 8))
        ax_orig, ax_expl = axs[0], axs[1]

        if n_nodes > 0:
            nx.draw_networkx_nodes(
                g_viz,
                pos,
                nodelist=ordered_nodes,
                node_color="#00bfff",
                node_size=400,
                ax=ax_orig,
            )
            nx.draw_networkx_labels(
                g_viz,
                pos,
                labels={n: n for n in ordered_nodes},
                font_color="white",
                font_size=10,
                ax=ax_orig,
            )
        if n_edges > 0:
            nx.draw_networkx_edges(
                g_viz,
                pos,
                edgelist=ordered_edges,
                edge_color="#888888",
                width=2.0,
                ax=ax_orig,
                **edge_style,
            )
        ax_orig.set_title("Original Graph Structure", fontsize=16)
        ax_orig.axis("off")
    else:
        fig, ax_expl = plt.subplots(figsize=(11, 8))
        axs = ax_expl

    clean_node_weights = _sanitize_viz_weights(node_weights, n_nodes)
    node_kwargs: dict[str, Any] = {
        "node_size": 500,
        "nodelist": ordered_nodes,
        "ax": ax_expl,
    }
    node_bounds: tuple[float, float] | None = None
    if clean_node_weights is not None and n_nodes > 0:
        node_bounds = _compute_shifted_color_bounds(clean_node_weights)
        node_kwargs.update(
            {
                "node_color": clean_node_weights,
                "cmap": plt.cm.Oranges,
                "vmin": node_bounds[0],
                "vmax": node_bounds[1],
            }
        )
    else:
        node_kwargs["node_color"] = "#00bfff"

    if n_nodes > 0:
        nx.draw_networkx_nodes(g_viz, pos, **node_kwargs)

    clean_edge_weights = _sanitize_viz_weights(edge_weights, n_edges)
    edge_kwargs: dict[str, Any] = {
        "edgelist": ordered_edges,
        "width": 3.5,
        "ax": ax_expl,
        **edge_style,
    }
    edge_bounds: tuple[float, float] | None = None
    if clean_edge_weights is not None and n_edges > 0:
        edge_bounds = _compute_shifted_color_bounds(clean_edge_weights)
        edge_kwargs.update(
            {
                "edge_color": clean_edge_weights,
                "edge_cmap": plt.cm.Blues,
                "edge_vmin": edge_bounds[0],
                "edge_vmax": edge_bounds[1],
            }
        )
    else:
        edge_kwargs["edge_color"] = "#888888"

    if n_edges > 0:
        nx.draw_networkx_edges(g_viz, pos, **edge_kwargs)
    if n_nodes > 0:
        nx.draw_networkx_labels(
            g_viz,
            pos,
            labels={n: n for n in ordered_nodes},
            font_color="black",
            font_size=10,
            ax=ax_expl,
        )

    if caption:
        ax_expl.set_title(caption, fontsize=16)
    else:
        default_title = (
            "Merged Feature Attribution Topology"
            if (clean_node_weights is not None and clean_edge_weights is not None)
            else "Feature Attribution Topology"
        )
        ax_expl.set_title(default_title, fontsize=16)

    if node_bounds is not None and n_nodes > 0:
        sm_node = plt.cm.ScalarMappable(
            cmap=plt.cm.Oranges,
            norm=plt.Normalize(vmin=node_bounds[0], vmax=node_bounds[1]),  # type: ignore[attr-defined]
        )
        sm_node._A = []  # type: ignore[attr-defined]
        cbar_node = fig.colorbar(sm_node, ax=axs, pad=0.05, shrink=0.7)
        cbar_node.set_label("Node Importance Level", fontsize=12)

    if edge_bounds is not None and n_edges > 0:
        sm_edge = plt.cm.ScalarMappable(
            cmap=plt.cm.Blues,
            norm=plt.Normalize(vmin=edge_bounds[0], vmax=edge_bounds[1]),  # type: ignore[attr-defined]
        )
        sm_edge._A = []  # type: ignore[attr-defined]
        cbar_edge = fig.colorbar(sm_edge, ax=axs, pad=0.08, shrink=0.7)
        cbar_edge.set_label("Edge Importance Level", fontsize=12)

    ax_expl.axis("off")

    _save_and_finalize_figure(
        fig=fig,
        save_path=save_path,
        show_plot=show_plot,
        log_message=f"Graph explainability visualization saved to: {save_path}",
    )


def plot_structural_explainability(
    graph: nx.Graph,
    pos: dict[Any, Any],
    node_sizes: Sequence[float] | None = None,
    edge_widths: Sequence[float] | None = None,
    caption: str | None = None,
    base_node_size: int = 100,
    node_scale: int = 500,
    base_edge_width: float = 0.5,
    edge_scale: float = 3.5,
    show_plot: bool = True,
    save_path: str | Path | None = None,
) -> None:
    """Plot graph explanations by scaling node size and edge width.

    Args:
        graph: Target NetworkX graph structure.
        pos: Dictionary mapping node IDs to 2-D positions.
        node_sizes: Optional weights controlling node sizes.
        edge_widths: Optional weights controlling edge widths.
        caption: Optional chart title override.
        base_node_size: Minimum node size before scaling.
        node_scale: Additional node size added for maximum normalized weight.
        base_edge_width: Minimum edge width before scaling.
        edge_scale: Additional edge width added for maximum normalized weight.
        show_plot: If ``True``, display the plot interactively.
        save_path: Optional file path to save the figure.

    """
    fig, ax = plt.subplots(figsize=(11, 8))

    ordered_nodes, ordered_edges = _get_ordered_nodes_and_edges(graph)
    n_nodes = len(ordered_nodes)
    n_edges = len(ordered_edges)
    edge_style = _edge_draw_style_kwargs(graph)

    safe_base_node = max(10.0, float(base_node_size))
    safe_node_scale = max(0.0, float(node_scale))
    safe_base_edge = max(0.1, float(base_edge_width))
    safe_edge_scale = max(0.0, float(edge_scale))

    clean_node_weights = _sanitize_viz_weights(node_sizes, n_nodes)
    if clean_node_weights is not None and n_nodes > 0:
        norm_node_sizes = _normalize_viz_scores(clean_node_weights, constant_fill=0.5)
        final_node_sizes: float | np.ndarray = safe_base_node + (
            norm_node_sizes * safe_node_scale
        )
    else:
        final_node_sizes = safe_base_node + 200.0

    clean_edge_weights = _sanitize_viz_weights(edge_widths, n_edges)
    if clean_edge_weights is not None and n_edges > 0:
        norm_edge_widths = _normalize_viz_scores(clean_edge_weights, constant_fill=0.5)
        final_edge_widths: float | np.ndarray = safe_base_edge + (
            norm_edge_widths * safe_edge_scale
        )
    else:
        final_edge_widths = safe_base_edge + 1.5

    if n_nodes > 0:
        nx.draw_networkx_nodes(
            graph,
            pos=pos,
            nodelist=ordered_nodes,
            node_size=final_node_sizes,
            node_color="#9cd3ff",
            ax=ax,
        )
    if n_edges > 0:
        nx.draw_networkx_edges(
            graph,
            pos=pos,
            edgelist=ordered_edges,
            width=final_edge_widths,
            edge_color="#666666",
            ax=ax,
            **edge_style,
        )
    if n_nodes > 0:
        nx.draw_networkx_labels(
            graph,
            pos=pos,
            labels={n: n for n in ordered_nodes},
            font_color="black",
            font_size=9,
            ax=ax,
        )

    title = caption if caption else "Structural Scaling Explanation (Size & Thickness)"
    ax.set_title(title, fontsize=16)
    ax.axis("off")

    _save_and_finalize_figure(
        fig=fig,
        save_path=save_path,
        show_plot=show_plot,
        log_message=f"Structural explainability visualization saved to: {save_path}",
    )


def plot_graphs_by_class(
    graphs: Sequence[nx.Graph],
    labels: Sequence[int | float],
    num_cols: int = 8,
    caption: str = "Class",
    show_plot: bool = True,
    save_path: str | Path | None = None,
) -> None:
    """Split graphs by distinct labels and plot each class group separately.

    Args:
        graphs: Sequence of NetworkX graph instances.
        labels: Sequence of class labels aligned with ``graphs``.
        num_cols: Maximum columns per grid row and max graphs plotted per class.
        caption: Title prefix for class plots.
        show_plot: If ``True``, display plots interactively.
        save_path: Optional base output path suffixed with ``_class_<label>``.

    Raises:
        ValueError: If ``graphs`` and ``labels`` have different lengths.

    """
    labels_arr = _coerce_integer_labels(labels)
    if len(graphs) != len(labels_arr):
        raise ValueError(
            f"Mismatch: Got {len(graphs)} graphs but {len(labels_arr)} labels."
        )

    if is_regression_task(labels_arr):
        logger.warning("Skipping class distribution plot: regression task detected.")
        return

    unique_classes = sorted(np.unique(labels_arr))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(unique_classes), 1)))

    for cls, color in zip(unique_classes, colors, strict=False):
        subset = [g for g, lbl in zip(graphs, labels_arr, strict=False) if lbl == cls]
        if not subset:
            continue

        hex_color = mcolors.to_hex(color)
        logger.info(
            "Plotting %d graphs (showing up to %d) for %s %s...",
            len(subset),
            num_cols,
            caption,
            str(cls),
        )
        actual_path = (
            _append_path_suffix(save_path, f"_class_{cls}")
            if save_path is not None
            else None
        )
        plot_networkx_graphs(
            subset[:num_cols],
            num_cols=num_cols,
            node_color=hex_color,
            caption=f"{caption} {cls} - Graph",
            show_plot=show_plot,
            save_path=actual_path,
        )


def plot_graphs_by_prediction_accuracy(
    graphs: Sequence[nx.Graph],
    true_labels: Sequence[int | float],
    raw_predictions: np.ndarray,
    threshold: float = 0.5,
    num_cols: int = 8,
    show_plot: bool = True,
    save_path: str | Path | None = None,
) -> dict[str, list[nx.Graph]]:
    """Group graphs by prediction correctness and plot a sample grid per group.

    Args:
        graphs: Sequence of input NetworkX graphs.
        true_labels: Ground-truth classification labels.
        raw_predictions: Model score or probability array.
        threshold: Threshold used when converting scores to binary predictions.
        num_cols: Maximum columns per grid row and max graphs plotted per group.
        show_plot: If ``True``, display plots interactively.
        save_path: Optional base output path suffixed per group key.

    Returns:
        dict[str, list[nx.Graph]]: Grouped graph lists keyed by outcome category.

    Raises:
        ValueError: If input sequence lengths do not match.

    """
    true_arr = _coerce_integer_labels(true_labels)
    preds_arr = np.asarray(raw_predictions)

    if len(graphs) != len(true_arr) or len(graphs) != len(preds_arr):
        raise ValueError(
            "Mismatch in the dimensions of graphs, labels, or predictions."
        )

    if is_regression_task(true_arr):
        logger.warning("Skipping accuracy quadrant plot: regression task detected.")
        return {}

    quadrants, plot_configs = _group_prediction_quadrants(
        graphs=graphs,
        true_arr=true_arr,
        preds_arr=preds_arr,
        threshold=threshold,
    )

    for key, color, clean_name in plot_configs:
        graph_subset = quadrants[key]
        if not graph_subset:
            continue

        logger.info(
            "Plotting grid for %s instances (%d total, showing up to %d)...",
            clean_name,
            len(graph_subset),
            num_cols,
        )
        actual_path = (
            _append_path_suffix(save_path, f"_{key}") if save_path is not None else None
        )
        plot_networkx_graphs(
            graph_subset[:num_cols],
            num_cols=num_cols,
            node_color=color,
            caption=f"{clean_name} Graph",
            show_plot=show_plot,
            save_path=actual_path,
        )

    return quadrants


def plot_faithfulness_comparison(
    df_vectors: pd.DataFrame,
    run_dir: Path | str,
    file_prefix: str,
    correlation_method: Literal["kendall", "pearson", "spearman"] = "pearson",
    show_plot: bool = False,
) -> None:
    """Plot model AUC vs. explainer AttAUC scatter and correlation heatmap.

    Args:
        df_vectors: DataFrame containing ``"AUC"`` and ``<Method>_AUC`` columns.
        run_dir: Output directory where the SVG chart is written.
        file_prefix: Filename prefix formatted as ``{dataset}_{model}``.
        correlation_method: Correlation method (``"kendall"``, ``"pearson"``,
            or ``"spearman"``). Defaults to ``"pearson"``.
        show_plot: If ``True``, display the figure interactively.

    Raises:
        ValueError: If ``correlation_method`` is unsupported.

    """
    if correlation_method not in ("kendall", "pearson", "spearman"):
        raise ValueError(
            f"Unsupported correlation_method: '{correlation_method}'. "
            "Expected 'kendall', 'pearson', or 'spearman'."
        )

    auc_cols = [c for c in df_vectors.columns if c.endswith("_AUC") and c != "AUC"]
    if "AUC" not in df_vectors.columns or not auc_cols or len(df_vectors) < 2:
        return

    fig, (ax_scatter, ax_heat) = plt.subplots(1, 2, figsize=(16, 6.8))

    # 1. Left Subplot: Dynamic Scatter Plot (Model AUC vs Explainer AttAUC)
    palette = plt.cm.tab10(np.linspace(0, 1, max(len(auc_cols), 1)))
    for col, color_rgba in zip(auc_cols, palette, strict=False):
        clean_label = col[:-4].replace("_", " ")
        ax_scatter.scatter(
            df_vectors["AUC"],
            df_vectors[col],
            label=clean_label,
            color=mcolors.to_hex(color_rgba),
            s=110,
            alpha=0.75,
        )

    ax_scatter.set_xlabel("AUC", fontsize=12)
    ax_scatter.set_ylabel("AttAUC", fontsize=12)
    ncol = min(len(auc_cols), 4)
    ax_scatter.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=ncol,
        frameon=True,
    )
    ax_scatter.grid(False)

    # 2. Right Subplot: Correlation Matrix Heatmap
    corr_cols = ["AUC", *auc_cols]
    corr_matrix = df_vectors[corr_cols].corr(method=correlation_method).fillna(0.0)
    corr_arr = np.asarray(corr_matrix.to_numpy(), dtype=np.float64).copy()
    np.fill_diagonal(corr_arr, 1.0)
    corr_matrix_plot = pd.DataFrame(
        corr_arr,
        index=corr_matrix.index,
        columns=corr_matrix.columns,
    )
    sns.heatmap(
        corr_matrix_plot,
        annot=True,
        fmt=".2g",
        cmap="rocket",
        vmin=-0.3,
        vmax=1.0,
        ax=ax_heat,
    )

    fig.suptitle(
        f"Graph-SMILE Faithfulness - {correlation_method.title()} ({file_prefix})",
        fontsize=16,
    )
    plt.tight_layout(rect=(0.0, 0.12, 1.0, 0.95))

    plot_path = Path(run_dir) / f"{file_prefix}_faithfulness_correlation.svg"
    _save_and_finalize_figure(
        fig=fig,
        save_path=plot_path,
        show_plot=show_plot,
        log_message=f"Faithfulness correlation plot saved to: {plot_path}",
    )


def plot_attribution_consistency_variance(
    node_variances: Sequence[float],
    consistency_score: float,
    file_prefix: str,
    run_dir: Path | str,
    edge_variances: Sequence[float] | None = None,
    edge_consistency_score: float | None = None,
    num_runs: int = 5,
    num_perturb: int = 5000,
    show_plot: bool = False,
) -> None:
    """Plot per-node and optional per-edge attribution variances across runs.

    Args:
        node_variances: 1-D sequence of per-node attribution variances.
        consistency_score: Node consistency score (e.g., Pearson correlation).
        file_prefix: Filename prefix formatted as ``{dataset}_{model}``.
        run_dir: Output directory where the SVG chart is written.
        edge_variances: Optional 1-D sequence of per-edge attribution variances.
        edge_consistency_score: Optional edge consistency score.
        num_runs: Number of repeated explanation runs evaluated.
        num_perturb: Number of perturbation masks per run.
        show_plot: If ``True``, display the figure interactively.

    """
    node_arr = np.asarray(node_variances, dtype=np.float64).ravel()
    if node_arr.size == 0:
        return

    node_clean = np.nan_to_num(node_arr, nan=0.0, posinf=0.0, neginf=0.0)
    node_pct = round(max(0.0, float(consistency_score)) * 100.0)
    label_prefix = file_prefix.replace("_", " - ").upper()

    edge_raw = (
        np.asarray(edge_variances, dtype=np.float64).ravel()
        if edge_variances is not None
        else np.empty(0, dtype=np.float64)
    )
    has_edges = edge_raw.size > 0

    if has_edges:
        edge_clean = np.nan_to_num(edge_raw, nan=0.0, posinf=0.0, neginf=0.0)
        edge_score = (
            float(edge_consistency_score)
            if edge_consistency_score is not None
            else float(consistency_score)
        )
        edge_pct = round(max(0.0, edge_score) * 100.0)
        fig, (ax_node, ax_edge) = plt.subplots(1, 2, figsize=(15, 5))
    else:
        fig, ax_node = plt.subplots(figsize=(8, 5))
        ax_edge = None
        edge_clean = np.empty(0, dtype=np.float64)
        edge_pct = 0

    ax_node.bar(
        np.arange(node_clean.size),
        node_clean,
        width=0.75,
        color="#1f77b4",
        edgecolor="none",
    )
    ax_node.set_xlabel("Node Number", fontsize=11)
    ax_node.set_ylabel("Node-Explanation Variance", fontsize=11)
    ax_node.set_title(
        f"{node_pct}% Node Consistency\n{label_prefix}", fontsize=12, pad=10
    )
    ax_node.grid(False)

    if ax_edge is not None:
        ax_edge.bar(
            np.arange(edge_clean.size),
            edge_clean,
            width=0.75,
            color="#ff7f0e",
            edgecolor="none",
        )
        ax_edge.set_xlabel("Edge Number", fontsize=11)
        ax_edge.set_ylabel("Edge-Explanation Variance", fontsize=11)
        ax_edge.set_title(
            f"{edge_pct}% Edge Consistency\n{label_prefix}",
            fontsize=12,
            pad=10,
        )
        ax_edge.grid(False)

    fig.suptitle(
        f"Graph-SMILE Consistency ({num_runs} runs, {num_perturb} perturbations)",
        fontsize=13,
        y=1.02,
    )
    plt.tight_layout()

    plot_path = Path(run_dir) / f"{file_prefix}_consistency_variance.svg"
    _save_and_finalize_figure(
        fig=fig,
        save_path=plot_path,
        show_plot=show_plot,
        log_message=f"Consistency variance plot saved to: {plot_path}",
    )


def plot_structural_perturbation_preview(
    original_graph: nx.Graph,
    modified_graph: nx.Graph,
    file_prefix: str,
    run_dir: Path | str,
    step_idx: int = 0,
    show_plot: bool = False,
) -> None:
    """Plot a side-by-side comparison highlighting added nodes and edges.

    Args:
        original_graph: Unperturbed NetworkX graph instance.
        modified_graph: Graph after structural node or edge addition.
        file_prefix: Filename prefix formatted as ``{dataset}_{model}``.
        run_dir: Output directory where the SVG chart is written.
        step_idx: Perturbation step index used in the output filename.
        show_plot: If ``True``, display the figure interactively.

    """
    save_path = (
        Path(run_dir) / f"{file_prefix}_stability_perturbed_graph_{step_idx}.svg"
    )
    is_directed = _is_directed(original_graph)
    edge_style = _edge_draw_style_kwargs(original_graph)

    pos_orig = nx.spring_layout(original_graph, seed=42)
    pos_mod: dict[Any, np.ndarray] = {
        node: np.asarray(coord, dtype=float) for node, coord in pos_orig.items()
    }

    for node in modified_graph.nodes():
        if node in pos_mod:
            continue
        neighbors = [n for n in modified_graph.neighbors(node) if n in pos_mod]
        if neighbors:
            anchor_pos = pos_mod[neighbors[0]]
            pos_mod[node] = anchor_pos + np.array([0.08, 0.08], dtype=float)
        elif pos_mod:
            first_pos = next(iter(pos_mod.values()))
            pos_mod[node] = first_pos + np.array([0.08, 0.08], dtype=float)
        else:
            pos_mod[node] = np.array([0.0, 0.0], dtype=float)

    orig_nodes = set(original_graph.nodes())
    mod_node_colors = [
        "#ff3333" if node not in orig_nodes else "#00bfff"
        for node in modified_graph.nodes()
    ]

    orig_edge_pairs = {
        frozenset((edge[0], edge[1])) if not is_directed else (edge[0], edge[1])
        for edge in original_graph.edges(data=False)
    }
    mod_edges = list(modified_graph.edges(data=False))
    mod_edge_colors: list[str] = []
    mod_edge_widths: list[float] = []
    for edge in mod_edges:
        key = frozenset((edge[0], edge[1])) if not is_directed else (edge[0], edge[1])
        is_new_edge = key not in orig_edge_pairs
        mod_edge_colors.append("#ff3333" if is_new_edge else "#666666")
        mod_edge_widths.append(3.0 if is_new_edge else 1.5)

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(16, 6))

    nx.draw_networkx_nodes(
        original_graph,
        pos=pos_orig,
        node_color="#00bfff",
        node_size=350,
        ax=ax_left,
    )
    nx.draw_networkx_edges(
        original_graph,
        pos=pos_orig,
        edge_color="#666666",
        width=1.5,
        ax=ax_left,
        **edge_style,
    )
    nx.draw_networkx_labels(
        original_graph,
        pos=pos_orig,
        font_color="black",
        font_size=9,
        ax=ax_left,
    )
    ax_left.set_title(
        f"Original Graph (Nodes: {original_graph.number_of_nodes()}, "
        f"Edges: {original_graph.number_of_edges()})",
        fontsize=12,
    )
    ax_left.axis("off")

    nx.draw_networkx_nodes(
        modified_graph,
        pos=pos_mod,
        node_color=mod_node_colors,
        node_size=350,
        ax=ax_right,
    )
    nx.draw_networkx_edges(
        modified_graph,
        pos=pos_mod,
        edgelist=mod_edges,
        edge_color=mod_edge_colors,
        width=mod_edge_widths,
        ax=ax_right,
        **edge_style,
    )
    nx.draw_networkx_labels(
        modified_graph,
        pos=pos_mod,
        font_color="black",
        font_size=9,
        ax=ax_right,
    )
    ax_right.set_title(
        f"After Structural Addition (Nodes: {modified_graph.number_of_nodes()}, "
        f"Edges: {modified_graph.number_of_edges()})",
        fontsize=12,
    )
    ax_right.axis("off")

    fig.suptitle(
        f"Stability Graph Structural Addition Check ({file_prefix} - Added "
        "Elements in Red)",
        fontsize=14,
    )
    plt.tight_layout()

    _save_and_finalize_figure(
        fig=fig,
        save_path=save_path,
        show_plot=show_plot,
        log_message=f"Saved perturbed graph verification plot to: {save_path}",
    )


def plot_attribution_stability_jaccard(
    node_jaccard_scores: Sequence[float],
    edge_jaccard_scores: Sequence[float],
    file_prefix: str,
    run_dir: Path | str,
    num_perturbations: int = 4,
    show_plot: bool = False,
) -> None:
    """Plot per-graph node and edge Jaccard stability scores side by side.

    Args:
        node_jaccard_scores: Sequence of per-graph node Jaccard scores.
        edge_jaccard_scores: Sequence of per-graph edge Jaccard scores.
        file_prefix: Filename prefix formatted as ``{dataset}_{model}``.
        run_dir: Output directory where the SVG chart is written.
        num_perturbations: Number of structural additions per graph.
        show_plot: If ``True``, display the figure interactively.

    """
    node_arr = np.asarray(node_jaccard_scores, dtype=np.float64).ravel()
    edge_arr = np.asarray(edge_jaccard_scores, dtype=np.float64).ravel()

    panels: list[tuple[str, np.ndarray, str]] = []
    if node_arr.size > 0:
        clean_nodes = np.nan_to_num(node_arr, nan=0.0, posinf=1.0, neginf=0.0)
        panels.append(("Node Jaccard Stability", clean_nodes, "#1f77b4"))
    if edge_arr.size > 0:
        clean_edges = np.nan_to_num(edge_arr, nan=0.0, posinf=1.0, neginf=0.0)
        panels.append(("Edge Jaccard Stability", clean_edges, "#ff7f0e"))

    if not panels:
        return

    plot_path = Path(run_dir) / f"{file_prefix}_stability_jaccard.svg"
    _plot_multi_panel_bars(
        panels=panels,
        x_label="Graph Index",
        y_label="Jaccard Similarity",
        suptitle=(
            f"Graph-SMILE Attribution Stability "
            f"({num_perturbations} structural additions/graph)"
        ),
        label_prefix=file_prefix.replace("_", " - ").upper(),
        save_path=plot_path,
        show_plot=show_plot,
        log_message=f"Stability Jaccard plot saved to: {plot_path}",
        y_limits=(0.0, 1.05),
        mean_fmt=".3f",
        legend_loc="lower right",
    )


def plot_attribution_fidelity(
    node_fidelity_scores: Sequence[float],
    edge_fidelity_scores: Sequence[float],
    file_prefix: str,
    run_dir: Path | str,
    num_perturb: int = 50,
    show_plot: bool = False,
) -> None:
    """Plot per-graph node and edge surrogate fidelity scores side by side.

    Args:
        node_fidelity_scores: Sequence of per-graph node fidelity values.
        edge_fidelity_scores: Sequence of per-graph edge fidelity values.
        file_prefix: Filename prefix formatted as ``{dataset}_{model}``.
        run_dir: Output directory where the SVG chart is written.
        num_perturb: Number of perturbations per explanation run.
        show_plot: If ``True``, display the figure interactively.

    """
    node_arr = np.asarray(node_fidelity_scores, dtype=np.float64).ravel()
    edge_arr = np.asarray(edge_fidelity_scores, dtype=np.float64).ravel()

    node_valid = node_arr[np.isfinite(node_arr)]
    edge_valid = edge_arr[np.isfinite(edge_arr)]

    panels: list[tuple[str, np.ndarray, str]] = []
    if node_valid.size > 0:
        panels.append(("Node Surrogate Fidelity", node_valid, "#1f77b4"))
    if edge_valid.size > 0:
        panels.append(("Edge Surrogate Fidelity", edge_valid, "#2ca02c"))

    if not panels:
        return

    plot_path = Path(run_dir) / f"{file_prefix}_att_fidelity_report.svg"
    _plot_multi_panel_bars(
        panels=panels,
        x_label="Graph Index",
        y_label="Fidelity Score",
        suptitle=f"Graph-SMILE Attribution Fidelity ({num_perturb} "
        "perturbations/graph)",
        label_prefix=file_prefix.replace("_", " - ").upper(),
        save_path=plot_path,
        show_plot=show_plot,
        log_message=f"Fidelity plot saved to: {plot_path}",
        y_limits=None,
        mean_fmt=".3f",
        legend_loc="lower right",
    )


def plot_attribution_distribution_shift(
    node_shifts: Sequence[float],
    edge_shifts: Sequence[float],
    file_prefix: str,
    run_dir: Path | str,
    distance_type: str = "wasserstein",
    show_plot: bool = False,
) -> None:
    """Plot per-graph node feature shift and edge structural deviation side by side.

    Args:
        node_shifts: Sequence of per-graph node distribution shift values.
        edge_shifts: Sequence of per-graph edge structural deviation values.
        file_prefix: Filename prefix formatted as ``{dataset}_{model}``.
        run_dir: Output directory where the SVG chart is written.
        distance_type: Distance metric name used for distribution shift.
        show_plot: If ``True``, display the figure interactively.

    """
    node_arr = np.asarray(node_shifts, dtype=np.float64).ravel()
    edge_arr = np.asarray(edge_shifts, dtype=np.float64).ravel()

    node_valid = node_arr[np.isfinite(node_arr)]
    edge_valid = edge_arr[np.isfinite(edge_arr)]

    panels: list[tuple[str, np.ndarray, str]] = []
    if node_valid.size > 0:
        panels.append(("Node Feature Distribution Shift", node_valid, "#1f77b4"))
    if edge_valid.size > 0:
        panels.append(("Edge Structural Deviation", edge_valid, "#9467bd"))

    if not panels:
        return

    plot_path = Path(run_dir) / f"{file_prefix}_distribution_shift_report.svg"
    _plot_multi_panel_bars(
        panels=panels,
        x_label="Graph Index",
        y_label=f"Distance ({distance_type})",
        suptitle=f"Graph-SMILE Attribution Distribution Shift ({distance_type})",
        label_prefix=file_prefix.replace("_", " - ").upper(),
        save_path=plot_path,
        show_plot=show_plot,
        log_message=f"Distribution shift plot saved to: {plot_path}",
        y_limits=None,
        mean_fmt=".4f",
        legend_loc="upper right",
        auto_scale_small=True,
        sci_y_axis=True,
    )


def _extract_result_weights(
    result_obj: Any,  # noqa: ANN401
    expected_len: int,
) -> np.ndarray | None:
    """Extract and align a 1-D weight vector from a result or sub-result.

    Args:
        result_obj: Result object exposing ``coefficients``.
        expected_len: Target element count.

    Returns:
        np.ndarray | None: Aligned 1-D float64 array or ``None``.

    """
    if result_obj is None or expected_len <= 0:
        return None
    raw_coeffs = getattr(result_obj, "coefficients", None)
    if raw_coeffs is None:
        return None
    arr = np.asarray(raw_coeffs, dtype=np.float64).ravel()
    if arr.size == 0:
        return None
    clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if clean.size == expected_len:
        return clean
    aligned = np.zeros(expected_len, dtype=np.float64)
    copy_len = min(clean.size, expected_len)
    aligned[:copy_len] = clean[:copy_len]
    return aligned


def plot_smile_explanation_suite(
    result: Any,  # noqa: ANN401
    graph: nx.Graph | None = None,
    *,
    gt_nodes: np.ndarray | None = None,
    gt_edges: np.ndarray | None = None,
    run_dir: str | Path = ".",
    file_prefix: str = "smile",
    seed: int = 42,
    show_plot: bool = False,
) -> None:
    """Render diagnostic SMILE plots from a precomputed ``GraphXWhyResult``.

    Args:
        result: Explanation output object.
        graph: Optional NetworkX graph override.
        gt_nodes: Optional ground-truth node weights.
        gt_edges: Optional ground-truth edge weights.
        run_dir: Output directory for generated SVGs.
        file_prefix: Filename prefix.
        seed: Layout seed.
        show_plot: Display plots interactively if ``True``.

    """
    target_graph = (
        graph if isinstance(graph, nx.Graph) else getattr(result, "graph", None)
    )
    if not isinstance(target_graph, nx.Graph) or target_graph.number_of_nodes() == 0:
        return

    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fixed_positions = nx.spring_layout(target_graph, seed=seed)

    n_nodes = target_graph.number_of_nodes()
    n_edges = target_graph.number_of_edges()

    node_weights = _extract_result_weights(result, n_nodes)
    edge_result = getattr(result, "edge_result", None)
    edge_weights = (
        _extract_result_weights(edge_result, n_edges)
        if edge_result is not None
        else (
            _extract_result_weights(result, n_edges)
            if getattr(result, "explain_type", "") == "edge"
            else None
        )
    )

    if node_weights is not None or edge_weights is not None:
        visualize_graph_explainability(
            graph=target_graph,
            pos=fixed_positions,
            node_weights=node_weights,  # type: ignore[arg-type]
            edge_weights=edge_weights,  # type: ignore[arg-type]
            caption=f"SMILE Unified Node and Edge Heatmap Explanation ({file_prefix})",
            compare_original=True,
            show_plot=show_plot,
            save_path=str(out_dir / f"{file_prefix}_merged_color_heatmap.svg"),
        )
        plot_structural_explainability(
            graph=target_graph,
            pos=fixed_positions,
            node_sizes=node_weights,  # type: ignore[arg-type]
            edge_widths=edge_weights,  # type: ignore[arg-type]
            base_node_size=50,
            node_scale=300,
            base_edge_width=0.2,
            edge_scale=2.0,
            caption="SMILE Unified Structural Node Size & Edge Width Explanation "
            f"({file_prefix})",
            show_plot=show_plot,
            save_path=str(out_dir / f"{file_prefix}_merged_structural_geometry.svg"),
        )

    if node_weights is not None:
        visualize_graph_explainability(
            graph=target_graph,
            pos=fixed_positions,
            node_weights=node_weights,  # type: ignore[arg-type]
            edge_weights=None,
            caption=f"SMILE Standalone Node Importance Map ({file_prefix})",
            show_plot=show_plot,
            save_path=str(out_dir / f"{file_prefix}_standalone_node_heatmap.svg"),
        )

    if edge_weights is not None:
        visualize_graph_explainability(
            graph=target_graph,
            pos=fixed_positions,
            node_weights=None,
            edge_weights=edge_weights,  # type: ignore[arg-type]
            caption=f"SMILE Standalone Edge Importance Map ({file_prefix})",
            show_plot=show_plot,
            save_path=str(out_dir / f"{file_prefix}_standalone_edge_heatmap.svg"),
        )

    has_gt_nodes = (
        gt_nodes is not None
        and np.asarray(gt_nodes).size == n_nodes
        and bool(np.any(np.asarray(gt_nodes) > 0))
    )
    has_gt_edges = (
        gt_edges is not None
        and np.asarray(gt_edges).size == n_edges
        and bool(np.any(np.asarray(gt_edges) > 0))
    )
    if has_gt_nodes or has_gt_edges:
        visualize_ground_truth_vs_prediction(
            graph=target_graph,
            pos=fixed_positions,
            gt_nodes=gt_nodes if has_gt_nodes else None,  # type: ignore[arg-type]
            gt_edges=gt_edges if has_gt_edges else None,  # type: ignore[arg-type]
            pred_nodes=node_weights,  # type: ignore[arg-type]
            pred_edges=edge_weights,  # type: ignore[arg-type]
            caption=f"Ground Truth Motif vs SMILE Attribution ({file_prefix})",
            show_plot=show_plot,
            save_path=str(out_dir / f"{file_prefix}_ground_truth_vs_prediction.svg"),
        )


def _collapse_graph_for_chemical_lookup(graph: nx.Graph) -> nx.Graph:
    """Normalize directed, multigraph, or multidigraph inputs for lookup.

    Args:
        graph: Input NetworkX graph.

    Returns:
        nx.Graph: Collapsed graph suitable for metadata and node/edge lookup.

    """
    if isinstance(graph, nx.MultiDiGraph):
        return nx.DiGraph(graph)
    if isinstance(graph, nx.MultiGraph):
        return nx.Graph(graph)
    return graph


def _extract_chemical_candidate(
    result: GraphXWhyResult,
) -> tuple[Any, nx.Graph | None, InstanceMapping | None, str | None]:
    """Extract raw molecular candidate, graph, mapping, and SMILES from result.

    Args:
        result: Explanation output object from ``GraphExplainer.explain``.

    Returns:
        tuple[Any, nx.Graph | None, InstanceMapping | None, str | None]: Tuple of
            ``(mol_candidate, graph, mapping, smiles)``.

    Raises:
        ValueError: If ``result`` is not a ``GraphXWhyResult`` instance.

    """
    if not isinstance(result, GraphXWhyResult):
        raise ValueError(
            f"Expected a GraphXWhyResult instance, got {type(result).__name__}."
        )

    raw_data = result.raw_data if isinstance(result.raw_data, dict) else {}
    graph = result.graph if isinstance(result.graph, nx.Graph) else None
    graph_meta = (
        graph.graph if graph is not None and isinstance(graph.graph, dict) else {}
    )
    mapping: InstanceMapping | None = None
    smiles: str | None = None
    mol_candidate: Any = None

    candidates = (
        raw_data.get("adapted_instance"),
        raw_data.get("instance"),
        graph_meta.get("adapted_instance"),
        graph,
    )

    for cand in candidates:
        if isinstance(cand, AdaptedInstance):
            mapping = getattr(cand, "mapping", None)
            if isinstance(getattr(cand, "graph", None), nx.Graph):
                graph = cand.graph
                graph_meta = graph.graph if isinstance(graph.graph, dict) else {}
            map_smiles = getattr(mapping, "smiles", None)
            smiles = map_smiles or graph_meta.get("smiles")
            raw_inst = getattr(cand, "raw_instance", None)
            if hasattr(raw_inst, "GetAtoms") and hasattr(raw_inst, "GetBonds"):
                mol_candidate = raw_inst
            elif isinstance(raw_inst, str) and not smiles:
                smiles = raw_inst.strip()
            break

    if smiles is None:
        raw_smiles = graph_meta.get("smiles") or raw_data.get("smiles")
        if isinstance(raw_smiles, str) and raw_smiles.strip():
            smiles = raw_smiles.strip()

    if mol_candidate is None:
        cand_mol = raw_data.get("mol")
        if (
            cand_mol is not None
            and hasattr(cand_mol, "GetAtoms")
            and hasattr(cand_mol, "GetBonds")
        ):
            mol_candidate = cand_mol

    return mol_candidate, graph, mapping, smiles


def _resolve_chemical_context(result: GraphXWhyResult) -> _ChemicalPlotContext:
    """Validate that ``result`` is chemical and build its RDKit + score context.

    Args:
        result: Explanation output produced by ``GraphExplainer.explain``.

    Returns:
        _ChemicalPlotContext: Resolved RDKit molecule, SMILES, graph, and scores.

    Raises:
        ValueError: If ``result`` lacks chemical metadata or contains zero atoms.
        ImportError: If RDKit is required to parse or render the molecule.

    """
    mol_candidate, raw_graph, mapping, smiles = _extract_chemical_candidate(result)
    graph = (
        _collapse_graph_for_chemical_lookup(raw_graph)
        if raw_graph is not None
        else nx.Graph()
    )

    map_smiles = getattr(mapping, "smiles", None)
    map_atom_to_node = getattr(mapping, "atom_to_node", None)
    map_source = str(getattr(mapping, "source_type", "") or "").lower()

    has_chem_metadata = (
        bool(smiles)
        or (
            mapping is not None
            and (
                bool(map_smiles)
                or bool(map_atom_to_node)
                or map_source in {"smiles", "rdkit_mol", "mol"}
            )
        )
        or any(
            any(k in attrs for k in ("atomic_num", "atom_idx", "symbol"))
            for _, attrs in graph.nodes(data=True)
        )
    )

    if mol_candidate is None and not has_chem_metadata:
        raise ValueError(
            "GraphXWhyResult does not represent a chemical instance: missing "
            "SMILES, molecular mapping, or atom metadata."
        )

    chem = require_rdkit_chem()
    all_chem = __import__("rdkit.Chem.AllChem", fromlist=["AllChem"])

    mol = mol_candidate
    if mol is None and smiles:
        mol = MoleculeGraphAdapter().from_smiles(smiles)
    if mol is None or not hasattr(mol, "GetNumAtoms"):
        raise ValueError(
            "Unable to resolve a valid RDKit molecule from GraphXWhyResult."
        )

    work_mol = chem.Mol(mol)
    if work_mol.GetNumAtoms() <= 0:
        raise ValueError("Resolved RDKit molecule contains zero atoms.")
    if work_mol.GetNumConformers() == 0:
        with contextlib.suppress(Exception):
            all_chem.Compute2DCoords(work_mol)

    resolved_smiles = smiles or (map_smiles if isinstance(map_smiles, str) else None)
    if not resolved_smiles:
        with contextlib.suppress(Exception):
            resolved_smiles = chem.MolToSmiles(work_mol, canonical=False)
    resolved_smiles = (resolved_smiles or "").strip()

    n_atoms = int(work_mol.GetNumAtoms())
    n_bonds = int(work_mol.GetNumBonds())

    raw_data = result.raw_data if isinstance(result.raw_data, dict) else {}
    edge_res = result.edge_result
    edge_raw = (
        edge_res.raw_data
        if edge_res is not None and isinstance(edge_res.raw_data, dict)
        else raw_data.get("edge_raw_data", {})
    )

    node_source = (
        result.coefficients
        if result.explain_type in ("node", "both")
        else raw_data.get("node_coefficients")
    )
    edge_source = (
        edge_res.coefficients
        if edge_res is not None
        else (
            result.coefficients
            if result.explain_type == "edge"
            else (edge_raw.get("coefficients") if isinstance(edge_raw, dict) else None)
        )
    )

    atom_scores = _sanitize_viz_weights(node_source, n_atoms, fallback_val=0.0)  # type: ignore[arg-type]
    if atom_scores is None:
        atom_scores = np.zeros(n_atoms, dtype=np.float64)

    bond_scores = _sanitize_viz_weights(edge_source, n_bonds, fallback_val=0.0)  # type: ignore[arg-type]
    if bond_scores is None:
        bond_scores = np.zeros(n_bonds, dtype=np.float64)

    return _ChemicalPlotContext(
        mol=work_mol,
        smiles=resolved_smiles,
        graph=graph,
        mapping=mapping,
        atom_scores=atom_scores,
        bond_scores=bond_scores,
    )


def _tokenize_chemical_smiles(smiles: str) -> list[tuple[str, str]]:
    """Split a SMILES string into ``(token, kind)`` pairs.

    Args:
        smiles: SMILES string to tokenize.

    Returns:
        list[tuple[str, str]]: Sequence of ``(token, kind)`` pairs.

    """
    tokens: list[tuple[str, str]] = []
    for match in _CHEM_SMILES_TOKEN_RE.finditer(smiles):
        tok = match.group(0)
        if (
            (tok.startswith("[") and tok.endswith("]"))
            or tok in ("Cl", "Br", "Si", "Se", "Te")
            or tok
            in (
                "B",
                "C",
                "N",
                "O",
                "P",
                "S",
                "F",
                "I",
                "b",
                "c",
                "n",
                "o",
                "p",
                "s",
            )
        ):
            kind = "atom"
        elif tok in ("=", "#", ":", "/", "\\", "-"):
            kind = "bond"
        elif tok.isdigit() or tok.startswith("%"):
            kind = "ring"
        elif tok in ("(", ")"):
            kind = "branch"
        else:
            kind = "other"
        tokens.append((tok, kind))
    return tokens


def _align_chemical_tokens(ctx: _ChemicalPlotContext) -> list[_ChemicalTokenScore]:
    """Align atom attribution scores onto SMILES tokens using RDKit atom indices.

    Maps each atom token in ``ctx.smiles`` directly to its RDKit molecule atom
    index and corresponding attribution score via ``ctx.mapping`` when valid.

    Args:
        ctx: Resolved chemical plot context containing ``mol``, ``smiles``,
            ``mapping``, and ``atom_scores``.

    Returns:
        list[_ChemicalTokenScore]: Tokenized SMILES entries aligned with atom
            indices and attribution weights.

    Raises:
        ImportError: If ``rdkit.Chem`` is required and unavailable.

    """
    require_rdkit_chem()
    raw_tokens = _tokenize_chemical_smiles(ctx.smiles)
    n_atoms = int(ctx.mol.GetNumAtoms())
    raw_map = getattr(ctx.mapping, "atom_to_node", None) if ctx.mapping else None
    atom_to_node = raw_map if isinstance(raw_map, dict) else {}

    aligned: list[_ChemicalTokenScore] = []
    atom_cursor = 0
    for tok, kind in raw_tokens:
        if kind == "atom" and atom_cursor < n_atoms:
            mol_atom_idx = atom_cursor
            mapped_node = atom_to_node.get(mol_atom_idx, mol_atom_idx)
            score_idx = (
                int(mapped_node)
                if isinstance(mapped_node, (int, np.integer))
                and 0 <= int(mapped_node) < ctx.atom_scores.size
                else mol_atom_idx
            )
            score_val = (
                float(ctx.atom_scores[score_idx])
                if 0 <= score_idx < ctx.atom_scores.size
                else 0.0
            )
            aligned.append(
                _ChemicalTokenScore(
                    token=tok,
                    kind=kind,
                    score=score_val,
                    atom_idx=score_idx,
                    mol_atom_idx=mol_atom_idx,
                )
            )
            atom_cursor += 1
        else:
            aligned.append(_ChemicalTokenScore(token=tok, kind=kind, score=0.0))
    return aligned


def _derive_token_spans_for_atoms(
    tokens: Sequence[_ChemicalTokenScore],
    highlight_atom_indices: Sequence[int] | None,
    mol: Any | None = None,  # noqa: ANN401
    mapping: InstanceMapping | None = None,
    *,
    atom_only_edges: bool = True,
) -> list[tuple[int, int]]:
    """Map highlighted atom indices to exact SMILES token spans per ring/group.

    Resolves each target atom against ``mol_atom_idx`` (with ``node_to_atom``
    fallback), groups tokens strictly by complete rings present in
    ``highlight_atom_indices``, and avoids merging unrelated branches.

    Args:
        tokens: Aligned SMILES token entries produced by ``_align_chemical_tokens``.
        highlight_atom_indices: Optional sequence of atom or node indices to box.
        mol: Optional RDKit molecule used to inspect ``AtomRings()``.
        mapping: Optional ``InstanceMapping`` providing ``node_to_atom``.
        atom_only_edges: If ``True``, trims leading and trailing non-atom
            tokens from each resulting span.

    Returns:
        list[tuple[int, int]]: Sorted, non-overlapping inclusive ``(start, end)``
            token index spans.

    Raises:
        ValueError: Never raised directly; invalid indices are ignored safely.

    """
    if not highlight_atom_indices or not tokens:
        return []

    node_to_atom = (
        getattr(mapping, "node_to_atom", None) if mapping is not None else None
    )
    target_atoms: set[int] = set()
    for raw_idx in highlight_atom_indices:
        idx_int = int(raw_idx)
        if isinstance(node_to_atom, dict) and idx_int in node_to_atom:
            target_atoms.add(int(node_to_atom[idx_int]))
        else:
            target_atoms.add(idx_int)

    atom_to_tok: dict[int, int] = {}
    for tok_idx, item in enumerate(tokens):
        if item.kind == "atom" and item.mol_atom_idx is not None:
            atom_to_tok[int(item.mol_atom_idx)] = tok_idx

    matched_tok_indices = sorted(
        tok_idx for atom_idx, tok_idx in atom_to_tok.items() if atom_idx in target_atoms
    )
    if not matched_tok_indices:
        return []

    spans: list[tuple[int, int]] = []
    covered_atoms: set[int] = set()

    if mol is not None and hasattr(mol, "GetRingInfo"):
        with contextlib.suppress(Exception):
            for ring in mol.GetRingInfo().AtomRings():
                ring_atoms = [int(i) for i in ring]
                if len(ring_atoms) >= 3 and set(ring_atoms).issubset(target_atoms):
                    ring_toks = sorted(
                        atom_to_tok[a] for a in ring_atoms if a in atom_to_tok
                    )
                    if ring_toks:
                        spans.append((ring_toks[0], ring_toks[-1]))
                        covered_atoms.update(ring_atoms)

    leftover_toks = sorted(
        tok_idx
        for atom_idx, tok_idx in atom_to_tok.items()
        if atom_idx in target_atoms and atom_idx not in covered_atoms
    )
    if leftover_toks:
        start = prev = leftover_toks[0]
        for tok_idx in leftover_toks[1:]:
            if tok_idx == prev + 1:
                prev = tok_idx
            else:
                spans.append((start, prev))
                start = prev = tok_idx
        spans.append((start, prev))

    spans.sort(key=lambda pair: (pair[0], pair[1]))
    deduped: list[tuple[int, int]] = []
    for s_idx, e_idx in spans:
        if deduped and s_idx <= deduped[-1][1]:
            deduped[-1] = (deduped[-1][0], max(deduped[-1][1], e_idx))
        else:
            deduped.append((s_idx, e_idx))

    if not atom_only_edges:
        return deduped

    trimmed: list[tuple[int, int]] = []
    for s_idx, e_idx in deduped:
        while s_idx <= e_idx and tokens[s_idx].kind != "atom":
            s_idx += 1
        while e_idx >= s_idx and tokens[e_idx].kind != "atom":
            e_idx -= 1
        if s_idx <= e_idx:
            trimmed.append((s_idx, e_idx))
    return trimmed


def _render_mol_canvas_and_coords(
    mol: Any,  # noqa: ANN401
    width: int = 1280,
    height: int = 600,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Render a B&W RDKit 2-D molecule canvas and return atom pixel coordinates.

    Args:
        mol: RDKit molecule with 2-D conformer coordinates.
        width: Canvas width in pixels.
        height: Canvas height in pixels.

    Returns:
        tuple[np.ndarray | None, np.ndarray]: RGBA image array and atom coordinates.

    """
    draw_mod = __import__("rdkit.Chem.Draw", fromlist=["Draw"])
    rd_mol_draw = getattr(draw_mod, "rdMolDraw2D", None)
    cairo_cls = (
        getattr(rd_mol_draw, "MolDraw2DCairo", None)
        if rd_mol_draw is not None
        else None
    )
    if cairo_cls is None:
        return None, np.empty((0, 2), dtype=np.float64)

    n_atoms = int(mol.GetNumAtoms())
    drawer = cairo_cls(width, height)
    opts = drawer.drawOptions()
    opts.useBWAtomPalette()
    opts.bondLineWidth = 3.4
    opts.padding = 0.14

    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()

    coords = np.zeros((n_atoms, 2), dtype=np.float64)
    for idx in range(n_atoms):
        pt = drawer.GetDrawCoords(idx)
        coords[idx, 0] = float(pt.x)
        coords[idx, 1] = float(pt.y)

    png_bytes = drawer.GetDrawingText()
    rgba = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGBA"), dtype=np.uint8)
    return rgba, coords


def _build_chemical_gaussian_glow(
    width: int,
    height: int,
    pixel_coords: np.ndarray,
    atom_scores: np.ndarray,
    domain_max: float,
    pos_color: str = "#6a1b9a",
    neg_color: str = "#2e7d32",
    sigma_px: float = 16.0,
) -> np.ndarray:
    """Create Gaussian glow blobs over atom coordinates matching XSMILES styling.

    Args:
        width: Glow canvas width in pixels.
        height: Glow canvas height in pixels.
        pixel_coords: Atom ``(x, y)`` coordinates in pixel space.
        atom_scores: Per-atom attribution scores.
        domain_max: Positive normalization bound for attribution magnitudes.
        pos_color: Hex color for positive attributions.
        neg_color: Hex color for negative attributions.
        sigma_px: Gaussian blob standard deviation in pixels.

    Returns:
        np.ndarray: ``(height, width, 4)`` RGBA uint8 glow overlay.

    """
    if pixel_coords.shape[0] == 0 or atom_scores.size == 0:
        return np.zeros((height, width, 4), dtype=np.uint8)

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    pos_rgb = np.array(mcolors.to_rgb(pos_color), dtype=np.float64)
    neg_rgb = np.array(mcolors.to_rgb(neg_color), dtype=np.float64)
    pos_field = np.zeros((height, width), dtype=np.float64)
    neg_field = np.zeros((height, width), dtype=np.float64)

    denom = max(float(domain_max), 1e-12)
    safe_sigma = max(float(sigma_px), 1.0)
    two_sigma_sq = 2.0 * (safe_sigma**2)

    for idx in range(min(pixel_coords.shape[0], atom_scores.size)):
        val = float(atom_scores[idx])
        if not math.isfinite(val) or abs(val) < 1e-5:
            continue
        strength = min(1.0, (abs(val) / denom) ** 0.85)
        if strength < 0.06:
            continue
        cx, cy = float(pixel_coords[idx, 0]), float(pixel_coords[idx, 1])
        blob = strength * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / two_sigma_sq)
        if val > 0.0:
            np.maximum(pos_field, blob, out=pos_field)
        else:
            np.maximum(neg_field, blob, out=neg_field)

    pos_field = gaussian_filter(pos_field, sigma=1.25)
    neg_field = gaussian_filter(neg_field, sigma=1.25)
    peak = max(float(pos_field.max()), float(neg_field.max()), 1e-12)
    pos_field /= peak
    neg_field /= peak

    glow_rgba = np.zeros((height, width, 4), dtype=np.float64)
    use_pos = pos_field >= neg_field
    for ch in range(3):
        glow_rgba[:, :, ch] = np.where(use_pos, pos_rgb[ch], neg_rgb[ch])
    glow_rgba[:, :, 3] = np.clip(np.maximum(pos_field, neg_field) * 0.82, 0.0, 0.85)
    return np.clip(glow_rgba * 255.0, 0, 255).astype(np.uint8)


def _split_atom_components_by_bond(
    mol: Any,  # noqa: ANN401
    atom_indices: Sequence[int],
) -> list[list[int]]:
    """Group highlighted atoms into bonded connected components using RDKit bonds.

    Args:
        mol: RDKit molecule defining bond connectivity.
        atom_indices: Candidate atom indices to partition.

    Returns:
        list[list[int]]: Connected atom index groups sorted deterministically.

    """
    n_atoms = int(mol.GetNumAtoms())
    target = {int(i) for i in atom_indices if 0 <= int(i) < n_atoms}
    if not target:
        return []

    adj: dict[int, list[int]] = {i: [] for i in target}
    for bond in mol.GetBonds():
        u, v = int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())
        if u in target and v in target:
            adj[u].append(v)
            adj[v].append(u)

    visited: set[int] = set()
    components: list[list[int]] = []
    for start in sorted(target):
        if start in visited:
            continue
        comp: list[int] = []
        queue = deque([start])
        visited.add(start)
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        components.append(comp)
    return components


def _add_dashed_circle(
    ax: Any,  # noqa: ANN401
    center: tuple[float, float],
    radius: float,
    color: str,
    linewidth: float = 2.3,
) -> None:
    """Add a clipped dashed circle overlay to ``ax``.

    Args:
        ax: Target Matplotlib axes.
        center: Circle center ``(x, y)`` in pixel coordinates.
        radius: Circle radius in pixel units.
        color: Stroke color for the dashed circle.
        linewidth: Stroke width in points.

    """
    ax.add_patch(
        plt.Circle(  # type: ignore[attr-defined]
            center,
            radius=radius,
            facecolor="none",
            edgecolor=color,
            linewidth=linewidth,
            linestyle=(0, (1.5, 1.5)),
            clip_on=True,
            zorder=4,
        )
    )


def _draw_molecule_highlight_overlays(
    ax: Any,  # noqa: ANN401
    mol: Any,  # noqa: ANN401
    coords: np.ndarray,
    highlight_atom_indices: Sequence[int] | None,
    highlight_color: str,
    ring_padding_px: float = 12.0,
) -> None:
    """Draw individual dashed rings for highlighted rings and leftover atoms.

    Args:
        ax: Target Matplotlib axes.
        mol: RDKit molecule containing ring information and bond topology.
        coords: ``(n_atoms, 2)`` pixel coordinates for each atom.
        highlight_atom_indices: Optional atom indices to highlight.
        highlight_color: Hex or named color for highlight overlays.
        ring_padding_px: Outward padding in pixels around ring/component highlights.

    """
    if not highlight_atom_indices or coords.shape[0] == 0:
        return

    n_atoms = int(coords.shape[0])
    target_atoms = {int(i) for i in highlight_atom_indices if 0 <= int(i) < n_atoms}
    if not target_atoms:
        return

    pad = max(0.0, float(ring_padding_px))
    covered_atoms: set[int] = set()
    ring_info = mol.GetRingInfo() if hasattr(mol, "GetRingInfo") else None
    atom_rings = list(ring_info.AtomRings()) if ring_info is not None else []

    for ring in atom_rings:
        ring_atoms = [int(i) for i in ring if 0 <= int(i) < n_atoms]
        if len(ring_atoms) < 3 or not set(ring_atoms).issubset(target_atoms):
            continue
        pts = coords[ring_atoms]
        cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
        radii = np.linalg.norm(pts - np.array([cx, cy]), axis=1)
        max_r = float(np.max(radii))

        non_ring_coords = np.delete(coords, ring_atoms, axis=0)
        if non_ring_coords.shape[0] > 0:
            nearest_ext = float(
                np.min(np.linalg.norm(non_ring_coords - np.array([cx, cy]), axis=1))
            )
            max_allowed = max(max_r + 2.0, nearest_ext - 14.0)
            radius = min(max_r + pad, max_allowed)
        else:
            radius = max_r + pad

        _add_dashed_circle(
            ax=ax,
            center=(cx, cy),
            radius=max(18.0, radius),
            color=highlight_color,
            linewidth=2.4,
        )
        covered_atoms.update(ring_atoms)

    remaining = sorted(target_atoms - covered_atoms)
    for comp in _split_atom_components_by_bond(mol, remaining):
        pts = coords[comp]
        cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
        if len(comp) == 1:
            radius = 22.0 + pad * 0.5
        else:
            max_r = float(np.max(np.linalg.norm(pts - np.array([cx, cy]), axis=1)))
            radius = max(18.0, max_r + pad)
        _add_dashed_circle(
            ax=ax,
            center=(cx, cy),
            radius=radius,
            color=highlight_color,
            linewidth=2.2,
        )


def _draw_chemical_molecule_panel(
    ax: Any,  # noqa: ANN401
    ctx: _ChemicalPlotContext,
    domain_max: float,
    pos_color: str,
    neg_color: str,
    highlight_color: str,
    highlight_atom_indices: Sequence[int] | None,
    *,
    ring_padding_px: float = 12.0,
    glow_sigma_px: float = 16.0,
) -> None:
    """Draw the top 2-D molecular Gaussian-glow panel.

    Args:
        ax: Target Matplotlib axes for the molecule panel.
        ctx: Resolved chemical plot context.
        domain_max: Positive attribution scale bound.
        pos_color: Hex color for positive attributions.
        neg_color: Hex color for negative attributions.
        highlight_color: Hex color for dashed ring overlays.
        highlight_atom_indices: Optional atom indices to highlight.
        ring_padding_px: Padding in pixels around highlighted rings/components.
        glow_sigma_px: Gaussian blur width in pixels.

    """
    mol_w, mol_h = 1280, 600
    mol_rgba, coords = _render_mol_canvas_and_coords(ctx.mol, width=mol_w, height=mol_h)
    ax.set_facecolor("white")
    ax.axis("off")

    if mol_rgba is None or coords.shape[0] == 0:
        pos = (
            nx.spring_layout(ctx.graph, seed=42) if ctx.graph.number_of_nodes() else {}
        )
        nodes, edges = _get_ordered_nodes_and_edges(ctx.graph)
        if nodes:
            nx.draw_networkx_nodes(ctx.graph, pos=pos, nodelist=nodes, ax=ax)
            nx.draw_networkx_labels(ctx.graph, pos=pos, ax=ax)
        if edges:
            nx.draw_networkx_edges(ctx.graph, pos=pos, edgelist=edges, ax=ax)
        return

    glow = _build_chemical_gaussian_glow(
        width=mol_w,
        height=mol_h,
        pixel_coords=coords,
        atom_scores=ctx.atom_scores,
        domain_max=domain_max,
        pos_color=pos_color,
        neg_color=neg_color,
        sigma_px=glow_sigma_px,
    )
    mol_float = mol_rgba.astype(np.float64)
    bg_mask = (
        (mol_float[:, :, 0] > 248)
        & (mol_float[:, :, 1] > 248)
        & (mol_float[:, :, 2] > 248)
    )
    mol_float[bg_mask, 3] = 0.0

    ax.imshow(glow, zorder=1)
    ax.imshow(mol_float.astype(np.uint8), zorder=2)

    ax.set_xlim(0, mol_w)
    ax.set_ylim(mol_h, 0)
    ax.set_aspect("equal")

    _draw_molecule_highlight_overlays(
        ax=ax,
        mol=ctx.mol,
        coords=coords,
        highlight_atom_indices=highlight_atom_indices,
        highlight_color=highlight_color,
        ring_padding_px=ring_padding_px,
    )


def _draw_chemical_token_panel(
    ax: Any,  # noqa: ANN401
    tokens: Sequence[_ChemicalTokenScore],
    domain_max: float,
    pos_color: str,
    neg_color: str,
    highlight_color: str,
    highlight_token_spans: Sequence[tuple[int, int]] | None,
) -> None:
    """Draw signed SMILES token bars (positive up, negative down) and labels.

    Args:
        ax: Target Matplotlib axes for the token panel.
        tokens: Aligned SMILES token scores.
        domain_max: Positive attribution scale bound.
        pos_color: Hex color for positive attributions.
        neg_color: Hex color for negative attributions.
        highlight_color: Hex color for dashed span boxes.
        highlight_token_spans: Optional inclusive ``(start, end)`` token spans.

    """
    ax.set_facecolor("white")
    ax.axis("off")

    if not tokens:
        return

    n_tok = len(tokens)
    pos_rgb = np.array(mcolors.to_rgb(pos_color), dtype=np.float64)
    neg_rgb = np.array(mcolors.to_rgb(neg_color), dtype=np.float64)
    denom = max(float(domain_max), 1e-12)

    signed_heights: list[float] = []
    for item in tokens:
        score = float(item.score)
        if not math.isfinite(score) or abs(score) <= 1e-6:
            bar_h = 0.0
            bar_col = "#cfcfcf"
        else:
            strength = min(1.0, abs(score) / denom)
            bar_h = max(-1.0, min(1.0, score / denom)) * 0.80
            base_rgb = pos_rgb if score > 0.0 else neg_rgb
            blend = min(1.0, strength**1.05)
            bar_col = tuple((1.0 - blend) * 0.62 + blend * base_rgb)  # type: ignore[assignment]

        signed_heights.append(bar_h)
        ax.bar(
            len(signed_heights) - 1,
            bar_h,
            bottom=0.0,
            width=0.62,
            color=bar_col,
            edgecolor="#999999" if abs(bar_h) <= 1e-6 else "none",
            linewidth=0.4,
            zorder=2,
        )

    ax.axhline(0.0, color="#888888", linewidth=0.8, zorder=1)

    min_bar = min(signed_heights) if signed_heights else 0.0
    max_bar = max(signed_heights) if signed_heights else 0.0
    token_y = min(min_bar, 0.0) - 0.18
    val_y = token_y - 0.16

    for idx, item in enumerate(tokens):
        score = float(item.score)
        strength = min(1.0, abs(score) / denom) if math.isfinite(score) else 0.0
        active_col = pos_color if score > 0.0 else neg_color
        txt_col = active_col if (abs(score) > 1e-6 and strength > 0.50) else "#222222"
        num_col = active_col if (abs(score) > 1e-6 and strength > 0.50) else "#555555"
        disp_score = score if math.isfinite(score) else 0.0

        ax.text(
            idx,
            token_y,
            item.token,
            ha="center",
            va="center",
            fontsize=11.2,
            family="monospace",
            color=txt_col,
            zorder=3,
        )
        ax.text(
            idx,
            val_y,
            f"{disp_score:+.2f}",
            ha="center",
            va="top",
            fontsize=7.4,
            rotation=270,
            family="monospace",
            color=num_col,
            zorder=3,
        )

    if highlight_token_spans:
        box_bottom = val_y - 0.55
        box_top = max(max_bar, 0.15) + 0.12
        for start_i, end_i in highlight_token_spans:
            s_idx = max(0, int(start_i))
            e_idx = min(n_tok - 1, int(end_i))
            if s_idx <= e_idx:
                rect = plt.Rectangle(  # type: ignore[attr-defined]
                    (s_idx - 0.38, box_bottom),
                    (e_idx - s_idx) + 0.76,
                    box_top - box_bottom,
                    facecolor="none",
                    edgecolor=highlight_color,
                    linewidth=2.4,
                    linestyle=(0, (1.5, 1.5)),
                    clip_on=True,
                    zorder=5,
                )
                ax.add_patch(rect)

    y_bottom = (val_y - 0.65) if highlight_token_spans else (val_y - 0.55)
    y_top = max(max_bar, 0.25) + 0.15
    ax.set_xlim(-0.45, max(0.45, n_tok - 0.55))
    ax.set_ylim(y_bottom, y_top)


def plot_chemical_explanation(
    result: GraphXWhyResult,
    *,
    highlight_atom_indices: Sequence[int] | None = None,
    highlight_token_spans: Sequence[tuple[int, int]] | None = None,
    color_domain: tuple[float, float] | None = None,
    pos_color: str = "#6a1b9a",
    neg_color: str = "#2e7d32",
    highlight_color: str = "#8bc34a",
    ring_padding_px: float = 12.0,
    glow_sigma_px: float = 16.0,
    atom_only_edges: bool = True,
    save_path: str | Path | None = None,
    show_plot: bool = True,
) -> None:
    """Render an XSMILES-style molecular and token attribution plot from ``result``.

    Args:
        result: Explanation output object produced by ``GraphExplainer.explain``.
        highlight_atom_indices: Optional atom indices circled with dashed
            rings in the molecular panel.
        highlight_token_spans: Optional ``(start, end)`` token index ranges
            enclosed in dashed boxes in the SMILES bar panel.
        color_domain: Optional ``(min, max)`` scale bounds for normalizing
            attribution intensities.
        pos_color: Hex color for positive attribution values.
        neg_color: Hex color for negative attribution values.
        highlight_color: Hex color for dashed motif/span highlights.
        ring_padding_px: Outward padding in pixels around ring/component highlights.
        glow_sigma_px: Gaussian blur radius in pixels for the molecular glow.
        atom_only_edges: Trim leading/trailing non-atom tokens when ``True``.
        save_path: Optional output image path (``.png`` or ``.svg``).
        show_plot: If ``True``, display the figure interactively.

    Raises:
        ValueError: If ``result`` does not represent a valid chemical instance.
        ImportError: If RDKit is required to parse or render the molecule.

    """
    if get_rdkit_module() is None:
        require_rdkit_chem()

    ctx = _resolve_chemical_context(result)
    tokens = _align_chemical_tokens(ctx)

    n_atoms = int(ctx.mol.GetNumAtoms())
    if highlight_atom_indices is not None:
        out_of_range = [
            int(i) for i in highlight_atom_indices if int(i) < 0 or int(i) >= n_atoms
        ]
        if out_of_range:
            logger.warning(
                "Ignoring out-of-range highlight_atom_indices (%s) for molecule "
                "with %d atoms.",
                out_of_range,
                n_atoms,
            )

    all_abs = np.concatenate(
        [
            np.abs(ctx.atom_scores),
            np.abs(np.asarray([t.score for t in tokens], dtype=np.float64)),
        ]
    )
    finite_abs = all_abs[np.isfinite(all_abs)]
    auto_max = float(np.max(finite_abs)) if finite_abs.size > 0 else 1.0
    if color_domain is not None:
        finite_bounds = [
            abs(float(val)) for val in color_domain if math.isfinite(float(val))
        ]
        domain_max = (
            max(max(finite_bounds), 1e-12)
            if finite_bounds
            else (auto_max if auto_max > 1e-12 else 1.0)
        )
    else:
        domain_max = auto_max if auto_max > 1e-12 else 1.0

    fig_w = max(16.0, min(26.0, 0.27 * max(24, len(tokens))))
    fig, (ax_mol, ax_tokens) = plt.subplots(
        2,
        1,
        figsize=(fig_w, 9.0),
        gridspec_kw={"height_ratios": [2.6, 1.15]},
    )
    fig.patch.set_facecolor("white")

    resolved_spans = (
        list(highlight_token_spans)
        if highlight_token_spans is not None
        else _derive_token_spans_for_atoms(
            tokens,
            highlight_atom_indices,
            mol=ctx.mol,
            mapping=ctx.mapping,
            atom_only_edges=atom_only_edges,
        )
    )
    if highlight_atom_indices and not resolved_spans:
        logger.warning(
            "No SMILES token spans matched highlight_atom_indices=%s for SMILES '%s'.",
            list(highlight_atom_indices),
            ctx.smiles,
        )

    _draw_chemical_molecule_panel(
        ax=ax_mol,
        ctx=ctx,
        domain_max=domain_max,
        pos_color=pos_color,
        neg_color=neg_color,
        highlight_color=highlight_color,
        highlight_atom_indices=highlight_atom_indices,
        ring_padding_px=ring_padding_px,
        glow_sigma_px=glow_sigma_px,
    )
    _draw_chemical_token_panel(
        ax=ax_tokens,
        tokens=tokens,
        domain_max=domain_max,
        pos_color=pos_color,
        neg_color=neg_color,
        highlight_color=highlight_color,
        highlight_token_spans=resolved_spans,
    )

    plt.tight_layout(h_pad=0.10)
    _save_and_finalize_figure(
        fig=fig,
        save_path=save_path,
        show_plot=show_plot,
        log_message=f"Chemical explanation plot saved to: {save_path}",
    )
