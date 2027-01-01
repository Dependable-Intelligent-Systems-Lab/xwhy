"""Visualization plotting functions for XWhy results."""

from __future__ import annotations

import importlib
from typing import Any

_SYMBOL_TO_MODULE: dict[str, str] = {
    "BaseTextPlotter": "xwhy.plots.base",
    "Explanation": "xwhy.plots.visualisation",
    "NativeHeatmapPlotter": "xwhy.plots.text",
    "TextPlotterFactory": "xwhy.plots.factory",
    "TextPlotterType": "xwhy.plots.types",
    "bar": "xwhy.plots.plots",
    "beeswarm": "xwhy.plots.plots",
    "create_clean_3d_layout": "xwhy.plots.point_cloud",
    "create_point_cloud_trace": "xwhy.plots.point_cloud",
    "create_rotation_frames": "xwhy.plots.point_cloud",
    "decision": "xwhy.plots.plots",
    "display_plotly_figure": "xwhy.plots.point_cloud",
    "embedding": "xwhy.plots.plots",
    "force": "xwhy.plots.plots",
    "get_image_and_mask": "xwhy.plots.image",
    "group_difference": "xwhy.plots.plots",
    "heatmap": "xwhy.plots.plots",
    "image": "xwhy.plots.plots",
    "image_boundaries": "xwhy.plots.image",
    "image_heatmap": "xwhy.plots.image",
    "image_regions": "xwhy.plots.image",
    "image_regions_side_by_side": "xwhy.plots.image",
    "image_to_text": "xwhy.plots.plots",
    "initjs": "xwhy.plots.plots",
    "monitoring": "xwhy.plots.plots",
    "partial_dependence": "xwhy.plots.plots",
    "plot_3d_mesh": "xwhy.plots.point_cloud",
    "plot_3d_point_cloud": "xwhy.plots.point_cloud",
    "plot_colored_3d_point_cloud": "xwhy.plots.point_cloud",
    "plot_dataset": "xwhy.plots.tabular",
    "plot_explanation_waterfall": "xwhy.plots.tabular",
    "plot_feature_bar_chart": "xwhy.plots.plots",
    "plot_feature_box_plot": "xwhy.plots.plots",
    "plot_feature_contributions": "xwhy.plots.tabular",
    "plot_image": "xwhy.plots.image",
    "plot_method_contributions": "xwhy.plots.tabular",
    "plot_point_cloud": "xwhy.plots.point_cloud",
    "plot_point_cloud_clusters": "xwhy.plots.point_cloud",
    "scatter": "xwhy.plots.plots",
    "text": "xwhy.plots.plots",
    "text_heatmap": "xwhy.plots.plots",
    "violin": "xwhy.plots.plots",
    "waterfall": "xwhy.plots.plots",
}

__all__: list[str] = [
    "BaseTextPlotter",
    "Explanation",
    "NativeHeatmapPlotter",
    "TextPlotterFactory",
    "TextPlotterType",
    "bar",
    "beeswarm",
    "create_clean_3d_layout",
    "create_point_cloud_trace",
    "create_rotation_frames",
    "decision",
    "display_plotly_figure",
    "embedding",
    "force",
    "get_image_and_mask",
    "group_difference",
    "heatmap",
    "image",
    "image_boundaries",
    "image_heatmap",
    "image_regions",
    "image_regions_side_by_side",
    "image_to_text",
    "initjs",
    "monitoring",
    "partial_dependence",
    "plot_3d_mesh",
    "plot_3d_point_cloud",
    "plot_colored_3d_point_cloud",
    "plot_dataset",
    "plot_explanation_waterfall",
    "plot_feature_bar_chart",
    "plot_feature_box_plot",
    "plot_feature_contributions",
    "plot_image",
    "plot_method_contributions",
    "plot_point_cloud",
    "plot_point_cloud_clusters",
    "scatter",
    "text",
    "text_heatmap",
    "violin",
    "waterfall",
]


def __getattr__(name: str) -> Any:  # noqa: ANN401
    """Lazily resolve, cache, and return an exported plotting symbol.

    Args:
        name: Requested attribute name from ``xwhy.plots``.

    Returns:
        Any: Imported plotting class, factory, or function.

    Raises:
        AttributeError: If ``name`` is not registered in ``_SYMBOL_TO_MODULE``
            or cannot be resolved from the target module.

    """
    module_name = _SYMBOL_TO_MODULE.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module = importlib.import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return sorted public and cached attribute names for introspection.

    Args:
        None.

    Returns:
        list[str]: Sorted list of exported and currently loaded names.

    Raises:
        None.

    """
    return sorted(set(globals().keys()) | set(__all__))
