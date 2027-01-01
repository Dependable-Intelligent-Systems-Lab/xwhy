"""Visualization plotting functions for XWhy results."""

from __future__ import annotations

import importlib
from typing import Any

_SYMBOL_TO_MODULE: dict[str, str] = {
    "BaseTextPlotter": "xwhy.plots.base",
    "TextPlotterFactory": "xwhy.plots.factory",
    "get_image_and_mask": "xwhy.plots.image",
    "image_boundaries": "xwhy.plots.image",
    "image_heatmap": "xwhy.plots.image",
    "image_regions": "xwhy.plots.image",
    "image_regions_side_by_side": "xwhy.plots.image",
    "plot_image": "xwhy.plots.image",
    "bar": "xwhy.plots.plots",
    "beeswarm": "xwhy.plots.plots",
    "decision": "xwhy.plots.plots",
    "embedding": "xwhy.plots.plots",
    "force": "xwhy.plots.plots",
    "group_difference": "xwhy.plots.plots",
    "heatmap": "xwhy.plots.plots",
    "image": "xwhy.plots.plots",
    "image_to_text": "xwhy.plots.plots",
    "initjs": "xwhy.plots.plots",
    "monitoring": "xwhy.plots.plots",
    "partial_dependence": "xwhy.plots.plots",
    "plot_feature_bar_chart": "xwhy.plots.plots",
    "plot_feature_box_plot": "xwhy.plots.plots",
    "scatter": "xwhy.plots.plots",
    "text": "xwhy.plots.plots",
    "text_heatmap": "xwhy.plots.plots",
    "violin": "xwhy.plots.plots",
    "waterfall": "xwhy.plots.plots",
    "create_clean_3d_layout": "xwhy.plots.point_cloud",
    "create_point_cloud_trace": "xwhy.plots.point_cloud",
    "create_rotation_frames": "xwhy.plots.point_cloud",
    "display_plotly_figure": "xwhy.plots.point_cloud",
    "plot_3d_mesh": "xwhy.plots.point_cloud",
    "plot_3d_point_cloud": "xwhy.plots.point_cloud",
    "plot_colored_3d_point_cloud": "xwhy.plots.point_cloud",
    "plot_point_cloud": "xwhy.plots.point_cloud",
    "plot_point_cloud_clusters": "xwhy.plots.point_cloud",
    "plot_dataset": "xwhy.plots.tabular",
    "plot_explanation_waterfall": "xwhy.plots.tabular",
    "plot_feature_contributions": "xwhy.plots.tabular",
    "plot_method_contributions": "xwhy.plots.tabular",
    "NativeHeatmapPlotter": "xwhy.plots.text",
    "TextPlotterType": "xwhy.plots.types",
    "Explanation": "xwhy.plots.visualisation",
}

__all__ = sorted(_SYMBOL_TO_MODULE.keys())


def __getattr__(name: str) -> Any:  # noqa: ANN401
    """Lazily resolve and cache exported plotting symbols on first access.

    Args:
        name: Requested attribute name from ``xwhy.plots``.

    Returns:
        Any: Imported plotting class, factory, or function.

    Raises:
        AttributeError: If ``name`` is not exported by ``xwhy.plots``.

    """
    module_name = _SYMBOL_TO_MODULE.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module = importlib.import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return sorted public symbol names for introspection and autocomplete.

    Returns:
        list[str]: Sorted list of exported attribute names.

    """
    return sorted(set(globals().keys()) | set(__all__))
