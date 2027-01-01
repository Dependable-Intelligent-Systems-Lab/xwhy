"""Generate the public API index, object pages, and internal module reference."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import mkdocs_gen_files

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.api_reference import discover_public_api, render_api_index  # noqa: E402

SHADOWED_MODULE_PREFIXES: tuple[str, ...] = (
    "xwhy.models.graph.graph",
    "xwhy.models.graph.adapters",
)

SKIP_UNCOLLECTABLE_GRAPH_MODULES = (
    os.environ.get("XWHY_SKIP_UNCOLLECTABLE_GRAPH_DOCS", "1") == "1"
)


def _module_name(path: Path) -> str:
    """Return a Python module name for a source path."""
    relative = path.relative_to(SRC_ROOT).with_suffix("")
    parts = list(relative.parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _matches_prefix(module: str, prefixes: tuple[str, ...]) -> bool:
    """Return whether ``module`` equals or is nested under any prefix."""
    return any(
        module == prefix or module.startswith(f"{prefix}.")
        for prefix in prefixes
    )


def _is_shadowed_module(source_path: Path, module: str) -> bool:
    """Return whether a module file should be skipped from reference generation."""
    if SKIP_UNCOLLECTABLE_GRAPH_MODULES and _matches_prefix(
        module, SHADOWED_MODULE_PREFIXES
    ):
        return True
    if source_path.name != "__init__.py" and source_path.with_suffix("").is_dir():
        return True
    return False


def _is_module_or_package(dotted_path: str) -> bool:
    """Return whether ``dotted_path`` resolves to a module file or package."""
    base = SRC_ROOT.joinpath(*dotted_path.split("."))
    return base.with_suffix(".py").is_file() or (base / "__init__.py").is_file()


def _generated_object_path(origin: str) -> Path:
    """Return a collision-free output path under ``reference/generated``."""
    parts = origin.split(".")
    base = Path("reference", "generated", *parts)
    # Avoid colliding with reference/generated/<pkg>/index.md when origin is a module/package.
    if _is_module_or_package(origin):
        return base / "object.md"
    return base.with_suffix(".md")


objects = discover_public_api()

with mkdocs_gen_files.open("reference/index.md", "w") as index_file:
    index_file.write(render_api_index(objects))
mkdocs_gen_files.set_edit_path("reference/index.md", "scripts/api_reference.py")

generated_targets: set[str] = set()
seen_object_paths: set[Path] = set()

for item in objects:
    object_path = _generated_object_path(item.origin)
    if object_path in seen_object_paths:
        continue
    seen_object_paths.add(object_path)
    generated_targets.add(item.origin)

    with mkdocs_gen_files.open(object_path, "w") as object_file:
        object_file.write(
            "\n".join(
                [
                    f"# `{item.public_path}`",
                    "",
                    f"::: {item.origin}",
                    "    options:",
                    "      show_root_heading: false",
                    "      show_root_full_path: true",
                    "      members_order: source",
                    "",
                ]
            )
        )
    mkdocs_gen_files.set_edit_path(
        object_path, item.source_path.relative_to(PROJECT_ROOT)
    )

for source_path in sorted((SRC_ROOT / "xwhy").rglob("*.py")):
    if source_path.name == "__main__.py":
        continue
    module = _module_name(source_path)
    if _is_shadowed_module(source_path, module):
        continue

    module_path = Path("reference", *module.split("."))
    if source_path.name == "__init__.py":
        module_path = module_path / "index.md"
    else:
        module_path = module_path.with_suffix(".md")

    module_options = [
        "    options:",
        "      show_root_heading: false",
        "      show_root_full_path: true",
        "      members_order: source",
    ]
    if any(target.startswith(f"{module}.") for target in generated_targets):
        module_options.append("      members: false")

    with mkdocs_gen_files.open(module_path, "w") as module_file:
        module_file.write(
            "\n".join(
                [
                    f"# `{module}`",
                    "",
                    f"::: {module}",
                    *module_options,
                    "",
                ]
            )
        )
    mkdocs_gen_files.set_edit_path(module_path, source_path.relative_to(PROJECT_ROOT))

with mkdocs_gen_files.open("reference/SUMMARY.md", "w") as nav_file:
    nav_file.write("* [API Reference](index.md)\n")
