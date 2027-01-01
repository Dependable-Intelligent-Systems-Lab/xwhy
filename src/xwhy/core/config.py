"""Explainer config abstractions."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from xwhy.core.types import BatchFormat
from xwhy.distance.types import DistanceType
from xwhy.models.classification.types import ClassificationType
from xwhy.models.embeddings.types import EmbeddingType
from xwhy.models.segmentation.types import SegmentationType
from xwhy.perturbation.types import SuperpixelType
from xwhy.providers.types import ProviderType
from xwhy.surrogate.types import SurrogateType


class ExplainerConfig(BaseModel):
    """Explainer config."""

    seed: int = 42
    epsilon: float = Field(default=0.01, ge=0.0)
    kernel_width: float = Field(default=0.5, gt=0.0)
    ridge_alpha: float = Field(default=1.0, ge=0.0)

    num_perturbations: int = Field(default=50, gt=0)
    min_valid_ratio: float = Field(default=0.5, gt=0.0, le=1.0)
    surrogate_type: SurrogateType | str = SurrogateType.LIME
    use_best_surrogate: bool = True


class LLMConfig(ExplainerConfig):
    """Configuration for the LLM explainer."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
    )

    provider_type: ProviderType | str = ProviderType.OPENAI
    model_name: str = "gpt-3.5-turbo-instruct"
    max_tokens: int = Field(default=200, gt=0)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_retries: int = Field(default=7, ge=0)
    delay: float | None = Field(default=None, ge=0.0)
    normalization_method: Literal["linear", "inverse"] = "linear"
    embedding_type: EmbeddingType | str = EmbeddingType.WORD2VEC
    distance_type: DistanceType | str = DistanceType.WASSERSTEIN

    return_p_value: bool = False
    n_bootstrap: int = Field(default=100, gt=0)


class ImageClassificationConfig(ExplainerConfig):
    """Configuration for the Image Classification explainer."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
    )

    use_model_preprocess: bool = True

    use_embedding_model: bool = False
    embedding_type: EmbeddingType | str = EmbeddingType.DINOV2

    classification_type: ClassificationType | str = ClassificationType.INCEPTION_V3

    # Custom Model
    custom_model: Any = None
    custom_preprocess: Callable[..., Any] | None = None
    categories: Any = None

    class_of_interest: int | None = None

    use_segmentation_model: bool = True
    segmentation_type: SegmentationType | str = SegmentationType.DEEPLABV3_RESNET101
    device: str = "cpu"  # or "cuda"

    # Superpixel Segmentation Method
    superpixel_type: SuperpixelType | str = SuperpixelType.QUICKSHIFT

    # Quickshift Parameters
    kernel_size: int = Field(default=4, ge=1)
    max_dist: int = Field(default=200, gt=0)
    ratio: float = Field(default=0.2, gt=0.0, le=1.0)

    # SLIC Parameters
    n_segments: int = Field(default=100, gt=0)
    compactness: float = Field(default=1.0, gt=0.0)

    # Felzenszwalb Parameters
    scale: float = Field(default=1.0, gt=0.0)
    min_size: int = Field(default=20, ge=1)

    # Shared SLIC & Felzenszwalb Parameter (0.0 disables Gaussian smoothing)
    sigma: float = Field(default=1.0, ge=0.0)

    keep_probability: float = Field(default=0.5, gt=0.0, le=1.0)

    distance_type: DistanceType | str = DistanceType.WASSERSTEIN

    num_top_features: int = Field(default=4, gt=0)
    num_top_predictions: int = Field(default=5, gt=0)

    return_p_value: bool = False
    n_bootstrap: int = Field(default=100, gt=0)


class TabularConfig(ExplainerConfig):
    """Configuration for the Tabular explainer."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
    )

    mode: Literal["classification", "regression"] = "classification"
    num_distribution_samples: int = Field(default=100, gt=0)
    local_noise: float = Field(default=0.05, ge=0.0)
    perturbation_noise: float = Field(default=0.4, ge=0.0)
    distance_type: DistanceType | str = DistanceType.WASSERSTEIN
    device: str = "cpu"
    validate_normalization: bool = True
    return_p_value: bool = False
    n_bootstrap: int = Field(default=100, gt=0)


class ImageGenerationAndEditingConfig(ExplainerConfig):
    """Configuration for the Image Generation and Editing explainer."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
    )

    # Base Provider & Model Settings
    # provider_type is strictly used ONLY when engine_type == "provider"
    provider_type: ProviderType | str | None = Field(default=ProviderType.OPENAI)
    engine_type: Literal["provider", "custom", "pipeline"] = "provider"
    model_name: str = "dall-e-3"
    max_retries: int = Field(default=7, ge=0)
    delay: float | None = Field(default=None, ge=0.0)

    # Custom Model Injection
    custom_model: Any = None
    custom_generate_fn: Callable[..., Any] | None = None

    # Core Shared Generation Parameters
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    # Explainer Components
    use_image_embedding_model: bool = False
    image_embedding_type: EmbeddingType | str = EmbeddingType.DINOV2
    text_embedding_type: EmbeddingType | str = EmbeddingType.WORD2VEC

    use_segmentation_model: bool = True
    segmentation_type: SegmentationType | str = SegmentationType.DEEPLABV3_RESNET101

    # Core Explainability Settings
    output_dir: str = "outputs"
    device: str = "cpu"  # or "cuda"
    normalization_method: Literal["linear", "inverse"] = "linear"
    image_distance_type: DistanceType | str = DistanceType.WASSERSTEIN
    text_distance_type: DistanceType | str = DistanceType.WASSERSTEIN

    return_p_value: bool = False
    n_bootstrap: int = Field(default=100, gt=0)


class TextConfig(ExplainerConfig):
    """Configuration for the Text explainer."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
        arbitrary_types_allowed=True,
    )

    model: Any = None
    predict_fn: Callable[..., Any] | None = None
    embedding_type: EmbeddingType | str = EmbeddingType.WORD2VEC
    distance_type: DistanceType | str = DistanceType.WASSERSTEIN

    return_p_value: bool = False
    n_bootstrap: int = Field(default=100, gt=0)


class PointCloudConfig(ExplainerConfig):
    """Configuration for the Point Cloud explainer."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
    )

    custom_model: Any | None = None
    custom_predict_fn: Callable[..., Any] | None = None

    num_clusters: int = Field(default=8, gt=0)
    num_top_features: int = Field(default=4, gt=0)
    removal_probability: float = Field(default=0.3, ge=0.0, le=1.0)
    max_iters: int = Field(default=50, gt=0)
    device: str = "cpu"

    clustering_mode: Literal["kmeans", "precomputed"] = "kmeans"
    distance_type: DistanceType | str = DistanceType.WASSERSTEIN
    distance_mode: Literal["mask", "spatial", "latent"] = "mask"

    return_p_value: bool = False
    n_bootstrap: int = Field(default=100, gt=0)


class ModelAdapterConfig(BaseModel):
    """Grouped runtime and input-contract settings for graph model adapters.

    Attributes:
        batch_size: Optional positive batch size used during model inference.
        target_class_idx: Optional target class index for multi-class outputs.
        output_key: Optional key for extracting predictions from mapping or
            structured model outputs.
        reference_idx: Optional index of the unperturbed reference graph in a
            batch used to infer the target class when ``target_class_idx`` is
            ``None``.
        input_spec: Optional declarative input contract controlling graph
            collation. Accepts a ``BatchFormat`` literal (e.g., ``"dense"`` or
            ``"edge_tensors"``), a mapping of ``GraphInputSpec`` fields, or a
            ``GraphInputSpec`` instance.
        builder_name: Optional identifier of a registered batch builder.

    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
        arbitrary_types_allowed=True,
    )

    batch_size: int | None = Field(default=None, gt=0)
    target_class_idx: int | None = Field(default=None, ge=0)
    output_key: str | None = None
    reference_idx: int | None = Field(default=None, ge=0)
    input_spec: BatchFormat | Mapping[str, Any] | None = None
    builder_name: str | None = None


class GraphConfig(ExplainerConfig):
    """Configuration for the graph and SMILES explainer.

    Attributes:
        output_dir: Directory path where explainer outputs are written.
        device: Execution device identifier such as ``"cpu"`` or ``"cuda"``.
        model: Optional pre-instantiated model or ``BaseGraphModelAdapter``.
        model_adapter: Single source of truth for adapter runtime settings,
            inference batching, output extraction, and graph collation.
        instance: Optional target input instance such as a graph or SMILES string.
        include_explicit_hs: Whether to include explicit hydrogens when adapting
            molecular inputs.
        perturbation_mode: Perturbation strategy, either ``"soft"`` or ``"hard"``.
        explain_mode: Target explanation granularity, ``"both"``, ``"node"``, or
            ``"edge"``.
        distance_type: Distance metric used to compare perturbed and reference graphs.
        spectral_target_idx: Index used when selecting spectral distance components.
        spectral_sign_reduction: Reduction rule (``"min"`` or ``"max"``) applied to
            spectral distance signs.
        find_best_linear_surrogate: Whether to select the best linear surrogate
            automatically.
        surrogate_type: Surrogate model type used to approximate local behavior.
        num_top_features: Number of top-ranked features to report.
        sparsity_top_k: Maximum number of largest-magnitude coefficients to keep after
            fitting, or ``None`` to disable sparsification.

    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
    )

    # Core Explainability Settings
    output_dir: str = "outputs"
    device: str = "cpu"  # or "cuda"

    # Optional pre-instantiated model or BaseGraphModelAdapter passed directly
    # into the configuration instead of building a benchmark model from scratch.
    model: Any = None

    # Single consolidated configuration for graph model adapter execution.
    model_adapter: ModelAdapterConfig = Field(default_factory=ModelAdapterConfig)

    # Optional target input instance (e.g., graph, sample object, or container)
    # associated with this experiment configuration.
    instance: Any = None
    include_explicit_hs: bool = False

    # Perturbation strategy:
    #   "soft" - zero node/edge features, keep topology
    #   "hard" - delete nodes/edges
    perturbation_mode: Literal["soft", "hard"] = "hard"

    # Target explanation mode: 'both', 'node', or 'edge'
    explain_mode: Literal["both", "node", "edge"] = "both"

    # Distance selection parameters
    distance_type: DistanceType | str = DistanceType.WASSERSTEIN
    spectral_target_idx: int = Field(default=4, ge=0)
    spectral_sign_reduction: Literal["min", "max"] = "min"

    # Surrogate configuration
    find_best_linear_surrogate: bool = True
    surrogate_type: SurrogateType | str = SurrogateType.LIME
    # Number of top influential features to identify.
    num_top_features: int = Field(default=10, gt=0)
    # If set, keep only the top-k largest-magnitude coefficients after the
    # surrogate is fitted. None disables sparsification.
    # A good starting value for logic-style motifs is 5-8.
    sparsity_top_k: int | None = Field(default=None, ge=1)

    def resolved_model_adapter(self) -> ModelAdapterConfig:
        """Return the consolidated ``ModelAdapterConfig`` for this configuration.

        Returns:
            ModelAdapterConfig: Active model adapter settings.

        """
        return self.model_adapter
