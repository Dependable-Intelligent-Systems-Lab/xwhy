"""Image explainer."""

from __future__ import annotations

import inspect
import os
import random
import time
from collections.abc import Callable
from typing import Any, Literal, cast

import numpy as np
import skimage.transform
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from PIL import Image
from tqdm import tqdm

from xwhy.core.config import ImageClassificationConfig, ImageGenerationAndEditingConfig
from xwhy.core.explainer import BaseExplainer
from xwhy.core.result import (
    ImageClassificationXWhyResult,
    ImageGenerationAndEditingXWhyResult,
)
from xwhy.core.states import (
    ImageClassificationState,
    ImageGenerationAndEditingState,
)
from xwhy.core.types import BaseImageGenerationAndEditing
from xwhy.distance.calculator import calculate_distance
from xwhy.distance.normalization import DistanceNormalizer
from xwhy.distance.types import DistanceType
from xwhy.logger import logger
from xwhy.metrics.image import ImageCoverageMetrics
from xwhy.metrics.regression import RegressionMetrics
from xwhy.models.classification.custom_torch import CustomTorchClassification
from xwhy.models.classification.factory import ClassificationFactory
from xwhy.models.classification.types import ClassificationType
from xwhy.models.embeddings.factory import EmbeddingFactory
from xwhy.models.embeddings.types import EmbeddingType
from xwhy.models.image_generation_and_editing.custom import (
    CustomImageGenerationAndEditingModel,
)
from xwhy.models.segmentation.factory import SegmentationFactory
from xwhy.models.segmentation.types import SegmentationType
from xwhy.perturbation.image import ImagePerturbation
from xwhy.perturbation.text import TextPerturbation
from xwhy.perturbation.types import SuperpixelType
from xwhy.providers.base import BaseProvider
from xwhy.providers.openai import OpenAIProvider
from xwhy.providers.resolver import ProviderResolver
from xwhy.providers.types import ProviderType
from xwhy.surrogate.factory import SurrogateFactory
from xwhy.surrogate.trainer import SurrogateTrainer
from xwhy.surrogate.types import SurrogateType
from xwhy.utils.image import (
    get_segmentation_mask,
    load_image_as_tensor,
    numpy_image_to_tensor,
    tensor_to_numpy_image,
)
from xwhy.utils.io import save_data_to_pickle, save_perturbation_data_to_csv


class ImageClassificationExplainer(BaseExplainer):
    """Explainer for image classification models.

    This explainer loads all required runtime resources only once and can
    explain multiple images throughout its lifetime.
    """

    def __init__(
        self,
        config: ImageClassificationConfig | None = None,
        custom_model: Any = None,  # noqa: ANN401
        custom_preprocess: Any = None,  # noqa: ANN401
        categories: Any = None,  # noqa: ANN401
        class_of_interest: int | None = None,
        classification_type: str | ClassificationType = ClassificationType.INCEPTION_V3,
        use_model_preprocess: bool = True,
        use_embedding_model: bool = False,
        embedding_type: str | EmbeddingType = EmbeddingType.DINOV2,
        use_segmentation_model: bool = True,
        segmentation_type: str
        | SegmentationType = SegmentationType.DEEPLABV3_RESNET101,
        device: str = "cpu",
        seed: int = 42,
        epsilon: float = 0.0,
        kernel_width: float = 0.5,
        ridge_alpha: float = 1.0,
        superpixel_type: str | SuperpixelType = SuperpixelType.QUICKSHIFT,
        kernel_size: int = 4,
        max_dist: int = 200,
        ratio: float = 0.2,
        n_segments: int = 100,
        compactness: float = 1.0,
        scale: float = 1.0,
        min_size: int = 20,
        sigma: float = 1.0,
        num_perturbations: int = 150,
        keep_probability: float = 0.5,
        min_valid_ratio: float = 0.5,
        distance_type: str | DistanceType = DistanceType.WASSERSTEIN,
        surrogate_type: str | SurrogateType = SurrogateType.LIME,
        use_best_surrogate: bool = True,
        num_top_features: int = 4,
        num_top_predictions: int = 5,
        return_p_value: bool = False,
        n_bootstrap: int = 1000,
    ) -> None:
        """Initialize the Image Classification explainer.

        Args:
            config: Optional configuration for the explainer.
            custom_model: Optional user-defined PyTorch classification
                model (nn.Module).
            custom_preprocess: Optional preprocessing transform pipeline for
                the custom model.
            categories: Optional list of human-readable class names corresponding
                to model outputs.
            class_of_interest: The label ID of the object to evaluate.
            classification_type: Type of the classification model to explain.
            use_model_preprocess: Whether to use the classification model's
                official preprocessing.
            use_embedding_model: Whether an image embedding model should be used.
            embedding_type: Embedding method for Image Embedding.
            use_segmentation_model: Whether an image segmentation model should be used.
            segmentation_type: Segmentation method for extracting object masks.
            device: Device type name.
            seed: Random seed for reproducibility.
            epsilon: Numerical stability constant.
            kernel_width: Kernel width for similarity weights.
            ridge_alpha: Ridge regularization strength.
            superpixel_type: Superpixel segmentation algorithm used to partition
                the image into interpretable regions.
            kernel_size: Kernel size used during superpixel generation.
            max_dist: Maximum superpixel search distance.
            ratio: Sampling ratio used by the superpixel algorithm.
            n_segments: Approximate number of superpixel segments to generate.
            compactness: Trade-off between color similarity and spatial proximity
                for superpixel generation.
            scale: Observation scale parameter for Felzenszwalb segmentation
                (higher values produce larger clusters).
            min_size: Minimum component size (in pixels) enforced for superpixels.
            sigma: Width (standard deviation) of the Gaussian smoothing kernel
                applied prior to segmentation.
            num_perturbations: Number of perturbed samples.
            keep_probability: Probability of keeping a superpixel (value = 1).
            min_valid_ratio: Minimum proportion of valid (non-NaN/non-infinite)
                perturbation evaluations required for reliable surrogate training.
            distance_type: Distance metric name.
            surrogate_type: Surrogate model name.
            use_best_surrogate: Find best surrogate model dynamically.
            num_top_features: Number of important regions to highlight.
            num_top_predictions: Number of predictions to explain.
            return_p_value: Whether to compute statistical significance
                (p-values) for computed distances using bootstrap sampling.
            n_bootstrap: Number of bootstrap iterations for p-value estimation.

        Raises:
            ValueError: If `distance_type` is not a valid numeric distance metric.

        """
        distance_type = DistanceType.from_str(distance_type)

        if not distance_type.is_numeric_metric:
            raise ValueError(
                f"Invalid distance metric '{distance_type}' "
                "for ImageClassificationExplainer. Must be a numeric distance."
            )

        classification_type = ClassificationType.from_str(classification_type)
        embedding_type = EmbeddingType.from_str(embedding_type)
        segmentation_type = SegmentationType.from_str(segmentation_type)
        surrogate_type = SurrogateType.from_str(surrogate_type)
        superpixel_type = SuperpixelType.from_str(superpixel_type)

        if config is None:
            config = ImageClassificationConfig(
                custom_model=custom_model,
                custom_preprocess=custom_preprocess,
                categories=categories,
                class_of_interest=class_of_interest,
                classification_type=classification_type,
                use_model_preprocess=use_model_preprocess,
                use_embedding_model=use_embedding_model,
                embedding_type=embedding_type,
                use_segmentation_model=use_segmentation_model,
                segmentation_type=segmentation_type,
                device=device,
                seed=seed,
                epsilon=epsilon,
                kernel_width=kernel_width,
                ridge_alpha=ridge_alpha,
                superpixel_type=superpixel_type,
                kernel_size=kernel_size,
                max_dist=max_dist,
                ratio=ratio,
                n_segments=n_segments,
                compactness=compactness,
                scale=scale,
                min_size=min_size,
                sigma=sigma,
                num_perturbations=num_perturbations,
                keep_probability=keep_probability,
                min_valid_ratio=min_valid_ratio,
                distance_type=distance_type,
                surrogate_type=surrogate_type,
                use_best_surrogate=use_best_surrogate,
                num_top_features=num_top_features,
                num_top_predictions=num_top_predictions,
                return_p_value=return_p_value,
                n_bootstrap=n_bootstrap,
            )

        if config.device is None:
            config.device = "cuda" if torch.cuda.is_available() else "cpu"

        if (
            getattr(config, "use_best_surrogate", True)
            or not config.surrogate_type.is_linear_model  # type: ignore[attr-defined]
        ):
            logger.warning(
                "Using a non-linear surrogate model or enabling 'use_best_surrogate' "
                "can replace a black-box model with another complex model, "
                "sacrificing local interpretability. The scientific community highly "
                "recommends utilizing simple linear models (e.g., LIME, OLS) to "
                "guarantee transparent and additive feature attributions."
            )

        super().__init__(config)

        self.state = ImageClassificationState(
            device_=torch.device(config.device),
        )

        self._initialize()

    def _initialize(self) -> None:
        """Initialize runtime resources."""
        # 1. Load Classification Model
        if getattr(self.config, "custom_model", None) is not None:
            logger.info("Loading custom classification model...")

            if not isinstance(self.config.custom_model, nn.Module):  # type: ignore
                raise TypeError(
                    "The provided 'custom_model' must be an instance "
                    "of torch.nn.Module."
                )

            self.state.classification_model = CustomTorchClassification(
                model=self.config.custom_model,  # type: ignore
                preprocess_fn=getattr(self.config, "custom_preprocess", None),
                categories=getattr(self.config, "categories", None),
                device=self.state.device,
            )
            self.state.classification_model.load()

            self.state.transform_fn = self.state.classification_model.preprocess_fn

        else:
            logger.info(
                f"Loading classification model: {self.config.classification_type}"  # type: ignore[union-attr]
            )

            if not isinstance(self.config.classification_type, ClassificationType):  # type: ignore
                raise ValueError(
                    f"Invalid classification type '{self.config.classification_type}'."  # type: ignore
                )

            self.state.classification_model = ClassificationFactory.create(
                classification=self.config.classification_type,  # type: ignore
                device=self.state.device,
            )
            self.state.classification_model.load()

            # Extract the transform function directly from the adapter
            if self.config.use_model_preprocess:  # type: ignore[union-attr]
                self.state.transform_fn = self.state.classification_model.preprocess_fn

        # 2. Load Embedding Model (if enabled)
        if self.config.use_embedding_model:  # type: ignore
            if not self.config.embedding_type.is_image_embedding:  # type: ignore
                raise ValueError(
                    f"Invalid embedding type '{self.config.embedding_type}' "  # type: ignore
                    "for ImageClassificationExplainer. Must be an image embedding."
                )

            logger.info(f"Loading embedding model: {self.config.embedding_type}")  # type: ignore
            self.state.embedding_model = EmbeddingFactory.create(
                embedding=self.config.embedding_type,  # type: ignore
                device=self.state.device,
            )
            self.state.embedding_model.load()

        # 3. Load Segmentation Model (if enabled)
        if self.config.use_segmentation_model:  # type: ignore
            if not isinstance(self.config.segmentation_type, SegmentationType):  # type: ignore
                raise ValueError(
                    f"Invalid segmentation type '{self.config.segmentation_type}'."  # type: ignore
                )

            logger.info(f"Loading segmentation model: {self.config.segmentation_type}")  # type: ignore
            self.state.segmentation_model = SegmentationFactory.create(
                segmentation=self.config.segmentation_type,  # type: ignore
                device=self.state.device,
            )
            self.state.segmentation_model.load()

        # 4. Initialize Perturbator ONCE
        self.state.perturbator = ImagePerturbation(
            superpixel_type=self.config.superpixel_type,  # type: ignore[union-attr]
            kernel_size=self.config.kernel_size,  # type: ignore[union-attr]
            max_dist=self.config.max_dist,  # type: ignore[union-attr]
            ratio=self.config.ratio,  # type: ignore[union-attr]
            n_segments=self.config.n_segments,  # type: ignore[union-attr]
            compactness=self.config.compactness,  # type: ignore[union-attr]
            scale=self.config.scale,  # type: ignore[union-attr]
            min_size=self.config.min_size,  # type: ignore[union-attr]
            sigma=self.config.sigma,  # type: ignore[union-attr]
            seed=self.config.seed,  # type: ignore[union-attr]
        )

    def _run_perturbation_loop(
        self,
        original_image: np.ndarray,
        superpixels: np.ndarray,
        perturbation_masks: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, list[float]]:
        """Iterate perturbations, compute model predictions, and calculate distances.

        Args:
            original_image (np.ndarray): Original image of shape (H, W, C).
            superpixels (np.ndarray): Superpixel segmentation mask.
            perturbation_masks (np.ndarray): Binary masks indicating active
                superpixels for each perturbation.

        Returns:
            tuple[np.ndarray, np.ndarray, list[float]]:
                - predictions: Model output probabilities for each perturbation.
                - distances: Calculated distances for each perturbation.
                - p_values: Computed p-values if return_p_value is True, else empty.

        """
        batch_predictions = []
        distances = []
        p_values = []

        device = self.state.device
        use_embedding = self.config.use_embedding_model  # type: ignore[union-attr]
        dist_type = self.config.distance_type  # type: ignore[union-attr]
        return_p_val = getattr(self.config, "return_p_value", False)
        n_bootstrap = getattr(self.config, "n_bootstrap", 1000)

        # 1. Pre-calculate original representation (Optimization: do this once)
        base_representation = original_image
        if use_embedding:
            original_embedding = self.state.embedding_model.encode_image(original_image)  # type: ignore[union-attr]
            if original_embedding is None:
                raise ValueError("Original embedding extraction failed.")
            base_representation = np.asarray(original_embedding)

        classifier_model = self.state.classification_model.model  # type: ignore[union-attr]
        transform = self.state.transform_fn

        logger.info(f"Running inference on {len(perturbation_masks)} perturbations...")

        for mask in tqdm(perturbation_masks, desc="Generating Neighborhood"):
            # A. Apply Perturbation
            perturbed_img = self.state.perturbator.apply_mask(  # type: ignore[union-attr]
                item=original_image, mask=mask, segments=superpixels
            )

            # B. Preprocess for Model
            tensor_batch = numpy_image_to_tensor(
                np_array=perturbed_img, transform_fn=transform
            ).to(device)

            # C. Inference (convert logits to probabilities via softmax)
            with torch.no_grad():
                logits = classifier_model(tensor_batch)
                prediction = torch.nn.functional.softmax(logits, dim=1)

            batch_predictions.append(prediction.detach().cpu().numpy())

            # D. Calculate Distance
            current_representation = perturbed_img
            if use_embedding:
                perturbed_embedding = self.state.embedding_model.encode_image(  # type: ignore[union-attr]
                    perturbed_img
                )
                current_representation = np.asarray(perturbed_embedding)

            base_arr = np.asarray(base_representation)
            curr_arr = np.asarray(current_representation)
            if base_arr.size == 0 or curr_arr.size == 0:
                res: Any = (
                    (float("nan"), float("nan")) if return_p_val else float("nan")
                )
            else:
                res = calculate_distance(
                    metric=dist_type,
                    source=base_arr,
                    target=curr_arr,
                    return_p_value=return_p_val,
                    n_bootstrap=n_bootstrap,
                )

            if isinstance(res, tuple):
                p_val, dist = res
                p_values.append(p_val)
                distances.append(dist)
            else:
                distances.append(res)

        final_predictions = np.concatenate(batch_predictions, axis=0)

        return final_predictions, np.array(distances), p_values

    def explain(
        self,
        instance: str,
        fidelity_plot: bool = False,
        ground_truth_mask: Any = None,  # noqa: ANN401
        class_of_interest: int | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> ImageClassificationXWhyResult:
        """Generate an explanation for an input image.

        Args:
            instance: Path to the image that should be explained.
            fidelity_plot: Rendering fidelity scatter plot.
            ground_truth_mask: Provided ground-truth mask for evaluation.
            class_of_interest: The label ID of the object to evaluate.
            **kwargs: Additional explainer-specific options.

        Returns:
            ImageClassificationXWhyResult: Structured explanation result.

        Raises:
            TypeError: If `instance` is not a string (image path).

        """
        if not isinstance(instance, str):
            raise TypeError(
                "ImageClassificationExplainer requires the image path as a string.",
            )

        image_path = instance
        class_of_interest = (
            class_of_interest
            if class_of_interest is not None
            else self.config.class_of_interest  # type: ignore[union-attr]
        )
        transform_fn = self.state.transform_fn
        mean = getattr(transform_fn, "mean", None)
        std = getattr(transform_fn, "std", None)

        denormalize = bool(self.config.use_model_preprocess)  # type: ignore[union-attr]

        # Load Data
        input_batch, original_img = load_image_as_tensor(
            image_path=image_path, transform_fn=transform_fn
        )

        # Get Model Prediction (to find top class)
        input_batch = input_batch.to(self.config.device)  # type: ignore[union-attr]

        if self.state.classification_model is None:
            raise RuntimeError("Classification model is not initialized/loaded.")

        with torch.no_grad():
            output = self.state.classification_model.predict(inputs=input_batch)
            probs = torch.nn.functional.softmax(output[0], dim=0)

        num_top = self.config.num_top_predictions  # type: ignore[union-attr]
        top_preds = probs.topk(k=num_top)
        class_to_explain = (
            class_of_interest
            if class_of_interest is not None
            else top_preds.indices[0].item()
        )

        # Log top predictions safely across built-in and custom models
        raw_categories = getattr(self.state.classification_model, "categories", None)
        if raw_categories is None:
            weights_obj = getattr(self.state.classification_model, "weights", None)
            meta_obj = getattr(weights_obj, "meta", None)
            if isinstance(meta_obj, dict):
                raw_categories = meta_obj.get("categories")

        for prob, idx in zip(top_preds.values, top_preds.indices, strict=False):
            idx_int = int(idx.item())
            try:
                label = (
                    raw_categories[idx_int]
                    if raw_categories is not None
                    else str(idx_int)
                )
            except (TypeError, IndexError, KeyError):
                label = str(idx_int)
            logger.info(f"Prediction: {label}: {prob.item():.4f}")

        explained_idx = int(class_to_explain)
        try:
            explained_label = (
                raw_categories[explained_idx]
                if raw_categories is not None
                else str(explained_idx)
            )
        except (TypeError, IndexError, KeyError):
            explained_label = str(explained_idx)
        logger.info(f"Explaining Class: {explained_label}")

        # Prepare base image for perturbation
        base_image_numpy = tensor_to_numpy_image(
            tensor_batch=input_batch,
            denormalize=denormalize,
            mean=mean,
            std=std,
        )

        # Generate Superpixels & Perturbations
        superpixels, num_superpixels = self.state.perturbator.generate_superpixels(  # type: ignore[union-attr]
            image=base_image_numpy
        )
        x_matrix = self.state.perturbator.generate(  # type: ignore[union-attr]
            num_superpixels=num_superpixels,
            num_perturbations=self.config.num_perturbations,  # type: ignore[union-attr]
            keep_probability=self.config.keep_probability,  # type: ignore[union-attr]
        )

        # Run Main SMILE Loop (Inference & Distance)
        predictions, distances, p_values = self._run_perturbation_loop(
            original_image=base_image_numpy,
            superpixels=superpixels,
            perturbation_masks=x_matrix,
        )

        # Compute Explanation (Surrogate Model Training)
        logger.info("Extracting target probabilities for the predicted class...")
        y_target = predictions[:, int(class_to_explain)]

        # ---------------------------------------------------------
        # Distance Validation & Filtering setup:
        # Convert distances to numpy array and drop non-finite (inf/NaN) values.
        # ---------------------------------------------------------
        logger.info("Validating perturbation distances...")
        distances_raw = np.array(distances, dtype=float)

        # Identify valid (non-infinite, non-NaN) distances
        valid_mask = np.isfinite(distances_raw)
        valid_count = int(np.sum(valid_mask))
        total_count = len(distances_raw)
        valid_ratio = valid_count / total_count

        # Check validity threshold and warn if insufficient
        min_valid_ratio = self.config.min_valid_ratio  # type: ignore[union-attr]

        if valid_count == 0:
            error_msg = (
                "All perturbations failed (0 valid distances). Cannot fit the "
                "surrogate model with an empty dataset. Aborting explanation."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)
        elif valid_ratio < min_valid_ratio:
            logger.warning(
                "Low valid perturbation ratio. Only %.1f%% succeeded (%d/%d). "
                "Training surrogate model with reduced sample size, which may "
                "lead to unstable explanations.",
                valid_ratio * 100,
                valid_count,
                total_count,
            )

        # Filter arrays to drop failed evaluations cleanly
        x_valid = x_matrix[valid_mask]
        y_valid = y_target[valid_mask]
        distances_valid = distances_raw[valid_mask]

        if self.config.use_best_surrogate:  # type: ignore[union-attr]
            logger.info("Searching for the optimal surrogate model...")
            method, score = SurrogateTrainer.find_best(
                x=x_valid,
                y=y_valid,
                distances=distances_valid,
                seed=self.config.seed,  # type: ignore[union-attr]
                epsilon=self.config.epsilon,  # type: ignore[union-attr]
                kernel_width=self.config.kernel_width,  # type: ignore[union-attr]
                ridge_alpha=self.config.ridge_alpha,  # type: ignore[union-attr]
                normalize_distances=True,
            )
            logger.info(
                "Optimization complete. Selected surrogate model: "
                "'%s' (Best Score: %.4f)",
                method.value,
                score,
            )
        else:
            method = self.config.surrogate_type  # type: ignore[assignment, union-attr]
            logger.info(
                "Skipping surrogate search. Using default: '%s'",
                method.value,
            )

        # Compute weights using ONLY the valid distances
        weights = SurrogateTrainer.compute_weights(
            method=method,
            distances=distances_valid,
            kernel_width=self.config.kernel_width,  # type: ignore[union-attr]
            epsilon=self.config.epsilon,  # type: ignore[union-attr]
            normalize_distances=True,
        )

        logger.info("Training surrogate model (%s)...", method.value)
        surrogate = SurrogateFactory.create(
            method=method,
            seed=self.config.seed,  # type: ignore[union-attr]
            ridge_alpha=self.config.ridge_alpha,  # type: ignore[union-attr]
        )

        # Fit the surrogate using strictly valid data
        surrogate.fit(x_valid, y_valid, weights)

        coeffs = surrogate.coefficients()
        y_pred_valid = surrogate.predict(x_valid)

        logger.info("Computing regression metrics...")
        metrics = RegressionMetrics.calculate(
            y_true=y_valid,
            y_pred=y_pred_valid,
            weights=weights,
            num_features=len(coeffs),
        )

        # Visualization: Top Features Only
        num_features = self.config.num_top_features  # type: ignore[union-attr]
        top_features_indices = np.argsort(coeffs)[-num_features:]

        top_features_mask = np.zeros(num_superpixels)
        top_features_mask[top_features_indices] = True

        explanation_image = self.state.perturbator.apply_mask(  # type: ignore[union-attr]
            item=base_image_numpy, mask=top_features_mask, segments=superpixels
        )

        sem_mask = None
        cov = 0.0
        w_cov = 0.0

        if ground_truth_mask is not None:
            logger.info("Using provided ground-truth mask for evaluation.")
            sem_mask = ground_truth_mask

        # Evaluation against Ground Truth
        if self.state.segmentation_model is not None:
            try:
                _, sem_mask = get_segmentation_mask(
                    image_path=image_path,
                    segmentation_model=self.state.segmentation_model,
                    transform_fn=transform_fn,
                    device=self.config.device,  # type: ignore[union-attr]
                    class_names=self.state.segmentation_model.class_names,
                )
            except Exception as e:
                logger.warning(f"Failed to generate ground truth mask: {e}")
        else:
            logger.info(
                "Segmentation model is disabled. Skipping ground-truth "
                "evaluation metrics."
            )

        if sem_mask is not None:
            # Resize explanation image to match original mask spatial
            # dimensions if needed
            if explanation_image.shape[:2] != sem_mask.shape[:2]:
                # Preserve channels if explanation_image is 3D (H, W, C)
                target_shape = (*sem_mask.shape[:2], *explanation_image.shape[2:])

                resized = skimage.transform.resize(
                    explanation_image,
                    target_shape,
                    order=0,  # Nearest-neighbor interpolation preserves discrete values
                    preserve_range=True,
                    anti_aliasing=False,
                )  # type: ignore[no-untyped-call]

                explanation_image = cast(np.ndarray, resized).astype(
                    explanation_image.dtype
                )

            cov, w_cov = ImageCoverageMetrics.evaluate_all(
                explanation_image=explanation_image,
                semantic_mask=sem_mask,
                class_of_interest=class_to_explain,  # type: ignore[arg-type]
            )

            logger.info("--- Evaluation Metrics ---")
            logger.info(f"Coverage with True Label: {cov:.4f}")
            logger.info(f"Weighted coverage with True Label: {w_cov:.4f}")
            logger.info("--------------------------")

        # Compile final Result Object
        raw_data = {
            "predictions": predictions,
            "distances": distances,
            "weights": weights,
            "x_matrix": x_valid,
            "y_target": y_valid,
            "y_pred": y_pred_valid,
        }

        return_p_val = getattr(self.config, "return_p_value", False)
        if return_p_val and p_values:
            p_values_raw = np.array(p_values, dtype=float)
            raw_data["p_values"] = p_values_raw[valid_mask]

        if self.config.use_best_surrogate:  # type: ignore[union-attr]
            raw_data["best_surrogate_method"] = method
        else:
            raw_data["surrogate_method"] = method

        if isinstance(original_img, Image.Image):
            base_image_numpy = np.array(original_img)
        else:
            base_image_numpy = np.array(original_img)

        result = ImageClassificationXWhyResult(
            coefficients=coeffs,
            metrics=metrics,
            raw_data=raw_data,
            original_image=base_image_numpy,
            superpixels=superpixels,
            top_features=top_features_indices,
            coverage=cov,
            weighted_coverage=w_cov,
        )

        if fidelity_plot:
            logger.info("Rendering fidelity plot as requested...")
            result.plot(show=True)

        return result


class ImageGenerationAndEditingExplainer(BaseExplainer):
    """Explainer for image generation and editing tasks.

    This class manages the lifecycle of generating text perturbations, executing
    image generation or editing models, calculating distance metrics between base
    and perturbed images, and training a surrogate model to extract feature
    importances (explanations) for the generation process.
    """

    def __init__(
        self,
        config: ImageGenerationAndEditingConfig | None = None,
        # Base Provider & Model Settings
        engine: (
            str
            | ProviderType
            | BaseProvider
            | BaseImageGenerationAndEditing
            | type[BaseImageGenerationAndEditing]
            | None
        ) = None,
        model_name: str = "dall-e-3",
        pipe: Any | None = None,  # noqa: ANN401
        max_retries: int = 7,
        delay: float | None = None,
        # Custom Model Injection
        custom_model: Any = None,  # noqa: ANN401
        custom_generate_fn: Callable[..., Any] | None = None,
        # Core Shared Generation Parameters
        temperature: float = 0.0,
        seed: int = 42,
        epsilon: float = 0.0,
        kernel_width: float = 0.25,
        ridge_alpha: float = 1.0,
        # Explainer Components
        use_image_embedding_model: bool = False,
        image_embedding_type: EmbeddingType | str = EmbeddingType.DINOV2,
        text_embedding_type: EmbeddingType | str = EmbeddingType.WORD2VEC,
        use_segmentation_model: bool = True,
        segmentation_type: (
            str | SegmentationType
        ) = SegmentationType.DEEPLABV3_RESNET101,
        # Core Explainability Settings
        output_dir: str = "outputs",
        device: str = "cpu",  # or "cuda",
        normalization_method: Literal["linear", "inverse"] = "linear",
        num_perturbations: int = 64,
        min_valid_ratio: float = 0.5,
        image_distance_type: DistanceType | str = DistanceType.WASSERSTEIN,
        text_distance_type: DistanceType | str = DistanceType.WMD,
        surrogate_type: SurrogateType | str = SurrogateType.LIME,
        use_best_surrogate: bool = True,
        return_p_value: bool = False,
        n_bootstrap: int = 1000,
        **provider_kwargs: Any,  # noqa: ANN401
    ) -> None:
        """Initialize the image generation and editing explainer.

        Args:
            config: Optional pre-configured settings object.
            engine: The primary model provider, custom class, or string identifier.
            model_name: Name of the underlying model to use.
            pipe: HuggingFace pipeline or custom pipeline object.
            max_retries : Maximum number of retry attempts if the LLM/VLM request
                fails.
            delay : Seconds to wait between consecutive retries.
            custom_model: Custom model instance for generation/editing.
            custom_generate_fn: Callable function for custom model generation.
            temperature: Temperature parameter for the model.
            seed: Random seed for reproducibility.
            epsilon: Numerical stability constant.
            kernel_width: Kernel width for similarity weights.
            ridge_alpha: Ridge regularization strength.
            use_image_embedding_model: Flag to enable image embedding.
            image_embedding_type: Type of image embedding to utilize.
            text_embedding_type: Type of text embedding to utilize.
            use_segmentation_model: Flag to enable image segmentation.
            segmentation_type: Type of segmentation model to utilize.
            output_dir: Directory to save intermediate and final outputs.
            device: Device to run local models on ('cpu' or 'cuda').
            normalization_method : Method used to normalize text similarities.
            num_perturbations: Number of text perturbations to generate.
            min_valid_ratio: Minimum proportion of valid (non-NaN/non-infinite)
                perturbation evaluations required for reliable surrogate training.
            image_distance_type: Metric used to compute distance between images.
            text_distance_type: Metric used to compute distance between texts.
            surrogate_type: Type of surrogate model to train for explanation.
            use_best_surrogate: Flag to automatically find the best surrogate model.
            return_p_value: Whether to compute statistical significance
                (p-values) for computed distances using bootstrap sampling.
            n_bootstrap: Number of bootstrap iterations for p-value estimation.
            **provider_kwargs: Additional keyword arguments for the model provider.

        Raises:
            ValueError: If an invalid distance metric is provided for images.

        """
        self._action: Literal["generate", "edit"] = "generate"
        image_distance_type = DistanceType.from_str(image_distance_type)
        text_distance_type = DistanceType.from_str(text_distance_type)

        if not image_distance_type.is_numeric_metric:
            raise ValueError(
                f"Invalid image distance metric '{image_distance_type}' "
                "for ImageGenerationAndEditingExplainer. Must be a numeric distance."
            )

        self._provider_kwargs = provider_kwargs

        # Resolve device and initialize state prior to engine creation
        resolved_device = device
        if config is not None and getattr(config, "device", None) is not None:
            resolved_device = config.device
        elif resolved_device is None:
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
            if config is not None:
                config.device = resolved_device

        self.state = ImageGenerationAndEditingState(
            device_=torch.device(resolved_device)
        )

        # -----------------------------------------------------------------
        # Engine and Provider Type Detection
        # -----------------------------------------------------------------
        provider_type: ProviderType | str | None = None
        engine_type: Literal["provider", "custom", "pipeline"] = "provider"

        # Case 1: Pre-loaded HuggingFace Diffusers Pipeline passed via `pipe`
        if pipe is not None and custom_generate_fn is None:
            provider_type = ProviderType.HUGGINGFACE
            engine_type = "provider"
            self._provider_kwargs["pipe"] = pipe
            if model_name == "dall-e-3" and hasattr(pipe, "_name_or_path"):
                model_name = getattr(pipe, "_name_or_path", "pipeline_model")

        # Case 2: Custom pipeline passed with an explicit custom_generate_fn
        elif pipe is not None:
            engine_type = "pipeline"
            model_name = "pipeline_model"
            custom_model = pipe  # Treat the pipeline as the custom model itself

        # Case 3: Engine parameter provided (Standard Provider or Custom Class/Instance)
        elif engine is not None:
            is_resolved_as_standard_provider = False

            # Check if engine is a standard provider enum/string/instance
            if isinstance(engine, (str, BaseProvider, ProviderType)):
                target_str = (
                    engine
                    if isinstance(engine, str)
                    else (
                        engine.value
                        if isinstance(engine, ProviderType)
                        else engine.__class__.__name__.lower().replace("provider", "")
                    )
                )
                try:
                    provider_type = ProviderType.from_str(target_str)
                    if isinstance(engine, BaseProvider):
                        self.state.engine = engine  # type: ignore[assignment]
                    engine_type = "provider"
                    is_resolved_as_standard_provider = True
                except ValueError:
                    # Not a standard provider, pass to Custom checking
                    pass

            # Check if engine is a Custom BaseImageGenerationAndEditing
            # Instance or Subclass
            if not is_resolved_as_standard_provider:
                engine_type = "custom"
                mro_names = [
                    b.__name__
                    for b in engine.__class__.__mro__  # type: ignore[union-attr]
                ]
                if (
                    hasattr(engine, "__class__")
                    and "BaseImageGenerationAndEditing" in mro_names
                ):
                    # Pre-instantiated custom engine instance
                    self.state.engine = engine  # type: ignore[assignment]
                elif isinstance(engine, type):
                    # Class type passed; instantiate with provider kwargs
                    self.state.engine = engine(**provider_kwargs)
                elif isinstance(engine, str):
                    # Handle known specific custom engines
                    engine_lower = engine.lower()
                    if engine_lower in ("paired", "img2img-turbo"):
                        from xwhy.models.image_generation_and_editing.paired import (
                            PairedInferenceModel,
                        )

                        self.state.engine = PairedInferenceModel(model_name=model_name)
                    else:
                        # String passed but has no specific resolver
                        if custom_model is None:
                            custom_model = engine

        # Fallback if config needs to be created
        elif custom_model is not None or custom_generate_fn is not None:
            engine_type = "custom"
        else:
            # Default behavior if absolutely nothing is passed
            provider_type = ProviderType.OPENAI
            engine_type = "provider"

        image_embedding_type = EmbeddingType.from_str(image_embedding_type)
        text_embedding_type = EmbeddingType.from_str(text_embedding_type)
        segmentation_type = SegmentationType.from_str(segmentation_type)
        surrogate_type = SurrogateType.from_str(surrogate_type)

        if config is None:
            config = ImageGenerationAndEditingConfig(
                provider_type=provider_type,
                engine_type=engine_type,
                model_name=model_name,
                max_retries=max_retries,
                delay=delay,
                custom_model=custom_model,
                custom_generate_fn=custom_generate_fn,
                temperature=temperature,
                seed=seed,
                epsilon=epsilon,
                kernel_width=kernel_width,
                ridge_alpha=ridge_alpha,
                use_image_embedding_model=use_image_embedding_model,
                image_embedding_type=image_embedding_type,
                text_embedding_type=text_embedding_type,
                use_segmentation_model=use_segmentation_model,
                segmentation_type=segmentation_type,
                output_dir=output_dir,
                device=resolved_device,
                normalization_method=normalization_method,
                num_perturbations=num_perturbations,
                min_valid_ratio=min_valid_ratio,
                image_distance_type=image_distance_type,
                text_distance_type=text_distance_type,
                surrogate_type=surrogate_type,
                use_best_surrogate=use_best_surrogate,
                return_p_value=return_p_value,
                n_bootstrap=n_bootstrap,
            )

        super().__init__(config)
        self._initialize()

    def _initialize(self) -> None:
        """Initialize runtime resources and load required models.

        Raises:
            ValueError: If configuration constraints are violated, such as missing
                custom functions or unsupported provider modes.

        """
        if self.state.engine is None:
            engine_type = self.config.engine_type  # type: ignore[union-attr]

            if engine_type in ("custom", "pipeline"):
                _ = getattr(self.config, "custom_model", None) is not None
                has_custom_fn = (
                    getattr(self.config, "custom_generate_fn", None) is not None
                )

                if not has_custom_fn:
                    raise ValueError(
                        f"When using a {engine_type} approach, 'custom_generate_fn' "
                        "must be provided."
                    )

                logger.info(
                    "Initializing %s Model Adapter...", engine_type.capitalize()
                )
                self.state.engine = CustomImageGenerationAndEditingModel(
                    generate_fn=(
                        self.config.custom_generate_fn  # type: ignore[union-attr]
                    ),
                    model=self.config.custom_model,  # type: ignore[union-attr]
                    **self._provider_kwargs,
                )
            # Logic for standard providers (Case 1)
            elif engine_type == "provider":
                provider_type = self.config.provider_type  # type: ignore[union-attr]
                if provider_type is None:
                    raise ValueError(
                        "Provider type cannot be None when engine_type is 'provider'."
                    )

                if isinstance(provider_type, ProviderType) and getattr(
                    provider_type, "is_text_only", False
                ):
                    raise ValueError(
                        f"Provider '{provider_type.value}' only supports text. "
                        "ImageGenerationAndEditingExplainer requires a provider "
                        "that supports image generation or both."
                    )

                # Add extra args for huggingface provider
                if provider_type == ProviderType.HUGGINGFACE:
                    self._provider_kwargs.update(
                        {
                            "model_name": self.config.model_name,  # type: ignore[union-attr]
                            "use_segmentation_model": (
                                self.config.use_segmentation_model  # type: ignore[union-attr]
                            ),
                            "config": self.config,
                        }
                    )
                    if getattr(self.config, "custom_model", None) is not None:
                        self._provider_kwargs["pipe"] = self.config.custom_model  # type: ignore[union-attr]

                logger.info("Resolving provider type: %s", provider_type)
                self.state.engine = ProviderResolver.resolve(  # type: ignore[assignment]
                    provider_type,
                    **self._provider_kwargs,
                )

        # 2. Load Image Embedding Model (if enabled)
        if self.config.use_image_embedding_model:  # type: ignore[union-attr]
            if not self.config.image_embedding_type.is_image_embedding:  # type: ignore[union-attr]
                raise ValueError(
                    "Invalid embedding type '%s' "
                    "for ImageGenerationAndEditingExplainer. Must be an image "
                    "embedding.",
                    self.config.image_embedding_type,  # type: ignore[union-attr]
                )

            logger.info(
                "Loading image embedding model: %s",
                self.config.image_embedding_type,  # type: ignore[union-attr]
            )
            self.state.image_embedding_model = EmbeddingFactory.create(
                embedding=self.config.image_embedding_type,  # type: ignore[union-attr]
                device=self.state.device,
            )
            self.state.image_embedding_model.load()

        # 3. Load Text Embedding Model
        if not self.config.text_embedding_type.is_text_embedding:  # type: ignore[union-attr]
            raise ValueError(
                "Invalid text embedding type '%s' "
                "for ImageGenerationAndEditingExplainer. Must be a text embedding.",
                self.config.text_embedding_type,  # type: ignore[union-attr]
            )

        logger.info(
            "Loading text embedding model: %s",
            self.config.text_embedding_type,  # type: ignore[union-attr]
        )
        embedder = EmbeddingFactory.create(
            embedding=self.config.text_embedding_type,  # type: ignore[union-attr]
        )
        embedder.load()

        # Apply norms if the underlying model supports it (e.g., Gensim)
        if hasattr(embedder.model, "fill_norms"):
            embedder.model.fill_norms(force=True)

        self.state.text_embedding_model = embedder

        # 4. Load Segmentation Model (if enabled)
        if self.config.use_segmentation_model:  # type: ignore[union-attr]
            if not isinstance(self.config.segmentation_type, SegmentationType):  # type: ignore[union-attr]
                raise ValueError(
                    "Invalid segmentation type '%s'.",
                    self.config.segmentation_type,  # type: ignore[union-attr]
                )

            logger.info(
                "Loading segmentation model: %s",
                self.config.segmentation_type,  # type: ignore[union-attr]
            )
            self.state.segmentation_model = SegmentationFactory.create(
                segmentation=self.config.segmentation_type,  # type: ignore[union-attr]
                device=self.state.device,
            )
            self.state.segmentation_model.load()

        # 5. Initialize Perturbator
        logger.info("Initializing text perturbator...")
        self.state.text_perturbator = TextPerturbation(
            seed=self.config.seed  # type: ignore[union-attr]
        )

    def _prepare_environment(self, output_dir: str, seed: int) -> None:
        """Set random seeds and ensure the output directory exists.

        Args:
            output_dir: Target directory path to create.
            seed: Random seed value for torch and numpy.

        """
        logger.debug("Setting seeds for reproducibility (seed=%d)...", seed)
        random.seed(seed)
        _ = np.random.default_rng(seed)
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            logger.debug("CUDA not available. Running on CPU.")

        logger.debug("Preparing output directory at: '%s'", output_dir)
        os.makedirs(output_dir, exist_ok=True)
        logger.info("Environment prepared: Output Dir='%s' | Seed=%d", output_dir, seed)

    def _get_provider_specific_kwargs(self) -> dict[str, Any]:
        """Retrieve provider-specific keyword arguments.

        Dynamically configures compatibility parameters for providers that require
        specialized payload flags.

        Returns:
            A dictionary containing required extra keyword arguments.

        """
        kwargs: dict[str, Any] = {}
        provider_type = self.config.provider_type  # type: ignore[union-attr]

        # Important guard since provider_type can be None for custom/pipeline cases
        if provider_type is None:
            return kwargs

        if isinstance(self.state.engine, OpenAIProvider):
            kwargs["provider_name"] = (
                provider_type.value
                if isinstance(provider_type, ProviderType)
                else str(provider_type)
            )

        if provider_type == ProviderType.BYTEDANCE:
            kwargs.update(
                {
                    "use_image_data_uri": True,
                    "use_image_url": True,
                    "use_generate_for_edit": True,
                    "response_format": None,
                }
            )
        elif provider_type == ProviderType.OPENAI and self._action == "generate":
            kwargs["response_format"] = None

        return kwargs

    def _generate_images(
        self,
        prompts: list[str],
        output_dir: str,
        input_image_path: str | None = None,
        seed: int | None = None,
        batch: bool = False,
        **kwargs: Any,  # noqa: ANN401
    ) -> list[tuple[bool, str]]:
        """Process image generation or editing for a list of prompts.

        Args:
            prompts: List of text prompts.
            output_dir: Directory to save the generated images.
            input_image_path: Path to the base image for editing (if any).
            seed: Random seed for generation.
            batch: Flag to use batch processing if supported by the provider.
            **kwargs: Extra parameters (e.g., size, quality, extra_body).

        Returns:
            A list of tuples containing a boolean success flag and the image path.

        """
        total_prompts = len(prompts)
        generated_paths: list[tuple[bool, str]] = []
        engine = self.state.engine

        # Merge current method kwargs with provider extras
        provider_kwargs_extras = self._get_provider_specific_kwargs()
        generation_kwargs = {
            **kwargs,
            **provider_kwargs_extras,
            # Added here, because we get it from init as parameter not kwargs
            "model_name": self.config.model_name,  # type: ignore[union-attr]
        }

        # The underlying Provider (HuggingFace, OpenAI, etc.) will decide
        # whether to use it.
        if getattr(self.state, "segmentation_model", None) is not None:
            edit_sig = inspect.signature(engine.edit_image)  # type: ignore[union-attr]
            if "segmentation_model" in edit_sig.parameters:
                generation_kwargs["segmentation_model"] = self.state.segmentation_model

        # Handle Gemini Batch Processing
        if batch and "gemini" in engine.__class__.__name__.lower():
            logger.debug("Using batch image generation via Gemini API.")
            job_name = engine.submit_image_batch(  # type: ignore[union-attr]
                image_path=input_image_path,
                text_list=prompts,
                seed=seed,
                **generation_kwargs,
            )

            generated_paths = engine.retrieve_image_batch(  # type: ignore[union-attr]
                job_name=job_name,
                text_list=prompts,
                output_dir=output_dir,
            )
            return generated_paths

        # Handle Standard Loop (Generation / Editing)
        logger.debug(
            "Starting image generation: %d prompts | model=%s",
            total_prompts,
            self.config.model_name,  # type: ignore[union-attr]
        )

        start_time = time.perf_counter()

        for idx, text in enumerate(prompts, start=1):
            iter_start = time.perf_counter()
            logger.debug("Prompt %d text: %s", idx, text)

            try:
                if input_image_path is not None:
                    success, path = engine.edit_image(  # type: ignore[union-attr]
                        prompt=text,
                        image_path=input_image_path,
                        output_dir=output_dir,
                        **generation_kwargs,
                    )
                else:
                    success, path = engine.generate_image(  # type: ignore[union-attr]
                        prompt=text,
                        output_dir=output_dir,
                        **generation_kwargs,
                    )
            except Exception as exc:
                logger.warning("Generation failed for prompt %d: %s", idx, exc)
                success, path = False, ""

            generated_paths.append((success, path))

            iter_duration = time.perf_counter() - iter_start
            elapsed = time.perf_counter() - start_time
            avg_time = elapsed / idx
            eta = avg_time * (total_prompts - idx)

            if idx % 5 == 0 or idx == total_prompts:
                logger.debug(
                    "Progress %d/%d | Success=%s | Iter=%.4fs | ETA=%.4fs",
                    idx,
                    total_prompts,
                    success,
                    iter_duration,
                    eta,
                )

            if not success:
                logger.debug("Failed at %d/%d (path=%s)", idx, total_prompts, path)

        total_duration = time.perf_counter() - start_time
        logger.debug(
            "Completed: %d prompts | Total=%.4fs | Avg=%.4fs",
            total_prompts,
            total_duration,
            total_duration / max(total_prompts, 1),
        )

        return generated_paths

    def _compute_perturbation_distances(
        self,
        input_image_path: str,
        generated_images: list[tuple[bool, str]],
        prompts: list[str],
        display_image: bool = False,
        output_dir: str = "outputs",
    ) -> tuple[np.ndarray, list[float]]:
        """Compute distances between the original image and perturbations.

        Args:
            input_image_path: Path to the original input image.
            generated_images: List of generated success flags and file paths.
            prompts: List of perturbation text prompts.
            display_image: Flag to display perturbation images and details.
            output_dir: Directory to save the distance metrics array.

        Returns:
            A tuple of (computed distance metrics array, p-values list).

        Raises:
            ValueError: If embedding extraction fails or representations are empty.

        """
        distances = []
        p_values = []

        use_embedding = self.config.use_image_embedding_model  # type: ignore[union-attr]
        dist_type = self.config.image_distance_type  # type: ignore[union-attr]
        return_p_val = getattr(self.config, "return_p_value", False)
        n_bootstrap = getattr(self.config, "n_bootstrap", 1000)

        if input_image_path:
            self._action = "edit"

        # 1. Pre-calculate original representation
        _, original_image = load_image_as_tensor(image_path=input_image_path)
        base_representation = original_image
        if use_embedding:
            img_model = self.state.image_embedding_model
            if img_model is None:
                raise ValueError("Image embedding model is not initialized.")
            original_embedding = img_model.encode_image(original_image)  # type: ignore[attr-defined]
            if original_embedding is None:
                raise ValueError("Original embedding extraction failed.")
            base_representation = np.asarray(original_embedding)  # type: ignore[assignment]

        logger.debug(
            "Computing distances for %d generated images...",
            len(generated_images),
        )

        for idx, ((success, img_path), text) in enumerate(
            zip(generated_images, prompts, strict=False), start=1
        ):
            if success is not None and not success:
                distances.append(float("inf"))
                if return_p_val:
                    p_values.append(float("nan"))
                continue

            if not os.path.exists(img_path):
                logger.warning("Generated image path not found: %s", img_path)
                distances.append(float("inf"))
                if return_p_val:
                    p_values.append(float("nan"))
                continue

            try:
                _, current_image = load_image_as_tensor(image_path=img_path)
            except Exception as exc:
                logger.warning(
                    "Failed to load generated image '%s' (possibly corrupt): %s",
                    img_path,
                    exc,
                )
                distances.append(float("nan"))
                if return_p_val:
                    p_values.append(float("nan"))
                continue
            current_representation = current_image

            if use_embedding:
                img_model = self.state.image_embedding_model
                if img_model is None:
                    raise ValueError("Image embedding model is not initialized.")
                current_embedding = img_model.encode_image(current_representation)  # type: ignore[attr-defined]
                if current_embedding is None:
                    raise ValueError(
                        f"Embedding extraction failed for image: {img_path}"
                    )
                current_representation = np.asarray(current_embedding)  # type: ignore[assignment]

            if current_representation is None or base_representation is None:
                raise ValueError(
                    "One or both representations are None. Check extraction."
                )

            current_representation = np.asarray(current_representation)  # type: ignore[assignment]
            base_representation = np.asarray(base_representation)  # type: ignore[assignment]

            if (
                current_representation.size == 0 or base_representation.size == 0  # type: ignore[comparison-overlap]
            ):
                raise ValueError("Representations are empty. Cannot compute distance.")

            # Compute distance metric
            res = calculate_distance(
                metric=dist_type,
                source=base_representation,
                target=current_representation,
                return_p_value=return_p_val,
                n_bootstrap=n_bootstrap,
            )
            if isinstance(res, tuple):
                p_val, dist = res
                p_values.append(p_val)
                distances.append(dist)
            else:
                dist = res
                distances.append(res)

            if display_image:
                gen_img = Image.open(img_path)
                logger.debug("Perturbation %d:", idx)
                logger.debug("Perturbed Text: %s", text)
                logger.debug("Distance (generated vs orig): %f", dist)

                plt.figure(figsize=(8, 8))
                plt.imshow(gen_img)
                plt.title(f"Perturbed Text: {text}", fontsize=12)
                plt.axis("off")
                plt.show()

        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, "distances_generated_vs_orig.npy")
        distances_array = np.array(distances)
        np.save(save_path, distances_array)
        logger.debug("All generated embeddings and distances saved.")

        return distances_array, p_values

    def explain(
        self,
        instance: str,
        input_image_path: Any | None = None,  # noqa: ANN401
        output_dir: str | None = None,
        normalization_method: Literal["linear", "inverse"] | None = None,
        seed: int | None = 42,
        display_perturbation_images: bool = False,
        fidelity_plot: bool = False,
        **kwargs: Any,  # noqa: ANN401
    ) -> ImageGenerationAndEditingXWhyResult:
        """Generate an explanation for the given input instance.

        Args:
            instance: Text description for image generation or editing.
            input_image_path: The input object to explain.
            output_dir: Custom directory to save outputs.
            normalization_method: Method used to normalize text similarities.
            seed: Random seed for reproducibility.
            display_perturbation_images: Whether to show the generated perturbation
                images.
            fidelity_plot: Rendering fidelity scatter plot.
            **kwargs: Additional generation options (e.g., batch, size, extra_body).

        Returns:
            An outcome container carrying explanation data and surrogate metrics.

        Raises:
            FileNotFoundError: If the provided image path does not exist.
            TypeError: If the prompt is not a string.
            ValueError: If the prompt is empty or too short.
            RuntimeError: If base image generation fails or models not loaded.

        """
        prompt = instance
        output_dir = output_dir if output_dir is not None else self.config.output_dir  # type: ignore[union-attr]
        seed = seed if seed is not None else self.config.seed  # type: ignore[union-attr]

        kwargs["max_retries"] = (
            self.config.max_retries  # type: ignore[union-attr]
            if kwargs.get("max_retries") is None
            else kwargs["max_retries"]
        )
        kwargs["delay"] = (
            self.config.delay if kwargs.get("delay") is None else kwargs["delay"]  # type: ignore[union-attr]
        )

        normalization_method = (
            self.config.normalization_method  # type: ignore[union-attr]
            if normalization_method is None
            else normalization_method
        )

        # Handle backwards compatibility for 'normalization_mode'
        if "normalization_mode" in kwargs:
            normalization_method = kwargs.pop("normalization_mode")

        # Extract batch flag from kwargs if provided, defaulting to False
        batch = kwargs.pop("batch", False)

        self._prepare_environment(output_dir=output_dir, seed=seed)

        if self.state.text_perturbator is None:
            raise RuntimeError("Text perturbator is not initialized.")

        if seed != self.config.seed:  # type: ignore[union-attr]
            logger.debug("Updating perturbator RNG with new seed: %d", seed)
            self.state.text_perturbator.set_seed(seed)

        if input_image_path is not None and not os.path.exists(input_image_path):
            raise FileNotFoundError(f"Input image not found at {input_image_path}")

        logger.debug("Validating input prompt...")
        if not isinstance(prompt, str):
            raise TypeError("Prompt must be a string.")

        normalized_prompt = prompt.strip()

        if not normalized_prompt:
            raise ValueError("Prompt cannot be empty or whitespace only.")

        logger.info("Starting explanation process...")

        prompt_words = normalized_prompt.split()
        prompt_word_count = len(prompt_words)

        if len(normalized_prompt) < 10 and prompt_word_count >= 3:
            raise ValueError(
                "Prompt is too short for reliable image editing.\n"
                f'Provided prompt ({len(normalized_prompt)} chars): "{prompt}"\n'
                "Please use a more descriptive prompt (at least 18-20 chars)."
            )

        cfg_num_perturbations = (
            self.config.num_perturbations  # type: ignore[union-attr]
        )
        if cfg_num_perturbations < (2 * prompt_word_count):
            logger.warning(
                "The 'num_perturbations' (%d) is relatively small for a prompt "
                "with %d words. This may lead to inaccurate fidelity metrics "
                "(e.g., R-squared). Consider increasing it for better stability.",
                cfg_num_perturbations,
                prompt_word_count,
            )

        logger.info("Generating text perturbations...")
        perturbed_texts, binary_masks = self.state.text_perturbator.generate(
            text=normalized_prompt,
            num_perturbations=cfg_num_perturbations,
        )

        logger.info("Starting unified image generation/editing step...")

        # Execute the unified generation method (handles batch, generate, edit)
        base_generation_results = self._generate_images(
            prompts=[normalized_prompt],
            output_dir=output_dir,
            input_image_path=input_image_path,
            seed=seed,
            batch=batch,
            **kwargs,
        )
        is_base_success, base_image_path = base_generation_results[0]

        if not is_base_success:
            raise RuntimeError(
                f"Failed to generate the base image for the prompt: "
                f"'{normalized_prompt}'. The explanation process cannot proceed."
            )

        generated_images = self._generate_images(
            prompts=perturbed_texts,
            output_dir=output_dir,
            input_image_path=input_image_path,
            seed=seed,
            batch=batch,
            **kwargs,
        )

        perturbed_image_paths: list[str] = [
            img_path if success else "" for success, img_path in generated_images
        ]

        logger.info(
            "Computing %s distances between images (output distance)...",
            self.config.image_distance_type,  # type: ignore[union-attr]
        )
        image_distances, p_values = self._compute_perturbation_distances(
            input_image_path=base_image_path,
            generated_images=generated_images,
            prompts=perturbed_texts,
            display_image=display_perturbation_images,
            output_dir=output_dir,
        )

        logger.info(
            "Computing %s distances between texts (input distance)...",
            self.config.text_distance_type,  # type: ignore[union-attr]
        )

        text_embedder = self.state.text_embedding_model
        if text_embedder is None:
            raise RuntimeError("Text embedding model is not initialized.")

        input_text_distances: list[tuple[str, float]] = []
        text_p_values: list[float] = []

        return_p_val = getattr(self.config, "return_p_value", False)
        n_bootstrap = getattr(self.config, "n_bootstrap", 1000)
        is_wmd = (
            self.config.text_distance_type  # type: ignore[union-attr]
            == DistanceType.WMD
        )

        base_text_representation = (
            None if is_wmd else text_embedder.encode(normalized_prompt)
        )

        for perturbed_text in perturbed_texts:
            # 1. Input distance D(x_0, x_i) -> surrogate sample weights
            if is_wmd:
                res = calculate_distance(
                    metric=DistanceType.WMD,
                    source=normalized_prompt,
                    target=perturbed_text,
                    model=text_embedder.model,
                    return_p_value=return_p_val,
                    n_bootstrap=n_bootstrap,
                )
            else:
                current_text_representation = text_embedder.encode(perturbed_text)

                if (
                    base_text_representation is None
                    or base_text_representation.size == 0  # type: ignore[attr-defined]
                    or current_text_representation.size == 0  # type: ignore[attr-defined]
                ):
                    res = (float("nan"), float("nan")) if return_p_val else float("nan")
                else:
                    res = calculate_distance(
                        metric=self.config.text_distance_type,  # type: ignore[union-attr]
                        source=base_text_representation,
                        target=current_text_representation,
                        mode="spatial",
                        return_p_value=return_p_val,
                        n_bootstrap=n_bootstrap,
                    )

            if isinstance(res, tuple):
                p_val, dist_val = res
                text_p_values.append(float(p_val))
                input_text_distances.append((perturbed_text, float(dist_val)))
            else:
                input_text_distances.append((perturbed_text, float(res)))

        # Peer-to-peer validity: keep index i only when both text (input)
        # distance and image (output) distance are finite.
        logger.info("Validating input text and output image perturbation distances...")
        text_distances_raw = np.array(
            [dist for _, dist in input_text_distances], dtype=float
        )
        image_distances_raw = np.array(image_distances, dtype=float)

        valid_mask = np.isfinite(text_distances_raw) & np.isfinite(image_distances_raw)
        valid_count = int(np.sum(valid_mask))
        total_count = len(valid_mask)
        valid_ratio = valid_count / total_count

        min_valid_ratio = self.config.min_valid_ratio  # type: ignore[union-attr]

        if valid_count == 0:
            error_msg = (
                "All perturbations failed (0 valid input/output distance pairs). "
                "Cannot fit the surrogate model with an empty dataset. "
                "Aborting explanation."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)
        if valid_ratio < min_valid_ratio:
            logger.warning(
                "Low valid perturbation ratio. Only %.1f%% succeeded (%d/%d). "
                "Training surrogate model with reduced sample size, which may "
                "lead to unstable explanations.",
                valid_ratio * 100,
                valid_count,
                total_count,
            )

        valid_indices = np.where(valid_mask)[0]
        valid_input_text_distances = [input_text_distances[i] for i in valid_indices]
        text_distances_valid = text_distances_raw[valid_mask]
        image_distances_valid = image_distances_raw[valid_mask]

        logger.info("Normalizing output image distances for surrogate target...")
        output_image_scores: list[tuple[str, float]] = [
            (perturbed_image_paths[i], float(image_distances_raw[i]))
            for i in valid_indices
        ]
        sims = DistanceNormalizer.min_max(
            scores=output_image_scores,
            mode=normalization_method,
        )

        # X: Binary feature matrix for valid perturbations.
        # Y: Normalized output distance target from generated images.
        # Weights: Computed from valid input text distances.
        x_valid = np.vstack(
            [np.array(binary_masks[i], dtype=int) for i in valid_indices]
        )
        y_valid = np.array([sim for _, sim in sims], dtype=float)

        if self.config.use_best_surrogate:  # type: ignore[union-attr]
            logger.info(
                "Searching for the optimal surrogate model among available "
                "candidates..."
            )
            method, score = SurrogateTrainer.find_best(
                x=x_valid,
                y=y_valid,
                distances=text_distances_valid,
                seed=seed,
                epsilon=self.config.epsilon,  # type: ignore[union-attr]
                kernel_width=self.config.kernel_width,  # type: ignore[union-attr]
                ridge_alpha=self.config.ridge_alpha,  # type: ignore[union-attr]
                normalize_distances=False,
            )
            logger.info(
                "Optimization complete. Selected surrogate model: "
                "'%s' (Best Score: %.4f)",
                method.value,
                score,
            )
        else:
            method = self.config.surrogate_type  # type: ignore[assignment, union-attr]
            logger.info(
                "Skipping surrogate search. Using configured default: '%s'",
                method.value,
            )

        weights = SurrogateTrainer.compute_weights(
            method=method,
            distances=text_distances_valid,
            kernel_width=self.config.kernel_width,  # type: ignore[union-attr]
            epsilon=self.config.epsilon,  # type: ignore[union-attr]
            normalize_distances=False,
        )

        surrogate = SurrogateFactory.create(
            method=method,
            seed=self.config.seed,  # type: ignore[union-attr]
            ridge_alpha=self.config.ridge_alpha,  # type: ignore[union-attr]
        )

        surrogate.fit(x_valid, y_valid, weights)

        coeffs = surrogate.coefficients()
        y_pred_valid = surrogate.predict(x_valid)

        logger.info("Computing regression metrics...")
        metrics = RegressionMetrics.calculate(
            y_true=y_valid,
            y_pred=y_pred_valid,
            weights=weights,
            num_features=len(coeffs),
        )

        cfg_model_name = self.config.model_name  # type: ignore[union-attr]

        logger.info("Save variables data to pickle file...")
        save_data_to_pickle(
            output_path=os.path.join(
                output_dir,
                f"{cfg_model_name.replace('/', '_')}.pkl",
            ),
            responses=perturbed_texts,
            perturbations=binary_masks,
            image_distances=image_distances,
            text_distances=input_text_distances,
            sims=sims,
            normalization_method=normalization_method,
            normalized_prompt=normalized_prompt,
            num_perturbations=cfg_num_perturbations,
            seed=seed,
        )

        logger.info("Saving perturbation data to CSV...")
        csv_path = save_perturbation_data_to_csv(
            perturbations=binary_masks,  # type: ignore[arg-type]
            similarities=sims,
            text_distances=valid_input_text_distances,
            output_path=os.path.join(output_dir, f"perturbation_data_{method}.csv"),
        )

        raw_data: dict[str, Any] = {
            "prompt": normalized_prompt,
            "csv_output_path": csv_path,
            "perturbed_inputs": perturbed_texts,
            "perturbed_outputs": perturbed_image_paths,
            "input_perturbed_text_distances": valid_input_text_distances,
            "input_perturbed_text_valid_distances": text_distances_valid,
            "output_perturbed_image_distances": output_image_scores,
            "output_perturbed_image_valid_distances": image_distances_valid,
            "similarities": sims,
            "weights": weights,
            "y_target": y_valid,
            "y_pred": y_pred_valid,
        }

        if return_p_val:
            if p_values:
                p_values_raw = np.array(p_values, dtype=float)
                raw_data["image_p_values"] = p_values_raw[valid_mask]
            if text_p_values:
                text_p_values_raw = np.array(text_p_values, dtype=float)
                raw_data["text_p_values"] = text_p_values_raw[valid_mask]

        if self.config.use_best_surrogate:  # type: ignore[union-attr]
            raw_data["best_surrogate_method"] = method
        else:
            raw_data["surrogate_method"] = method

        result = ImageGenerationAndEditingXWhyResult(
            words=prompt_words,
            instance=input_image_path,
            coefficients=coeffs,
            metrics=metrics,
            raw_data=raw_data,
        )

        if fidelity_plot:
            logger.info("Rendering fidelity plot as requested...")
            result.plot(show=True)

        return result
