
"""Analyse exploratoire du dataset humain verifie M4."""

from __future__ import annotations

import json
import math

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Utiliser un backend graphique sans interface utilisateur.
# Cela permet de generer des figures depuis un terminal.
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.false_alarms.contract import (
    DatasetSplit,
    NegativeCategory,
)

from src.false_alarms.data_science.dataset_loader import (
    LoadedVerifiedDataset,
    DEFAULT_DATASET_ROOT,
    HARD_NEGATIVE_CATEGORIES,
    load_verified_dataset,
    assess_dataset_quality,
)


# =====================================================
# 1. Configuration generale de l'EDA
# =====================================================

EDA_VERSION = "1.0"

DEFAULT_EDA_OUTPUT_DIR = Path(
    "data/processed/false_alarms/eda"
)

# Convention des classes binaires.
CLASS_NAMES = {
    0: "hard_negative",
    1: "smoke",
}

# Ordre deterministe des categories humaines.
CATEGORY_ORDER = (
    NegativeCategory.SMOKE.value,
    *sorted(
        category.value
        for category in HARD_NEGATIVE_CATEGORIES
    ),
)

# Colonnes numeriques disponibles dans le dataset.
EDA_NUMERIC_COLUMNS = (
    "confidence",
    "relative_seconds",
    "x1",
    "y1",
    "x2",
    "y2",
)

# Couleurs coherentes entre les visualisations.
CLASS_COLORS = {
    "smoke": "#2563EB",
    "hard_negative": "#F59E0B",
}

SPLIT_COLORS = {
    "train": "#16A34A",
    "val": "#7C3AED",
}


# =====================================================
# 2. Configuration des visualisations
# =====================================================

@dataclass(frozen=True)
class EDAConfig:
    """Configurer les analyses et les figures."""

    confidence_bins: int = 20

    geometry_bins: int = 30

    temporal_bins: int = 30

    figure_dpi: int = 150

    top_sequences: int = 15

    def __post_init__(self):
        """Verifier les parametres de configuration."""

        for field_name in (
            "confidence_bins",
            "geometry_bins",
            "temporal_bins",
            "figure_dpi",
            "top_sequences",
        ):

            value = getattr(self, field_name)

            if type(value) is not int or value <= 0:

                raise ValueError(
                    f"Invalid EDA configuration: {field_name}"
                )


# =====================================================
# 3. Structure des resultats de l'EDA
# =====================================================

@dataclass(frozen=True)
class EDAResult:
    """Regrouper les resultats de l'analyse exploratoire."""

    summary: dict

    class_distribution: pd.DataFrame

    category_distribution: pd.DataFrame

    confidence_statistics: pd.DataFrame

    geometry_statistics: pd.DataFrame

    sequence_statistics: pd.DataFrame

    temporal_statistics: pd.DataFrame

    eda_version: str = EDA_VERSION


# =====================================================
# 4. Statistiques descriptives numeriques
# =====================================================

def describe_numeric_values(
    values: pd.Series,
) -> dict:
    """Calculer des statistiques descriptives reproductibles."""

    if not isinstance(values, pd.Series):

        raise TypeError(
            "Expected a Pandas Series."
        )

    # Convertir explicitement les valeurs numeriques.
    numeric_values = pd.to_numeric(
        values,
        errors="raise",
    )

    array = numeric_values.to_numpy(
        dtype=np.float64
    )

    # Refuser les donnees invalides au lieu de les ignorer.
    if not np.isfinite(array).all():

        raise ValueError(
            "Non-finite values in EDA input."
        )

    count = int(array.size)

    # Retourner un schema stable pour les groupes vides.
    if count == 0:

        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "q05": None,
            "q25": None,
            "median": None,
            "q75": None,
            "q95": None,
            "max": None,
            "iqr": None,
        }

    # Calculer les quantiles avec une interpolation fixe.
    quantiles = np.quantile(
        array,
        [0.05, 0.25, 0.50, 0.75, 0.95],
        method="linear",
    )

    # Utiliser l'ecart-type empirique pour les groupes
    # contenant au moins deux observations.
    standard_deviation = (
        float(np.std(array, ddof=1))
        if count > 1
        else None
    )

    statistics = {
        "count": count,
        "mean": float(np.mean(array)),
        "std": standard_deviation,
        "min": float(np.min(array)),
        "q05": float(quantiles[0]),
        "q25": float(quantiles[1]),
        "median": float(quantiles[2]),
        "q75": float(quantiles[3]),
        "q95": float(quantiles[4]),
        "max": float(np.max(array)),
        "iqr": float(
            quantiles[3] - quantiles[1]
        ),
    }

    # Detecter un eventuel debordement numerique.
    for value in statistics.values():

        if value is not None and not math.isfinite(value):

            raise ValueError(
                "Non-finite descriptive statistic."
            )

    return statistics


# =====================================================
# 5. Distribution des classes binaires
# =====================================================

def build_class_distribution(
    dataset: LoadedVerifiedDataset,
) -> pd.DataFrame:
    """Analyser la distribution des classes TRAIN et VAL."""

    if not isinstance(dataset, LoadedVerifiedDataset):

        raise TypeError(
            "Expected a LoadedVerifiedDataset."
        )

    rows = []

    for split in (
        DatasetSplit.TRAIN,
        DatasetSplit.VAL,
    ):

        dataframe = dataset.get_partition(split)

        total = len(dataframe)

        # Conserver les deux classes meme si elles sont absentes.
        for binary_label, class_name in CLASS_NAMES.items():

            subset = dataframe.loc[
                dataframe["binary_label"] == binary_label
            ]

            count = len(subset)

            percentage = (
                100.0 * count / total
                if total > 0
                else 0.0
            )

            rows.append({
                "split": split.value,
                "binary_label": binary_label,
                "class_name": class_name,
                "count": count,
                "percentage": percentage,
                "unique_sequences": int(
                    subset["sequence_id"].nunique()
                ),
                "unique_source_images": int(
                    subset["source_image_path"].nunique()
                ),
                "unique_image_hashes": int(
                    subset["image_sha256"].nunique()
                ),
            })

    return pd.DataFrame(rows)


# =====================================================
# 6. Distribution des categories humaines
# =====================================================

def build_category_distribution(
    dataset: LoadedVerifiedDataset,
) -> pd.DataFrame:
    """Analyser les categories smoke et hard negatives."""

    if not isinstance(dataset, LoadedVerifiedDataset):

        raise TypeError(
            "Expected a LoadedVerifiedDataset."
        )

    rows = []

    for split in (
        DatasetSplit.TRAIN,
        DatasetSplit.VAL,
    ):

        dataframe = dataset.get_partition(split)

        total = len(dataframe)

        # Nombre total de candidats negatifs.
        total_negatives = int(
            (dataframe["binary_label"] == 0).sum()
        )

        for category in CATEGORY_ORDER:

            subset = dataframe.loc[
                dataframe["category"] == category
            ]

            count = len(subset)

            binary_label = (
                1
                if category == NegativeCategory.SMOKE.value
                else 0
            )

            percentage = (
                100.0 * count / total
                if total > 0
                else 0.0
            )

            # Calculer la proportion parmi les faux positifs
            # uniquement pour les categories negatives.
            negative_percentage = None

            if binary_label == 0 and total_negatives > 0:

                negative_percentage = (
                    100.0 * count / total_negatives
                )

            rows.append({
                "split": split.value,
                "category": category,
                "binary_label": binary_label,
                "count": count,
                "percentage": percentage,
                "percentage_of_hard_negatives": (
                    negative_percentage
                ),
                "unique_sequences": int(
                    subset["sequence_id"].nunique()
                ),
                "unique_source_images": int(
                    subset["source_image_path"].nunique()
                ),
                "unique_image_hashes": int(
                    subset["image_sha256"].nunique()
                ),
            })

    return pd.DataFrame(rows)

# =====================================================
# 7. Analyse des scores de confiance M2
# =====================================================

def build_confidence_statistics(
    dataset: LoadedVerifiedDataset,
) -> pd.DataFrame:
    """Analyser la confiance M2 par classe et categorie."""

    if not isinstance(dataset, LoadedVerifiedDataset):

        raise TypeError(
            "Expected a LoadedVerifiedDataset."
        )

    rows = []

    for split in (
        DatasetSplit.TRAIN,
        DatasetSplit.VAL,
    ):

        dataframe = dataset.get_partition(split)

        # Verifier les limites des scores du detecteur.
        confidence = dataframe["confidence"]

        if not confidence.between(0.0, 1.0).all():

            raise ValueError(
                "Confidence outside valid range."
            )

        # Statistiques globales de la partition.
        rows.append({
            "split": split.value,
            "group_type": "overall",
            "group_name": "all_candidates",
            **describe_numeric_values(confidence),
        })

        # Statistiques par classe binaire.
        for binary_label, class_name in CLASS_NAMES.items():

            subset = dataframe.loc[
                dataframe["binary_label"] == binary_label
            ]

            rows.append({
                "split": split.value,
                "group_type": "binary_class",
                "group_name": class_name,
                **describe_numeric_values(
                    subset["confidence"]
                ),
            })

        # Statistiques par categorie humaine.
        for category in CATEGORY_ORDER:

            subset = dataframe.loc[
                dataframe["category"] == category
            ]

            rows.append({
                "split": split.value,
                "group_type": "category",
                "group_name": category,
                **describe_numeric_values(
                    subset["confidence"]
                ),
            })

    return pd.DataFrame(rows)


# =====================================================
# 8. Analyse du chevauchement des scores
# =====================================================

def compute_confidence_overlap(
    smoke_scores: pd.Series,
    negative_scores: pd.Series,
    bins: int = 20,
) -> dict:
    """Mesurer le chevauchement empirique des scores."""

    if type(bins) is not int or bins <= 0:

        raise ValueError(
            "Invalid confidence histogram bins."
        )

    # Convertir les scores en tableaux numeriques.
    smoke = smoke_scores.to_numpy(
        dtype=np.float64
    )

    negatives = negative_scores.to_numpy(
        dtype=np.float64
    )

    # Verifier la validite des scores.
    for array in (smoke, negatives):

        if not np.isfinite(array).all():

            raise ValueError(
                "Non-finite confidence scores."
            )

        if np.any(
            (array < 0.0) | (array > 1.0)
        ):

            raise ValueError(
                "Confidence outside valid range."
            )

    # Le chevauchement est indefini si une classe manque.
    if smoke.size == 0 or negatives.size == 0:

        return {
            "status": "INSUFFICIENT_CLASSES",
            "smoke_count": int(smoke.size),
            "hard_negative_count": int(negatives.size),
            "histogram_bins": bins,
            "overlap_coefficient": None,
            "median_difference": None,
        }

    # Utiliser les memes intervalles pour les deux classes.
    edges = np.linspace(
        0.0,
        1.0,
        bins + 1,
    )

    smoke_histogram, _ = np.histogram(
        smoke,
        bins=edges,
    )

    negative_histogram, _ = np.histogram(
        negatives,
        bins=edges,
    )

    # Normaliser les histogrammes independamment.
    smoke_distribution = (
        smoke_histogram / smoke.size
    )

    negative_distribution = (
        negative_histogram / negatives.size
    )

    # Calculer la somme des masses communes.
    overlap = float(
        np.minimum(
            smoke_distribution,
            negative_distribution,
        ).sum()
    )

    # Corriger les eventuels ecarts d'arrondi numerique.
    overlap = min(
        1.0,
        max(0.0, overlap),
    )

    # Comparer les medianes des deux classes.
    median_difference = float(
        np.median(smoke)
        - np.median(negatives)
    )

    return {
        "status": "COMPUTED",
        "smoke_count": int(smoke.size),
        "hard_negative_count": int(negatives.size),
        "histogram_bins": bins,
        "overlap_coefficient": overlap,
        "median_difference": median_difference,
    }


# =====================================================
# 9. Analyse comparative TRAIN et VAL
# =====================================================

def build_confidence_overlap_report(
    dataset: LoadedVerifiedDataset,
    config: EDAConfig | None = None,
) -> dict:
    """Comparer les distributions de confiance M2."""

    if not isinstance(dataset, LoadedVerifiedDataset):

        raise TypeError(
            "Expected a LoadedVerifiedDataset."
        )

    if config is None:

        config = EDAConfig()

    if not isinstance(config, EDAConfig):

        raise TypeError(
            "Expected an EDAConfig."
        )

    report = {
        "method": "normalized_histogram_overlap",
        "confidence_range": [0.0, 1.0],
        "histogram_bins": config.confidence_bins,
        "scope": "human_verified_selected_candidates",
        "threshold_optimization_performed": False,
        "test_partition_used": False,
        "partitions": {},
    }

    for split in (
        DatasetSplit.TRAIN,
        DatasetSplit.VAL,
    ):

        dataframe = dataset.get_partition(split)

        # Extraire les scores des deux classes.
        smoke_scores = dataframe.loc[
            dataframe["binary_label"] == 1,
            "confidence",
        ]

        negative_scores = dataframe.loc[
            dataframe["binary_label"] == 0,
            "confidence",
        ]

        # Mesurer le chevauchement global.
        global_overlap = compute_confidence_overlap(
            smoke_scores=smoke_scores,
            negative_scores=negative_scores,
            bins=config.confidence_bins,
        )

        # Comparer la fumee a chaque type de faux positif.
        category_overlaps = {}

        for category in sorted(
            item.value
            for item in HARD_NEGATIVE_CATEGORIES
        ):

            category_scores = dataframe.loc[
                dataframe["category"] == category,
                "confidence",
            ]

            category_overlaps[category] = (
                compute_confidence_overlap(
                    smoke_scores=smoke_scores,
                    negative_scores=category_scores,
                    bins=config.confidence_bins,
                )
            )

        report["partitions"][split.value] = {
            "global_overlap": global_overlap,
            "category_overlaps": category_overlaps,
        }

    return report

# =====================================================
# 10. Configuration des variables geometriques
# =====================================================

GEOMETRY_COLUMNS = (
    "bbox_width",
    "bbox_height",
    "bbox_area",
    "bbox_aspect_ratio",
    "bbox_center_x",
    "bbox_center_y",
    "bbox_diagonal",
    "bbox_perimeter",
)


# =====================================================
# 11. Calcul des caracteristiques geometriques
# =====================================================

def compute_bbox_geometry(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """Calculer les caracteristiques des bounding boxes."""

    if not isinstance(dataframe, pd.DataFrame):

        raise TypeError(
            "Expected a Pandas DataFrame."
        )

    required_columns = {
        "x1",
        "y1",
        "x2",
        "y2",
    }

    missing_columns = (
        required_columns - set(dataframe.columns)
    )

    if missing_columns:

        raise ValueError(
            f"Missing geometry columns: "
            f"{sorted(missing_columns)}"
        )

    # Travailler sur une copie pour proteger le dataset.
    result = dataframe.copy(deep=True)

    # Convertir explicitement les coordonnees.
    for column in required_columns:

        result[column] = pd.to_numeric(
            result[column],
            errors="raise",
        ).astype("float64")

        if not np.isfinite(
            result[column].to_numpy()
        ).all():

            raise ValueError(
                f"Non-finite bounding box coordinate: {column}"
            )

    # Verifier la validite des bounding boxes.
    invalid_boxes = (
        (result["x1"] < 0)
        | (result["y1"] < 0)
        | (result["x2"] <= result["x1"])
        | (result["y2"] <= result["y1"])
    )

    if invalid_boxes.any():

        raise ValueError(
            "Invalid bounding box geometry."
        )

    # Largeur et hauteur en pixels.
    result["bbox_width"] = (
        result["x2"] - result["x1"]
    )

    result["bbox_height"] = (
        result["y2"] - result["y1"]
    )

    # Surface de la bounding box en pixels carres.
    result["bbox_area"] = (
        result["bbox_width"]
        * result["bbox_height"]
    )

    # Rapport largeur sur hauteur.
    result["bbox_aspect_ratio"] = (
        result["bbox_width"]
        / result["bbox_height"]
    )

    # Coordonnees du centre de la detection.
    result["bbox_center_x"] = (
        result["x1"]
        + result["bbox_width"] / 2.0
    )

    result["bbox_center_y"] = (
        result["y1"]
        + result["bbox_height"] / 2.0
    )

    # Longueur de la diagonale.
    result["bbox_diagonal"] = np.hypot(
        result["bbox_width"],
        result["bbox_height"],
    )

    # Perimetre du rectangle.
    result["bbox_perimeter"] = 2.0 * (
        result["bbox_width"]
        + result["bbox_height"]
    )

    # Verifier toutes les features calculees.
    geometry = result[
        list(GEOMETRY_COLUMNS)
    ].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(geometry).all():

        raise ValueError(
            "Non-finite computed geometry."
        )

    return result


# =====================================================
# 12. Statistiques geometriques par groupe
# =====================================================

def build_geometry_statistics(
    dataset: LoadedVerifiedDataset,
) -> pd.DataFrame:
    """Analyser la geometrie par classe et categorie."""

    if not isinstance(dataset, LoadedVerifiedDataset):

        raise TypeError(
            "Expected a LoadedVerifiedDataset."
        )

    rows = []

    for split in (
        DatasetSplit.TRAIN,
        DatasetSplit.VAL,
    ):

        dataframe = dataset.get_partition(split)

        # Calculer les variables geometriques.
        geometry = compute_bbox_geometry(
            dataframe
        )

        # Construire les groupes d'analyse.
        groups = [
            (
                "overall",
                "all_candidates",
                geometry,
            )
        ]

        # Ajouter les groupes par classe binaire.
        for binary_label, class_name in CLASS_NAMES.items():

            subset = geometry.loc[
                geometry["binary_label"] == binary_label
            ]

            groups.append((
                "binary_class",
                class_name,
                subset,
            ))

        # Ajouter les groupes par categorie humaine.
        for category in CATEGORY_ORDER:

            subset = geometry.loc[
                geometry["category"] == category
            ]

            groups.append((
                "category",
                category,
                subset,
            ))

        # Calculer les statistiques de chaque feature.
        for group_type, group_name, subset in groups:

            for feature in GEOMETRY_COLUMNS:

                rows.append({
                    "split": split.value,
                    "group_type": group_type,
                    "group_name": group_name,
                    "feature": feature,
                    **describe_numeric_values(
                        subset[feature]
                    ),
                })

    return pd.DataFrame(rows)


# =====================================================
# 13. Classification des formes geometriques
# =====================================================

def classify_bbox_shapes(
    dataframe: pd.DataFrame,
    lower_ratio: float = 0.8,
    upper_ratio: float = 1.25,
) -> pd.Series:
    """Classer les detections selon leur aspect ratio."""

    # Verifier les seuils exploratoires.
    for value in (lower_ratio, upper_ratio):

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):

            raise ValueError(
                "Invalid shape classification threshold."
            )

    if not 0 < lower_ratio < 1 < upper_ratio:

        raise ValueError(
            "Invalid aspect ratio thresholds."
        )

    geometry = compute_bbox_geometry(
        dataframe
    )

    ratios = geometry[
        "bbox_aspect_ratio"
    ].to_numpy()

    # Distinguer les formes verticales,
    # horizontales et approximativement carrees.
    shapes = np.select(
        [
            ratios < lower_ratio,
            ratios > upper_ratio,
        ],
        [
            "vertical",
            "horizontal",
        ],
        default="approximately_square",
    )

    return pd.Series(
        shapes,
        index=dataframe.index,
        name="bbox_shape",
        dtype="string",
    )


# =====================================================
# 14. Distribution des formes par classe
# =====================================================

def build_bbox_shape_distribution(
    dataset: LoadedVerifiedDataset,
) -> pd.DataFrame:
    """Comparer les formes des detections M2."""

    if not isinstance(dataset, LoadedVerifiedDataset):

        raise TypeError(
            "Expected a LoadedVerifiedDataset."
        )

    rows = []

    shape_names = (
        "vertical",
        "approximately_square",
        "horizontal",
    )

    for split in (
        DatasetSplit.TRAIN,
        DatasetSplit.VAL,
    ):

        dataframe = dataset.get_partition(split)

        dataframe["bbox_shape"] = (
            classify_bbox_shapes(dataframe)
        )

        for binary_label, class_name in CLASS_NAMES.items():

            subset = dataframe.loc[
                dataframe["binary_label"] == binary_label
            ]

            total = len(subset)

            for shape in shape_names:

                count = int(
                    (subset["bbox_shape"] == shape).sum()
                )

                percentage = (
                    100.0 * count / total
                    if total > 0
                    else 0.0
                )

                rows.append({
                    "split": split.value,
                    "binary_label": binary_label,
                    "class_name": class_name,
                    "bbox_shape": shape,
                    "count": count,
                    "percentage": percentage,
                })

    return pd.DataFrame(rows)
