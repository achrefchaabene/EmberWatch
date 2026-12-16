
"""Adaptateur entre les métadonnées M1 et les détections M2."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral
from typing import Any

from src.false_alarms.contract import (
    DatasetSplit,
    HardNegativeCandidate,
)


# Colonnes M1 nécessaires pour construire un candidat M4.
REQUIRED_MANIFEST_FIELDS = {
    "sequence_id",
    "image_path",
    "relative_seconds",
    "split",
    "width",
    "height",
}


def create_candidate(
    manifest_row: Mapping[str, Any],
    detection: Mapping[str, Any],
    model_version: str,
) -> HardNegativeCandidate:
    """Construire un candidat M4 à partir de M1 et M2."""

    # Vérifier la présence des métadonnées obligatoires.
    missing = REQUIRED_MANIFEST_FIELDS - set(manifest_row)

    if missing:
        raise ValueError(
            f"Missing manifest fields: {sorted(missing)}"
        )

    # Vérifier les champs obligatoires de la détection M2.
    if "box" not in detection or "confidence" not in detection:
        raise ValueError("Missing detection fields")

    # Accepter uniquement les détections de fumée.
    if detection.get("label", "smoke") != "smoke":
        raise ValueError("Unsupported detection label")

    # Récupérer les dimensions originales de l'image.
    width = manifest_row["width"]
    height = manifest_row["height"]

    # Vérifier que les dimensions sont des entiers positifs.
    for dimension in (width, height):
        if (
            isinstance(dimension, bool)
            or not isinstance(dimension, Integral)
            or dimension <= 0
        ):
            raise ValueError("Invalid image dimensions")

    # Vérifier l'offset avant sa conversion en entier Python.
    offset = manifest_row["relative_seconds"]

    if (
        isinstance(offset, bool)
        or not isinstance(offset, Integral)
    ):
        raise ValueError("Invalid relative_seconds")

    # Utiliser le split fourni par le manifest M1.
    split = DatasetSplit(manifest_row["split"])

    # Interdire l'utilisation du test pendant le mining.
    if split == DatasetSplit.TEST:
        raise ValueError(
            "Test split is forbidden for hard negative mining"
        )

    # Vérifier le format de la bounding box M2.
    raw_box = detection["box"]

    if not isinstance(raw_box, (list, tuple)):
        raise ValueError("Invalid detection box format")

    # Construire le candidat avec les validations du contrat M4.
    candidate = HardNegativeCandidate(
        sequence_id=manifest_row["sequence_id"],
        image_path=manifest_row["image_path"],
        relative_seconds=int(offset),
        split=split,
        box=tuple(raw_box),
        confidence=detection["confidence"],
        model_version=model_version,
    )

    # Vérifier que la box reste dans l'image originale.
    x1, y1, x2, y2 = candidate.box

    if x2 > width or y2 > height:
        raise ValueError("Bounding box outside image boundaries")

    # Ne jamais déduire automatiquement la catégorie
    # à partir de l'offset ou de l'absence d'annotation.
    # Le candidat reste UNKNOWN et PENDING.
    return candidate
