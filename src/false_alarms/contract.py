
"""Contrats de données du module M4 — False Alarm Reduction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


# Version du contrat de données M4.
SCHEMA_VERSION = "1.0"


class NegativeCategory(str, Enum):
    """Catégories visuelles utilisées pour l'annotation M4."""

    SMOKE = "smoke"
    CLOUD = "cloud"
    FOG = "fog"
    DUST = "dust"
    STEAM = "steam"
    GLARE = "glare"
    HAZE = "haze"
    OTHER_NEGATIVE = "other_negative"
    UNKNOWN = "unknown"


class ReviewStatus(str, Enum):
    """Statut de validation humaine d'un candidat."""

    PENDING = "pending"
    VERIFIED = "verified"
    AMBIGUOUS = "ambiguous"


class DatasetSplit(str, Enum):
    """Partitions du protocole temporel commun."""

    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class FilterDecision(str, Enum):
    """Décisions possibles du futur filtre M4."""

    KEEP = "keep"
    REJECT = "reject"
    REVIEW = "review"


@dataclass(frozen=True)
class HardNegativeCandidate:
    """Candidat issu d'une détection M2 à vérifier."""

    sequence_id: str
    image_path: str
    relative_seconds: int
    split: DatasetSplit
    box: tuple[float, float, float, float]
    confidence: float
    model_version: str

    # Une détection candidate n'est pas une annotation confirmée.
    category: NegativeCategory = NegativeCategory.UNKNOWN
    review_status: ReviewStatus = ReviewStatus.PENDING
    annotation_source: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Vérifier la cohérence des données du candidat."""

        # Vérifier les identifiants et la provenance.
        for name in ("sequence_id", "image_path", "model_version"):
            value = getattr(self, name)

            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Invalid {name}")

        # Vérifier le type de l'offset temporel.
        if type(self.relative_seconds) is not int:
            raise ValueError("Invalid relative_seconds")

        # Vérifier les valeurs des énumérations.
        if not isinstance(self.split, DatasetSplit):
            raise ValueError("Invalid dataset split")

        if not isinstance(self.category, NegativeCategory):
            raise ValueError("Invalid category")

        if not isinstance(self.review_status, ReviewStatus):
            raise ValueError("Invalid review status")

        # Vérifier la version du contrat.
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("Unsupported schema version")

        # Vérifier les quatre coordonnées de la bounding box.
        if len(self.box) != 4:
            raise ValueError("Box must contain four coordinates")

        if not all(
            isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            for v in self.box
        ):
            raise ValueError("Invalid box coordinates")

        x1, y1, x2, y2 = self.box

        # Rejeter les coordonnées négatives et les boxes dégénérées.
        if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid bounding box geometry")

        # Vérifier le score de confiance produit par M2.
        if (
            not isinstance(self.confidence, (int, float))
            or isinstance(self.confidence, bool)
            or not math.isfinite(self.confidence)
            or not 0.0 <= self.confidence <= 1.0
        ):
            raise ValueError("Invalid confidence score")

        # Une annotation vérifiée doit avoir une catégorie connue
        # et une provenance explicite.
        if self.review_status == ReviewStatus.VERIFIED:
            if self.category == NegativeCategory.UNKNOWN:
                raise ValueError("Verified category cannot be unknown")

            if (
                not isinstance(self.annotation_source, str)
                or not self.annotation_source.strip()
            ):
                raise ValueError("Missing annotation source")

    @property
    def is_hard_negative(self) -> bool:
        """Indiquer si le candidat est un négatif vérifié."""

        return (
            self.review_status == ReviewStatus.VERIFIED
            and self.category not in {
                NegativeCategory.SMOKE,
                NegativeCategory.UNKNOWN,
            }
        )

    @property
    def eligible_for_training(self) -> bool:
        """Autoriser uniquement les annotations vérifiées du train."""

        return (
            self.split == DatasetSplit.TRAIN
            and self.review_status == ReviewStatus.VERIFIED
            and self.category != NegativeCategory.UNKNOWN
        )
