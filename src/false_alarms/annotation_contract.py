
"""Contrat des annotations humaines du module M4 — EmberWatch."""

from __future__ import annotations

import re
import uuid

from dataclasses import dataclass, replace
from datetime import datetime, timezone

from src.false_alarms.contract import (
    DatasetSplit,
    HardNegativeCandidate,
    NegativeCategory,
    ReviewStatus,
)

from src.false_alarms.candidate_export import (
    generate_candidate_id,
)

from src.false_alarms.hard_negative_mining import (
    expected_split,
)


# =========================================================
# 1. Configuration du contrat d'annotation
# =========================================================

# Version indépendante du contrat des annotations humaines.
ANNOTATION_VERSION = "1.0"

# Sources de prédictions autorisées.
ALLOWED_PREDICTION_SOURCES = frozenset({
    "m2",
    "synthetic",
})

# Format attendu pour une empreinte SHA-256.
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")

# Format des identifiants générés par le pipeline M4.
CANDIDATE_ID_PATTERN = re.compile(r"m4_[0-9a-f]{64}")

# Format des identifiants des décisions humaines.
ANNOTATION_ID_PATTERN = re.compile(r"ann_[0-9a-f]{32}")


# =========================================================
# 2. Fonctions de validation
# =========================================================

def validate_text(value: str, field_name: str) -> None:
    """Vérifier qu'un champ textuel obligatoire est valide."""

    if not isinstance(value, str):
        raise ValueError(f"Invalid {field_name}")

    if not value.strip():
        raise ValueError(f"Empty {field_name}")

    if value != value.strip():
        raise ValueError(
            f"Unexpected surrounding spaces: {field_name}"
        )


def validate_sha256(value: str, field_name: str) -> None:
    """Vérifier le format d'une empreinte SHA-256."""

    if (
        not isinstance(value, str)
        or SHA256_PATTERN.fullmatch(value) is None
    ):
        raise ValueError(f"Invalid SHA-256: {field_name}")


def validate_candidate_id(candidate_id: str) -> None:
    """Vérifier le format d'un identifiant de candidat M4."""

    if (
        not isinstance(candidate_id, str)
        or CANDIDATE_ID_PATTERN.fullmatch(candidate_id) is None
    ):
        raise ValueError("Invalid candidate ID")


def validate_annotation_id(annotation_id: str) -> None:
    """Vérifier le format d'un identifiant d'annotation."""

    if (
        not isinstance(annotation_id, str)
        or ANNOTATION_ID_PATTERN.fullmatch(annotation_id) is None
    ):
        raise ValueError("Invalid annotation ID")


def validate_utc_timestamp(value: str) -> datetime:
    """Vérifier et convertir un horodatage ISO 8601 UTC."""

    validate_text(value, "annotated_at_utc")

    try:
        timestamp = datetime.fromisoformat(value)

    except ValueError as error:
        raise ValueError(
            "Invalid annotation timestamp"
        ) from error

    # Refuser les dates sans fuseau horaire.
    if timestamp.tzinfo is None:
        raise ValueError(
            "Annotation timestamp must include timezone"
        )

    # Imposer un décalage UTC égal à zéro.
    if timestamp.utcoffset() != timezone.utc.utcoffset(None):
        raise ValueError(
            "Annotation timestamp must be UTC"
        )

    return timestamp


def validate_annotation_decision(
    category: NegativeCategory,
    review_status: ReviewStatus,
) -> None:
    """Vérifier la cohérence d'une décision humaine."""

    if not isinstance(category, NegativeCategory):
        raise ValueError("Invalid annotation category")

    if not isinstance(review_status, ReviewStatus):
        raise ValueError("Invalid annotation review status")

    # Une décision humaine ne peut pas rester en attente.
    # PENDING est réservé aux candidats non examinés.
    if review_status == ReviewStatus.PENDING:
        raise ValueError(
            "Human annotation cannot be pending"
        )

    # Une annotation vérifiée doit avoir une catégorie connue.
    if review_status == ReviewStatus.VERIFIED:
        if category == NegativeCategory.UNKNOWN:
            raise ValueError(
                "Verified annotation cannot be unknown"
            )

    # Une décision ambiguë ne doit pas imposer une classe.
    elif review_status == ReviewStatus.AMBIGUOUS:
        if category != NegativeCategory.UNKNOWN:
            raise ValueError(
                "Ambiguous annotation must be unknown"
            )


# =========================================================
# 3. Contrat immuable d'une annotation humaine
# =========================================================

@dataclass(frozen=True)
class HumanAnnotation:
    """Représenter une décision humaine traçable."""

    annotation_id: str
    candidate_id: str

    annotator_id: str
    annotated_at_utc: str

    category: NegativeCategory
    review_status: ReviewStatus

    notes: str

    prediction_source: str

    image_sha256: str
    mining_report_sha256: str

    previous_annotation_id: str | None = None

    annotation_version: str = ANNOTATION_VERSION

    def __post_init__(self) -> None:
        """Contrôler la validité de toutes les informations."""

        # Vérifier les identifiants.
        validate_annotation_id(self.annotation_id)
        validate_candidate_id(self.candidate_id)

        # Vérifier l'identité déclarée de l'annotateur.
        validate_text(self.annotator_id, "annotator_id")

        # Vérifier l'horodatage de la décision.
        validate_utc_timestamp(self.annotated_at_utc)

        # Vérifier la cohérence de la décision.
        validate_annotation_decision(
            category=self.category,
            review_status=self.review_status,
        )

        # Exiger une justification pour chaque décision.
        validate_text(self.notes, "notes")

        # Vérifier la provenance déclarée des prédictions.
        if (
            not isinstance(self.prediction_source, str)
            or self.prediction_source
            not in ALLOWED_PREDICTION_SOURCES
        ):
            raise ValueError("Invalid prediction source")

        # Vérifier le format des empreintes.
        validate_sha256(
            self.image_sha256,
            "image_sha256",
        )

        validate_sha256(
            self.mining_report_sha256,
            "mining_report_sha256",
        )

        # Vérifier la référence à une décision précédente.
        if self.previous_annotation_id is not None:

            validate_annotation_id(
                self.previous_annotation_id
            )

            # Interdire une référence vers soi-même.
            if self.previous_annotation_id == self.annotation_id:
                raise ValueError(
                    "Annotation cannot reference itself"
                )

        # Refuser les versions non prises en charge.
        if self.annotation_version != ANNOTATION_VERSION:
            raise ValueError(
                "Unsupported annotation version"
            )

    @property
    def is_verified(self) -> bool:
        """Indiquer si la décision humaine est vérifiée."""

        return self.review_status == ReviewStatus.VERIFIED

    @property
    def is_hard_negative(self) -> bool:
        """Identifier une fausse détection vérifiée."""

        return (
            self.is_verified
            and self.category not in {
                NegativeCategory.SMOKE,
                NegativeCategory.UNKNOWN,
            }
        )

    @property
    def is_real_prediction(self) -> bool:
        """Identifier une prédiction déclarée comme issue de M2."""

        return self.prediction_source == "m2"


# =========================================================
# 4. Validation du candidat avant annotation
# =========================================================

def validate_candidate_for_annotation(
    candidate: HardNegativeCandidate,
) -> None:
    """Protéger le workflow contre les candidats invalides."""

    if not isinstance(candidate, HardNegativeCandidate):
        raise ValueError("Invalid candidate type")

    # Interdire toute annotation TEST dans ce workflow.
    if candidate.split == DatasetSplit.TEST:
        raise ValueError(
            "Test candidates cannot be annotated"
        )

    # Vérifier le protocole temporel commun.
    if expected_split(candidate.sequence_id) != candidate.split.value:
        raise ValueError(
            "Candidate temporal split mismatch"
        )

    # Le workflow doit partir d'un candidat brut.
    # Les révisions sont enregistrées séparément.
    if candidate.review_status != ReviewStatus.PENDING:
        raise ValueError(
            "Annotation requires a raw pending candidate"
        )

    if candidate.category != NegativeCategory.UNKNOWN:
        raise ValueError(
            "Raw candidate category must be unknown"
        )

    if candidate.annotation_source is not None:
        raise ValueError(
            "Unexpected candidate annotation source"
        )


# =========================================================
# 5. Création d'une annotation humaine
# =========================================================

def create_human_annotation(
    candidate: HardNegativeCandidate,
    annotator_id: str,
    category: NegativeCategory,
    review_status: ReviewStatus,
    notes: str,
    prediction_source: str,
    image_sha256: str,
    mining_report_sha256: str,
    previous_annotation: HumanAnnotation | None = None,
) -> HumanAnnotation:
    """Créer une nouvelle décision sans modifier le candidat."""

    validate_candidate_for_annotation(candidate)

    # Réutiliser l'identifiant stable du pipeline de mining.
    candidate_id = generate_candidate_id(candidate)

    previous_annotation_id = None

    # Générer un horodatage UTC explicite.
    annotated_at_utc = datetime.now(
        timezone.utc
    ).isoformat()

    # Vérifier la cohérence d'une éventuelle révision.
    if previous_annotation is not None:

        if not isinstance(previous_annotation, HumanAnnotation):
            raise ValueError(
                "Invalid previous annotation"
            )

        if previous_annotation.candidate_id != candidate_id:
            raise ValueError(
                "Previous annotation candidate mismatch"
            )

        if previous_annotation.prediction_source != prediction_source:
            raise ValueError(
                "Previous annotation prediction source mismatch"
            )

        if previous_annotation.image_sha256 != image_sha256:
            raise ValueError(
                "Previous annotation image mismatch"
            )

        if (
            previous_annotation.mining_report_sha256
            != mining_report_sha256
        ):
            raise ValueError(
                "Previous annotation mining report mismatch"
            )

        # Vérifier l'ordre chronologique des décisions.
        previous_timestamp = validate_utc_timestamp(
            previous_annotation.annotated_at_utc
        )

        current_timestamp = validate_utc_timestamp(
            annotated_at_utc
        )

        if current_timestamp <= previous_timestamp:
            raise ValueError(
                "Annotation revision must be newer"
            )

        previous_annotation_id = (
            previous_annotation.annotation_id
        )

    # Créer une décision indépendante et immuable.
    return HumanAnnotation(
        annotation_id=f"ann_{uuid.uuid4().hex}",
        candidate_id=candidate_id,
        annotator_id=annotator_id,
        annotated_at_utc=annotated_at_utc,
        category=category,
        review_status=review_status,
        notes=notes,
        prediction_source=prediction_source,
        image_sha256=image_sha256,
        mining_report_sha256=mining_report_sha256,
        previous_annotation_id=previous_annotation_id,
    )


# =========================================================
# 6. Association d'une annotation à son candidat
# =========================================================

def validate_annotation_binding(
    candidate: HardNegativeCandidate,
    annotation: HumanAnnotation,
) -> None:
    """Vérifier que la décision concerne le bon candidat."""

    validate_candidate_for_annotation(candidate)

    if not isinstance(annotation, HumanAnnotation):
        raise ValueError("Invalid annotation type")

    # Recalculer l'identité au lieu de faire confiance
    # uniquement à l'identifiant fourni.
    expected_id = generate_candidate_id(candidate)

    if annotation.candidate_id != expected_id:
        raise ValueError(
            "Annotation candidate ID mismatch"
        )


def apply_human_annotation(
    candidate: HardNegativeCandidate,
    annotation: HumanAnnotation,
) -> HardNegativeCandidate:
    """Créer une copie annotée d'un candidat M2 réel."""

    validate_annotation_binding(
        candidate=candidate,
        annotation=annotation,
    )

    # Le contrat historique ne contient pas prediction_source.
    # Bloquer les données synthétiques avant leur conversion
    # afin d'éviter une éligibilité accidentelle au training.
    if not annotation.is_real_prediction:
        raise ValueError(
            "Synthetic annotations cannot be applied "
            "to real dataset candidates"
        )

    # Conserver une référence explicite à la décision humaine.
    annotation_source = (
        f"human:{annotation.annotation_id}"
    )

    # replace crée un nouvel objet sans modifier l'original.
    annotated_candidate = replace(
        candidate,
        category=annotation.category,
        review_status=annotation.review_status,
        annotation_source=annotation_source,
    )

    # L'identité de la détection doit rester inchangée.
    if generate_candidate_id(annotated_candidate) != annotation.candidate_id:
        raise RuntimeError(
            "Candidate identity changed after annotation"
        )

    return annotated_candidate


# =========================================================
# 7. Règles d'éligibilité scientifique
# =========================================================

def is_eligible_for_training(
    candidate: HardNegativeCandidate,
    annotation: HumanAnnotation,
) -> bool:
    """Vérifier l'éligibilité logique à l'entraînement."""

    validate_annotation_binding(
        candidate=candidate,
        annotation=annotation,
    )

    return (
        candidate.split == DatasetSplit.TRAIN
        and annotation.is_verified
        and annotation.is_real_prediction
        and annotation.category != NegativeCategory.UNKNOWN
    )


def is_eligible_for_validation(
    candidate: HardNegativeCandidate,
    annotation: HumanAnnotation,
) -> bool:
    """Vérifier l'éligibilité logique à la validation."""

    validate_annotation_binding(
        candidate=candidate,
        annotation=annotation,
    )

    return (
        candidate.split == DatasetSplit.VAL
        and annotation.is_verified
        and annotation.is_real_prediction
        and annotation.category != NegativeCategory.UNKNOWN
    )
