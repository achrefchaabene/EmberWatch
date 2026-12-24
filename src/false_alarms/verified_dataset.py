
"""Construire le dataset M4 a partir des annotations humaines verifiees."""

from __future__ import annotations

import csv
import hashlib
import json

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src.false_alarms.contract import (
    DatasetSplit,
    NegativeCategory,
    ReviewStatus,
)

from src.false_alarms.annotation_contract import (
    HumanAnnotation,
    validate_sha256,
    validate_text,
)

from src.false_alarms.candidate_loader import (
    LoadedCandidate,
    LoadedMiningRun,
)

from src.false_alarms.annotation_session import (
    AnnotationSession,
)

from src.false_alarms.roi_extractor import (
    DEFAULT_IMAGE_ROOT,
    DEFAULT_CONTEXT_RATIO,
    extract_candidate_roi,
)


# =====================================================
# 1. Configuration du dataset verifie
# =====================================================

VERIFIED_DATASET_VERSION = "1.0"

DEFAULT_VERIFIED_DATASET_DIR = Path(
    "data/processed/false_alarms/verified_dataset"
)

# Seules les partitions TRAIN et VAL sont autorisees.
ALLOWED_EXPORT_SPLITS = frozenset({
    DatasetSplit.TRAIN,
    DatasetSplit.VAL,
})

# Classes binaires du futur filtre intelligent M4.
SMOKE_LABEL = 1
HARD_NEGATIVE_LABEL = 0

# Seules les categories negatives connues sont admissibles.
HARD_NEGATIVE_CATEGORIES = frozenset({
    NegativeCategory.CLOUD,
    NegativeCategory.FOG,
    NegativeCategory.DUST,
    NegativeCategory.STEAM,
    NegativeCategory.GLARE,
    NegativeCategory.HAZE,
    NegativeCategory.OTHER_NEGATIVE,
})


# =====================================================
# 2. Colonnes du manifeste d'export
# =====================================================

VERIFIED_MANIFEST_COLUMNS = (
    "dataset_version",
    "candidate_id",
    "annotation_id",
    "session_id",
    "annotator_id",
    "annotated_at_utc",
    "sequence_id",
    "source_image_path",
    "image_sha256",
    "roi_path",
    "roi_sha256",
    "context_path",
    "context_sha256",
    "split",
    "category",
    "binary_label",
    "review_status",
    "prediction_source",
    "model_version",
    "confidence",
    "relative_seconds",
    "x1",
    "y1",
    "x2",
    "y2",
    "context_ratio",
    "mining_report_sha256",
    "manifest_sha256",
    "predictions_sha256",
)


# =====================================================
# 3. Contrat d'un exemple verifie
# =====================================================

@dataclass(frozen=True)
class VerifiedDatasetExample:
    """Associer un candidat M2 a sa decision humaine."""

    candidate: LoadedCandidate
    annotation: HumanAnnotation
    session_id: str
    context_ratio: float

    @property
    def split(self) -> DatasetSplit:
        """Retourner la partition originale du candidat."""

        return self.candidate.candidate.split

    @property
    def category(self) -> NegativeCategory:
        """Retourner la categorie validee par l'humain."""

        return self.annotation.category

    @property
    def binary_label(self) -> int:
        """Convertir la categorie en classe binaire M4."""

        if self.category == NegativeCategory.SMOKE:
            return SMOKE_LABEL

        if self.category in HARD_NEGATIVE_CATEGORIES:
            return HARD_NEGATIVE_LABEL

        raise ValueError(
            "Unsupported category for verified dataset."
        )

    @property
    def class_directory(self) -> str:
        """Determiner le repertoire de la classe."""

        if self.binary_label == SMOKE_LABEL:
            return "smoke"

        return "hard_negatives"

# =====================================================
# 4. Validation des exemples avant export
# =====================================================

def validate_verified_example(
    example: VerifiedDatasetExample,
) -> None:
    """Verifier l'admissibilite et la provenance d'un exemple."""

    # Verifier les types des objets.
    if not isinstance(example, VerifiedDatasetExample):
        raise TypeError(
            "Expected a VerifiedDatasetExample."
        )

    if not isinstance(example.candidate, LoadedCandidate):
        raise TypeError(
            "Expected a LoadedCandidate."
        )

    if not isinstance(example.annotation, HumanAnnotation):
        raise TypeError(
            "Expected a HumanAnnotation."
        )

    # Importer les validateurs existants pour eviter
    # de dupliquer les regles metier.
    from src.false_alarms.roi_extractor import (
        validate_loaded_candidate,
        validate_context_ratio,
    )

    from src.false_alarms.annotation_contract import (
        validate_annotation_binding,
    )

    loaded = example.candidate
    candidate = loaded.candidate
    annotation = example.annotation

    # Revalider les contrats existants.
    validate_loaded_candidate(loaded)
    annotation.__post_init__()

    validate_context_ratio(example.context_ratio)

    validate_text(
        example.session_id,
        "session_id",
    )

    # Verifier le format de l'identifiant de session.
    if (
        len(example.session_id) != 37
        or not example.session_id.startswith("sess_")
        or any(
            char not in "0123456789abcdef"
            for char in example.session_id[5:]
        )
    ):
        raise ValueError(
            "Invalid annotation session identifier."
        )

    # Interdire toute utilisation de la partition TEST.
    if example.split not in ALLOWED_EXPORT_SPLITS:
        raise ValueError(
            "Only TRAIN and VAL examples can be exported."
        )

    # Exclure les predictions synthetiques.
    if (
        loaded.prediction_source != "m2"
        or annotation.prediction_source != "m2"
    ):
        raise ValueError(
            "Synthetic predictions cannot be exported."
        )

    # Accepter uniquement les decisions humaines verifiees.
    if annotation.review_status != ReviewStatus.VERIFIED:
        raise ValueError(
            "Only VERIFIED annotations can be exported."
        )

    # Refuser les categories inconnues.
    if (
        annotation.category != NegativeCategory.SMOKE
        and annotation.category not in HARD_NEGATIVE_CATEGORIES
    ):
        raise ValueError(
            "Unsupported annotation category."
        )

    # Verifier que l'annotation appartient au candidat.
    if annotation.candidate_id != loaded.candidate_id:
        raise ValueError(
            "Annotation candidate identifier mismatch."
        )

    # Verifier le lien avec le candidat original.
    validate_annotation_binding(
        candidate,
        annotation,
    )

    # Verifier la provenance du run de mining.
    if (
        annotation.mining_report_sha256
        != loaded.mining_report_sha256
    ):
        raise ValueError(
            "Mining report provenance mismatch."
        )

    # Verifier les empreintes cryptographiques.
    validate_sha256(
        annotation.image_sha256,
        "image_sha256",
    )

    validate_sha256(
        loaded.mining_report_sha256,
        "mining_report_sha256",
    )

    validate_sha256(
        loaded.manifest_sha256,
        "manifest_sha256",
    )

    validate_sha256(
        loaded.predictions_sha256,
        "predictions_sha256",
    )


# =====================================================
# 5. Verification de l'integrite de la ROI
# =====================================================



def validate_export_conversion_binding(
    mining_run: LoadedMiningRun,
    bound_run=None,
) -> None:
    """
    Exiger la provenance pour tout export M2 reel.

    Les sessions synthetiques restent exclues
    du dataset d'entrainement.
    """

    from src.false_alarms.provenance_binding import (
        BoundMiningRun,
    )

    if not isinstance(mining_run, LoadedMiningRun):
        raise TypeError("Expected a LoadedMiningRun")

    if mining_run.prediction_source == "synthetic":

        if bound_run is not None:
            raise ValueError(
                "Synthetic export cannot bind M2 conversion"
            )

        return

    if mining_run.prediction_source != "m2":
        raise ValueError(
            "Unsupported export prediction source"
        )

    if not isinstance(bound_run, BoundMiningRun):
        raise ValueError(
            "Verified M2 export requires a bound mining run"
        )

    if bound_run.mining_run != mining_run:
        raise ValueError(
            "Export mining provenance mismatch"
        )


def validate_example_conversion_binding(
    example: VerifiedDatasetExample,
    bound_run,
):
    """
    Comparer un exemple a la reference de conversion.

    Cette verification ne remplace pas la lecture
    de l'historique SQLite par le pipeline complet.
    """

    from src.false_alarms.provenance_binding import (
        BoundMiningRun,
        require_bound_candidate,
    )

    validate_verified_example(example)

    if not isinstance(bound_run, BoundMiningRun):
        raise ValueError(
            "Verified example requires conversion provenance"
        )

    binding = require_bound_candidate(
        bound_run,
        example.candidate,
    )

    if (
        example.annotation.image_sha256
        != binding.image_sha256
    ):
        raise ValueError(
            "Verified example conversion image SHA256 mismatch"
        )

    return binding


def extract_verified_example_roi(
    example: VerifiedDatasetExample,
    image_root: str | Path = DEFAULT_IMAGE_ROOT,
    *,
    bound_run=None,
):
    """Extraire une ROI liee a l'image examinee par l'humain."""

    # Valider l'exemple avant tout acces aux images.
    binding = validate_example_conversion_binding(
        example,
        bound_run,
    )

    # Verifier que l'image originale correspond toujours
    # a celle utilisee pendant l'annotation humaine.
    roi = extract_candidate_roi(
        loaded=example.candidate,
        image_root=image_root,
        context_ratio=example.context_ratio,
        # Utiliser la reference originale de conversion.
        expected_image_sha256=binding.image_sha256,
    )

    # Verifier l'identite du candidat extrait.
    if roi.candidate_id != example.candidate.candidate_id:
        raise ValueError(
            "Extracted ROI candidate mismatch."
        )

    # Refuser toute modification de l'image originale.
    if roi.image_sha256 != example.annotation.image_sha256:
        raise ValueError(
            "Source image integrity mismatch."
        )

    # Verifier la partition et la provenance.
    if roi.split != example.split:
        raise ValueError(
            "Extracted ROI split mismatch."
        )

    if roi.prediction_source != "m2":
        raise ValueError(
            "Invalid extracted ROI prediction source."
        )

    # Verifier les empreintes du run original.
    for field_name in (
        "mining_report_sha256",
        "manifest_sha256",
        "predictions_sha256",
    ):
        if (
            getattr(roi, field_name)
            != getattr(example.candidate, field_name)
        ):
            raise ValueError(
                f"Extracted ROI provenance mismatch: "
                f"{field_name}"
            )

    return roi

# =====================================================
# 6. Selection des annotations persistantes
# =====================================================

def collect_verified_examples(
    mining_run: LoadedMiningRun,
    session_id: str,
    database_path: str | Path,
    image_root: str | Path = DEFAULT_IMAGE_ROOT,
    *,
    bound_run=None,
) -> tuple[VerifiedDatasetExample, ...]:
    """Collecter les dernieres annotations admissibles."""

    # Importer les fonctions de lecture du stockage.
    from src.false_alarms.annotation_store import (
        load_stored_session,
    )

    # Verifier le type du run de mining.
    if not isinstance(mining_run, LoadedMiningRun):
        raise TypeError(
            "Expected a LoadedMiningRun."
        )

    # Verifier le run avant toute lecture de session.
    validate_export_conversion_binding(
        mining_run,
        bound_run,
    )

    # Charger les metadonnees persistantes.
    stored_session = load_stored_session(
        session_id=session_id,
        database_path=database_path,
    )

    # Restaurer la session avec validation de l'historique,
    # de la provenance et des images originales.
    session = AnnotationSession.restore_from_store(
        session_id=session_id,
        mining_run=mining_run,
        database_path=database_path,
        image_root=image_root,
        bound_run=bound_run,
    )

    # Exclure integralement les sessions synthetiques.
    if session.is_synthetic:
        return ()

    # Verifier la provenance du run.
    if mining_run.prediction_source != "m2":
        raise ValueError(
            "Verified dataset requires M2 predictions."
        )

    # Verifier la partition de la session.
    if session.split not in ALLOWED_EXPORT_SPLITS:
        raise ValueError(
            "Unsupported session partition."
        )

    # Recuperer les candidats de la partition originale.
    if session.split == DatasetSplit.TRAIN:
        candidates = mining_run.train_candidates
    else:
        candidates = mining_run.val_candidates

    # Construire un index pour retrouver les candidats.
    candidates_by_id = {
        candidate.candidate_id: candidate
        for candidate in candidates
    }

    examples = []

    # Utiliser uniquement la derniere revision
    # disponible pour chaque candidat.
    for annotation in session.latest_annotations:

        # Exclure les annotations non verifiees.
        if annotation.review_status != ReviewStatus.VERIFIED:
            continue

        # Exclure les categories inconnues.
        if annotation.category == NegativeCategory.UNKNOWN:
            continue

        # Retrouver le candidat original.
        loaded_candidate = candidates_by_id.get(
            annotation.candidate_id
        )

        if loaded_candidate is None:
            raise ValueError(
                "Annotation references an unknown candidate."
            )

        # Construire un exemple avec sa provenance.
        example = VerifiedDatasetExample(
            candidate=loaded_candidate,
            annotation=annotation,
            session_id=stored_session.session_id,
            context_ratio=stored_session.context_ratio,
        )

        # Revalider toutes les contraintes avant export.
        validate_example_conversion_binding(
            example,
            bound_run,
        )

        examples.append(example)

    # Garantir un ordre deterministe et reproductible.
    examples.sort(
        key=lambda example: example.candidate.candidate_id
    )

    return tuple(examples)

# =====================================================
# 7. Export physique des images verifiees
# =====================================================

def compute_content_sha256(content: bytes) -> str:
    """Calculer l'empreinte SHA-256 d'un contenu binaire."""

    if not isinstance(content, bytes):
        raise TypeError(
            "Expected binary content."
        )

    if not content:
        raise ValueError(
            "Cannot hash empty content."
        )

    return hashlib.sha256(content).hexdigest()


def export_verified_example(
    example: VerifiedDatasetExample,
    output_dir: str | Path,
    image_root: str | Path = DEFAULT_IMAGE_ROOT,
    *,
    bound_run=None,
) -> dict:
    """Exporter la ROI, son contexte et leurs metadonnees."""

    # Verifier l'admissibilite et l'integrite de l'exemple.
    validate_verified_example(example)

    roi = extract_verified_example_roi(
        example=example,
        image_root=image_root,
        bound_run=bound_run,
    )

    output_dir = Path(output_dir)

    # Recuperer les metadonnees originales.
    loaded = example.candidate
    candidate = loaded.candidate
    annotation = example.annotation

    candidate_id = loaded.candidate_id

    # Construire des chemins deterministes par partition
    # et par classe binaire.
    relative_directory = (
        Path(example.split.value)
        / example.class_directory
    )

    roi_relative_path = (
        relative_directory
        / f"{candidate_id}_roi.png"
    )

    context_relative_path = (
        relative_directory
        / f"{candidate_id}_context.png"
    )

    roi_path = output_dir / roi_relative_path

    context_path = output_dir / context_relative_path

    # Calculer les empreintes des images exportees.
    roi_sha256 = compute_content_sha256(
        roi.roi_png
    )

    context_sha256 = compute_content_sha256(
        roi.context_png
    )

    # Refuser tout ecrasement d'un export existant.
    if (
        roi_path.exists()
        or roi_path.is_symlink()
        or context_path.exists()
        or context_path.is_symlink()
    ):
        raise FileExistsError(
            f"Export already exists for {candidate_id}."
        )

    # Creer le repertoire de destination.
    roi_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    created_paths = []

    try:

        # Le mode xb interdit l'ecrasement des fichiers.
        with roi_path.open("xb") as file:
            created_paths.append(roi_path)
            file.write(roi.roi_png)

        with context_path.open("xb") as file:
            created_paths.append(context_path)
            file.write(roi.context_png)

        # Verifier l'integrite des fichiers apres ecriture.
        if (
            compute_content_sha256(roi_path.read_bytes())
            != roi_sha256
        ):
            raise RuntimeError(
                "Exported ROI integrity mismatch."
            )

        if (
            compute_content_sha256(context_path.read_bytes())
            != context_sha256
        ):
            raise RuntimeError(
                "Exported context integrity mismatch."
            )

        # Recuperer les coordonnees originales.
        x1, y1, x2, y2 = roi.original_box

        # Construire la ligne du futur manifeste CSV.
        row = {
            "dataset_version": VERIFIED_DATASET_VERSION,
            "candidate_id": candidate_id,
            "annotation_id": annotation.annotation_id,
            "session_id": example.session_id,
            "annotator_id": annotation.annotator_id,
            "annotated_at_utc": annotation.annotated_at_utc,
            "sequence_id": candidate.sequence_id,
            "source_image_path": candidate.image_path,
            "image_sha256": annotation.image_sha256,
            "roi_path": roi_relative_path.as_posix(),
            "roi_sha256": roi_sha256,
            "context_path": context_relative_path.as_posix(),
            "context_sha256": context_sha256,
            "split": example.split.value,
            "category": example.category.value,
            "binary_label": example.binary_label,
            "review_status": annotation.review_status.value,
            "prediction_source": loaded.prediction_source,
            "model_version": candidate.model_version,
            "confidence": candidate.confidence,
            "relative_seconds": candidate.relative_seconds,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "context_ratio": example.context_ratio,
            "mining_report_sha256": (
                loaded.mining_report_sha256
            ),
            "manifest_sha256": loaded.manifest_sha256,
            "predictions_sha256": loaded.predictions_sha256,
        }

        # Verifier la conformite avec le contrat du manifeste.
        if tuple(row.keys()) != VERIFIED_MANIFEST_COLUMNS:
            raise RuntimeError(
                "Verified manifest columns mismatch."
            )

        return row

    except BaseException:

        # Supprimer uniquement les fichiers crees
        # pendant cette tentative d'export.
        for path in reversed(created_paths):
            path.unlink(missing_ok=True)

        raise

# =====================================================
# 8. Generation des manifestes TRAIN et VAL
# =====================================================

def write_verified_manifest(
    rows: list[dict],
    split: DatasetSplit,
    output_dir: str | Path,
) -> Path:
    """Generer le manifeste CSV d'une partition verifiee."""

    # Verifier la partition demandee.
    if not isinstance(split, DatasetSplit):
        raise TypeError(
            "Expected a DatasetSplit."
        )

    if split not in ALLOWED_EXPORT_SPLITS:
        raise ValueError(
            "Only TRAIN and VAL manifests are allowed."
        )

    # Verifier le type des lignes.
    if not isinstance(rows, list):
        raise TypeError(
            "Manifest rows must be provided as a list."
        )

    seen_candidate_ids = set()
    seen_annotation_ids = set()
    seen_image_paths = set()

    # Valider toutes les lignes avant toute ecriture.
    for row in rows:

        if not isinstance(row, dict):
            raise TypeError(
                "Each manifest row must be a dictionary."
            )

        # Verifier la conformite des colonnes.
        if set(row.keys()) != set(VERIFIED_MANIFEST_COLUMNS):
            raise ValueError(
                "Invalid verified manifest columns."
            )

        # Interdire le melange des partitions.
        if row["split"] != split.value:
            raise ValueError(
                "Manifest split mismatch."
            )

        # Exclure les predictions synthetiques.
        if row["prediction_source"] != "m2":
            raise ValueError(
                "Only M2 predictions are allowed."
            )

        # Exclure les annotations non verifiees.
        if row["review_status"] != ReviewStatus.VERIFIED.value:
            raise ValueError(
                "Only VERIFIED annotations are allowed."
            )

        # Verifier la coherence de la classe binaire.
        category = NegativeCategory(row["category"])

        if category == NegativeCategory.SMOKE:
            expected_label = SMOKE_LABEL

        elif category in HARD_NEGATIVE_CATEGORIES:
            expected_label = HARD_NEGATIVE_LABEL

        else:
            raise ValueError(
                "Unsupported manifest category."
            )

        if (
            type(row["binary_label"]) is not int
            or row["binary_label"] != expected_label
        ):
            raise ValueError(
                "Category and binary label mismatch."
            )

        # Refuser les candidats dupliques.
        candidate_id = row["candidate_id"]

        validate_text(candidate_id, "candidate_id")

        if candidate_id in seen_candidate_ids:
            raise ValueError(
                f"Duplicate candidate: {candidate_id}"
            )

        seen_candidate_ids.add(candidate_id)

        # Refuser les annotations dupliquees.
        annotation_id = row["annotation_id"]

        validate_text(annotation_id, "annotation_id")

        if annotation_id in seen_annotation_ids:
            raise ValueError(
                f"Duplicate annotation: {annotation_id}"
            )

        seen_annotation_ids.add(annotation_id)

        # Refuser la reutilisation des fichiers exportes.
        for field_name in ("roi_path", "context_path"):

            image_path = row[field_name]

            validate_text(image_path, field_name)

            if image_path in seen_image_paths:
                raise ValueError(
                    f"Duplicate exported path: {image_path}"
                )

            seen_image_paths.add(image_path)

        # Verifier les empreintes de tracabilite.
        for field_name in (
            "image_sha256",
            "roi_sha256",
            "context_sha256",
            "mining_report_sha256",
            "manifest_sha256",
            "predictions_sha256",
        ):
            validate_sha256(
                row[field_name],
                field_name,
            )

    # Garantir un ordre deterministe des exemples.
    ordered_rows = sorted(
        rows,
        key=lambda row: row["candidate_id"],
    )

    output_dir = Path(output_dir)

    manifest_path = (
        output_dir
        / f"{split.value}_manifest.csv"
    )

    # Refuser l'ecrasement d'un manifeste existant.
    if (
        manifest_path.exists()
        or manifest_path.is_symlink()
    ):
        raise FileExistsError(
            f"Manifest already exists: {manifest_path}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    created = False

    try:

        # Utiliser UTF-8 et un format CSV reproductible.
        with manifest_path.open(
            "x",
            encoding="utf-8",
            newline="",
        ) as file:

            created = True

            writer = csv.DictWriter(
                file,
                fieldnames=VERIFIED_MANIFEST_COLUMNS,
                extrasaction="raise",
                lineterminator="\n",
            )

            # Conserver les colonnes meme si la partition
            # ne contient aucun exemple admissible.
            writer.writeheader()

            writer.writerows(ordered_rows)

        # Relire le manifeste pour verifier son contenu.
        with manifest_path.open(
            "r",
            encoding="utf-8",
            newline="",
        ) as file:

            reader = csv.DictReader(file)

            if (
                tuple(reader.fieldnames or ())
                != VERIFIED_MANIFEST_COLUMNS
            ):
                raise RuntimeError(
                    "Written manifest header mismatch."
                )

            # Comparer chaque ligne avec les donnees sources.
            actual_count = 0

            for actual_row in reader:

                if actual_count >= len(ordered_rows):
                    raise RuntimeError(
                        "Unexpected additional manifest row."
                    )

                expected_row = {
                    key: str(value)
                    for key, value in
                    ordered_rows[actual_count].items()
                }

                if actual_row != expected_row:
                    raise RuntimeError(
                        "Written manifest content mismatch."
                    )

                actual_count += 1

            if actual_count != len(ordered_rows):
                raise RuntimeError(
                    "Written manifest row count mismatch."
                )

        return manifest_path

    except BaseException:

        # Supprimer uniquement le fichier cree
        # pendant cette tentative.
        if created:
            manifest_path.unlink(missing_ok=True)

        raise

# =====================================================
# 9. Controle du data leakage entre TRAIN et VAL
# =====================================================

def validate_cross_split_integrity(
    train_rows: list[dict],
    val_rows: list[dict],
) -> dict:
    """Verifier l'absence de chevauchements entre partitions."""

    # Verifier les partitions declarees.
    for rows, expected_split in (
        (train_rows, DatasetSplit.TRAIN),
        (val_rows, DatasetSplit.VAL),
    ):
        for row in rows:

            if row["split"] != expected_split.value:
                raise ValueError(
                    "Unexpected dataset partition."
                )

    # Identifiants et empreintes a comparer.
    fields = (
        "candidate_id",
        "annotation_id",
        "sequence_id",
        "source_image_path",
        "image_sha256",
    )

    overlap_counts = {}

    for field_name in fields:

        # Construire les ensembles propres a chaque partition.
        train_values = {
            row[field_name]
            for row in train_rows
        }

        val_values = {
            row[field_name]
            for row in val_rows
        }

        # Identifier les valeurs communes.
        overlap = train_values.intersection(val_values)

        overlap_counts[field_name] = len(overlap)

        if overlap:
            raise ValueError(
                f"Cross-split leakage detected: "
                f"{field_name} ({len(overlap)} overlaps)."
            )

    # Comparer egalement les contenus ROI et Context.
    # Une ROI TRAIN peut etre identique a un Context VAL.
    train_crop_hashes = {
        row[field_name]
        for row in train_rows
        for field_name in (
            "roi_sha256",
            "context_sha256",
        )
    }

    val_crop_hashes = {
        row[field_name]
        for row in val_rows
        for field_name in (
            "roi_sha256",
            "context_sha256",
        )
    }

    crop_overlap = train_crop_hashes.intersection(
        val_crop_hashes
    )

    overlap_counts["exported_crop_sha256"] = len(
        crop_overlap
    )

    if crop_overlap:
        raise ValueError(
            "Identical exported crops detected "
            "across TRAIN and VAL."
        )

    return {
        "status": "PASS",
        "overlap_counts": overlap_counts,
        "scope": "exact_identifiers_and_content_hashes",
        "near_duplicate_detection": "not_performed",
        "multi_day_event_audit": "not_performed",
    }


# =====================================================
# 10. Statistiques par partition
# =====================================================

def summarize_verified_partition(
    rows: list[dict],
) -> dict:
    """Calculer les statistiques utiles a la Data Science."""

    # Distribution des categories humaines.
    category_counts = Counter(
        row["category"]
        for row in rows
    )

    # Distribution des classes binaires.
    label_counts = Counter(
        row["binary_label"]
        for row in rows
    )

    total_examples = len(rows)

    smoke_count = label_counts.get(
        SMOKE_LABEL,
        0,
    )

    negative_count = label_counts.get(
        HARD_NEGATIVE_LABEL,
        0,
    )

    # Eviter une division par zero.
    smoke_percentage = (
        round(100 * smoke_count / total_examples, 4)
        if total_examples
        else 0.0
    )

    negative_percentage = (
        round(100 * negative_count / total_examples, 4)
        if total_examples
        else 0.0
    )

    return {
        "total_examples": total_examples,
        "smoke_examples": smoke_count,
        "hard_negative_examples": negative_count,
        "smoke_percentage": smoke_percentage,
        "hard_negative_percentage": negative_percentage,
        "category_counts": {
            category.value: category_counts.get(
                category.value,
                0,
            )
            for category in NegativeCategory
            if category != NegativeCategory.UNKNOWN
        },
        "unique_sequences": len({
            row["sequence_id"]
            for row in rows
        }),
        "unique_source_images": len({
            row["source_image_path"]
            for row in rows
        }),
        "unique_image_hashes": len({
            row["image_sha256"]
            for row in rows
        }),
        "unique_annotators": len({
            row["annotator_id"]
            for row in rows
        }),
        "annotation_sessions": sorted({
            row["session_id"]
            for row in rows
        }),
        "model_versions": sorted({
            row["model_version"]
            for row in rows
        }),
        "both_binary_classes_present": (
            smoke_count > 0
            and negative_count > 0
        ),
    }


# =====================================================
# 11. Construction du rapport global
# =====================================================

def build_verified_dataset_report(
    train_rows: list[dict],
    val_rows: list[dict],
    output_dir: str | Path,
) -> dict:
    """Construire le rapport de qualite et de tracabilite."""

    # Verifier la separation des partitions.
    leakage_report = validate_cross_split_integrity(
        train_rows=train_rows,
        val_rows=val_rows,
    )

    # Calculer les statistiques des deux partitions.
    train_summary = summarize_verified_partition(
        train_rows
    )

    val_summary = summarize_verified_partition(
        val_rows
    )

    all_rows = train_rows + val_rows

    output_dir = Path(output_dir)

    manifest_hashes = {}

    # Calculer les empreintes des manifestes generes.
    for split in (
        DatasetSplit.TRAIN,
        DatasetSplit.VAL,
    ):

        manifest_name = (
            f"{split.value}_manifest.csv"
        )

        manifest_path = (
            output_dir / manifest_name
        )

        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Missing manifest: {manifest_path}"
            )

        manifest_hashes[manifest_name] = (
            compute_content_sha256(
                manifest_path.read_bytes()
            )
        )

    # Verifier la presence minimale des deux classes.
    # Cette condition ne garantit pas une taille suffisante
    # ni une representativite scientifique du dataset.
    minimum_binary_class_coverage = (
        train_summary["both_binary_classes_present"]
        and val_summary["both_binary_classes_present"]
    )

    return {
        "dataset_version": VERIFIED_DATASET_VERSION,
        "dataset_type": "human_verified_m2_candidates",
        "prediction_source_policy": "m2_only",
        "review_status_policy": "verified_only",
        "annotation_policy": "latest_revision_only",
        "allowed_splits": ["train", "val"],
        "test_partition_included": False,
        "synthetic_predictions_included": False,
        "binary_labels": {
            "hard_negative": HARD_NEGATIVE_LABEL,
            "smoke": SMOKE_LABEL,
        },
        "total_examples": len(all_rows),
        "total_exported_png_files": 2 * len(all_rows),
        "train": train_summary,
        "val": val_summary,
        "data_leakage_checks": leakage_report,
        "minimum_binary_class_coverage": (
            minimum_binary_class_coverage
        ),
        "scientific_readiness": "not_assessed",
        "manifest_hashes": manifest_hashes,
        "provenance": {
            "mining_report_sha256": sorted({
                row["mining_report_sha256"]
                for row in all_rows
            }),
            "manifest_sha256": sorted({
                row["manifest_sha256"]
                for row in all_rows
            }),
            "predictions_sha256": sorted({
                row["predictions_sha256"]
                for row in all_rows
            }),
        },
    }


# =====================================================
# 12. Ecriture du rapport JSON
# =====================================================

def write_verified_dataset_report(
    report: dict,
    output_dir: str | Path,
) -> Path:
    """Enregistrer et verifier le rapport du dataset."""

    if not isinstance(report, dict):
        raise TypeError(
            "Expected a dataset report dictionary."
        )

    output_dir = Path(output_dir)

    report_path = (
        output_dir / "dataset_report.json"
    )

    # Refuser l'ecrasement d'un rapport existant.
    if (
        report_path.exists()
        or report_path.is_symlink()
    ):
        raise FileExistsError(
            f"Report already exists: {report_path}"
        )

    # Serialiser avant toute creation de fichier.
    content = json.dumps(
        report,
        ensure_ascii=False,
        indent=4,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    created = False

    try:

        # Creer exclusivement un nouveau rapport.
        with report_path.open(
            "x",
            encoding="utf-8",
            newline="\n",
        ) as file:

            created = True
            file.write(content)

        # Verifier le contenu apres ecriture.
        with report_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            restored_report = json.load(file)

        if restored_report != report:
            raise RuntimeError(
                "Dataset report integrity mismatch."
            )

        return report_path

    except BaseException:

        # Annuler uniquement cette tentative d'ecriture.
        if created:
            report_path.unlink(missing_ok=True)

        raise

# =====================================================
# 13. Consolidation des sessions d'annotation
# =====================================================

def consolidate_verified_sessions(
    mining_run: LoadedMiningRun,
    session_ids: list[str],
    database_path: str | Path,
    image_root: str | Path = DEFAULT_IMAGE_ROOT,
    *,
    bound_run=None,
) -> tuple[VerifiedDatasetExample, ...]:
    """Consolider les exemples issus de plusieurs sessions."""

    # Verifier la provenance de toutes les sessions.
    validate_export_conversion_binding(
        mining_run,
        bound_run,
    )

    # Exiger une liste non vide de sessions.
    if not isinstance(session_ids, list):
        raise TypeError(
            "Session identifiers must be provided as a list."
        )

    if not session_ids:
        raise ValueError(
            "At least one annotation session is required."
        )

    for session_id in session_ids:
        validate_text(session_id, "session_id")

    # Refuser les identifiants de session dupliques.
    if len(session_ids) != len(set(session_ids)):
        raise ValueError(
            "Duplicate annotation session identifiers."
        )

    examples_by_id = {}

    # Parcourir les sessions dans un ordre deterministe.
    for session_id in sorted(session_ids):

        examples = collect_verified_examples(
            mining_run=mining_run,
            session_id=session_id,
            database_path=database_path,
            image_root=image_root,
            bound_run=bound_run,
        )

        for example in examples:

            candidate_id = example.candidate.candidate_id

            # Refuser les annotations multiples d'un meme
            # candidat entre plusieurs sessions.
            # Une adjudication humaine sera necessaire.
            if candidate_id in examples_by_id:
                raise ValueError(
                    "Multiple verified annotations across "
                    f"sessions for candidate: {candidate_id}"
                )

            examples_by_id[candidate_id] = example

    # Retourner les exemples dans un ordre reproductible.
    return tuple(
        examples_by_id[candidate_id]
        for candidate_id in sorted(examples_by_id)
    )


# =====================================================
# 14. Verification physique du dataset exporte
# =====================================================

def verify_exported_dataset_files(
    rows: list[dict],
    output_dir: str | Path,
) -> None:
    """Verifier les chemins et les empreintes des PNG."""

    output_dir = Path(output_dir).resolve()

    expected_files = set()

    for row in rows:

        candidate_id = row["candidate_id"]

        # Verifier le format de l'identifiant du candidat.
        if (
            len(candidate_id) != 67
            or not candidate_id.startswith("m4_")
            or any(
                char not in "0123456789abcdef"
                for char in candidate_id[3:]
            )
        ):
            raise ValueError(
                "Invalid exported candidate identifier."
            )

        class_directory = (
            "smoke"
            if row["binary_label"] == SMOKE_LABEL
            else "hard_negatives"
        )

        for image_type in ("roi", "context"):

            relative_path = Path(
                row[f"{image_type}_path"]
            )

            expected_relative_path = (
                Path(row["split"])
                / class_directory
                / f"{candidate_id}_{image_type}.png"
            )

            # Refuser les chemins absolus ou inattendus.
            if relative_path != expected_relative_path:
                raise ValueError(
                    "Unexpected exported image path."
                )

            image_path = output_dir / relative_path

            # Refuser les liens symboliques.
            if image_path.is_symlink():
                raise ValueError(
                    "Symbolic links are not allowed."
                )

            # Verifier que le fichier reste dans le dataset.
            resolved_path = image_path.resolve()

            if not resolved_path.is_relative_to(output_dir):
                raise ValueError(
                    "Exported image escapes dataset directory."
                )

            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Missing exported image: {image_path}"
                )

            # Verifier l'empreinte du fichier physique.
            actual_hash = compute_content_sha256(
                image_path.read_bytes()
            )

            expected_hash = row[
                f"{image_type}_sha256"
            ]

            if actual_hash != expected_hash:
                raise ValueError(
                    f"Exported image hash mismatch: "
                    f"{image_path}"
                )

            # Refuser les chemins physiques reutilises.
            if resolved_path in expected_files:
                raise ValueError(
                    "Duplicate physical export path."
                )

            expected_files.add(resolved_path)

    # Verifier qu'aucun PNG supplementaire n'est present.
    actual_files = {
        path.resolve()
        for path in output_dir.rglob("*.png")
        if path.is_file()
    }

    if actual_files != expected_files:
        raise ValueError(
            "Unexpected or missing exported PNG files."
        )


# =====================================================
# 15. Pipeline global d'export du dataset
# =====================================================

def export_verified_dataset(
    mining_run: LoadedMiningRun,
    session_ids: list[str],
    database_path: str | Path,
    output_dir: str | Path = DEFAULT_VERIFIED_DATASET_DIR,
    image_root: str | Path = DEFAULT_IMAGE_ROOT,
    *,
    bound_run=None,
) -> dict:
    """Construire et publier un dataset humain verifie."""

    import shutil
    import tempfile

    # Importer le controle des liens et points de reanalyse.
    from src.false_alarms.roi_extractor import (
        reject_link_or_reparse_point,
    )

    # Verifier le type du run.
    if not isinstance(mining_run, LoadedMiningRun):
        raise TypeError(
            "Expected a LoadedMiningRun."
        )

    # Refuser un export M2 sans provenance avant
    # toute creation de fichier ou de repertoire.
    validate_export_conversion_binding(
        mining_run,
        bound_run,
    )

    # Preparer le chemin sans suivre les liens symboliques.
    output_dir = Path(output_dir).absolute()

    # Interdire l'ecrasement d'un dataset existant.
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(
            f"Dataset already exists: {output_dir}"
        )

    # Controler les repertoires parents existants.
    for parent in reversed(output_dir.parents):

        if parent.exists() or parent.is_symlink():
            reject_link_or_reparse_point(parent)

            if not parent.is_dir():
                raise ValueError(
                    f"Invalid output parent: {parent}"
                )

    # Consolider les sessions avant toute ecriture.
    examples = consolidate_verified_sessions(
        mining_run=mining_run,
        session_ids=session_ids,
        database_path=database_path,
        image_root=image_root,
        bound_run=bound_run,
    )

    # Creer le repertoire parent si necessaire.
    output_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Utiliser un repertoire temporaire sur le meme disque.
    # Le dataset final ne sera publie qu'apres validation.
    staging_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}_",
            dir=output_dir.parent,
        )
    )

    try:

        train_rows = []
        val_rows = []

        # Creer une structure stable meme si une classe
        # ou une partition ne contient aucun exemple.
        for split in ("train", "val"):

            for class_directory in (
                "smoke",
                "hard_negatives",
            ):

                (
                    staging_dir
                    / split
                    / class_directory
                ).mkdir(
                    parents=True,
                    exist_ok=False,
                )

        # Exporter les images et collecter les metadonnees.
        for example in examples:

            row = export_verified_example(
                example=example,
                output_dir=staging_dir,
                image_root=image_root,
                bound_run=bound_run,
            )

            if example.split == DatasetSplit.TRAIN:
                train_rows.append(row)

            elif example.split == DatasetSplit.VAL:
                val_rows.append(row)

            else:
                raise ValueError(
                    "Unexpected export partition."
                )

        # Verifier la separation TRAIN / VAL.
        validate_cross_split_integrity(
            train_rows=train_rows,
            val_rows=val_rows,
        )

        # Generer les deux manifestes.
        write_verified_manifest(
            rows=train_rows,
            split=DatasetSplit.TRAIN,
            output_dir=staging_dir,
        )

        write_verified_manifest(
            rows=val_rows,
            split=DatasetSplit.VAL,
            output_dir=staging_dir,
        )

        # Verifier tous les fichiers PNG exportes.
        verify_exported_dataset_files(
            rows=train_rows + val_rows,
            output_dir=staging_dir,
        )

        # Construire le rapport statistique global.
        report = build_verified_dataset_report(
            train_rows=train_rows,
            val_rows=val_rows,
            output_dir=staging_dir,
        )

        # Conserver la provenance meme pour un export vide.
        report["requested_session_ids"] = sorted(
            session_ids
        )

        report["source_run"] = {
            "prediction_source": mining_run.prediction_source,
            "model_version": mining_run.model_version,
            "mining_report_sha256": (
                mining_run.mining_report_sha256
            ),
            "manifest_sha256": (
                mining_run.manifest_sha256
            ),
            "predictions_sha256": (
                mining_run.predictions_sha256
            ),
        }

        # Conserver la reference de conversion sans
        # modifier le format historique du manifeste CSV.
        report["source_run"]["conversion_report_sha256"] = (
            bound_run.conversion_report_sha256
            if bound_run is not None
            else None
        )

        report["conversion_binding_verified"] = (
            bound_run is not None
        )

        # Distinguer un export vide d'un dataset exploitable.
        report["export_status"] = (
            "empty"
            if not examples
            else "completed"
        )

        # Enregistrer le rapport final.
        write_verified_dataset_report(
            report=report,
            output_dir=staging_dir,
        )

        # Verifier une derniere fois la destination.
        if output_dir.exists() or output_dir.is_symlink():
            raise FileExistsError(
                f"Dataset already exists: {output_dir}"
            )

        # Publier le dataset valide.
        # Sous Windows, rename refuse une destination existante.
        staging_dir.rename(output_dir)

        return report

    except BaseException:

        # Supprimer uniquement le repertoire temporaire
        # cree par cette tentative d'export.
        if staging_dir.exists():
            shutil.rmtree(staging_dir)

        raise
