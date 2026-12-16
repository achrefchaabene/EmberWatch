
"""Chargement contrôlé des candidats M4 avant annotation humaine."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.false_alarms.contract import (
    SCHEMA_VERSION,
    DatasetSplit,
    HardNegativeCandidate,
    NegativeCategory,
    ReviewStatus,
)

from src.false_alarms.candidate_export import (
    EXPORT_VERSION,
    EXPORT_FILES,
    CANDIDATE_COLUMNS,
    generate_candidate_id,
)

from src.false_alarms.hard_negative_mining import (
    expected_split,
    validate_threshold,
    build_manifest_index,
)

from src.false_alarms.annotation_contract import (
    validate_text,
    validate_sha256,
    validate_candidate_id,
    validate_candidate_for_annotation,
)


# =========================================================
# 1. Configuration du loader
# =========================================================

LOADER_VERSION = "1.0"

ALLOWED_PREDICTION_SOURCES = frozenset({
    "m2",
    "synthetic",
})

TEMPORAL_PROTOCOL = {
    "train": "2016-2021",
    "val": "2022-2023",
    "test": "2024-2026",
    "test_export_allowed": False,
}

REPORT_FIELDS = frozenset({
    "export_version",
    "model_version",
    "min_confidence",
    "prediction_source",
    "temporal_protocol",
    "sources",
    "statistics",
    "annotation",
    "files",
})

STATISTICS_FIELDS = frozenset({
    "frames_seen",
    "frames_matched",
    "frames_without_boxes",
    "boxes_seen",
    "boxes_below_threshold",
    "candidates_created",
    "train_candidates",
    "val_candidates",
    "pre_offset_candidates",
    "post_offset_candidates",
})

# Limiter la taille des fichiers lus en mémoire.
MAX_REPORT_BYTES = 1024 * 1024
MAX_CSV_BYTES = 256 * 1024 * 1024

# Autoriser uniquement les noms simples compatibles Windows.
SAFE_FILENAME_PATTERN = re.compile(
    r"[A-Za-z0-9_.+-]+"
)

WINDOWS_RESERVED_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})


# =========================================================
# 2. Structures de données
# =========================================================

@dataclass(frozen=True)
class LoadedCandidate:
    """Candidat brut associé à sa provenance de mining."""

    candidate_id: str
    candidate: HardNegativeCandidate
    prediction_source: str
    mining_report_sha256: str
    manifest_sha256: str
    predictions_sha256: str
    image_width: int
    image_height: int

    @property
    def is_real_prediction(self) -> bool:
        """Indiquer la provenance déclarée dans le rapport."""

        return self.prediction_source == "m2"


@dataclass(frozen=True)
class LoadedMiningRun:
    """Résultat contrôlé du chargement d'un export M4."""

    train_candidates: tuple[LoadedCandidate, ...]
    val_candidates: tuple[LoadedCandidate, ...]
    model_version: str
    min_confidence: float
    prediction_source: str
    mining_report_sha256: str
    manifest_sha256: str
    predictions_sha256: str

    @property
    def total_candidates(self) -> int:
        """Calculer le nombre total de candidats chargés."""

        return (
            len(self.train_candidates)
            + len(self.val_candidates)
        )


# =========================================================
# 3. Fonctions de validation génériques
# =========================================================

def validate_exact_keys(
    value: Any,
    expected_keys,
    field_name: str,
) -> None:
    """Exiger exactement les champs prévus par le contrat."""

    if not isinstance(value, dict):
        raise ValueError(
            f"Invalid object: {field_name}"
        )

    actual_keys = set(value)
    expected_keys = set(expected_keys)

    if actual_keys != expected_keys:

        missing = sorted(expected_keys - actual_keys)
        unexpected = sorted(actual_keys - expected_keys)

        raise ValueError(
            f"Invalid fields in {field_name}: "
            f"missing={missing}, unexpected={unexpected}"
        )


def validate_non_negative_integer(
    value: Any,
    field_name: str,
) -> None:
    """Refuser les compteurs négatifs ou non entiers."""

    # bool est une sous-classe de int en Python.
    # Le contrôle exact empêche son acceptation.
    if type(value) is not int or value < 0:
        raise ValueError(
            f"Invalid non-negative integer: {field_name}"
        )


def validate_safe_filename(
    filename: str,
    field_name: str,
) -> None:
    """Refuser les chemins et noms de fichiers dangereux."""

    validate_text(filename, field_name)

    if SAFE_FILENAME_PATTERN.fullmatch(filename) is None:
        raise ValueError(
            f"Unsafe filename: {field_name}"
        )

    if filename in {".", ".."}:
        raise ValueError(
            f"Unsafe filename: {field_name}"
        )

    if filename.endswith("."):
        raise ValueError(
            f"Unsafe filename suffix: {field_name}"
        )

    # Windows réserve certains noms même avec extension.
    base_name = filename.split(".", 1)[0].upper()

    if base_name in WINDOWS_RESERVED_NAMES:
        raise ValueError(
            f"Reserved filename: {field_name}"
        )


def compute_bytes_sha256(content: bytes) -> str:
    """Calculer l'empreinte des octets réellement chargés."""

    return hashlib.sha256(content).hexdigest()


# =========================================================
# 4. Lecture contrôlée des fichiers
# =========================================================

def read_file_bytes(
    path: str | Path,
    max_bytes: int,
) -> bytes:
    """Lire un fichier sans dépasser la limite configurée."""

    path = Path(path)

    # Refuser les liens symboliques directs.
    if path.is_symlink():
        raise ValueError(
            f"Symbolic links are forbidden: {path}"
        )

    if not path.is_file():
        raise FileNotFoundError(path)

    # Lire au maximum un octet supplémentaire
    # pour détecter un dépassement de taille.
    with path.open("rb") as stream:
        content = stream.read(max_bytes + 1)

    if len(content) > max_bytes:
        raise ValueError(
            f"File exceeds size limit: {path}"
        )

    if not content:
        raise ValueError(
            f"Empty file: {path}"
        )

    return content


def read_verified_bytes(
    path: str | Path,
    expected_sha256: str,
    max_bytes: int,
) -> bytes:
    """Vérifier l'empreinte du contenu avant son analyse."""

    validate_sha256(
        expected_sha256,
        "expected_sha256",
    )

    content = read_file_bytes(
        path=path,
        max_bytes=max_bytes,
    )

    actual_sha256 = compute_bytes_sha256(content)

    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch: {path}"
        )

    # Retourner exactement les octets vérifiés.
    return content


# =========================================================
# 5. Lecture JSON stricte
# =========================================================

def reject_duplicate_json_keys(pairs):
    """Interdire les clés JSON dupliquées."""

    result = {}

    for key, value in pairs:

        if key in result:
            raise ValueError(
                f"Duplicate JSON key: {key}"
            )

        result[key] = value

    return result


def reject_json_constant(value):
    """Refuser NaN et les valeurs infinies dans le JSON."""

    raise ValueError(
        f"Invalid JSON constant: {value}"
    )


def parse_report_bytes(content: bytes) -> dict:
    """Décoder le rapport JSON sans accepter les ambiguïtés."""

    try:

        report = json.loads(
            content.decode("utf-8"),
            object_pairs_hook=reject_duplicate_json_keys,
            parse_constant=reject_json_constant,
        )

    except (UnicodeDecodeError, json.JSONDecodeError) as error:

        raise ValueError(
            "Invalid mining report JSON"
        ) from error

    if not isinstance(report, dict):
        raise ValueError(
            "Mining report must be a JSON object"
        )

    return report


# =========================================================
# 6. Validation des métadonnées du rapport
# =========================================================

def validate_report_metadata(report: dict) -> None:
    """Contrôler la version, le modèle et le protocole."""

    validate_exact_keys(
        report,
        REPORT_FIELDS,
        "mining_report",
    )

    if report["export_version"] != EXPORT_VERSION:
        raise ValueError(
            "Unsupported mining export version"
        )

    validate_text(
        report["model_version"],
        "model_version",
    )

    validate_threshold(
        report["min_confidence"]
    )

    prediction_source = report["prediction_source"]

    if (
        not isinstance(prediction_source, str)
        or prediction_source not in ALLOWED_PREDICTION_SOURCES
    ):
        raise ValueError(
            "Invalid prediction source"
        )

    protocol = report["temporal_protocol"]

    validate_exact_keys(
        protocol,
        TEMPORAL_PROTOCOL.keys(),
        "temporal_protocol",
    )

    for split in ("train", "val", "test"):

        if protocol[split] != TEMPORAL_PROTOCOL[split]:
            raise ValueError(
                f"Invalid temporal protocol: {split}"
            )

    # Exiger le booléen False, et non la valeur entière 0.
    if protocol["test_export_allowed"] is not False:
        raise ValueError(
            "Test export must be forbidden"
        )


# =========================================================
# 7. Validation de la provenance
# =========================================================

def validate_report_sources(report: dict) -> None:
    """Contrôler les références aux fichiers sources."""

    sources = report["sources"]

    validate_exact_keys(
        sources,
        {"manifest", "predictions"},
        "sources",
    )

    expected_extensions = {
        "manifest": ".csv",
        "predictions": ".jsonl",
    }

    for source_name, extension in expected_extensions.items():

        source = sources[source_name]

        validate_exact_keys(
            source,
            {"filename", "sha256"},
            f"sources.{source_name}",
        )

        validate_safe_filename(
            source["filename"],
            f"sources.{source_name}.filename",
        )

        validate_sha256(
            source["sha256"],
            f"sources.{source_name}.sha256",
        )

        if Path(source["filename"]).suffix.lower() != extension:
            raise ValueError(
                f"Invalid source extension: {source_name}"
            )


# =========================================================
# 8. Validation des statistiques du mining
# =========================================================

def validate_report_statistics(report: dict) -> None:
    """Vérifier la conservation des compteurs du pipeline."""

    stats = report["statistics"]

    validate_exact_keys(
        stats,
        STATISTICS_FIELDS,
        "statistics",
    )

    for field_name, value in stats.items():

        validate_non_negative_integer(
            value,
            f"statistics.{field_name}",
        )

    if stats["frames_seen"] == 0:
        raise ValueError(
            "Mining report contains no processed frames"
        )

    if stats["frames_seen"] != stats["frames_matched"]:
        raise ValueError(
            "Frame conservation mismatch"
        )

    if stats["frames_without_boxes"] > stats["frames_matched"]:
        raise ValueError(
            "Invalid frames_without_boxes count"
        )

    frames_with_boxes = (
        stats["frames_matched"]
        - stats["frames_without_boxes"]
    )

    if stats["boxes_seen"] < frames_with_boxes:
        raise ValueError(
            "Inconsistent frame and box counts"
        )

    if (
        stats["boxes_below_threshold"]
        + stats["candidates_created"]
        != stats["boxes_seen"]
    ):
        raise ValueError(
            "Box conservation mismatch"
        )

    if (
        stats["train_candidates"]
        + stats["val_candidates"]
        != stats["candidates_created"]
    ):
        raise ValueError(
            "Partition conservation mismatch"
        )

    if (
        stats["pre_offset_candidates"]
        + stats["post_offset_candidates"]
        != stats["candidates_created"]
    ):
        raise ValueError(
            "Temporal offset conservation mismatch"
        )


# =========================================================
# 9. Validation de l'état initial des annotations
# =========================================================

def validate_report_annotation(report: dict) -> None:
    """Exiger un export brut, non annoté et non entraînable."""

    annotation = report["annotation"]

    validate_exact_keys(
        annotation,
        {
            "category",
            "review_status",
            "verified_hard_negatives",
            "eligible_for_training",
        },
        "annotation",
    )

    if annotation["category"] != NegativeCategory.UNKNOWN.value:
        raise ValueError(
            "Raw report category must be unknown"
        )

    if annotation["review_status"] != ReviewStatus.PENDING.value:
        raise ValueError(
            "Raw report review status must be pending"
        )

    for field_name in (
        "verified_hard_negatives",
        "eligible_for_training",
    ):

        value = annotation[field_name]

        validate_non_negative_integer(
            value,
            f"annotation.{field_name}",
        )

        if value != 0:
            raise ValueError(
                f"Unexpected annotated candidates: {field_name}"
            )


# =========================================================
# 10. Validation des fichiers exportés
# =========================================================

def validate_report_files(report: dict) -> None:
    """Contrôler les références CSV des partitions TRAIN/VAL."""

    files = report["files"]

    validate_exact_keys(
        files,
        {"train", "val"},
        "files",
    )

    expected_files = {
        "train": EXPORT_FILES[0],
        "val": EXPORT_FILES[1],
    }

    for split, expected_filename in expected_files.items():

        file_info = files[split]

        validate_exact_keys(
            file_info,
            {"filename", "rows", "sha256"},
            f"files.{split}",
        )

        validate_safe_filename(
            file_info["filename"],
            f"files.{split}.filename",
        )

        if file_info["filename"] != expected_filename:
            raise ValueError(
                f"Unexpected export filename: {split}"
            )

        validate_sha256(
            file_info["sha256"],
            f"files.{split}.sha256",
        )

        validate_non_negative_integer(
            file_info["rows"],
            f"files.{split}.rows",
        )

        expected_rows = report["statistics"][
            f"{split}_candidates"
        ]

        if file_info["rows"] != expected_rows:
            raise ValueError(
                f"Export row count mismatch: {split}"
            )


# =========================================================
# 11. Chargement principal du rapport
# =========================================================

def load_mining_report(
    run_dir: str | Path,
) -> tuple[dict, str]:
    """Charger et valider le rapport de mining M4."""

    run_dir = Path(run_dir)

    if not run_dir.is_dir():
        raise NotADirectoryError(run_dir)

    if run_dir.is_symlink():
        raise ValueError(
            "Symbolic mining run directory is forbidden"
        )

    report_path = run_dir / EXPORT_FILES[2]

    # Lire une seule fois le contenu du rapport.
    content = read_file_bytes(
        path=report_path,
        max_bytes=MAX_REPORT_BYTES,
    )

    # Calculer l'empreinte des mêmes octets analysés.
    report_sha256 = compute_bytes_sha256(content)

    report = parse_report_bytes(content)

    # Appliquer les validations avant de lire les CSV.
    validate_report_metadata(report)
    validate_report_sources(report)
    validate_report_statistics(report)
    validate_report_annotation(report)
    validate_report_files(report)

    return report, report_sha256

# =========================================================
# 12. Validation des valeurs CSV
# =========================================================

INTEGER_PATTERN = re.compile(r"-?(?:0|[1-9][0-9]*)")

FLOAT_PATTERN = re.compile(
    r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]+)?"
)


def parse_csv_integer(
    value: str,
    field_name: str,
) -> int:
    """Convertir strictement une valeur CSV en entier."""

    if (
        not isinstance(value, str)
        or INTEGER_PATTERN.fullmatch(value) is None
    ):
        raise ValueError(
            f"Invalid CSV integer: {field_name}"
        )

    return int(value)


def parse_csv_float(
    value: str,
    field_name: str,
) -> float:
    """Convertir une valeur CSV en nombre flottant fini."""

    if (
        not isinstance(value, str)
        or FLOAT_PATTERN.fullmatch(value) is None
    ):
        raise ValueError(
            f"Invalid CSV float: {field_name}"
        )

    result = float(value)

    # Refuser les dépassements numériques et les infinis.
    if not float("-inf") < result < float("inf"):
        raise ValueError(
            f"Non-finite CSV float: {field_name}"
        )

    return result


def parse_csv_boolean(
    value: str,
    field_name: str,
) -> bool:
    """Respecter le format booléen produit par csv.DictWriter."""

    if value == "True":
        return True

    if value == "False":
        return False

    raise ValueError(
        f"Invalid CSV boolean: {field_name}"
    )


# =========================================================
# 13. Validation des chemins relatifs des images
# =========================================================

def validate_candidate_image_path(
    sequence_id: str,
    image_path: str,
) -> str:
    """Contrôler le chemin relatif sans accéder à l'image."""

    validate_safe_filename(
        sequence_id,
        "sequence_id",
    )

    validate_text(
        image_path,
        "image_path",
    )

    # Le manifeste M1 utilise des chemins POSIX relatifs.
    # Format attendu : sequence_id/filename.jpg.
    parts = image_path.split("/")

    if len(parts) != 2:
        raise ValueError(
            "Image path must contain exactly two components"
        )

    directory, filename = parts

    validate_safe_filename(
        directory,
        "image_directory",
    )

    validate_safe_filename(
        filename,
        "image_filename",
    )

    if directory != sequence_id:
        raise ValueError(
            "Image path sequence mismatch"
        )

    if Path(filename).suffix.lower() not in {
        ".jpg",
        ".jpeg",
    }:
        raise ValueError(
            "Unsupported image extension"
        )

    # Retourner le nom pour la future jointure M1.
    return filename


# =========================================================
# 14. Reconstruction d'un candidat brut
# =========================================================

def parse_candidate_row(
    row: dict[str, str],
    expected_partition: DatasetSplit,
    report: dict,
) -> HardNegativeCandidate:
    """Reconstruire un candidat sans modifier son identité."""

    validate_exact_keys(
        row,
        CANDIDATE_COLUMNS,
        "candidate_row",
    )

    # Vérifier que toutes les valeurs proviennent du CSV.
    for field_name, value in row.items():

        if not isinstance(value, str):
            raise ValueError(
                f"Invalid CSV field: {field_name}"
            )

    # Vérifier la version du contrat.
    if row["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            "Unsupported candidate schema version"
        )

    validate_candidate_id(
        row["candidate_id"]
    )

    # Protéger les partitions scientifiques.
    if expected_partition not in {
        DatasetSplit.TRAIN,
        DatasetSplit.VAL,
    }:
        raise ValueError(
            "Unsupported candidate partition"
        )

    if row["split"] != expected_partition.value:
        raise ValueError(
            "Candidate CSV partition mismatch"
        )

    sequence_id = row["sequence_id"]
    image_path = row["image_path"]

    validate_candidate_image_path(
        sequence_id=sequence_id,
        image_path=image_path,
    )

    # Vérifier la cohérence entre année et partition.
    if expected_split(sequence_id) != row["split"]:
        raise ValueError(
            "Candidate temporal split mismatch"
        )

    # Vérifier la provenance du modèle.
    validate_text(
        row["model_version"],
        "model_version",
    )

    if row["model_version"] != report["model_version"]:
        raise ValueError(
            "Candidate model version mismatch"
        )

    # Les candidats doivent être bruts et non annotés.
    if row["category"] != NegativeCategory.UNKNOWN.value:
        raise ValueError(
            "Raw candidate category must be unknown"
        )

    if row["review_status"] != ReviewStatus.PENDING.value:
        raise ValueError(
            "Raw candidate review status must be pending"
        )

    if row["annotation_source"] != "":
        raise ValueError(
            "Unexpected candidate annotation source"
        )

    # Ne jamais accepter un candidat déjà déclaré vérifié.
    if parse_csv_boolean(
        row["is_hard_negative"],
        "is_hard_negative",
    ):
        raise ValueError(
            "Raw candidate cannot be a verified hard negative"
        )

    if parse_csv_boolean(
        row["eligible_for_training"],
        "eligible_for_training",
    ):
        raise ValueError(
            "Raw candidate cannot be eligible for training"
        )

    # Reconstruire les valeurs numériques.
    relative_seconds = parse_csv_integer(
        row["relative_seconds"],
        "relative_seconds",
    )

    # Utiliser un tuple pour préserver l'immutabilité.
    box = tuple(
        parse_csv_float(row[field_name], field_name)
        for field_name in ("x1", "y1", "x2", "y2")
    )

    confidence = parse_csv_float(
        row["confidence"],
        "confidence",
    )

    validate_threshold(confidence)

    if confidence < report["min_confidence"]:
        raise ValueError(
            "Candidate confidence below mining threshold"
        )

    # Réutiliser le contrat existant pour valider la géométrie,
    # les types et les propriétés métier du candidat.
    candidate = HardNegativeCandidate(
        sequence_id=sequence_id,
        image_path=image_path,
        relative_seconds=relative_seconds,
        split=expected_partition,
        box=box,
        confidence=confidence,
        model_version=row["model_version"],
        category=NegativeCategory.UNKNOWN,
        review_status=ReviewStatus.PENDING,
        annotation_source=None,
        schema_version=row["schema_version"],
    )

    # Appliquer également les protections du contrat humain.
    validate_candidate_for_annotation(candidate)

    # Recalculer l'identifiant à partir des données reconstruites.
    actual_candidate_id = generate_candidate_id(
        candidate
    )

    if actual_candidate_id != row["candidate_id"]:
        raise ValueError(
            "Candidate ID mismatch"
        )

    # Contrôle supplémentaire des propriétés calculées.
    if candidate.is_hard_negative:
        raise ValueError(
            "Unexpected verified hard negative"
        )

    if candidate.eligible_for_training:
        raise ValueError(
            "Unexpected training eligibility"
        )

    return candidate


# =========================================================
# 15. Lecture stricte d'une partition CSV
# =========================================================

def parse_candidate_csv(
    content: bytes,
    expected_partition: DatasetSplit,
    report: dict,
) -> tuple[HardNegativeCandidate, ...]:
    """Analyser les octets CSV déjà contrôlés par SHA-256."""

    if expected_partition not in {
        DatasetSplit.TRAIN,
        DatasetSplit.VAL,
    }:
        raise ValueError(
            "Unsupported CSV partition"
        )

    try:

        text = content.decode("utf-8")

    except UnicodeDecodeError as error:

        raise ValueError(
            "Invalid candidate CSV encoding"
        ) from error

    # Refuser les caractères nuls dans les fichiers textuels.
    if "\x00" in text:
        raise ValueError(
            "Null character in candidate CSV"
        )

    candidates = []
    seen_ids = set()
    previous_candidate_id = None

    expected_rows = report["files"][
        expected_partition.value
    ]["rows"]

    try:

        with io.StringIO(text, newline="") as stream:

            reader = csv.reader(
                stream,
                strict=True,
            )

            # Exiger exactement les colonnes de l'export.
            header = next(reader, None)

            if header != CANDIDATE_COLUMNS:
                raise ValueError(
                    "Invalid candidate CSV header"
                )

            for values in reader:

                line_number = reader.line_num

                # Refuser les lignes incomplètes, vides
                # ou contenant des colonnes supplémentaires.
                if len(values) != len(CANDIDATE_COLUMNS):
                    raise ValueError(
                        f"Invalid CSV column count "
                        f"at line {line_number}"
                    )

                if len(candidates) >= expected_rows:
                    raise ValueError(
                        "CSV contains more rows than declared"
                    )

                row = dict(
                    zip(CANDIDATE_COLUMNS, values)
                )

                try:

                    candidate = parse_candidate_row(
                        row=row,
                        expected_partition=expected_partition,
                        report=report,
                    )

                except ValueError as error:

                    raise ValueError(
                        f"Invalid candidate at CSV line "
                        f"{line_number}: {error}"
                    ) from error

                candidate_id = row["candidate_id"]

                # Interdire les identifiants dupliqués.
                if candidate_id in seen_ids:
                    raise ValueError(
                        f"Duplicate candidate ID: {candidate_id}"
                    )

                # L'export M4 trie les lignes par candidate_id.
                # Vérifier cet ordre reproductible.
                if (
                    previous_candidate_id is not None
                    and candidate_id < previous_candidate_id
                ):
                    raise ValueError(
                        "Candidate CSV is not sorted by ID"
                    )

                seen_ids.add(candidate_id)

                previous_candidate_id = candidate_id

                candidates.append(candidate)

    except csv.Error as error:

        raise ValueError(
            "Malformed candidate CSV"
        ) from error

    # Vérifier le nombre réel de candidats chargés.
    if len(candidates) != expected_rows:
        raise ValueError(
            f"Candidate CSV row count mismatch: "
            f"expected={expected_rows}, "
            f"actual={len(candidates)}"
        )

    # Une partition vide avec un en-tête valide est autorisée.
    return tuple(candidates)


# =========================================================
# 16. Chargement vérifié d'une partition
# =========================================================

def load_candidate_partition(
    run_dir: str | Path,
    expected_partition: DatasetSplit,
    report: dict,
) -> tuple[HardNegativeCandidate, ...]:
    """Vérifier l'intégrité du CSV avant reconstruction."""

    if expected_partition not in {
        DatasetSplit.TRAIN,
        DatasetSplit.VAL,
    }:
        raise ValueError(
            "Unsupported candidate partition"
        )

    run_dir = Path(run_dir)

    # Réutiliser les noms fixes du contrat d'export.
    expected_filename = (
        EXPORT_FILES[0]
        if expected_partition == DatasetSplit.TRAIN
        else EXPORT_FILES[1]
    )

    file_info = report["files"][
        expected_partition.value
    ]

    if file_info["filename"] != expected_filename:
        raise ValueError(
            "Unexpected candidate partition filename"
        )

    csv_path = run_dir / expected_filename

    # Vérifier les octets qui seront réellement analysés.
    content = read_verified_bytes(
        path=csv_path,
        expected_sha256=file_info["sha256"],
        max_bytes=MAX_CSV_BYTES,
    )

    return parse_candidate_csv(
        content=content,
        expected_partition=expected_partition,
        report=report,
    )


# =========================================================
# 17. Validation croisée des partitions
# =========================================================

def validate_loaded_partitions(
    train_candidates: tuple[HardNegativeCandidate, ...],
    val_candidates: tuple[HardNegativeCandidate, ...],
    report: dict,
) -> None:
    """Comparer les candidats reconstruits au rapport."""

    stats = report["statistics"]

    if len(train_candidates) != stats["train_candidates"]:
        raise ValueError(
            "Loaded TRAIN candidate count mismatch"
        )

    if len(val_candidates) != stats["val_candidates"]:
        raise ValueError(
            "Loaded VAL candidate count mismatch"
        )

    seen_ids = set()

    train_sequences = set()
    val_sequences = set()

    seen_images = set()

    pre_offset_count = 0
    post_offset_count = 0

    partitions = (
        (DatasetSplit.TRAIN, train_candidates),
        (DatasetSplit.VAL, val_candidates),
    )

    for expected_partition, candidates in partitions:

        for candidate in candidates:

            validate_candidate_for_annotation(
                candidate
            )

            if candidate.split != expected_partition:
                raise ValueError(
                    "Loaded candidate partition mismatch"
                )

            if candidate.model_version != report["model_version"]:
                raise ValueError(
                    "Loaded candidate model mismatch"
                )

            if candidate.confidence < report["min_confidence"]:
                raise ValueError(
                    "Loaded candidate below mining threshold"
                )

            candidate_id = generate_candidate_id(
                candidate
            )

            # Vérifier l'unicité sur l'ensemble du run.
            if candidate_id in seen_ids:
                raise ValueError(
                    f"Duplicate loaded candidate: {candidate_id}"
                )

            seen_ids.add(candidate_id)

            seen_images.add(
                candidate.image_path
            )

            # Vérifier l'indépendance des séquences.
            if expected_partition == DatasetSplit.TRAIN:

                train_sequences.add(
                    candidate.sequence_id
                )

            else:

                val_sequences.add(
                    candidate.sequence_id
                )

            # Recalculer les compteurs temporels.
            if candidate.relative_seconds < 0:
                pre_offset_count += 1

            else:
                post_offset_count += 1

    # Interdire une séquence présente dans les deux partitions.
    if train_sequences.intersection(val_sequences):
        raise ValueError(
            "Sequence leakage between TRAIN and VAL"
        )

    total_candidates = (
        len(train_candidates)
        + len(val_candidates)
    )

    if total_candidates != stats["candidates_created"]:
        raise ValueError(
            "Loaded candidate total mismatch"
        )

    if pre_offset_count != stats["pre_offset_candidates"]:
        raise ValueError(
            "Pre-offset candidate count mismatch"
        )

    if post_offset_count != stats["post_offset_candidates"]:
        raise ValueError(
            "Post-offset candidate count mismatch"
        )

    # Le nombre d'images contenant des candidats ne peut pas
    # dépasser le nombre d'images avec des détections.
    frames_with_boxes = (
        stats["frames_matched"]
        - stats["frames_without_boxes"]
    )

    if len(seen_images) > frames_with_boxes:
        raise ValueError(
            "Candidate image count exceeds detected frames"
        )

# =========================================================
# 18. Configuration des fichiers sources
# =========================================================

from src.false_alarms.hard_negative_mining import (
    mine_candidates,
)

MAX_MANIFEST_BYTES = 128 * 1024 * 1024
MAX_PREDICTIONS_BYTES = 256 * 1024 * 1024

MANIFEST_REQUIRED_COLUMNS = frozenset({
    "sequence_id",
    "filename",
    "image_path",
    "relative_seconds",
    "width",
    "height",
    "split",
})


# =========================================================
# 19. Lecture et vérification des sources originales
# =========================================================

def load_verified_source(
    source_path: str | Path,
    source_info: dict,
    max_bytes: int,
) -> bytes:
    """Charger une source correspondant au rapport de mining."""

    source_path = Path(source_path)

    # Le chemin est fourni explicitement par l'utilisateur.
    # Ne jamais construire un chemin depuis une source JSON.
    if source_path.name != source_info["filename"]:
        raise ValueError(
            "Source filename mismatch: "
            f"{source_path.name}"
        )

    return read_verified_bytes(
        path=source_path,
        expected_sha256=source_info["sha256"],
        max_bytes=max_bytes,
    )


# =========================================================
# 20. Lecture du manifeste M1
# =========================================================

def parse_verified_manifest(
    content: bytes,
) -> pd.DataFrame:
    """Analyser les métadonnées M1 à partir des octets vérifiés."""

    try:

        text = content.decode("utf-8")

    except UnicodeDecodeError as error:

        raise ValueError(
            "Invalid manifest encoding"
        ) from error

    if "\x00" in text:
        raise ValueError(
            "Null character in manifest"
        )

    # Vérifier le CSV avant sa conversion en DataFrame.
    try:

        with io.StringIO(text, newline="") as stream:

            reader = csv.reader(
                stream,
                strict=True,
            )

            header = next(reader, None)

            if not header:
                raise ValueError(
                    "Missing manifest header"
                )

            if len(header) != len(set(header)):
                raise ValueError(
                    "Duplicate manifest columns"
                )

            if any(
                not name or name != name.strip()
                for name in header
            ):
                raise ValueError(
                    "Invalid manifest column name"
                )

            missing = (
                MANIFEST_REQUIRED_COLUMNS
                - set(header)
            )

            if missing:
                raise ValueError(
                    f"Missing manifest columns: "
                    f"{sorted(missing)}"
                )

            # Refuser les lignes mal structurées.
            for values in reader:

                if len(values) != len(header):
                    raise ValueError(
                        "Invalid manifest column count "
                        f"at line {reader.line_num}"
                    )

    except csv.Error as error:

        raise ValueError(
            "Malformed manifest CSV"
        ) from error

    # Utiliser exactement le contenu vérifié,
    # sans relire le fichier depuis le disque.
    try:

        manifest = pd.read_csv(
            io.BytesIO(content),
            encoding="utf-8",
        )

    except (
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
    ) as error:

        raise ValueError(
            "Invalid manifest CSV"
        ) from error

    if manifest.empty:
        raise ValueError(
            "Empty M1 manifest"
        )

    return manifest


# =========================================================
# 21. Construction de l'index M1
# =========================================================

def build_verified_manifest_lookup(
    manifest: pd.DataFrame,
) -> dict:
    """Construire un index des métadonnées contrôlées."""

    # Réutiliser les validations du pipeline M4 existant.
    # Cela évite de créer un second protocole incompatible.
    build_manifest_index(manifest)

    lookup = {}

    for row in manifest.to_dict(orient="records"):

        sequence_id = row["sequence_id"]
        filename = row["filename"]
        image_path = row["image_path"]

        # Vérifier également la sécurité lexicale du chemin.
        actual_filename = validate_candidate_image_path(
            sequence_id=sequence_id,
            image_path=image_path,
        )

        if actual_filename != filename:
            raise ValueError(
                "Manifest image filename mismatch"
            )

        key = (
            sequence_id,
            filename,
        )

        if key in lookup:
            raise ValueError(
                f"Duplicate manifest image: {key}"
            )

        lookup[key] = row

    return lookup


# =========================================================
# 22. Lecture des prédictions M2
# =========================================================

def parse_verified_predictions(
    content: bytes,
):
    """Produire les enregistrements JSONL vérifiés."""

    try:

        text = content.decode("utf-8")

    except UnicodeDecodeError as error:

        raise ValueError(
            "Invalid predictions encoding"
        ) from error

    if "\x00" in text:
        raise ValueError(
            "Null character in predictions"
        )

    with io.StringIO(text) as stream:

        for line_number, line in enumerate(
            stream,
            start=1,
        ):

            # Conserver la compatibilité avec le lecteur M2.
            if not line.strip():
                continue

            try:

                record = json.loads(
                    line,
                    object_pairs_hook=(
                        reject_duplicate_json_keys
                    ),
                    parse_constant=reject_json_constant,
                )

            except ValueError as error:

                raise ValueError(
                    "Invalid prediction JSONL "
                    f"at line {line_number}"
                ) from error

            if not isinstance(record, dict):
                raise ValueError(
                    "Prediction must be a JSON object "
                    f"at line {line_number}"
                )

            yield record


# =========================================================
# 23. Vérification de la reproductibilité du mining
# =========================================================

def verify_mining_reproducibility(
    manifest: pd.DataFrame,
    predictions_content: bytes,
    train_candidates: tuple[HardNegativeCandidate, ...],
    val_candidates: tuple[HardNegativeCandidate, ...],
    report: dict,
) -> None:
    """Comparer l'export aux résultats recalculés du mining."""

    from contextlib import closing
    from dataclasses import asdict

    # Réexécuter le mining avec les sources vérifiées
    # et la configuration exacte du rapport.
    with closing(
        parse_verified_predictions(predictions_content)
    ) as predictions:

        reproduced = mine_candidates(
            manifest=manifest,
            predictions=predictions,
            model_version=report["model_version"],
            min_confidence=report["min_confidence"],
        )

    # Vérifier tous les compteurs, y compris ceux qui
    # ne peuvent pas être déduits des CSV seuls.
    reproduced_statistics = asdict(
        reproduced.report
    )

    if reproduced_statistics != report["statistics"]:
        raise ValueError(
            "Reproduced mining statistics mismatch"
        )

    # Comparer les identifiants recalculés aux identifiants
    # reconstruits à partir des deux fichiers exportés.
    reproduced_ids = sorted(
        generate_candidate_id(candidate)
        for candidate in reproduced.candidates
    )

    exported_ids = sorted(
        generate_candidate_id(candidate)
        for candidate in (
            train_candidates + val_candidates
        )
    )

    if reproduced_ids != exported_ids:
        raise ValueError(
            "Reproduced mining candidates mismatch"
        )


# =========================================================
# 24. Vérification d'un candidat avec le manifeste
# =========================================================

def bind_candidate_to_manifest(
    candidate: HardNegativeCandidate,
    manifest_lookup: dict,
    report: dict,
    report_sha256: str,
) -> LoadedCandidate:
    """Associer une détection aux métadonnées M1 vérifiées."""

    validate_candidate_for_annotation(
        candidate
    )

    validate_sha256(
        report_sha256,
        "mining_report_sha256",
    )

    filename = validate_candidate_image_path(
        sequence_id=candidate.sequence_id,
        image_path=candidate.image_path,
    )

    key = (
        candidate.sequence_id,
        filename,
    )

    # Chaque candidat doit correspondre à une image M1.
    if key not in manifest_lookup:
        raise ValueError(
            f"Candidate image missing from manifest: {key}"
        )

    row = manifest_lookup[key]

    if row["image_path"] != candidate.image_path:
        raise ValueError(
            "Candidate image path mismatch"
        )

    if row["split"] != candidate.split.value:
        raise ValueError(
            "Candidate manifest split mismatch"
        )

    if row["relative_seconds"] != candidate.relative_seconds:
        raise ValueError(
            "Candidate temporal offset mismatch"
        )

    # Les dimensions ont déjà été validées lors
    # de la construction de l'index du manifeste.
    width = int(row["width"])
    height = int(row["height"])

    if width <= 0 or height <= 0:
        raise ValueError(
            "Invalid manifest image dimensions"
        )

    x1, y1, x2, y2 = candidate.box

    # Vérifier les coordonnées par rapport aux
    # dimensions déclarées dans le manifeste.
    if (
        x1 < 0
        or y1 < 0
        or x2 > width
        or y2 > height
        or x2 <= x1
        or y2 <= y1
    ):
        raise ValueError(
            "Candidate bounding box outside manifest image"
        )

    # Conserver la provenance complète du run.
    return LoadedCandidate(
        candidate_id=generate_candidate_id(candidate),
        candidate=candidate,
        prediction_source=report["prediction_source"],
        mining_report_sha256=report_sha256,
        manifest_sha256=(
            report["sources"]["manifest"]["sha256"]
        ),
        predictions_sha256=(
            report["sources"]["predictions"]["sha256"]
        ),
        image_width=width,
        image_height=height,
    )


# =========================================================
# 25. Pipeline principal de chargement
# =========================================================

def load_mining_run(
    run_dir: str | Path,
    manifest_path: str | Path,
    predictions_path: str | Path,
    expected_report_sha256: str | None = None,
) -> LoadedMiningRun:
    """Charger un export M4 et vérifier sa cohérence complète."""

    run_dir = Path(run_dir)

    # -----------------------------------------------------
    # A. Charger et valider le rapport de mining.
    # -----------------------------------------------------

    report, report_sha256 = load_mining_report(
        run_dir
    )

    # Si une empreinte de confiance est disponible,
    # vérifier également l'intégrité du rapport lui-même.
    if expected_report_sha256 is not None:

        validate_sha256(
            expected_report_sha256,
            "expected_report_sha256",
        )

        if report_sha256 != expected_report_sha256:
            raise ValueError(
                "Mining report SHA-256 mismatch"
            )

    # -----------------------------------------------------
    # B. Charger les partitions TRAIN et VAL.
    # -----------------------------------------------------

    train_candidates = load_candidate_partition(
        run_dir=run_dir,
        expected_partition=DatasetSplit.TRAIN,
        report=report,
    )

    val_candidates = load_candidate_partition(
        run_dir=run_dir,
        expected_partition=DatasetSplit.VAL,
        report=report,
    )

    validate_loaded_partitions(
        train_candidates=train_candidates,
        val_candidates=val_candidates,
        report=report,
    )

    # -----------------------------------------------------
    # C. Vérifier et charger les sources originales.
    # -----------------------------------------------------

    manifest_content = load_verified_source(
        source_path=manifest_path,
        source_info=report["sources"]["manifest"],
        max_bytes=MAX_MANIFEST_BYTES,
    )

    predictions_content = load_verified_source(
        source_path=predictions_path,
        source_info=report["sources"]["predictions"],
        max_bytes=MAX_PREDICTIONS_BYTES,
    )

    manifest = parse_verified_manifest(
        manifest_content
    )

    # -----------------------------------------------------
    # D. Construire l'index des métadonnées M1.
    # -----------------------------------------------------

    manifest_lookup = build_verified_manifest_lookup(
        manifest
    )

    # -----------------------------------------------------
    # E. Vérifier la reproductibilité de l'export.
    # -----------------------------------------------------

    verify_mining_reproducibility(
        manifest=manifest,
        predictions_content=predictions_content,
        train_candidates=train_candidates,
        val_candidates=val_candidates,
        report=report,
    )

    # -----------------------------------------------------
    # F. Associer les candidats aux métadonnées M1.
    # -----------------------------------------------------

    loaded_train = tuple(

        bind_candidate_to_manifest(
            candidate=candidate,
            manifest_lookup=manifest_lookup,
            report=report,
            report_sha256=report_sha256,
        )

        for candidate in train_candidates
    )

    loaded_val = tuple(

        bind_candidate_to_manifest(
            candidate=candidate,
            manifest_lookup=manifest_lookup,
            report=report,
            report_sha256=report_sha256,
        )

        for candidate in val_candidates
    )

    # -----------------------------------------------------
    # G. Construire le résultat final immuable.
    # -----------------------------------------------------

    result = LoadedMiningRun(
        train_candidates=loaded_train,
        val_candidates=loaded_val,
        model_version=report["model_version"],
        min_confidence=float(report["min_confidence"]),
        prediction_source=report["prediction_source"],
        mining_report_sha256=report_sha256,
        manifest_sha256=(
            report["sources"]["manifest"]["sha256"]
        ),
        predictions_sha256=(
            report["sources"]["predictions"]["sha256"]
        ),
    )

    # Dernier contrôle de conservation.
    if (
        result.total_candidates
        != report["statistics"]["candidates_created"]
    ):
        raise RuntimeError(
            "Final loaded candidate count mismatch"
        )

    return result
