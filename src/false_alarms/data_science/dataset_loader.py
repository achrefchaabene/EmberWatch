
"""Chargement et validation du dataset humain verifie M4."""

from __future__ import annotations

import csv
import hashlib
import json
import math

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image


# Importer les contrats deja valides dans le module M4.
from src.false_alarms.contract import (
    DatasetSplit,
    NegativeCategory,
    ReviewStatus,
)

from src.false_alarms.annotation_contract import (
    validate_sha256,
    validate_text,
)

from src.false_alarms.verified_dataset import (
    VERIFIED_DATASET_VERSION,
    DEFAULT_VERIFIED_DATASET_DIR,
    VERIFIED_MANIFEST_COLUMNS,
    ALLOWED_EXPORT_SPLITS,
    HARD_NEGATIVE_CATEGORIES,
    SMOKE_LABEL,
    HARD_NEGATIVE_LABEL,
    validate_cross_split_integrity,
    verify_exported_dataset_files,
    summarize_verified_partition,
)

from src.false_alarms.roi_extractor import (
    reject_link_or_reparse_point,
)


# =====================================================
# 1. Configuration du Dataset Loader
# =====================================================

DATASET_LOADER_VERSION = "1.0"

# Reutiliser le repertoire officiel du dataset M4.
DEFAULT_DATASET_ROOT = DEFAULT_VERIFIED_DATASET_DIR

# Noms des artefacts attendus.
TRAIN_MANIFEST_NAME = "train_manifest.csv"

VAL_MANIFEST_NAME = "val_manifest.csv"

DATASET_REPORT_NAME = "dataset_report.json"

# Limites de lecture pour eviter une consommation
# excessive de memoire.
MAX_MANIFEST_BYTES = 256 * 1024 * 1024

MAX_REPORT_BYTES = 4 * 1024 * 1024

MAX_PNG_BYTES = 128 * 1024 * 1024

MAX_IMAGE_PIXELS = 40_000_000


# =====================================================
# 2. Configuration des types de variables
# =====================================================

# Variables numeriques entieres.
INTEGER_COLUMNS = (
    "binary_label",
    "relative_seconds",
)

# Variables numeriques continues.
FLOAT_COLUMNS = (
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "context_ratio",
)

# Variables textuelles a conserver sans conversion
# automatique, notamment les identifiants et les hashes.
STRING_COLUMNS = tuple(
    column
    for column in VERIFIED_MANIFEST_COLUMNS
    if column not in INTEGER_COLUMNS
    and column not in FLOAT_COLUMNS
)

# Empreintes necessaires a la verification d'integrite.
SHA256_COLUMNS = (
    "image_sha256",
    "roi_sha256",
    "context_sha256",
    "mining_report_sha256",
    "manifest_sha256",
    "predictions_sha256",
)

# Categories utilisables pour la classification.
SUPPORTED_CATEGORIES = frozenset({
    NegativeCategory.SMOKE.value,
    *(
        category.value
        for category in HARD_NEGATIVE_CATEGORIES
    ),
})


# =====================================================
# 3. Politique de selection des features
# =====================================================

# Variables geometriques et score du detecteur.
# Elles sont disponibles au moment de l'inference.
DETECTOR_FEATURE_COLUMNS = (
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
)

# Variables interdites comme entrees du modele.
# Certaines revelent directement le label et d'autres
# peuvent introduire des biais ou du data leakage.
FORBIDDEN_MODEL_FEATURE_COLUMNS = frozenset({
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
    "relative_seconds",
    "context_ratio",
    "mining_report_sha256",
    "manifest_sha256",
    "predictions_sha256",
})


# =====================================================
# 4. Structure du dataset charge
# =====================================================

@dataclass(frozen=True)
class LoadedVerifiedDataset:
    """Representer un dataset M4 charge et valide."""

    root: Path

    train: pd.DataFrame

    val: pd.DataFrame

    report: dict

    loader_version: str = DATASET_LOADER_VERSION

    @property
    def total_examples(self) -> int:
        """Retourner le nombre total d'exemples."""

        return len(self.train) + len(self.val)

    @property
    def train_count(self) -> int:
        """Retourner le nombre d'exemples TRAIN."""

        return len(self.train)

    @property
    def val_count(self) -> int:
        """Retourner le nombre d'exemples VAL."""

        return len(self.val)

    @property
    def is_empty(self) -> bool:
        """Indiquer si le dataset ne contient aucun exemple."""

        return self.total_examples == 0

    @property
    def has_both_classes(self) -> bool:
        """Verifier la presence des deux classes par split."""

        expected_labels = {
            HARD_NEGATIVE_LABEL,
            SMOKE_LABEL,
        }

        train_labels = set(
            self.train["binary_label"].tolist()
        )

        val_labels = set(
            self.val["binary_label"].tolist()
        )

        return (
            train_labels == expected_labels
            and val_labels == expected_labels
        )

    def get_partition(
        self,
        split: DatasetSplit,
    ) -> pd.DataFrame:
        """Retourner une copie de la partition demandee."""

        if not isinstance(split, DatasetSplit):
            raise TypeError(
                "Expected a DatasetSplit."
            )

        if split == DatasetSplit.TRAIN:

            return self.train.copy(deep=True)

        if split == DatasetSplit.VAL:

            return self.val.copy(deep=True)

        raise ValueError(
            "Only TRAIN and VAL partitions are available."
        )


# =====================================================
# 5. Structure des images chargees
# =====================================================

@dataclass(frozen=True)
class LoadedCandidateImages:
    """Representer les entrees visuelles d'un candidat."""

    candidate_id: str

    roi: np.ndarray

    context: np.ndarray

    @property
    def roi_shape(self) -> tuple[int, ...]:
        """Retourner les dimensions de la ROI."""

        return self.roi.shape

    @property
    def context_shape(self) -> tuple[int, ...]:
        """Retourner les dimensions du contexte."""

        return self.context.shape

# =====================================================
# 6. Validation des chemins et lecture des fichiers
# =====================================================

def validate_dataset_root(
    dataset_root: str | Path,
) -> Path:
    """Verifier la racine du dataset sans modifier les fichiers."""

    if not isinstance(dataset_root, (str, Path)):
        raise TypeError(
            "Expected a dataset directory path."
        )

    root = Path(dataset_root).absolute()

    # Verifier les repertoires parents et la racine.
    for path in (*reversed(root.parents), root):

        if not path.exists():
            raise FileNotFoundError(
                f"Missing dataset directory: {path}"
            )

        reject_link_or_reparse_point(path)

        if not path.is_dir():
            raise ValueError(
                f"Expected a directory: {path}"
            )

    return root.resolve(strict=True)


def read_dataset_file(
    dataset_root: Path,
    relative_path: str,
    max_bytes: int,
) -> bytes:
    """Lire un fichier du dataset avec des limites de securite."""

    validate_text(
        relative_path,
        "relative_path",
    )

    relative = Path(relative_path)

    # Refuser les chemins absolus et les traversals.
    if (
        relative.is_absolute()
        or relative.drive
        or relative.root
        or ".." in relative.parts
        or "\\" in relative_path
    ):
        raise ValueError(
            "Invalid relative dataset path."
        )

    root = validate_dataset_root(dataset_root)

    file_path = root

    # Verifier chaque composant du chemin.
    for part in relative.parts:

        file_path = file_path / part

        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing dataset artifact: {file_path}"
            )

        reject_link_or_reparse_point(file_path)

    resolved_path = file_path.resolve(strict=True)

    if not resolved_path.is_relative_to(root):
        raise ValueError(
            "Dataset artifact escapes the root directory."
        )

    if not resolved_path.is_file():
        raise ValueError(
            "Expected a regular dataset file."
        )

    # Verifier la taille avant la lecture.
    if resolved_path.stat().st_size > max_bytes:
        raise ValueError(
            f"Dataset file exceeds size limit: {file_path}"
        )

    with resolved_path.open("rb") as file:
        content = file.read(max_bytes + 1)

    # Controler egalement la taille effectivement lue.
    if len(content) > max_bytes:
        raise ValueError(
            "Dataset file exceeds reading limit."
        )

    if not content:
        raise ValueError(
            "Empty dataset artifact."
        )

    return content


# =====================================================
# 7. Validation des identifiants
# =====================================================

def validate_dataset_identifier(
    value: str,
    prefix: str,
    hexadecimal_length: int,
    field_name: str,
) -> None:
    """Verifier les identifiants deterministes et persistants."""

    validate_text(value, field_name)

    suffix = value[len(prefix):]

    if (
        not value.startswith(prefix)
        or len(suffix) != hexadecimal_length
        or any(
            char not in "0123456789abcdef"
            for char in suffix
        )
    ):
        raise ValueError(
            f"Invalid identifier: {field_name}"
        )


# =====================================================
# 8. Conversion des variables numeriques
# =====================================================

def parse_integer_value(
    value: str,
    field_name: str,
) -> int:
    """Convertir une valeur entiere sans conversion implicite."""

    validate_text(value, field_name)

    try:
        result = int(value)

    except (TypeError, ValueError) as error:

        raise ValueError(
            f"Invalid integer value: {field_name}"
        ) from error

    # Refuser les representations non canoniques.
    if str(result) != value:
        raise ValueError(
            f"Non-canonical integer: {field_name}"
        )

    # Garantir la compatibilite avec Pandas int64.
    if not -(2 ** 63) <= result < 2 ** 63:
        raise ValueError(
            f"Integer outside int64 range: {field_name}"
        )

    return result


def parse_float_value(
    value: str,
    field_name: str,
) -> float:
    """Convertir une valeur numerique finie."""

    validate_text(value, field_name)

    try:
        result = float(value)

    except (TypeError, ValueError) as error:

        raise ValueError(
            f"Invalid floating-point value: {field_name}"
        ) from error

    # Interdire NaN et les valeurs infinies.
    if not math.isfinite(result):
        raise ValueError(
            f"Non-finite value: {field_name}"
        )

    return result


# =====================================================
# 9. Validation d'une observation du manifeste
# =====================================================

def parse_verified_manifest_row(
    raw_row: dict,
    expected_split: DatasetSplit,
) -> dict:
    """Valider et convertir une observation M4."""

    from src.false_alarms.annotation_contract import (
        validate_utc_timestamp,
    )

    from src.false_alarms.roi_extractor import (
        validate_context_ratio,
    )

    # Verifier la structure exacte de la ligne.
    if set(raw_row.keys()) != set(VERIFIED_MANIFEST_COLUMNS):
        raise ValueError(
            "Invalid verified manifest row."
        )

    row = {}

    # Conserver les variables textuelles.
    for column in STRING_COLUMNS:

        validate_text(
            raw_row[column],
            column,
        )

        row[column] = raw_row[column]

    # Convertir explicitement les variables entieres.
    for column in INTEGER_COLUMNS:

        row[column] = parse_integer_value(
            raw_row[column],
            column,
        )

    # Convertir explicitement les variables continues.
    for column in FLOAT_COLUMNS:

        row[column] = parse_float_value(
            raw_row[column],
            column,
        )

    # Verifier la version du dataset.
    if row["dataset_version"] != VERIFIED_DATASET_VERSION:
        raise ValueError(
            "Unsupported verified dataset version."
        )

    # Verifier les identifiants.
    validate_dataset_identifier(
        row["candidate_id"],
        "m4_",
        64,
        "candidate_id",
    )

    validate_dataset_identifier(
        row["annotation_id"],
        "ann_",
        32,
        "annotation_id",
    )

    validate_dataset_identifier(
        row["session_id"],
        "sess_",
        32,
        "session_id",
    )

    # Verifier le timestamp de l'annotation.
    validate_utc_timestamp(
        row["annotated_at_utc"]
    )

    # Verifier la partition.
    if expected_split not in ALLOWED_EXPORT_SPLITS:
        raise ValueError(
            "Unsupported dataset partition."
        )

    if row["split"] != expected_split.value:
        raise ValueError(
            "Manifest partition mismatch."
        )

    # Verifier la provenance et le statut humain.
    if row["prediction_source"] != "m2":
        raise ValueError(
            "Synthetic predictions are not allowed."
        )

    if row["review_status"] != ReviewStatus.VERIFIED.value:
        raise ValueError(
            "Unverified annotations are not allowed."
        )

    # Verifier la categorie humaine.
    if row["category"] not in SUPPORTED_CATEGORIES:
        raise ValueError(
            "Unsupported annotation category."
        )

    expected_label = (
        SMOKE_LABEL
        if row["category"] == NegativeCategory.SMOKE.value
        else HARD_NEGATIVE_LABEL
    )

    if row["binary_label"] != expected_label:
        raise ValueError(
            "Category and binary label mismatch."
        )

    # Verifier le score de confiance.
    if not 0.0 <= row["confidence"] <= 1.0:
        raise ValueError(
            "Confidence outside valid range."
        )

    # Verifier la geometrie minimale de la detection.
    if (
        row["x1"] < 0
        or row["y1"] < 0
        or row["x2"] <= row["x1"]
        or row["y2"] <= row["y1"]
    ):
        raise ValueError(
            "Invalid detection bounding box."
        )

    validate_context_ratio(
        row["context_ratio"]
    )

    # Verifier toutes les empreintes SHA-256.
    for column in SHA256_COLUMNS:

        validate_sha256(
            row[column],
            column,
        )

    # Verifier la structure des chemins PNG.
    class_directory = (
        "smoke"
        if expected_label == SMOKE_LABEL
        else "hard_negatives"
    )

    for image_type in ("roi", "context"):

        expected_path = (
            f"{expected_split.value}/"
            f"{class_directory}/"
            f"{row['candidate_id']}_{image_type}.png"
        )

        if row[f"{image_type}_path"] != expected_path:
            raise ValueError(
                f"Invalid {image_type} export path."
            )

    # Restaurer l'ordre officiel des colonnes.
    return {
        column: row[column]
        for column in VERIFIED_MANIFEST_COLUMNS
    }


# =====================================================
# 10. Chargement du manifeste CSV
# =====================================================

def load_verified_manifest(
    dataset_root: str | Path,
    split: DatasetSplit,
    expected_sha256: str | None = None,
) -> pd.DataFrame:
    """Charger et valider un manifeste TRAIN ou VAL."""

    from io import StringIO

    if not isinstance(split, DatasetSplit):
        raise TypeError(
            "Expected a DatasetSplit."
        )

    if split not in ALLOWED_EXPORT_SPLITS:
        raise ValueError(
            "Only TRAIN and VAL manifests are allowed."
        )

    root = validate_dataset_root(dataset_root)

    manifest_name = (
        TRAIN_MANIFEST_NAME
        if split == DatasetSplit.TRAIN
        else VAL_MANIFEST_NAME
    )

    # Lire les octets avant toute interpretation CSV.
    content = read_dataset_file(
        dataset_root=root,
        relative_path=manifest_name,
        max_bytes=MAX_MANIFEST_BYTES,
    )

    # Verifier le contenu par rapport au rapport JSON.
    if expected_sha256 is not None:

        validate_sha256(
            expected_sha256,
            "expected_sha256",
        )

        actual_sha256 = hashlib.sha256(
            content
        ).hexdigest()

        if actual_sha256 != expected_sha256:
            raise ValueError(
                "Manifest SHA-256 mismatch."
            )

    text = content.decode("utf-8")

    reader = csv.DictReader(
        StringIO(text, newline=""),
        strict=True,
    )

    # Refuser les colonnes manquantes ou supplementaires.
    if (
        tuple(reader.fieldnames or ())
        != VERIFIED_MANIFEST_COLUMNS
    ):
        raise ValueError(
            "Invalid verified manifest header."
        )

    rows = []

    candidate_ids = set()
    annotation_ids = set()
    exported_paths = set()

    # Valider chaque observation avant creation du DataFrame.
    for raw_row in reader:

        row = parse_verified_manifest_row(
            raw_row=raw_row,
            expected_split=split,
        )

        candidate_id = row["candidate_id"]

        annotation_id = row["annotation_id"]

        # Interdire les candidats dupliques.
        if candidate_id in candidate_ids:
            raise ValueError(
                f"Duplicate candidate: {candidate_id}"
            )

        candidate_ids.add(candidate_id)

        # Interdire les annotations dupliquees.
        if annotation_id in annotation_ids:
            raise ValueError(
                f"Duplicate annotation: {annotation_id}"
            )

        annotation_ids.add(annotation_id)

        # Interdire la reutilisation des chemins PNG.
        for field in ("roi_path", "context_path"):

            path = row[field]

            if path in exported_paths:
                raise ValueError(
                    f"Duplicate exported path: {path}"
                )

            exported_paths.add(path)

        rows.append(row)

    # Garantir un ordre deterministe.
    rows.sort(
        key=lambda row: row["candidate_id"]
    )

    # Construire le DataFrame meme pour un manifeste vide.
    dataframe = pd.DataFrame(
        rows,
        columns=VERIFIED_MANIFEST_COLUMNS,
    )

    # Appliquer explicitement les types Pandas.
    dtypes = {
        column: "string"
        for column in STRING_COLUMNS
    }

    dtypes.update({
        column: "int64"
        for column in INTEGER_COLUMNS
    })

    dtypes.update({
        column: "float64"
        for column in FLOAT_COLUMNS
    })

    dataframe = dataframe.astype(dtypes)

    return dataframe

# =====================================================
# 11. Lecture stricte du rapport JSON
# =====================================================

def reject_duplicate_json_keys(pairs: list) -> dict:
    """Refuser les cles JSON dupliquees."""

    result = {}

    for key, value in pairs:

        if key in result:
            raise ValueError(
                f"Duplicate JSON key: {key}"
            )

        result[key] = value

    return result


def reject_invalid_json_constant(value: str):
    """Refuser NaN et Infinity dans le rapport."""

    raise ValueError(
        f"Invalid JSON constant: {value}"
    )






# Interfaces de validation du format multirun V2.
from src.false_alarms.data_science.multirun_validation import (
    validate_multirun_registry,
    resolve_multirun_row_source,
    validate_multirun_dataset_provenance,
)


def is_multirun_report(report):
    """Identifier explicitement le format V2."""

    return report.get("dataset_version") == "2.0"


def resolve_dataset_row_source(row, report):
    """Retrouver la provenance V1 ou V2 d'une observation."""

    if is_multirun_report(report):

        return resolve_multirun_row_source(
            row,
            report,
        )

    # Refuser un format non reconnu.
    if report.get("dataset_version") != VERIFIED_DATASET_VERSION:

        raise ValueError(
            "Unsupported dataset report version."
        )

    return report["source_run"]


def resolve_dataset_prediction_source(report):
    """Identifier la source des predictions du dataset."""

    if is_multirun_report(report):

        registry = validate_multirun_registry(
            report
        )

        sources = {
            metadata["prediction_source"]
            for metadata in registry.values()
        }

        if sources != {"m2"}:

            raise ValueError(
                "Invalid multirun prediction sources."
            )

        return "m2"

    return report["source_run"]["prediction_source"]


def validate_conversion_provenance(report: dict) -> None:
    """
    Verifier les metadonnees de conversion du dataset.

    Ce controle valide la coherence du contrat declare.
    Il ne constitue pas une authentification independante
    du rapport de conversion original.
    """

    if not isinstance(report, dict):
        raise ValueError("Invalid dataset report.")

    # Le format V2 conserve une provenance par run.
    if is_multirun_report(report):

        validate_multirun_registry(report)

        return

    # Le contrat monorun V1 reste inchange.
    source_run = report.get("source_run")

    if not isinstance(source_run, dict):
        raise ValueError("Invalid source mining run.")

    prediction_source = source_run.get(
        "prediction_source"
    )

    conversion_hash = source_run.get(
        "conversion_report_sha256"
    )

    binding_verified = report.get(
        "conversion_binding_verified"
    )

    # Les exports M2 doivent conserver leur provenance.
    if prediction_source == "m2":

        if binding_verified is not True:
            raise ValueError(
                "Verified M2 conversion binding is required."
            )

        if conversion_hash is None:
            raise ValueError(
                "Missing conversion report SHA256."
            )

        validate_sha256(
            conversion_hash,
            "conversion_report_sha256",
        )

    # Les exports synthetiques restent exclus du train.
    elif prediction_source == "synthetic":

        if conversion_hash is not None:
            raise ValueError(
                "Synthetic dataset cannot bind M2 conversion."
            )

        if binding_verified is not False:
            raise ValueError(
                "Invalid synthetic conversion binding status."
            )

        if report.get("total_examples") != 0:
            raise ValueError(
                "Synthetic dataset must be empty."
            )

    else:

        raise ValueError(
            "Unknown prediction source."
        )


def load_dataset_report(
    dataset_root: str | Path,
) -> dict:
    """Charger et valider le rapport du dataset M4."""

    root = validate_dataset_root(dataset_root)

    # Lire le rapport avec une limite de taille.
    content = read_dataset_file(
        dataset_root=root,
        relative_path=DATASET_REPORT_NAME,
        max_bytes=MAX_REPORT_BYTES,
    )

    # Interdire les cles dupliquees et constantes invalides.
    report = json.loads(
        content.decode("utf-8"),
        object_pairs_hook=reject_duplicate_json_keys,
        parse_constant=reject_invalid_json_constant,
    )

    if not isinstance(report, dict):
        raise ValueError(
            "Dataset report must be a JSON object."
        )

    # Verifier les champs obligatoires.
    required_fields = {
        "dataset_version",
        "dataset_type",
        "prediction_source_policy",
        "review_status_policy",
        "annotation_policy",
        "allowed_splits",
        "test_partition_included",
        "synthetic_predictions_included",
        "binary_labels",
        "total_examples",
        "total_exported_png_files",
        "train",
        "val",
        "data_leakage_checks",
        "minimum_binary_class_coverage",
        "scientific_readiness",
        "manifest_hashes",
        "provenance",
        "requested_session_ids",
        "conversion_binding_verified",
        "export_status",
    }

    # Selectionner le contrat correspondant a la version.
    version = report.get("dataset_version")

    if version == VERIFIED_DATASET_VERSION:

        required_fields.add("source_run")

        if "source_runs" in report:

            raise ValueError(
                "Monorun report cannot contain source_runs."
            )

    elif version == "2.0":

        required_fields.update({
            "source_runs",
            "source_run_count",
            "examples_by_run",
            "manifest_schema_version",
            "provenance_mode",
            "model_weights_independently_verified",
        })

    else:

        raise ValueError(
            "Unsupported dataset report version."
        )

    missing_fields = required_fields - set(report)

    if missing_fields:
        raise ValueError(
            f"Missing dataset report fields: "
            f"{sorted(missing_fields)}"
        )

    # Verifier la version et les politiques d'export.
    expected_policies = {
        "dataset_version": version,
        "dataset_type": "human_verified_m2_candidates",
        "prediction_source_policy": "m2_only",
        "review_status_policy": "verified_only",
        "annotation_policy": "latest_revision_only",
    }

    for field, expected_value in expected_policies.items():

        if report[field] != expected_value:
            raise ValueError(
                f"Invalid dataset policy: {field}"
            )

    # Interdire toute partition supplementaire.
    if report["allowed_splits"] != ["train", "val"]:
        raise ValueError(
            "Invalid allowed dataset splits."
        )

    # Refuser explicitement TEST et SYNTHETIC.
    if report["test_partition_included"] is not False:
        raise ValueError(
            "TEST partition is not allowed."
        )

    if report["synthetic_predictions_included"] is not False:
        raise ValueError(
            "Synthetic examples are not allowed."
        )

    # Verifier la convention des classes binaires.
    expected_labels = {
        "hard_negative": HARD_NEGATIVE_LABEL,
        "smoke": SMOKE_LABEL,
    }

    labels = report["binary_labels"]

    if (
        not isinstance(labels, dict)
        or labels != expected_labels
        or any(
            type(value) is not int
            for value in labels.values()
        )
    ):
        raise ValueError(
            "Invalid binary label convention."
        )

    # Verifier les compteurs globaux.
    for field in (
        "total_examples",
        "total_exported_png_files",
    ):

        value = report[field]

        if type(value) is not int or value < 0:
            raise ValueError(
                f"Invalid report counter: {field}"
            )

    # Chaque candidat produit deux fichiers PNG.
    if (
        report["total_exported_png_files"]
        != 2 * report["total_examples"]
    ):
        raise ValueError(
            "Invalid exported PNG count."
        )

    # Verifier le statut de l'export.
    expected_status = (
        "empty"
        if report["total_examples"] == 0
        else "completed"
    )

    if report["export_status"] != expected_status:
        raise ValueError(
            "Dataset export status mismatch."
        )

    # Verifier les empreintes des deux manifestes.
    manifest_hashes = report["manifest_hashes"]

    if not isinstance(manifest_hashes, dict):
        raise ValueError(
            "Invalid manifest hashes."
        )

    if set(manifest_hashes) != {
        TRAIN_MANIFEST_NAME,
        VAL_MANIFEST_NAME,
    }:
        raise ValueError(
            "Unexpected manifest hash entries."
        )

    for name, sha256 in manifest_hashes.items():

        validate_sha256(
            sha256,
            name,
        )

    # Verifier les sessions demandees.
    session_ids = report["requested_session_ids"]

    if not isinstance(session_ids, list) or not session_ids:
        raise ValueError(
            "Missing annotation session identifiers."
        )

    for session_id in session_ids:

        validate_dataset_identifier(
            session_id,
            "sess_",
            32,
            "session_id",
        )

    if len(session_ids) != len(set(session_ids)):
        raise ValueError(
            "Duplicate requested annotation sessions."
        )

    # Verifier la provenance du run original.
    if is_multirun_report(report):

        validate_multirun_registry(report)

    else:

        source_run = report["source_run"]

        if not isinstance(source_run, dict):
            raise ValueError(
                "Invalid source mining run."
            )

        # Un export synthetique vide reste techniquement valide.
        if source_run["prediction_source"] not in (
            "m2",
            "synthetic",
        ):
            raise ValueError(
                "Unknown prediction source."
            )

        # Un dataset non vide doit provenir de M2.
        if (
            report["total_examples"] > 0
            and source_run["prediction_source"] != "m2"
        ):
            raise ValueError(
                "Non-empty dataset requires M2 predictions."
            )

        validate_text(
            source_run["model_version"],
            "model_version",
        )

        for field in (
            "mining_report_sha256",
            "manifest_sha256",
            "predictions_sha256",
        ):

            validate_sha256(
                source_run[field],
                field,
            )

        # Verifier la provenance de conversion avant
        # de retourner le rapport au pipeline Data Science.

    validate_conversion_provenance(report)

    return report


# =====================================================
# 12. Validation de la provenance des observations
# =====================================================

def validate_dataset_provenance(
    rows: list[dict],
    report: dict,
) -> None:
    """Verifier la provenance commune des observations."""

    # Le format V2 rattache chaque ligne a son run.
    if is_multirun_report(report):

        validate_multirun_dataset_provenance(
            rows,
            report,
        )

        return

    # Preserver les controles monorun historiques.
    source_run = report["source_run"]

    allowed_sessions = set(
        report["requested_session_ids"]
    )

    # Les observations doivent appartenir au meme run.
    provenance_fields = (
        "prediction_source",
        "model_version",
        "mining_report_sha256",
        "manifest_sha256",
        "predictions_sha256",
    )

    for row in rows:

        if row["session_id"] not in allowed_sessions:
            raise ValueError(
                "Unexpected annotation session."
            )

        for field in provenance_fields:

            if row[field] != source_run[field]:
                raise ValueError(
                    f"Dataset provenance mismatch: {field}"
                )

    # Recalculer les empreintes declarees dans le rapport.
    expected_provenance = {
        field: sorted({
            row[field]
            for row in rows
        })
        for field in (
            "mining_report_sha256",
            "manifest_sha256",
            "predictions_sha256",
        )
    }

    if report["provenance"] != expected_provenance:
        raise ValueError(
            "Dataset provenance summary mismatch."
        )


# =====================================================
# 13. Verification des statistiques du rapport
# =====================================================

def validate_dataset_report_statistics(
    train_rows: list[dict],
    val_rows: list[dict],
    report: dict,
) -> None:
    """Recalculer les statistiques depuis les manifestes."""

    # Reutiliser les fonctions du pipeline d'export.
    expected_train = summarize_verified_partition(
        train_rows
    )

    expected_val = summarize_verified_partition(
        val_rows
    )

    if report["train"] != expected_train:
        raise ValueError(
            "TRAIN statistics mismatch."
        )

    if report["val"] != expected_val:
        raise ValueError(
            "VAL statistics mismatch."
        )

    # Verifier le nombre total d'observations.
    total_examples = len(train_rows) + len(val_rows)

    if report["total_examples"] != total_examples:
        raise ValueError(
            "Total example count mismatch."
        )

    if report["total_exported_png_files"] != 2 * total_examples:
        raise ValueError(
            "Total PNG count mismatch."
        )

    # Recalculer la presence des deux classes.
    expected_class_coverage = (
        expected_train["both_binary_classes_present"]
        and expected_val["both_binary_classes_present"]
    )

    if (
        report["minimum_binary_class_coverage"]
        is not expected_class_coverage
    ):
        raise ValueError(
            "Binary class coverage mismatch."
        )

    # Recalculer les controles de leakage exact.
    expected_leakage = validate_cross_split_integrity(
        train_rows=train_rows,
        val_rows=val_rows,
    )

    if report["data_leakage_checks"] != expected_leakage:
        raise ValueError(
            "Data leakage report mismatch."
        )


# =====================================================
# 14. Chargement global des metadonnees du dataset
# =====================================================

def load_verified_dataset(
    dataset_root: str | Path = DEFAULT_DATASET_ROOT,
) -> LoadedVerifiedDataset:
    """Charger et verifier les metadonnees du dataset M4."""

    root = validate_dataset_root(dataset_root)

    # Charger le rapport avant les manifestes.
    report = load_dataset_report(root)

    manifest_hashes = report["manifest_hashes"]

    # Charger TRAIN avec verification obligatoire du hash.
    train = load_verified_manifest(
        dataset_root=root,
        split=DatasetSplit.TRAIN,
        expected_sha256=manifest_hashes[
            TRAIN_MANIFEST_NAME
        ],
    )

    # Charger VAL avec verification obligatoire du hash.
    val = load_verified_manifest(
        dataset_root=root,
        split=DatasetSplit.VAL,
        expected_sha256=manifest_hashes[
            VAL_MANIFEST_NAME
        ],
    )

    # Convertir les DataFrames en observations structurees.
    train_rows = train.to_dict(
        orient="records"
    )

    val_rows = val.to_dict(
        orient="records"
    )

    all_rows = train_rows + val_rows

    # Verifier la provenance de toutes les observations.
    validate_dataset_provenance(
        rows=all_rows,
        report=report,
    )

    # Recalculer les statistiques et les controles de fuite.
    validate_dataset_report_statistics(
        train_rows=train_rows,
        val_rows=val_rows,
        report=report,
    )

    # La validation physique des PNG sera ajoutee
    # dans la prochaine etape du Dataset Loader.

    return LoadedVerifiedDataset(
        root=root,
        train=train,
        val=val,
        report=report,
    )

# =====================================================
# 15. Chargement securise des images PNG
# =====================================================

def load_verified_png(
    dataset_root: str | Path,
    relative_path: str,
    expected_sha256: str,
) -> np.ndarray:
    """Charger une image PNG RGB apres validation."""

    from io import BytesIO
    import warnings

    from PIL import ImageFile

    # Verifier le format de l'empreinte attendue.
    validate_sha256(
        expected_sha256,
        "expected_sha256",
    )

    # Verifier l'extension du fichier.
    if Path(relative_path).suffix != ".png":
        raise ValueError(
            "Only PNG images are supported."
        )

    # Lire le contenu avec les controles de securite.
    content = read_dataset_file(
        dataset_root=Path(dataset_root),
        relative_path=relative_path,
        max_bytes=MAX_PNG_BYTES,
    )

    # Verifier l'integrite avant le decodage.
    actual_sha256 = hashlib.sha256(
        content
    ).hexdigest()

    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"PNG SHA-256 mismatch: {relative_path}"
        )

    # Refuser un contenu qui ne commence pas
    # par la signature officielle PNG.
    png_signature = b"\x89PNG\r\n\x1a\n"

    if not content.startswith(png_signature):
        raise ValueError(
            "Invalid PNG signature."
        )

    # Refuser le decodage permissif des images tronquees.
    if ImageFile.LOAD_TRUNCATED_IMAGES:
        raise RuntimeError(
            "Truncated image loading must be disabled."
        )

    with warnings.catch_warnings():

        # Transformer les avertissements de decompression
        # excessive en erreurs explicites.
        warnings.simplefilter(
            "error",
            Image.DecompressionBombWarning,
        )

        # Premiere ouverture : verifier le format
        # et l'integrite de la structure PNG.
        with Image.open(BytesIO(content)) as image:

            if image.format != "PNG":
                raise ValueError(
                    "Unexpected image format."
                )

            if image.mode != "RGB":
                raise ValueError(
                    "Expected an RGB PNG image."
                )

            if getattr(image, "n_frames", 1) != 1:
                raise ValueError(
                    "Animated PNG images are not allowed."
                )

            width, height = image.size

            if width <= 0 or height <= 0:
                raise ValueError(
                    "Invalid PNG dimensions."
                )

            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError(
                    "PNG pixel limit exceeded."
                )

            image.verify()

        # Deuxieme ouverture : decoder les pixels.
        with Image.open(BytesIO(content)) as image:

            image.load()

            # Convertir en tableau NumPy independant.
            array = np.array(
                image,
                dtype=np.uint8,
                copy=True,
            )

    # Verifier le contrat H x W x 3.
    if array.shape != (height, width, 3):
        raise ValueError(
            "Unexpected RGB array shape."
        )

    # Conserver les pixels originaux entre 0 et 255.
    if array.dtype != np.uint8:
        raise ValueError(
            "Unexpected RGB array dtype."
        )

    # Proteger contre les modifications accidentelles.
    array.setflags(write=False)

    return array


# =====================================================
# 16. Validation de la geometrie ROI et Context
# =====================================================

def validate_candidate_image_geometry(
    row: dict,
    roi: np.ndarray,
    context: np.ndarray,
) -> None:
    """Verifier la coherence geometrique des images."""

    # Les coordonnees originales sont arrondies
    # vers l'exterieur pendant l'extraction.
    expected_width = (
        math.ceil(row["x2"])
        - math.floor(row["x1"])
    )

    expected_height = (
        math.ceil(row["y2"])
        - math.floor(row["y1"])
    )

    expected_roi_shape = (
        expected_height,
        expected_width,
        3,
    )

    # Verifier la taille de la ROI exportee.
    if roi.shape != expected_roi_shape:
        raise ValueError(
            "ROI dimensions do not match the bounding box."
        )

    roi_height, roi_width, _ = roi.shape

    context_height, context_width, _ = context.shape

    # Le contexte doit contenir au minimum la ROI.
    if (
        context_height < roi_height
        or context_width < roi_width
    ):
        raise ValueError(
            "Context dimensions are smaller than ROI."
        )

    # Calculer les marges maximales autorisees.
    context_ratio = row["context_ratio"]

    horizontal_margin = math.ceil(
        roi_width * context_ratio
    )

    vertical_margin = math.ceil(
        roi_height * context_ratio
    )

    max_context_width = (
        roi_width + 2 * horizontal_margin
    )

    max_context_height = (
        roi_height + 2 * vertical_margin
    )

    # Le contexte peut etre tronque par les limites
    # de l'image originale, mais pas agrandi au-dela
    # des marges configurees.
    if (
        context_width > max_context_width
        or context_height > max_context_height
    ):
        raise ValueError(
            "Context exceeds the configured margin."
        )

    # Sans marge, les deux representations
    # doivent avoir exactement les memes pixels.
    if context_ratio == 0:

        if not np.array_equal(roi, context):
            raise ValueError(
                "Zero-margin context must equal ROI."
            )


# =====================================================
# 17. Chargement des images d'un candidat
# =====================================================

def load_candidate_images(
    dataset: LoadedVerifiedDataset,
    candidate_id: str,
    split: DatasetSplit,
) -> LoadedCandidateImages:
    """Charger la ROI et le contexte d'une observation."""

    if not isinstance(dataset, LoadedVerifiedDataset):
        raise TypeError(
            "Expected a LoadedVerifiedDataset."
        )

    # Verifier l'identifiant du candidat.
    validate_dataset_identifier(
        candidate_id,
        "m4_",
        64,
        "candidate_id",
    )

    if not isinstance(split, DatasetSplit):
        raise TypeError(
            "Expected a DatasetSplit."
        )

    # Selectionner uniquement une partition autorisee.
    if split == DatasetSplit.TRAIN:
        dataframe = dataset.train

    elif split == DatasetSplit.VAL:
        dataframe = dataset.val

    else:
        raise ValueError(
            "Only TRAIN and VAL images are available."
        )

    # Rechercher le candidat dans sa partition.
    matches = dataframe.loc[
        dataframe["candidate_id"] == candidate_id
    ]

    if len(matches) != 1:
        raise ValueError(
            "Expected exactly one matching candidate."
        )

    row = matches.iloc[0].to_dict()

    # Revalider les metadonnees avant utilisation.
    raw_row = {
        column: str(row[column])
        for column in VERIFIED_MANIFEST_COLUMNS
    }

    row = parse_verified_manifest_row(
        raw_row=raw_row,
        expected_split=split,
    )

    # Verifier la provenance du candidat.
    # Refuser une provenance devenue incoherente.
    validate_conversion_provenance(dataset.report)

    # Recuperer la provenance exacte de cette observation.
    source_run = resolve_dataset_row_source(
        row,
        dataset.report,
    )

    for field in (
        "prediction_source",
        "model_version",
        "mining_report_sha256",
        "manifest_sha256",
        "predictions_sha256",
    ):

        if row[field] != source_run[field]:
            raise ValueError(
                f"Candidate provenance mismatch: {field}"
            )

    if row["session_id"] not in (
        dataset.report["requested_session_ids"]
    ):
        raise ValueError(
            "Unexpected annotation session."
        )

    # Charger uniquement les deux images necessaires.
    roi = load_verified_png(
        dataset_root=dataset.root,
        relative_path=row["roi_path"],
        expected_sha256=row["roi_sha256"],
    )

    context = load_verified_png(
        dataset_root=dataset.root,
        relative_path=row["context_path"],
        expected_sha256=row["context_sha256"],
    )

    # Verifier la coherence des dimensions.
    validate_candidate_image_geometry(
        row=row,
        roi=roi,
        context=context,
    )

    return LoadedCandidateImages(
        candidate_id=candidate_id,
        roi=roi,
        context=context,
    )


# =====================================================
# 18. Audit physique de toutes les images
# =====================================================

def audit_dataset_images(
    dataset: LoadedVerifiedDataset,
) -> dict:
    """Auditer toutes les images sans les garder en memoire."""

    if not isinstance(dataset, LoadedVerifiedDataset):
        raise TypeError(
            "Expected a LoadedVerifiedDataset."
        )

    train_rows = dataset.train.to_dict(
        orient="records"
    )

    val_rows = dataset.val.to_dict(
        orient="records"
    )

    # Reutiliser les controles de separation et d'export.
    validate_cross_split_integrity(
        train_rows=train_rows,
        val_rows=val_rows,
    )

    verify_exported_dataset_files(
        rows=train_rows + val_rows,
        output_dir=dataset.root,
    )

    summary = {
        "status": "PASS",
        "train_examples_validated": 0,
        "val_examples_validated": 0,
        "roi_images_validated": 0,
        "context_images_validated": 0,
        "total_rgb_bytes_processed": 0,
    }

    # Charger les images une observation a la fois.
    for split, dataframe in (
        (DatasetSplit.TRAIN, dataset.train),
        (DatasetSplit.VAL, dataset.val),
    ):

        for candidate_id in dataframe["candidate_id"]:

            images = load_candidate_images(
                dataset=dataset,
                candidate_id=candidate_id,
                split=split,
            )

            summary[
                f"{split.value}_examples_validated"
            ] += 1

            summary["roi_images_validated"] += 1

            summary["context_images_validated"] += 1

            summary["total_rgb_bytes_processed"] += int(
                images.roi.nbytes
                + images.context.nbytes
            )

            # Liberer les references apres validation.
            del images

    # Un audit vide ne constitue pas une validation
    # scientifique d'un dataset d'entrainement.
    if dataset.is_empty:
        summary["status"] = "EMPTY"

    return summary

# =====================================================
# 19. Configuration de la qualite du dataset
# =====================================================

@dataclass(frozen=True)
class DatasetQualityRequirements:
    """Definir les conditions minimales avant entrainement."""

    # Seuils techniques minimaux, non optimises scientifiquement.
    min_train_examples: int = 2

    min_val_examples: int = 2

    min_examples_per_class: int = 1

    min_train_sequences: int = 2

    min_val_sequences: int = 2

    # Avertissement si une classe represente moins de 10 %.
    minority_class_warning_threshold: float = 0.10

    def __post_init__(self):
        """Verifier la configuration des exigences."""

        for field_name in (
            "min_train_examples",
            "min_val_examples",
            "min_examples_per_class",
            "min_train_sequences",
            "min_val_sequences",
        ):

            value = getattr(self, field_name)

            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"Invalid quality requirement: {field_name}"
                )

        threshold = self.minority_class_warning_threshold

        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or not 0 < threshold <= 0.5
        ):
            raise ValueError(
                "Invalid minority class warning threshold."
            )


# =====================================================
# 20. Controle de la qualite par partition
# =====================================================

def assess_partition_quality(
    dataframe: pd.DataFrame,
    split: DatasetSplit,
    requirements: DatasetQualityRequirements,
) -> dict:
    """Evaluer les conditions minimales d'une partition."""

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(
            "Expected a Pandas DataFrame."
        )

    if split not in ALLOWED_EXPORT_SPLITS:
        raise ValueError(
            "Unsupported dataset partition."
        )

    # Revalider les observations du DataFrame.
    rows = [
        parse_verified_manifest_row(
            raw_row={
                column: str(record[column])
                for column in VERIFIED_MANIFEST_COLUMNS
            },
            expected_split=split,
        )
        for record in dataframe.to_dict(orient="records")
    ]

    summary = summarize_verified_partition(rows)

    total_examples = summary["total_examples"]

    smoke_count = summary["smoke_examples"]

    negative_count = summary["hard_negative_examples"]

    unique_sequences = summary["unique_sequences"]

    blockers = []

    warnings = []

    # Selectionner les exigences selon la partition.
    if split == DatasetSplit.TRAIN:

        min_examples = requirements.min_train_examples

        min_sequences = requirements.min_train_sequences

    else:

        min_examples = requirements.min_val_examples

        min_sequences = requirements.min_val_sequences

    # Verifier le nombre total d'observations.
    if total_examples < min_examples:

        blockers.append(
            f"{split.value}: insufficient examples "
            f"({total_examples}/{min_examples})."
        )

    # Verifier la representation de chaque classe.
    for class_name, count in (
        ("smoke", smoke_count),
        ("hard_negative", negative_count),
    ):

        if count < requirements.min_examples_per_class:

            blockers.append(
                f"{split.value}: insufficient "
                f"{class_name} examples."
            )

    # Verifier la diversite minimale des sequences.
    if unique_sequences < min_sequences:

        blockers.append(
            f"{split.value}: insufficient unique sequences "
            f"({unique_sequences}/{min_sequences})."
        )

    minority_fraction = None

    imbalance_ratio = None

    if total_examples > 0:

        minority_count = min(
            smoke_count,
            negative_count,
        )

        majority_count = max(
            smoke_count,
            negative_count,
        )

        minority_fraction = (
            minority_count / total_examples
        )

        # Eviter une division par zero.
        if minority_count > 0:

            imbalance_ratio = (
                majority_count / minority_count
            )

        # Signaler un desequilibre important.
        if (
            minority_fraction
            < requirements.minority_class_warning_threshold
        ):

            warnings.append(
                f"{split.value}: severe class imbalance."
            )

    # Plusieurs candidats peuvent provenir
    # d'une seule image originale.
    if summary["unique_image_hashes"] < total_examples:

        warnings.append(
            f"{split.value}: multiple candidates "
            "share original image content."
        )

    return {
        "split": split.value,
        "statistics": summary,
        "minority_class_fraction": minority_fraction,
        "class_imbalance_ratio": imbalance_ratio,
        "minimum_requirements_met": not blockers,
        "blockers": blockers,
        "warnings": warnings,
    }


# =====================================================
# 21. Evaluation globale de la qualite
# =====================================================

def assess_dataset_quality(
    dataset: LoadedVerifiedDataset,
    requirements: DatasetQualityRequirements | None = None,
) -> dict:
    """Evaluer la qualite technique du dataset complet."""

    if not isinstance(dataset, LoadedVerifiedDataset):
        raise TypeError(
            "Expected a LoadedVerifiedDataset."
        )

    if requirements is None:

        requirements = DatasetQualityRequirements()

    if not isinstance(
        requirements,
        DatasetQualityRequirements,
    ):
        raise TypeError(
            "Invalid dataset quality requirements."
        )

    # Recalculer les statistiques des deux partitions.
    train_quality = assess_partition_quality(
        dataframe=dataset.train,
        split=DatasetSplit.TRAIN,
        requirements=requirements,
    )

    val_quality = assess_partition_quality(
        dataframe=dataset.val,
        split=DatasetSplit.VAL,
        requirements=requirements,
    )

    blockers = (
        train_quality["blockers"]
        + val_quality["blockers"]
    )

    warnings = (
        train_quality["warnings"]
        + val_quality["warnings"]
    )

    # Un dataset synthetique ne peut pas etre entraine.
    # Evaluer la source commune des predictions V1/V2.
    try:

        prediction_source = (
            resolve_dataset_prediction_source(
                dataset.report
            )
        )

    except (ValueError, TypeError, KeyError) as exc:

        blockers.append(
            f"Invalid prediction provenance: {exc}"
        )

    else:

        if prediction_source != "m2":

            blockers.append(
                "Actual M2 prediction provenance is required."
            )

    # Revalider les metadonnees de conversion.
    # Un rapport modifie ne doit pas permettre le train.
    try:
        validate_conversion_provenance(dataset.report)

    except (ValueError, TypeError) as exc:

        blockers.append(
            f"Invalid conversion provenance: {exc}"
        )

    if dataset.is_empty:

        blockers.append(
            "The verified dataset is empty."
        )

    # Rappeler les controles scientifiques restants.
    warnings.extend([
        "Near-duplicate audit is required.",
        "Multi-day wildfire event audit is required.",
        "Scientific sample sufficiency is not established.",
    ])

    return {
        "status": (
            "BLOCKED"
            if blockers
            else "MINIMUM_REQUIREMENTS_MET"
        ),
        "total_examples": dataset.total_examples,
        "train": train_quality,
        "val": val_quality,
        "minimum_requirements_met": not blockers,
        "scientific_readiness": "not_assessed",
        "blockers": blockers,
        "warnings": warnings,
    }


# =====================================================
# 22. Validation technique avant entrainement
# =====================================================

def require_training_readiness(
    dataset: LoadedVerifiedDataset,
    requirements: DatasetQualityRequirements | None = None,
) -> dict:
    """Bloquer un dataset techniquement non admissible."""

    if not isinstance(dataset, LoadedVerifiedDataset):
        raise TypeError(
            "Expected a LoadedVerifiedDataset."
        )

    # Recharger les artefacts pour verifier leur integrite
    # et detecter une modification des metadonnees.
    refreshed = load_verified_dataset(
        dataset_root=dataset.root
    )

    if (
        not dataset.train.equals(refreshed.train)
        or not dataset.val.equals(refreshed.val)
        or dataset.report != refreshed.report
    ):
        raise ValueError(
            "Dataset metadata changed after loading."
        )

    # Evaluer les conditions minimales.
    quality = assess_dataset_quality(
        dataset=refreshed,
        requirements=requirements,
    )

    if not quality["minimum_requirements_met"]:

        details = "; ".join(
            quality["blockers"]
        )

        raise ValueError(
            f"Dataset is not ready for training: {details}"
        )

    # Auditer physiquement les images avant entrainement.
    image_audit = audit_dataset_images(
        refreshed
    )

    if image_audit["status"] != "PASS":
        raise ValueError(
            "Dataset image audit did not pass."
        )

    # Retourner un rapport de validation technique.
    # La validation scientifique reste independante.
    return {
        "status": "TECHNICAL_CHECKS_PASSED",
        "quality": quality,
        "image_audit": image_audit,
        "scientific_readiness": "not_assessed",
    }


# =====================================================
# 23. Protection contre le leakage dans les features
# =====================================================

def validate_model_feature_columns(
    columns: list[str] | tuple[str, ...],
) -> tuple[str, ...]:
    """Verifier les variables autorisees pour le modele."""

    if not isinstance(columns, (list, tuple)):
        raise TypeError(
            "Feature columns must be a list or tuple."
        )

    if not columns:
        raise ValueError(
            "At least one feature is required."
        )

    for column in columns:

        validate_text(
            column,
            "feature_column",
        )

    if len(columns) != len(set(columns)):
        raise ValueError(
            "Duplicate model feature columns."
        )

    # Refuser les labels et metadonnees sensibles.
    forbidden = (
        set(columns)
        & FORBIDDEN_MODEL_FEATURE_COLUMNS
    )

    if forbidden:

        raise ValueError(
            f"Forbidden model features: {sorted(forbidden)}"
        )

    # Appliquer une liste blanche stricte.
    # Les futures features visuelles seront enregistrees
    # explicitement dans le pipeline de feature engineering.
    unsupported = (
        set(columns)
        - set(DETECTOR_FEATURE_COLUMNS)
    )

    if unsupported:

        raise ValueError(
            f"Unregistered model features: "
            f"{sorted(unsupported)}"
        )

    return tuple(columns)
