
"""
Connecteur entre les livraisons M2 reelles et le pipeline M4.

Responsabilites :
- rattacher les predictions M2 aux images originales M1 ;
- verifier les partitions temporelles ;
- normaliser les coordonnees vers les pixels originaux ;
- conserver les scores produits par M2 ;
- documenter les images selectionnees et exclues ;
- garantir la tracabilite des fichiers sources et des exports.

Le connecteur ne produit aucune annotation humaine et
n'effectue aucun entrainement de modele.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile

from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.false_alarms.contract import DatasetSplit

from src.false_alarms.coordinate_transform import (
    BoundingBox,
    CoordinateFrame,
    CoordinateTransform,
    ImageDimensions,
    transform_boxes_to_original,
    validate_box_bounds,
)

from src.false_alarms.hard_negative_mining import (
    REQUIRED_PREDICTION_FIELDS,
    build_manifest_index,
    expected_split,
    load_manifest,
    validate_identifier,
)

from src.false_alarms.candidate_export import (
    compute_file_sha256,
)

from src.false_alarms.mining_pipeline import (
    create_source_snapshot,
)


# =========================================================
# 1. Constantes du connecteur
# =========================================================

CONNECTOR_VERSION = "1.0"

DEFAULT_CONNECTOR_OUTPUT_ROOT = Path(
    "data/processed/false_alarms/m2_normalized"
)

# Le jeu TEST est strictement interdit pendant la
# preparation des donnees destinees au mining M4.
ALLOWED_SPLITS = frozenset({
    DatasetSplit.TRAIN,
    DatasetSplit.VAL,
})

# Les dimensions sources doivent provenir d'une
# documentation ou de metadonnees M2 identifiables.
DIMENSION_METADATA_COLUMNS = frozenset({
    "sequence",
    "file",
    "source_width",
    "source_height",
})

# Colonnes du rapport detaille par image.
FRAME_PROVENANCE_COLUMNS = (
    "sequence",
    "file",
    "split",
    "offset",
    "status",
    "reason",
    "source_frame",
    "source_width",
    "source_height",
    "original_width",
    "original_height",
    "scale_x",
    "scale_y",
    "boxes_count",
    "image_sha256",
)

# Limites de protection pour les fichiers de livraison.
MAX_PREDICTIONS_BYTES = 256 * 1024 * 1024
MAX_MANIFEST_BYTES = 128 * 1024 * 1024
MAX_METADATA_BYTES = 128 * 1024 * 1024
MAX_DOCUMENT_BYTES = 8 * 1024 * 1024

# Limite appliquee a chaque ligne JSONL.
MAX_JSONL_LINE_BYTES = 4 * 1024 * 1024

# Format des images du dataset FIgLib.
FIGLIB_FILENAME_PATTERN = re.compile(
    r"^(?P<timestamp>\d+)_(?P<offset>[+-]\d+)\.jpg$"
)

SHA256_PATTERN = re.compile(r"^[a-f0-9]{64}$")


# =========================================================
# 2. Validation des valeurs communes
# =========================================================

def validate_nonempty_string(
    value: Any,
    name: str,
) -> str:
    """Verifier une chaine obligatoire."""

    if (
        not isinstance(value, str)
        or not value.strip()
        or value != value.strip()
    ):
        raise ValueError(f"Invalid {name}")

    return value


def validate_sha256(
    value: Any,
    name: str,
) -> str:
    """Verifier le format d'une empreinte SHA256."""

    if (
        not isinstance(value, str)
        or SHA256_PATTERN.fullmatch(value) is None
    ):
        raise ValueError(f"Invalid SHA256: {name}")

    return value


def validate_figlib_filename(
    filename: str,
    offset: int,
) -> str:
    """
    Verifier le nom de fichier FIgLib et son offset.

    L'offset encode dans le nom doit correspondre
    exactement a l'offset fourni par M2.
    """

    validate_identifier(filename, "filename")

    if type(offset) is not int:
        raise ValueError("Invalid frame offset")

    match = FIGLIB_FILENAME_PATTERN.fullmatch(
        filename
    )

    if match is None:
        raise ValueError(
            f"Invalid FIgLib filename: {filename}"
        )

    filename_offset = int(
        match.group("offset")
    )

    if filename_offset != offset:
        raise ValueError(
            f"Filename offset mismatch: {filename}"
        )

    return filename


# =========================================================
# 3. Contrat de provenance de la livraison M2
# =========================================================

@dataclass(frozen=True)
class M2DeliveryProvenance:
    """
    Informations declarees sur la livraison M2.

    La provenance doit etre rattachee a un document
    source identifie par son empreinte SHA256.

    Le contrat ne constitue pas, a lui seul, une
    verification independante de ces informations.
    """

    model_version: str

    model_sha256: str

    split: DatasetSplit

    source_frame: CoordinateFrame

    evidence_sha256: str

    direct_resize_verified: bool = False

    def __post_init__(self) -> None:

        validate_nonempty_string(
            self.model_version,
            "model_version",
        )

        validate_sha256(
            self.model_sha256,
            "model_sha256",
        )

        validate_sha256(
            self.evidence_sha256,
            "evidence_sha256",
        )

        # Refuser les partitions non reconnues.
        if not isinstance(
            self.split,
            DatasetSplit,
        ):
            raise TypeError(
                "split must be a DatasetSplit"
            )

        # Interdire le TEST dans le connecteur.
        if self.split not in ALLOWED_SPLITS:
            raise ValueError(
                "Test split is forbidden"
            )

        # Exiger un repere explicite.
        if not isinstance(
            self.source_frame,
            CoordinateFrame,
        ):
            raise TypeError(
                "Invalid coordinate frame"
            )

        # Refuser les statuts ambigus.
        if type(self.direct_resize_verified) is not bool:
            raise TypeError(
                "Invalid resize provenance status"
            )

        # Le repere redimensionne necessite
        # une provenance explicite.
        if (
            self.source_frame
            is CoordinateFrame.RESIZED

            and not self.direct_resize_verified
        ):
            raise ValueError(
                "Direct resize provenance is required"
            )

    def to_metadata(self) -> dict[str, Any]:
        """Exporter la provenance au format JSON."""

        return {
            "model_version": self.model_version,
            "model_sha256": self.model_sha256,
            "split": self.split.value,
            "source_frame": self.source_frame.value,
            "evidence_sha256": self.evidence_sha256,
            "direct_resize_verified": (
                self.direct_resize_verified
            ),
        }


# =========================================================
# 4. Configuration du connecteur
# =========================================================

@dataclass(frozen=True)
class ConnectorConfig:
    """
    Configuration explicite d'une normalisation M2.

    Une livraison est traitee pour une seule partition
    et un seul repere de coordonnees.

    Les dimensions redimensionnees ne sont jamais
    deduites automatiquement de la largeur originale.
    """

    provenance: M2DeliveryProvenance

    image_root: Path

    # Dimensions communes declarees pour toute la livraison.
    # Exemple : VAL 3072 x 2048.
    declared_source_dimensions: (
        ImageDimensions | None
    ) = None

    # Autoriser un sous-ensemble local documente.
    allow_missing_images: bool = False

    def __post_init__(self) -> None:

        if not isinstance(
            self.provenance,
            M2DeliveryProvenance,
        ):
            raise TypeError(
                "Invalid delivery provenance"
            )

        if not isinstance(
            self.image_root,
            Path,
        ):
            raise TypeError(
                "image_root must be a Path"
            )

        if (
            self.declared_source_dimensions is not None

            and not isinstance(
                self.declared_source_dimensions,
                ImageDimensions,
            )
        ):
            raise TypeError(
                "Invalid declared source dimensions"
            )

        if type(self.allow_missing_images) is not bool:
            raise TypeError(
                "allow_missing_images must be a boolean"
            )

        # Pour le pool redimensionne, exiger une
        # metadata par image plutot qu'une resolution
        # globale pouvant masquer des tailles variables.
        if (
            self.provenance.source_frame
            is CoordinateFrame.RESIZED

            and self.declared_source_dimensions is not None
        ):
            raise ValueError(
                "Resized predictions require "
                "per-image source dimensions"
            )


# =========================================================
# 5. Statistiques de normalisation
# =========================================================

@dataclass
class ConnectorReport:
    """
    Compteurs permettant de verifier la conservation
    des images et des boxes pendant la normalisation.

    Aucun seuil de confiance n'est applique ici.
    """

    frames_seen: int = 0

    frames_selected: int = 0

    frames_excluded: int = 0

    frames_missing_from_manifest: int = 0

    frames_missing_physical_image: int = 0

    frames_without_boxes: int = 0

    identity_frames: int = 0

    resized_frames: int = 0

    boxes_seen: int = 0

    boxes_selected: int = 0

    boxes_excluded: int = 0

    boxes_transformed: int = 0

    # Comptabiliser les raisons d'exclusion.
    exclusion_reasons: Counter = field(
        default_factory=Counter
    )

    # Comptabiliser les resolutions originales observees.
    original_resolutions: Counter = field(
        default_factory=Counter
    )

    # Comptabiliser les resolutions sources documentees.
    source_resolutions: Counter = field(
        default_factory=Counter
    )

    def validate_conservation(self) -> None:
        """
        Verifier qu'aucune image ou box n'a ete
        perdue silencieusement.
        """

        if self.frames_seen != (
            self.frames_selected
            + self.frames_excluded
        ):
            raise RuntimeError(
                "Frame conservation failed"
            )

        if self.boxes_seen != (
            self.boxes_selected
            + self.boxes_excluded
        ):
            raise RuntimeError(
                "Box conservation failed"
            )

        if self.frames_selected != (
            self.identity_frames
            + self.resized_frames
        ):
            raise RuntimeError(
                "Coordinate frame conservation failed"
            )

        if self.frames_excluded != (
            self.frames_missing_from_manifest
            + self.frames_missing_physical_image
        ):
            raise RuntimeError(
                "Excluded frame conservation failed"
            )

        if self.frames_excluded != sum(
            self.exclusion_reasons.values()
        ):
            raise RuntimeError(
                "Exclusion reason conservation failed"
            )

        if not (
            0 <= self.boxes_transformed
            <= self.boxes_selected
        ):
            raise RuntimeError(
                "Invalid transformed box count"
            )

        if self.frames_selected != sum(
            self.original_resolutions.values()
        ):
            raise RuntimeError(
                "Original resolution conservation failed"
            )

        if self.frames_selected != sum(
            self.source_resolutions.values()
        ):
            raise RuntimeError(
                "Source resolution conservation failed"
            )

    def to_dict(self) -> dict[str, Any]:
        """Produire un rapport serialisable en JSON."""

        return {
            "frames_seen": self.frames_seen,
            "frames_selected": self.frames_selected,
            "frames_excluded": self.frames_excluded,

            "frames_missing_from_manifest": (
                self.frames_missing_from_manifest
            ),

            "frames_missing_physical_image": (
                self.frames_missing_physical_image
            ),

            "frames_without_boxes": (
                self.frames_without_boxes
            ),

            "identity_frames": self.identity_frames,
            "resized_frames": self.resized_frames,

            "boxes_seen": self.boxes_seen,
            "boxes_selected": self.boxes_selected,
            "boxes_excluded": self.boxes_excluded,
            "boxes_transformed": self.boxes_transformed,

            "exclusion_reasons": dict(
                self.exclusion_reasons
            ),

            "original_resolutions": dict(
                self.original_resolutions
            ),

            "source_resolutions": dict(
                self.source_resolutions
            ),

            "confidence_threshold_applied": False,
            "confidence_scores_modified": False,
            "human_labels_created": False,
        }


# =========================================================
# 6. Resultat de la normalisation
# =========================================================

@dataclass
class ConnectorResult:
    """
    Resultat intermediaire de la normalisation.

    Les predictions produites restent compatibles
    avec le format JSONL du pipeline M4 existant.
    """

    selected_manifest_rows: list[
        dict[str, Any]
    ] = field(default_factory=list)

    normalized_predictions: list[
        dict[str, Any]
    ] = field(default_factory=list)

    frame_provenance: list[
        dict[str, Any]
    ] = field(default_factory=list)

    report: ConnectorReport = field(
        default_factory=ConnectorReport
    )

# =========================================================
# 7. Lecture securisee des sources M2
# =========================================================

from io import BytesIO

from PIL import Image

from src.false_alarms.roi_extractor import (
    reject_link_or_reparse_point,
)


# Limites de protection des images originales.
MAX_CONNECTOR_IMAGE_BYTES = 50 * 1024 * 1024
MAX_CONNECTOR_IMAGE_PIXELS = 40_000_000


def validate_input_file(
    path: str | Path,
    max_bytes: int,
) -> Path:
    """
    Verifier un fichier source avant sa lecture.

    Refuser les liens, les fichiers absents, les fichiers
    vides et les fichiers depassant la limite autorisee.
    """

    path = Path(path).absolute()

    # Verifier le chemin et ses repertoires parents.
    for component in reversed(
        [path, *path.parents]
    ):
        reject_link_or_reparse_point(component)

    if not path.is_file():
        raise FileNotFoundError(path)

    size = path.stat().st_size

    if size <= 0:
        raise ValueError(
            f"Empty input file: {path}"
        )

    if size > max_bytes:
        raise ValueError(
            f"Input file exceeds size limit: {path}"
        )

    return path


def reject_duplicate_json_keys(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    """
    Refuser les cles JSON dupliquees.

    Le parseur JSON standard conserve normalement
    la derniere valeur d'une cle dupliquee.
    """

    result = {}

    for key, value in pairs:

        if key in result:
            raise ValueError(
                f"Duplicate JSON key: {key}"
            )

        result[key] = value

    return result


def reject_json_constant(value: str) -> None:
    """Refuser NaN et Infinity dans les sources JSON."""

    raise ValueError(
        f"Invalid JSON numeric constant: {value}"
    )


def read_connector_predictions(
    path: str | Path,
):
    """
    Lire les predictions M2 progressivement.

    Chaque ligne est limitee en taille et doit contenir
    un objet JSON valide sans cle dupliquee.
    """

    path = validate_input_file(
        path,
        MAX_PREDICTIONS_BYTES,
    )

    with path.open("rb") as stream:

        line_number = 0
        total_bytes = 0

        while True:

            raw_line = stream.readline(
                MAX_JSONL_LINE_BYTES + 1
            )

            if not raw_line:
                break

            line_number += 1
            total_bytes += len(raw_line)

            if total_bytes > MAX_PREDICTIONS_BYTES:
                raise ValueError(
                    "Prediction file exceeds size limit"
                )

            if len(raw_line) > MAX_JSONL_LINE_BYTES:
                raise ValueError(
                    f"JSONL line too large: {line_number}"
                )

            # Ignorer uniquement les lignes vides.
            if not raw_line.strip():
                continue

            try:

                record = json.loads(
                    raw_line.decode("utf-8"),

                    object_pairs_hook=(
                        reject_duplicate_json_keys
                    ),

                    parse_constant=(
                        reject_json_constant
                    ),
                )

            except (
                ValueError,
                UnicodeError,
                RecursionError,
            ) as exc:

                raise ValueError(
                    f"Invalid JSONL at line {line_number}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Invalid prediction record: "
                    f"line {line_number}"
                )

            yield record


# =========================================================
# 8. Chargement des dimensions sources M2
# =========================================================

def parse_positive_dimension(
    value: str,
    name: str,
) -> int:
    """Convertir strictement une dimension CSV."""

    if (
        not isinstance(value, str)
        or re.fullmatch(r"[1-9][0-9]*", value) is None
    ):
        raise ValueError(
            f"Invalid dimension: {name}"
        )

    dimension = int(value)

    if dimension > MAX_CONNECTOR_IMAGE_PIXELS:
        raise ValueError(
            f"Dimension exceeds limit: {name}"
        )

    return dimension


def load_source_dimensions(
    metadata_path: str | Path,
) -> dict[tuple[str, str], ImageDimensions]:
    """
    Charger les dimensions du repere M2 par image.

    Format CSV attendu :
        sequence,file,source_width,source_height

    Ce fichier doit etre construit a partir de
    metadonnees M2 documentees et non de suppositions.
    """

    metadata_path = validate_input_file(
        metadata_path,
        MAX_METADATA_BYTES,
    )

    dataframe = pd.read_csv(
        metadata_path,
        dtype=str,
        keep_default_na=False,
    )

    missing = (
        DIMENSION_METADATA_COLUMNS
        - set(dataframe.columns)
    )

    if missing:
        raise ValueError(
            f"Missing dimension metadata columns: "
            f"{sorted(missing)}"
        )

    if dataframe.empty:
        raise ValueError(
            "Empty source dimension metadata"
        )

    dimensions_index = {}

    for row in dataframe.to_dict(
        orient="records"
    ):

        sequence = validate_identifier(
            row["sequence"],
            "sequence",
        )

        filename = validate_identifier(
            row["file"],
            "file",
        )

        # Interdire les metadonnees TEST.
        if expected_split(sequence) == "test":
            raise ValueError(
                f"Test dimension metadata forbidden: "
                f"{sequence}"
            )

        match = FIGLIB_FILENAME_PATTERN.fullmatch(
            filename
        )

        if match is None:
            raise ValueError(
                f"Invalid metadata filename: {filename}"
            )

        key = (sequence, filename)

        if key in dimensions_index:
            raise ValueError(
                f"Duplicate dimension metadata: {key}"
            )

        width = parse_positive_dimension(
            row["source_width"],
            "source_width",
        )

        height = parse_positive_dimension(
            row["source_height"],
            "source_height",
        )

        dimensions = ImageDimensions(
            width,
            height,
        )

        if (
            dimensions.area
            > MAX_CONNECTOR_IMAGE_PIXELS
        ):
            raise ValueError(
                f"Source image exceeds pixel limit: {key}"
            )

        dimensions_index[key] = dimensions

    return dimensions_index


def resolve_source_dimensions(
    key: tuple[str, str],
    config: ConnectorConfig,
    dimensions_index: Mapping[
        tuple[str, str],
        ImageDimensions,
    ],
) -> ImageDimensions:
    """
    Identifier les dimensions du repere source M2.

    Ne jamais estimer les dimensions manquantes
    a partir d'un facteur de redimensionnement.
    """

    per_image = dimensions_index.get(key)

    common = config.declared_source_dimensions

    # Si les deux sources sont disponibles,
    # elles doivent etre parfaitement coherentes.
    if per_image is not None and common is not None:

        if per_image != common:
            raise ValueError(
                f"Conflicting source dimensions: {key}"
            )

    # Le pool redimensionne exige une valeur par image.
    if (
        config.provenance.source_frame
        is CoordinateFrame.RESIZED
    ):

        if per_image is None:
            raise ValueError(
                f"Missing resized dimensions: {key}"
            )

        dimensions = per_image

    elif per_image is not None:
        dimensions = per_image

    elif common is not None:
        dimensions = common

    else:
        raise ValueError(
            f"Missing source dimensions: {key}"
        )

    if not isinstance(
        dimensions,
        ImageDimensions,
    ):
        raise TypeError(
            f"Invalid source dimension object: {key}"
        )

    if (
        dimensions.area
        > MAX_CONNECTOR_IMAGE_PIXELS
    ):
        raise ValueError(
            f"Source dimensions exceed pixel limit: {key}"
        )

    return dimensions


# =========================================================
# 9. Verification physique des images originales
# =========================================================

@dataclass(frozen=True)
class ConnectorVerifiedImage:
    """
    Informations obtenues directement depuis une
    image originale disponible sur le disque.
    """

    dimensions: ImageDimensions

    sha256: str

    size_bytes: int


def resolve_original_image_path(
    image_root: Path,
    sequence: str,
    filename: str,
) -> Path:
    """
    Construire le chemin canonique de l'image M1.

    Les identifiants doivent rester des noms simples.
    Les liens symboliques et points de reanalyse
    Windows ne sont pas autorises.
    """

    validate_identifier(
        sequence,
        "sequence",
    )

    validate_identifier(
        filename,
        "filename",
    )

    root = image_root.absolute()

    # Verifier tous les composants du repertoire racine.
    for component in reversed(
        [root, *root.parents]
    ):
        reject_link_or_reparse_point(component)

    if not root.is_dir():
        raise NotADirectoryError(root)

    sequence_directory = root / sequence

    image_path = sequence_directory / filename

    for component in (
        sequence_directory,
        image_path,
    ):

        # lexists detecte egalement les liens casses.
        if os.path.lexists(component):
            reject_link_or_reparse_point(
                component
            )

    return image_path


def verify_original_image(
    image_path: Path,
    expected_dimensions: ImageDimensions,
) -> ConnectorVerifiedImage:
    """
    Verifier physiquement une image JPEG originale.

    Le SHA256 et les dimensions sont calcules depuis
    les memes octets afin de conserver leur coherence.
    """

    reject_link_or_reparse_point(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    with image_path.open("rb") as stream:

        image_bytes = stream.read(
            MAX_CONNECTOR_IMAGE_BYTES + 1
        )

    if (
        not image_bytes
        or len(image_bytes)
        > MAX_CONNECTOR_IMAGE_BYTES
    ):
        raise ValueError(
            f"Invalid image size: {image_path}"
        )

    # Verifier les marqueurs JPEG essentiels.
    if (
        not image_bytes.startswith(b"\xff\xd8")
        or not image_bytes.endswith(b"\xff\xd9")
    ):
        raise ValueError(
            f"Invalid JPEG markers: {image_path}"
        )

    image_hash = hashlib.sha256(
        image_bytes
    ).hexdigest()

    try:

        with Image.open(
            BytesIO(image_bytes)
        ) as image:

            if image.format != "JPEG":
                raise ValueError(
                    "Unexpected image format"
                )

            dimensions = ImageDimensions(
                image.width,
                image.height,
            )

            if (
                dimensions.area
                > MAX_CONNECTOR_IMAGE_PIXELS
            ):
                raise ValueError(
                    "Image exceeds pixel limit"
                )

            # Refuser une orientation EXIF qui pourrait
            # rendre ambigu le repere des coordonnees.
            orientation = image.getexif().get(
                274,
                1,
            )

            if orientation != 1:
                raise ValueError(
                    "Unsupported EXIF orientation"
                )

            # Verifier la structure du fichier.
            image.verify()

        # Decoder egalement les pixels pour detecter
        # les images tronquees ou non decodables.
        with Image.open(
            BytesIO(image_bytes)
        ) as image:

            image.load()

    except Exception as exc:

        raise ValueError(
            f"Invalid original image: {image_path}"
        ) from exc

    # Comparer les dimensions physiques au manifest M1.
    if dimensions != expected_dimensions:
        raise ValueError(
            f"Original dimension mismatch: "
            f"{image_path}; "
            f"expected={expected_dimensions.as_tuple()}; "
            f"actual={dimensions.as_tuple()}"
        )

    return ConnectorVerifiedImage(
        dimensions=dimensions,
        sha256=image_hash,
        size_bytes=len(image_bytes),
    )


# =========================================================
# 10. Validation d'un enregistrement M2
# =========================================================

def validate_prediction_frame(
    record: Mapping[str, Any],
    config: ConnectorConfig,
) -> tuple[str, str, int, bool]:
    """
    Valider l'identite et la partition d'une image M2.

    Le proxy smoke est uniquement temporel.
    Il ne represente pas une annotation humaine.
    """

    if not isinstance(record, Mapping):
        raise ValueError(
            "Invalid prediction record"
        )

    missing = (
        REQUIRED_PREDICTION_FIELDS
        - set(record)
    )

    if missing:
        raise ValueError(
            f"Missing prediction fields: "
            f"{sorted(missing)}"
        )

    sequence = validate_identifier(
        record["sequence"],
        "sequence",
    )

    filename = validate_identifier(
        record["file"],
        "file",
    )

    offset = record["offset"]

    if type(offset) is not int:
        raise ValueError(
            "Invalid prediction offset"
        )

    validate_figlib_filename(
        filename,
        offset,
    )

    split = DatasetSplit(
        expected_split(sequence)
    )

    if split not in ALLOWED_SPLITS:
        raise ValueError(
            f"Test prediction forbidden: {sequence}"
        )

    if split != config.provenance.split:
        raise ValueError(
            f"Unexpected prediction partition: "
            f"{sequence}"
        )

    smoke = record["smoke"]

    if type(smoke) is not bool:
        raise ValueError(
            "Invalid temporal smoke proxy"
        )

    if smoke != (offset >= 0):
        raise ValueError(
            f"Inconsistent temporal proxy: "
            f"{sequence}/{filename}"
        )

    return sequence, filename, offset, smoke


def validate_prediction_boxes(
    raw_boxes: Any,
    dimensions: ImageDimensions,
) -> tuple[BoundingBox, ...]:
    """
    Valider toutes les boxes dans leur repere source.

    Aucun seuil de confiance n'est applique.
    Meme une box destinee a une image non disponible
    doit etre valide avant son exclusion.
    """

    if not isinstance(raw_boxes, list):
        raise ValueError(
            "Invalid boxes collection"
        )

    boxes = []
    seen = set()

    for raw_box in raw_boxes:

        if not isinstance(raw_box, list):
            raise ValueError(
                "M2 box must be a JSON array"
            )

        box = BoundingBox.from_sequence(
            raw_box
        )

        validate_box_bounds(
            box,
            dimensions,
        )

        identity = box.as_tuple()

        if identity in seen:
            raise ValueError(
                "Duplicate source detection box"
            )

        seen.add(identity)

        boxes.append(box)

    return tuple(boxes)


# =========================================================
# 11. Construction de la provenance par image
# =========================================================

def build_frame_provenance(
    sequence: str,
    filename: str,
    offset: int,
    config: ConnectorConfig,
    source_dimensions: ImageDimensions,
    boxes_count: int,
    *,
    status: str,
    reason: str = "",
    verified_image: ConnectorVerifiedImage | None = None,
    transform: CoordinateTransform | None = None,
) -> dict[str, Any]:
    """
    Construire une ligne de provenance.

    Les dimensions originales physiques et le hash
    restent vides si l'image n'a pas ete verifiee.
    """

    return {
        "sequence": sequence,

        "file": filename,

        "split": config.provenance.split.value,

        "offset": offset,

        "status": status,

        "reason": reason,

        "source_frame": (
            config.provenance.source_frame.value
        ),

        "source_width": source_dimensions.width,

        "source_height": source_dimensions.height,

        "original_width": (
            verified_image.dimensions.width
            if verified_image is not None
            else None
        ),

        "original_height": (
            verified_image.dimensions.height
            if verified_image is not None
            else None
        ),

        "scale_x": (
            transform.scale_x
            if transform is not None
            else None
        ),

        "scale_y": (
            transform.scale_y
            if transform is not None
            else None
        ),

        "boxes_count": boxes_count,

        "image_sha256": (
            verified_image.sha256
            if verified_image is not None
            else None
        ),
    }


def register_excluded_frame(
    result: ConnectorResult,
    provenance: dict[str, Any],
) -> None:
    """Comptabiliser explicitement une image exclue."""

    reason = provenance["reason"]

    if reason == "missing_from_manifest":

        result.report.frames_missing_from_manifest += 1

    elif reason == "missing_physical_image":

        result.report.frames_missing_physical_image += 1

    else:
        raise ValueError(
            f"Unknown exclusion reason: {reason}"
        )

    result.report.frames_excluded += 1

    result.report.boxes_excluded += (
        provenance["boxes_count"]
    )

    result.report.exclusion_reasons[reason] += 1

    result.frame_provenance.append(
        provenance
    )


# =========================================================
# 12. Normalisation principale M2 vers M4
# =========================================================

def normalize_m2_predictions(
    manifest: pd.DataFrame,
    predictions,
    config: ConnectorConfig,
    source_dimensions_index: Mapping[
        tuple[str, str],
        ImageDimensions,
    ] | None = None,
) -> ConnectorResult:
    """
    Normaliser les predictions M2 vers les pixels
    originaux des images M1 physiquement disponibles.

    Garanties :
    - aucune prediction TEST ;
    - validation avant toute exclusion ;
    - correspondance exacte M1/M2 ;
    - conservation des scores M2 ;
    - aucune annotation automatique.
    """

    if not isinstance(
        config,
        ConnectorConfig,
    ):
        raise TypeError(
            "Invalid connector configuration"
        )

    if source_dimensions_index is None:
        source_dimensions_index = {}

    if not isinstance(
        source_dimensions_index,
        Mapping,
    ):
        raise TypeError(
            "Invalid dimension metadata index"
        )

    # Verifier la racine des images meme si aucune
    # prediction ne correspond au manifest local.
    image_root = config.image_root.absolute()

    for component in reversed(
        [image_root, *image_root.parents]
    ):
        reject_link_or_reparse_point(component)

    if not image_root.is_dir():
        raise NotADirectoryError(image_root)

    # Reutiliser les validations M1 existantes.
    manifest_index = build_manifest_index(
        manifest
    )

    result = ConnectorResult()

    seen_frames = set()

    for record in predictions:

        # ---------------------------------------------
        # A. Valider l'identite de l'image M2
        # ---------------------------------------------

        (
            sequence,
            filename,
            offset,
            smoke,
        ) = validate_prediction_frame(
            record,
            config,
        )

        key = (sequence, filename)

        if key in seen_frames:
            raise ValueError(
                f"Duplicate prediction frame: {key}"
            )

        seen_frames.add(key)

        result.report.frames_seen += 1

        # ---------------------------------------------
        # B. Valider les dimensions et les boxes M2
        # ---------------------------------------------

        source_dimensions = (
            resolve_source_dimensions(
                key,
                config,
                source_dimensions_index,
            )
        )

        boxes = validate_prediction_boxes(
            record["boxes"],
            source_dimensions,
        )

        boxes_count = len(boxes)

        result.report.boxes_seen += boxes_count

        if not boxes:
            result.report.frames_without_boxes += 1

        # ---------------------------------------------
        # C. Rattacher l'image au manifest local M1
        # ---------------------------------------------

        row = manifest_index.get(key)

        if row is None:

            if not config.allow_missing_images:
                raise ValueError(
                    f"Missing manifest image: {key}"
                )

            provenance = build_frame_provenance(
                sequence,
                filename,
                offset,
                config,
                source_dimensions,
                boxes_count,
                status="excluded",
                reason="missing_from_manifest",
            )

            register_excluded_frame(
                result,
                provenance,
            )

            continue

        # Verifier les metadonnees communes M1/M2.
        if row["relative_seconds"] != offset:
            raise ValueError(
                f"Manifest offset mismatch: {key}"
            )

        if (
            row["split"]
            != config.provenance.split.value
        ):
            raise ValueError(
                f"Manifest partition mismatch: {key}"
            )

        original_dimensions = ImageDimensions(
            int(row["width"]),
            int(row["height"]),
        )

        # ---------------------------------------------
        # D. Verifier le contrat de transformation
        # ---------------------------------------------

        transform = CoordinateTransform(
            source_frame=(
                config.provenance.source_frame
            ),

            source_dimensions=source_dimensions,

            original_dimensions=original_dimensions,

            direct_resize_verified=(
                config.provenance.direct_resize_verified
            ),
        )

        # ---------------------------------------------
        # E. Verifier physiquement l'image originale
        # ---------------------------------------------

        image_path = resolve_original_image_path(
            image_root,
            sequence,
            filename,
        )

        if not os.path.lexists(image_path):

            if not config.allow_missing_images:
                raise FileNotFoundError(
                    image_path
                )

            provenance = build_frame_provenance(
                sequence,
                filename,
                offset,
                config,
                source_dimensions,
                boxes_count,
                status="excluded",
                reason="missing_physical_image",
            )

            register_excluded_frame(
                result,
                provenance,
            )

            continue

        # Une image presente mais invalide doit
        # provoquer un rejet, et non une exclusion
        # silencieuse.
        verified_image = verify_original_image(
            image_path,
            original_dimensions,
        )

        # ---------------------------------------------
        # F. Normaliser les bounding boxes
        # ---------------------------------------------

        normalized_boxes = (
            transform_boxes_to_original(
                boxes,
                transform,
            )
        )

        # Verifier que la conversion n'a pas produit
        # de collisions numeriques entre les boxes.
        normalized_keys = {
            box.as_tuple()
            for box in normalized_boxes
        }

        if len(normalized_keys) != boxes_count:
            raise ValueError(
                f"Duplicate boxes after transform: {key}"
            )

        # Verifier la conservation des scores.
        for source_box, target_box in zip(
            boxes,
            normalized_boxes,
        ):

            if (
                source_box.confidence
                != target_box.confidence
            ):
                raise RuntimeError(
                    f"Confidence modified: {key}"
                )

        # ---------------------------------------------
        # G. Construire les donnees normalisees
        # ---------------------------------------------

        normalized_record = {
            "sequence": sequence,
            "file": filename,
            "offset": offset,
            "smoke": smoke,

            "boxes": [
                list(box.as_tuple())
                for box in normalized_boxes
            ],
        }

        result.normalized_predictions.append(
            normalized_record
        )

        result.selected_manifest_rows.append(
            dict(row)
        )

        provenance = build_frame_provenance(
            sequence,
            filename,
            offset,
            config,
            source_dimensions,
            boxes_count,
            status="selected",
            verified_image=verified_image,
            transform=transform,
        )

        result.frame_provenance.append(
            provenance
        )

        # ---------------------------------------------
        # H. Mettre a jour les statistiques
        # ---------------------------------------------

        result.report.frames_selected += 1

        result.report.boxes_selected += boxes_count

        if (
            transform.source_frame
            is CoordinateFrame.ORIGINAL
        ):

            result.report.identity_frames += 1

        else:

            result.report.resized_frames += 1

        # Compter les boxes soumises a une conversion
        # geometrique non identite.
        if not transform.is_identity:

            result.report.boxes_transformed += (
                boxes_count
            )

        source_resolution = (
            f"{source_dimensions.width}"
            f"x{source_dimensions.height}"
        )

        original_resolution = (
            f"{original_dimensions.width}"
            f"x{original_dimensions.height}"
        )

        result.report.source_resolutions[
            source_resolution
        ] += 1

        result.report.original_resolutions[
            original_resolution
        ] += 1

    # =================================================
    # 13. Verification finale des invariants
    # =================================================

    if result.report.frames_seen == 0:
        raise ValueError(
            "Empty M2 prediction delivery"
        )

    result.report.validate_conservation()

    if (
        len(result.normalized_predictions)
        != result.report.frames_selected
    ):
        raise RuntimeError(
            "Normalized prediction conservation failed"
        )

    if (
        len(result.selected_manifest_rows)
        != result.report.frames_selected
    ):
        raise RuntimeError(
            "Selected manifest conservation failed"
        )

    if (
        len(result.frame_provenance)
        != result.report.frames_seen
    ):
        raise RuntimeError(
            "Frame provenance conservation failed"
        )

    return result

# =========================================================
# 14. Gestion des fichiers et empreintes SHA256
# =========================================================

from contextlib import closing

MAX_CONVERSION_REPORT_BYTES = 8 * 1024 * 1024

CONNECTOR_EXPORT_FILES = (
    "selected_manifest.csv",
    "normalized_predictions.jsonl",
    "frame_provenance.csv",
)


def fingerprint_connector_sources(
    sources: Mapping[str, Path],
) -> dict[str, str]:
    """Calculer les empreintes SHA256 des sources."""

    return {
        name: compute_file_sha256(path)
        for name, path in sources.items()
    }


def verify_connector_sources(
    sources: Mapping[str, Path],
    expected_hashes: Mapping[str, str],
) -> None:
    """
    Verifier que les fichiers correspondent toujours
    aux empreintes calculees avant le traitement.
    """

    if set(sources) != set(expected_hashes):
        raise ValueError(
            "Source fingerprint keys mismatch"
        )

    actual_hashes = fingerprint_connector_sources(
        sources
    )

    for name, expected_hash in expected_hashes.items():

        validate_sha256(
            expected_hash,
            name,
        )

        if actual_hashes[name] != expected_hash:
            raise RuntimeError(
                f"Connector source integrity mismatch: "
                f"{name}"
            )


def validate_connector_output(
    output_dir: str | Path,
) -> Path:
    """
    Valider le repertoire de sortie.

    Aucun export existant ne doit etre remplace.
    Les liens et points de reanalyse sont refuses.
    """

    output_dir = Path(
        os.path.abspath(output_dir)
    )

    for component in reversed(
        [output_dir.parent, *output_dir.parent.parents]
    ):

        if os.path.lexists(component):

            reject_link_or_reparse_point(
                component
            )

            if not component.is_dir():
                raise NotADirectoryError(
                    component
                )

    if os.path.lexists(output_dir):
        raise FileExistsError(output_dir)

    return output_dir


def create_connector_snapshots(
    sources: Mapping[str, Path],
    hashes: Mapping[str, str],
    workspace: Path,
) -> dict[str, Path]:
    """
    Creer des copies de travail des fichiers sources.

    Chaque copie est verifiee par SHA256.
    Les fichiers originaux ne sont pas modifies.
    """

    snapshots = {}

    for name, source_path in sources.items():

        directory = workspace / name

        directory.mkdir(
            parents=True,
            exist_ok=False,
        )

        destination = directory / source_path.name

        create_source_snapshot(
            source_path=source_path,
            destination_path=destination,
            expected_hash=hashes[name],
        )

        snapshots[name] = destination

    return snapshots


# =========================================================
# 15. Ecriture des exports normalises
# =========================================================

def write_normalized_predictions(
    records: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """
    Ecrire les predictions normalisees au format JSONL.

    Les scores ne sont ni arrondis ni recalibres.
    Les valeurs non finies sont interdites.
    """

    with output_path.open(
        "x",
        encoding="utf-8",
        newline="\n",
    ) as stream:

        for record in records:

            line = json.dumps(
                record,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )

            stream.write(line + "\n")

        stream.flush()

        os.fsync(stream.fileno())


def write_connector_csv(
    dataframe: pd.DataFrame,
    output_path: Path,
) -> None:
    """Ecrire un CSV sans remplacer un fichier existant."""

    with output_path.open(
        "x",
        encoding="utf-8",
        newline="",
    ) as stream:

        dataframe.to_csv(
            stream,
            index=False,
            lineterminator="\n",
        )

        stream.flush()

        os.fsync(stream.fileno())


def write_connector_json(
    payload: Mapping[str, Any],
    output_path: Path,
) -> None:
    """Ecrire un rapport JSON strict."""

    with output_path.open(
        "x",
        encoding="utf-8",
        newline="\n",
    ) as stream:

        json.dump(
            payload,
            stream,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )

        stream.write("\n")

        stream.flush()

        os.fsync(stream.fileno())


# =========================================================
# 16. Construction du rapport de conversion
# =========================================================

def build_conversion_report(
    result: ConnectorResult,
    config: ConnectorConfig,
    source_paths: Mapping[str, Path],
    source_hashes: Mapping[str, str],
    export_hashes: Mapping[str, str],
) -> dict[str, Any]:
    """
    Construire le rapport de provenance de la conversion.

    Le rapport distingue les informations declarees
    par M2 et les controles effectues par le connecteur.
    """

    result.report.validate_conservation()

    if set(export_hashes) != set(
        CONNECTOR_EXPORT_FILES
    ):
        raise ValueError(
            "Incomplete connector export hashes"
        )

    declared_dimensions = (
        config.declared_source_dimensions
    )

    return {

        "connector_version": CONNECTOR_VERSION,

        "status": (
            "completed"
            if result.report.frames_selected > 0
            else "empty_selection"
        ),

        # Le connecteur est destine aux livraisons M2.
        # Cette declaration ne constitue pas une
        # authentification independante du modele.
        "prediction_source": "m2",

        "delivery_provenance": (
            config.provenance.to_metadata()
        ),

        "configuration": {

            "allow_missing_images": (
                config.allow_missing_images
            ),

            "declared_source_dimensions": (

                {
                    "width": declared_dimensions.width,
                    "height": declared_dimensions.height,
                }

                if declared_dimensions is not None
                else None
            ),

            "target_coordinate_frame": (
                CoordinateFrame.ORIGINAL.value
            ),

            "test_allowed": False,

            "confidence_threshold_applied": False,
        },

        "source_files": {

            name: {

                "filename": source_paths[name].name,

                "sha256": source_hashes[name],

            }

            for name in sorted(source_paths)
        },

        "export_files": {

            name: {

                "sha256": export_hashes[name],

            }

            for name in sorted(export_hashes)
        },

        "statistics": result.report.to_dict(),

        "validation": {

            "source_fingerprints_checked": True,

            "selected_images_physically_checked": (
                result.report.frames_selected
            ),

            "frame_conservation": True,

            "box_conservation": True,

            "test_predictions_accepted": False,

            "human_labels_created": False,

            "training_readiness_assessed": False,

            # Les poids du modele ne sont pas charges
            # pendant la normalisation.
            "model_weights_independently_verified": False,

            # Le document est identifie par son hash,
            # mais son contenu doit etre audite humainement.
            "provenance_document_semantics_automatically_verified": (
                False
            ),

            # Les images sont controlees durant la
            # conversion et devront etre reverifiees
            # avant leur utilisation ulterieure.
            "image_integrity_scope": (
                "selected_images_at_conversion_time"
            ),

            "scientific_event_leakage_assessed": False,
        },
    }


# =========================================================
# 17. Verification des exports
# =========================================================

def verify_normalized_exports(
    output_dir: str | Path,
    *,
    expected_report_sha256: str | None = None,
) -> dict[str, Any]:
    """
    Verifier les empreintes des exports normalises.

    Si une empreinte externe du rapport est fournie,
    verifier egalement le rapport lui-meme.

    Sans cette empreinte externe, le controle etablit
    la coherence interne, pas l'authenticite.
    """

    output_dir = Path(
        output_dir
    ).absolute()

    for component in reversed(
        [output_dir, *output_dir.parents]
    ):

        reject_link_or_reparse_point(
            component
        )

    if not output_dir.is_dir():
        raise NotADirectoryError(output_dir)

    report_path = validate_input_file(
        output_dir / "conversion_report.json",
        MAX_CONVERSION_REPORT_BYTES,
    )

    report_bytes = report_path.read_bytes()

    if len(report_bytes) > MAX_CONVERSION_REPORT_BYTES:
        raise ValueError(
            "Conversion report exceeds size limit"
        )

    report_hash = hashlib.sha256(
        report_bytes
    ).hexdigest()

    if expected_report_sha256 is not None:

        validate_sha256(
            expected_report_sha256,
            "conversion_report",
        )

        if report_hash != expected_report_sha256:
            raise RuntimeError(
                "Conversion report SHA256 mismatch"
            )

    report = json.loads(
        report_bytes.decode("utf-8"),

        object_pairs_hook=(
            reject_duplicate_json_keys
        ),

        parse_constant=(
            reject_json_constant
        ),
    )

    if not isinstance(report, dict):
        raise ValueError(
            "Invalid conversion report"
        )

    if (
        report.get("connector_version")
        != CONNECTOR_VERSION
    ):
        raise ValueError(
            "Unsupported connector version"
        )

    if report.get("prediction_source") != "m2":
        raise ValueError(
            "Unexpected prediction source"
        )

    exports = report.get("export_files")

    if not isinstance(exports, dict):
        raise ValueError(
            "Missing connector export fingerprints"
        )

    if set(exports) != set(
        CONNECTOR_EXPORT_FILES
    ):
        raise ValueError(
            "Unexpected connector export files"
        )

    # Utiliser uniquement les noms autorises.
    # Aucun chemin provenant du rapport n'est suivi.
    for name in CONNECTOR_EXPORT_FILES:

        metadata = exports[name]

        if not isinstance(metadata, dict):
            raise ValueError(
                f"Invalid export metadata: {name}"
            )

        expected_hash = validate_sha256(
            metadata.get("sha256"),
            name,
        )

        max_bytes = (

            MAX_PREDICTIONS_BYTES

            if name.endswith(".jsonl")

            else MAX_METADATA_BYTES
        )

        path = output_dir / name

        # Un export JSONL vide est autorise uniquement
        # lorsque la selection ne contient aucune image.
        if (
            name == "normalized_predictions.jsonl"

            and report.get("status")
            == "empty_selection"
        ):

            for component in reversed(
                [path, *path.parents]
            ):

                reject_link_or_reparse_point(
                    component
                )

            if not path.is_file():
                raise FileNotFoundError(path)

            if path.stat().st_size != 0:
                raise ValueError(
                    "Expected empty prediction export"
                )

        else:

            validate_input_file(
                path,
                max_bytes,
            )

        actual_hash = compute_file_sha256(path)

        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Normalized export SHA256 mismatch: "
                f"{name}"
            )

    return report


# =========================================================
# 18. Publication des exports
# =========================================================

def export_connector_result(
    result: ConnectorResult,
    config: ConnectorConfig,
    manifest_columns: list[str],
    source_paths: Mapping[str, Path],
    source_hashes: Mapping[str, str],
    staging_dir: Path,
) -> dict[str, Any]:
    """
    Ecrire les quatre fichiers dans un espace temporaire.

    La publication finale sera effectuee uniquement
    apres verification des fichiers.
    """

    result.report.validate_conservation()

    staging_dir.mkdir(
        parents=False,
        exist_ok=False,
    )

    # Conserver toutes les colonnes du manifest M1.
    selected_manifest = pd.DataFrame(
        result.selected_manifest_rows,
        columns=manifest_columns,
    )

    write_connector_csv(
        selected_manifest,
        staging_dir / "selected_manifest.csv",
    )

    write_normalized_predictions(
        result.normalized_predictions,
        staging_dir / "normalized_predictions.jsonl",
    )

    # Conserver une ligne de provenance pour chaque
    # enregistrement M2, meme lorsqu'il est exclu.
    provenance = pd.DataFrame(
        result.frame_provenance,
        columns=FRAME_PROVENANCE_COLUMNS,
    )

    write_connector_csv(
        provenance,
        staging_dir / "frame_provenance.csv",
    )

    # Calculer les empreintes des exports produits.
    export_hashes = {

        name: compute_file_sha256(
            staging_dir / name
        )

        for name in CONNECTOR_EXPORT_FILES
    }

    report = build_conversion_report(
        result=result,
        config=config,
        source_paths=source_paths,
        source_hashes=source_hashes,
        export_hashes=export_hashes,
    )

    write_connector_json(
        report,
        staging_dir / "conversion_report.json",
    )

    # Verifier les exports avant leur publication.
    verified_report = verify_normalized_exports(
        staging_dir
    )

    if verified_report != report:
        raise RuntimeError(
            "Conversion report round-trip mismatch"
        )

    return report


# =========================================================
# 19. Pipeline principal du connecteur
# =========================================================

def run_m2_real_connector(
    *,
    manifest_path: str | Path,
    predictions_path: str | Path,
    evidence_path: str | Path,
    output_dir: str | Path,
    config: ConnectorConfig,
    source_dimensions_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Executer la normalisation complete d'une livraison M2.

    Etapes :
    1. validation des sources ;
    2. calcul des empreintes ;
    3. creation des snapshots ;
    4. normalisation ;
    5. verification de l'integrite ;
    6. export et publication.
    """

    if not isinstance(
        config,
        ConnectorConfig,
    ):
        raise TypeError(
            "Invalid connector configuration"
        )

    # Verifier les fichiers sources et leurs limites.
    sources = {

        "manifest": validate_input_file(
            manifest_path,
            MAX_MANIFEST_BYTES,
        ),

        "predictions": validate_input_file(
            predictions_path,
            MAX_PREDICTIONS_BYTES,
        ),

        "evidence": validate_input_file(
            evidence_path,
            MAX_DOCUMENT_BYTES,
        ),
    }

    if source_dimensions_path is not None:

        sources["source_dimensions"] = (
            validate_input_file(
                source_dimensions_path,
                MAX_METADATA_BYTES,
            )
        )

    # Verifier les extensions attendues.
    if sources["manifest"].suffix.lower() != ".csv":
        raise ValueError(
            "Manifest must be a CSV file"
        )

    if (
        sources["predictions"].suffix.lower()
        != ".jsonl"
    ):
        raise ValueError(
            "Predictions must be a JSONL file"
        )

    if "source_dimensions" in sources:

        if (
            sources["source_dimensions"].suffix.lower()
            != ".csv"
        ):
            raise ValueError(
                "Source dimensions must be a CSV file"
            )

    # Le repere redimensionne exige un fichier
    # de dimensions sources par image.
    if (
        config.provenance.source_frame
        is CoordinateFrame.RESIZED

        and "source_dimensions" not in sources
    ):
        raise ValueError(
            "Missing resized dimension metadata file"
        )

    if (
        config.declared_source_dimensions is None

        and "source_dimensions" not in sources
    ):
        raise ValueError(
            "No source dimensions provided"
        )

    # Refuser deux sources pointant vers le meme fichier.
    source_list = list(sources.values())

    for index, first in enumerate(source_list):

        for second in source_list[index + 1:]:

            if os.path.samefile(first, second):
                raise ValueError(
                    "Connector source files must be distinct"
                )

    output_dir = validate_connector_output(
        output_dir
    )

    initial_hashes = fingerprint_connector_sources(
        sources
    )

    # Rattacher le document physique a la provenance
    # declaree dans la configuration.
    if (
        initial_hashes["evidence"]
        != config.provenance.evidence_sha256
    ):
        raise RuntimeError(
            "M2 evidence document SHA256 mismatch"
        )

    output_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Garder le workspace temporaire sur le meme
    # volume que le repertoire de sortie.
    with tempfile.TemporaryDirectory(
        prefix=".m2_connector_",
        dir=output_dir.parent,
    ) as temporary_directory:

        workspace = Path(
            temporary_directory
        )

        snapshots = create_connector_snapshots(
            sources,
            initial_hashes,
            workspace,
        )

        manifest = load_manifest(
            snapshots["manifest"]
        )

        dimensions_index = {}

        if "source_dimensions" in snapshots:

            dimensions_index = (
                load_source_dimensions(
                    snapshots["source_dimensions"]
                )
            )

            # Refuser une metadata appartenant
            # a une autre partition temporelle.
            for sequence, filename in dimensions_index:

                if (
                    expected_split(sequence)
                    != config.provenance.split.value
                ):
                    raise ValueError(
                        "Dimension metadata split mismatch: "
                        f"{sequence}/{filename}"
                    )

        # Garantir la fermeture du fichier JSONL
        # en cas de succes ou d'exception.
        with closing(
            read_connector_predictions(
                snapshots["predictions"]
            )
        ) as predictions:

            result = normalize_m2_predictions(
                manifest=manifest,
                predictions=predictions,
                config=config,
                source_dimensions_index=dimensions_index,
            )

        # Verifier les snapshots effectivement consommes.
        verify_connector_sources(
            snapshots,
            initial_hashes,
        )

        # Verifier aussi les sources originales.
        verify_connector_sources(
            sources,
            initial_hashes,
        )

        staging_dir = workspace / "exports"

        report = export_connector_result(
            result=result,
            config=config,
            manifest_columns=manifest.columns.tolist(),
            source_paths=sources,
            source_hashes=initial_hashes,
            staging_dir=staging_dir,
        )

        # Recontroler les sources avant publication.
        verify_connector_sources(
            sources,
            initial_hashes,
        )

        # Sous Windows, rename refuse normalement
        # une destination deja existante.
        # Le connecteur suppose un seul processus
        # producteur pour un repertoire de sortie.
        if os.path.lexists(output_dir):
            raise FileExistsError(output_dir)

        staging_dir.rename(output_dir)

    return report


# =========================================================
# 20. Affichage des resultats
# =========================================================

def print_connector_summary(
    report: Mapping[str, Any],
    output_dir: str | Path,
) -> None:
    """Afficher un resume de la conversion."""

    stats = report["statistics"]

    provenance = report["delivery_provenance"]

    print("\n=== EMBERWATCH M2 REAL CONNECTOR ===")

    print("Connector version:", CONNECTOR_VERSION)

    print("Model version:", provenance["model_version"])

    print("Partition:", provenance["split"])

    print("Source frame:", provenance["source_frame"])

    print("\n=== FRAME STATISTICS ===")

    for name in (

        "frames_seen",
        "frames_selected",
        "frames_excluded",
        "frames_missing_from_manifest",
        "frames_missing_physical_image",
        "frames_without_boxes",
        "identity_frames",
        "resized_frames",
    ):

        print(f"{name}: {stats[name]}")

    print("\n=== BOX STATISTICS ===")

    for name in (

        "boxes_seen",
        "boxes_selected",
        "boxes_excluded",
        "boxes_transformed",
    ):

        print(f"{name}: {stats[name]}")

    print("\n=== SOURCE RESOLUTIONS ===")

    for resolution, count in sorted(
        stats["source_resolutions"].items()
    ):

        print(resolution, ":", count)

    print("\n=== ORIGINAL RESOLUTIONS ===")

    for resolution, count in sorted(
        stats["original_resolutions"].items()
    ):

        print(resolution, ":", count)

    print("\n=== EXCLUSIONS ===")

    for reason, count in sorted(
        stats["exclusion_reasons"].items()
    ):

        print(reason, ":", count)

    print("\n=== EXPORT FILES ===")

    output_dir = Path(output_dir).absolute()

    for name in CONNECTOR_EXPORT_FILES:

        print(output_dir / name)

    report_path = (
        output_dir / "conversion_report.json"
    )

    print(report_path)

    print(
        "\nConversion report SHA256:",
        compute_file_sha256(report_path),
    )

    print("Confidence threshold applied: NO")

    print("Human labels created: NO")

    print("Training readiness assessed: NO")

    if report["status"] == "empty_selection":

        print(
            "\nWARNING: No physical image selected."
        )

        print(
            "Mining must not be started with this export."
        )

        print(
            "\nM2 REAL CONNECTOR: EMPTY_SELECTION"
        )

    else:

        print(
            "\nM2 REAL CONNECTOR: COMPLETED"
        )


# =========================================================
# 21. Interface en ligne de commande
# =========================================================

def build_connector_argument_parser():
    """Construire la CLI de normalisation M2."""

    parser = argparse.ArgumentParser(
        description=(
            "EmberWatch: normalize real M2 predictions "
            "for the M4 mining pipeline."
        )
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--image-root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--model-version",
        required=True,
    )

    parser.add_argument(
        "--model-sha256",
        required=True,
    )

    parser.add_argument(
        "--evidence",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--evidence-sha256",
        required=True,
    )

    parser.add_argument(
        "--split",
        choices=["train", "val"],
        required=True,
    )

    parser.add_argument(
        "--source-frame",
        choices=[
            frame.value
            for frame in CoordinateFrame
        ],
        required=True,
    )

    parser.add_argument(
        "--source-width",
        type=int,
    )

    parser.add_argument(
        "--source-height",
        type=int,
    )

    parser.add_argument(
        "--source-dimensions",
        type=Path,
    )

    # Ce drapeau ne doit etre utilise qu'apres
    # verification documentaire du redimensionnement.
    parser.add_argument(
        "--direct-resize-verified",
        action="store_true",
    )

    parser.add_argument(
        "--allow-missing-images",
        action="store_true",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    return parser


def main(
    argv: list[str] | None = None,
) -> int:
    """Executer le connecteur depuis le terminal."""

    parser = build_connector_argument_parser()

    args = parser.parse_args(argv)

    try:

        # Exiger les deux dimensions globales,
        # ou aucune des deux.
        if (
            (args.source_width is None)
            != (args.source_height is None)
        ):
            raise ValueError(
                "Source width and height must be "
                "provided together"
            )

        declared_dimensions = None

        if args.source_width is not None:

            declared_dimensions = ImageDimensions(
                args.source_width,
                args.source_height,
            )

        provenance = M2DeliveryProvenance(

            model_version=args.model_version,

            model_sha256=args.model_sha256,

            split=DatasetSplit(args.split),

            source_frame=CoordinateFrame(
                args.source_frame
            ),

            evidence_sha256=args.evidence_sha256,

            direct_resize_verified=(
                args.direct_resize_verified
            ),
        )

        config = ConnectorConfig(

            provenance=provenance,

            image_root=args.image_root,

            declared_source_dimensions=(
                declared_dimensions
            ),

            allow_missing_images=(
                args.allow_missing_images
            ),
        )

        report = run_m2_real_connector(

            manifest_path=args.manifest,

            predictions_path=args.predictions,

            evidence_path=args.evidence,

            output_dir=args.output_dir,

            config=config,

            source_dimensions_path=(
                args.source_dimensions
            ),
        )

        print_connector_summary(
            report,
            args.output_dir,
        )

        # Une selection vide est documentee,
        # mais ne permet pas de lancer le mining.
        if report["status"] == "empty_selection":
            return 2

        return 0

    except (
        ValueError,
        TypeError,
        OSError,
        RuntimeError,
        OverflowError,
    ) as exc:

        print(
            f"\nM2 REAL CONNECTOR: FAILED\n{exc}",
            file=sys.stderr,
        )

        return 1


# =========================================================
# 22. Point d'entree
# =========================================================

if __name__ == "__main__":
    raise SystemExit(main())
