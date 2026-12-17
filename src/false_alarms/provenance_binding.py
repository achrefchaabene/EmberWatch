
"""
Liaison de provenance entre la normalisation M2,
le mining M4 et les images originales M1.

Objectifs :
- verifier les empreintes des exports normalises ;
- rattacher le mining a la conversion correspondante ;
- conserver une reference SHA256 par image ;
- refuser les images modifiees apres conversion ;
- extraire les ROI depuis les octets controles.

Ce module ne constitue pas une authentification
independante de la livraison M2.

Il ne produit aucune annotation humaine.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from src.false_alarms.contract import DatasetSplit

from src.false_alarms.coordinate_transform import (
    ImageDimensions,
    CoordinateFrame,
)

from src.false_alarms.m2_real_connector import (
    FRAME_PROVENANCE_COLUMNS,
    MAX_METADATA_BYTES,
    validate_sha256,
    validate_input_file,
    validate_figlib_filename,
    verify_normalized_exports,
)

from src.false_alarms.hard_negative_mining import (
    expected_split,
    validate_identifier,
)

from src.false_alarms.candidate_loader import (
    LoadedCandidate,
    LoadedMiningRun,
    load_mining_run,
)

from src.false_alarms.roi_extractor import (
    DEFAULT_IMAGE_ROOT,
    DEFAULT_CONTEXT_RATIO,
    VerifiedImage,
    ExtractedROI,
    load_verified_image,
    extract_verified_roi,
)


# =========================================================
# 1. Constantes du module
# =========================================================

PROVENANCE_BINDING_VERSION = "1.0"

ALLOWED_BINDING_SPLITS = frozenset({
    DatasetSplit.TRAIN,
    DatasetSplit.VAL,
})

ALLOWED_EXCLUSION_REASONS = frozenset({
    "missing_from_manifest",
    "missing_physical_image",
})

MAX_BINDING_IMAGE_PIXELS = 40_000_000


# =========================================================
# 2. Validation des valeurs CSV
# =========================================================

def parse_binding_integer(
    value: str,
    name: str,
    *,
    minimum: int | None = None,
) -> int:
    """Convertir strictement une valeur entiere du CSV."""

    if (
        not isinstance(value, str)
        or re.fullmatch(r"-?[0-9]+", value) is None
    ):
        raise ValueError(
            f"Invalid integer field: {name}"
        )

    result = int(value)

    if minimum is not None and result < minimum:
        raise ValueError(
            f"Integer below minimum: {name}"
        )

    return result


def require_non_negative_integer(
    value: Any,
    name: str,
) -> int:
    """Verifier un compteur JSON entier et positif ou nul."""

    if type(value) is not int or value < 0:
        raise ValueError(
            f"Invalid non-negative integer: {name}"
        )

    return value


# =========================================================
# 3. Contrat de provenance par image
# =========================================================

@dataclass(frozen=True)
class FrameBinding:
    """
    Reference immuable d'une image selectionnee
    pendant la normalisation M2.
    """

    sequence: str

    filename: str

    split: DatasetSplit

    offset: int

    original_dimensions: ImageDimensions

    image_sha256: str

    boxes_count: int

    def __post_init__(self) -> None:

        # Verifier les identifiants de l'image.
        validate_identifier(
            self.sequence,
            "sequence",
        )

        validate_figlib_filename(
            self.filename,
            self.offset,
        )

        # Interdire toute image TEST.
        if not isinstance(
            self.split,
            DatasetSplit,
        ):
            raise TypeError(
                "Invalid binding split"
            )

        if self.split not in ALLOWED_BINDING_SPLITS:
            raise ValueError(
                "Test frame binding forbidden"
            )

        # Verifier le protocole temporel M1.
        if expected_split(self.sequence) != self.split.value:
            raise ValueError(
                "Frame binding split mismatch"
            )

        # Verifier les dimensions physiques declarees.
        if not isinstance(
            self.original_dimensions,
            ImageDimensions,
        ):
            raise TypeError(
                "Invalid original dimensions"
            )

        if (
            self.original_dimensions.area
            > MAX_BINDING_IMAGE_PIXELS
        ):
            raise ValueError(
                "Original dimensions exceed pixel limit"
            )

        validate_sha256(
            self.image_sha256,
            "image_sha256",
        )

        require_non_negative_integer(
            self.boxes_count,
            "boxes_count",
        )

    @property
    def key(self) -> tuple[str, str]:
        """Retourner l'identifiant exact de l'image."""

        return (
            self.sequence,
            self.filename,
        )

    @property
    def image_path(self) -> str:
        """Retourner le chemin canonique M1."""

        return (
            f"{self.sequence}/{self.filename}"
        )


# =========================================================
# 4. Contrat du run de mining lie a la conversion
# =========================================================

@dataclass(frozen=True)
class BoundMiningRun:
    """
    Run M4 associe a un rapport de conversion M2.

    Les bindings sont rendus non modifiables afin
    d'eviter une modification accidentelle apres
    leur verification.
    """

    mining_run: LoadedMiningRun

    conversion_report_sha256: str

    frame_bindings: Mapping[
        tuple[str, str],
        FrameBinding,
    ]

    def __post_init__(self) -> None:

        if not isinstance(
            self.mining_run,
            LoadedMiningRun,
        ):
            raise TypeError(
                "Invalid loaded mining run"
            )

        if self.mining_run.prediction_source != "m2":
            raise ValueError(
                "Only M2 mining runs can be bound"
            )

        validate_sha256(
            self.conversion_report_sha256,
            "conversion_report_sha256",
        )

        if not isinstance(
            self.frame_bindings,
            Mapping,
        ):
            raise TypeError(
                "Invalid frame binding mapping"
            )

        copied_bindings = dict(
            self.frame_bindings
        )

        # Verifier les objets et leurs cles.
        for key, binding in copied_bindings.items():

            if not isinstance(
                binding,
                FrameBinding,
            ):
                raise TypeError(
                    "Invalid frame binding"
                )

            if key != binding.key:
                raise ValueError(
                    "Frame binding key mismatch"
                )

        object.__setattr__(
            self,
            "frame_bindings",
            MappingProxyType(copied_bindings),
        )

        # Verifier tous les candidats du run.
        candidates = (
            self.mining_run.train_candidates
            + self.mining_run.val_candidates
        )

        candidate_ids = set()

        candidate_counts = Counter()

        for loaded in candidates:

            if loaded.candidate_id in candidate_ids:
                raise ValueError(
                    "Duplicate bound candidate ID"
                )

            candidate_ids.add(
                loaded.candidate_id
            )

            binding = self.get_frame_binding(
                loaded
            )

            candidate_counts[binding.key] += 1

        # Le nombre de candidats issus d'une image
        # ne doit pas depasser son nombre de boxes M2.
        for key, count in candidate_counts.items():

            if count > copied_bindings[key].boxes_count:
                raise ValueError(
                    f"Candidate count exceeds "
                    f"source box count: {key}"
                )

    @property
    def total_candidates(self) -> int:
        """Retourner le nombre total de candidats."""

        return self.mining_run.total_candidates

    def get_frame_binding(
        self,
        loaded: LoadedCandidate,
    ) -> FrameBinding:
        """Retrouver et verifier la provenance d'un candidat."""

        if not isinstance(
            loaded,
            LoadedCandidate,
        ):
            raise TypeError(
                "Invalid loaded candidate"
            )

        candidate = loaded.candidate

        # Verifier l'appartenance au meme run.
        if (
            loaded.mining_report_sha256
            != self.mining_run.mining_report_sha256

            or loaded.manifest_sha256
            != self.mining_run.manifest_sha256

            or loaded.predictions_sha256
            != self.mining_run.predictions_sha256
        ):
            raise ValueError(
                "Candidate mining provenance mismatch"
            )

        if loaded.prediction_source != "m2":
            raise ValueError(
                "Synthetic candidate binding forbidden"
            )

        if (
            candidate.model_version
            != self.mining_run.model_version
        ):
            raise ValueError(
                "Candidate model version mismatch"
            )

        # Recuperer le nom depuis le chemin canonique.
        parts = candidate.image_path.split("/")

        if len(parts) != 2:
            raise ValueError(
                "Invalid candidate image path"
            )

        sequence, filename = parts

        if sequence != candidate.sequence_id:
            raise ValueError(
                "Candidate sequence mismatch"
            )

        key = (sequence, filename)

        binding = self.frame_bindings.get(key)

        if binding is None:
            raise ValueError(
                f"Missing selected frame provenance: {key}"
            )

        # Comparer les informations M1 et M2.
        if binding.split != candidate.split:
            raise ValueError(
                "Candidate binding split mismatch"
            )

        if binding.offset != candidate.relative_seconds:
            raise ValueError(
                "Candidate binding offset mismatch"
            )

        if binding.image_path != candidate.image_path:
            raise ValueError(
                "Candidate binding path mismatch"
            )

        if (
            binding.original_dimensions.width
            != loaded.image_width

            or binding.original_dimensions.height
            != loaded.image_height
        ):
            raise ValueError(
                "Candidate binding dimensions mismatch"
            )

        return binding


# =========================================================
# 5. Lecture controlee de frame_provenance.csv
# =========================================================

def load_frame_bindings(
    provenance_path: str | Path,
    conversion_report: Mapping[str, Any],
) -> dict[tuple[str, str], FrameBinding]:
    """
    Charger les references des images selectionnees.

    Le SHA256 est calcule sur les memes octets
    que ceux utilises pour analyser le CSV.
    """

    path = validate_input_file(
        provenance_path,
        MAX_METADATA_BYTES,
    )

    expected_hash = validate_sha256(

        conversion_report["export_files"]
        ["frame_provenance.csv"]["sha256"],

        "frame_provenance.csv",
    )

    # Lire les octets avec une limite stricte.
    with path.open("rb") as stream:

        content = stream.read(
            MAX_METADATA_BYTES + 1
        )

    if len(content) > MAX_METADATA_BYTES:
        raise ValueError(
            "Frame provenance exceeds size limit"
        )

    actual_hash = hashlib.sha256(
        content
    ).hexdigest()

    if actual_hash != expected_hash:
        raise ValueError(
            "Frame provenance SHA256 mismatch"
        )

    stream = io.StringIO(
        content.decode("utf-8"),
        newline="",
    )

    reader = csv.DictReader(
        stream,
        strict=True,
    )

    # Exiger exactement les colonnes du connecteur.
    if tuple(
        reader.fieldnames or ()
    ) != FRAME_PROVENANCE_COLUMNS:

        raise ValueError(
            "Invalid frame provenance columns"
        )

    bindings = {}

    seen = set()

    status_counts = Counter()

    reason_counts = Counter()

    boxes_counts = Counter()

    expected_partition = DatasetSplit(

        conversion_report[
            "delivery_provenance"
        ]["split"]
    )

    expected_frame = CoordinateFrame(

        conversion_report[
            "delivery_provenance"
        ]["source_frame"]
    )

    if expected_partition not in ALLOWED_BINDING_SPLITS:
        raise ValueError(
            "Invalid conversion partition"
        )

    for row in reader:

        # Refuser les lignes incompletes ou contenant
        # des colonnes supplementaires.
        if (
            None in row
            or any(
                value is None
                for value in row.values()
            )
        ):
            raise ValueError(
                "Invalid frame provenance row"
            )

        sequence = validate_identifier(
            row["sequence"],
            "sequence",
        )

        filename = row["file"]

        offset = parse_binding_integer(
            row["offset"],
            "offset",
        )

        validate_figlib_filename(
            filename,
            offset,
        )

        key = (sequence, filename)

        if key in seen:
            raise ValueError(
                f"Duplicate frame provenance: {key}"
            )

        seen.add(key)

        split = DatasetSplit(
            row["split"]
        )

        # Verifier toutes les lignes, meme exclues.
        if (
            split not in ALLOWED_BINDING_SPLITS
            or split != expected_partition
            or expected_split(sequence) != split.value
        ):
            raise ValueError(
                f"Invalid provenance split: {key}"
            )

        if row["source_frame"] != expected_frame.value:
            raise ValueError(
                f"Source frame mismatch: {key}"
            )

        source_dimensions = ImageDimensions(

            parse_binding_integer(
                row["source_width"],
                "source_width",
                minimum=1,
            ),

            parse_binding_integer(
                row["source_height"],
                "source_height",
                minimum=1,
            ),
        )

        if (
            source_dimensions.area
            > MAX_BINDING_IMAGE_PIXELS
        ):
            raise ValueError(
                f"Invalid source dimensions: {key}"
            )

        boxes_count = parse_binding_integer(
            row["boxes_count"],
            "boxes_count",
            minimum=0,
        )

        status = row["status"]

        if status not in {
            "selected",
            "excluded",
        }:
            raise ValueError(
                f"Invalid provenance status: {key}"
            )

        status_counts[status] += 1

        boxes_counts[status] += boxes_count

        # Les images exclues ne doivent jamais
        # etre utilisees pour extraire des ROI.
        if status == "excluded":

            reason = row["reason"]

            if reason not in ALLOWED_EXCLUSION_REASONS:
                raise ValueError(
                    f"Invalid exclusion reason: {key}"
                )

            for name in (
                "original_width",
                "original_height",
                "scale_x",
                "scale_y",
                "image_sha256",
            ):

                if row[name] != "":
                    raise ValueError(
                        f"Unexpected excluded frame "
                        f"metadata: {key}"
                    )

            reason_counts[reason] += 1

            continue

        if row["reason"] != "":
            raise ValueError(
                f"Selected frame has exclusion reason: "
                f"{key}"
            )

        # Pandas peut serialiser les dimensions
        # optionnelles en 320.0 au lieu de 320.
        # Accepter uniquement une representation
        # decimale exactement entiere.
        original_dimensions = ImageDimensions(

            parse_original_dimension(
                row["original_width"],
                "original_width",
            ),

            parse_original_dimension(
                row["original_height"],
                "original_height",
            ),
        )

        # Verifier la coherence des facteurs.
        validate_binding_scales(
            row=row,
            source_dimensions=source_dimensions,
            original_dimensions=original_dimensions,
            source_frame=expected_frame,
        )

        binding = FrameBinding(

            sequence=sequence,

            filename=filename,

            split=split,

            offset=offset,

            original_dimensions=original_dimensions,

            image_sha256=row["image_sha256"],

            boxes_count=boxes_count,
        )

        bindings[key] = binding

    # Comparer les compteurs CSV au rapport JSON.
    validate_frame_binding_counts(
        conversion_report=conversion_report,
        status_counts=status_counts,
        boxes_counts=boxes_counts,
        reason_counts=reason_counts,
    )

    return bindings


# =========================================================
# 6. Validation des dimensions et facteurs
# =========================================================

def parse_original_dimension(
    value: str,
    name: str,
) -> int:
    """
    Accepter un entier ou sa representation CSV
    decimale exactement entiere.
    """

    if (
        not isinstance(value, str)
        or re.fullmatch(
            r"[1-9][0-9]*(?:\.0+)?",
            value,
        ) is None
    ):
        raise ValueError(
            f"Invalid original dimension: {name}"
        )

    dimension = int(
        value.split(".")[0]
    )

    if dimension > MAX_BINDING_IMAGE_PIXELS:
        raise ValueError(
            f"Original dimension exceeds limit: {name}"
        )

    return dimension


def validate_binding_scales(
    row: Mapping[str, str],
    source_dimensions: ImageDimensions,
    original_dimensions: ImageDimensions,
    source_frame: CoordinateFrame,
) -> None:
    """Verifier les facteurs de conversion enregistres."""

    import math

    expected_x = (
        original_dimensions.width
        / source_dimensions.width
    )

    expected_y = (
        original_dimensions.height
        / source_dimensions.height
    )

    if source_frame is CoordinateFrame.ORIGINAL:

        if source_dimensions != original_dimensions:
            raise ValueError(
                "Original frame dimensions mismatch"
            )

    for name, expected in (
        ("scale_x", expected_x),
        ("scale_y", expected_y),
    ):

        try:

            actual = float(row[name])

        except (ValueError, TypeError) as exc:

            raise ValueError(
                f"Invalid scale: {name}"
            ) from exc

        if (
            not math.isfinite(actual)
            or actual <= 0

            or not math.isclose(
                actual,
                expected,
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        ):
            raise ValueError(
                f"Scale mismatch: {name}"
            )


# =========================================================
# 7. Verification des compteurs de provenance
# =========================================================

def validate_frame_binding_counts(
    conversion_report: Mapping[str, Any],
    status_counts: Counter,
    boxes_counts: Counter,
    reason_counts: Counter,
) -> None:
    """Comparer les compteurs CSV et JSON."""

    stats = conversion_report["statistics"]

    observed = {

        "frames_seen": sum(
            status_counts.values()
        ),

        "frames_selected": (
            status_counts["selected"]
        ),

        "frames_excluded": (
            status_counts["excluded"]
        ),

        "boxes_seen": sum(
            boxes_counts.values()
        ),

        "boxes_selected": (
            boxes_counts["selected"]
        ),

        "boxes_excluded": (
            boxes_counts["excluded"]
        ),

        "frames_missing_from_manifest": (
            reason_counts["missing_from_manifest"]
        ),

        "frames_missing_physical_image": (
            reason_counts["missing_physical_image"]
        ),
    }

    for name, actual in observed.items():

        expected = require_non_negative_integer(
            stats[name],
            name,
        )

        if actual != expected:
            raise ValueError(
                f"Frame provenance count mismatch: "
                f"{name}"
            )

    reported_reasons = stats["exclusion_reasons"]

    if not isinstance(
        reported_reasons,
        dict,
    ):
        raise ValueError(
            "Invalid reported exclusion reasons"
        )

    for name, value in reported_reasons.items():

        require_non_negative_integer(
            value,
            name,
        )

    if dict(reason_counts) != reported_reasons:
        raise ValueError(
            "Exclusion reason counts mismatch"
        )


# =========================================================
# 8. Liaison entre rapport de conversion et mining
# =========================================================

def validate_mining_binding(
    mining_run: LoadedMiningRun,
    conversion_report: Mapping[str, Any],
) -> None:
    """
    Verifier que le run M4 consomme exactement
    les exports issus de la conversion M2.
    """

    if not isinstance(
        mining_run,
        LoadedMiningRun,
    ):
        raise TypeError(
            "Invalid loaded mining run"
        )

    if conversion_report.get("status") != "completed":
        raise ValueError(
            "Conversion must contain selected images"
        )

    if (
        conversion_report.get("prediction_source")
        != "m2"

        or mining_run.prediction_source != "m2"
    ):
        raise ValueError(
            "M2 provenance is required"
        )

    provenance = conversion_report[
        "delivery_provenance"
    ]

    exports = conversion_report[
        "export_files"
    ]

    configuration = conversion_report[
        "configuration"
    ]

    if (
        configuration["target_coordinate_frame"]
        != CoordinateFrame.ORIGINAL.value
    ):
        raise ValueError(
            "Normalized coordinates must be original"
        )

    if configuration["test_allowed"] is not False:
        raise ValueError(
            "Test data must be forbidden"
        )

    if (
        configuration["confidence_threshold_applied"]
        is not False
    ):
        raise ValueError(
            "Unexpected connector threshold"
        )

    # Comparer les versions du modele.
    if (
        mining_run.model_version
        != provenance["model_version"]
    ):
        raise ValueError(
            "Conversion/mining model version mismatch"
        )

    # Comparer les empreintes exactes des sources.
    manifest_hash = validate_sha256(

        exports["selected_manifest.csv"]["sha256"],

        "selected_manifest",
    )

    predictions_hash = validate_sha256(

        exports["normalized_predictions.jsonl"]["sha256"],

        "normalized_predictions",
    )

    if mining_run.manifest_sha256 != manifest_hash:
        raise ValueError(
            "Conversion/mining manifest SHA256 mismatch"
        )

    if mining_run.predictions_sha256 != predictions_hash:
        raise ValueError(
            "Conversion/mining predictions SHA256 mismatch"
        )

    split = DatasetSplit(
        provenance["split"]
    )

    if split not in ALLOWED_BINDING_SPLITS:
        raise ValueError(
            "Invalid conversion partition"
        )

    # Une conversion concerne une seule partition.
    if (
        split is DatasetSplit.TRAIN
        and mining_run.val_candidates
    ):
        raise ValueError(
            "Unexpected VAL candidates"
        )

    if (
        split is DatasetSplit.VAL
        and mining_run.train_candidates
    ):
        raise ValueError(
            "Unexpected TRAIN candidates"
        )

    stats = conversion_report["statistics"]

    selected_boxes = require_non_negative_integer(
        stats["boxes_selected"],
        "boxes_selected",
    )

    if mining_run.total_candidates > selected_boxes:
        raise ValueError(
            "Mining candidate count exceeds "
            "normalized box count"
        )


# =========================================================
# 9. Chargement complet du run avec provenance
# =========================================================

def load_bound_mining_run(
    *,
    conversion_dir: str | Path,
    mining_dir: str | Path,
    expected_conversion_report_sha256: str,
    expected_mining_report_sha256: str,
) -> BoundMiningRun:
    """
    Charger un run avec verification obligatoire
    des deux rapports de reference.

    Les empreintes doivent etre conservees depuis
    les executions initiales de confiance.
    """

    conversion_dir = Path(
        conversion_dir
    )

    validate_sha256(
        expected_conversion_report_sha256,
        "expected_conversion_report_sha256",
    )

    validate_sha256(
        expected_mining_report_sha256,
        "expected_mining_report_sha256",
    )

    # Verifier les exports du connecteur M2.
    conversion_report = verify_normalized_exports(

        conversion_dir,

        expected_report_sha256=(
            expected_conversion_report_sha256
        ),
    )

    if conversion_report["status"] != "completed":
        raise ValueError(
            "Empty conversion cannot be mined"
        )

    # Lire le CSV de provenance depuis les octets
    # dont le SHA256 correspond au rapport.
    bindings = load_frame_bindings(

        provenance_path=(
            conversion_dir
            / "frame_provenance.csv"
        ),

        conversion_report=conversion_report,
    )

    # Le chargeur existant verifie les sources,
    # les candidats et la reproductibilite du mining.
    mining_run = load_mining_run(

        run_dir=mining_dir,

        manifest_path=(
            conversion_dir
            / "selected_manifest.csv"
        ),

        predictions_path=(
            conversion_dir
            / "normalized_predictions.jsonl"
        ),

        expected_report_sha256=(
            expected_mining_report_sha256
        ),
    )

    # Verifier les liens entre les deux traitements.
    validate_mining_binding(

        mining_run=mining_run,

        conversion_report=conversion_report,
    )

    # Recontroler les exports apres le chargement.
    verify_normalized_exports(

        conversion_dir,

        expected_report_sha256=(
            expected_conversion_report_sha256
        ),
    )

    return BoundMiningRun(

        mining_run=mining_run,

        conversion_report_sha256=(
            expected_conversion_report_sha256
        ),

        frame_bindings=bindings,
    )


# =========================================================
# 10. Verification de l'appartenance d'un candidat
# =========================================================

def require_bound_candidate(
    bound_run: BoundMiningRun,
    loaded: LoadedCandidate,
) -> FrameBinding:
    """
    Refuser un candidat qui ne fait pas partie
    du run effectivement charge et verifie.
    """

    if not isinstance(
        bound_run,
        BoundMiningRun,
    ):
        raise TypeError(
            "Invalid bound mining run"
        )

    if not isinstance(
        loaded,
        LoadedCandidate,
    ):
        raise TypeError(
            "Invalid loaded candidate"
        )

    # Selectionner uniquement la partition concernee.
    if loaded.candidate.split is DatasetSplit.TRAIN:

        candidates = (
            bound_run.mining_run.train_candidates
        )

    elif loaded.candidate.split is DatasetSplit.VAL:

        candidates = (
            bound_run.mining_run.val_candidates
        )

    else:

        raise ValueError(
            "Test candidate forbidden"
        )

    # Ne pas se contenter de l'identifiant.
    # Le candidat complet doit correspondre.
    matching = [

        candidate

        for candidate in candidates

        if candidate.candidate_id == loaded.candidate_id
    ]

    if (
        len(matching) != 1
        or matching[0] != loaded
    ):
        raise ValueError(
            "Candidate does not belong to bound run"
        )

    return bound_run.get_frame_binding(
        loaded
    )


# =========================================================
# 11. Chargement d'une image liee a la conversion
# =========================================================

def load_bound_image(
    bound_run: BoundMiningRun,
    loaded: LoadedCandidate,
    image_root: str | Path = DEFAULT_IMAGE_ROOT,
) -> VerifiedImage:
    """
    Charger une image avec verification obligatoire
    du SHA256 calcule pendant la conversion M2.
    """

    binding = require_bound_candidate(
        bound_run,
        loaded,
    )

    # Reutiliser les protections existantes du
    # module ROI, sans relire inutilement l'image.
    verified = load_verified_image(

        loaded=loaded,

        image_root=image_root,

        expected_image_sha256=(
            binding.image_sha256
        ),
    )

    if verified.image_sha256 != binding.image_sha256:
        raise RuntimeError(
            "Bound image SHA256 mismatch"
        )

    return verified


# =========================================================
# 12. Extraction ROI avec provenance obligatoire
# =========================================================

def extract_bound_roi(
    bound_run: BoundMiningRun,
    loaded: LoadedCandidate,
    image_root: str | Path = DEFAULT_IMAGE_ROOT,
    context_ratio: float = DEFAULT_CONTEXT_RATIO,
) -> ExtractedROI:
    """
    Extraire ROI, contexte et overview depuis
    une image rattachee a la conversion M2.
    """

    # Verifier l'image contre sa reference initiale.
    verified = load_bound_image(

        bound_run=bound_run,

        loaded=loaded,

        image_root=image_root,
    )

    # Extraire les regions depuis les memes octets
    # deja controles, sans nouvelle lecture disque.
    extracted = extract_verified_roi(

        loaded=loaded,

        verified=verified,

        context_ratio=context_ratio,
    )

    # Verifier la conservation de l'empreinte image.
    if extracted.image_sha256 != verified.image_sha256:
        raise RuntimeError(
            "Extracted ROI image provenance mismatch"
        )

    return extracted
