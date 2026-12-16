
"""Collecte des candidats M4 à partir des exports M2 et du manifest M1."""

from __future__ import annotations

import json
import math

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Any
from contextlib import closing
import pandas as pd

from src.data.figlib.fire_events import parse_sequence_identifier
from src.false_alarms.adapter import create_candidate
from src.false_alarms.contract import HardNegativeCandidate


# Colonnes nécessaires pour identifier chaque image M1.
REQUIRED_MANIFEST_COLUMNS = {
    "sequence_id",
    "filename",
    "image_path",
    "relative_seconds",
    "width",
    "height",
    "split",
}


# Champs présents dans les exports JSONL de M2.
REQUIRED_PREDICTION_FIELDS = {
    "sequence",
    "file",
    "offset",
    "smoke",
    "boxes",
}


@dataclass
class MiningReport:
    """Statistiques produites pendant la collecte."""

    frames_seen: int = 0
    frames_matched: int = 0
    frames_without_boxes: int = 0
    boxes_seen: int = 0
    boxes_below_threshold: int = 0
    candidates_created: int = 0
    train_candidates: int = 0
    val_candidates: int = 0
    pre_offset_candidates: int = 0
    post_offset_candidates: int = 0


@dataclass
class MiningResult:
    """Résultat de la collecte des candidats M4."""

    candidates: list[HardNegativeCandidate] = field(
        default_factory=list
    )

    report: MiningReport = field(
        default_factory=MiningReport
    )


def expected_split(sequence_id: str) -> str:
    """Déterminer le split selon le protocole temporel commun."""

    # Réutiliser le parseur officiel du module M1.
    parse_sequence_identifier(sequence_id)

    # Les identifiants M1 commencent par une date YYYYMMDD.
    year = int(sequence_id[:4])

    if 2016 <= year <= 2021:
        return "train"

    if 2022 <= year <= 2023:
        return "val"

    if 2024 <= year <= 2026:
        return "test"

    raise ValueError(
        f"Sequence outside temporal protocol: {sequence_id}"
    )


def validate_identifier(value: Any, name: str) -> str:
    """Vérifier un identifiant de séquence ou un nom de fichier."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Invalid {name}")

    # Les identifiants doivent être des noms simples,
    # et non des chemins absolus ou relatifs.
    if (
        "/" in value
        or "\\" in value
        or ":" in value
        or value in {".", ".."}
        or value != value.strip()
    ):
        raise ValueError(f"Invalid {name}: {value}")

    return value


def build_manifest_index(
    manifest: pd.DataFrame,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Indexer les images M1 par séquence et nom de fichier."""

    missing = REQUIRED_MANIFEST_COLUMNS - set(
        manifest.columns
    )

    if missing:
        raise ValueError(
            f"Missing manifest columns: {sorted(missing)}"
        )

    if manifest.empty:
        raise ValueError("Empty manifest")

    index = {}

    for row in manifest.to_dict(orient="records"):

        # Vérifier l'identité de chaque image.
        sequence = validate_identifier(
            row["sequence_id"],
            "sequence_id",
        )

        filename = validate_identifier(
            row["filename"],
            "filename",
        )

        key = (sequence, filename)

        # Refuser les correspondances ambiguës.
        if key in index:
            raise ValueError(
                f"Duplicate manifest image: {key}"
            )

        # Vérifier la cohérence du split avec la date.
        split = expected_split(sequence)

        if row["split"] != split:
            raise ValueError(
                f"Inconsistent temporal split: {sequence}"
            )

        # Vérifier la cohérence du chemin relatif M1.
        image_path = row["image_path"]

        if not isinstance(image_path, str):
            raise ValueError("Invalid manifest image path")

        expected_path = f"{sequence}/{filename}"

        if image_path != expected_path:
            raise ValueError(
                f"Inconsistent image path: {image_path}"
            )

        # Vérifier l'offset temporel.
        offset = row["relative_seconds"]

        if (
            isinstance(offset, bool)
            or not isinstance(offset, Integral)
        ):
            raise ValueError(
                f"Invalid manifest offset: {key}"
            )

        # Vérifier les dimensions originales.
        for name in ("width", "height"):
            dimension = row[name]

            if (
                isinstance(dimension, bool)
                or not isinstance(dimension, Integral)
                or dimension <= 0
            ):
                raise ValueError(
                    f"Invalid manifest dimension: {key}"
                )

        index[key] = row

    return index


def load_manifest(path: str | Path) -> pd.DataFrame:
    """Charger le manifest temporel M1."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(path)


def read_m2_predictions(
    path: str | Path,
) -> Iterable[dict[str, Any]]:
    """Lire progressivement les prédictions JSONL de M2."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8") as stream:

        for line_number, line in enumerate(stream, start=1):

            # Ignorer uniquement les lignes vides.
            if not line.strip():
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Invalid record at line {line_number}"
                )

            yield record


def validate_threshold(min_confidence: float) -> None:
    """Vérifier le seuil de sélection des candidats."""

    if (
        isinstance(min_confidence, bool)
        or not isinstance(min_confidence, (int, float))
        or not math.isfinite(min_confidence)
        or not 0.0 <= min_confidence <= 1.0
    ):
        raise ValueError("Invalid confidence threshold")


def mine_candidates(
    manifest: pd.DataFrame,
    predictions: Iterable[Mapping[str, Any]],
    model_version: str,
    min_confidence: float = 0.0,
) -> MiningResult:
    """Construire les candidats M4 à partir des détections M2."""

    validate_threshold(min_confidence)

    if (
        not isinstance(model_version, str)
        or not model_version.strip()
    ):
        raise ValueError("Invalid model version")

    # Construire l'index une seule fois pour accélérer
    # les recherches dans le manifest.
    index = build_manifest_index(manifest)

    result = MiningResult()

    # Empêcher le traitement répété d'une même image.
    seen_frames = set()

    for record in predictions:

        result.report.frames_seen += 1

        if not isinstance(record, Mapping):
            raise ValueError("Invalid prediction record")

        missing = REQUIRED_PREDICTION_FIELDS - set(record)

        if missing:
            raise ValueError(
                f"Missing prediction fields: {sorted(missing)}"
            )

        # Extraire la clé de jointure réelle M2.
        sequence = validate_identifier(
            record["sequence"],
            "sequence",
        )

        filename = validate_identifier(
            record["file"],
            "file",
        )

        key = (sequence, filename)

        # Interdire toute exploitation du test pendant le mining,
        # même lorsqu'une image ne contient aucune détection.
        if expected_split(sequence) == "test":
            raise ValueError(
                f"Test sequence forbidden during mining: {sequence}"
            )

        if key in seen_frames:
            raise ValueError(
                f"Duplicate prediction frame: {key}"
            )

        seen_frames.add(key)

        # Refuser les images absentes du manifest M1.
        if key not in index:
            raise ValueError(
                f"Prediction image missing from manifest: {key}"
            )

        row = index[key]

        # Vérifier la correspondance temporelle exacte.
        offset = record["offset"]

        if type(offset) is not int:
            raise ValueError(
                f"Invalid prediction offset: {key}"
            )

        if offset != row["relative_seconds"]:
            raise ValueError(
                f"Offset mismatch between M1 and M2: {key}"
            )

        # Vérifier le proxy temporel M2 sans l'utiliser
        # comme vérité terrain pour les annotations M4.
        smoke_proxy = record["smoke"]

        if type(smoke_proxy) is not bool:
            raise ValueError(
                f"Invalid smoke proxy: {key}"
            )

        if smoke_proxy != (offset >= 0):
            raise ValueError(
                f"Inconsistent smoke proxy: {key}"
            )

        result.report.frames_matched += 1

        boxes = record["boxes"]

        if not isinstance(boxes, list):
            raise ValueError(
                f"Invalid boxes collection: {key}"
            )

        # Une image sans détection ne produit aucun candidat.
        if not boxes:
            result.report.frames_without_boxes += 1
            continue

        seen_boxes = set()

        for raw_box in boxes:

            result.report.boxes_seen += 1

            # Format réel M2 :
            # [x1, y1, x2, y2, confidence]
            if (
                not isinstance(raw_box, list)
                or len(raw_box) != 5
            ):
                raise ValueError(
                    f"Invalid M2 box format: {key}"
                )

            detection = {
                "box": raw_box[:4],
                "confidence": raw_box[4],
                "label": "smoke",
            }

            # Réutiliser toutes les validations du contrat
            # et de l'adaptateur M4 déjà testés.
            candidate = create_candidate(
                manifest_row=row,
                detection=detection,
                model_version=model_version,
            )

            # Détecter les prédictions strictement identiques.
            box_key = (
                candidate.box,
                candidate.confidence,
            )

            if box_key in seen_boxes:
                raise ValueError(
                    f"Duplicate detection box: {key}"
                )

            seen_boxes.add(box_key)

            # Appliquer le seuil après validation complète.
            if candidate.confidence < min_confidence:

                result.report.boxes_below_threshold += 1
                continue

            # Le candidat reste UNKNOWN et PENDING.
            # Aucun label n'est déduit de l'offset.
            result.candidates.append(candidate)

            result.report.candidates_created += 1

            # Comptabiliser séparément train et validation.
            if candidate.split.value == "train":
                result.report.train_candidates += 1

            elif candidate.split.value == "val":
                result.report.val_candidates += 1

            # Statistiques temporelles uniquement.
            if offset < 0:
                result.report.pre_offset_candidates += 1

            else:
                result.report.post_offset_candidates += 1

    if result.report.frames_seen == 0:
        raise ValueError("Empty M2 prediction export")

    # Vérifier la conservation du nombre de détections.
    if result.report.boxes_seen != (
        result.report.boxes_below_threshold
        + result.report.candidates_created
    ):
        raise RuntimeError("Mining box conservation failed")

    # Vérifier la conservation des partitions.
    if result.report.candidates_created != (
        result.report.train_candidates
        + result.report.val_candidates
    ):
        raise RuntimeError("Mining split conservation failed")

    return result



def mine_from_files(
    manifest_path: str | Path,
    predictions_path: str | Path,
    model_version: str,
    min_confidence: float = 0.0,
) -> MiningResult:
    """Executer le mining a partir des fichiers M1 et M2."""

    # Charger le manifest M1.
    manifest = load_manifest(manifest_path)

    # Garantir la fermeture du generateur JSONL,
    # meme si le mining est interrompu par une exception.
    #
    # Cette protection est notamment necessaire sous Windows,
    # ou un fichier ouvert ne peut pas etre supprime.
    with closing(
        read_m2_predictions(predictions_path)
    ) as predictions:

        # Executer le mining sans charger toutes
        # les predictions en memoire.
        return mine_candidates(
            manifest=manifest,
            predictions=predictions,
            model_version=model_version,
            min_confidence=min_confidence,
        )
