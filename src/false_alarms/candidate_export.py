
"""Export sécurisé et reproductible des candidats M4."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import tempfile

from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.false_alarms.contract import (
    DatasetSplit,
    HardNegativeCandidate,
    NegativeCategory,
    ReviewStatus,
)

from src.false_alarms.hard_negative_mining import (
    MiningResult,
    expected_split,
    validate_threshold,
)


# Version du format d'export des candidats.
EXPORT_VERSION = "1.0"


# Définir un ordre stable des colonnes du CSV.
CANDIDATE_COLUMNS = [
    "candidate_id",
    "schema_version",
    "sequence_id",
    "image_path",
    "relative_seconds",
    "split",
    "x1",
    "y1",
    "x2",
    "y2",
    "confidence",
    "model_version",
    "category",
    "review_status",
    "annotation_source",
    "is_hard_negative",
    "eligible_for_training",
]


# Définir les noms des fichiers générés.
EXPORT_FILES = (
    "candidates_train.csv",
    "candidates_val.csv",
    "mining_report.json",
)


# =========================================================
# 1. Identification reproductible des candidats
# =========================================================

def generate_candidate_id(
    candidate: HardNegativeCandidate,
) -> str:
    """Générer un identifiant stable à partir de la détection."""

    # Normaliser les coordonnées et le score afin que
    # les représentations 10 et 10.0 soient équivalentes.
    identity = {
        "sequence_id": candidate.sequence_id,
        "image_path": candidate.image_path,
        "relative_seconds": candidate.relative_seconds,
        "split": candidate.split.value,
        "box": [float(value) for value in candidate.box],
        "confidence": float(candidate.confidence),
        "model_version": candidate.model_version,
    }

    # Les annotations humaines ne font pas partie de l'identité.
    # Le candidat conserve ainsi son ID après annotation.
    payload = json.dumps(
        identity,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )

    digest = hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()

    return f"m4_{digest}"


# =========================================================
# 2. Conversion des candidats en lignes CSV
# =========================================================

def candidate_to_row(
    candidate: HardNegativeCandidate,
) -> dict[str, Any]:
    """Convertir un candidat en une ligne CSV structurée."""

    # Interdire toute exploitation du jeu de test.
    if candidate.split == DatasetSplit.TEST:
        raise ValueError(
            "Test candidates cannot be exported"
        )

    # Vérifier la cohérence avec le protocole temporel.
    if expected_split(candidate.sequence_id) != candidate.split.value:
        raise ValueError(
            "Candidate temporal split mismatch"
        )

    x1, y1, x2, y2 = candidate.box

    return {
        "candidate_id": generate_candidate_id(candidate),
        "schema_version": candidate.schema_version,
        "sequence_id": candidate.sequence_id,
        "image_path": candidate.image_path,
        "relative_seconds": candidate.relative_seconds,
        "split": candidate.split.value,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "confidence": candidate.confidence,
        "model_version": candidate.model_version,
        "category": candidate.category.value,
        "review_status": candidate.review_status.value,
        "annotation_source": candidate.annotation_source or "",
        "is_hard_negative": candidate.is_hard_negative,
        "eligible_for_training": candidate.eligible_for_training,
    }


# =========================================================
# 3. Validation du résultat du mining
# =========================================================

def validate_mining_result(
    result: MiningResult,
    model_version: str,
    min_confidence: float,
) -> None:
    """Vérifier les candidats et les statistiques avant export."""

    validate_threshold(min_confidence)

    if not isinstance(model_version, str):
        raise ValueError("Invalid model version")

    if not model_version.strip():
        raise ValueError("Empty model version")

    report = result.report
    candidates = result.candidates

    # Vérifier que les compteurs sont des entiers positifs
    # ou nuls, sans accepter les valeurs booléennes.
    for name, value in asdict(report).items():
        if type(value) is not int or value < 0:
            raise ValueError(
                f"Invalid mining counter: {name}"
            )

    # Vérifier la conservation des candidats.
    if report.candidates_created != len(candidates):
        raise ValueError(
            "Candidate count mismatch"
        )

    if report.frames_seen == 0:
        raise ValueError(
            "Empty mining result"
        )

    if report.frames_seen != report.frames_matched:
        raise ValueError(
            "Frame conservation mismatch"
        )

    if report.frames_without_boxes > report.frames_matched:
        raise ValueError(
            "Invalid empty frame count"
        )

    if (
        report.boxes_seen
        != report.boxes_below_threshold
        + report.candidates_created
    ):
        raise ValueError(
            "Box conservation mismatch"
        )

    # Recalculer les statistiques à partir des candidats.
    train_count = 0
    val_count = 0
    pre_offset_count = 0
    post_offset_count = 0

    seen_ids = set()

    for candidate in candidates:

        if not isinstance(candidate, HardNegativeCandidate):
            raise ValueError(
                "Invalid candidate type"
            )

        # Protéger le jeu de test.
        if candidate.split == DatasetSplit.TEST:
            raise ValueError(
                "Test candidates cannot be exported"
            )

        # Vérifier le protocole temporel commun.
        if expected_split(candidate.sequence_id) != candidate.split.value:
            raise ValueError(
                "Candidate temporal split mismatch"
            )

        # Vérifier la provenance du modèle.
        if candidate.model_version != model_version:
            raise ValueError(
                "Candidate model version mismatch"
            )

        # Vérifier le seuil utilisé lors du mining.
        if candidate.confidence < min_confidence:
            raise ValueError(
                "Candidate confidence below mining threshold"
            )

        # Cet export est réservé aux candidats bruts,
        # avant toute annotation humaine.
        if candidate.category != NegativeCategory.UNKNOWN:
            raise ValueError(
                "Raw mining candidate must be unknown"
            )

        if candidate.review_status != ReviewStatus.PENDING:
            raise ValueError(
                "Raw mining candidate must be pending"
            )

        if candidate.annotation_source is not None:
            raise ValueError(
                "Unexpected annotation source"
            )

        if candidate.is_hard_negative:
            raise ValueError(
                "Unexpected verified hard negative"
            )

        if candidate.eligible_for_training:
            raise ValueError(
                "Unreviewed candidate eligible for training"
            )

        # Détecter les identifiants dupliqués.
        candidate_id = generate_candidate_id(candidate)

        if candidate_id in seen_ids:
            raise ValueError(
                f"Duplicate candidate ID: {candidate_id}"
            )

        seen_ids.add(candidate_id)

        # Recalculer les statistiques par partition.
        if candidate.split == DatasetSplit.TRAIN:
            train_count += 1

        elif candidate.split == DatasetSplit.VAL:
            val_count += 1

        else:
            raise ValueError(
                "Unsupported candidate split"
            )

        # Recalculer les statistiques temporelles.
        if candidate.relative_seconds < 0:
            pre_offset_count += 1

        else:
            post_offset_count += 1

    # Comparer les statistiques recalculées au rapport.
    expected_counts = {
        "train_candidates": train_count,
        "val_candidates": val_count,
        "pre_offset_candidates": pre_offset_count,
        "post_offset_candidates": post_offset_count,
    }

    for name, expected in expected_counts.items():
        if getattr(report, name) != expected:
            raise ValueError(
                f"Mining report mismatch: {name}"
            )


# =========================================================
# 4. Calcul des empreintes des fichiers
# =========================================================

def compute_file_sha256(path: str | Path) -> str:
    """Calculer l'empreinte SHA-256 d'un fichier."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    digest = hashlib.sha256()

    # Lire progressivement pour limiter l'usage mémoire.
    with path.open("rb") as stream:

        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


# =========================================================
# 5. Écriture atomique sans écrasement
# =========================================================

def atomic_write(
    path: Path,
    writer,
) -> None:
    """Publier un fichier complet sans écraser un fichier existant."""

    if os.path.lexists(path):
        raise FileExistsError(path)

    temporary_path = None

    try:
        # Créer le fichier temporaire sur le même disque.
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:

            temporary_path = Path(stream.name)

            # Écrire le contenu fourni par le writer.
            writer(stream)

            # Synchroniser les données avant publication.
            stream.flush()
            os.fsync(stream.fileno())

        # Créer le fichier final sans écrasement.
        # os.link est compatible avec un volume NTFS.
        os.link(temporary_path, path)

    finally:
        # Nettoyer le fichier temporaire, même en cas d'erreur.
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def write_candidates_csv(
    rows: list[dict[str, Any]],
    path: Path,
) -> None:
    """Exporter les candidats dans un CSV à schéma fixe."""

    def writer(stream):

        csv_writer = csv.DictWriter(
            stream,
            fieldnames=CANDIDATE_COLUMNS,
        )

        # Conserver les colonnes même sans candidat.
        csv_writer.writeheader()
        csv_writer.writerows(rows)

    atomic_write(path, writer)


def write_report_json(
    report: dict[str, Any],
    path: Path,
) -> None:
    """Exporter le rapport du mining au format JSON."""

    def writer(stream):

        json.dump(
            report,
            stream,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )

        stream.write("\n")

    atomic_write(path, writer)


# =========================================================
# 6. Pipeline principal d'export
# =========================================================

def export_mining_result(
    result: MiningResult,
    output_dir: str | Path,
    model_version: str,
    min_confidence: float,
    manifest_path: str | Path,
    predictions_path: str | Path,
    prediction_source: str,
) -> dict[str, Any]:
    """Exporter les candidats et leur rapport de traçabilité."""

    # Distinguer les véritables prédictions M2
    # des détections synthétiques utilisées dans les tests.
    if prediction_source not in {"m2", "synthetic"}:
        raise ValueError(
            "Invalid prediction source"
        )

    # Valider entièrement les candidats avant toute écriture.
    validate_mining_result(
        result=result,
        model_version=model_version,
        min_confidence=min_confidence,
    )

    output_dir = Path(output_dir)
    manifest_path = Path(manifest_path)
    predictions_path = Path(predictions_path)

    # Refuser un répertoire de sortie déjà utilisé.
    if os.path.lexists(output_dir):
        raise FileExistsError(output_dir)

    # Calculer les empreintes des fichiers sources.
    manifest_hash = compute_file_sha256(manifest_path)
    predictions_hash = compute_file_sha256(predictions_path)

    # Préparer deux ensembles physiquement séparés.
    train_rows = []
    val_rows = []

    for candidate in result.candidates:

        row = candidate_to_row(candidate)

        if candidate.split == DatasetSplit.TRAIN:
            train_rows.append(row)

        elif candidate.split == DatasetSplit.VAL:
            val_rows.append(row)

    # Garantir un ordre reproductible des lignes.
    train_rows.sort(
        key=lambda row: row["candidate_id"]
    )

    val_rows.sort(
        key=lambda row: row["candidate_id"]
    )

    # Préparer le rapport avant publication.
    report = {
        "export_version": EXPORT_VERSION,
        "model_version": model_version,
        "min_confidence": float(min_confidence),
        "prediction_source": prediction_source,
        "temporal_protocol": {
            "train": "2016-2021",
            "val": "2022-2023",
            "test": "2024-2026",
            "test_export_allowed": False,
        },
        "sources": {
            "manifest": {
                "filename": manifest_path.name,
                "sha256": manifest_hash,
            },
            "predictions": {
                "filename": predictions_path.name,
                "sha256": predictions_hash,
            },
        },
        "statistics": asdict(result.report),
        "annotation": {
            "category": "unknown",
            "review_status": "pending",
            "verified_hard_negatives": 0,
            "eligible_for_training": 0,
        },
        "files": {
            "train": {
                "filename": EXPORT_FILES[0],
                "rows": len(train_rows),
            },
            "val": {
                "filename": EXPORT_FILES[1],
                "rows": len(val_rows),
            },
        },
    }

    # Créer un nouveau répertoire réservé à cet export.
    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    created_files = []

    try:
        train_path = output_dir / EXPORT_FILES[0]
        val_path = output_dir / EXPORT_FILES[1]
        report_path = output_dir / EXPORT_FILES[2]

        # Exporter les candidats d'entraînement.
        write_candidates_csv(
            rows=train_rows,
            path=train_path,
        )

        created_files.append(train_path)

        # Exporter les candidats de validation.
        write_candidates_csv(
            rows=val_rows,
            path=val_path,
        )

        created_files.append(val_path)

        # Ajouter les empreintes des fichiers générés.
        report["files"]["train"]["sha256"] = (
            compute_file_sha256(train_path)
        )

        report["files"]["val"]["sha256"] = (
            compute_file_sha256(val_path)
        )

        # Publier le rapport en dernier.
        # Sa présence indique que l'export a été finalisé.
        write_report_json(
            report=report,
            path=report_path,
        )

        created_files.append(report_path)

    except Exception:

        # Annuler les fichiers créés par cet export
        # si une erreur survient pendant la publication.
        for path in reversed(created_files):
            path.unlink(missing_ok=True)

        # Supprimer uniquement le répertoire vide créé ici.
        try:
            output_dir.rmdir()

        except OSError:
            pass

        raise

    return report
