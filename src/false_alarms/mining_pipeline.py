
"""Pipeline automatise de mining et d'export des candidats M4."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile

from pathlib import Path
from typing import Any

from src.false_alarms.hard_negative_mining import (
    mine_from_files,
    validate_threshold,
)

from src.false_alarms.candidate_export import (
    compute_file_sha256,
    export_mining_result,
)


# Version du pipeline d'orchestration M4.
PIPELINE_VERSION = "1.0"


# Repertoire recommande pour les exports locaux.
DEFAULT_OUTPUT_ROOT = Path(
    "data/processed/false_alarms"
)


# Sources de predictions reconnues par le pipeline.
ALLOWED_PREDICTION_SOURCES = {
    "m2",
    "synthetic",
}


# =========================================================
# 1. Validation des parametres
# =========================================================

def validate_pipeline_inputs(
    manifest_path: str | Path,
    predictions_path: str | Path,
    output_dir: str | Path,
    model_version: str,
    min_confidence: float,
    prediction_source: str,
) -> tuple[Path, Path, Path]:
    """Verifier les parametres avant toute execution."""

    # Valider le seuil de confiance.
    validate_threshold(min_confidence)

    # Exiger une version explicite du modele.
    if not isinstance(model_version, str):
        raise ValueError("Invalid model version")

    if not model_version.strip():
        raise ValueError("Empty model version")

    if model_version != model_version.strip():
        raise ValueError(
            "Model version contains surrounding spaces"
        )

    # Distinguer les predictions reelles des simulations.
    if prediction_source not in ALLOWED_PREDICTION_SOURCES:
        raise ValueError("Invalid prediction source")

    # Resoudre les chemins des fichiers sources.
    manifest_path = Path(manifest_path).resolve()
    predictions_path = Path(predictions_path).resolve()

    # Conserver le chemin final sans suivre un eventuel
    # lien symbolique situe a cet emplacement.
    output_dir = Path(
        os.path.abspath(output_dir)
    )

    # Verifier l'existence du manifest M1.
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    # Verifier l'existence des predictions M2.
    if not predictions_path.is_file():
        raise FileNotFoundError(predictions_path)

    # Exiger les formats attendus.
    if manifest_path.suffix.lower() != ".csv":
        raise ValueError(
            "Manifest must be a CSV file"
        )

    if predictions_path.suffix.lower() != ".jsonl":
        raise ValueError(
            "Predictions must be a JSONL file"
        )

    # Refuser deux chemins vers le meme fichier physique.
    if os.path.samefile(
        manifest_path,
        predictions_path,
    ):
        raise ValueError(
            "Manifest and predictions must be distinct files"
        )

    # Refuser les fichiers sources vides.
    if manifest_path.stat().st_size == 0:
        raise ValueError("Empty manifest file")

    if predictions_path.stat().st_size == 0:
        raise ValueError("Empty predictions file")

    # Ne jamais ecraser un export existant.
    if os.path.lexists(output_dir):
        raise FileExistsError(output_dir)

    return (
        manifest_path,
        predictions_path,
        output_dir,
    )


# =========================================================
# 2. Verification de l'integrite des sources
# =========================================================

def fingerprint_sources(
    manifest_path: Path,
    predictions_path: Path,
) -> dict[str, str]:
    """Calculer les empreintes des deux fichiers sources."""

    return {
        "manifest": compute_file_sha256(
            manifest_path
        ),
        "predictions": compute_file_sha256(
            predictions_path
        ),
    }


def verify_source_integrity(
    expected_hashes: dict[str, str],
    manifest_path: Path,
    predictions_path: Path,
) -> None:
    """Detecter une modification des fichiers sources."""

    current_hashes = fingerprint_sources(
        manifest_path=manifest_path,
        predictions_path=predictions_path,
    )

    # Comparer chaque source independamment.
    for source_name, expected_hash in expected_hashes.items():

        if current_hashes[source_name] != expected_hash:
            raise RuntimeError(
                f"Source integrity mismatch: {source_name}"
            )


# =========================================================
# 3. Creation de copies de travail
# =========================================================

def create_source_snapshot(
    source_path: Path,
    destination_path: Path,
    expected_hash: str,
) -> None:
    """Creer une copie de travail et verifier son integrite."""

    # Ouvrir la destination en mode exclusif.
    # Aucun fichier existant ne doit etre ecrase.
    with source_path.open("rb") as source:

        with destination_path.open("xb") as destination:

            # Copier progressivement sans charger
            # tout le fichier source en memoire.
            shutil.copyfileobj(
                source,
                destination,
                length=1024 * 1024,
            )

            destination.flush()
            os.fsync(destination.fileno())

    # Verifier que la copie correspond a la source initiale.
    snapshot_hash = compute_file_sha256(
        destination_path
    )

    if snapshot_hash != expected_hash:
        raise RuntimeError(
            f"Snapshot integrity mismatch: {source_path.name}"
        )


# =========================================================
# 4. Pipeline principal
# =========================================================

def run_mining_pipeline(
    manifest_path: str | Path,
    predictions_path: str | Path,
    output_dir: str | Path,
    model_version: str,
    min_confidence: float,
    prediction_source: str,
) -> dict[str, Any]:
    """Executer le pipeline complet M1/M2 vers les candidats M4."""

    # Etape 1 : valider tous les parametres.
    (
        manifest_path,
        predictions_path,
        output_dir,
    ) = validate_pipeline_inputs(
        manifest_path=manifest_path,
        predictions_path=predictions_path,
        output_dir=output_dir,
        model_version=model_version,
        min_confidence=min_confidence,
        prediction_source=prediction_source,
    )

    # Etape 2 : calculer les empreintes originales.
    initial_hashes = fingerprint_sources(
        manifest_path=manifest_path,
        predictions_path=predictions_path,
    )

    # Creer le repertoire parent des futurs exports.
    output_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Etape 3 : creer un espace de travail temporaire
    # sur le meme volume que le repertoire de sortie.
    #
    # Dans notre projet, cet espace reste sur D:.
    # Les fichiers originaux ne sont jamais deplaces.
    with tempfile.TemporaryDirectory(
        prefix=".m4_snapshot_",
        dir=output_dir.parent,
    ) as temporary_directory:

        workspace = Path(temporary_directory)

        # Utiliser deux sous-repertoires distincts
        # pour conserver les noms originaux des sources.
        manifest_directory = workspace / "manifest"
        predictions_directory = workspace / "predictions"

        manifest_directory.mkdir()
        predictions_directory.mkdir()

        manifest_snapshot = (
            manifest_directory / manifest_path.name
        )

        predictions_snapshot = (
            predictions_directory / predictions_path.name
        )

        # Copier les sources et verifier leurs empreintes.
        create_source_snapshot(
            source_path=manifest_path,
            destination_path=manifest_snapshot,
            expected_hash=initial_hashes["manifest"],
        )

        create_source_snapshot(
            source_path=predictions_path,
            destination_path=predictions_snapshot,
            expected_hash=initial_hashes["predictions"],
        )

        # Etape 4 : executer le mining sur les copies
        # de travail, et non sur les fichiers originaux.
        result = mine_from_files(
            manifest_path=manifest_snapshot,
            predictions_path=predictions_snapshot,
            model_version=model_version,
            min_confidence=min_confidence,
        )

        # Etape 5 : verifier les fichiers consommes.
        verify_source_integrity(
            expected_hashes=initial_hashes,
            manifest_path=manifest_snapshot,
            predictions_path=predictions_snapshot,
        )

        # Verifier aussi que les sources originales
        # n'ont pas change pendant le traitement.
        verify_source_integrity(
            expected_hashes=initial_hashes,
            manifest_path=manifest_path,
            predictions_path=predictions_path,
        )

        # Etape 6 : exporter a partir des memes copies
        # que celles utilisees pendant le mining.
        report = export_mining_result(
            result=result,
            output_dir=output_dir,
            model_version=model_version,
            min_confidence=min_confidence,
            manifest_path=manifest_snapshot,
            predictions_path=predictions_snapshot,
            prediction_source=prediction_source,
        )

    # Les copies temporaires sont automatiquement
    # supprimees a la sortie du contexte.

    return report


# =========================================================
# 5. Affichage du rapport dans le terminal
# =========================================================

def print_pipeline_summary(
    report: dict[str, Any],
    output_dir: str | Path,
) -> None:
    """Afficher un resume lisible du pipeline M4."""

    statistics = report["statistics"]

    print("\n=== EMBERWATCH M4 MINING PIPELINE ===")

    print(f"Pipeline version: {PIPELINE_VERSION}")

    print(
        f"Model version: {report['model_version']}"
    )

    print(
        f"Prediction source: {report['prediction_source']}"
    )

    print(
        f"Confidence threshold: {report['min_confidence']}"
    )

    print("\n=== MINING STATISTICS ===")

    print(
        f"Frames processed: {statistics['frames_seen']}"
    )

    print(
        f"Frames matched: {statistics['frames_matched']}"
    )

    print(
        f"Frames without boxes: "
        f"{statistics['frames_without_boxes']}"
    )

    print(
        f"Boxes processed: {statistics['boxes_seen']}"
    )

    print(
        f"Boxes below threshold: "
        f"{statistics['boxes_below_threshold']}"
    )

    print(
        f"Candidates created: "
        f"{statistics['candidates_created']}"
    )

    print("\n=== TEMPORAL PARTITIONS ===")

    print(
        f"Train candidates: "
        f"{statistics['train_candidates']}"
    )

    print(
        f"Validation candidates: "
        f"{statistics['val_candidates']}"
    )

    print("Test candidates: 0")

    print(
        f"Pre-offset candidates: "
        f"{statistics['pre_offset_candidates']}"
    )

    print(
        f"Post-offset candidates: "
        f"{statistics['post_offset_candidates']}"
    )

    print("\n=== ANNOTATION STATUS ===")

    print("Category: UNKNOWN")
    print("Review status: PENDING")
    print("Verified hard negatives: 0")
    print("Eligible for training: 0")

    # Signaler explicitement les limites des simulations.
    if report["prediction_source"] == "synthetic":

        print(
            "\nWARNING: Synthetic predictions only. "
            "Not suitable for real model training."
        )

    # Signaler une partition de validation vide.
    if statistics["val_candidates"] == 0:

        print(
            "\nWARNING: No validation candidates available."
        )

    # Signaler une partition d'entrainement vide.
    if statistics["train_candidates"] == 0:

        print(
            "\nWARNING: No training candidates available."
        )

    print("\n=== EXPORT FILES ===")

    output_dir = Path(output_dir).absolute()

    print(
        output_dir / "candidates_train.csv"
    )

    print(
        output_dir / "candidates_val.csv"
    )

    print(
        output_dir / "mining_report.json"
    )

    print("\nM4 MINING PIPELINE: COMPLETED")


# =========================================================
# 6. Interface en ligne de commande
# =========================================================

def build_argument_parser() -> argparse.ArgumentParser:
    """Construire l'interface CLI du pipeline."""

    parser = argparse.ArgumentParser(
        description=(
            "EmberWatch M4: mine and export "
            "hard negative candidates."
        ),
    )

    # Manifest produit par le module M1.
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to the M1 temporal manifest CSV.",
    )

    # Predictions produites par le module M2.
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Path to the M2 predictions JSONL.",
    )

    # Version explicite du detecteur utilise.
    parser.add_argument(
        "--model-version",
        required=True,
        help="Explicit detector model version.",
    )

    # Exiger un seuil explicite pour eviter
    # l'utilisation involontaire d'un seuil arbitraire.
    parser.add_argument(
        "--min-confidence",
        type=float,
        required=True,
        help="Minimum confidence between 0 and 1.",
    )

    # Ne jamais supposer automatiquement
    # que les predictions sont reelles.
    parser.add_argument(
        "--prediction-source",
        choices=sorted(ALLOWED_PREDICTION_SOURCES),
        required=True,
        help="Declared prediction provenance.",
    )

    # Exiger un nouveau repertoire pour chaque execution.
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help=(
            "New output directory. Recommended root: "
            f"{DEFAULT_OUTPUT_ROOT}"
        ),
    )

    return parser


# =========================================================
# 7. Point d'entree du programme
# =========================================================

def main(argv: list[str] | None = None) -> int:
    """Executer le pipeline depuis le terminal."""

    parser = build_argument_parser()
    args = parser.parse_args(argv)

    try:

        report = run_mining_pipeline(
            manifest_path=args.manifest,
            predictions_path=args.predictions,
            output_dir=args.output_dir,
            model_version=args.model_version,
            min_confidence=args.min_confidence,
            prediction_source=args.prediction_source,
        )

    except (ValueError, OSError, RuntimeError) as error:

        # Retourner un code non nul en cas d'echec.
        print(
            f"\nM4 MINING PIPELINE: FAILED\n{error}",
            file=sys.stderr,
        )

        return 1

    # Afficher le resume uniquement apres un export reussi.
    print_pipeline_summary(
        report=report,
        output_dir=args.output_dir,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
