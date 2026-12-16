
"""Générer des prédictions synthétiques pour la démonstration M4."""

import csv
import json
from pathlib import Path


# =====================================================
# 1. Configuration des chemins
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = (
    PROJECT_ROOT
    / "data/processed/figlib/temporal_split_v2"
    / "dataset_manifest_temporal.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data/processed/false_alarms"
    / "annotation_demo_predictions.jsonl"
)

ALLOWED_SPLITS = {"train", "val"}

SYNTHETIC_CONFIDENCE = 0.85


# =====================================================
# 2. Génération des prédictions artificielles
# =====================================================

def generate_predictions():
    """Construire des prédictions compatibles avec le format M2."""

    predictions = []
    partition_counts = {"train": 0, "val": 0}
    excluded_count = 0

    # Lire le manifeste original sans le modifier.
    with MANIFEST_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as manifest_file:

        reader = csv.DictReader(manifest_file)

        for row in reader:

            split = row["split"]

            # Ne jamais intégrer la partition TEST.
            if split not in ALLOWED_SPLITS:
                excluded_count += 1
                continue

            width = int(row["width"])
            height = int(row["height"])
            offset = int(row["relative_seconds"])

            # Vérifier les dimensions de l'image.
            if width < 4 or height < 4:
                raise ValueError("Invalid image dimensions")

            # Construire une bounding box artificielle.
            # Cette région ne représente pas une détection réelle.
            x1 = width // 4
            y1 = height // 4
            x2 = width // 2
            y2 = height // 2

            # Respecter le contrat JSONL utilisé par M2.
            prediction = {
                "sequence": row["sequence_id"],
                "file": row["filename"],
                "offset": offset,

                # Proxy temporel uniquement, pas un label humain.
                "smoke": offset >= 0,

                "boxes": [
                    [
                        x1,
                        y1,
                        x2,
                        y2,
                        SYNTHETIC_CONFIDENCE,
                    ]
                ],
            }

            predictions.append(prediction)
            partition_counts[split] += 1

    if not predictions:
        raise ValueError("No eligible demonstration images")

    return predictions, partition_counts, excluded_count


# =====================================================
# 3. Export JSONL sans écrasement
# =====================================================

def main():
    """Créer le fichier de démonstration et afficher le bilan."""

    predictions, counts, excluded = generate_predictions()

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Le mode x empêche l'écrasement d'un fichier existant.
    with OUTPUT_PATH.open(
        "x",
        encoding="utf-8",
        newline="\n",
    ) as output_file:

        for prediction in predictions:

            output_file.write(
                json.dumps(
                    prediction,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )

    # Afficher les statistiques de génération.
    print("=== EMBERWATCH ANNOTATION DEMO ===")
    print("Prediction source: synthetic")
    print("Total predictions:", len(predictions))
    print("TRAIN predictions:", counts["train"])
    print("VAL predictions:", counts["val"])
    print("Excluded records:", excluded)
    print("Verified hard negatives: 0")
    print("Eligible training candidates: 0")
    print("Output:", OUTPUT_PATH)
    print("SYNTHETIC DEMO GENERATION: PASSED")


if __name__ == "__main__":
    main()
