"""
Pipeline M1 de decoupage temporel commun M2/M3/M4.

Train : 2016-2021.
Validation : 2022-2023.
Test : 2024-2026.

Les liens inter-periodes sont signales pour audit,
sans modification automatique des affectations.
"""

import argparse
from pathlib import Path

import pandas as pd

from src.data.figlib.fire_split import split_by_event_day
from src.data.figlib.fire_events import build_candidate_events
from src.data.figlib.event_links import detect_potential_links
from src.data.figlib.annotation_pipeline import save_csv_atomic


ROOT = Path("data/processed/figlib")

REPORT_NAMES = (
    "temporal_split_sequences.csv",
    "dataset_manifest_temporal.csv",
    "global_temporal_summary.csv",
    "local_temporal_summary.csv",
    "cross_period_links.csv",
)

SPLITS = ["train", "val", "test"]


def run_temporal_pipeline(
    inventory_path: Path,
    manifest_path: Path,
    output_dir: Path,
) -> dict:
    """Generer les cinq rapports du protocole commun."""

    inventory_path = Path(inventory_path)
    manifest_path = Path(manifest_path)
    output_dir = Path(output_dir)

    # Proteger les rapports existants.
    for name in REPORT_NAMES:
        if (output_dir / name).exists():
            raise FileExistsError(output_dir / name)

    # Charger les donnees sources.
    inventory = pd.read_csv(inventory_path)
    manifest = pd.read_csv(manifest_path)

    # Verifier les colonnes du manifeste.
    required = {"sequence_id", "filename"}

    if not required.issubset(manifest.columns):
        raise ValueError("Missing manifest columns")

    keys = ["sequence_id", "filename"]

    if manifest[keys].isna().any().any():
        raise ValueError("Missing manifest identifiers")

    if manifest.duplicated(keys).any():
        raise ValueError("Duplicate manifest images")

    # Construire les evenements candidats.
    events = build_candidate_events(inventory)

    # Appliquer le protocole temporel.
    global_split = split_by_event_day(events)
    local_split = split_by_event_day(manifest)

    # Verifier la correspondance globale et locale.
    mapping = global_split.set_index("sequence_id")["split"]

    expected = local_split["sequence_id"].map(mapping)

    if expected.isna().any():
        raise ValueError("Unknown local sequence")

    if not expected.eq(local_split["split"]).all():
        raise RuntimeError("Inconsistent local split")

    # Construire le resume global.
    global_summary = (
        global_split.groupby("split")
        .agg(
            days=("event_day", "nunique"),
            candidates=("candidate_event_id", "nunique"),
            sequences=("sequence_id", "nunique"),
            images=("image_count", "sum"),
        )
        .reindex(SPLITS, fill_value=0)
        .reset_index()
    )

    global_summary["image_percentage"] = (
        global_summary["images"]
        / global_split["image_count"].sum()
        * 100
    ).round(2)

    # Construire le resume local.
    aggregations = {
        "days": ("event_day", "nunique"),
        "sequences": ("sequence_id", "nunique"),
        "images": ("filename", "size"),
    }

    # Ajouter les statistiques d'annotation si disponibles.
    if "has_official_bbox" in local_split.columns:

        flags = local_split["has_official_bbox"]

        if flags.isna().any() or not pd.api.types.is_bool_dtype(flags):
            raise ValueError("Invalid annotation flags")

        aggregations["annotated_images"] = (
            "has_official_bbox", "sum"
        )

    local_summary = (
        local_split.groupby("split")
        .agg(**aggregations)
        .reindex(SPLITS, fill_value=0)
        .reset_index()
    )

    # Auditer les liens potentiels entre les periodes.
    links = detect_potential_links(events)

    candidate_mapping = (
        global_split.drop_duplicates("candidate_event_id")
        .set_index("candidate_event_id")["split"]
    )

    links["split_a"] = links["candidate_a"].map(
        candidate_mapping
    )

    links["split_b"] = links["candidate_b"].map(
        candidate_mapping
    )

    if links[["split_a", "split_b"]].isna().any().any():
        raise RuntimeError("Unmapped candidate link")

    crossing = links.loc[
        links["split_a"] != links["split_b"]
    ].copy()

    crossing["audit_status"] = "pending_manual_review"

    # Verifier la conservation des donnees.
    if global_summary["sequences"].sum() != len(events):
        raise RuntimeError("Sequence conservation failed")

    if global_summary["images"].sum() != events["image_count"].sum():
        raise RuntimeError("Global image conservation failed")

    if local_summary["images"].sum() != len(manifest):
        raise RuntimeError("Local image conservation failed")

    if global_summary["days"].sum() != global_split["event_day"].nunique():
        raise RuntimeError("Day conservation failed")

    # Preparer les rapports sans valeurs fixes liees
    # a une version particuliere du dataset.
    reports = dict(zip(
        REPORT_NAMES,
        [
            global_split,
            local_split,
            global_summary,
            local_summary,
            crossing,
        ],
    ))

    # Sauvegarder chaque rapport sans ecrasement.
    for name, dataframe in reports.items():
        save_csv_atomic(dataframe, output_dir / name)

    # Construire le bilan de l'execution.
    summary = {
        "sequences": len(global_split),
        "inventory_images": int(
            global_split["image_count"].sum()
        ),
        "event_days": global_split["event_day"].nunique(),
        "local_images": len(local_split),
        "potential_links": len(links),
        "cross_period_links": len(crossing),
        "empty_local_splits": local_summary.loc[
            local_summary["images"].eq(0), "split"
        ].tolist(),
        "reports": len(reports),
    }

    print("=== FIGLIB TEMPORAL PIPELINE ===")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\n=== GLOBAL TEMPORAL SPLIT ===")
    print(global_summary.to_string(index=False))

    print("\n=== LOCAL TEMPORAL SPLIT ===")
    print(local_summary.to_string(index=False))

    print("\nOutput directory:", output_dir)
    print("FIGLIB TEMPORAL PIPELINE: PASSED")

    return summary


def main():
    """Interface en ligne de commande."""

    parser = argparse.ArgumentParser(
        description="FIgLib common temporal split"
    )

    parser.add_argument(
        "--inventory",
        type=Path,
        default=ROOT / "sequence_inventory.csv",
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=(
            ROOT / "xml_verified"
            / "dataset_manifest_annotated_auto.csv"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "temporal_split",
    )

    args = parser.parse_args()

    run_temporal_pipeline(
        inventory_path=args.inventory,
        manifest_path=args.manifest,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
