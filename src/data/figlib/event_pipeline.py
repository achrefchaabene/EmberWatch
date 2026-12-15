"""Pipeline automatique des evenements et splits FIgLib."""

import argparse

from pathlib import Path

import pandas as pd

from src.data.figlib.fire_events import build_candidate_events

from src.data.figlib.event_links import detect_potential_links

from src.data.figlib.leakage_groups import build_leakage_groups

from src.data.figlib.provisional_split import (
    build_provisional_split,
    project_provisional_split,
)

from src.data.figlib.annotation_pipeline import save_csv_atomic


# Chemins par defaut des donnees existantes.
DEFAULT_ROOT = Path("data/processed/figlib")

DEFAULT_INVENTORY = (
    DEFAULT_ROOT / "sequence_inventory.csv"
)

DEFAULT_MANIFEST = (
    DEFAULT_ROOT / "xml_verified"
    / "dataset_manifest_annotated_auto.csv"
)

DEFAULT_OUTPUT = (
    DEFAULT_ROOT / "event_pipeline"
)


def enrich_manifest(
    manifest: pd.DataFrame,
    grouped_events: pd.DataFrame,
) -> pd.DataFrame:
    """Ajouter les groupes conservateurs au manifest local."""

    columns = [
        "sequence_id",
        "candidate_event_id",
        "leakage_group_id",
        "leakage_group_status",
        "requires_priority_review",
    ]

    # Verifier les colonnes obligatoires.
    if "sequence_id" not in manifest.columns:
        raise ValueError("Missing manifest sequence_id")

    if not set(columns).issubset(grouped_events.columns):
        raise ValueError("Missing grouped event columns")

    if manifest.empty:
        raise ValueError("Empty local manifest")

    if manifest["sequence_id"].isna().any():
        raise ValueError("Missing local sequence identifiers")

    # Refuser le remplacement des informations existantes.
    generated = set(columns) - {"sequence_id"}

    if generated.intersection(manifest.columns):
        raise ValueError("Manifest already enriched")

    # Construire un mapping unique par sequence.
    mapping = grouped_events[columns].copy()

    if mapping["sequence_id"].duplicated().any():
        raise ValueError("Duplicate grouped sequences")

    if mapping.isna().any().any():
        raise ValueError("Missing group information")

    # Enrichir le manifest sans supprimer les images.
    result = manifest.merge(
        mapping,
        on="sequence_id",
        how="left",
        validate="many_to_one",
        sort=False,
    )

    if result["leakage_group_id"].isna().any():
        raise ValueError("Unmapped local sequences")

    # Verifier la conservation exacte des colonnes originales.
    pd.testing.assert_frame_equal(
        result[manifest.columns].reset_index(drop=True),
        manifest.reset_index(drop=True),
    )

    return result


def run_event_pipeline(
    inventory_path: Path,
    manifest_path: Path,
    output_dir: Path,
    generic_max_days: int = 1,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict:
    """Executer toutes les etapes du pipeline provisoire."""

    inventory_path = Path(inventory_path)
    manifest_path = Path(manifest_path)
    output_dir = Path(output_dir)

    # Definir les fichiers de sortie.
    filenames = [
        "candidate_event_sequences.csv",
        "candidate_event_review.csv",
        "potential_event_links.csv",
        "leakage_group_sequences.csv",
        "leakage_group_summary.csv",
        "dataset_manifest_grouped.csv",
        "provisional_split_sequences.csv",
        "dataset_manifest_provisional_split.csv",
        "global_split_summary.csv",
        "local_split_summary.csv",
    ]

    paths = {
        name: output_dir / name
        for name in filenames
    }

    # Refuser tout ecrasement des rapports existants.
    for path in paths.values():

        if path.exists():
            raise FileExistsError(path)

    # Charger les donnees sources.
    inventory = pd.read_csv(inventory_path)

    manifest = pd.read_csv(manifest_path)

    # Etape 1 : identifier les groupes candidats.
    events = build_candidate_events(inventory)

    # Construire le rapport de revision des candidats.
    candidate_review = (
        events.groupby("candidate_event_id")
        .agg(
            date=("date", "first"),
            fire_name=("normalized_name", "first"),
            sequence_count=("sequence_id", "size"),
            image_count=("image_count", "sum"),
            camera_count=("camera_base", "nunique"),
            cameras=(
                "camera",
                lambda values: " | ".join(
                    sorted(set(values))
                ),
            ),
            sequence_ids=(
                "sequence_id",
                lambda values: " | ".join(
                    sorted(set(values))
                ),
            ),
            observation_times=(
                "time",
                lambda values: " | ".join(
                    sorted(set(values.dropna()))
                ),
            ),
            is_generic_name=("is_generic_name", "any"),
            multiple_names_same_date=(
                "multiple_names_same_date", "any"
            ),
            name_across_multiple_dates=(
                "name_across_multiple_dates", "any"
            ),
            multiple_camera_observations=(
                "multiple_camera_observations", "any"
            ),
            compound_name=("compound_name", "any"),
            requires_priority_review=(
                "requires_priority_review", "any"
            ),
        )
        .reset_index()
    )

    candidate_review["review_status"] = "pending"
    candidate_review["confirmed_fire_id"] = pd.NA
    candidate_review["evidence_source"] = pd.NA
    candidate_review["review_notes"] = pd.NA

    candidate_review = candidate_review.sort_values(
        ["requires_priority_review", "date", "fire_name"],
        ascending=[False, True, True],
    ).reset_index(drop=True)

    # Etape 2 : detecter les rapprochements potentiels.
    links = detect_potential_links(
        events,
        generic_max_days=generic_max_days,
    )

    # Etape 3 : construire les groupes conservateurs.
    grouped = build_leakage_groups(
        events,
        links,
    )

    # Calculer les statistiques des groupes.
    group_summary = (
        grouped.groupby("leakage_group_id")
        .agg(
            candidate_count=(
                "candidate_event_id", "nunique"
            ),
            sequence_count=("sequence_id", "size"),
            image_count=("image_count", "sum"),
            candidate_ids=(
                "candidate_event_id",
                lambda values: " | ".join(
                    sorted(set(values))
                ),
            ),
        )
        .reset_index()
        .sort_values(
            ["candidate_count", "image_count"],
            ascending=False,
        )
        .reset_index(drop=True)
    )

    # Etape 4 : enrichir le manifest local.
    grouped_manifest = enrich_manifest(
        manifest,
        grouped,
    )

    # Etape 5 : construire le split global.
    global_split = build_provisional_split(
        grouped,
        links,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    # Etape 6 : projeter le split sur les images locales.
    local_split = project_provisional_split(
        grouped_manifest,
        global_split,
    )

    # Calculer les statistiques globales.
    split_names = ["train", "val", "test"]

    global_summary = (
        global_split.groupby("provisional_split")
        .agg(
            groups=("leakage_group_id", "nunique"),
            candidates=("candidate_event_id", "nunique"),
            sequences=("sequence_id", "size"),
            images=("image_count", "sum"),
        )
        .reindex(split_names)
        .reset_index()
    )

    total_images = int(events["image_count"].sum())

    global_summary["image_percentage"] = (
        100 * global_summary["images"] / total_images
    ).round(2)

    # Calculer les statistiques locales.
    local_aggregations = {
        "images": ("filename", "size"),
        "sequences": ("sequence_id", "nunique"),
        "groups": ("leakage_group_id", "nunique"),
    }

    if "has_official_bbox" in local_split.columns:

        local_aggregations["annotated_images"] = (
            "has_official_bbox", "sum"
        )

    local_summary = (
        local_split.groupby("provisional_split")
        .agg(**local_aggregations)
        .reindex(split_names, fill_value=0)
        .reset_index()
    )

    # Verifier la conservation des donnees globales.
    if len(global_split) != len(events):
        raise RuntimeError("Global sequence count changed")

    if global_summary["images"].sum() != total_images:
        raise RuntimeError("Global image count changed")

    if candidate_review["image_count"].sum() != total_images:
        raise RuntimeError("Candidate image count changed")

    if group_summary["image_count"].sum() != total_images:
        raise RuntimeError("Group image count changed")

    # Verifier la conservation des donnees locales.
    if len(local_split) != len(manifest):
        raise RuntimeError("Local image count changed")

    pd.testing.assert_frame_equal(
        local_split[manifest.columns].reset_index(drop=True),
        manifest.reset_index(drop=True),
    )

    # Verifier les liens potentiels entre les splits.
    candidate_mapping = (
        global_split.drop_duplicates("candidate_event_id")
        .set_index("candidate_event_id")
        ["provisional_split"]
        .to_dict()
    )

    crossing_links = sum(
        candidate_mapping[row.candidate_a]
        != candidate_mapping[row.candidate_b]
        for row in links.itertuples(index=False)
    )

    if crossing_links:
        raise RuntimeError("Potential links cross splits")

    # Preparer tous les rapports avant leur sauvegarde.
    reports = {
        "candidate_event_sequences.csv": events,
        "candidate_event_review.csv": candidate_review,
        "potential_event_links.csv": links,
        "leakage_group_sequences.csv": grouped,
        "leakage_group_summary.csv": group_summary,
        "dataset_manifest_grouped.csv": grouped_manifest,
        "provisional_split_sequences.csv": global_split,
        "dataset_manifest_provisional_split.csv": local_split,
        "global_split_summary.csv": global_summary,
        "local_split_summary.csv": local_summary,
    }

    # Exporter uniquement apres les controles.
    for name, dataframe in reports.items():

        save_csv_atomic(
            dataframe,
            paths[name],
        )

    # Construire le resume final.
    summary = {
        "sequences": len(events),
        "inventory_images": total_images,
        "candidate_groups": events[
            "candidate_event_id"
        ].nunique(),
        "potential_links": len(links),
        "leakage_groups": grouped[
            "leakage_group_id"
        ].nunique(),
        "local_images": len(local_split),
        "crossing_links": crossing_links,
        "confirmed_fire_ids": int(
            grouped["fire_id"].notna().sum()
        ),
        "empty_local_splits": local_summary.loc[
            local_summary["images"].eq(0),
            "provisional_split",
        ].tolist(),
        "seed": seed,
        "split_status": "provisional",
        "reports": len(reports),
    }

    print("=== FIGLIB EVENT PIPELINE ===")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\n=== GLOBAL SPLIT ===")
    print(global_summary.to_string(index=False))

    print("\n=== LOCAL SPLIT ===")
    print(local_summary.to_string(index=False))

    print("\nOutput directory:", output_dir)

    print("\nFIGLIB EVENT PIPELINE: PASSED")

    return summary


def main():
    """Point d'entree de la ligne de commande."""

    parser = argparse.ArgumentParser(
        description=(
            "Build provisional FIgLib event groups and splits"
        )
    )

    parser.add_argument(
        "--inventory",
        type=Path,
        default=DEFAULT_INVENTORY,
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--generic-max-days",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.70,
    )

    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    run_event_pipeline(
        inventory_path=args.inventory,
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        generic_max_days=args.generic_max_days,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
