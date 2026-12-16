"""Construction et projection du split provisoire FIgLib."""

import math

import pandas as pd


def build_provisional_split(
    events: pd.DataFrame,
    links: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Construire un split conservateur par groupe."""

    # Verifier les colonnes obligatoires.
    required = {
        "sequence_id",
        "candidate_event_id",
        "leakage_group_id",
        "leakage_group_status",
        "image_count",
        "fire_id",
    }

    if not required.issubset(events.columns):
        raise ValueError("Missing event columns")

    if not {"candidate_a", "candidate_b"}.issubset(links.columns):
        raise ValueError("Missing link columns")

    if events.empty:
        raise ValueError("Empty event dataset")

    # Proteger les donnees originales.
    result = events.copy()

    generated = {"provisional_split", "split_status"}

    if generated.intersection(result.columns):
        raise ValueError("Provisional split already assigned")

    # Verifier les identifiants.
    keys = [
        "sequence_id",
        "candidate_event_id",
        "leakage_group_id",
    ]

    for column in keys:

        if not result[column].map(
            lambda value: isinstance(value, str)
            and bool(value.strip())
        ).all():
            raise ValueError(f"Invalid {column}")

    if result["sequence_id"].duplicated().any():
        raise ValueError("Duplicate sequence identifiers")

    if result["fire_id"].notna().any():
        raise ValueError("Confirmed fire IDs already present")

    if not result["leakage_group_status"].eq("provisional").all():
        raise ValueError("Invalid leakage group status")

    # Verifier les proportions du split.
    test_ratio = round(1.0 - train_ratio - val_ratio, 15)

    ratios = {
        "train": train_ratio,
        "val": val_ratio,
        "test": test_ratio,
    }

    if not all(
        math.isfinite(ratio) and 0 < ratio < 1
        for ratio in ratios.values()
    ):
        raise ValueError("Invalid split ratios")

    # Verifier les nombres d'images.
    counts = pd.to_numeric(
        result["image_count"],
        errors="raise",
    )

    if (
        counts.isna().any()
        or not counts.map(math.isfinite).all()
        or counts.le(0).any()
        or counts.mod(1).ne(0).any()
    ):
        raise ValueError("Invalid image counts")

    # Verifier qu'un candidat appartient a un seul groupe.
    candidate_groups = (
        result.groupby("candidate_event_id")
        ["leakage_group_id"]
        .nunique()
    )

    if candidate_groups.gt(1).any():
        raise ValueError("Candidate crosses leakage groups")

    # Construire le mapping candidat vers groupe.
    candidate_mapping = (
        result.drop_duplicates("candidate_event_id")
        .set_index("candidate_event_id")
        ["leakage_group_id"]
        .to_dict()
    )

    # Verifier la coherence des liens potentiels.
    for row in links.itertuples(index=False):

        if (
            row.candidate_a not in candidate_mapping
            or row.candidate_b not in candidate_mapping
        ):
            raise ValueError("Unknown candidate reference")

        if (
            candidate_mapping[row.candidate_a]
            != candidate_mapping[row.candidate_b]
        ):
            raise ValueError("Potential link crosses groups")

    # Calculer les poids des groupes sans modifier les entrees.
    weighted = result[
        ["leakage_group_id", "sequence_id"]
    ].copy()

    weighted["image_count"] = counts.astype("int64")

    groups = (
        weighted.groupby("leakage_group_id")
        .agg(
            image_count=("image_count", "sum"),
            sequence_count=("sequence_id", "size"),
        )
        .reset_index()
    )

    if len(groups) < 3:
        raise ValueError("At least three leakage groups required")

    total_images = int(groups["image_count"].sum())

    targets = {
        split: total_images * ratio
        for split, ratio in ratios.items()
    }

    # Garantir un ordre reproductible avec une graine fixe.
    groups = (
        groups.sort_values("leakage_group_id")
        .sample(frac=1, random_state=seed)
        .sort_values(
            "image_count",
            ascending=False,
            kind="stable",
        )
        .reset_index(drop=True)
    )

    assigned = {
        split: 0
        for split in ratios
    }

    mapping = {}

    # Affecter chaque groupe entier selon son poids.
    for row in groups.itertuples(index=False):

        # Selectionner le plus grand deficit relatif.
        selected = max(
            ratios,
            key=lambda split: (
                targets[split] - assigned[split]
            ) / targets[split],
        )

        mapping[row.leakage_group_id] = selected

        assigned[selected] += int(row.image_count)

    # Ajouter uniquement des informations provisoires.
    result["provisional_split"] = (
        result["leakage_group_id"].map(mapping)
    )

    result["split_status"] = "provisional"

    # Verifier la couverture des trois ensembles.
    if result["provisional_split"].isna().any():
        raise RuntimeError("Missing split assignment")

    if set(result["provisional_split"]) != set(ratios):
        raise RuntimeError("Empty global split")

    # Verifier l'absence de chevauchement identifie.
    for column in keys:

        crossing = (
            result.groupby(column)["provisional_split"]
            .nunique()
            .gt(1)
            .any()
        )

        if crossing:
            raise RuntimeError(f"Split leakage: {column}")

    # Verifier la conservation exacte des donnees.
    pd.testing.assert_frame_equal(
        result[events.columns],
        events,
    )

    return result


def project_provisional_split(
    manifest: pd.DataFrame,
    global_split: pd.DataFrame,
) -> pd.DataFrame:
    """Projeter le split global sur les images locales."""

    keys = [
        "sequence_id",
        "candidate_event_id",
        "leakage_group_id",
    ]

    new_columns = [
        "provisional_split",
        "split_status",
    ]

    required_manifest = set(keys) | {
        "filename",
        "fire_id",
        "split",
    }

    # Verifier les schemas des deux entrees.
    if not required_manifest.issubset(manifest.columns):
        raise ValueError("Missing manifest columns")

    if not set(keys + new_columns).issubset(global_split.columns):
        raise ValueError("Missing global split columns")

    if manifest.empty or global_split.empty:
        raise ValueError("Empty input dataset")

    if set(new_columns).intersection(manifest.columns):
        raise ValueError("Provisional split already present")

    # Ne pas remplacer des identifiants definitifs.
    if manifest["fire_id"].notna().any():
        raise ValueError("Confirmed fire IDs already present")

    if manifest["split"].notna().any():
        raise ValueError("Definitive splits already present")

    if manifest[keys + ["filename"]].isna().any().any():
        raise ValueError("Missing manifest identifiers")

    if manifest.duplicated(["sequence_id", "filename"]).any():
        raise ValueError("Duplicate local images")

    # Construire le mapping global.
    mapping = global_split[keys + new_columns].copy()

    if mapping[keys].isna().any().any():
        raise ValueError("Missing global identifiers")

    if mapping["sequence_id"].duplicated().any():
        raise ValueError("Duplicate global sequences")

    if not mapping["provisional_split"].isin(
        ["train", "val", "test"]
    ).all():
        raise ValueError("Invalid provisional split")

    if not mapping["split_status"].eq("provisional").all():
        raise ValueError("Invalid split status")

    # Verifier la coherence du mapping global.
    for column in keys:

        if (
            mapping.groupby(column)["provisional_split"]
            .nunique()
            .gt(1)
            .any()
        ):
            raise ValueError(f"Global split leakage: {column}")

    # Projeter le split en conservant toutes les images.
    result = manifest.merge(
        mapping,
        on=keys,
        how="left",
        validate="many_to_one",
        sort=False,
    )

    if result["provisional_split"].isna().any():
        raise ValueError("Unmapped local images")

    # Verifier la conservation des images et annotations.
    pd.testing.assert_frame_equal(
        result[manifest.columns].reset_index(drop=True),
        manifest.reset_index(drop=True),
    )

    # Verifier les groupes locaux.
    for column in keys:

        if (
            result.groupby(column)["provisional_split"]
            .nunique()
            .gt(1)
            .any()
        ):
            raise RuntimeError(f"Local split leakage: {column}")

    return result
