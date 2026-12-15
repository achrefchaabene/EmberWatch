"""Identification des groupes candidats d'evenements FIgLib."""

import re

from datetime import datetime

import pandas as pd


# Format du prefixe temporel des sequences.
PREFIX_PATTERN = re.compile(
    r"^(?P<date>\d{8})"
    r"(?:\.(?P<time>\d{6}))?"
    r"[_-](?P<body>.+)$"
)


# Formats de cameras observes dans l'inventaire FIgLib.
CAMERA_PATTERN = re.compile(
    r"^(?P<fire_name>.+?)[_-]"
    r"(?P<camera>"
    r"[A-Za-z0-9]+-"
    r"(?:[nsew]|tcs\d+)-"
    r"(?:mobo|iqeye)"
    r"(?:-[cm])?"
    r")$",
    re.IGNORECASE,
)


def parse_sequence_identifier(sequence_id: str) -> dict:
    """Extraire les composantes candidates d'une sequence."""

    # Verifier le type et le format de l'identifiant.
    if not isinstance(sequence_id, str):
        raise ValueError("Invalid sequence identifier type")

    prefix = PREFIX_PATTERN.fullmatch(sequence_id)

    if prefix is None:
        raise ValueError(
            f"Invalid sequence prefix: {sequence_id}"
        )

    date = prefix.group("date")
    time = prefix.group("time")
    body = prefix.group("body")

    # Verifier la validite de la date et de l'heure.
    datetime.strptime(date, "%Y%m%d")

    if time is not None:
        datetime.strptime(
            date + time,
            "%Y%m%d%H%M%S",
        )

    # Utiliser le separateur explicite lorsqu'il existe.
    if "_" in body:

        fire_name, camera = body.rsplit("_", 1)

    else:

        match = CAMERA_PATTERN.fullmatch(body)

        if match is None:
            raise ValueError(
                f"Unknown camera format: {sequence_id}"
            )

        fire_name = match.group("fire_name")
        camera = match.group("camera")

    if not fire_name.strip() or not camera.strip():
        raise ValueError(
            f"Invalid sequence components: {sequence_id}"
        )

    # Normaliser le nom sans fusionner les alias.
    normalized_name = fire_name.casefold()

    # Regrouper les variantes couleur et mouvement.
    camera_base = re.sub(
        r"-[cm]$",
        "",
        camera.casefold(),
    )

    # Construire un identifiant candidat, non definitif.
    candidate_event_id = (
        f"{date}_{normalized_name}"
    )

    return {
        "sequence_id": sequence_id,
        "date": date,
        "time": time,
        "fire_name": fire_name,
        "normalized_name": normalized_name,
        "camera": camera,
        "camera_base": camera_base,
        "candidate_event_id": candidate_event_id,
    }


def build_candidate_events(
    inventory: pd.DataFrame,
) -> pd.DataFrame:
    """Construire les groupes candidats depuis l'inventaire."""

    required = {
        "sequence_id",
        "image_count",
        "status",
    }

    # Verifier les colonnes obligatoires.
    if not required.issubset(inventory.columns):
        raise ValueError("Missing inventory columns")

    valid = inventory.loc[
        inventory["status"] == "success"
    ].copy()

    if valid.empty:
        raise ValueError("No valid sequences")

    if valid["sequence_id"].isna().any():
        raise ValueError("Missing sequence identifiers")

    if valid["sequence_id"].duplicated().any():
        raise ValueError("Duplicate sequence identifiers")

    # Verifier les nombres d'images.
    counts = pd.to_numeric(
        valid["image_count"],
        errors="raise",
    )

    if (
        counts.isna().any()
        or (counts <= 0).any()
        or (counts % 1 != 0).any()
    ):
        raise ValueError("Invalid image counts")

    valid["image_count"] = counts.astype("int64")

    # Analyser chaque sequence valide.
    rows = [
        parse_sequence_identifier(sequence_id)
        for sequence_id in valid["sequence_id"]
    ]

    result = pd.DataFrame(rows)

    result = result.merge(
        valid[["sequence_id", "image_count"]],
        on="sequence_id",
        how="left",
        validate="one_to_one",
    )

    # Identifier les noms generiques.
    result["is_generic_name"] = (
        result["normalized_name"] == "fire"
    )

    # Identifier les dates avec plusieurs noms.
    result["multiple_names_same_date"] = (
        result.groupby("date")["normalized_name"]
        .transform("nunique")
        .gt(1)
    )

    # Identifier les noms presents sur plusieurs dates.
    result["name_across_multiple_dates"] = (
        result.groupby("normalized_name")["date"]
        .transform("nunique")
        .gt(1)
    )

    # Identifier les observations multiples par camera.
    result["multiple_camera_observations"] = (
        result.groupby(
            ["candidate_event_id", "camera_base"]
        )["sequence_id"]
        .transform("size")
        .gt(1)
    )

    # Signaler les noms composes pour une revue manuelle.
    result["compound_name"] = (
        result["fire_name"]
        .str.contains(r"[-_]")
    )

    # Ces indicateurs signalent des ambiguities connues.
    review_columns = [
        "is_generic_name",
        "multiple_names_same_date",
        "name_across_multiple_dates",
        "multiple_camera_observations",
        "compound_name",
    ]

    result["requires_priority_review"] = (
        result[review_columns].any(axis=1)
    )

    # Aucun evenement n'est confirme automatiquement.
    result["review_status"] = "pending"

    # Ne pas attribuer de fire_id definitif sans validation.
    result["fire_id"] = pd.NA

    # Verifier la conservation des sequences et des images.
    if len(result) != len(valid):
        raise ValueError("Sequence count changed")

    if result["image_count"].sum() != counts.sum():
        raise ValueError("Image count changed")

    return result.sort_values(
        ["date", "normalized_name", "sequence_id"]
    ).reset_index(drop=True)
