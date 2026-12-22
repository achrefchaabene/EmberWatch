"""Chargement et validation des annotations officielles FIgLib."""

import re
from pathlib import PurePosixPath

import pandas as pd


REQUIRED_COLUMNS = [
    "MinX", "MinY", "MaxX", "MaxY", "Filename"
]

OUTPUT_COLUMNS = [
    "sequence_id",
    "filename",
    "xmin",
    "ymin",
    "xmax",
    "ymax",
    "relative_seconds",
    "annotation_source",
]


def parse_annotation_csv(
    source,
    sequence_id: str,
) -> pd.DataFrame:
    """Lire et normaliser un fichier CSV officiel."""

    # Valider l'identifiant de la sequence.
    if not re.fullmatch(
        r"\d{8}(?:\.\d{6})?[_-][A-Za-z0-9_-]+",
        sequence_id,
    ):
        raise ValueError("Invalid sequence identifier")

    # Lire le CSV avec son en-tete officiel.
    df = pd.read_csv(source)

    df.columns = df.columns.str.strip()

    if list(df.columns) != REQUIRED_COLUMNS:
        raise ValueError("Invalid annotation columns")

    if df.empty:
        raise ValueError("Empty annotation file")

    if df.isna().any().any():
        raise ValueError("Missing annotation values")

    # Convertir et verifier les coordonnees.
    coordinates = ["MinX", "MinY", "MaxX", "MaxY"]

    for column in coordinates:

        values = pd.to_numeric(
            df[column],
            errors="raise",
        )

        if (
            (values < 0).any()
            or (values % 1 != 0).any()
        ):
            raise ValueError(
                f"Invalid coordinates: {column}"
            )

        df[column] = values.astype("int64")

    # Refuser les bounding boxes invalides.
    if (
        (df["MaxX"] <= df["MinX"]).any()
        or (df["MaxY"] <= df["MinY"]).any()
    ):
        raise ValueError("Invalid bounding box geometry")

    records = []

    # Extraire les identifiants sans utiliser les chemins
    # distants comme chemins locaux.
    for row in df.itertuples(index=False):

        path = PurePosixPath(
            str(row.Filename).replace("\\", "/")
        )

        if path.parent.name != sequence_id:
            raise ValueError("Sequence mismatch")

        filename = path.name

        match = re.fullmatch(
            r"\d+_([+-]\d+)\.jpg",
            filename,
        )

        if match is None:
            raise ValueError(
                f"Invalid image filename: {filename}"
            )

        records.append({
            "sequence_id": sequence_id,
            "filename": filename,
            "xmin": row.MinX,
            "ymin": row.MinY,
            "xmax": row.MaxX,
            "ymax": row.MaxY,
            "relative_seconds": int(match.group(1)),
            "annotation_source": "HPWREN_OFFICIAL_CSV",
        })

    result = pd.DataFrame(
        records,
        columns=OUTPUT_COLUMNS,
    )

    # Refuser les annotations strictement dupliquees.
    if result.duplicated().any():
        raise ValueError("Duplicate bounding boxes")

    return result.sort_values(
        ["sequence_id", "relative_seconds", "filename"]
    ).reset_index(drop=True)
