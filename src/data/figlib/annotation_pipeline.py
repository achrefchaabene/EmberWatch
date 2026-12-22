"""Pipeline de recuperation des annotations officielles FIgLib."""

from io import StringIO
from pathlib import PurePosixPath
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests

from bs4 import BeautifulSoup

from src.data.figlib.annotations import parse_annotation_csv


BASE_URL = (
    "https://cdn.hpwren.ucsd.edu/"
    "HPWREN-FIgLib-Data/Miscellaneous/Labels/"
    "HPWREN-BB/"
)

CSV_INDEX_URL = BASE_URL + "CSV/index.html"


def discover_annotation_urls(
    session: requests.Session,
) -> dict[str, str]:
    """Identifier les fichiers CSV officiels disponibles."""

    response = session.get(
        CSV_INDEX_URL,
        timeout=60,
    )

    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    urls = {}

    # Identifier et valider les liens officiels.
    for link in soup.find_all("a", href=True):

        url = urljoin(CSV_INDEX_URL, link["href"])
        parsed = urlparse(url)

        if not parsed.path.lower().endswith(".csv"):
            continue

        path = PurePosixPath(parsed.path)

        if (
            parsed.scheme != "https"
            or parsed.netloc != "cdn.hpwren.ucsd.edu"
            or str(path.parent) != urlparse(
                BASE_URL + "CSV"
            ).path
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                f"Unexpected annotation URL: {url}"
            )

        sequence_id = path.stem

        if sequence_id in urls and urls[sequence_id] != url:
            raise ValueError(
                f"Conflicting URLs: {sequence_id}"
            )

        urls[sequence_id] = url

    if not urls:
        raise ValueError("No official annotation CSV found")

    return dict(sorted(urls.items()))


def fetch_official_annotations(
    session: requests.Session,
) -> pd.DataFrame:
    """Recuperer et normaliser les annotations CSV."""

    urls = discover_annotation_urls(session)

    frames = []

    # Reutiliser le chargeur deja valide.
    for sequence_id, csv_url in urls.items():

        response = session.get(
            csv_url,
            timeout=60,
        )

        response.raise_for_status()

        df = parse_annotation_csv(
            StringIO(response.text),
            sequence_id,
        )

        # Conserver la provenance des annotations.
        df["csv_source_url"] = csv_url

        df["xml_source_url"] = df["filename"].map(
            lambda filename: (
                BASE_URL
                + f"VOC/{sequence_id}/"
                + filename.replace("+", "%2B")
                + ".xml"
            )
        )

        frames.append(df)

    # Consolider les annotations dans une seule table.
    result = pd.concat(
        frames,
        ignore_index=True,
    )

    if result.duplicated().any():
        raise ValueError("Duplicate official annotations")

    return result.sort_values(
        ["sequence_id", "relative_seconds", "filename"]
    ).reset_index(drop=True)


def merge_annotations_with_manifest(
    manifest: pd.DataFrame,
    annotations: pd.DataFrame,
) -> pd.DataFrame:
    """Enrichir le manifest sans perdre ni dupliquer les images."""

    keys = ["sequence_id", "filename"]

    coordinates = ["xmin", "ymin", "xmax", "ymax"]

    required_manifest = set(keys + ["width", "height"])

    required_annotations = set(keys + coordinates)

    # Verifier les colonnes obligatoires.
    if not required_manifest.issubset(manifest.columns):
        raise ValueError("Missing manifest columns")

    if not required_annotations.issubset(annotations.columns):
        raise ValueError("Missing annotation columns")

    # Refuser les identifiants manquants.
    if manifest[keys].isna().any().any():
        raise ValueError("Missing manifest identifiers")

    if annotations[keys].isna().any().any():
        raise ValueError("Missing annotation identifiers")

    # Garantir une seule ligne par image dans le manifest.
    if manifest.duplicated(keys).any():
        raise ValueError("Duplicate manifest images")

    if annotations.duplicated(keys + coordinates).any():
        raise ValueError("Duplicate bounding boxes")

    generated_columns = {
        "bbox_count",
        "has_official_bbox",
        "annotation_status",
        "smoke_present",
    }

    # Eviter d'ecraser des informations deja presentes.
    if generated_columns.intersection(manifest.columns):
        raise ValueError("Manifest already contains annotation fields")

    # Selectionner uniquement les annotations des images locales.
    matched = annotations.merge(
        manifest[keys + ["width", "height"]],
        on=keys,
        how="inner",
        validate="many_to_one",
    )

    # Verifier les dimensions des images annotees.
    dimensions = matched[["width", "height"]]

    if dimensions.isna().any().any():
        raise ValueError("Missing image dimensions")

    if (dimensions <= 0).any().any():
        raise ValueError("Invalid image dimensions")

    # Verifier les coordonnees par rapport aux images locales.
    if matched[coordinates].isna().any().any():
        raise ValueError("Missing bounding box coordinates")

    invalid = (
        (matched["xmin"] < 0)
        | (matched["ymin"] < 0)
        | (matched["xmax"] <= matched["xmin"])
        | (matched["ymax"] <= matched["ymin"])
        | (matched["xmax"] >= matched["width"])
        | (matched["ymax"] >= matched["height"])
    )

    if invalid.any():
        raise ValueError("Bounding boxes outside image dimensions")

    # Compter les bounding boxes pour chaque image.
    counts = (
        matched.groupby(keys)
        .size()
        .rename("bbox_count")
        .reset_index()
    )

    # Conserver toutes les images du manifest initial.
    result = manifest.merge(
        counts,
        on=keys,
        how="left",
        validate="one_to_one",
        sort=False,
    )

    result["bbox_count"] = (
        result["bbox_count"]
        .fillna(0)
        .astype("int64")
    )

    result["has_official_bbox"] = result["bbox_count"] > 0

    result["annotation_status"] = "unannotated"

    result.loc[
        result["has_official_bbox"],
        "annotation_status",
    ] = "official_bbox"

    # Ne jamais deduire automatiquement la presence de fumee.
    result["smoke_present"] = pd.Series(
        pd.NA,
        index=result.index,
        dtype="Int64",
    )

    # Verifier la conservation des donnees originales.
    pd.testing.assert_frame_equal(
        result[manifest.columns].reset_index(drop=True),
        manifest.reset_index(drop=True),
    )

    return result


def save_csv_atomic(
    dataframe: pd.DataFrame,
    output_path,
) -> None:
    """Enregistrer un CSV sans exposer un fichier incomplet."""

    import os
    import tempfile
    from pathlib import Path

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Refuser l'ecrasement d'un fichier existant.
    if output_path.exists():
        raise FileExistsError(output_path)

    temporary_path = None

    try:

        # Creer le fichier temporaire sur le meme disque.
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            suffix=".tmp",
            dir=output_path.parent,
            delete=False,
        ) as temporary:

            temporary_path = Path(temporary.name)

            dataframe.to_csv(
                temporary,
                index=False,
            )

            temporary.flush()
            os.fsync(temporary.fileno())

        # Publier le fichier complet sans ecrasement.
        os.link(temporary_path, output_path)

    finally:

        # Nettoyer le fichier temporaire en cas d'erreur.
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def run_annotation_pipeline(
    manifest_path,
    output_dir,
    verify_xml: bool = False,
) -> dict:
    """Executer la recuperation, la fusion et les exports."""

    from pathlib import Path

    manifest_path = Path(manifest_path)
    output_dir = Path(output_dir)

    annotations_path = (
        output_dir / "official_annotations_auto.csv"
    )

    enriched_path = (
        output_dir / "dataset_manifest_annotated_auto.csv"
    )

    # Verifier les destinations avant les requetes reseau.
    for path in [annotations_path, enriched_path]:

        if path.exists():
            raise FileExistsError(path)

    # Charger le manifest original.
    manifest = pd.read_csv(manifest_path)

    # Recuperer les annotations officielles.
    with requests.Session() as session:

        annotations = fetch_official_annotations(
            session
        )

    # Identifier les images disponibles dans le manifest.
    keys = ["sequence_id", "filename"]

    local_keys = set(
        manifest[keys].itertuples(
            index=False,
            name=None,
        )
    )

    annotations["image_available_locally"] = [
        key in local_keys
        for key in annotations[keys].itertuples(
            index=False,
            name=None,
        )
    ]

    # Activer la validation XML uniquement sur demande.
    if verify_xml:

        from src.data.figlib.xml_annotations import (
            validate_csv_xml_consistency,
        )

        with requests.Session() as session:

            annotations = validate_csv_xml_consistency(
                annotations=annotations,
                session=session,
                manifest=manifest,
            )

    else:

        # Ne pas attribuer une classe XML non verifiee.
        annotations["official_class"] = "unknown"

    # Enrichir le manifest local.
    enriched = merge_annotations_with_manifest(
        manifest,
        annotations,
    )

    # Enregistrer les deux fichiers normalises.
    save_csv_atomic(
        annotations,
        annotations_path,
    )

    save_csv_atomic(
        enriched,
        enriched_path,
    )

    summary = {
        "annotation_sequences": int(
            annotations["sequence_id"].nunique()
        ),
        "bounding_boxes": len(annotations),
        "local_images": len(enriched),
        "annotated_local_images": int(
            enriched["has_official_bbox"].sum()
        ),
        "unannotated_local_images": int(
            (~enriched["has_official_bbox"]).sum()
        ),
        "unknown_smoke_labels": int(
            enriched["smoke_present"].isna().sum()
        ),
    }

    # Ajouter les statistiques de validation XML.
    if verify_xml:

        summary["xml_verified_boxes"] = int(
            annotations["xml_verified"].sum()
        )

        summary["xml_verified_images"] = len(
            annotations[keys].drop_duplicates()
        )

        summary["local_dimensions_verified"] = len(
            annotations.loc[
                annotations["local_dimensions_verified"],
                keys,
            ].drop_duplicates()
        )

        summary["official_classes"] = (
            annotations["official_class"]
            .value_counts()
            .to_dict()
        )

    print("=== AUTOMATED ANNOTATION PIPELINE ===")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("Annotations output:", annotations_path)
    print("Manifest output:", enriched_path)

    print("ANNOTATION PIPELINE: COMPLETED")

    return summary


def main():
    """Fournir une interface en ligne de commande."""

    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Official FIgLib annotation pipeline"
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/processed/figlib/dataset_manifest.csv"
        ),
        help="Path to the original image manifest",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/figlib"),
        help="Directory for generated annotation files",
    )

    parser.add_argument(
        "--verify-xml",
        action="store_true",
        help="Validate official CSV/XML consistency",
    )

    args = parser.parse_args()

    run_annotation_pipeline(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        verify_xml=args.verify_xml,
    )


if __name__ == "__main__":
    main()
