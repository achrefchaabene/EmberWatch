"""Lecture et validation des annotations XML officielles FIgLib."""

import re
import xml.etree.ElementTree as ET

from pathlib import PurePosixPath

import pandas as pd


MAX_XML_BYTES = 1024 * 1024


def parse_annotation_xml(
    content: str,
    sequence_id: str,
    expected_filename: str,
) -> pd.DataFrame:
    """Normaliser une annotation XML au format Pascal VOC."""

    # Limiter la taille du document XML.
    if len(content.encode("utf-8")) > MAX_XML_BYTES:
        raise ValueError("XML document too large")

    # Refuser les declarations XML potentiellement dangereuses.
    if re.search(
        r"<!\s*(DOCTYPE|ENTITY)\b",
        content,
        flags=re.IGNORECASE,
    ):
        raise ValueError("Forbidden XML declaration")

    # Verifier le format des identifiants.
    if not re.fullmatch(
        r"\d{8}(?:\.\d{6})?[_-][A-Za-z0-9_-]+",
        sequence_id,
    ):
        raise ValueError("Invalid sequence identifier")

    if not re.fullmatch(
        r"\d+_[+-]\d+\.jpg",
        expected_filename,
    ):
        raise ValueError("Invalid image filename")

    # Analyser le document XML.
    try:
        root = ET.fromstring(content)

    except ET.ParseError as error:
        raise ValueError("Invalid XML document") from error

    if root.tag != "annotation":
        raise ValueError("Invalid XML root")

    def required_text(element, path):
        """Lire un champ XML obligatoire."""

        value = element.findtext(path)

        if value is None or not value.strip():
            raise ValueError(f"Missing XML field: {path}")

        return value.strip()

    def required_integer(element, path):
        """Lire une valeur entiere obligatoire."""

        value = required_text(element, path)

        if not re.fullmatch(r"-?\d+", value):
            raise ValueError(f"Invalid integer: {path}")

        return int(value)

    # Verifier la correspondance avec la sequence attendue.
    folder = required_text(root, "folder")

    folder_name = PurePosixPath(
        folder.replace("\\", "/")
    ).name

    if folder_name != sequence_id:
        raise ValueError("XML sequence mismatch")

    filename = required_text(root, "filename")

    if filename != expected_filename:
        raise ValueError("XML filename mismatch")

    # Extraire les dimensions declarees.
    width = required_integer(root, "size/width")
    height = required_integer(root, "size/height")

    if width <= 0 or height <= 0:
        raise ValueError("Invalid XML image dimensions")

    objects = root.findall("object")

    if not objects:
        raise ValueError("No annotated objects")

    rows = []

    # Extraire chaque objet sans modifier sa classe officielle.
    for obj in objects:

        official_class = required_text(obj, "name")

        xmin = required_integer(obj, "bndbox/xmin")
        ymin = required_integer(obj, "bndbox/ymin")
        xmax = required_integer(obj, "bndbox/xmax")
        ymax = required_integer(obj, "bndbox/ymax")

        # Appliquer la convention utilisee dans notre audit.
        if not (
            0 <= xmin < xmax < width
            and 0 <= ymin < ymax < height
        ):
            raise ValueError("Invalid XML bounding box")

        rows.append({
            "sequence_id": sequence_id,
            "filename": filename,
            "xmin": xmin,
            "ymin": ymin,
            "xmax": xmax,
            "ymax": ymax,
            "xml_width": width,
            "xml_height": height,
            "official_class": official_class,
        })

    result = pd.DataFrame(rows)

    # Refuser les objets strictement dupliques.
    if result.duplicated().any():
        raise ValueError("Duplicate XML objects")

    return result


def validate_csv_xml_consistency(
    annotations: pd.DataFrame,
    session,
    manifest: pd.DataFrame | None = None,
    request_delay: float = 0.5,
) -> pd.DataFrame:
    """Verifier la coherence CSV/XML et enrichir les annotations."""

    import hashlib
    import time

    from collections import Counter
    from urllib.parse import quote

    from src.data.figlib.annotation_pipeline import BASE_URL

    keys = ["sequence_id", "filename"]

    coordinates = ["xmin", "ymin", "xmax", "ymax"]

    required = set(
        keys + coordinates + ["xml_source_url"]
    )

    # Verifier les donnees avant les requetes reseau.
    if not required.issubset(annotations.columns):
        raise ValueError("Missing annotation columns")

    if annotations.empty:
        raise ValueError("Empty annotation table")

    if annotations[list(required)].isna().any().any():
        raise ValueError("Missing annotation values")

    if annotations.duplicated(keys + coordinates).any():
        raise ValueError("Duplicate CSV bounding boxes")

    if request_delay < 0:
        raise ValueError("Invalid request delay")

    local_dimensions = {}

    # Construire un index des dimensions locales.
    if manifest is not None:

        if not set(
            keys + ["width", "height"]
        ).issubset(manifest.columns):
            raise ValueError("Missing manifest columns")

        if manifest.duplicated(keys).any():
            raise ValueError("Duplicate manifest images")

        for row in manifest.itertuples(index=False):

            local_dimensions[
                (row.sequence_id, row.filename)
            ] = (row.width, row.height)

    frames = []

    total_images = len(
        annotations[keys].drop_duplicates()
    )

    groups = annotations.groupby(
        keys,
        sort=True,
    )

    # Recuperer un seul fichier XML par image.
    for index, ((sequence_id, filename), group) in enumerate(
        groups,
        start=1,
    ):

        if not re.fullmatch(
            r"\d{8}(?:\.\d{6})?[_-][A-Za-z0-9_-]+",
            sequence_id,
        ):
            raise ValueError("Invalid sequence identifier")

        if not re.fullmatch(
            r"\d+_[+-]\d+\.jpg",
            filename,
        ):
            raise ValueError("Invalid image filename")

        expected_url = (
            BASE_URL
            + f"VOC/{sequence_id}/"
            + quote(filename, safe="")
            + ".xml"
        )

        # Refuser les URL inattendues.
        if set(group["xml_source_url"]) != {expected_url}:
            raise ValueError(
                f"Unexpected XML URL: {filename}"
            )

        # Interdire les redirections HTTP.
        with session.get(
            expected_url,
            timeout=60,
            allow_redirects=False,
            stream=True,
        ) as response:

            response.raise_for_status()

            if response.status_code != 200:
                raise ValueError(
                    f"Unexpected HTTP status: {response.status_code}"
                )

            payload = bytearray()

            # Limiter la taille pendant le telechargement.
            for chunk in response.iter_content(
                chunk_size=8192
            ):

                payload.extend(chunk)

                if len(payload) > MAX_XML_BYTES:
                    raise ValueError("XML document too large")

        # Calculer une empreinte du contenu XML recu.
        xml_sha256 = hashlib.sha256(payload).hexdigest()

        xml = parse_annotation_xml(
            payload.decode("utf-8-sig"),
            sequence_id,
            filename,
        )

        # Comparer exactement les bounding boxes CSV et XML.
        csv_boxes = Counter(
            group[coordinates].itertuples(
                index=False,
                name=None,
            )
        )

        xml_boxes = Counter(
            xml[coordinates].itertuples(
                index=False,
                name=None,
            )
        )

        if csv_boxes != xml_boxes:
            raise ValueError(
                f"CSV/XML bounding box mismatch: {filename}"
            )

        image_key = (sequence_id, filename)

        # Comparer les dimensions XML aux images locales.
        if image_key in local_dimensions:

            actual_dimensions = local_dimensions[image_key]

            declared_dimensions = (
                xml.iloc[0]["xml_width"],
                xml.iloc[0]["xml_height"],
            )

            if actual_dimensions != declared_dimensions:
                raise ValueError(
                    f"Local/XML dimension mismatch: {filename}"
                )

        xml["xml_sha256"] = xml_sha256

        xml["local_dimensions_verified"] = (
            image_key in local_dimensions
        )

        frames.append(xml)

        # Afficher la progression sans surcharger le terminal.
        if index % 25 == 0 or index == total_images:

            print(
                f"XML validated: {index}/{total_images}",
                flush=True,
            )

        if index < total_images and request_delay:
            time.sleep(request_delay)

    verified = pd.concat(
        frames,
        ignore_index=True,
    )

    # Remplacer uniquement les champs issus de la validation XML.
    xml_fields = [
        "official_class",
        "xml_width",
        "xml_height",
        "xml_sha256",
        "local_dimensions_verified",
        "xml_verified",
    ]

    original = annotations.drop(
        columns=xml_fields,
        errors="ignore",
    )

    result = original.merge(
        verified,
        on=keys + coordinates,
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if len(result) != len(annotations):
        raise ValueError("Annotation count changed")

    if result["official_class"].isna().any():
        raise ValueError("Missing verified XML class")

    result["xml_verified"] = True

    return result
