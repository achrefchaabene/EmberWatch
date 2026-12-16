import csv
import os

from pathlib import Path
from datetime import datetime, timezone
from tempfile import NamedTemporaryFile


REPORT_PATH = Path(
    "data/processed/figlib/download_report.csv"
)


# Definir les colonnes du rapport.
REPORT_FIELDS = [
    "sequence_id",
    "sequence_url",
    "archive_url",
    "action",
    "processing_status",
    "expected_count",
    "local_count",
    "valid_count",
    "missing_count",
    "invalid_count",
    "extra_count",
    "archive_path",
    "size_bytes",
    "sha256",
    "attempts",
    "duration_seconds",
    "error",
    "updated_at_utc",
]


def load_download_report(
    report_path: Path = REPORT_PATH,
) -> dict:
    """
    Charger les resultats deja enregistres.
    """

    report_path = Path(report_path)

    if not report_path.exists():
        return {}

    with report_path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as stream:

        reader = csv.DictReader(stream)

        # Verifier la structure du rapport.
        if reader.fieldnames != REPORT_FIELDS:
            raise ValueError("Structure CSV invalide")

        records = {}

        for row in reader:

            sequence_id = row["sequence_id"]

            if not sequence_id:
                raise ValueError("Identifiant manquant")

            if sequence_id in records:
                raise ValueError(
                    f"Sequence dupliquee : {sequence_id}"
                )

            records[sequence_id] = row

        return records


def save_download_result(
    result: dict,
    report_path: Path = REPORT_PATH,
) -> dict:
    """
    Enregistrer ou actualiser le resultat d'une sequence.

    Utiliser un fichier temporaire puis un remplacement
    atomique pour proteger le rapport existant.
    """

    report_path = Path(report_path)

    sequence_id = result.get("sequence_id")

    if not sequence_id:
        raise ValueError("Identifiant de sequence manquant")

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Charger les resultats precedents.
    records = load_download_report(report_path)

    # Recuperer les informations du telechargement.
    download_info = result.get("download_info") or {}

    # Construire une ligne normalisee.
    row = {
        field: result.get(field, "")
        for field in REPORT_FIELDS
    }

    # Recuperer les metadonnees precedentes.
    previous = records.get(sequence_id, {})

    # Conserver les metadonnees historiques lors d'une reprise.
    for field in ("size_bytes", "sha256", "attempts"):

        value = download_info.get(field, row[field])

        # Ne pas perdre les informations si aucun nouveau
        # telechargement n'a ete effectue.
        if value in ("", None) and not download_info:
            value = previous.get(field, "")

        row[field] = value

    # Conserver le chemin si l'archive reste identique.
    if not row["archive_path"] and not download_info:
        row["archive_path"] = previous.get(
            "archive_path", ""
        )

    row["updated_at_utc"] = (
        datetime.now(timezone.utc).isoformat()
    )

    # Actualiser la sequence sans creer de doublon.
    records[sequence_id] = row

    temp_path = None

    try:

        # Ecrire le rapport sur le meme disque.
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=report_path.parent,
            prefix=".download_report_",
            suffix=".tmp",
            delete=False,
        ) as stream:

            temp_path = Path(stream.name)

            writer = csv.DictWriter(
                stream,
                fieldnames=REPORT_FIELDS,
            )

            writer.writeheader()

            for key in sorted(records):
                writer.writerow(records[key])

            # Forcer l'ecriture des donnees.
            stream.flush()
            os.fsync(stream.fileno())

        # Remplacer le rapport apres ecriture complete.
        os.replace(temp_path, report_path)

    finally:

        # Nettoyer le fichier temporaire si necessaire.
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    return row
