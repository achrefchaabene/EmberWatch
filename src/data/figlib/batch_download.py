import argparse
import shutil
import time

from pathlib import Path, PurePosixPath
from urllib.parse import urlparse, unquote

import pandas as pd

from src.data.figlib.downloader import get_image_urls

from src.data.figlib.archive_downloader import (
    get_archive_urls,
    process_sequence,
)

from src.data.figlib.download_report import (
    save_download_result,
)


INVENTORY_PATH = Path(
    "data/processed/figlib/sequence_inventory.csv"
)

OUTPUT_ROOT = Path("data/raw/figlib")

ARCHIVE_ROOT = Path("data/raw/figlib_archives")

REPORT_PATH = Path(
    "data/processed/figlib/download_report.csv"
)

GIB = 1024 ** 3

MIN_DATA_FREE_GIB = 5

MIN_SYSTEM_FREE_GIB = 15

REQUEST_DELAY = 1.0


def load_inventory(path=INVENTORY_PATH):
    """Charger et valider les sequences exploitables."""

    df = pd.read_csv(path)

    required = {
        "sequence_id",
        "sequence_url",
        "image_count",
        "status",
    }

    if not required.issubset(df.columns):
        raise ValueError("Inventaire incomplet")

    if df["sequence_id"].isna().any():
        raise ValueError("Identifiant manquant")

    if df["sequence_id"].duplicated().any():
        raise ValueError("Identifiants dupliques")

    allowed = {"success", "excluded_empty"}

    if not df["status"].isin(allowed).all():
        raise ValueError("Erreurs non resolues dans l'inventaire")

    valid = df[df["status"] == "success"].copy()

    if valid.empty:
        raise ValueError("Aucune sequence exploitable")

    counts = pd.to_numeric(
        valid["image_count"],
        errors="raise",
    )

    if counts.isna().any() or (counts <= 0).any():
        raise ValueError("Nombre d'images invalide")

    if (counts % 1 != 0).any():
        raise ValueError("Nombre d'images non entier")

    if valid["sequence_url"].isna().any():
        raise ValueError("URL de sequence manquante")

    valid["image_count"] = counts.astype(int)

    return valid.sort_values("sequence_id")


def check_disk_space(full_download=False):
    """Verifier les ressources avant traitement."""

    data_drive = Path.cwd().anchor

    free_data = shutil.disk_usage(
        data_drive
    ).free / GIB

    free_system = shutil.disk_usage(
        "C:/"
    ).free / GIB

    required = 60 if full_download else MIN_DATA_FREE_GIB

    if free_data < required:
        raise RuntimeError(
            f"Espace disque insuffisant : {free_data:.2f} GiB"
        )

    if free_system < MIN_SYSTEM_FREE_GIB:
        raise RuntimeError(
            f"Disque systeme insuffisant : {free_system:.2f} GiB"
        )


def run_batch(limit=None, dry_run=False):
    """Executer le pipeline sequentiel FIgLib."""

    if limit is not None and limit <= 0:
        raise ValueError("La limite doit etre positive")

    inventory = load_inventory()

    # Limiter le nombre de sequences pour les essais.
    if limit is not None:
        inventory = inventory.head(limit)

    print("Selected sequences:", len(inventory))

    print(
        "Expected images:",
        int(inventory["image_count"].sum()),
    )

    # Le mode simulation ne modifie aucune donnee.
    if dry_run:

        print("DRY RUN: PASSED")

        return {
            "selected": len(inventory),
            "status": "dry_run",
        }

    # Verifier les ressources avant tout telechargement.
    check_disk_space(full_download=limit is None)

    archives = get_archive_urls()

    counters = {
        "completed": 0,
        "skipped": 0,
        "manual_review": 0,
        "error": 0,
    }

    for row in inventory.itertuples(index=False):

        # Arreter le traitement si le disque devient critique.
        check_disk_space()

        sequence_id = row.sequence_id

        start = time.monotonic()

        result = {
            "sequence_id": sequence_id,
            "sequence_url": row.sequence_url,
            "archive_url": archives.get(sequence_id, ""),
            "expected_count": int(row.image_count),
        }

        try:

            # Verifier la disponibilite de l'archive.
            if sequence_id not in archives:
                raise ValueError("Archive officielle introuvable")

            # Recuperer les noms officiels des images.
            expected = {
                PurePosixPath(
                    unquote(urlparse(url).path)
                ).name
                for url in get_image_urls(row.sequence_url)
            }

            # Detecter une modification de la source.
            if len(expected) != int(row.image_count):
                raise ValueError(
                    "Nombre d'images different de l'inventaire"
                )

            # Executer le traitement avec reprise automatique.
            processed = process_sequence(
                sequence_id=sequence_id,
                archive_url=archives[sequence_id],
                expected_filenames=expected,
                output_root=OUTPUT_ROOT,
                archive_root=ARCHIVE_ROOT,
            )

            result.update(processed)

        except Exception as error:

            # Enregistrer l'erreur sans perdre les autres sequences.
            result["processing_status"] = "error"

            result["error"] = (
                f"{type(error).__name__}: {error}"
            )

        result["duration_seconds"] = round(
            time.monotonic() - start,
            2,
        )

        # Sauvegarder chaque resultat avant de continuer.
        save_download_result(result, REPORT_PATH)

        status = result["processing_status"]

        counters[status] += 1

        print(
            f"{sequence_id}: {status}",
            flush=True,
        )

        time.sleep(REQUEST_DELAY)

    print("\nBATCH SUMMARY")

    for status, count in counters.items():
        print(f"{status}: {count}")

    if counters["error"] or counters["manual_review"]:
        print("BATCH STATUS: PARTIAL")
    else:
        print("BATCH STATUS: COMPLETE")

    return counters


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Pipeline de telechargement FIgLib"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    run_batch(
        limit=args.limit,
        dry_run=args.dry_run,
    )
