"""
Module M1 - Inventaire global du dataset FIgLib.

Projet : EmberWatch
Responsable : Role B
"""

import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.data.figlib.downloader import (
    get_sequence_urls,
    get_image_urls,
    EmptySequenceError,
)


# Chemin du fichier CSV de sortie.
OUTPUT_PATH = Path(
    "data/processed/figlib/sequence_inventory.csv"
)

# Pause entre les requetes pour limiter la charge du serveur.
REQUEST_DELAY = 1.0


def build_inventory() -> pd.DataFrame:
    """Construire l'inventaire des sequences FIgLib."""

    # Recuperer toutes les sequences disponibles.
    sequence_urls = get_sequence_urls()

    # Creer le dossier de sortie si necessaire.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    records = []

    # Parcourir les sequences avec une barre de progression.
    for sequence_url in tqdm(
        sequence_urls,
        desc="Inventaire FIgLib",
        unit="sequence",
    ):

        # Extraire l'identifiant de la sequence.
        sequence_id = sequence_url.rstrip("/").split("/")[-2]

        try:
            # Recuperer les liens uniques des images.
            image_urls = get_image_urls(sequence_url)

            record = {
                "sequence_id": sequence_id,
                "sequence_url": sequence_url,
                "image_count": len(image_urls),
                "status": "success",
                "error": "",
            }

        except EmptySequenceError as error:
            # Exclure uniquement les sequences confirmees vides.
            record = {
                "sequence_id": sequence_id,
                "sequence_url": sequence_url,
                "image_count": 0,
                "status": "excluded_empty",
                "error": str(error),
            }

        except Exception as error:
            # Enregistrer l'erreur sans interrompre l'inventaire.
            record = {
                "sequence_id": sequence_id,
                "sequence_url": sequence_url,
                "image_count": None,
                "status": "error",
                "error": str(error),
            }

        records.append(record)

        # Sauvegarder progressivement les resultats.
        pd.DataFrame(records).to_csv(
            OUTPUT_PATH,
            index=False,
            encoding="utf-8",
        )

        # Respecter un delai entre les requetes.
        time.sleep(REQUEST_DELAY)

    return pd.DataFrame(records)


def main():
    """Executer l'inventaire et afficher les statistiques."""

    inventory = build_inventory()

    successful = inventory[inventory["status"] == "success"]
    failed = inventory[inventory["status"] == "error"]
    excluded = inventory[inventory["status"] == "excluded_empty"]

    total_images = int(successful["image_count"].sum())

    print("\n=== FIGLIB DATASET INVENTORY ===")
    print("Total sequences:", len(inventory))
    print("Successful sequences:", len(successful))
    print("Failed sequences:", len(failed))
    print("Excluded empty sequences:", len(excluded))
    print("Total images counted:", total_images)
    print("CSV saved:", OUTPUT_PATH)

    if not failed.empty:
        print("INVENTORY STATUS: PARTIAL")
    elif not excluded.empty:
        print("INVENTORY STATUS: COMPLETE WITH EXCLUSIONS")
    else:
        print("INVENTORY STATUS: COMPLETE")


if __name__ == "__main__":
    main()
