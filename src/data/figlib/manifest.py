
"""
Module M1 — Construction du manifeste FIgLib.

Objectif :
Regrouper les métadonnées de plusieurs séquences
dans un seul DataFrame.
"""

from pathlib import Path

import pandas as pd

# Importer notre fonction d'extraction des métadonnées.
from src.data.figlib.metadata import extract_sequence_metadata


def build_manifest(dataset_dir: Path) -> pd.DataFrame:
    """
    Construire un manifeste à partir des séquences FIgLib.

    Paramètres :
    dataset_dir : dossier contenant les séquences.

    Retour :
    DataFrame avec les métadonnées des images.
    """

    # Convertir le chemin en objet Path.
    dataset_dir = Path(dataset_dir)

    # Vérifier que le dossier existe.
    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"Dossier introuvable : {dataset_dir}"
        )

    # Préparer une liste pour les métadonnées.
    all_metadata = []

    # Parcourir les dossiers des séquences.
    for sequence_dir in sorted(dataset_dir.iterdir()):

        # Ignorer les fichiers qui ne sont pas des dossiers.
        if not sequence_dir.is_dir():
            continue

        # Récupérer l'identifiant de la séquence.
        sequence_id = sequence_dir.name

        # Extraire les métadonnées des images.
        df = extract_sequence_metadata(
            sequence_dir=sequence_dir,
            sequence_id=sequence_id,
        )

        # Ajouter le chemin relatif de chaque image.
        df["image_path"] = df["filename"].apply(
            lambda filename: (
                Path(sequence_id) / filename
            ).as_posix()
        )

        # Ajouter la séquence au manifeste.
        all_metadata.append(df)

    # Vérifier qu'au moins une séquence a été trouvée.
    if not all_metadata:
        raise ValueError("Aucune séquence FIgLib trouvée")

    # Regrouper les métadonnées.
    manifest = pd.concat(
        all_metadata,
        ignore_index=True,
    )

    # Ne pas inventer les identifiants des incendies.
    manifest["fire_id"] = pd.NA

    # Ne pas attribuer de split avant validation.
    manifest["split"] = pd.NA

    # Trier les images par séquence et par temps.
    manifest = manifest.sort_values(
        ["sequence_id", "relative_seconds"]
    ).reset_index(drop=True)

    return manifest
