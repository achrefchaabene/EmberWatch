
"""
Module M1 — Extraction des métadonnées FIgLib.

Ce module permet de :
1. Lire les images JPG d'une séquence FIgLib.
2. Extraire les informations temporelles des noms de fichiers.
3. Vérifier que les images sont valides.
4. Récupérer les dimensions des images.
5. Organiser les métadonnées dans un DataFrame pandas.
"""

# Path permet de manipuler les chemins des fichiers et dossiers.
from pathlib import Path

# datetime permet de convertir les timestamps en dates lisibles.
# timezone permet de préciser le fuseau horaire UTC.
from datetime import datetime, timezone

# pandas permet de créer et manipuler des tableaux de données.
import pandas as pd

# Pillow permet d'ouvrir et de vérifier les images.
from PIL import Image


def extract_sequence_metadata(
    sequence_dir: Path,
    sequence_id: str,
) -> pd.DataFrame:
    """
    Extraire les métadonnées d'une séquence d'images FIgLib.

    Paramètres
    ----------
    sequence_dir : Path
        Chemin du dossier contenant les images JPG.

    sequence_id : str
        Identifiant de la séquence FIgLib.

    Retour
    ------
    pd.DataFrame
        Tableau contenant les métadonnées des images.
    """

    # Convertir le chemin fourni en objet Path.
    sequence_dir = Path(sequence_dir)

    # Vérifier que le dossier existe.
    if not sequence_dir.is_dir():
        raise FileNotFoundError(
            f"Dossier introuvable : {sequence_dir}"
        )

    # Initialiser une liste pour stocker les métadonnées.
    records = []

    # Parcourir les images JPG du dossier dans l'ordre alphabétique.
    for image_path in sorted(sequence_dir.glob("*.jpg")):

        try:
            # Exemple de nom :
            # 1465065660_+00060.jpg
            #
            # 1465065660 : timestamp Unix
            # +00060     : temps relatif en secondes

            # Séparer le timestamp et le temps relatif.
            timestamp_str, relative_str = image_path.stem.split("_", 1)

            # Convertir le timestamp Unix en date UTC.
            timestamp = datetime.fromtimestamp(
                int(timestamp_str),
                tz=timezone.utc,
            ).isoformat()

            # Convertir le temps relatif en entier.
            relative_seconds = int(relative_str)

            # Vérifier que le fichier image est valide.
            # verify() détecte certaines erreurs de fichier.
            with Image.open(image_path) as image:
                image.verify()

            # Rouvrir l'image pour récupérer ses dimensions.
            with Image.open(image_path) as image:
                width, height = image.size

            # Enregistrer les métadonnées de l'image.
            records.append({
                "sequence_id": sequence_id,
                "filename": image_path.name,
                "timestamp_utc": timestamp,
                "relative_seconds": relative_seconds,
                "width": width,
                "height": height,
            })

        # Gérer les erreurs de format ou de lecture.
        except (ValueError, OSError, OverflowError) as error:
            raise ValueError(
                f"Image invalide : {image_path.name}"
            ) from error

    # Vérifier qu'au moins une image a été trouvée.
    if not records:
        raise ValueError(
            f"Aucune image JPG trouvée dans {sequence_dir}"
        )

    # Transformer la liste des métadonnées en tableau pandas.
    df = pd.DataFrame(records)

    # Trier les images selon leur temps relatif.
    # reset_index permet de réinitialiser les indices du tableau.
    df = df.sort_values(
        "relative_seconds"
    ).reset_index(drop=True)

    # Calculer le temps écoulé entre deux images successives.
    # La première image aura NaN car elle n'a pas d'image précédente.
    df["time_gap_seconds"] = df["relative_seconds"].diff()

    # Retourner le tableau final pour les prochaines étapes M1.
    return df
