
"""
Tests du module M1 — Construction du manifeste FIgLib.

Objectif :
Vérifier le regroupement des métadonnées
de plusieurs séquences sans données externes.
"""

import tempfile
from pathlib import Path

from PIL import Image

# Importer la fonction à tester.
from src.data.figlib.manifest import build_manifest


def test_build_manifest():
    """Vérifier la construction d'un manifeste multi-séquences."""

    # Créer un dossier temporaire.
    with tempfile.TemporaryDirectory() as temp_dir:

        dataset_dir = Path(temp_dir)

        # Définir deux séquences artificielles.
        sequences = {
            "sequence_A": [1465065600, 1465065660],
            "sequence_B": [1465065720, 1465065780],
        }

        # Créer les dossiers et les images.
        for sequence_id, timestamps in sequences.items():

            sequence_dir = dataset_dir / sequence_id
            sequence_dir.mkdir()

            for index, timestamp in enumerate(timestamps):

                # Générer un nom de fichier compatible FIgLib.
                filename = f"{timestamp}_{index * 60:+06d}.jpg"

                # Créer une image JPG artificielle.
                image = Image.new("RGB", (100, 100), "white")
                image.save(sequence_dir / filename)

        # Construire le manifeste.
        manifest = build_manifest(dataset_dir)

        # Vérifier le nombre total d'images.
        assert len(manifest) == 4

        # Vérifier le nombre de séquences.
        assert manifest["sequence_id"].nunique() == 2

        # Vérifier que les chemins sont présents.
        assert manifest["image_path"].notna().all()

        # Vérifier que les identifiants des incendies
        # ne sont pas inventés automatiquement.
        assert manifest["fire_id"].isna().all()

        # Vérifier qu'aucun split n'est attribué.
        assert manifest["split"].isna().all()

        # Afficher le résultat.
        print("M1 MANIFEST TEST: PASSED")
        print(f"Images validées : {len(manifest)}")
        print(f"Séquences validées : {manifest['sequence_id'].nunique()}")


# Exécuter le test directement.
if __name__ == "__main__":
    test_build_manifest()
