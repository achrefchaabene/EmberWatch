
"""
Tests du module M1 — Extraction des métadonnées FIgLib.

Objectif :
Vérifier que le module fonctionne sans utiliser
les images du projet provisoire.
"""

# tempfile permet de créer un dossier temporaire.
import tempfile

# Path permet de manipuler les chemins des fichiers.
from pathlib import Path

# Pillow permet de créer des images de test.
from PIL import Image

# Importer la fonction à tester.
from src.data.figlib.metadata import extract_sequence_metadata


def test_extract_sequence_metadata():
    """
    Vérifier l'extraction des métadonnées
    sur cinq images générées automatiquement.
    """

    # Créer un dossier temporaire.
    # Il sera supprimé automatiquement après le test.
    with tempfile.TemporaryDirectory() as temp_dir:

        # Convertir le chemin temporaire en objet Path.
        sequence_dir = Path(temp_dir)

        # Définir les timestamps et les temps relatifs.
        images = [
            (1465065600, 0),
            (1465065660, 60),
            (1465065720, 120),
            (1465065780, 180),
            (1465065840, 240),
        ]

        # Générer cinq images JPG artificielles.
        for timestamp, relative_seconds in images:

            # Construire un nom compatible avec FIgLib.
            filename = (
                f"{timestamp}_{relative_seconds:+06d}.jpg"
            )

            # Créer une image RGB de 100 x 100 pixels.
            image = Image.new(
                "RGB",
                (100, 100),
                color="white",
            )

            # Enregistrer l'image dans le dossier temporaire.
            image.save(sequence_dir / filename)

        # Appeler notre fonction officielle M1.
        df = extract_sequence_metadata(
            sequence_dir=sequence_dir,
            sequence_id="test_sequence",
        )

        # Vérifier que les cinq images sont détectées.
        assert len(df) == 5

        # Vérifier les dimensions des images.
        assert (df["width"] == 100).all()
        assert (df["height"] == 100).all()

        # Vérifier le tri chronologique.
        assert df["relative_seconds"].tolist() == [
            0, 60, 120, 180, 240
        ]

        # Vérifier les intervalles temporels.
        assert df["time_gap_seconds"].iloc[1:].tolist() == [
            60.0, 60.0, 60.0, 60.0
        ]

        # Vérifier l'identifiant de la séquence.
        assert (df["sequence_id"] == "test_sequence").all()

        # Afficher le résultat.
        print("M1 AUTOMATED METADATA TEST: PASSED")
        print(f"Images validées : {len(df)}")


def test_missing_directory():
    """
    Vérifier que le module détecte
    un dossier de séquence inexistant.
    """

    # Définir un dossier qui n'existe pas.
    missing_dir = Path(
        "dossier_figlib_inexistant_pour_test"
    )

    # Vérifier que le dossier est réellement absent.
    assert not missing_dir.exists()

    try:
        # Essayer d'extraire les métadonnées.
        extract_sequence_metadata(
            sequence_dir=missing_dir,
            sequence_id="test_missing",
        )

    except FileNotFoundError:
        # Le comportement attendu est confirmé.
        print("M1 MISSING DIRECTORY TEST: PASSED")
        return

    # Signaler une erreur si aucune exception n'est levée.
    raise AssertionError(
        "FileNotFoundError attendu mais non déclenché"
    )


def test_invalid_image():
    """
    Vérifier que le module refuse
    une image JPG corrompue.
    """

    # Créer un dossier temporaire.
    with tempfile.TemporaryDirectory() as temp_dir:

        # Définir le chemin du dossier.
        sequence_dir = Path(temp_dir)

        # Créer un fichier JPG avec un contenu invalide.
        invalid_image = sequence_dir / "1465065600_+00000.jpg"

        # Écrire du texte à la place d'une vraie image.
        invalid_image.write_text(
            "Ceci n'est pas une image valide.",
            encoding="utf-8",
        )

        try:
            # Essayer d'extraire les métadonnées.
            extract_sequence_metadata(
                sequence_dir=sequence_dir,
                sequence_id="test_invalid",
            )

        except ValueError:
            # Le module a correctement détecté l'erreur.
            print("M1 INVALID IMAGE TEST: PASSED")
            return

        # Signaler une erreur si l'image invalide est acceptée.
        raise AssertionError(
            "ValueError attendu pour une image invalide"
        )

# Exécuter les trois tests du module M1.
if __name__ == "__main__":
    test_extract_sequence_metadata()
    test_missing_directory()
    test_invalid_image()
