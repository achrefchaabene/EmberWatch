
"""
Tests M1 — Découpage du dataset par incendie.

Objectif :
Vérifier que les images du même incendie
restent toujours dans le même ensemble.
"""

import pandas as pd

from src.data.figlib.fire_split import split_by_fire


def test_fire_level_split():
    """Vérifier l'absence de fuite entre les ensembles."""

    # Créer un dataset artificiel avec six incendies.
    df = pd.DataFrame({
        "fire_id": [
            "FIRE_A", "FIRE_A", "FIRE_A",
            "FIRE_B", "FIRE_B",
            "FIRE_C", "FIRE_C",
            "FIRE_D", "FIRE_D",
            "FIRE_E", "FIRE_E",
            "FIRE_F", "FIRE_F",
        ],
        "sequence_id": [
            "A_camera_1", "A_camera_1", "A_camera_2",
            "B_camera_1", "B_camera_2",
            "C_camera_1", "C_camera_1",
            "D_camera_1", "D_camera_2",
            "E_camera_1", "E_camera_1",
            "F_camera_1", "F_camera_2",
        ],
    })

    # Appliquer le découpage par incendie.
    result = split_by_fire(df, seed=42)

    # Vérifier les trois ensembles.
    assert set(result["split"]) == {"train", "val", "test"}

    # Vérifier qu'un incendie appartient à un seul ensemble.
    splits_per_fire = result.groupby("fire_id")["split"].nunique()

    assert (splits_per_fire == 1).all(), (
        "Fuite détectée : un incendie apparaît dans plusieurs ensembles"
    )

    # Vérifier que le DataFrame original reste inchangé.
    assert "split" not in df.columns

    # Vérifier la reproductibilité avec la même seed.
    result_again = split_by_fire(df, seed=42)

    assert result["split"].equals(result_again["split"])

    print("M1 FIRE-LEVEL SPLIT TEST: PASSED")
    print("Incendies validés :", result["fire_id"].nunique())
    print("Fire-level leakage: NONE")
    print(result.groupby("split")["fire_id"].nunique())


def test_missing_fire_id():
    """Vérifier le refus des identifiants inconnus."""

    # Créer un dataset avec un identifiant manquant.
    df = pd.DataFrame({
        "fire_id": ["FIRE_A", None, "FIRE_C"],
    })

    # Le découpage doit être refusé.
    try:
        split_by_fire(df)
    except ValueError:
        print("M1 MISSING FIRE ID TEST: PASSED")
    else:
        raise AssertionError(
            "Le découpage doit refuser les fire_id manquants"
        )


def test_insufficient_fires():
    """Vérifier le refus d'un dataset trop petit."""

    # Créer un dataset avec seulement deux incendies.
    df = pd.DataFrame({
        "fire_id": ["FIRE_A", "FIRE_B"],
    })

    # Trois incendies distincts sont nécessaires.
    try:
        split_by_fire(df)
    except ValueError:
        print("M1 INSUFFICIENT FIRES TEST: PASSED")
    else:
        raise AssertionError(
            "Le découpage doit refuser moins de trois incendies"
        )


if __name__ == "__main__":
    test_fire_level_split()
    test_missing_fire_id()
    test_insufficient_fires()
