
"""
Tests du module M1 — Découpage des séquences FIgLib.

Objectif :
Vérifier que les images d'une même séquence
restent dans le même ensemble.
"""

# Importer pandas pour créer un dataset artificiel.
import pandas as pd

# Importer la fonction de découpage.
from src.data.figlib.split import split_sequences


def test_split_sequences():
    """
    Vérifier le découpage sans fuite
    entre les séquences.
    """

    # Créer 20 séquences avec 5 images chacune.
    records = []

    for sequence_number in range(20):
        for image_number in range(5):
            records.append({
                "sequence_id": f"sequence_{sequence_number}",
                "filename": f"image_{image_number}.jpg",
            })

    # Construire le DataFrame.
    df = pd.DataFrame(records)

    # Appliquer le découpage.
    result = split_sequences(df)

    # Vérifier que toutes les images sont conservées.
    assert len(result) == 100

    # Vérifier les trois ensembles.
    assert set(result["split"]) == {
        "train", "val", "test"
    }

    # Vérifier qu'une séquence appartient à un seul ensemble.
    splits_per_sequence = (
        result.groupby("sequence_id")["split"].nunique()
    )

    assert (splits_per_sequence == 1).all()

    # Vérifier les proportions en nombre de séquences.
    counts = (
        result.groupby("split")["sequence_id"]
        .nunique()
    )

    assert counts["train"] == 14
    assert counts["val"] == 3
    assert counts["test"] == 3

    # Vérifier que le découpage est reproductible.
    result_again = split_sequences(df)

    assert result["split"].equals(result_again["split"])

    # Afficher les résultats.
    print("M1 SPLIT TEST: PASSED")
    print(counts.to_string())
    print("Sequence leakage: NONE")


# Exécuter le test directement.
if __name__ == "__main__":
    test_split_sequences()
