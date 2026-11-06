
"""
Module M1 — Découpage du dataset FIgLib.

Objectif :
Répartir les séquences entre train, val et test
sans mélanger les images d'une même séquence.
"""

import random
import pandas as pd


def split_sequences(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Répartir les séquences FIgLib en trois ensembles.

    Paramètres :
    df : DataFrame contenant la colonne sequence_id.
    train_ratio : proportion destinée à l'entraînement.
    val_ratio : proportion destinée à la validation.
    seed : valeur pour rendre le découpage reproductible.
    """

    # Vérifier la présence de la colonne nécessaire.
    if "sequence_id" not in df.columns:
        raise ValueError("Colonne sequence_id manquante")

    # Vérifier les proportions.
    if not (
        0 < train_ratio < 1
        and 0 < val_ratio < 1
        and train_ratio + val_ratio < 1
    ):
        raise ValueError("Proportions de découpage invalides")

    # Récupérer les identifiants uniques des séquences.
    sequence_ids = sorted(
        df["sequence_id"].dropna().unique().tolist()
    )

    # Vérifier que le dataset contient des séquences.
    if not sequence_ids:
        raise ValueError("Aucune séquence disponible")

    # Mélanger les séquences de manière reproductible.
    rng = random.Random(seed)
    rng.shuffle(sequence_ids)

    # Calculer le nombre de séquences par ensemble.
    n = len(sequence_ids)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    # Répartir les identifiants entre les ensembles.
    train_ids = set(sequence_ids[:n_train])
    val_ids = set(sequence_ids[n_train:n_train + n_val])
    test_ids = set(sequence_ids[n_train + n_val:])

    # Créer une copie pour ne pas modifier le DataFrame original.
    result = df.copy()

    # Associer chaque séquence à son ensemble.
    def assign_split(sequence_id):
        if sequence_id in train_ids:
            return "train"
        if sequence_id in val_ids:
            return "val"
        if sequence_id in test_ids:
            return "test"
        raise ValueError("Identifiant de séquence invalide")

    # Ajouter la colonne indiquant le découpage.
    result["split"] = result["sequence_id"].apply(assign_split)

    return result
