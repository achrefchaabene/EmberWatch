
"""
Module M1 — Découpage du dataset par incendie.

Objectif :
Éviter les fuites de données entre train, val et test.
"""

import random

import pandas as pd


def split_by_fire(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Répartir les incendies entre train, val et test.

    Toutes les images du même incendie doivent
    appartenir au même ensemble.
    """

    # Vérifier la présence de l'identifiant d'incendie.
    if "fire_id" not in df.columns:
        raise ValueError("Colonne fire_id manquante")

    # Refuser les identifiants d'incendie inconnus.
    if df["fire_id"].isna().any():
        raise ValueError(
            "Certains fire_id ne sont pas vérifiés"
        )

    # Vérifier que les proportions sont valides.
    if not (0 < train_ratio < 1):
        raise ValueError("train_ratio invalide")

    if not (0 < val_ratio < 1):
        raise ValueError("val_ratio invalide")

    if train_ratio + val_ratio >= 1:
        raise ValueError("La somme des ratios doit être inférieure à 1")

    # Récupérer les identifiants uniques des incendies.
    fire_ids = sorted(df["fire_id"].unique().tolist())

    # Exiger au moins trois incendies distincts.
    if len(fire_ids) < 3:
        raise ValueError(
            "Au moins 3 incendies distincts sont nécessaires"
        )

    # Mélanger les incendies de manière reproductible.
    rng = random.Random(seed)
    rng.shuffle(fire_ids)

    # Calculer le nombre d'incendies par ensemble.
    n_fires = len(fire_ids)
    n_train = max(1, int(n_fires * train_ratio))
    n_val = max(1, int(n_fires * val_ratio))

    # Garantir au moins un incendie dans le test.
    if n_train + n_val >= n_fires:
        n_train = n_fires - n_val - 1

    # Construire les trois groupes d'incendies.
    train_fires = set(fire_ids[:n_train])
    val_fires = set(fire_ids[n_train:n_train + n_val])

    # Copier les données pour ne pas modifier l'original.
    result = df.copy()

    # Attribuer le split à partir de l'identifiant d'incendie.
    result["split"] = result["fire_id"].apply(
        lambda fire_id: (
            "train" if fire_id in train_fires
            else "val" if fire_id in val_fires
            else "test"
        )
    )

    return result
