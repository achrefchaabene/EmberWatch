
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


def split_by_event_day(df: pd.DataFrame) -> pd.DataFrame:
    """
    Appliquer le protocole temporel commun M2, M3 et M4.

    Train : 2016-2021.
    Validation : 2022-2023.
    Test : 2024-2026.

    Le jour est une unite de regroupement et non un
    identifiant confirme d'incendie.
    """

    from src.data.figlib.fire_events import (
        parse_sequence_identifier,
    )

    # Verifier la presence des donnees necessaires.
    if "sequence_id" not in df.columns:
        raise ValueError("Missing sequence_id column")

    if df.empty:
        raise ValueError("Empty dataset")

    if df["sequence_id"].isna().any():
        raise ValueError("Missing sequence identifiers")

    # Refuser les affectations deja existantes.
    if "event_day" in df.columns:
        raise ValueError("event_day already exists")

    if "split" in df.columns:
        if df["split"].notna().any():
            raise ValueError("Existing split assignments")

    # Conserver les donnees originales.
    result = df.copy(deep=True)

    # Parser chaque sequence unique une seule fois.
    sequence_days = {}

    for sequence_id in result["sequence_id"].unique():

        parsed = parse_sequence_identifier(sequence_id)

        sequence_days[sequence_id] = parsed["date"]

    # Associer chaque ligne au jour de sa sequence.
    result["event_day"] = (
        result["sequence_id"].map(sequence_days)
    )

    # Extraire les annees a partir des dates validees.
    years = result["event_day"].str[:4].astype(int)

    # Appliquer les periodes officielles du projet.
    def assign_split(year):

        if 2016 <= year <= 2021:
            return "train"

        if 2022 <= year <= 2023:
            return "val"

        if 2024 <= year <= 2026:
            return "test"

        raise ValueError(
            f"Year outside common protocol: {year}"
        )

    result["split"] = years.map(assign_split)

    # Verifier la conservation du nombre de lignes.
    if len(result) != len(df):
        raise RuntimeError("Dataset size changed")

    # Verifier que chaque ligne possede une affectation.
    if result["split"].isna().any():
        raise RuntimeError("Missing split assignments")

    # Interdire le passage d'un jour entre plusieurs splits.
    crossing_days = (
        result.groupby("event_day")["split"]
        .nunique()
        .gt(1)
    )

    if crossing_days.any():
        raise RuntimeError("Event day crossing splits")

    # Verifier la conservation des colonnes originales.
    preserved_columns = [
        column
        for column in df.columns
        if column != "split"
    ]

    pd.testing.assert_frame_equal(
        result[preserved_columns],
        df[preserved_columns],
    )

    return result
