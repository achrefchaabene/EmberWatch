"""Regroupement conservateur des evenements FIgLib."""

import pandas as pd


def build_leakage_groups(
    events: pd.DataFrame,
    links: pd.DataFrame,
) -> pd.DataFrame:
    """Regrouper les candidats potentiellement lies."""

    # Verifier les colonnes obligatoires.
    required_events = {
        "sequence_id",
        "candidate_event_id",
        "image_count",
        "fire_id",
    }

    required_links = {
        "candidate_a",
        "candidate_b",
        "decision",
    }

    if not required_events.issubset(events.columns):
        raise ValueError("Missing event columns")

    if not required_links.issubset(links.columns):
        raise ValueError("Missing link columns")

    if events.empty:
        raise ValueError("Empty event dataset")

    # Travailler sur une copie pour proteger les donnees.
    result = events.copy()

    # Refuser le remplacement de groupes existants.
    generated = {
        "leakage_group_id",
        "leakage_group_status",
    }

    if generated.intersection(result.columns):
        raise ValueError("Leakage groups already assigned")

    # Verifier les identifiants des sequences.
    keys = ["sequence_id", "candidate_event_id"]

    for column in keys:

        if result[column].isna().any():
            raise ValueError(f"Missing {column}")

        if not result[column].map(
            lambda value: isinstance(value, str)
            and bool(value.strip())
        ).all():
            raise ValueError(f"Invalid {column}")

    if result["sequence_id"].duplicated().any():
        raise ValueError("Duplicate sequence identifiers")

    # Ce pipeline concerne uniquement les groupes provisoires.
    if result["fire_id"].notna().any():
        raise ValueError("Confirmed fire IDs already present")

    # Recuperer les candidats dans un ordre deterministe.
    candidate_ids = sorted(
        result["candidate_event_id"].unique()
    )

    # Verifier les references des liens.
    for column in ["candidate_a", "candidate_b"]:

        if not links[column].isin(candidate_ids).all():
            raise ValueError("Unknown candidate reference")

    if links["candidate_a"].eq(
        links["candidate_b"]
    ).any():
        raise ValueError("Self-referencing link")

    # Accepter uniquement les liens non encore valides.
    if not links["decision"].eq("undecided").all():
        raise ValueError("Unexpected link decision")

    # Detecter les doublons, y compris les liens inverses.
    pairs = [
        tuple(sorted((left, right)))
        for left, right in zip(
            links["candidate_a"],
            links["candidate_b"],
        )
    ]

    if len(pairs) != len(set(pairs)):
        raise ValueError("Duplicate potential links")

    # Initialiser la structure Union-Find.
    parent = {
        candidate_id: candidate_id
        for candidate_id in candidate_ids
    }

    def find(candidate_id):
        """Trouver la racine avec compression du chemin."""

        while parent[candidate_id] != candidate_id:

            parent[candidate_id] = parent[
                parent[candidate_id]
            ]

            candidate_id = parent[candidate_id]

        return candidate_id

    def union(left, right):
        """Fusionner deux composantes connexes."""

        root_left = find(left)
        root_right = find(right)

        if root_left == root_right:
            return

        # Choisir la racine de maniere reproductible.
        first, second = sorted(
            [root_left, root_right]
        )

        parent[second] = first

    # Appliquer les liens sans confirmer les incendies.
    for left, right in pairs:
        union(left, right)

    # Construire les identifiants conservateurs.
    mapping = {
        candidate_id: f"LG_{find(candidate_id)}"
        for candidate_id in candidate_ids
    }

    result["leakage_group_id"] = (
        result["candidate_event_id"].map(mapping)
    )

    result["leakage_group_status"] = "provisional"

    # Verifier que chaque lien reste dans un seul groupe.
    for left, right in pairs:

        if mapping[left] != mapping[right]:
            raise RuntimeError("Potential link crosses groups")

    # Verifier la conservation exacte des donnees originales.
    pd.testing.assert_frame_equal(
        result[events.columns],
        events,
    )

    if result["leakage_group_id"].isna().any():
        raise RuntimeError("Missing leakage group")

    return result
