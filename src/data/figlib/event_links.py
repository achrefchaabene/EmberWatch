"""Detection des liens potentiels entre evenements FIgLib."""

import re

from itertools import combinations

import pandas as pd


# Colonnes du rapport de rapprochement.
LINK_COLUMNS = [
    "candidate_a",
    "candidate_b",
    "date_a",
    "date_b",
    "days_apart",
    "reason",
    "review_status",
    "decision",
    "evidence_source",
    "review_notes",
]


def normalize_event_name(name: str) -> str:
    """Normaliser un nom pour rechercher des alias potentiels."""

    if not isinstance(name, str) or not name.strip():
        raise ValueError("Invalid event name")

    name = name.casefold()

    # Retirer les suffixes descriptifs observes.
    name = re.sub(
        r"-(?:nightime|nighttime|backfire-operation)(?:-.*)?$",
        "",
        name,
    )

    # Retirer les suffixes horaires potentiels.
    name = re.sub(r"-\d{4}$", "", name)

    # Uniformiser les separateurs sans confirmer les alias.
    return re.sub(r"[^a-z0-9]", "", name)


def detect_potential_links(
    events: pd.DataFrame,
    generic_max_days: int = 1,
) -> pd.DataFrame:
    """Detecter les rapprochements sans confirmer les incendies."""

    # Verifier les colonnes necessaires.
    required = {
        "candidate_event_id",
        "date",
        "normalized_name",
        "is_generic_name",
    }

    if not required.issubset(events.columns):
        raise ValueError("Missing event columns")

    if events.empty:
        raise ValueError("Empty event dataset")

    if (
        isinstance(generic_max_days, bool)
        or not isinstance(generic_max_days, int)
        or generic_max_days < 0
    ):
        raise ValueError("Invalid temporal threshold")

    if events[list(required)].isna().any().any():
        raise ValueError("Missing event information")

    # Construire une table unique des groupes candidats.
    groups = events[
        [
            "candidate_event_id",
            "date",
            "normalized_name",
            "is_generic_name",
        ]
    ].drop_duplicates().copy()

    # Refuser les informations contradictoires.
    if groups["candidate_event_id"].duplicated().any():
        raise ValueError("Conflicting candidate information")

    # Verifier les indicateurs des noms generiques.
    if not groups["is_generic_name"].isin(
        [True, False]
    ).all():
        raise ValueError("Invalid generic name indicator")

    if not groups["is_generic_name"].eq(
        groups["normalized_name"].eq("fire")
    ).all():
        raise ValueError("Inconsistent generic name indicator")

    # Convertir les dates et calculer les cles candidates.
    groups["date"] = groups["date"].astype(str)

    groups["parsed_date"] = pd.to_datetime(
        groups["date"],
        format="%Y%m%d",
        errors="raise",
    )

    groups["alias_key"] = groups["normalized_name"].map(
        normalize_event_name
    )

    # Trier les groupes pour garantir la reproductibilite.
    groups = groups.sort_values(
        "candidate_event_id"
    ).reset_index(drop=True)

    links = []

    # Comparer chaque paire de groupes candidats.
    for left, right in combinations(
        groups.to_dict("records"), 2
    ):

        days = abs(
            (
                left["parsed_date"]
                - right["parsed_date"]
            ).days
        )

        reasons = []

        # Meme nom non generique sur plusieurs dates.
        if (
            left["normalized_name"] == right["normalized_name"]
            and not left["is_generic_name"]
            and days > 0
        ):
            reasons.append("same_name_across_dates")

        # Variantes possibles du meme nom.
        if (
            left["alias_key"] == right["alias_key"]
            and left["normalized_name"] != right["normalized_name"]
            and left["alias_key"] not in {"", "fire"}
        ):
            reasons.append("possible_alias")

        # Proximite temporelle des evenements generiques.
        if (
            left["is_generic_name"]
            and right["is_generic_name"]
            and days <= generic_max_days
        ):
            reasons.append("generic_temporal_proximity")

        # Evenement generique et evenement nomme le meme jour.
        if (
            days == 0
            and (
                left["is_generic_name"]
                or right["is_generic_name"]
            )
        ):
            reasons.append("generic_named_same_date")

        if not reasons:
            continue

        # Conserver les rapprochements sans decision automatique.
        links.append({
            "candidate_a": left["candidate_event_id"],
            "candidate_b": right["candidate_event_id"],
            "date_a": left["date"],
            "date_b": right["date"],
            "days_apart": days,
            "reason": " | ".join(reasons),
            "review_status": "pending",
            "decision": "undecided",
            "evidence_source": pd.NA,
            "review_notes": pd.NA,
        })

    # Conserver le schema meme en absence de liens.
    result = pd.DataFrame(
        links,
        columns=LINK_COLUMNS,
    )

    result = result.sort_values(
        ["days_apart", "candidate_a", "candidate_b"]
    ).reset_index(drop=True)

    # Verifier l'unicite des rapprochements.
    if result.duplicated(
        ["candidate_a", "candidate_b"]
    ).any():
        raise RuntimeError("Duplicate potential links")

    if result["candidate_a"].eq(
        result["candidate_b"]
    ).any():
        raise RuntimeError("Self-referencing link")

    return result
