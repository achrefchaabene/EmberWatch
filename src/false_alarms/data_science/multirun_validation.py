"""
Validation du registre de provenance des datasets M4 V2.

Le schema CSV historique V1 reste inchange.
Les observations sont rattachees a leur run de mining.
"""

from src.false_alarms.m2_real_connector import (
    validate_sha256,
    validate_nonempty_string,
)

from src.false_alarms.multirun_dataset import (
    validate_multirun_export_rows,
)


# =========================================================
# 1. Champs obligatoires du registre
# =========================================================

REQUIRED_RUN_FIELDS = {
    "prediction_source",
    "model_version",
    "model_sha256",
    "min_confidence",
    "evidence_sha256",
    "split",
    "mining_report_sha256",
    "manifest_sha256",
    "predictions_sha256",
    "conversion_report_sha256",
    "conversion_binding_verified",
    "requested_session_ids",
}

HASH_FIELDS = (
    "model_sha256",
    "evidence_sha256",
    "mining_report_sha256",
    "manifest_sha256",
    "predictions_sha256",
    "conversion_report_sha256",
)

ROW_PROVENANCE_FIELDS = (
    "prediction_source",
    "model_version",
    "mining_report_sha256",
    "manifest_sha256",
    "predictions_sha256",
)


# =========================================================
# 2. Validation des identifiants de session
# =========================================================

import math


def validate_mining_confidence(value):
    """Verifier une confiance numerique finie entre 0 et 1."""

    if type(value) not in (int, float):

        raise ValueError(
            "Invalid mining confidence type."
        )

    if not 0 <= value <= 1 or not math.isfinite(value):

        raise ValueError(
            "Invalid mining confidence range."
        )

    return float(value)


def validate_session_identifier(value):
    """Verifier le format canonique des sessions SQLite."""

    if (
        not isinstance(value, str)
        or len(value) != 37
        or not value.startswith("sess_")
        or any(
            char not in "0123456789abcdef"
            for char in value[5:]
        )
    ):

        raise ValueError(
            "Invalid annotation session identifier."
        )


# =========================================================
# 3. Validation complete du registre V2
# =========================================================

def validate_multirun_registry(report):
    """Verifier le contrat declare de provenance multirun."""

    if not isinstance(report, dict):

        raise ValueError(
            "Invalid multirun dataset report."
        )

    if report.get("dataset_version") != "2.0":

        raise ValueError(
            "Unsupported multirun dataset version."
        )

    if report.get("manifest_schema_version") != "1.0":

        raise ValueError(
            "Unsupported manifest schema version."
        )

    if report.get("provenance_mode") != "multirun":

        raise ValueError(
            "Invalid multirun provenance mode."
        )

    # Refuser les representations contradictoires.
    if "source_run" in report:

        raise ValueError(
            "Multirun report cannot contain source_run."
        )

    if report.get("conversion_binding_verified") is not True:

        raise ValueError(
            "Verified conversion bindings are required."
        )

    if (
        report.get("model_weights_independently_verified")
        is not False
    ):

        raise ValueError(
            "Unexpected independent model verification claim."
        )

    registry = report.get("source_runs")

    if (
        not isinstance(registry, dict)
        or len(registry) < 2
    ):

        raise ValueError(
            "At least two registered source runs are required."
        )

    run_count = report.get("source_run_count")

    if (
        type(run_count) is not int
        or run_count != len(registry)
    ):

        raise ValueError(
            "Source run count mismatch."
        )

    session_ids = set()
    conversion_hashes = set()
    model_versions = set()
    model_hashes = set()
    confidence_thresholds = set()
    splits = set()

    # Verifier chaque entree du registre.
    for run_id, metadata in registry.items():

        validate_sha256(
            run_id,
            "source run identifier",
        )

        if not isinstance(metadata, dict):

            raise ValueError(
                "Invalid source run metadata."
            )

        missing = REQUIRED_RUN_FIELDS - set(metadata)

        if missing:

            raise ValueError(
                f"Missing source run fields: {sorted(missing)}"
            )

        # Verifier toutes les empreintes de provenance.
        for field in HASH_FIELDS:

            validate_sha256(
                metadata[field],
                field,
            )

        if metadata["mining_report_sha256"] != run_id:

            raise ValueError(
                "Source run identifier mismatch."
            )

        if metadata["prediction_source"] != "m2":

            raise ValueError(
                "Only M2 prediction sources are allowed."
            )

        if metadata["conversion_binding_verified"] is not True:

            raise ValueError(
                "Unverified source conversion binding."
            )

        validate_nonempty_string(
            metadata["model_version"],
            "model_version",
        )

        # Verifier le seuil declare de chaque run.
        threshold = validate_mining_confidence(
            metadata["min_confidence"]
        )

        confidence_thresholds.add(threshold)

        split = metadata["split"]

        if split not in ("train", "val"):

            raise ValueError(
                "Only TRAIN and VAL source runs are allowed."
            )

        splits.add(split)

        model_versions.add(
            metadata["model_version"]
        )

        model_hashes.add(
            metadata["model_sha256"]
        )

        conversion_hash = (
            metadata["conversion_report_sha256"]
        )

        if conversion_hash in conversion_hashes:

            raise ValueError(
                "Duplicate conversion report across runs."
            )

        conversion_hashes.add(conversion_hash)

        # Verifier l'association des sessions aux runs.
        sessions = metadata["requested_session_ids"]

        if not isinstance(sessions, list) or not sessions:

            raise ValueError(
                "Missing source run sessions."
            )

        for session_id in sessions:

            validate_session_identifier(session_id)

            if session_id in session_ids:

                raise ValueError(
                    "Duplicate session across source runs."
                )

            session_ids.add(session_id)

    # Exiger les deux partitions et un modele commun.
    if splits != {"train", "val"}:

        raise ValueError(
            "Both TRAIN and VAL source runs are required."
        )

    if len(model_versions) != 1:

        raise ValueError(
            "Incompatible M2 model versions."
        )

    if len(model_hashes) != 1:

        raise ValueError(
            "Incompatible M2 model SHA256."
        )

    # Refuser des politiques de mining incompatibles.
    if len(confidence_thresholds) != 1:

        raise ValueError(
            "Incompatible mining confidence thresholds."
        )

    # Verifier la liste globale des sessions.
    requested = report.get("requested_session_ids")

    if not isinstance(requested, list):

        raise ValueError(
            "Invalid requested session identifiers."
        )

    for session_id in requested:

        validate_session_identifier(session_id)

    if (
        len(requested) != len(session_ids)
        or set(requested) != session_ids
    ):

        raise ValueError(
            "Global session registry mismatch."
        )

    # Verifier les compteurs par run.
    counts = report.get("examples_by_run")

    if (
        not isinstance(counts, dict)
        or set(counts) != set(registry)
    ):

        raise ValueError(
            "Invalid examples-by-run registry."
        )

    for count in counts.values():

        if type(count) is not int or count < 0:

            raise ValueError(
                "Invalid source run example count."
            )

    total = report.get("total_examples")

    if (
        type(total) is not int
        or total < 0
        or sum(counts.values()) != total
    ):

        raise ValueError(
            "Multirun example count mismatch."
        )

    return registry


# =========================================================
# 4. Retrouver la provenance d'une observation
# =========================================================

def resolve_multirun_row_source(row, report):
    """Identifier le run exact associe a une ligne CSV."""

    registry = validate_multirun_registry(report)

    run_id = row["mining_report_sha256"]

    metadata = registry.get(run_id)

    if metadata is None:

        raise ValueError(
            "Unknown source mining run."
        )

    if row["split"] != metadata["split"]:

        raise ValueError(
            "Source run partition mismatch."
        )

    if (
        row["session_id"]
        not in metadata["requested_session_ids"]
    ):

        raise ValueError(
            "Session not registered for source run."
        )

    for field in ROW_PROVENANCE_FIELDS:

        if row[field] != metadata[field]:

            raise ValueError(
                f"Multirun provenance mismatch: {field}"
            )

    # Refuser une observation sous le seuil du run.
    confidence = validate_mining_confidence(
        row["confidence"]
    )

    threshold = validate_mining_confidence(
        metadata["min_confidence"]
    )

    if confidence < threshold:

        raise ValueError(
            "Candidate confidence below mining threshold."
        )

    return metadata


# =========================================================
# 5. Valider les manifestes consolides
# =========================================================

def validate_multirun_dataset_provenance(rows, report):
    """Verifier les lignes, compteurs et resumes de provenance."""

    registry = validate_multirun_registry(report)

    train_rows = []
    val_rows = []

    for row in rows:

        # Retrouver le run sans reconstruire le registre
        # pour chaque observation.
        metadata = registry.get(
            row["mining_report_sha256"]
        )

        if metadata is None:

            raise ValueError(
                "Unknown source mining run."
            )

        confidence = validate_mining_confidence(
            row["confidence"]
        )

        if confidence < metadata["min_confidence"]:

            raise ValueError(
                "Candidate confidence below mining threshold."
            )

        if row["split"] == "train":

            train_rows.append(row)

        elif row["split"] == "val":

            val_rows.append(row)

        else:

            raise ValueError(
                "Unsupported manifest partition."
            )

    # Reutiliser les controles globaux de l'export.
    counts = validate_multirun_export_rows(
        train_rows=train_rows,
        val_rows=val_rows,
        registry=registry,
    )

    if counts != report["examples_by_run"]:

        raise ValueError(
            "Actual examples-by-run count mismatch."
        )

    if len(rows) != report["total_examples"]:

        raise ValueError(
            "Actual multirun total count mismatch."
        )

    # Recalculer les empreintes des sources utilisees
    # par les observations effectivement exportees.
    expected_provenance = {
        field: sorted({
            row[field]
            for row in rows
        })
        for field in (
            "mining_report_sha256",
            "manifest_sha256",
            "predictions_sha256",
        )
    }

    # Conserver egalement les rapports des runs vides.
    for field in (
        "conversion_report_sha256",
        "model_sha256",
        "evidence_sha256",
    ):

        expected_provenance[field] = sorted({
            metadata[field]
            for metadata in registry.values()
        })

    if report.get("provenance") != expected_provenance:

        raise ValueError(
            "Multirun provenance summary mismatch."
        )
