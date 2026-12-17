"""
Consolidation des datasets M4 issus de plusieurs runs M2.

Chaque run conserve sa provenance originale.
Aucune fusion artificielle des rapports de mining.
"""

from dataclasses import dataclass
from pathlib import Path

from src.false_alarms.contract import DatasetSplit

from src.false_alarms.provenance_binding import (
    BoundMiningRun,
    load_bound_mining_run,
)

from src.false_alarms.m2_real_connector import (
    verify_normalized_exports,
    validate_sha256,
    validate_nonempty_string,
)

from src.false_alarms.annotation_store import (
    load_stored_session,
    validate_stored_conversion_binding,
)


# =========================================================
# 1. Configuration du contrat multirun
# =========================================================

MULTIRUN_DATASET_VERSION = "2.0"

ALLOWED_MULTIRUN_SPLITS = (
    DatasetSplit.TRAIN,
    DatasetSplit.VAL,
)


# =========================================================
# 2. Specification des sources d'un run
# =========================================================

@dataclass(frozen=True)
class MultirunSource:
    """Identifier un run et ses sessions persistantes."""

    conversion_dir: Path
    mining_dir: Path
    conversion_report_sha256: str
    mining_report_sha256: str
    database_path: Path
    image_root: Path
    session_ids: tuple[str, ...]
    split: DatasetSplit

    def __post_init__(self):

        # Normaliser les chemins sans creer de fichier.
        for field in (
            "conversion_dir",
            "mining_dir",
            "database_path",
            "image_root",
        ):

            object.__setattr__(
                self,
                field,
                Path(getattr(self, field)),
            )

        # Verifier les empreintes de reference.
        validate_sha256(
            self.conversion_report_sha256,
            "conversion_report_sha256",
        )

        validate_sha256(
            self.mining_report_sha256,
            "mining_report_sha256",
        )

        # Interdire les partitions non autorisees.
        if (
            not isinstance(self.split, DatasetSplit)
            or self.split not in ALLOWED_MULTIRUN_SPLITS
        ):

            raise ValueError(
                "Only TRAIN and VAL are allowed."
            )

        # Exiger des identifiants de session immuables.
        if (
            not isinstance(self.session_ids, tuple)
            or not self.session_ids
        ):

            raise ValueError(
                "At least one session is required."
            )

        for session_id in self.session_ids:

            if (
                not isinstance(session_id, str)
                or len(session_id) != 37
                or not session_id.startswith("sess_")
                or any(
                    char not in "0123456789abcdef"
                    for char in session_id[5:]
                )
            ):

                raise ValueError(
                    "Invalid session identifier."
                )

        # Refuser les sessions dupliquees dans un run.
        if len(self.session_ids) != len(set(self.session_ids)):

            raise ValueError(
                "Duplicate session identifiers."
            )


# =========================================================
# 3. Representation d'un run verifie
# =========================================================

@dataclass(frozen=True)
class VerifiedMultirunSource:
    """Associer une source a ses metadonnees verifiees."""

    source: MultirunSource
    bound_run: BoundMiningRun
    model_sha256: str
    evidence_sha256: str

    def __post_init__(self):

        if not isinstance(
            self.source,
            MultirunSource,
        ):

            raise TypeError(
                "Expected MultirunSource."
            )

        if not isinstance(
            self.bound_run,
            BoundMiningRun,
        ):

            raise TypeError(
                "Expected BoundMiningRun."
            )

        validate_sha256(
            self.model_sha256,
            "model_sha256",
        )

        validate_sha256(
            self.evidence_sha256,
            "evidence_sha256",
        )

        run = self.bound_run.mining_run

        if run.prediction_source != "m2":

            raise ValueError(
                "Actual M2 predictions are required."
            )

        if (
            self.bound_run.conversion_report_sha256
            != self.source.conversion_report_sha256
        ):

            raise ValueError(
                "Conversion report SHA256 mismatch."
            )

        if (
            run.mining_report_sha256
            != self.source.mining_report_sha256
        ):

            raise ValueError(
                "Mining report SHA256 mismatch."
            )

        # Une conversion doit concerner un seul split.
        candidates = (
            run.train_candidates
            + run.val_candidates
        )

        if not candidates:

            raise ValueError(
                "Empty mining run."
            )

        for loaded in candidates:

            if loaded.candidate.split != self.source.split:

                raise ValueError(
                    "Multirun candidate split mismatch."
                )

        for binding in self.bound_run.frame_bindings.values():

            if binding.split != self.source.split:

                raise ValueError(
                    "Multirun frame split mismatch."
                )

    @property
    def run_id(self):
        """Utiliser le hash du rapport de mining."""

        return self.bound_run.mining_run.mining_report_sha256

    def to_metadata(self):
        """Construire une entree du registre JSON."""

        run = self.bound_run.mining_run

        return {
            "prediction_source": run.prediction_source,
            "model_version": run.model_version,
            "model_sha256": self.model_sha256,
            "min_confidence": run.min_confidence,
            "evidence_sha256": self.evidence_sha256,
            "split": self.source.split.value,
            "mining_report_sha256": run.mining_report_sha256,
            "manifest_sha256": run.manifest_sha256,
            "predictions_sha256": run.predictions_sha256,
            "conversion_report_sha256": (
                self.bound_run.conversion_report_sha256
            ),
            "conversion_binding_verified": True,
            "requested_session_ids": sorted(
                self.source.session_ids
            ),
        }


# =========================================================
# 4. Charger et verifier une source
# =========================================================

def load_verified_multirun_source(source):
    """Verifier un run et toutes ses sessions demandees."""

    if not isinstance(source, MultirunSource):

        raise TypeError(
            "Expected MultirunSource."
        )

    # Refuser une base absente avant son ouverture.
    if not source.database_path.is_file():

        raise FileNotFoundError(
            source.database_path
        )

    if not source.image_root.is_dir():

        raise FileNotFoundError(
            source.image_root
        )

    # Refuser la base de demonstration.
    if (
        source.database_path.resolve().name.lower()
        == "annotation_demo.sqlite3"
    ):

        raise ValueError(
            "Demonstration database is forbidden."
        )

    # Charger le run avec ses deux hashes de reference.
    bound = load_bound_mining_run(
        conversion_dir=source.conversion_dir,
        mining_dir=source.mining_dir,
        expected_conversion_report_sha256=(
            source.conversion_report_sha256
        ),
        expected_mining_report_sha256=(
            source.mining_report_sha256
        ),
    )

    # Recuperer les informations du modele uniquement
    # depuis le rapport dont le hash est verifie.
    report = verify_normalized_exports(
        source.conversion_dir,
        expected_report_sha256=(
            source.conversion_report_sha256
        ),
    )

    provenance = report["delivery_provenance"]

    if provenance["split"] != source.split.value:

        raise ValueError(
            "Conversion partition mismatch."
        )

    if (
        provenance["model_version"]
        != bound.mining_run.model_version
    ):

        raise ValueError(
            "Conversion model version mismatch."
        )

    validate_nonempty_string(
        provenance["model_version"],
        "model_version",
    )

    verified = VerifiedMultirunSource(
        source=source,
        bound_run=bound,
        model_sha256=provenance["model_sha256"],
        evidence_sha256=provenance["evidence_sha256"],
    )

    # Verifier le rattachement des sessions SQLite.
    for session_id in source.session_ids:

        session = load_stored_session(
            session_id=session_id,
            database_path=source.database_path,
        )

        if session.is_synthetic:

            raise ValueError(
                "Synthetic session is forbidden."
            )

        if session.split != source.split:

            raise ValueError(
                "Session partition mismatch."
            )

        validate_stored_conversion_binding(
            session=session,
            mining_run=bound.mining_run,
            bound_run=bound,
        )

    return verified


# =========================================================
# 5. Verifier la compatibilite des runs
# =========================================================

def validate_multirun_sources(sources):
    """Verifier les contraintes communes du registre."""

    if not isinstance(sources, (tuple, list)):

        raise TypeError(
            "Expected a collection of verified sources."
        )

    if len(sources) < 2:

        raise ValueError(
            "At least two runs are required."
        )

    run_ids = set()
    conversion_ids = set()
    session_ids = set()
    candidate_ids = set()

    model_versions = set()
    model_hashes = set()
    confidence_thresholds = set()
    splits = set()

    for verified in sources:

        if not isinstance(
            verified,
            VerifiedMultirunSource,
        ):

            raise TypeError(
                "Expected VerifiedMultirunSource."
            )

        run = verified.bound_run.mining_run

        # Interdire la reutilisation du meme rapport.
        if verified.run_id in run_ids:

            raise ValueError(
                "Duplicate mining run."
            )

        run_ids.add(verified.run_id)

        conversion_hash = (
            verified.bound_run.conversion_report_sha256
        )

        if conversion_hash in conversion_ids:

            raise ValueError(
                "Duplicate conversion report."
            )

        conversion_ids.add(conversion_hash)

        # Interdire les sessions partagees entre runs.
        for session_id in verified.source.session_ids:

            if session_id in session_ids:

                raise ValueError(
                    "Duplicate session across runs."
                )

            session_ids.add(session_id)

        # Interdire les candidats dupliques entre runs.
        for loaded in (
            run.train_candidates
            + run.val_candidates
        ):

            if loaded.candidate_id in candidate_ids:

                raise ValueError(
                    "Duplicate candidate across runs."
                )

            candidate_ids.add(
                loaded.candidate_id
            )

        model_versions.add(run.model_version)

        model_hashes.add(
            verified.model_sha256
        )

        confidence_thresholds.add(
            run.min_confidence
        )

        splits.add(
            verified.source.split
        )

    # Exiger une configuration M2 commune.
    if len(model_versions) != 1:

        raise ValueError(
            "Incompatible M2 model versions."
        )

    if len(model_hashes) != 1:

        raise ValueError(
            "Incompatible M2 model SHA256."
        )

    # Conserver une politique de mining homogene.
    if len(confidence_thresholds) != 1:

        raise ValueError(
            "Incompatible mining confidence thresholds."
        )

    # Exiger les deux partitions dans le registre.
    if splits != set(ALLOWED_MULTIRUN_SPLITS):

        raise ValueError(
            "Both TRAIN and VAL runs are required."
        )


# =========================================================
# 6. Construire le registre deterministe
# =========================================================

def build_multirun_registry(sources):
    """Construire le registre des provenances par run."""

    validate_multirun_sources(sources)

    registry = {}

    for verified in sorted(
        sources,
        key=lambda item: item.run_id,
    ):

        registry[verified.run_id] = (
            verified.to_metadata()
        )

    return registry


# =========================================================
# 7. Charger plusieurs sources de maniere controlee
# =========================================================

def load_multirun_sources(sources):
    """Charger toutes les sources avant consolidation."""

    if not isinstance(sources, (tuple, list)):

        raise TypeError(
            "Expected a collection of run sources."
        )

    if len(sources) < 2:

        raise ValueError(
            "At least two sources are required."
        )

    verified = tuple(
        load_verified_multirun_source(source)
        for source in sources
    )

    validate_multirun_sources(verified)

    return tuple(
        sorted(
            verified,
            key=lambda item: item.run_id,
        )
    )

# =========================================================
# 8. Imports du pipeline d'export existant
# =========================================================

from src.false_alarms.verified_dataset import (
    VerifiedDatasetExample,
    consolidate_verified_sessions,
    validate_example_conversion_binding,
)

from src.false_alarms.provenance_binding import (
    require_bound_candidate,
)

from src.false_alarms.contract import (
    ReviewStatus,
    NegativeCategory,
)


# =========================================================
# 9. Observation humaine rattachee a son run original
# =========================================================

@dataclass(frozen=True)
class MultirunVerifiedExample:
    """Conserver une observation et sa provenance complete."""

    example: VerifiedDatasetExample
    verified_source: VerifiedMultirunSource

    def __post_init__(self):

        # Verifier les types du contrat.
        if not isinstance(
            self.example,
            VerifiedDatasetExample,
        ):

            raise TypeError(
                "Expected VerifiedDatasetExample."
            )

        if not isinstance(
            self.verified_source,
            VerifiedMultirunSource,
        ):

            raise TypeError(
                "Expected VerifiedMultirunSource."
            )

        example = self.example
        verified = self.verified_source

        # Conserver la partition originale.
        if example.split != verified.source.split:

            raise ValueError(
                "Example source partition mismatch."
            )

        # Exiger une session appartenant au run.
        if (
            example.session_id
            not in verified.source.session_ids
        ):

            raise ValueError(
                "Example session is not registered."
            )

        # Refuser les annotations non admissibles.
        if (
            example.annotation.review_status
            != ReviewStatus.VERIFIED
        ):

            raise ValueError(
                "Verified human annotation is required."
            )

        if example.category == NegativeCategory.UNKNOWN:

            raise ValueError(
                "Unknown annotation category."
            )

        # Reutiliser le validateur de provenance existant.
        validate_example_conversion_binding(
            example,
            verified.bound_run,
        )

        # Verifier le rattachement exact du candidat.
        require_bound_candidate(
            verified.bound_run,
            example.candidate,
        )

    @property
    def candidate_id(self):
        """Retourner l'identifiant stable du candidat."""

        return self.example.candidate.candidate_id

    @property
    def annotation_id(self):
        """Retourner l'identifiant de la decision humaine."""

        return self.example.annotation.annotation_id

    @property
    def split(self):
        """Retourner la partition originale."""

        return self.example.split

    @property
    def run_id(self):
        """Identifier le rapport de mining original."""

        return self.verified_source.run_id

    @property
    def conversion_report_sha256(self):
        """Identifier le rapport de conversion original."""

        return (
            self.verified_source
            .bound_run
            .conversion_report_sha256
        )

    @property
    def image_sha256(self):
        """Retourner l'empreinte de l'image annotee."""

        return self.example.annotation.image_sha256


# =========================================================
# 10. Controle global des observations consolidees
# =========================================================

def validate_multirun_examples(examples):
    """Refuser les doublons et les fuites interpartitions."""

    if not isinstance(examples, (list, tuple)):

        raise TypeError(
            "Expected a collection of verified examples."
        )

    candidate_ids = set()
    annotation_ids = set()

    partitions = {
        DatasetSplit.TRAIN: {
            "sequence_id": set(),
            "source_image_path": set(),
            "image_sha256": set(),
        },
        DatasetSplit.VAL: {
            "sequence_id": set(),
            "source_image_path": set(),
            "image_sha256": set(),
        },
    }

    # Verifier toutes les observations individuelles.
    for item in examples:

        if not isinstance(
            item,
            MultirunVerifiedExample,
        ):

            raise TypeError(
                "Expected MultirunVerifiedExample."
            )

        if item.candidate_id in candidate_ids:

            raise ValueError(
                "Duplicate verified candidate across runs."
            )

        candidate_ids.add(item.candidate_id)

        if item.annotation_id in annotation_ids:

            raise ValueError(
                "Duplicate annotation across runs."
            )

        annotation_ids.add(item.annotation_id)

        candidate = item.example.candidate.candidate

        partition = partitions[item.split]

        partition["sequence_id"].add(
            candidate.sequence_id
        )

        partition["source_image_path"].add(
            candidate.image_path
        )

        partition["image_sha256"].add(
            item.image_sha256
        )

    # Comparer les deux partitions sans modifier les donnees.
    overlap_counts = {}

    for field in (
        "sequence_id",
        "source_image_path",
        "image_sha256",
    ):

        overlap = (
            partitions[DatasetSplit.TRAIN][field]
            & partitions[DatasetSplit.VAL][field]
        )

        overlap_counts[field] = len(overlap)

        if overlap:

            raise ValueError(
                f"Multirun cross-split leakage: "
                f"{field} ({len(overlap)} overlaps)."
            )

    return {
        "status": "PASS",
        "total_examples": len(examples),
        "unique_candidates": len(candidate_ids),
        "unique_annotations": len(annotation_ids),
        "overlap_counts": overlap_counts,
        "exported_crop_audit": "pending_export",
        "near_duplicate_detection": "not_performed",
        "multi_day_event_audit": "not_performed",
    }


# =========================================================
# 11. Consolider les sessions de plusieurs runs
# =========================================================

def consolidate_multirun_examples(verified_sources):
    """Collecter les annotations avec leur provenance."""

    # Verifier le registre complet avant toute lecture.
    validate_multirun_sources(verified_sources)

    consolidated = []

    # Garantir un ordre de traitement reproductible.
    for verified in sorted(
        verified_sources,
        key=lambda item: item.run_id,
    ):

        source = verified.source
        bound = verified.bound_run

        # Reutiliser le moteur monorun existant.
        # Seules les dernieres revisions admissibles
        # seront retournees par cette fonction.
        examples = consolidate_verified_sessions(
            mining_run=bound.mining_run,
            session_ids=list(source.session_ids),
            database_path=source.database_path,
            image_root=source.image_root,
            bound_run=bound,
        )

        # Conserver la provenance de chaque observation.
        for example in examples:

            consolidated.append(
                MultirunVerifiedExample(
                    example=example,
                    verified_source=verified,
                )
            )

    # Refuser les chevauchements entre les runs.
    validate_multirun_examples(consolidated)

    # Garantir un ordre stable dans le dataset final.
    return tuple(
        sorted(
            consolidated,
            key=lambda item: (
                item.split.value,
                item.candidate_id,
            ),
        )
    )


# =========================================================
# 12. Resumer les observations consolidees
# =========================================================

def summarize_multirun_examples(examples):
    """Calculer les compteurs par partition et par run."""

    validate_multirun_examples(examples)

    summary = {
        "total_examples": len(examples),
        "train": {
            "total_examples": 0,
            "smoke_examples": 0,
            "hard_negative_examples": 0,
        },
        "val": {
            "total_examples": 0,
            "smoke_examples": 0,
            "hard_negative_examples": 0,
        },
        "examples_by_run": {},
        "scientific_readiness": "not_assessed",
    }

    for item in examples:

        partition = summary[item.split.value]

        partition["total_examples"] += 1

        if item.example.binary_label == 1:

            partition["smoke_examples"] += 1

        elif item.example.binary_label == 0:

            partition["hard_negative_examples"] += 1

        else:

            raise ValueError(
                "Unsupported binary label."
            )

        summary["examples_by_run"][item.run_id] = (
            summary["examples_by_run"].get(
                item.run_id,
                0,
            ) + 1
        )

    return summary

# =========================================================
# 13. Imports necessaires a l'export atomique
# =========================================================

import shutil
import tempfile

from src.false_alarms.verified_dataset import (
    export_verified_example,
    write_verified_manifest,
    validate_cross_split_integrity,
    verify_exported_dataset_files,
    build_verified_dataset_report,
    write_verified_dataset_report,
)

from src.false_alarms.roi_extractor import (
    reject_link_or_reparse_point,
)


# =========================================================
# 14. Validation des lignes et du registre multirun
# =========================================================

def validate_multirun_export_rows(
    train_rows,
    val_rows,
    registry,
):
    """Verifier le rattachement de chaque ligne a son run."""

    if not isinstance(registry, dict) or not registry:

        raise ValueError(
            "Missing multirun provenance registry."
        )

    candidate_ids = set()
    annotation_ids = set()

    # Initialiser les compteurs, meme pour les runs vides.
    counts = {
        run_id: 0
        for run_id in registry
    }

    for rows, split in (
        (train_rows, "train"),
        (val_rows, "val"),
    ):

        for row in rows:

            if row["split"] != split:

                raise ValueError(
                    "Unexpected manifest partition."
                )

            run_id = row["mining_report_sha256"]

            metadata = registry.get(run_id)

            if metadata is None:

                raise ValueError(
                    "Unknown source mining run."
                )

            if metadata["split"] != split:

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

            # Comparer les informations de provenance
            # deja presentes dans le manifeste historique.
            for field in (
                "prediction_source",
                "model_version",
                "mining_report_sha256",
                "manifest_sha256",
                "predictions_sha256",
            ):

                if row[field] != metadata[field]:

                    raise ValueError(
                        f"Multirun provenance mismatch: {field}"
                    )

            if row["prediction_source"] != "m2":

                raise ValueError(
                    "Synthetic predictions are forbidden."
                )

            if row["review_status"] != "verified":

                raise ValueError(
                    "Unverified annotation is forbidden."
                )

            if (
                row["candidate_id"]
                in candidate_ids
            ):

                raise ValueError(
                    "Duplicate exported candidate."
                )

            candidate_ids.add(
                row["candidate_id"]
            )

            if (
                row["annotation_id"]
                in annotation_ids
            ):

                raise ValueError(
                    "Duplicate exported annotation."
                )

            annotation_ids.add(
                row["annotation_id"]
            )

            # Verifier le seuil avant publication du dataset.
            from math import isfinite

            confidence = row["confidence"]
            threshold = metadata["min_confidence"]

            for value in (confidence, threshold):

                if (
                    type(value) not in (int, float)
                    or not 0 <= value <= 1
                    or not isfinite(value)
                ):

                    raise ValueError(
                        "Invalid mining confidence."
                    )

            if confidence < threshold:

                raise ValueError(
                    "Candidate confidence below mining threshold."
                )

            counts[run_id] += 1

    # Reutiliser le controle global des identifiants,
    # images originales, ROI et contextes.
    validate_cross_split_integrity(
        train_rows=train_rows,
        val_rows=val_rows,
    )

    return counts


# =========================================================
# 15. Construire le rapport global multirun
# =========================================================

def build_multirun_dataset_report(
    train_rows,
    val_rows,
    registry,
    output_dir,
):
    """Construire un rapport V2 sans perdre la provenance."""

    counts = validate_multirun_export_rows(
        train_rows=train_rows,
        val_rows=val_rows,
        registry=registry,
    )

    # Reutiliser les statistiques et les empreintes
    # des manifestes deja implementees en V1.
    report = build_verified_dataset_report(
        train_rows=train_rows,
        val_rows=val_rows,
        output_dir=output_dir,
    )

    # Versionner le rapport, sans modifier les CSV V1.
    report["dataset_version"] = (
        MULTIRUN_DATASET_VERSION
    )

    report["manifest_schema_version"] = "1.0"

    report["provenance_mode"] = "multirun"

    report["source_runs"] = registry

    report["source_run_count"] = len(registry)

    report["examples_by_run"] = counts

    # Ne jamais inventer un rapport de mining commun.
    report.pop("source_run", None)

    # Conserver tous les identifiants des sessions.
    report["requested_session_ids"] = sorted(
        session_id
        for metadata in registry.values()
        for session_id in metadata["requested_session_ids"]
    )

    report["conversion_binding_verified"] = True

    # Conserver explicitement les empreintes de conversion.
    report["provenance"]["conversion_report_sha256"] = (
        sorted({
            metadata["conversion_report_sha256"]
            for metadata in registry.values()
        })
    )

    report["provenance"]["model_sha256"] = sorted({
        metadata["model_sha256"]
        for metadata in registry.values()
    })

    report["provenance"]["evidence_sha256"] = sorted({
        metadata["evidence_sha256"]
        for metadata in registry.values()
    })

    # Les poids sont declares dans les rapports sources.
    # Leur authenticite n'est pas verifiee independamment.
    report["model_weights_independently_verified"] = False

    report["export_status"] = (
        "completed"
        if train_rows or val_rows
        else "empty"
    )

    return report


# =========================================================
# 16. Exporter un dataset multirun de maniere atomique
# =========================================================

def export_multirun_dataset(
    sources,
    output_dir,
):
    """Publier un dataset TRAIN/VAL issu de runs distincts."""

    output_dir = Path(output_dir).absolute()

    # Interdire tout ecrasement.
    if output_dir.exists() or output_dir.is_symlink():

        raise FileExistsError(
            f"Dataset already exists: {output_dir}"
        )

    # Refuser les liens et points de reanalyse
    # dans les repertoires parents existants.
    for parent in reversed(output_dir.parents):

        if parent.exists() or parent.is_symlink():

            reject_link_or_reparse_point(parent)

            if not parent.is_dir():

                raise ValueError(
                    f"Invalid output parent: {parent}"
                )

    # Charger les rapports avec les empreintes de reference.
    verified_sources = load_multirun_sources(
        sources
    )

    # Construire le registre avant toute ecriture.
    registry = build_multirun_registry(
        verified_sources
    )

    # Restaurer les sessions et consolider les observations.
    examples = consolidate_multirun_examples(
        verified_sources
    )

    validate_multirun_examples(examples)

    # Creer un staging sur le meme disque que la destination.
    output_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    staging_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}_",
            dir=output_dir.parent,
        )
    )

    try:

        train_rows = []
        val_rows = []

        # Creer les quatre repertoires de classes.
        for split in ("train", "val"):

            for category in (
                "smoke",
                "hard_negatives",
            ):

                (
                    staging_dir / split / category
                ).mkdir(
                    parents=True,
                    exist_ok=False,
                )

        # Exporter chaque observation avec son propre run.
        for item in examples:

            verified = item.verified_source

            row = export_verified_example(
                example=item.example,
                output_dir=staging_dir,
                image_root=verified.source.image_root,
                bound_run=verified.bound_run,
            )

            if item.split == DatasetSplit.TRAIN:

                train_rows.append(row)

            elif item.split == DatasetSplit.VAL:

                val_rows.append(row)

            else:

                raise ValueError(
                    "Unexpected export partition."
                )

        # Verifier toutes les provenances et les chevauchements
        # avant la publication des manifestes.
        validate_multirun_export_rows(
            train_rows=train_rows,
            val_rows=val_rows,
            registry=registry,
        )

        # Generer les deux manifestes sans changer leurs colonnes.
        write_verified_manifest(
            rows=train_rows,
            split=DatasetSplit.TRAIN,
            output_dir=staging_dir,
        )

        write_verified_manifest(
            rows=val_rows,
            split=DatasetSplit.VAL,
            output_dir=staging_dir,
        )

        # Verifier tous les PNG effectivement exportes.
        verify_exported_dataset_files(
            rows=train_rows + val_rows,
            output_dir=staging_dir,
        )

        # Construire le rapport global avec le registre des runs.
        report = build_multirun_dataset_report(
            train_rows=train_rows,
            val_rows=val_rows,
            registry=registry,
            output_dir=staging_dir,
        )

        write_verified_dataset_report(
            report=report,
            output_dir=staging_dir,
        )

        # Recontroler la destination avant publication.
        if output_dir.exists() or output_dir.is_symlink():

            raise FileExistsError(
                f"Dataset already exists: {output_dir}"
            )

        # Publier uniquement le dataset integralement valide.
        staging_dir.rename(output_dir)

        return report

    except BaseException:

        # Nettoyer uniquement le staging cree par cet export.
        # Ne jamais supprimer un dataset existant.
        if staging_dir.exists():

            shutil.rmtree(staging_dir)

        raise
