
"""
EmberWatch - M4 Annotation Persistence.

Assurer la sauvegarde durable des annotations humaines,
la conservation des révisions et la restauration des sessions.

Le stockage repose sur SQLite, sans dépendance externe.
"""

from __future__ import annotations

import sqlite3

# Réutiliser la validation complète des candidats
# avant la création d'une session persistante.
from src.false_alarms.annotation_session import (
    validate_session_candidates,
)

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from src.false_alarms.contract import (
    DatasetSplit,
    NegativeCategory,
    ReviewStatus,
)

from src.false_alarms.annotation_contract import (
    ANNOTATION_VERSION,
    HumanAnnotation,
    validate_sha256,
    validate_text,
    validate_utc_timestamp,
)

from src.false_alarms.candidate_loader import (
    LoadedMiningRun,
)

from src.false_alarms.roi_extractor import (
    DEFAULT_CONTEXT_RATIO,
    validate_context_ratio,
)


# =========================================================
# 1. Configuration du stockage
# =========================================================

# Version du schéma de persistance SQLite.
STORE_VERSION = 1

# Version physique de la base SQLite.
DATABASE_SCHEMA_VERSION = 2

# Emplacement local de la base de données.
# Le répertoire data/processed est exclu de Git.
DEFAULT_STORE_PATH = Path(
    "data/processed/false_alarms/annotations.sqlite3"
)

# Temps maximal d'attente en cas de verrouillage SQLite.
SQLITE_TIMEOUT_SECONDS = 10.0

# Seules les partitions TRAIN et VAL peuvent être annotées.
ALLOWED_STORE_SPLITS = frozenset({
    DatasetSplit.TRAIN,
    DatasetSplit.VAL,
})

# Distinguer les prédictions réelles des démonstrations.
ALLOWED_STORE_SOURCES = frozenset({
    "m2",
    "synthetic",
})

# =========================================================
# 2. Contrat des sessions persistantes
# =========================================================

@dataclass(frozen=True)
class StoredAnnotationSession:
    """Représenter une session d'annotation persistante."""

    session_id: str
    annotator_id: str
    created_at_utc: str

    split: DatasetSplit
    prediction_source: str
    model_version: str

    mining_report_sha256: str
    manifest_sha256: str
    predictions_sha256: str

    context_ratio: float
    total_candidates: int

    store_version: int = STORE_VERSION

    # Empreinte optionnelle pour les sessions historiques.
    conversion_report_sha256: str | None = None

    def __post_init__(self) -> None:
        """Vérifier l'intégrité des métadonnées de session."""

        # Vérifier le format de l'identifiant unique.
        validate_text(self.session_id, "session_id")

        if (
            len(self.session_id) != 37
            or not self.session_id.startswith("sess_")
            or any(
                char not in "0123456789abcdef"
                for char in self.session_id[5:]
            )
        ):
            raise ValueError("Invalid session identifier")

        # Vérifier l'identité déclarée de l'annotateur.
        validate_text(self.annotator_id, "annotator_id")

        # Vérifier la date de création en UTC.
        validate_utc_timestamp(self.created_at_utc)

        # Interdire les sessions appartenant à TEST.
        if (
            not isinstance(self.split, DatasetSplit)
            or self.split not in ALLOWED_STORE_SPLITS
        ):
            raise ValueError("Invalid annotation session split")

        # Vérifier la provenance déclarée des prédictions.
        if (
            not isinstance(self.prediction_source, str)
            or self.prediction_source not in ALLOWED_STORE_SOURCES
        ):
            raise ValueError("Invalid prediction source")

        # Vérifier la version du modèle de détection.
        validate_text(self.model_version, "model_version")

        # Vérifier les empreintes des fichiers sources.
        validate_sha256(
            self.mining_report_sha256,
            "mining_report_sha256",
        )

        validate_sha256(
            self.manifest_sha256,
            "manifest_sha256",
        )

        validate_sha256(
            self.predictions_sha256,
            "predictions_sha256",
        )

        # Vérifier la configuration d'extraction des ROI.
        validate_context_ratio(self.context_ratio)

        # Refuser les sessions vides et les valeurs booléennes.
        if (
            type(self.total_candidates) is not int
            or self.total_candidates <= 0
        ):
            raise ValueError("Invalid total candidate count")

        # Refuser les versions de stockage incompatibles.
        if (
            type(self.store_version) is not int
            or self.store_version != STORE_VERSION
        ):
            raise ValueError("Unsupported store version")

        # Reserver la liaison aux sessions M2.
        if self.conversion_report_sha256 is not None:

            if self.prediction_source != "m2":
                raise ValueError(
                    "Synthetic session cannot bind M2 conversion"
                )

            validate_sha256(
                self.conversion_report_sha256,
                "conversion_report_sha256",
            )

    @property
    def is_synthetic(self) -> bool:
        """Identifier une session de démonstration."""

        return self.prediction_source == "synthetic"

# =========================================================
# 3. Création des métadonnées de session
# =========================================================


def create_stored_session(
    mining_run: LoadedMiningRun,
    annotator_id: str,
    split: DatasetSplit = DatasetSplit.TRAIN,
    context_ratio: float = DEFAULT_CONTEXT_RATIO,
    *,
    bound_run=None,
) -> StoredAnnotationSession:
    """Construire les métadonnées d'une nouvelle session."""

    # Vérifier le type du résultat de mining.
    if not isinstance(mining_run, LoadedMiningRun):
        raise TypeError("Expected LoadedMiningRun")

    # Vérifier l'identité déclarée de l'annotateur.
    validate_text(annotator_id, "annotator_id")

    # Refuser les partitions non autorisées.
    if (
        not isinstance(split, DatasetSplit)
        or split not in ALLOWED_STORE_SPLITS
    ):
        raise ValueError("Invalid annotation session split")

    # Vérifier le ratio de contexte avant toute création.
    validate_context_ratio(context_ratio)

    # Réutiliser la validation centralisée du moteur
    # d'annotation pour garantir la cohérence des candidats.
    candidates = validate_session_candidates(
        mining_run,
        split,
    )

    # Recuperer la provenance de conversion.
    conversion_hash = None

    if bound_run is not None:

        from src.false_alarms.provenance_binding import (
            BoundMiningRun,
        )

        if not isinstance(bound_run, BoundMiningRun):
            raise TypeError("Invalid bound mining run")

        if bound_run.mining_run != mining_run:
            raise ValueError(
                "Stored session mining provenance mismatch"
            )

        conversion_hash = (
            bound_run.conversion_report_sha256
        )

    # Construire une session avec un identifiant unique
    # et un horodatage UTC.
    return StoredAnnotationSession(
        session_id=f"sess_{uuid4().hex}",
        annotator_id=annotator_id,
        created_at_utc=datetime.now(
            timezone.utc
        ).isoformat(),
        split=split,
        prediction_source=mining_run.prediction_source,
        model_version=mining_run.model_version,
        mining_report_sha256=(
            mining_run.mining_report_sha256
        ),
        manifest_sha256=mining_run.manifest_sha256,
        predictions_sha256=(
            mining_run.predictions_sha256
        ),
        context_ratio=float(context_ratio),
        total_candidates=len(candidates),
        store_version=STORE_VERSION,
        conversion_report_sha256=conversion_hash,
    )


# =========================================================
# 4. Connexion SQLite
# =========================================================

def connect_annotation_store(
    database_path: str | Path = DEFAULT_STORE_PATH,
) -> sqlite3.Connection:
    """Ouvrir une connexion SQLite configurée pour M4."""

    # Vérifier le type du chemin fourni.
    if not isinstance(database_path, (str, Path)):
        raise TypeError("Invalid database path type")

    # Refuser un chemin vide.
    if isinstance(database_path, str):
        validate_text(database_path, "database_path")

    # Convertir le chemin en objet Path.
    path = Path(database_path)

    # Refuser les extensions non autorisées.
    if path.suffix.lower() not in {
        ".sqlite3",
        ".sqlite",
        ".db",
    }:
        raise ValueError("Invalid database extension")

    # Refuser un lien symbolique comme fichier de stockage.
    if path.is_symlink():
        raise ValueError("Database symbolic links are forbidden")

    # Refuser un répertoire à la place de la base.
    if path.exists() and not path.is_file():
        raise ValueError("Database path is not a regular file")

    # Créer uniquement le répertoire de stockage nécessaire.
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Ouvrir la connexion avec gestion explicite
    # des transactions.
    connection = sqlite3.connect(
        str(path),
        timeout=SQLITE_TIMEOUT_SECONDS,
        isolation_level=None,
    )

    try:

        # Permettre l'accès aux colonnes par leur nom.
        connection.row_factory = sqlite3.Row

        # Activer les contraintes de clés étrangères.
        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        # Vérifier que les contraintes sont actives.
        foreign_keys = connection.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0]

        if foreign_keys != 1:
            raise RuntimeError(
                "SQLite foreign keys could not be enabled"
            )

        # Privilégier la durabilité des transactions.
        connection.execute(
            "PRAGMA synchronous = FULL"
        )

        # Désactiver les modifications du schéma interne
        # via les opérations SQL ordinaires.
        connection.execute(
            "PRAGMA writable_schema = OFF"
        )

       
        # Activer les triggers récursifs pour protéger
        # également les opérations de remplacement SQL.
        connection.execute(
            "PRAGMA recursive_triggers = ON"
        )

        # Vérifier l'activation effective de la protection.
        recursive_triggers = connection.execute(
            "PRAGMA recursive_triggers"
        ).fetchone()[0]

        if recursive_triggers != 1:
            raise RuntimeError(
                "SQLite recursive triggers could not be enabled"
            )

        # Retourner la connexion correctement configurée.
        return connection


    except BaseException:

        # Libérer la connexion si la configuration échoue.
        connection.close()

        raise

# =========================================================
# 5. Schéma SQLite et contraintes d'intégrité
# =========================================================

LEGACY_SCHEMA_STATEMENTS = (

    # Table des sessions persistantes.
    """
    CREATE TABLE IF NOT EXISTS annotation_sessions (
        session_id TEXT PRIMARY KEY NOT NULL,
        annotator_id TEXT NOT NULL,
        created_at_utc TEXT NOT NULL,

        split TEXT NOT NULL
            CHECK (split IN ('train', 'val')),

        prediction_source TEXT NOT NULL
            CHECK (prediction_source IN ('m2', 'synthetic')),

        model_version TEXT NOT NULL,

        mining_report_sha256 TEXT NOT NULL
            CHECK (length(mining_report_sha256) = 64),

        manifest_sha256 TEXT NOT NULL
            CHECK (length(manifest_sha256) = 64),

        predictions_sha256 TEXT NOT NULL
            CHECK (length(predictions_sha256) = 64),

        context_ratio REAL NOT NULL
            CHECK (context_ratio >= 0 AND context_ratio <= 2),

        total_candidates INTEGER NOT NULL
            CHECK (total_candidates > 0),

        store_version INTEGER NOT NULL
            CHECK (store_version = 1)
    )
    """,

    # Table des décisions humaines et de leurs révisions.
    """
    CREATE TABLE IF NOT EXISTS annotations (
        revision_order INTEGER PRIMARY KEY AUTOINCREMENT,

        annotation_id TEXT NOT NULL UNIQUE,
        session_id TEXT NOT NULL,
        candidate_id TEXT NOT NULL,

        annotator_id TEXT NOT NULL,
        annotated_at_utc TEXT NOT NULL,

        category TEXT NOT NULL CHECK (
            category IN (
                'smoke',
                'cloud',
                'fog',
                'dust',
                'steam',
                'glare',
                'haze',
                'other_negative',
                'unknown'
            )
        ),

        review_status TEXT NOT NULL
            CHECK (
                review_status IN ('verified', 'ambiguous')
            ),

        notes TEXT NOT NULL
            CHECK (length(trim(notes)) > 0),

        prediction_source TEXT NOT NULL
            CHECK (
                prediction_source IN ('m2', 'synthetic')
            ),

        image_sha256 TEXT NOT NULL
            CHECK (length(image_sha256) = 64),

        mining_report_sha256 TEXT NOT NULL
            CHECK (length(mining_report_sha256) = 64),

        previous_annotation_id TEXT UNIQUE,

        annotation_version TEXT NOT NULL
            CHECK (annotation_version = '1.0'),

        FOREIGN KEY (session_id)
            REFERENCES annotation_sessions(session_id)
            ON DELETE RESTRICT,

        UNIQUE (
            session_id,
            candidate_id,
            annotation_id
        ),

        FOREIGN KEY (
            session_id,
            candidate_id,
            previous_annotation_id
        )
        REFERENCES annotations (
            session_id,
            candidate_id,
            annotation_id
        )
        ON DELETE RESTRICT,

        CHECK (
            previous_annotation_id IS NULL
            OR previous_annotation_id != annotation_id
        ),

        CHECK (
            (
                review_status = 'verified'
                AND category != 'unknown'
            )
            OR
            (
                review_status = 'ambiguous'
                AND category = 'unknown'
            )
        )
    )
    """,

    # Interdire plusieurs annotations initiales pour
    # un même candidat au sein d'une session.
    """
    CREATE UNIQUE INDEX IF NOT EXISTS
        idx_annotations_initial_revision
    ON annotations (
        session_id,
        candidate_id
    )
    WHERE previous_annotation_id IS NULL
    """,

    # Accélérer la restauration de l'historique.
    """
    CREATE INDEX IF NOT EXISTS
        idx_annotations_session_history
    ON annotations (
        session_id,
        revision_order
    )
    """,

    # Accélérer la recherche des révisions d'un candidat.
    """
    CREATE INDEX IF NOT EXISTS
        idx_annotations_candidate_history
    ON annotations (
        session_id,
        candidate_id,
        revision_order
    )
    """,

    # Accélérer la recherche des sessions compatibles.
    """
    CREATE INDEX IF NOT EXISTS
        idx_sessions_provenance
    ON annotation_sessions (
        mining_report_sha256,
        split,
        prediction_source
    )
    """,

    # Interdire la modification directe d'une annotation.
    # Toute correction doit créer une nouvelle révision.
    """
    CREATE TRIGGER IF NOT EXISTS
        prevent_annotation_update
    BEFORE UPDATE ON annotations
    BEGIN
        SELECT RAISE(
            ABORT,
            'Annotation history is immutable'
        );
    END
    """,

    # Protéger l'historique contre la suppression directe.
    """
    CREATE TRIGGER IF NOT EXISTS
        prevent_annotation_delete
    BEFORE DELETE ON annotations
    BEGIN
        SELECT RAISE(
            ABORT,
            'Annotation deletion is forbidden'
        );
    END
    """,

    # Empêcher la modification des métadonnées
    # d'une session déjà enregistrée.
    """
    CREATE TRIGGER IF NOT EXISTS
        prevent_session_update
    BEFORE UPDATE ON annotation_sessions
    BEGIN
        SELECT RAISE(
            ABORT,
            'Session metadata is immutable'
        );
    END
    """,

    # Préserver les sessions enregistrées.
    """
    CREATE TRIGGER IF NOT EXISTS
        prevent_session_delete
    BEFORE DELETE ON annotation_sessions
    BEGIN
        SELECT RAISE(
            ABORT,
            'Session deletion is forbidden'
        );
    END
    """,
)



# Extension additive du schema historique.
PROVENANCE_SCHEMA_STATEMENTS = (

    """
    CREATE TABLE IF NOT EXISTS session_conversion_bindings (
        session_id TEXT PRIMARY KEY NOT NULL,

        conversion_report_sha256 TEXT NOT NULL
            CHECK (
                length(conversion_report_sha256) = 64
                AND conversion_report_sha256
                    NOT GLOB '*[^0-9a-f]*'
            ),

        FOREIGN KEY (session_id)
            REFERENCES annotation_sessions(session_id)
            ON DELETE RESTRICT
            DEFERRABLE INITIALLY DEFERRED
    )
    """,

    # Interdire la modification des liaisons.
    """
    CREATE TRIGGER IF NOT EXISTS
        prevent_conversion_binding_update
    BEFORE UPDATE ON session_conversion_bindings
    BEGIN
        SELECT RAISE(
            ABORT,
            'Conversion binding is immutable'
        );
    END
    """,

    # Interdire la suppression des liaisons.
    """
    CREATE TRIGGER IF NOT EXISTS
        prevent_conversion_binding_delete
    BEFORE DELETE ON session_conversion_bindings
    BEGIN
        SELECT RAISE(
            ABORT,
            'Conversion binding deletion is forbidden'
        );
    END
    """,

    # Une liaison doit preceder la creation de sa session.
    """
    CREATE TRIGGER IF NOT EXISTS
        prevent_retroactive_conversion_binding
    BEFORE INSERT ON session_conversion_bindings
    WHEN EXISTS (
        SELECT 1
        FROM annotation_sessions
        WHERE session_id = NEW.session_id
    )
    BEGIN
        SELECT RAISE(
            ABORT,
            'Retroactive conversion binding is forbidden'
        );
    END
    """,

    # Refuser une session synthetique avec une liaison M2.
    """
    CREATE TRIGGER IF NOT EXISTS
        prevent_synthetic_conversion_binding
    BEFORE INSERT ON annotation_sessions
    WHEN NEW.prediction_source != 'm2'
        AND EXISTS (
            SELECT 1
            FROM session_conversion_bindings
            WHERE session_id = NEW.session_id
        )
    BEGIN
        SELECT RAISE(
            ABORT,
            'Conversion binding requires an M2 session'
        );
    END
    """,
)

SCHEMA_STATEMENTS = (
    LEGACY_SCHEMA_STATEMENTS
    + PROVENANCE_SCHEMA_STATEMENTS
)


def read_schema_definitions(
    connection: sqlite3.Connection,
) -> dict:
    """Lire les définitions SQL des objets applicatifs."""

    # Exclure les objets internes générés par SQLite,
    # notamment les index automatiques et sqlite_sequence.
    rows = connection.execute(
        """
        SELECT type, name, tbl_name, sql
        FROM sqlite_master
        WHERE name NOT GLOB 'sqlite_*'
        ORDER BY type, name
        """
    ).fetchall()

    # Associer chaque objet à sa table et à sa définition.
    return {
        (row[0], row[1]): (row[2], row[3])
        for row in rows
    }


def validate_schema_definitions(
    connection: sqlite3.Connection,
    *,
    legacy: bool = False,
) -> None:
    """Comparer le schéma réel au schéma de référence."""

    # Construire une base de référence uniquement en mémoire.
    reference = sqlite3.connect(":memory:")

    try:
        # Reproduire le schéma officiel du stockage.
        statements = (
            LEGACY_SCHEMA_STATEMENTS
            if legacy
            else SCHEMA_STATEMENTS
        )

        for statement in statements:
            reference.execute(statement)

        # Lire les définitions générées par SQLite.
        expected = read_schema_definitions(reference)

        # Lire les définitions de la base réelle.
        actual = read_schema_definitions(connection)

        # Refuser toute différence de structure SQL.
        if actual != expected:
            raise RuntimeError(
                "Annotation store schema definitions mismatch"
            )

    finally:
        # Libérer systématiquement la base de référence.
        reference.close()

# =========================================================
# 6. Initialisation transactionnelle du stockage
# =========================================================


def initialize_annotation_store(
    database_path: str | Path = DEFAULT_STORE_PATH,
) -> Path:
    """Initialiser et vérifier le stockage SQLite."""

    # Ouvrir une connexion configurée pour M4.
    connection = connect_annotation_store(database_path)

    try:

        # Activer les triggers récursifs pour renforcer
        # la protection contre les remplacements SQL.
        connection.execute(
            "PRAGMA recursive_triggers = ON"
        )

        # Réserver une transaction d'écriture.
        connection.execute("BEGIN IMMEDIATE")

        # Lire la version actuelle du schéma.
        current_version = connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

        # Refuser les versions non prises en charge.
        if current_version not in (
            0,
            STORE_VERSION,
            DATABASE_SCHEMA_VERSION,
        ):
            raise ValueError(
                f"Unsupported database version: "
                f"{current_version}"
            )

        # Identifier les objets déjà présents.
        existing_objects = connection.execute(
            """
            SELECT type, name
            FROM sqlite_master
            WHERE name NOT GLOB 'sqlite_*'
            """
        ).fetchall()

        if current_version == 0:

            # Ne pas initialiser une base inconnue
            # contenant déjà des objets SQL.
            if existing_objects:
                raise ValueError(
                    "Unversioned database is not empty"
                )

            # Créer les tables, index et triggers
            # dans une seule transaction.
            for statement in SCHEMA_STATEMENTS:
                connection.execute(statement)

            # Enregistrer la version du schéma.
            connection.execute(
                f"PRAGMA user_version = "
                f"{DATABASE_SCHEMA_VERSION}"
            )

        elif current_version == STORE_VERSION:

            # Verifier exactement le schema historique.
            validate_schema_definitions(
                connection,
                legacy=True,
            )

            # Ajouter les nouveaux objets sous transaction.
            for statement in PROVENANCE_SCHEMA_STATEMENTS:
                connection.execute(statement)

            connection.execute(
                f"PRAGMA user_version = "
                f"{DATABASE_SCHEMA_VERSION}"
            )

            # Ne pas inventer les anciennes provenances.

        # Vérifier la présence des objets obligatoires.
        required_objects = {
            ("table", "annotation_sessions"),
            ("table", "session_conversion_bindings"),
            ("table", "annotations"),

            ("index", "idx_annotations_initial_revision"),
            ("index", "idx_annotations_session_history"),
            ("index", "idx_annotations_candidate_history"),
            ("index", "idx_sessions_provenance"),

            ("trigger", "prevent_annotation_update"),
            ("trigger", "prevent_annotation_delete"),
            ("trigger", "prevent_session_update"),
            ("trigger", "prevent_session_delete"),
            ("trigger", "prevent_conversion_binding_update"),
            ("trigger", "prevent_conversion_binding_delete"),
            ("trigger", "prevent_synthetic_conversion_binding"),
            ("trigger", "prevent_retroactive_conversion_binding"),
        }

        actual_objects = {
            (row["type"], row["name"])
            for row in connection.execute(
                """
                SELECT type, name
                FROM sqlite_master
                WHERE name NOT GLOB 'sqlite_*'
                """
            ).fetchall()
        }

        # Refuser un schéma incomplet ou inattendu.
        if actual_objects != required_objects:
            raise RuntimeError(
                "Invalid annotation database schema"
            )

        # Vérifier les définitions SQL exactes afin de
        # détecter toute modification des tables,
        # des index ou des triggers de protection.
        validate_schema_definitions(connection)

        # Vérifier l'intégrité structurelle de SQLite.
        integrity_results = connection.execute(
            "PRAGMA integrity_check"
        ).fetchall()

        if (
            len(integrity_results) != 1
            or integrity_results[0][0] != "ok"
        ):
            raise RuntimeError(
                "Annotation database integrity check failed"
            )

        # Vérifier toutes les relations de clés étrangères.
        foreign_key_errors = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        if foreign_key_errors:
            raise RuntimeError(
                "Annotation database contains "
                "foreign key violations"
            )

        # Confirmer la transaction uniquement après
        # la réussite de tous les contrôles.
        connection.execute("COMMIT")

        # Retourner le chemin absolu de la base.
        return Path(database_path).resolve()

    except BaseException:

        # Annuler les modifications si une erreur survient.
        if connection.in_transaction:
            connection.execute("ROLLBACK")

        raise

    finally:

        # Toujours libérer la connexion SQLite.
        connection.close()

    # =====================================================
    # 5.1. Validation renforcée des définitions SQL
    # =====================================================

    def test_modified_update_trigger_rejected(self):
        """Détecter un trigger UPDATE devenu inefficace."""

        connection = self.open_database()

        # Supprimer le trigger de protection original.
        connection.execute(
            "DROP TRIGGER prevent_annotation_update"
        )

        # Recréer un trigger portant le même nom,
        # mais ne bloquant plus les modifications.
        connection.execute(
            """
            CREATE TRIGGER prevent_annotation_update
            BEFORE UPDATE ON annotations
            BEGIN
                SELECT 1;
            END
            """
        )

        # Le schéma modifié doit être rejeté.
        with self.assertRaisesRegex(
            RuntimeError,
            "schema definitions mismatch",
        ):
            initialize_annotation_store(
                self.database_path
            )

    def test_modified_delete_trigger_rejected(self):
        """Détecter un trigger DELETE devenu inefficace."""

        connection = self.open_database()

        connection.execute(
            "DROP TRIGGER prevent_annotation_delete"
        )

        # Simuler la suppression de la protection
        # contre l'effacement des annotations.
        connection.execute(
            """
            CREATE TRIGGER prevent_annotation_delete
            BEFORE DELETE ON annotations
            BEGIN
                SELECT 1;
            END
            """
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "schema definitions mismatch",
        ):
            initialize_annotation_store(
                self.database_path
            )

    def test_modified_unique_index_rejected(self):
        """Détecter la suppression d'une contrainte UNIQUE."""

        connection = self.open_database()

        connection.execute(
            "DROP INDEX idx_annotations_initial_revision"
        )

        # Recréer un index non unique avec le même nom.
        connection.execute(
            """
            CREATE INDEX idx_annotations_initial_revision
            ON annotations(session_id, candidate_id)
            WHERE previous_annotation_id IS NULL
            """
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "schema definitions mismatch",
        ):
            initialize_annotation_store(
                self.database_path
            )

    def test_modified_table_definition_rejected(self):
        """Détecter une modification de structure de table."""

        connection = self.open_database()

        # Ajouter une colonne non prévue par le contrat.
        connection.execute(
            """
            ALTER TABLE annotations
            ADD COLUMN unexpected_column TEXT
            """
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "schema definitions mismatch",
        ):
            initialize_annotation_store(
                self.database_path
            )

    def test_sqlite_prefix_filter_precision(self):
        """Ne pas ignorer un objet applicatif inattendu."""

        connection = self.open_database()

        # Ce nom commence par sqlite suivi de X,
        # et non par le préfixe interne sqlite_.
        connection.execute(
            """
            CREATE TABLE sqliteXunexpected (
                id INTEGER PRIMARY KEY
            )
            """
        )

        with self.assertRaises(RuntimeError):
            initialize_annotation_store(
                self.database_path
            )

# =========================================================
# 7. Enregistrement persistant des sessions d'annotation
# =========================================================

def register_annotation_session(
    session: StoredAnnotationSession,
    database_path: str | Path = DEFAULT_STORE_PATH,
    *,
    bound_run=None,
) -> StoredAnnotationSession:
    """
    Enregistrer une nouvelle session dans la base SQLite.

    Garanties :
    - Validation des metadonnees.
    - Verification du schema SQLite.
    - Insertion transactionnelle.
    - Refus des identifiants dupliques.
    - Annulation automatique en cas d'erreur.
    - Conservation des sessions existantes.

    Retourne la session apres validation de la transaction.
    """

    # 1. Verifier le type de la session.
    if not isinstance(session, StoredAnnotationSession):
        raise TypeError(
            "session must be a StoredAnnotationSession"
        )

    # 2. Revalider les metadonnees avant leur persistance.
    session.__post_init__()

    # Exiger une provenance de conversion pour toute
    # nouvelle session M2 enregistree.
    if session.prediction_source == "m2":

        from src.false_alarms.provenance_binding import (
            BoundMiningRun,
        )

        if bound_run is None:
            raise ValueError(
                "M2 session registration requires a bound mining run"
            )

        if not isinstance(bound_run, BoundMiningRun):
            raise TypeError("Invalid bound mining run")

        if session.conversion_report_sha256 is None:
            raise ValueError(
                "M2 session registration requires conversion SHA256"
            )

        # Reutiliser les controles de provenance existants.
        validate_stored_conversion_binding(
            session=session,
            mining_run=bound_run.mining_run,
            bound_run=bound_run,
        )

    # Une demonstration synthetique ne peut pas
    # recevoir de provenance de conversion M2.
    elif bound_run is not None:

        raise ValueError(
            "Synthetic session cannot bind M2 conversion"
        )

    # 3. Initialiser et verifier la base de donnees.
    resolved_path = initialize_annotation_store(
        database_path
    )

    # 4. Ouvrir une connexion protegee.
    connection = connect_annotation_store(
        resolved_path
    )

    try:
        # 5. Demarrer une transaction d'ecriture.
        connection.execute("BEGIN IMMEDIATE")

        # Verifier les definitions du schema sous verrou.
        validate_schema_definitions(connection)

        # 6. Refuser une session deja enregistree.
        existing = connection.execute(
            """
            SELECT session_id
            FROM annotation_sessions
            WHERE session_id = ?
            """,
            (session.session_id,),
        ).fetchone()

        if existing is not None:
            raise ValueError(
                "Annotation session already exists: "
                f"{session.session_id}"
            )

        # Inserer la liaison avant sa session.
        # La cle etrangere est verifiee au COMMIT.
        # Sauvegarder la liaison dans la meme transaction.
        if session.conversion_report_sha256 is not None:

            connection.execute(
                '''
                INSERT INTO session_conversion_bindings (
                    session_id,
                    conversion_report_sha256
                )
                VALUES (?, ?)
                ''',
                (
                    session.session_id,
                    session.conversion_report_sha256,
                ),
            )

        # 7. Inserer les metadonnees avec des parametres SQL.
        connection.execute(
            """
            INSERT INTO annotation_sessions (
                session_id,
                annotator_id,
                created_at_utc,
                split,
                prediction_source,
                model_version,
                mining_report_sha256,
                manifest_sha256,
                predictions_sha256,
                context_ratio,
                total_candidates,
                store_version
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session.session_id,
                session.annotator_id,
                session.created_at_utc,
                session.split.value,
                session.prediction_source,
                session.model_version,
                session.mining_report_sha256,
                session.manifest_sha256,
                session.predictions_sha256,
                session.context_ratio,
                session.total_candidates,
                session.store_version,
            ),
        )

        # 8. Valider definitivement l'insertion.
        connection.execute("COMMIT")

        return session

    except BaseException:
        # 9. Annuler la transaction en cas d'echec.
        if connection.in_transaction:
            connection.execute("ROLLBACK")

        raise

    finally:
        # 10. Toujours liberer la connexion SQLite.
        connection.close()

# =========================================================
# 8. Validation de la provenance de la session
# =========================================================

def validate_store_session_binding(
    session: StoredAnnotationSession,
    mining_run: LoadedMiningRun,
) -> tuple:
    """Verifier la correspondance entre session et mining."""

    if not isinstance(session, StoredAnnotationSession):
        raise TypeError(
            "session must be a StoredAnnotationSession"
        )

    session.__post_init__()

    # Reutiliser le validateur commun des candidats.
    candidates = validate_session_candidates(
        mining_run,
        session.split,
    )

    # Verifier toutes les informations de provenance.
    for field in (
        "prediction_source",
        "model_version",
        "mining_report_sha256",
        "manifest_sha256",
        "predictions_sha256",
    ):
        if getattr(session, field) != getattr(
            mining_run, field
        ):
            raise ValueError(
                f"Session provenance mismatch: {field}"
            )

    # Verifier que la partition contient toujours
    # le meme nombre de candidats.
    if session.total_candidates != len(candidates):
        raise ValueError(
            "Session candidate count mismatch"
        )

    return candidates


# =========================================================
# 9. Sauvegarde persistante des annotations humaines
# =========================================================



def validate_stored_conversion_binding(
    session: StoredAnnotationSession,
    mining_run: LoadedMiningRun,
    bound_run=None,
) -> None:
    """Verifier la provenance persistante de conversion."""

    validate_store_session_binding(
        session,
        mining_run,
    )

    if bound_run is None:

        if session.conversion_report_sha256 is not None:
            raise ValueError(
                "Stored session requires its bound mining run"
            )

        # Compatibilite temporaire des sessions historiques.
        return

    from src.false_alarms.provenance_binding import (
        BoundMiningRun,
    )

    if not isinstance(bound_run, BoundMiningRun):
        raise TypeError("Invalid bound mining run")

    if bound_run.mining_run != mining_run:
        raise ValueError(
            "Stored session mining provenance mismatch"
        )

    if session.conversion_report_sha256 is None:
        raise ValueError(
            "Legacy session has no conversion binding"
        )

    if (
        session.conversion_report_sha256
        != bound_run.conversion_report_sha256
    ):
        raise ValueError(
            "Stored session conversion SHA256 mismatch"
        )


def save_annotation(
    session: StoredAnnotationSession,
    annotation: HumanAnnotation,
    mining_run: LoadedMiningRun,
    database_path: str | Path = DEFAULT_STORE_PATH,
    *,
    bound_run=None,
) -> HumanAnnotation:
    """
    Ajouter une annotation humaine a une session existante.

    Chaque correction cree une nouvelle revision.
    Les annotations precedentes ne sont jamais remplacees.
    """

    # 1. Verifier le contrat de l'annotation.
    if not isinstance(annotation, HumanAnnotation):
        raise TypeError(
            "annotation must be a HumanAnnotation"
        )

    annotation.__post_init__()

    # 2. Verifier la provenance de la session.
    # Refuser les nouvelles annotations M2
    # sans provenance de conversion.
    if (
        session.prediction_source == "m2"
        and bound_run is None
    ):
        raise ValueError(
            "M2 annotation requires a bound mining run"
        )

    validate_stored_conversion_binding(
        session=session,
        mining_run=mining_run,
        bound_run=bound_run,
    )

    candidates = validate_store_session_binding(
        session,
        mining_run,
    )

    candidate_ids = {
        candidate.candidate_id
        for candidate in candidates
    }

    # Refuser un candidat absent de la partition.
    if annotation.candidate_id not in candidate_ids:
        raise ValueError(
            "Annotation candidate does not belong "
            "to the session"
        )

    # Verifier la reference originale de l'image.
    if bound_run is not None:

        from src.false_alarms.provenance_binding import (
            require_bound_candidate,
        )

        loaded = next(
            candidate
            for candidate in candidates
            if candidate.candidate_id
            == annotation.candidate_id
        )

        binding = require_bound_candidate(
            bound_run,
            loaded,
        )

        if annotation.image_sha256 != binding.image_sha256:
            raise ValueError(
                "Annotation conversion image SHA256 mismatch"
            )

    # 3. Verifier la liaison annotation-session.
    for field in (
        "annotator_id",
        "prediction_source",
        "mining_report_sha256",
    ):
        if getattr(annotation, field) != getattr(
            session, field
        ):
            raise ValueError(
                f"Annotation session mismatch: {field}"
            )

    # Verifier la chronologie de l'annotation.
    annotation_time = datetime.fromisoformat(
        annotation.annotated_at_utc.replace("Z", "+00:00")
    )

    session_time = datetime.fromisoformat(
        session.created_at_utc.replace("Z", "+00:00")
    )

    if annotation_time < session_time:
        raise ValueError(
            "Annotation predates session creation"
        )

    # 4. Initialiser et verifier la base.
    resolved_path = initialize_annotation_store(
        database_path
    )

    connection = connect_annotation_store(
        resolved_path
    )

    try:
        # 5. Verrouiller les ecritures concurrentes.
        connection.execute("BEGIN IMMEDIATE")

        validate_schema_definitions(connection)

        # 6. Verifier que la session existe.
        stored_session = connection.execute(
            """
            SELECT
                annotation_sessions.*,
                session_conversion_bindings.conversion_report_sha256
            FROM annotation_sessions
            LEFT JOIN session_conversion_bindings
                ON annotation_sessions.session_id
                = session_conversion_bindings.session_id
            WHERE annotation_sessions.session_id = ?
            """,
            (session.session_id,),
        ).fetchone()

        if stored_session is None:
            raise ValueError(
                "Annotation session is not registered"
            )

        # Comparer toutes les metadonnees persistantes.
        expected_session = vars(session).copy()
        expected_session["split"] = session.split.value

        if dict(stored_session) != expected_session:
            raise ValueError(
                "Stored session metadata mismatch"
            )

        # 7. Refuser un identifiant deja utilise.
        duplicate = connection.execute(
            """
            SELECT annotation_id
            FROM annotations
            WHERE annotation_id = ?
            """,
            (annotation.annotation_id,),
        ).fetchone()

        if duplicate is not None:
            raise ValueError(
                "Annotation identifier already exists"
            )

        # 8. Recuperer la derniere revision du candidat.
        previous = connection.execute(
            """
            SELECT *
            FROM annotations
            WHERE session_id = ?
              AND candidate_id = ?
            ORDER BY revision_order DESC
            LIMIT 1
            """,
            (
                session.session_id,
                annotation.candidate_id,
            ),
        ).fetchone()

        if previous is None:
            # Une annotation initiale ne doit pas
            # referencer une revision precedente.
            if annotation.previous_annotation_id is not None:
                raise ValueError(
                    "Initial annotation cannot have a parent"
                )

        else:
            # Une correction doit prolonger la derniere
            # revision, jamais une ancienne branche.
            if (
                annotation.previous_annotation_id
                != previous["annotation_id"]
            ):
                raise ValueError(
                    "Annotation must extend latest revision"
                )

            # Conserver la provenance de la revision.
            for field in (
                "annotator_id",
                "prediction_source",
                "mining_report_sha256",
                "image_sha256",
            ):
                if getattr(annotation, field) != previous[field]:
                    raise ValueError(
                        f"Revision provenance mismatch: {field}"
                    )

            previous_time = datetime.fromisoformat(
                previous["annotated_at_utc"].replace(
                    "Z", "+00:00"
                )
            )

            if annotation_time <= previous_time:
                raise ValueError(
                    "Revision timestamp must be newer"
                )

        # 9. Inserer une nouvelle revision immutable.
        connection.execute(
            """
            INSERT INTO annotations (
                annotation_id,
                session_id,
                candidate_id,
                annotator_id,
                annotated_at_utc,
                category,
                review_status,
                notes,
                prediction_source,
                image_sha256,
                mining_report_sha256,
                previous_annotation_id,
                annotation_version
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                annotation.annotation_id,
                session.session_id,
                annotation.candidate_id,
                annotation.annotator_id,
                annotation.annotated_at_utc,
                annotation.category.value,
                annotation.review_status.value,
                annotation.notes,
                annotation.prediction_source,
                annotation.image_sha256,
                annotation.mining_report_sha256,
                annotation.previous_annotation_id,
                annotation.annotation_version,
            ),
        )

        # 10. Confirmer la sauvegarde.
        connection.execute("COMMIT")

        return annotation

    except BaseException:
        # Annuler toute insertion non validee.
        if connection.in_transaction:
            connection.execute("ROLLBACK")

        raise

    finally:
        # Toujours fermer la connexion.
        connection.close()

# =========================================================
# 10. Reconstruction des objets depuis SQLite
# =========================================================

def deserialize_stored_session(
    row: sqlite3.Row,
) -> StoredAnnotationSession:
    """
    Reconstruire une session a partir d'une ligne SQLite.

    Le constructeur valide automatiquement les metadonnees.
    """

    # Verifier le type de la ligne.
    if not isinstance(row, sqlite3.Row):
        raise TypeError(
            "row must be a sqlite3.Row"
        )

    # Reconstruire la session avec ses types d'origine.
    return StoredAnnotationSession(
        session_id=row["session_id"],
        annotator_id=row["annotator_id"],
        created_at_utc=row["created_at_utc"],
        split=DatasetSplit(row["split"]),
        prediction_source=row["prediction_source"],
        model_version=row["model_version"],
        mining_report_sha256=row[
            "mining_report_sha256"
        ],
        manifest_sha256=row["manifest_sha256"],
        predictions_sha256=row[
            "predictions_sha256"
        ],
        context_ratio=row["context_ratio"],
        total_candidates=row["total_candidates"],
        store_version=row["store_version"],

        conversion_report_sha256=(
            row["conversion_report_sha256"]
            if "conversion_report_sha256" in row.keys()
            else None
        ),
    )


def deserialize_annotation(
    row: sqlite3.Row,
) -> HumanAnnotation:
    """
    Reconstruire une annotation humaine depuis SQLite.

    Les categories et les statuts sont convertis
    vers les enumerations du contrat M4.

    Le constructeur HumanAnnotation valide
    automatiquement les champs reconstruits.
    """

    # Verifier le type de la ligne.
    if not isinstance(row, sqlite3.Row):
        raise TypeError(
            "row must be a sqlite3.Row"
        )

    # Reconstruire l'annotation sans les colonnes
    # techniques propres au stockage SQLite.
    return HumanAnnotation(
        annotation_id=row["annotation_id"],
        candidate_id=row["candidate_id"],
        annotator_id=row["annotator_id"],
        annotated_at_utc=row["annotated_at_utc"],
        category=NegativeCategory(row["category"]),
        review_status=ReviewStatus(
            row["review_status"]
        ),
        notes=row["notes"],
        prediction_source=row["prediction_source"],
        image_sha256=row["image_sha256"],
        mining_report_sha256=row[
            "mining_report_sha256"
        ],
        previous_annotation_id=row[
            "previous_annotation_id"
        ],
        annotation_version=row[
            "annotation_version"
        ],
    )

# =========================================================
# 11. Chargement des sessions persistantes
# =========================================================

def load_stored_session(
    session_id: str,
    database_path: str | Path = DEFAULT_STORE_PATH,
) -> StoredAnnotationSession:
    """Charger les metadonnees d'une session existante."""

    # 1. Valider l'identifiant de session.
    validate_text(session_id, "session_id")

    if (
        len(session_id) != 37
        or not session_id.startswith("sess_")
        or any(
            char not in "0123456789abcdef"
            for char in session_id[5:]
        )
    ):
        raise ValueError("Invalid session identifier")

    # 2. Refuser une base inexistante.
    path = Path(database_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Annotation database not found: {path}"
        )

    # 3. Verifier le schema et ouvrir la connexion.
    resolved_path = initialize_annotation_store(path)

    connection = connect_annotation_store(
        resolved_path
    )

    try:
        # Utiliser une transaction de lecture coherente.
        connection.execute("BEGIN")

        validate_schema_definitions(connection)

        # 4. Rechercher la session demandee.
        row = connection.execute(
            """
            SELECT
                annotation_sessions.*,
                session_conversion_bindings.conversion_report_sha256
            FROM annotation_sessions
            LEFT JOIN session_conversion_bindings
                ON annotation_sessions.session_id
                = session_conversion_bindings.session_id
            WHERE annotation_sessions.session_id = ?
            """,
            (session_id,),
        ).fetchone()

        if row is None:
            raise ValueError(
                f"Annotation session not found: {session_id}"
            )

        # 5. Reconstruire et valider les metadonnees.
        session = deserialize_stored_session(row)

        connection.execute("COMMIT")

        return session

    except BaseException:
        if connection.in_transaction:
            connection.execute("ROLLBACK")

        raise

    finally:
        connection.close()


# =========================================================
# 12. Chargement et validation de l'historique
# =========================================================

def load_annotation_history(
    session: StoredAnnotationSession,
    mining_run: LoadedMiningRun,
    database_path: str | Path = DEFAULT_STORE_PATH,
    *,
    bound_run=None,
) -> tuple[HumanAnnotation, ...]:
    """
    Charger toutes les revisions d'une session.

    L'historique est retourne uniquement si toutes
    les annotations respectent les contrats M4.
    """

    # 1. Verifier la correspondance session-mining.
    # Une session liee exige son rapport de conversion.
    # Les anciennes sessions non liees restent consultables
    # uniquement pour les besoins d'audit historique.
    validate_stored_conversion_binding(
        session=session,
        mining_run=mining_run,
        bound_run=bound_run,
    )

    candidates = validate_store_session_binding(
        session,
        mining_run,
    )

    candidate_index = {
        candidate.candidate_id: candidate
        for candidate in candidates
    }

    # 2. Refuser une base inexistante.
    path = Path(database_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Annotation database not found: {path}"
        )

    resolved_path = initialize_annotation_store(path)

    connection = connect_annotation_store(
        resolved_path
    )

    try:
        # 3. Lire les metadonnees et l'historique
        # dans une meme transaction.
        connection.execute("BEGIN")

        validate_schema_definitions(connection)

        stored_row = connection.execute(
            """
            SELECT
                annotation_sessions.*,
                session_conversion_bindings.conversion_report_sha256
            FROM annotation_sessions
            LEFT JOIN session_conversion_bindings
                ON annotation_sessions.session_id
                = session_conversion_bindings.session_id
            WHERE annotation_sessions.session_id = ?
            """,
            (session.session_id,),
        ).fetchone()

        if stored_row is None:
            raise ValueError(
                "Annotation session is not registered"
            )

        stored_session = deserialize_stored_session(
            stored_row
        )

        if stored_session != session:
            raise ValueError(
                "Stored session metadata mismatch"
            )

        # 4. Recuperer les revisions dans leur ordre
        # d'insertion dans SQLite.
        rows = connection.execute(
            """
            SELECT *
            FROM annotations
            WHERE session_id = ?
            ORDER BY revision_order ASC
            """,
            (session.session_id,),
        ).fetchall()

        history = []
        latest_annotations = {}
        seen_annotation_ids = set()
        observed_image_hashes = {}

        session_time = datetime.fromisoformat(
            session.created_at_utc.replace(
                "Z", "+00:00"
            )
        )

        previous_order = 0

        # 5. Valider chaque revision.
        for row in rows:

            revision_order = row["revision_order"]

            if (
                type(revision_order) is not int
                or revision_order <= previous_order
            ):
                raise ValueError(
                    "Invalid annotation revision order"
                )

            previous_order = revision_order

            annotation = deserialize_annotation(row)

            # Refuser les identifiants dupliques.
            if annotation.annotation_id in seen_annotation_ids:
                raise ValueError(
                    "Duplicate annotation identifier"
                )

            # Verifier l'appartenance a la partition.
            if annotation.candidate_id not in candidate_index:
                raise ValueError(
                    "Annotation candidate does not belong "
                    "to the session"
                )

            # Verifier la provenance de l'annotation.
            for field in (
                "annotator_id",
                "prediction_source",
                "mining_report_sha256",
            ):
                if getattr(annotation, field) != getattr(
                    session, field
                ):
                    raise ValueError(
                        f"Annotation session mismatch: {field}"
                    )

            # Verifier la chronologie de la session.
            annotation_time = datetime.fromisoformat(
                annotation.annotated_at_utc.replace(
                    "Z", "+00:00"
                )
            )

            if annotation_time < session_time:
                raise ValueError(
                    "Annotation predates session creation"
                )

            # Verifier la chaine de revisions.
            previous = latest_annotations.get(
                annotation.candidate_id
            )

            if previous is None:

                if annotation.previous_annotation_id is not None:
                    raise ValueError(
                        "Initial annotation cannot have a parent"
                    )

            else:

                if (
                    annotation.previous_annotation_id
                    != previous.annotation_id
                ):
                    raise ValueError(
                        "Annotation must extend latest revision"
                    )

                if (
                    annotation.image_sha256
                    != previous.image_sha256
                ):
                    raise ValueError(
                        "Revision provenance mismatch: image_sha256"
                    )

                previous_time = datetime.fromisoformat(
                    previous.annotated_at_utc.replace(
                        "Z", "+00:00"
                    )
                )

                if annotation_time <= previous_time:
                    raise ValueError(
                        "Revision timestamp must be newer"
                    )

            # Plusieurs candidats peuvent provenir
            # de la meme image physique.
            candidate = candidate_index[
                annotation.candidate_id
            ]

            # Comparer chaque revision a la reference
            # originale fournie par la conversion M2.
            if bound_run is not None:

                from src.false_alarms.provenance_binding import (
                    require_bound_candidate,
                )

                binding = require_bound_candidate(
                    bound_run,
                    candidate,
                )

                if (
                    annotation.image_sha256
                    != binding.image_sha256
                ):
                    raise ValueError(
                        "Historical annotation conversion "
                        "image SHA256 mismatch"
                    )

            image_path = candidate.candidate.image_path

            expected_hash = observed_image_hashes.get(
                image_path
            )

            if (
                expected_hash is not None
                and expected_hash != annotation.image_sha256
            ):
                raise ValueError(
                    "Inconsistent hash for shared image"
                )

            observed_image_hashes[image_path] = (
                annotation.image_sha256
            )

            # Ajouter uniquement une revision valide.
            seen_annotation_ids.add(
                annotation.annotation_id
            )

            history.append(annotation)

            latest_annotations[
                annotation.candidate_id
            ] = annotation

        # 6. Retourner un historique immutable.
        connection.execute("COMMIT")

        return tuple(history)

    except BaseException:
        # Ne jamais retourner un historique partiel.
        if connection.in_transaction:
            connection.execute("ROLLBACK")

        raise

    finally:
        connection.close()
