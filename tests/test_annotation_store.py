
"""
Tests unitaires du stockage des annotations humaines M4.

Vérifier la persistance SQLite, la traçabilité,
les contraintes d'intégrité et la protection des révisions.

Toutes les bases utilisées sont temporaires.
"""

import sqlite3
import unittest

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from unittest.mock import patch

from src.false_alarms.contract import (
    DatasetSplit,
    NegativeCategory,
    ReviewStatus,
)

from src.false_alarms.annotation_contract import (
    ANNOTATION_VERSION,
    HumanAnnotation,
)

from src.false_alarms.annotation_store import (
    STORE_VERSION,
    DEFAULT_STORE_PATH,
    SQLITE_TIMEOUT_SECONDS,
    SCHEMA_STATEMENTS,
    StoredAnnotationSession,
    create_stored_session,
    connect_annotation_store,
    initialize_annotation_store,
)

# Réutiliser les fixtures existantes du moteur
# d'annotation afin de conserver des candidats cohérents.
import test_annotation_session as fixtures


# =========================================================
# 1. Configuration des tests
# =========================================================

class TestAnnotationStore(unittest.TestCase):
    """Tester le stockage persistant des annotations M4."""

    def setUp(self) -> None:
        """Préparer un environnement isolé pour chaque test."""

        # Réutiliser les données de test déjà validées.
        fixtures.TestAnnotationSession.setUp(self)

        # Créer un répertoire temporaire dans le projet.
        # Les tests restent ainsi sur le disque D:.
        self.store_temp_dir = TemporaryDirectory(
            dir=Path.cwd()
        )

        # Garantir le nettoyage après chaque test.
        self.addCleanup(
            self.store_temp_dir.cleanup
        )

        self.store_root = Path(
            self.store_temp_dir.name
        )

        # Chaque test possède sa propre base SQLite.
        self.database_path = (
            self.store_root / "annotations.sqlite3"
        )

    def create_candidate(self, *args, **kwargs):
        """Réutiliser la construction des candidats de test."""

        return fixtures.TestAnnotationSession.create_candidate(
            self,
            *args,
            **kwargs,
        )

    def create_session_metadata(self, **overrides):
        """Construire des métadonnées de session valides."""

        metadata = create_stored_session(
            mining_run=self.mining_run,
            annotator_id="test-annotator",
            split=DatasetSplit.TRAIN,
        )

        # Permettre la modification ciblée des champs
        # pour les futurs tests de validation.
        return replace(metadata, **overrides)

    def open_database(self):
        """Initialiser et ouvrir une base temporaire."""

        initialize_annotation_store(
            self.database_path
        )

        connection = connect_annotation_store(
            self.database_path
        )

        # Fermer la connexion avant de supprimer
        # le répertoire temporaire sous Windows.
        self.addCleanup(connection.close)

        return connection

    # =====================================================
    # Tests préliminaires des fixtures
    # =====================================================

    def test_fixture_mining_run_available(self):
        """Vérifier la disponibilité des candidats de test."""

        self.assertGreater(
            len(self.mining_run.train_candidates),
            0,
        )

    def test_fixture_database_isolated(self):
        """Vérifier l'isolation de la base temporaire."""

        self.assertEqual(
            self.database_path.parent,
            self.store_root,
        )

        self.assertFalse(
            self.database_path.exists()
        )

    def test_fixture_session_metadata(self):
        """Vérifier la création de métadonnées valides."""

        metadata = self.create_session_metadata()

        self.assertIsInstance(
            metadata,
            StoredAnnotationSession,
        )

        self.assertEqual(
            metadata.split,
            DatasetSplit.TRAIN,
        )

        self.assertEqual(
            metadata.total_candidates,
            len(self.mining_run.train_candidates),
        )

    def test_fixture_database_connection(self):
        """Vérifier l'ouverture de la base temporaire."""

        connection = self.open_database()

        self.assertIsInstance(
            connection,
            sqlite3.Connection,
        )

        self.assertTrue(
            self.database_path.is_file()
        )

    # =====================================================
    # 2. Validation du contrat des sessions persistantes
    # =====================================================

    def test_valid_session_metadata(self):
        """Accepter des métadonnées entièrement valides."""

        metadata = self.create_session_metadata()

        self.assertEqual(
            metadata.store_version,
            STORE_VERSION,
        )

        self.assertEqual(
            metadata.annotator_id,
            "test-annotator",
        )

    def test_invalid_session_identifier(self):
        """Refuser les identifiants de session invalides."""

        invalid_values = (
            "",
            "invalid",
            "sess_123",
            "sess_" + "g" * 32,
            "sess_" + "A" * 32,
        )

        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.create_session_metadata(
                        session_id=value
                    )

    def test_invalid_annotator_identifier(self):
        """Refuser une identité d'annotateur vide."""

        for value in ("", "   "):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.create_session_metadata(
                        annotator_id=value
                    )

    def test_invalid_creation_timestamp(self):
        """Refuser les horodatages invalides ou non UTC."""

        invalid_values = (
            "",
            "invalid-date",
            "2026-12-16T12:00:00",
            "2026-12-16T12:00:00+02:00",
        )

        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.create_session_metadata(
                        created_at_utc=value
                    )

    def test_train_session_allowed(self):
        """Autoriser les métadonnées TRAIN."""

        metadata = self.create_session_metadata(
            split=DatasetSplit.TRAIN
        )

        self.assertEqual(
            metadata.split,
            DatasetSplit.TRAIN,
        )

    def test_val_session_allowed(self):
        """Autoriser les métadonnées VAL."""

        metadata = self.create_session_metadata(
            split=DatasetSplit.VAL
        )

        self.assertEqual(
            metadata.split,
            DatasetSplit.VAL,
        )

    def test_test_session_rejected(self):
        """Interdire les métadonnées TEST."""

        with self.assertRaises(ValueError):
            self.create_session_metadata(
                split=DatasetSplit.TEST
            )

    def test_invalid_session_split_type(self):
        """Refuser une partition non typée."""

        with self.assertRaises(ValueError):
            self.create_session_metadata(
                split="train"
            )

    def test_invalid_prediction_source(self):
        """Refuser les provenances inconnues."""

        for value in ("", "unknown", "M2"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.create_session_metadata(
                        prediction_source=value
                    )

    def test_synthetic_session_property(self):
        """Identifier correctement une session synthétique."""

        metadata = self.create_session_metadata(
            prediction_source="synthetic"
        )

        self.assertTrue(metadata.is_synthetic)

    def test_m2_session_property(self):
        """Distinguer une provenance M2 déclarée."""

        metadata = self.create_session_metadata(
            prediction_source="m2"
        )

        self.assertFalse(metadata.is_synthetic)

    def test_invalid_model_version(self):
        """Refuser une version de modèle vide."""

        for value in ("", "   "):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.create_session_metadata(
                        model_version=value
                    )

    def test_invalid_session_hashes(self):
        """Refuser les empreintes SHA-256 invalides."""

        fields = (
            "mining_report_sha256",
            "manifest_sha256",
            "predictions_sha256",
        )

        invalid_values = (
            "",
            "a" * 63,
            "a" * 65,
            "g" * 64,
            "A" * 64,
        )

        for field in fields:
            for value in invalid_values:
                with self.subTest(
                    field=field,
                    value=value,
                ):
                    with self.assertRaises(ValueError):
                        self.create_session_metadata(
                            **{field: value}
                        )

    def test_valid_context_ratio_boundaries(self):
        """Accepter les bornes du ratio de contexte."""

        for value in (0.0, 0.25, 1.0, 2.0):
            with self.subTest(value=value):

                metadata = self.create_session_metadata(
                    context_ratio=value
                )

                self.assertEqual(
                    metadata.context_ratio,
                    value,
                )

    def test_invalid_context_ratios(self):
        """Refuser les ratios invalides ou non finis."""

        invalid_values = (
            -0.1,
            2.1,
            float("nan"),
            float("inf"),
            True,
            "0.25",
        )

        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaises(
                    (TypeError, ValueError)
                ):
                    self.create_session_metadata(
                        context_ratio=value
                    )

    def test_invalid_total_candidates(self):
        """Refuser les nombres de candidats invalides."""

        invalid_values = (
            0,
            -1,
            True,
            1.5,
            "10",
        )

        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.create_session_metadata(
                        total_candidates=value
                    )

    def test_unsupported_store_version(self):
        """Refuser les versions de stockage incompatibles."""

        for value in (0, 2, -1, True, "1"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.create_session_metadata(
                        store_version=value
                    )

    def test_session_metadata_immutable(self):
        """Interdire la modification directe des métadonnées."""

        from dataclasses import FrozenInstanceError

        metadata = self.create_session_metadata()

        with self.assertRaises(FrozenInstanceError):
            metadata.annotator_id = "another-annotator"

    # =====================================================
    # 3. Cohérence des sessions avec les résultats du mining
    # =====================================================

    def test_session_unique_identifiers(self):
        """Générer un identifiant unique pour chaque session."""

        first = self.create_session_metadata()
        second = self.create_session_metadata()

        self.assertNotEqual(
            first.session_id,
            second.session_id,
        )

    def test_session_preserves_mining_provenance(self):
        """Conserver les informations de provenance."""

        metadata = self.create_session_metadata()

        for field in (
            "prediction_source",
            "model_version",
            "mining_report_sha256",
            "manifest_sha256",
            "predictions_sha256",
        ):
            with self.subTest(field=field):
                self.assertEqual(
                    getattr(metadata, field),
                    getattr(self.mining_run, field),
                )

    def test_invalid_mining_run_type(self):
        """Refuser un résultat de mining non conforme."""

        with self.assertRaises(TypeError):
            create_stored_session(
                mining_run=None,
                annotator_id="test-annotator",
            )

    def test_empty_training_partition(self):
        """Refuser une session TRAIN sans candidat."""

        mining_run = replace(
            self.mining_run,
            train_candidates=(),
        )

        with self.assertRaises(ValueError):
            create_stored_session(
                mining_run=mining_run,
                annotator_id="test-annotator",
                split=DatasetSplit.TRAIN,
            )

    def test_empty_validation_partition(self):
        """Refuser une session VAL sans candidat."""

        mining_run = replace(
            self.mining_run,
            val_candidates=(),
        )

        with self.assertRaises(ValueError):
            create_stored_session(
                mining_run=mining_run,
                annotator_id="test-annotator",
                split=DatasetSplit.VAL,
            )

    def test_duplicate_candidates_rejected(self):
        """Refuser les identifiants de candidats dupliqués."""

        candidate = self.mining_run.train_candidates[0]

        mining_run = replace(
            self.mining_run,
            train_candidates=(candidate, candidate),
        )

        with self.assertRaises(ValueError):
            create_stored_session(
                mining_run=mining_run,
                annotator_id="test-annotator",
            )

    def test_candidate_source_mismatch(self):
        """Refuser une provenance incohérente."""

        candidate = self.mining_run.train_candidates[0]

        # Sélectionner une provenance différente.
        other_source = (
            "synthetic"
            if candidate.prediction_source == "m2"
            else "m2"
        )

        invalid_candidate = replace(
            candidate,
            prediction_source=other_source,
        )

        mining_run = replace(
            self.mining_run,
            train_candidates=(invalid_candidate,),
        )

        with self.assertRaises(ValueError):
            create_stored_session(
                mining_run=mining_run,
                annotator_id="test-annotator",
            )

    def test_candidate_hash_mismatches(self):
        """Refuser les empreintes de provenance incohérentes."""

        candidate = self.mining_run.train_candidates[0]

        for field in (
            "mining_report_sha256",
            "manifest_sha256",
            "predictions_sha256",
        ):
            with self.subTest(field=field):

                # Construire une empreinte valide mais différente.
                original = getattr(candidate, field)

                different_hash = (
                    "b" * 64
                    if original == "a" * 64
                    else "a" * 64
                )

                invalid_candidate = replace(
                    candidate,
                    **{field: different_hash},
                )

                mining_run = replace(
                    self.mining_run,
                    train_candidates=(invalid_candidate,),
                )

                with self.assertRaises(ValueError):
                    create_stored_session(
                        mining_run=mining_run,
                        annotator_id="test-annotator",
                    )

    def test_model_version_mismatch(self):
        """Refuser une version de modèle incohérente."""

        mining_run = replace(
            self.mining_run,
            model_version=(
                self.mining_run.model_version
                + "-different"
            ),
        )

        with self.assertRaises(ValueError):
            create_stored_session(
                mining_run=mining_run,
                annotator_id="test-annotator",
            )

    def test_invalid_candidate_identifier(self):
        """Refuser un identifiant candidat falsifié."""

        candidate = self.mining_run.train_candidates[0]

        # Modifier l'identifiant sans modifier le candidat.
        original_id = candidate.candidate_id

        different_id = (
            "m4_" + "b" * 64
            if original_id == "m4_" + "a" * 64
            else "m4_" + "a" * 64
        )

        invalid_candidate = replace(
            candidate,
            candidate_id=different_id,
        )

        mining_run = replace(
            self.mining_run,
            train_candidates=(invalid_candidate,),
        )

        with self.assertRaises(ValueError):
            create_stored_session(
                mining_run=mining_run,
                annotator_id="test-annotator",
            )

    def test_test_partition_forbidden_at_creation(self):
        """Interdire la création d'une session TEST."""

        with self.assertRaises(ValueError):
            create_stored_session(
                mining_run=self.mining_run,
                annotator_id="test-annotator",
                split=DatasetSplit.TEST,
            )

    # =====================================================
    # 4. Configuration et sécurité des connexions SQLite
    # =====================================================

    def test_connection_foreign_keys_enabled(self):
        """Vérifier l'activation des clés étrangères."""

        connection = self.open_database()

        result = connection.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0]

        self.assertEqual(result, 1)

    def test_connection_recursive_triggers_enabled(self):
        """Vérifier l'activation des triggers récursifs."""

        connection = self.open_database()

        result = connection.execute(
            "PRAGMA recursive_triggers"
        ).fetchone()[0]

        self.assertEqual(result, 1)

    def test_connection_synchronous_full(self):
        """Vérifier le niveau de synchronisation FULL."""

        connection = self.open_database()

        result = connection.execute(
            "PRAGMA synchronous"
        ).fetchone()[0]

        # SQLite représente FULL par la valeur 2.
        self.assertEqual(result, 2)

    def test_connection_writable_schema_disabled(self):
        """Interdire la modification directe du schéma."""

        connection = self.open_database()

        result = connection.execute(
            "PRAGMA writable_schema"
        ).fetchone()[0]

        self.assertEqual(result, 0)

    def test_connection_row_factory(self):
        """Vérifier l'accès aux colonnes par leur nom."""

        connection = self.open_database()

        row = connection.execute(
            "SELECT 1 AS test_value"
        ).fetchone()

        self.assertIsInstance(row, sqlite3.Row)

        self.assertEqual(
            row["test_value"],
            1,
        )

    def test_connection_busy_timeout(self):
        """Vérifier le délai d'attente en cas de verrouillage."""

        connection = self.open_database()

        timeout = connection.execute(
            "PRAGMA busy_timeout"
        ).fetchone()[0]

        # SQLite exprime ce délai en millisecondes.
        self.assertEqual(
            timeout,
            int(SQLITE_TIMEOUT_SECONDS * 1000),
        )

    def test_connection_explicit_transaction_mode(self):
        """Vérifier la gestion explicite des transactions."""

        connection = self.open_database()

        self.assertIsNone(
            connection.isolation_level
        )

        self.assertFalse(
            connection.in_transaction
        )

    def test_connection_settings_after_reopening(self):
        """Conserver les protections à chaque connexion."""

        initialize_annotation_store(
            self.database_path
        )

        # Ouvrir successivement deux connexions indépendantes.
        for _ in range(2):

            connection = connect_annotation_store(
                self.database_path
            )

            try:
                for pragma in (
                    "foreign_keys",
                    "recursive_triggers",
                ):
                    with self.subTest(pragma=pragma):

                        result = connection.execute(
                            f"PRAGMA {pragma}"
                        ).fetchone()[0]

                        self.assertEqual(result, 1)

            finally:
                connection.close()

    def test_invalid_database_extension(self):
        """Refuser les extensions non autorisées."""

        invalid_path = self.store_root / "annotations.txt"

        with self.assertRaises(ValueError):
            connect_annotation_store(invalid_path)

        self.assertFalse(invalid_path.exists())

    def test_supported_database_extensions(self):
        """Accepter les extensions SQLite autorisées."""

        for extension in (
            ".sqlite3",
            ".sqlite",
            ".db",
        ):
            with self.subTest(extension=extension):

                path = (
                    self.store_root
                    / f"database{extension}"
                )

                connection = connect_annotation_store(
                    path
                )

                try:
                    self.assertTrue(path.is_file())

                finally:
                    connection.close()

    def test_invalid_database_path_type(self):
        """Refuser un chemin de base non conforme."""

        for value in (None, 123, True):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    connect_annotation_store(value)

    def test_empty_database_path(self):
        """Refuser les chemins vides."""

        for value in ("", "   "):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    connect_annotation_store(value)

    def test_database_path_is_directory(self):
        """Refuser un répertoire à la place d'une base."""

        directory = self.store_root / "invalid.sqlite3"

        directory.mkdir()

        with self.assertRaises(
            (ValueError, IsADirectoryError)
        ):
            connect_annotation_store(directory)

    def test_connection_creates_parent_directories(self):
        """Créer les répertoires parents nécessaires."""

        path = (
            self.store_root
            / "nested"
            / "storage"
            / "annotations.sqlite3"
        )

        connection = connect_annotation_store(path)

        try:
            self.assertTrue(path.parent.is_dir())
            self.assertTrue(path.is_file())

        finally:
            connection.close()

    # =====================================================
    # 5. Initialisation et validation du schéma SQLite
    # =====================================================

    def test_initialize_returns_database_path(self):
        """Retourner le chemin absolu de la base créée."""

        result = initialize_annotation_store(
            self.database_path
        )

        self.assertEqual(
            result,
            self.database_path.resolve(),
        )

        self.assertTrue(result.is_file())

    def test_database_schema_version(self):
        """Vérifier la version du schéma SQLite."""

        connection = self.open_database()

        version = connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

        from src.false_alarms.annotation_store import (
            DATABASE_SCHEMA_VERSION,
        )

        # Distinguer le schema physique du contrat historique.
        self.assertEqual(DATABASE_SCHEMA_VERSION, 2)
        self.assertEqual(STORE_VERSION, 1)
        self.assertEqual(version, DATABASE_SCHEMA_VERSION)

    def test_required_schema_tables(self):
        """Vérifier la présence des deux tables attendues."""

        connection = self.open_database()

        rows = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
              AND name NOT GLOB 'sqlite_*'
            """
        ).fetchall()

        actual_tables = {
            row["name"] for row in rows
        }

        self.assertEqual(
            actual_tables,
            {
                "annotation_sessions",
                "annotations",
                "session_conversion_bindings",
            },
        )

    def test_required_schema_indexes(self):
        """Vérifier les index explicites du stockage."""

        connection = self.open_database()

        rows = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'index'
              AND name NOT GLOB 'sqlite_*'
            """
        ).fetchall()

        actual_indexes = {
            row["name"] for row in rows
        }

        self.assertEqual(
            actual_indexes,
            {
                "idx_annotations_initial_revision",
                "idx_annotations_session_history",
                "idx_annotations_candidate_history",
                "idx_sessions_provenance",
            },
        )

    def test_required_schema_triggers(self):
        """Vérifier les triggers de protection."""

        connection = self.open_database()

        rows = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'trigger'
            """
        ).fetchall()

        actual_triggers = {
            row["name"] for row in rows
        }

        self.assertEqual(
            actual_triggers,
            {
                "prevent_annotation_update",
                "prevent_annotation_delete",
                "prevent_session_update",
                "prevent_session_delete",
                "prevent_conversion_binding_update",
                "prevent_conversion_binding_delete",
                "prevent_synthetic_conversion_binding",
                "prevent_retroactive_conversion_binding",
            },
        )

    def test_schema_initialization_idempotent(self):
        """Autoriser plusieurs initialisations successives."""

        first_path = initialize_annotation_store(
            self.database_path
        )

        second_path = initialize_annotation_store(
            self.database_path
        )

        self.assertEqual(first_path, second_path)

        connection = self.open_database()

        count = connection.execute(
            """
            SELECT COUNT(*)
            FROM sqlite_master
            WHERE name NOT GLOB 'sqlite_*'
            """
        ).fetchone()[0]

        # 3 tables + 4 index + 8 triggers.
        self.assertEqual(count, 15)

        # Verifier que la version reste stable.
        version = connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

        self.assertEqual(version, 2)

    def test_initial_database_is_empty(self):
        """Ne créer aucune annotation automatiquement."""

        connection = self.open_database()

        sessions = connection.execute(
            "SELECT COUNT(*) FROM annotation_sessions"
        ).fetchone()[0]

        annotations = connection.execute(
            "SELECT COUNT(*) FROM annotations"
        ).fetchone()[0]

        self.assertEqual(sessions, 0)
        self.assertEqual(annotations, 0)

    def test_unsupported_database_version(self):
        """Refuser une version SQLite incompatible."""

        connection = self.open_database()

        connection.execute(
            "PRAGMA user_version = 999"
        )

        with self.assertRaises(
            (ValueError, RuntimeError)
        ):
            initialize_annotation_store(
                self.database_path
            )

        # Vérifier qu'aucune migration implicite
        # n'a modifié la version incompatible.
        version = connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

        self.assertEqual(version, 999)

    def test_unversioned_nonempty_database_rejected(self):
        """Refuser une base inconnue contenant des objets."""

        connection = connect_annotation_store(
            self.database_path
        )

        self.addCleanup(connection.close)

        # Simuler une base étrangère au projet.
        connection.execute(
            """
            CREATE TABLE unrelated_data (
                id INTEGER PRIMARY KEY
            )
            """
        )

        with self.assertRaises(
            (ValueError, RuntimeError)
        ):
            initialize_annotation_store(
                self.database_path
            )

        # Vérifier la conservation de la table étrangère.
        row = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE name = 'unrelated_data'
            """
        ).fetchone()

        self.assertIsNotNone(row)

        version = connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

        self.assertEqual(version, 0)

    def test_missing_schema_object_rejected(self):
        """Refuser un schéma incomplet."""

        connection = self.open_database()

        # Simuler une modification externe du schéma.
        connection.execute(
            "DROP TRIGGER prevent_annotation_update"
        )

        with self.assertRaises(
            (ValueError, RuntimeError)
        ):
            initialize_annotation_store(
                self.database_path
            )

    def test_unexpected_schema_object_rejected(self):
        """Refuser les objets SQL inattendus."""

        connection = self.open_database()

        connection.execute(
            """
            CREATE TABLE unexpected_table (
                id INTEGER PRIMARY KEY
            )
            """
        )

        with self.assertRaises(
            (ValueError, RuntimeError)
        ):
            initialize_annotation_store(
                self.database_path
            )

    def test_database_integrity_check(self):
        """Vérifier l'intégrité physique de la base."""

        connection = self.open_database()

        results = connection.execute(
            "PRAGMA integrity_check"
        ).fetchall()

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0], "ok")

    def test_database_foreign_key_check(self):
        """Vérifier l'absence de violations référentielles."""

        connection = self.open_database()

        violations = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        self.assertEqual(violations, [])

    # =====================================================
    # 5.1. Validation renforcee des definitions SQL
    # =====================================================

    def test_modified_update_trigger_rejected(self):
        """Detecter un trigger UPDATE devenu inefficace."""

        connection = self.open_database()

        # Supprimer le trigger original.
        connection.execute(
            "DROP TRIGGER prevent_annotation_update"
        )

        # Recreer un trigger sans protection.
        connection.execute(
            """
            CREATE TRIGGER prevent_annotation_update
            BEFORE UPDATE ON annotations
            BEGIN
                SELECT 1;
            END
            """
        )

        # Verifier le rejet du schema modifie.
        with self.assertRaisesRegex(
            RuntimeError,
            "schema definitions mismatch",
        ):
            initialize_annotation_store(
                self.database_path
            )

    def test_modified_delete_trigger_rejected(self):
        """Detecter un trigger DELETE devenu inefficace."""

        connection = self.open_database()

        # Neutraliser la protection contre la suppression.
        connection.execute(
            "DROP TRIGGER prevent_annotation_delete"
        )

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
        """Detecter la suppression d'une contrainte UNIQUE."""

        connection = self.open_database()

        # Remplacer l'index unique par un index simple.
        connection.execute(
            "DROP INDEX idx_annotations_initial_revision"
        )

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
        """Detecter une modification de structure."""

        connection = self.open_database()

        # Ajouter une colonne non autorisee.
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
        """Detecter un objet applicatif inattendu."""

        connection = self.open_database()

        # Verifier la precision du filtre sqlite_*.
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

    # =====================================================
    # 6. Contraintes SQL et protection de l'historique
    # =====================================================

    def insert_sql_session(
        self,
        connection,
        **overrides,
    ):
        """Inserer une session directement dans SQLite."""

        # Generer des metadonnees valides.
        metadata = self.create_session_metadata()

        # Convertir les metadonnees au format SQLite.
        values = {
            "session_id": metadata.session_id,
            "annotator_id": metadata.annotator_id,
            "created_at_utc": metadata.created_at_utc,
            "split": metadata.split.value,
            "prediction_source": metadata.prediction_source,
            "model_version": metadata.model_version,
            "mining_report_sha256": metadata.mining_report_sha256,
            "manifest_sha256": metadata.manifest_sha256,
            "predictions_sha256": metadata.predictions_sha256,
            "context_ratio": metadata.context_ratio,
            "total_candidates": metadata.total_candidates,
            "store_version": metadata.store_version,
        }

        # Permettre l'injection de valeurs invalides
        # uniquement dans le cadre des tests.
        values.update(overrides)

        # Utiliser une requete SQL parametree.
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
            VALUES (
                :session_id,
                :annotator_id,
                :created_at_utc,
                :split,
                :prediction_source,
                :model_version,
                :mining_report_sha256,
                :manifest_sha256,
                :predictions_sha256,
                :context_ratio,
                :total_candidates,
                :store_version
            )
            """,
            values,
        )

        # Retourner les valeurs pour les tests suivants.
        return values

    def insert_sql_annotation(
        self,
        connection,
        session_values,
        **overrides,
    ):
        """Inserer une annotation directement dans SQLite."""

        # Recuperer un candidat de la fixture TRAIN.
        candidate = self.mining_run.train_candidates[0]

        # Construire une annotation SQL de reference.
        values = {
            "annotation_id": f"ann_{uuid4().hex}",
            "session_id": session_values["session_id"],
            "candidate_id": candidate.candidate_id,
            "annotator_id": session_values["annotator_id"],
            "annotated_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "category": NegativeCategory.CLOUD.value,
            "review_status": ReviewStatus.VERIFIED.value,
            "notes": "Visible cloud formation.",
            "prediction_source": session_values[
                "prediction_source"
            ],
            "image_sha256": "a" * 64,
            "mining_report_sha256": session_values[
                "mining_report_sha256"
            ],
            "previous_annotation_id": None,
            "annotation_version": ANNOTATION_VERSION,
        }

        # Injecter les valeurs propres au scenario teste.
        values.update(overrides)

        # Laisser SQLite appliquer ses propres contraintes.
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
            VALUES (
                :annotation_id,
                :session_id,
                :candidate_id,
                :annotator_id,
                :annotated_at_utc,
                :category,
                :review_status,
                :notes,
                :prediction_source,
                :image_sha256,
                :mining_report_sha256,
                :previous_annotation_id,
                :annotation_version
            )
            """,
            values,
        )

        return values

    # =====================================================
    # 6.1. Validation SQL des sessions
    # =====================================================

    def test_sql_valid_session_insertion(self):
        """Accepter une session SQL valide."""

        connection = self.open_database()

        # Inserer une session valide.
        values = self.insert_sql_session(connection)

        # Recuperer la session enregistree.
        row = connection.execute(
            """
            SELECT *
            FROM annotation_sessions
            WHERE session_id = ?
            """,
            (values["session_id"],),
        ).fetchone()

        # Verifier la conservation de toutes les valeurs.
        self.assertIsNotNone(row)
        self.assertEqual(dict(row), values)

    def test_sql_invalid_session_split(self):
        """Refuser les partitions SQL non autorisees."""

        connection = self.open_database()

        # TEST et les partitions inconnues sont interdits.
        for split in ("test", "unknown", "", None):
            with self.subTest(split=split):
                with self.assertRaises(sqlite3.IntegrityError):
                    self.insert_sql_session(
                        connection,
                        split=split,
                    )

    def test_sql_invalid_session_source(self):
        """Refuser les sources de prediction invalides."""

        connection = self.open_database()

        for source in ("unknown", "manual", "", None):
            with self.subTest(source=source):
                with self.assertRaises(sqlite3.IntegrityError):
                    self.insert_sql_session(
                        connection,
                        prediction_source=source,
                    )

    def test_sql_invalid_session_hash_lengths(self):
        """Refuser les longueurs SHA-256 incorrectes."""

        connection = self.open_database()

        # Tester les trois empreintes de provenance.
        fields = (
            "mining_report_sha256",
            "manifest_sha256",
            "predictions_sha256",
        )

        for field in fields:
            for value in ("", "a" * 63, "a" * 65, None):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(sqlite3.IntegrityError):
                        self.insert_sql_session(
                            connection,
                            **{field: value},
                        )

    def test_sql_invalid_session_context_ratio(self):
        """Refuser les ratios hors limites."""

        connection = self.open_database()

        for ratio in (-0.01, 2.01, float("inf"), None):
            with self.subTest(ratio=ratio):
                with self.assertRaises(sqlite3.IntegrityError):
                    self.insert_sql_session(
                        connection,
                        context_ratio=ratio,
                    )

    def test_sql_invalid_session_candidate_count(self):
        """Refuser les nombres de candidats non positifs."""

        connection = self.open_database()

        for count in (0, -1, -100, None):
            with self.subTest(count=count):
                with self.assertRaises(sqlite3.IntegrityError):
                    self.insert_sql_session(
                        connection,
                        total_candidates=count,
                    )

    def test_sql_invalid_session_store_version(self):
        """Refuser les versions SQL incompatibles."""

        connection = self.open_database()

        for version in (0, 2, 999, None):
            with self.subTest(version=version):
                with self.assertRaises(sqlite3.IntegrityError):
                    self.insert_sql_session(
                        connection,
                        store_version=version,
                    )

    def test_sql_duplicate_session_identifier(self):
        """Refuser deux sessions avec le meme identifiant."""

        connection = self.open_database()

        # Inserer une premiere session.
        values = self.insert_sql_session(connection)

        # Tenter de reutiliser son identifiant.
        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_sql_session(
                connection,
                session_id=values["session_id"],
            )

        # Verifier que la session originale est intacte.
        rows = connection.execute(
            "SELECT * FROM annotation_sessions"
        ).fetchall()

        self.assertEqual(len(rows), 1)
        self.assertEqual(dict(rows[0]), values)

    # =====================================================
    # 6.2. Validation SQL des annotations
    # =====================================================

    def test_sql_valid_annotation_insertion(self):
        """Accepter une annotation valide."""

        connection = self.open_database()

        # Creer une session puis une annotation valide.
        session = self.insert_sql_session(connection)

        values = self.insert_sql_annotation(
            connection,
            session,
        )

        # Recuperer l'annotation enregistree.
        row = connection.execute(
            """
            SELECT *
            FROM annotations
            WHERE annotation_id = ?
            """,
            (values["annotation_id"],),
        ).fetchone()

        self.assertIsNotNone(row)

        # Verifier l'ordre automatique de revision.
        stored_values = dict(row)
        revision_order = stored_values.pop(
            "revision_order"
        )

        self.assertGreater(revision_order, 0)

        # Verifier la conservation des donnees.
        self.assertEqual(stored_values, values)

    def test_sql_valid_annotation_categories(self):
        """Accepter toutes les categories autorisees."""

        connection = self.open_database()

        for category in NegativeCategory:
            with self.subTest(category=category):

                # Utiliser une session distincte pour
                # eviter les doublons de revision initiale.
                session = self.insert_sql_session(
                    connection
                )

                # Respecter la coherence categorie/statut.
                status = (
                    ReviewStatus.AMBIGUOUS
                    if category == NegativeCategory.UNKNOWN
                    else ReviewStatus.VERIFIED
                )

                self.insert_sql_annotation(
                    connection,
                    session,
                    category=category.value,
                    review_status=status.value,
                )

        count = connection.execute(
            "SELECT COUNT(*) FROM annotations"
        ).fetchone()[0]

        self.assertEqual(count, len(NegativeCategory))

    def test_sql_invalid_annotation_category(self):
        """Refuser les categories non autorisees."""

        connection = self.open_database()
        session = self.insert_sql_session(connection)

        for category in ("fire", "invalid", "", None):
            with self.subTest(category=category):
                with self.assertRaises(
                    sqlite3.IntegrityError
                ):
                    self.insert_sql_annotation(
                        connection,
                        session,
                        category=category,
                    )

    def test_sql_invalid_annotation_status(self):
        """Refuser les statuts non autorises."""

        connection = self.open_database()
        session = self.insert_sql_session(connection)

        # PENDING ne constitue pas une decision humaine.
        for status in ("pending", "invalid", "", None):
            with self.subTest(status=status):
                with self.assertRaises(
                    sqlite3.IntegrityError
                ):
                    self.insert_sql_annotation(
                        connection,
                        session,
                        review_status=status,
                    )

    def test_sql_invalid_category_status_combination(self):
        """Refuser les decisions incoherentes."""

        connection = self.open_database()
        session = self.insert_sql_session(connection)

        # UNKNOWN ne peut pas etre VERIFIED.
        # Une categorie connue ne peut pas etre AMBIGUOUS.
        invalid_pairs = (
            ("unknown", "verified"),
            ("cloud", "ambiguous"),
            ("smoke", "ambiguous"),
            ("fog", "ambiguous"),
        )

        for category, status in invalid_pairs:
            with self.subTest(
                category=category,
                status=status,
            ):
                with self.assertRaises(
                    sqlite3.IntegrityError
                ):
                    self.insert_sql_annotation(
                        connection,
                        session,
                        category=category,
                        review_status=status,
                    )

    def test_sql_invalid_annotation_notes(self):
        """Refuser les notes vides ou absentes."""

        connection = self.open_database()
        session = self.insert_sql_session(connection)

        for notes in ("", " ", "    ", None):
            with self.subTest(notes=notes):
                with self.assertRaises(
                    sqlite3.IntegrityError
                ):
                    self.insert_sql_annotation(
                        connection,
                        session,
                        notes=notes,
                    )

    def test_sql_invalid_annotation_source(self):
        """Refuser les sources non autorisees."""

        connection = self.open_database()
        session = self.insert_sql_session(connection)

        for source in ("manual", "invalid", "", None):
            with self.subTest(source=source):
                with self.assertRaises(
                    sqlite3.IntegrityError
                ):
                    self.insert_sql_annotation(
                        connection,
                        session,
                        prediction_source=source,
                    )

    def test_sql_invalid_annotation_hash_lengths(self):
        """Refuser les longueurs SHA-256 incorrectes."""

        connection = self.open_database()
        session = self.insert_sql_session(connection)

        fields = (
            "image_sha256",
            "mining_report_sha256",
        )

        for field in fields:
            for value in ("", "a" * 63, "a" * 65, None):
                with self.subTest(
                    field=field,
                    value=value,
                ):
                    with self.assertRaises(
                        sqlite3.IntegrityError
                    ):
                        self.insert_sql_annotation(
                            connection,
                            session,
                            **{field: value},
                        )

    def test_sql_invalid_annotation_version(self):
        """Refuser les versions incompatibles."""

        connection = self.open_database()
        session = self.insert_sql_session(connection)

        for version in ("0.0", "2.0", "", None):
            with self.subTest(version=version):
                with self.assertRaises(
                    sqlite3.IntegrityError
                ):
                    self.insert_sql_annotation(
                        connection,
                        session,
                        annotation_version=version,
                    )

    def test_sql_annotation_without_session_rejected(self):
        """Refuser une annotation sans session existante."""

        connection = self.open_database()
        session = self.insert_sql_session(connection)

        # Utiliser un identifiant de session inexistant.
        unknown_session_id = f"sess_{uuid4().hex}"

        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_sql_annotation(
                connection,
                session,
                session_id=unknown_session_id,
            )

        # Verifier qu'aucune annotation n'a ete inseree.
        count = connection.execute(
            "SELECT COUNT(*) FROM annotations"
        ).fetchone()[0]

        self.assertEqual(count, 0)

    # =====================================================
    # 6.3. Protection de la chaine des revisions
    # =====================================================

    def test_sql_valid_revision_chain(self):
        """Accepter une chaine lineaire de revisions."""

        connection = self.open_database()
        session = self.insert_sql_session(connection)

        # Creer une premiere decision ambigue.
        first = self.insert_sql_annotation(
            connection,
            session,
            category="unknown",
            review_status="ambiguous",
        )

        # Corriger la premiere decision.
        second = self.insert_sql_annotation(
            connection,
            session,
            category="cloud",
            review_status="verified",
            previous_annotation_id=first["annotation_id"],
        )

        # Ajouter une nouvelle correction.
        third = self.insert_sql_annotation(
            connection,
            session,
            category="fog",
            review_status="verified",
            previous_annotation_id=second["annotation_id"],
        )

        # Recuperer l'historique dans son ordre d'insertion.
        rows = connection.execute(
            """
            SELECT *
            FROM annotations
            WHERE session_id = ?
            ORDER BY revision_order
            """,
            (session["session_id"],),
        ).fetchall()

        self.assertEqual(len(rows), 3)

        # Verifier les identifiants et les liens.
        for row, expected in zip(
            rows,
            (first, second, third),
        ):
            stored = dict(row)
            stored.pop("revision_order")

            self.assertEqual(stored, expected)

        # Verifier l'ordre croissant des revisions.
        self.assertLess(
            rows[0]["revision_order"],
            rows[1]["revision_order"],
        )

        self.assertLess(
            rows[1]["revision_order"],
            rows[2]["revision_order"],
        )

    def test_sql_duplicate_annotation_identifier(self):
        """Refuser un identifiant d'annotation duplique."""

        connection = self.open_database()

        session = self.insert_sql_session(connection)
        first = self.insert_sql_annotation(
            connection,
            session,
        )

        # Utiliser une autre session pour isoler
        # la contrainte UNIQUE sur annotation_id.
        other_session = self.insert_sql_session(
            connection
        )

        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_sql_annotation(
                connection,
                other_session,
                annotation_id=first["annotation_id"],
            )

    def test_sql_duplicate_initial_revision(self):
        """Refuser deux revisions initiales identiques."""

        connection = self.open_database()
        session = self.insert_sql_session(connection)

        self.insert_sql_annotation(connection, session)

        # Une seconde revision sans parent est interdite.
        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_sql_annotation(
                connection,
                session,
            )

        count = connection.execute(
            "SELECT COUNT(*) FROM annotations"
        ).fetchone()[0]

        self.assertEqual(count, 1)

    def test_sql_missing_revision_parent(self):
        """Refuser une revision dont le parent est absent."""

        connection = self.open_database()
        session = self.insert_sql_session(connection)

        unknown_parent = f"ann_{uuid4().hex}"

        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_sql_annotation(
                connection,
                session,
                previous_annotation_id=unknown_parent,
            )

    def test_sql_self_referencing_revision(self):
        """Interdire une annotation qui se reference."""

        connection = self.open_database()
        session = self.insert_sql_session(connection)

        annotation_id = f"ann_{uuid4().hex}"

        # Une annotation ne peut pas etre son propre parent.
        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_sql_annotation(
                connection,
                session,
                annotation_id=annotation_id,
                previous_annotation_id=annotation_id,
            )

    def test_sql_cross_session_revision(self):
        """Refuser une revision liee a une autre session."""

        connection = self.open_database()

        first_session = self.insert_sql_session(
            connection
        )

        second_session = self.insert_sql_session(
            connection
        )

        first = self.insert_sql_annotation(
            connection,
            first_session,
        )

        # Le parent appartient a une autre session.
        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_sql_annotation(
                connection,
                second_session,
                previous_annotation_id=first[
                    "annotation_id"
                ],
            )

    def test_sql_cross_candidate_revision(self):
        """Refuser une revision liee a un autre candidat."""

        connection = self.open_database()
        session = self.insert_sql_session(connection)

        first = self.insert_sql_annotation(
            connection,
            session,
        )

        # Construire un identifiant distinct pour tester
        # uniquement la cle etrangere composite.
        other_candidate_id = "m4_" + "b" * 64

        if other_candidate_id == first["candidate_id"]:
            other_candidate_id = "m4_" + "c" * 64

        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_sql_annotation(
                connection,
                session,
                candidate_id=other_candidate_id,
                previous_annotation_id=first[
                    "annotation_id"
                ],
            )

    def test_sql_revision_branch_rejected(self):
        """Interdire plusieurs successeurs pour un parent."""

        connection = self.open_database()
        session = self.insert_sql_session(connection)

        first = self.insert_sql_annotation(
            connection,
            session,
        )

        # Ajouter un premier successeur valide.
        self.insert_sql_annotation(
            connection,
            session,
            category="fog",
            previous_annotation_id=first[
                "annotation_id"
            ],
        )

        # Tenter de creer une branche concurrente.
        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_sql_annotation(
                connection,
                session,
                category="dust",
                previous_annotation_id=first[
                    "annotation_id"
                ],
            )

        # La tentative ne doit pas modifier l'historique.
        count = connection.execute(
            "SELECT COUNT(*) FROM annotations"
        ).fetchone()[0]

        self.assertEqual(count, 2)

    # =====================================================
    # 6.4. Protection contre UPDATE, DELETE et REPLACE
    # =====================================================

    def test_sql_annotation_update_forbidden(self):
        """Interdire la modification directe d'une annotation."""

        connection = self.open_database()
        session = self.insert_sql_session(connection)

        annotation = self.insert_sql_annotation(
            connection,
            session,
        )

        # Tenter de modifier une decision existante.
        with self.assertRaisesRegex(
            sqlite3.IntegrityError,
            "Annotation history is immutable",
        ):
            connection.execute(
                """
                UPDATE annotations
                SET category = ?
                WHERE annotation_id = ?
                """,
                ("fog", annotation["annotation_id"]),
            )

        # Verifier que les donnees originales sont intactes.
        row = connection.execute(
            """
            SELECT *
            FROM annotations
            WHERE annotation_id = ?
            """,
            (annotation["annotation_id"],),
        ).fetchone()

        stored = dict(row)
        stored.pop("revision_order")

        self.assertEqual(stored, annotation)

    def test_sql_annotation_delete_forbidden(self):
        """Interdire la suppression d'une annotation."""

        connection = self.open_database()
        session = self.insert_sql_session(connection)

        annotation = self.insert_sql_annotation(
            connection,
            session,
        )

        # Tenter de supprimer une decision humaine.
        with self.assertRaisesRegex(
            sqlite3.IntegrityError,
            "Annotation deletion is forbidden",
        ):
            connection.execute(
                """
                DELETE FROM annotations
                WHERE annotation_id = ?
                """,
                (annotation["annotation_id"],),
            )

        # Verifier que l'annotation existe toujours.
        row = connection.execute(
            """
            SELECT *
            FROM annotations
            WHERE annotation_id = ?
            """,
            (annotation["annotation_id"],),
        ).fetchone()

        self.assertIsNotNone(row)

        stored = dict(row)
        stored.pop("revision_order")

        self.assertEqual(stored, annotation)

    def test_sql_session_update_forbidden(self):
        """Interdire la modification des metadonnees."""

        connection = self.open_database()
        session = self.insert_sql_session(connection)

        # Tenter de modifier la partition de la session.
        with self.assertRaisesRegex(
            sqlite3.IntegrityError,
            "Session metadata is immutable",
        ):
            connection.execute(
                """
                UPDATE annotation_sessions
                SET split = ?
                WHERE session_id = ?
                """,
                ("val", session["session_id"]),
            )

        # Verifier que la session originale est intacte.
        row = connection.execute(
            """
            SELECT *
            FROM annotation_sessions
            WHERE session_id = ?
            """,
            (session["session_id"],),
        ).fetchone()

        self.assertEqual(dict(row), session)

    def test_sql_session_delete_forbidden(self):
        """Interdire la suppression d'une session."""

        connection = self.open_database()
        session = self.insert_sql_session(connection)

        # Tester le trigger sans annotation dependante.
        # Ainsi, la protection ne repose pas sur la FK.
        with self.assertRaisesRegex(
            sqlite3.IntegrityError,
            "Session deletion is forbidden",
        ):
            connection.execute(
                """
                DELETE FROM annotation_sessions
                WHERE session_id = ?
                """,
                (session["session_id"],),
            )

        row = connection.execute(
            """
            SELECT *
            FROM annotation_sessions
            WHERE session_id = ?
            """,
            (session["session_id"],),
        ).fetchone()

        self.assertIsNotNone(row)
        self.assertEqual(dict(row), session)

    def test_sql_annotation_replace_forbidden(self):
        """Interdire le remplacement d'une annotation."""

        connection = self.open_database()
        session = self.insert_sql_session(connection)

        annotation = self.insert_sql_annotation(
            connection,
            session,
        )

        # Conserver la revision originale.
        original = dict(
            connection.execute(
                """
                SELECT *
                FROM annotations
                WHERE annotation_id = ?
                """,
                (annotation["annotation_id"],),
            ).fetchone()
        )

        # Preparer une version modifiee.
        replacement = dict(annotation)
        replacement["category"] = "fog"
        replacement["notes"] = "Replacement attempt."

        # REPLACE peut effectuer une suppression implicite.
        # Le trigger DELETE doit bloquer cette operation.
        with self.assertRaisesRegex(
            sqlite3.IntegrityError,
            "Annotation deletion is forbidden",
        ):
            connection.execute(
                """
                INSERT OR REPLACE INTO annotations (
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
                VALUES (
                    :annotation_id,
                    :session_id,
                    :candidate_id,
                    :annotator_id,
                    :annotated_at_utc,
                    :category,
                    :review_status,
                    :notes,
                    :prediction_source,
                    :image_sha256,
                    :mining_report_sha256,
                    :previous_annotation_id,
                    :annotation_version
                )
                """,
                replacement,
            )

        # Verifier toutes les donnees, y compris
        # l'ordre original de revision.
        rows = connection.execute(
            "SELECT * FROM annotations"
        ).fetchall()

        self.assertEqual(len(rows), 1)
        self.assertEqual(dict(rows[0]), original)

    def test_sql_session_replace_forbidden(self):
        """Interdire le remplacement d'une session."""

        connection = self.open_database()
        session = self.insert_sql_session(connection)

        # Preparer des metadonnees modifiees.
        replacement = dict(session)
        replacement["split"] = "val"

        # Verifier que REPLACE ne contourne pas
        # le trigger de protection des sessions.
        with self.assertRaisesRegex(
            sqlite3.IntegrityError,
            "Session deletion is forbidden",
        ):
            connection.execute(
                """
                INSERT OR REPLACE INTO annotation_sessions (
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
                VALUES (
                    :session_id,
                    :annotator_id,
                    :created_at_utc,
                    :split,
                    :prediction_source,
                    :model_version,
                    :mining_report_sha256,
                    :manifest_sha256,
                    :predictions_sha256,
                    :context_ratio,
                    :total_candidates,
                    :store_version
                )
                """,
                replacement,
            )

        # Verifier la conservation de la session originale.
        rows = connection.execute(
            "SELECT * FROM annotation_sessions"
        ).fetchall()

        self.assertEqual(len(rows), 1)
        self.assertEqual(dict(rows[0]), session)

    # =====================================================
    # 7. Integrite transactionnelle et persistance SQLite
    # =====================================================

    def test_sql_transaction_commit(self):
        """Conserver les donnees apres validation."""

        connection = self.open_database()

        # Demarrer une transaction explicite.
        connection.execute("BEGIN IMMEDIATE")

        session = self.insert_sql_session(connection)

        annotation = self.insert_sql_annotation(
            connection,
            session,
        )

        # Valider les deux insertions.
        connection.execute("COMMIT")

        self.assertFalse(connection.in_transaction)

        # Ouvrir une connexion independante.
        reopened = connect_annotation_store(
            self.database_path
        )
        self.addCleanup(reopened.close)

        # Verifier la persistance de la session.
        stored_session = reopened.execute(
            """
            SELECT *
            FROM annotation_sessions
            WHERE session_id = ?
            """,
            (session["session_id"],),
        ).fetchone()

        self.assertEqual(dict(stored_session), session)

        # Verifier la persistance de l'annotation.
        stored_annotation = reopened.execute(
            """
            SELECT *
            FROM annotations
            WHERE annotation_id = ?
            """,
            (annotation["annotation_id"],),
        ).fetchone()

        stored = dict(stored_annotation)
        stored.pop("revision_order")

        self.assertEqual(stored, annotation)

    def test_sql_transaction_rollback(self):
        """Annuler toutes les insertions non validees."""

        connection = self.open_database()

        connection.execute("BEGIN IMMEDIATE")

        # Inserer une session et une annotation.
        session = self.insert_sql_session(connection)

        self.insert_sql_annotation(
            connection,
            session,
        )

        # Annuler volontairement la transaction.
        connection.execute("ROLLBACK")

        self.assertFalse(connection.in_transaction)

        # Aucune donnee ne doit etre conservee.
        session_count = connection.execute(
            "SELECT COUNT(*) FROM annotation_sessions"
        ).fetchone()[0]

        annotation_count = connection.execute(
            "SELECT COUNT(*) FROM annotations"
        ).fetchone()[0]

        self.assertEqual(session_count, 0)
        self.assertEqual(annotation_count, 0)

    def test_sql_transaction_rollback_after_error(self):
        """Annuler une transaction apres une erreur SQL."""

        connection = self.open_database()

        # Creer une session deja validee.
        existing_session = self.insert_sql_session(
            connection
        )

        existing_annotation = self.insert_sql_annotation(
            connection,
            existing_session,
        )

        connection.execute("BEGIN IMMEDIATE")

        try:
            # Inserer de nouvelles donnees temporaires.
            new_session = self.insert_sql_session(
                connection
            )

            self.insert_sql_annotation(
                connection,
                new_session,
            )

            # Provoquer une violation de contrainte.
            with self.assertRaises(sqlite3.IntegrityError):
                self.insert_sql_annotation(
                    connection,
                    new_session,
                    category="invalid",
                )

        finally:
            # Annuler toutes les nouvelles insertions.
            if connection.in_transaction:
                connection.execute("ROLLBACK")

        # Les donnees anterieures doivent rester intactes.
        sessions = connection.execute(
            "SELECT * FROM annotation_sessions"
        ).fetchall()

        annotations = connection.execute(
            "SELECT * FROM annotations"
        ).fetchall()

        self.assertEqual(len(sessions), 1)
        self.assertEqual(len(annotations), 1)

        self.assertEqual(
            dict(sessions[0]),
            existing_session,
        )

        stored = dict(annotations[0])
        stored.pop("revision_order")

        self.assertEqual(stored, existing_annotation)

    def test_sql_integrity_after_revision_history(self):
        """Verifier l'integrite apres plusieurs revisions."""

        connection = self.open_database()

        session = self.insert_sql_session(connection)

        first = self.insert_sql_annotation(
            connection,
            session,
        )

        second = self.insert_sql_annotation(
            connection,
            session,
            category="fog",
            previous_annotation_id=first[
                "annotation_id"
            ],
        )

        self.insert_sql_annotation(
            connection,
            session,
            category="dust",
            previous_annotation_id=second[
                "annotation_id"
            ],
        )

        # Verifier l'integrite physique de la base.
        integrity = connection.execute(
            "PRAGMA integrity_check"
        ).fetchall()

        self.assertEqual(
            [row[0] for row in integrity],
            ["ok"],
        )

        # Verifier toutes les relations entre les tables.
        violations = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        self.assertEqual(violations, [])

        # Verifier que la reinitialisation preserve
        # l'historique deja enregistre.
        initialize_annotation_store(
            self.database_path
        )

        count = connection.execute(
            "SELECT COUNT(*) FROM annotations"
        ).fetchone()[0]

        self.assertEqual(count, 3)

    # =====================================================
    # 8. Enregistrement persistant des sessions
    # =====================================================

    def test_register_annotation_session(self):
        """Enregistrer une session et conserver ses metadonnees."""

        from src.false_alarms.annotation_store import (
            register_annotation_session,
        )

        session = self.create_session_metadata()

        # Enregistrer la session dans la base temporaire.
        result = register_annotation_session(
            session,
            self.database_path,
        )

        self.assertEqual(result, session)

        # Ouvrir une nouvelle connexion pour verifier
        # que les donnees sont reellement persistantes.
        connection = connect_annotation_store(
            self.database_path
        )
        self.addCleanup(connection.close)

        rows = connection.execute(
            """
            SELECT
                annotation_sessions.*,
                session_conversion_bindings.conversion_report_sha256
            FROM annotation_sessions
            LEFT JOIN session_conversion_bindings
                ON annotation_sessions.session_id
                = session_conversion_bindings.session_id
            """
        ).fetchall()

        self.assertEqual(len(rows), 1)

        # Comparer toutes les metadonnees enregistrees.
        expected = vars(session).copy()
        expected["split"] = session.split.value

        self.assertEqual(dict(rows[0]), expected)

    def test_register_duplicate_session_rejected(self):
        """Refuser une session deja enregistree."""

        from src.false_alarms.annotation_store import (
            register_annotation_session,
        )

        session = self.create_session_metadata()

        register_annotation_session(
            session,
            self.database_path,
        )

        # Une seconde insertion doit etre refusee.
        with self.assertRaisesRegex(
            ValueError,
            "Annotation session already exists",
        ):
            register_annotation_session(
                session,
                self.database_path,
            )

        # Verifier que la session originale reste intacte.
        connection = connect_annotation_store(
            self.database_path
        )
        self.addCleanup(connection.close)

        rows = connection.execute(
            """
            SELECT
                annotation_sessions.*,
                session_conversion_bindings.conversion_report_sha256
            FROM annotation_sessions
            LEFT JOIN session_conversion_bindings
                ON annotation_sessions.session_id
                = session_conversion_bindings.session_id
            """
        ).fetchall()

        self.assertEqual(len(rows), 1)

        expected = vars(session).copy()
        expected["split"] = session.split.value

        self.assertEqual(dict(rows[0]), expected)

    def test_register_invalid_session_type(self):
        """Refuser une session dont le type est invalide."""

        from src.false_alarms.annotation_store import (
            register_annotation_session,
        )

        # Tester plusieurs objets non conformes.
        for invalid in (None, {}, "invalid", 123):
            with self.subTest(invalid=invalid):
                with self.assertRaises(TypeError):
                    register_annotation_session(
                        invalid,
                        self.database_path,
                    )

        # La validation doit preceder la creation
        # du fichier SQLite.
        self.assertFalse(self.database_path.exists())

    def test_register_session_rollback_after_error(self):
        """Annuler une insertion apres une erreur simulee."""

        from src.false_alarms.annotation_store import (
            register_annotation_session,
        )

        # Enregistrer une premiere session valide.
        existing = self.create_session_metadata()

        register_annotation_session(
            existing,
            self.database_path,
        )

        new_session = self.create_session_metadata()

        # Conserver la fonction de connexion originale.
        original_connect = connect_annotation_store

        class FailingConnection:
            """Simuler une erreur avant le COMMIT."""

            def __init__(self, connection):
                self.connection = connection

            @property
            def in_transaction(self):
                return self.connection.in_transaction

            def execute(self, sql, *args):
                # L'insertion est executee normalement,
                # mais la validation finale echoue.
                if sql.strip().upper() == "COMMIT":
                    raise sqlite3.OperationalError(
                        "Simulated commit failure"
                    )

                return self.connection.execute(
                    sql,
                    *args,
                )

            def close(self):
                self.connection.close()

        def failing_connect(*args, **kwargs):
            return FailingConnection(
                original_connect(*args, **kwargs)
            )

        # Isoler l'erreur dans la transaction
        # d'enregistrement, apres l'initialisation.
        with patch(
            "src.false_alarms.annotation_store."
            "initialize_annotation_store",
            return_value=self.database_path.resolve(),
        ):
            with patch(
                "src.false_alarms.annotation_store."
                "connect_annotation_store",
                side_effect=failing_connect,
            ):
                with self.assertRaisesRegex(
                    sqlite3.OperationalError,
                    "Simulated commit failure",
                ):
                    register_annotation_session(
                        new_session,
                        self.database_path,
                    )

        # Verifier que seule la premiere session subsiste.
        connection = original_connect(
            self.database_path
        )
        self.addCleanup(connection.close)

        rows = connection.execute(
            """
            SELECT
                annotation_sessions.*,
                session_conversion_bindings.conversion_report_sha256
            FROM annotation_sessions
            LEFT JOIN session_conversion_bindings
                ON annotation_sessions.session_id
                = session_conversion_bindings.session_id
            """
        ).fetchall()

        self.assertEqual(len(rows), 1)

        expected = vars(existing).copy()
        expected["split"] = existing.split.value

        self.assertEqual(dict(rows[0]), expected)

    # =====================================================
    # 9. Sauvegarde persistante des annotations humaines
    # =====================================================

    def create_persistent_annotation(self, session, **overrides):
        """Construire une annotation valide pour les tests."""

        candidate = self.mining_run.train_candidates[0]

        values = {
            "annotation_id": f"ann_{uuid4().hex}",
            "candidate_id": candidate.candidate_id,
            "annotator_id": session.annotator_id,
            "annotated_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "category": NegativeCategory.CLOUD,
            "review_status": ReviewStatus.VERIFIED,
            "notes": "Visible cloud formation.",
            "prediction_source": session.prediction_source,
            "image_sha256": "a" * 64,
            "mining_report_sha256": (
                session.mining_report_sha256
            ),
            "previous_annotation_id": None,
            "annotation_version": ANNOTATION_VERSION,
        }

        values.update(overrides)

        return HumanAnnotation(**values)

    def register_test_session(self):
        """Creer et enregistrer une session temporaire."""

        from src.false_alarms.annotation_store import (
            register_annotation_session,
        )

        session = self.create_session_metadata()

        register_annotation_session(
            session,
            self.database_path,
        )

        return session

    def test_save_initial_annotation(self):
        """Sauvegarder une premiere annotation humaine."""

        from src.false_alarms.annotation_store import (
            save_annotation,
        )

        session = self.register_test_session()

        annotation = self.create_persistent_annotation(
            session
        )

        result = save_annotation(
            session,
            annotation,
            self.mining_run,
            self.database_path,
        )

        self.assertEqual(result, annotation)

        # Verifier la persistance depuis une autre connexion.
        connection = connect_annotation_store(
            self.database_path
        )
        self.addCleanup(connection.close)

        rows = connection.execute(
            "SELECT * FROM annotations"
        ).fetchall()

        self.assertEqual(len(rows), 1)

        expected = vars(annotation).copy()
        expected["session_id"] = session.session_id
        expected["category"] = annotation.category.value
        expected["review_status"] = (
            annotation.review_status.value
        )

        stored = dict(rows[0])
        stored.pop("revision_order")

        self.assertEqual(stored, expected)

    def test_save_annotation_revision(self):
        """Conserver une correction sans ecraser l'historique."""

        from src.false_alarms.annotation_store import (
            save_annotation,
        )

        from datetime import timedelta

        session = self.register_test_session()

        # Utiliser une chronologie deterministe.
        # Ne pas dependre de la resolution de l'horloge systeme.
        session_time = datetime.fromisoformat(
            session.created_at_utc.replace("Z", "+00:00")
        )
        first_time = session_time + timedelta(seconds=1)

        first = self.create_persistent_annotation(
            session,
            annotated_at_utc=first_time.isoformat(),
        )

        save_annotation(
            session,
            first,
            self.mining_run,
            self.database_path,
        )

        # Construire une correction de la premiere decision.
        second = self.create_persistent_annotation(
            session,
            category=NegativeCategory.FOG,
            notes="Correction: visible fog.",
            previous_annotation_id=first.annotation_id,
            annotated_at_utc=(
                first_time + timedelta(seconds=1)
            ).isoformat(),
        )

        save_annotation(
            session,
            second,
            self.mining_run,
            self.database_path,
        )

        connection = connect_annotation_store(
            self.database_path
        )
        self.addCleanup(connection.close)

        rows = connection.execute(
            """
            SELECT *
            FROM annotations
            ORDER BY revision_order
            """
        ).fetchall()

        self.assertEqual(len(rows), 2)

        # La premiere decision doit rester intacte.
        self.assertEqual(
            rows[0]["annotation_id"],
            first.annotation_id,
        )

        self.assertEqual(rows[0]["category"], "cloud")

        # La correction doit prolonger la premiere revision.
        self.assertEqual(
            rows[1]["previous_annotation_id"],
            first.annotation_id,
        )

        self.assertEqual(rows[1]["category"], "fog")

    def test_save_duplicate_annotation_rejected(self):
        """Refuser la sauvegarde repetee du meme identifiant."""

        from src.false_alarms.annotation_store import (
            save_annotation,
        )

        session = self.register_test_session()
        annotation = self.create_persistent_annotation(
            session
        )

        save_annotation(
            session,
            annotation,
            self.mining_run,
            self.database_path,
        )

        with self.assertRaisesRegex(
            ValueError,
            "Annotation identifier already exists",
        ):
            save_annotation(
                session,
                annotation,
                self.mining_run,
                self.database_path,
            )

        connection = connect_annotation_store(
            self.database_path
        )
        self.addCleanup(connection.close)

        count = connection.execute(
            "SELECT COUNT(*) FROM annotations"
        ).fetchone()[0]

        self.assertEqual(count, 1)

    def test_save_unregistered_session_rejected(self):
        """Refuser une annotation sans session enregistree."""

        from src.false_alarms.annotation_store import (
            save_annotation,
        )

        session = self.create_session_metadata()
        annotation = self.create_persistent_annotation(
            session
        )

        with self.assertRaisesRegex(
            ValueError,
            "Annotation session is not registered",
        ):
            save_annotation(
                session,
                annotation,
                self.mining_run,
                self.database_path,
            )

        connection = connect_annotation_store(
            self.database_path
        )
        self.addCleanup(connection.close)

        count = connection.execute(
            "SELECT COUNT(*) FROM annotations"
        ).fetchone()[0]

        self.assertEqual(count, 0)

    def test_save_unknown_candidate_rejected(self):
        """Refuser un candidat absent de la partition."""

        from src.false_alarms.annotation_store import (
            save_annotation,
        )

        session = self.register_test_session()

        annotation = self.create_persistent_annotation(
            session,
            candidate_id="m4_" + "f" * 64,
        )

        with self.assertRaisesRegex(
            ValueError,
            "Annotation candidate does not belong",
        ):
            save_annotation(
                session,
                annotation,
                self.mining_run,
                self.database_path,
            )

    def test_save_annotation_provenance_mismatch(self):
        """Refuser une annotation de provenance incoherente."""

        from src.false_alarms.annotation_store import (
            save_annotation,
        )

        session = self.register_test_session()

        other_source = (
            "m2"
            if session.prediction_source == "synthetic"
            else "synthetic"
        )

        invalid_values = (
            {"annotator_id": "another-annotator"},
            {"prediction_source": other_source},
            {"mining_report_sha256": "f" * 64},
        )

        for overrides in invalid_values:
            with self.subTest(overrides=overrides):

                annotation = (
                    self.create_persistent_annotation(
                        session,
                        **overrides,
                    )
                )

                with self.assertRaisesRegex(
                    ValueError,
                    "Annotation session mismatch",
                ):
                    save_annotation(
                        session,
                        annotation,
                        self.mining_run,
                        self.database_path,
                    )

        # Aucune annotation invalide ne doit etre conservee.
        connection = connect_annotation_store(
            self.database_path
        )
        self.addCleanup(connection.close)

        count = connection.execute(
            "SELECT COUNT(*) FROM annotations"
        ).fetchone()[0]

        self.assertEqual(count, 0)

    # =====================================================
    # 10. Securite des revisions et rollback applicatif
    # =====================================================

    def test_save_invalid_revision_parent(self):
        """Refuser un parent absent ou une ancienne revision."""

        from src.false_alarms.annotation_store import (
            save_annotation,
        )

        from datetime import timedelta

        session = self.register_test_session()

        # Garantir une chronologie independante de l'horloge systeme.
        session_time = datetime.fromisoformat(
            session.created_at_utc.replace("Z", "+00:00")
        )
        first_time = session_time + timedelta(seconds=1)

        # Refuser une premiere annotation avec un faux parent.
        invalid = self.create_persistent_annotation(
            session,
            previous_annotation_id="ann_" + "f" * 32,
            annotated_at_utc=first_time.isoformat(),
        )

        with self.assertRaisesRegex(
            ValueError,
            "Initial annotation cannot have a parent",
        ):
            save_annotation(
                session,
                invalid,
                self.mining_run,
                self.database_path,
            )

        # Enregistrer deux revisions valides.
        first = self.create_persistent_annotation(
            session,
            annotated_at_utc=first_time.isoformat(),
        )

        save_annotation(
            session,
            first,
            self.mining_run,
            self.database_path,
        )

        second = self.create_persistent_annotation(
            session,
            category=NegativeCategory.FOG,
            previous_annotation_id=first.annotation_id,
            annotated_at_utc=(
                first_time + timedelta(seconds=1)
            ).isoformat(),
        )

        save_annotation(
            session,
            second,
            self.mining_run,
            self.database_path,
        )

        # Refuser une correction basee sur une ancienne revision.
        invalid = self.create_persistent_annotation(
            session,
            previous_annotation_id=first.annotation_id,
            annotated_at_utc=(
                first_time + timedelta(seconds=2)
            ).isoformat(),
        )

        with self.assertRaisesRegex(
            ValueError,
            "Annotation must extend latest revision",
        ):
            save_annotation(
                session,
                invalid,
                self.mining_run,
                self.database_path,
            )

        connection = connect_annotation_store(
            self.database_path
        )
        self.addCleanup(connection.close)

        count = connection.execute(
            "SELECT COUNT(*) FROM annotations"
        ).fetchone()[0]

        self.assertEqual(count, 2)

    def test_save_revision_image_hash_mismatch(self):
        """Refuser une modification de l'empreinte image."""

        from src.false_alarms.annotation_store import (
            save_annotation,
        )

        session = self.register_test_session()
        first = self.create_persistent_annotation(session)

        save_annotation(
            session,
            first,
            self.mining_run,
            self.database_path,
        )

        # Simuler une empreinte differente pour le meme candidat.
        invalid = self.create_persistent_annotation(
            session,
            previous_annotation_id=first.annotation_id,
            image_sha256="b" * 64,
        )

        with self.assertRaisesRegex(
            ValueError,
            "Revision provenance mismatch: image_sha256",
        ):
            save_annotation(
                session,
                invalid,
                self.mining_run,
                self.database_path,
            )

        connection = connect_annotation_store(
            self.database_path
        )
        self.addCleanup(connection.close)

        rows = connection.execute(
            "SELECT * FROM annotations"
        ).fetchall()

        self.assertEqual(len(rows), 1)
        self.assertEqual(
            rows[0]["image_sha256"],
            first.image_sha256,
        )

    def test_save_invalid_annotation_chronology(self):
        """Refuser les horodatages incoherents."""

        from datetime import timedelta

        from src.false_alarms.annotation_store import (
            save_annotation,
        )

        session = self.register_test_session()

        # Construire une annotation anterieure a la session.
        session_time = datetime.fromisoformat(
            session.created_at_utc
        )

        invalid = self.create_persistent_annotation(
            session,
            annotated_at_utc=(
                session_time - timedelta(seconds=1)
            ).isoformat(),
        )

        with self.assertRaisesRegex(
            ValueError,
            "Annotation predates session creation",
        ):
            save_annotation(
                session,
                invalid,
                self.mining_run,
                self.database_path,
            )

        # Enregistrer une annotation valide.
        first = self.create_persistent_annotation(session)

        save_annotation(
            session,
            first,
            self.mining_run,
            self.database_path,
        )

        # Refuser une revision ayant le meme horodatage.
        invalid = self.create_persistent_annotation(
            session,
            annotated_at_utc=first.annotated_at_utc,
            previous_annotation_id=first.annotation_id,
        )

        with self.assertRaisesRegex(
            ValueError,
            "Revision timestamp must be newer",
        ):
            save_annotation(
                session,
                invalid,
                self.mining_run,
                self.database_path,
            )

        connection = connect_annotation_store(
            self.database_path
        )
        self.addCleanup(connection.close)

        count = connection.execute(
            "SELECT COUNT(*) FROM annotations"
        ).fetchone()[0]

        self.assertEqual(count, 1)

    def test_save_session_binding_mismatch(self):
        """Refuser une session incompatible avec le mining."""

        from src.false_alarms.annotation_store import (
            validate_store_session_binding,
        )

        session = self.create_session_metadata()

        # Verifier d'abord la liaison valide.
        candidates = validate_store_session_binding(
            session,
            self.mining_run,
        )

        self.assertEqual(
            len(candidates),
            session.total_candidates,
        )

        # Simuler des metadonnees de provenance differentes.
        invalid_values = (
            {"model_version": "another-model"},
            {"mining_report_sha256": "f" * 64},
            {"manifest_sha256": "f" * 64},
            {"predictions_sha256": "f" * 64},
            {
                "prediction_source": (
                    "m2"
                    if session.prediction_source == "synthetic"
                    else "synthetic"
                )
            },
        )

        for overrides in invalid_values:
            with self.subTest(overrides=overrides):
                invalid = replace(session, **overrides)

                with self.assertRaisesRegex(
                    ValueError,
                    "Session provenance mismatch",
                ):
                    validate_store_session_binding(
                        invalid,
                        self.mining_run,
                    )

        # Refuser egalement un nombre incorrect de candidats.
        invalid = replace(
            session,
            total_candidates=session.total_candidates + 1,
        )

        with self.assertRaisesRegex(
            ValueError,
            "Session candidate count mismatch",
        ):
            validate_store_session_binding(
                invalid,
                self.mining_run,
            )

    def test_save_stored_session_metadata_mismatch(self):
        """Refuser des metadonnees differentes de la base."""

        from src.false_alarms.annotation_store import (
            save_annotation,
        )

        session = self.register_test_session()

        # Modifier les metadonnees locales sans toucher
        # a la session deja enregistree.
        modified = replace(
            session,
            annotator_id="another-annotator",
        )

        annotation = self.create_persistent_annotation(
            modified
        )

        with self.assertRaisesRegex(
            ValueError,
            "Stored session metadata mismatch",
        ):
            save_annotation(
                modified,
                annotation,
                self.mining_run,
                self.database_path,
            )

        connection = connect_annotation_store(
            self.database_path
        )
        self.addCleanup(connection.close)

        count = connection.execute(
            "SELECT COUNT(*) FROM annotations"
        ).fetchone()[0]

        self.assertEqual(count, 0)

    def test_save_annotation_rollback_after_error(self):
        """Annuler une revision si le COMMIT echoue."""

        from src.false_alarms.annotation_store import (
            save_annotation,
        )

        session = self.register_test_session()
        first = self.create_persistent_annotation(session)

        save_annotation(
            session,
            first,
            self.mining_run,
            self.database_path,
        )

        second = self.create_persistent_annotation(
            session,
            category=NegativeCategory.FOG,
            previous_annotation_id=first.annotation_id,
        )

        # Garantir une chronologie strictement croissante
        # sans dependre de la vitesse d'execution du test.
        from datetime import datetime, timedelta
        from dataclasses import replace

        first_time = datetime.fromisoformat(
            first.annotated_at_utc.replace(
                "Z", "+00:00"
            )
        )

        second = replace(
            second,
            annotated_at_utc=(
                first_time + timedelta(seconds=1)
            ).isoformat(),
        )

        # Le test doit atteindre le COMMIT simule,
        # et non echouer sur la chronologie.
        self.assertGreater(
            datetime.fromisoformat(
                second.annotated_at_utc
            ),
            first_time,
        )

        original_connect = connect_annotation_store

        class FailingConnection:
            """Simuler un echec avant validation finale."""

            def __init__(self, connection):
                self.connection = connection

            @property
            def in_transaction(self):
                return self.connection.in_transaction

            def execute(self, sql, *args):
                if sql.strip().upper() == "COMMIT":
                    raise sqlite3.OperationalError(
                        "Simulated annotation commit failure"
                    )

                return self.connection.execute(
                    sql,
                    *args,
                )

            def close(self):
                self.connection.close()

        def failing_connect(*args, **kwargs):
            return FailingConnection(
                original_connect(*args, **kwargs)
            )

        # Simuler uniquement un echec de la sauvegarde.
        with patch(
            "src.false_alarms.annotation_store."
            "initialize_annotation_store",
            return_value=self.database_path.resolve(),
        ):
            with patch(
                "src.false_alarms.annotation_store."
                "connect_annotation_store",
                side_effect=failing_connect,
            ):
                with self.assertRaisesRegex(
                    sqlite3.OperationalError,
                    "Simulated annotation commit failure",
                ):
                    save_annotation(
                        session,
                        second,
                        self.mining_run,
                        self.database_path,
                    )

        # Verifier que la revision precedente reste intacte.
        connection = original_connect(
            self.database_path
        )
        self.addCleanup(connection.close)

        rows = connection.execute(
            "SELECT * FROM annotations"
        ).fetchall()

        self.assertEqual(len(rows), 1)

        expected = vars(first).copy()
        expected["session_id"] = session.session_id
        expected["category"] = first.category.value
        expected["review_status"] = first.review_status.value

        stored = dict(rows[0])
        stored.pop("revision_order")

        self.assertEqual(stored, expected)

    # =====================================================
    # 11. Chargement des sessions et des annotations
    # =====================================================

    def test_load_stored_session(self):
        """Reconstruire exactement une session enregistree."""

        from src.false_alarms.annotation_store import (
            load_stored_session,
        )

        session = self.register_test_session()

        # Charger la session depuis SQLite.
        loaded = load_stored_session(
            session.session_id,
            self.database_path,
        )

        self.assertIsInstance(
            loaded,
            StoredAnnotationSession,
        )

        self.assertEqual(loaded, session)

        # Verifier la reconstruction du type de partition.
        self.assertIsInstance(
            loaded.split,
            DatasetSplit,
        )

    def test_load_missing_database(self):
        """Refuser une base inexistante sans la creer."""

        from src.false_alarms.annotation_store import (
            load_stored_session,
            load_annotation_history,
        )

        session = self.create_session_metadata()

        with self.assertRaises(FileNotFoundError):
            load_stored_session(
                session.session_id,
                self.database_path,
            )

        with self.assertRaises(FileNotFoundError):
            load_annotation_history(
                session,
                self.mining_run,
                self.database_path,
            )

        self.assertFalse(self.database_path.exists())

    def test_load_unknown_session(self):
        """Refuser une session absente de la base."""

        from src.false_alarms.annotation_store import (
            load_stored_session,
            load_annotation_history,
        )

        initialize_annotation_store(self.database_path)

        session = self.create_session_metadata()

        with self.assertRaisesRegex(
            ValueError,
            "Annotation session not found",
        ):
            load_stored_session(
                session.session_id,
                self.database_path,
            )

        with self.assertRaisesRegex(
            ValueError,
            "Annotation session is not registered",
        ):
            load_annotation_history(
                session,
                self.mining_run,
                self.database_path,
            )

    def test_load_empty_annotation_history(self):
        """Charger une session sans annotation."""

        from src.false_alarms.annotation_store import (
            load_annotation_history,
        )

        session = self.register_test_session()

        history = load_annotation_history(
            session,
            self.mining_run,
            self.database_path,
        )

        self.assertIsInstance(history, tuple)
        self.assertEqual(history, ())

    def test_load_complete_revision_history(self):
        """Reconstruire toutes les revisions dans leur ordre."""

        from datetime import timedelta

        from src.false_alarms.annotation_store import (
            save_annotation,
            load_annotation_history,
        )

        session = self.register_test_session()

        # Premiere decision ambigue.
        first = self.create_persistent_annotation(
            session,
            category=NegativeCategory.UNKNOWN,
            review_status=ReviewStatus.AMBIGUOUS,
            notes="Uncertain visual evidence.",
        )

        first_time = datetime.fromisoformat(
            first.annotated_at_utc
        )

        # Deuxieme decision verifiee.
        second = self.create_persistent_annotation(
            session,
            category=NegativeCategory.CLOUD,
            review_status=ReviewStatus.VERIFIED,
            previous_annotation_id=first.annotation_id,
            annotated_at_utc=(
                first_time + timedelta(seconds=1)
            ).isoformat(),
        )

        # Troisieme decision corrigee.
        third = self.create_persistent_annotation(
            session,
            category=NegativeCategory.FOG,
            review_status=ReviewStatus.VERIFIED,
            previous_annotation_id=second.annotation_id,
            annotated_at_utc=(
                first_time + timedelta(seconds=2)
            ).isoformat(),
        )

        # Sauvegarder les trois revisions.
        for annotation in (first, second, third):
            save_annotation(
                session,
                annotation,
                self.mining_run,
                self.database_path,
            )

        # Recharger l'historique complet.
        history = load_annotation_history(
            session,
            self.mining_run,
            self.database_path,
        )

        self.assertIsInstance(history, tuple)

        self.assertEqual(
            history,
            (first, second, third),
        )

        # Verifier les types reconstruits.
        for annotation in history:
            self.assertIsInstance(
                annotation,
                HumanAnnotation,
            )

            self.assertIsInstance(
                annotation.category,
                NegativeCategory,
            )

            self.assertIsInstance(
                annotation.review_status,
                ReviewStatus,
            )

    def test_load_session_metadata_mismatch(self):
        """Refuser des metadonnees locales incoherentes."""

        from src.false_alarms.annotation_store import (
            load_annotation_history,
        )

        session = self.register_test_session()

        modified = replace(
            session,
            annotator_id="another-annotator",
        )

        with self.assertRaisesRegex(
            ValueError,
            "Stored session metadata mismatch",
        ):
            load_annotation_history(
                modified,
                self.mining_run,
                self.database_path,
            )

    def test_load_invalid_annotation_provenance(self):
        """Detecter une provenance invalide enregistree."""

        from src.false_alarms.annotation_store import (
            load_annotation_history,
        )

        session = self.register_test_session()

        connection = connect_annotation_store(
            self.database_path
        )
        self.addCleanup(connection.close)

        # Contourner volontairement la validation Python
        # pour tester la robustesse du chargement.
        values = vars(session).copy()
        values["split"] = session.split.value

        self.insert_sql_annotation(
            connection,
            values,
            annotator_id="another-annotator",
        )

        with self.assertRaisesRegex(
            ValueError,
            "Annotation session mismatch: annotator_id",
        ):
            load_annotation_history(
                session,
                self.mining_run,
                self.database_path,
            )

    def test_load_unknown_candidate_rejected(self):
        """Detecter un candidat absent du mining."""

        from src.false_alarms.annotation_store import (
            load_annotation_history,
        )

        session = self.register_test_session()

        connection = connect_annotation_store(
            self.database_path
        )
        self.addCleanup(connection.close)

        values = vars(session).copy()
        values["split"] = session.split.value

        # Inserer directement un identifiant inconnu.
        self.insert_sql_annotation(
            connection,
            values,
            candidate_id="m4_" + "f" * 64,
        )

        with self.assertRaisesRegex(
            ValueError,
            "Annotation candidate does not belong",
        ):
            load_annotation_history(
                session,
                self.mining_run,
                self.database_path,
            )

    def test_load_invalid_revision_chronology(self):
        """Detecter une chronologie invalide dans SQLite."""

        from src.false_alarms.annotation_store import (
            load_annotation_history,
        )

        session = self.register_test_session()

        connection = connect_annotation_store(
            self.database_path
        )
        self.addCleanup(connection.close)

        values = vars(session).copy()
        values["split"] = session.split.value

        first = self.insert_sql_annotation(
            connection,
            values,
        )

        # Inserer une revision avec le meme horodatage.
        self.insert_sql_annotation(
            connection,
            values,
            previous_annotation_id=first["annotation_id"],
            annotated_at_utc=first["annotated_at_utc"],
        )

        with self.assertRaisesRegex(
            ValueError,
            "Revision timestamp must be newer",
        ):
            load_annotation_history(
                session,
                self.mining_run,
                self.database_path,
            )

    def test_load_invalid_revision_image_hash(self):
        """Detecter une empreinte incoherente entre revisions."""

        from datetime import timedelta

        from src.false_alarms.annotation_store import (
            load_annotation_history,
        )

        session = self.register_test_session()

        connection = connect_annotation_store(
            self.database_path
        )
        self.addCleanup(connection.close)

        values = vars(session).copy()
        values["split"] = session.split.value

        first = self.insert_sql_annotation(
            connection,
            values,
            image_sha256="a" * 64,
        )

        first_time = datetime.fromisoformat(
            first["annotated_at_utc"]
        )

        # Inserer une correction avec une autre empreinte.
        self.insert_sql_annotation(
            connection,
            values,
            previous_annotation_id=first["annotation_id"],
            image_sha256="b" * 64,
            annotated_at_utc=(
                first_time + timedelta(seconds=1)
            ).isoformat(),
        )

        with self.assertRaisesRegex(
            ValueError,
            "Revision provenance mismatch: image_sha256",
        ):
            load_annotation_history(
                session,
                self.mining_run,
                self.database_path,
            )

    # =====================================================
    # 12. Restauration des sessions persistantes
    # =====================================================

    def create_verified_persistent_annotation(
        self,
        session,
        **overrides,
    ):
        """Creer une annotation avec une empreinte reelle."""

        from src.false_alarms.roi_extractor import (
            load_verified_image,
        )

        candidate = self.mining_run.train_candidates[0]

        # Calculer l'empreinte de l'image physique.
        verified_image = load_verified_image(
            loaded=candidate,
            image_root=self.image_root,
        )

        values = {
            "image_sha256": verified_image.image_sha256,
        }

        values.update(overrides)

        return self.create_persistent_annotation(
            session,
            **values,
        )

    def restore_test_session(self, session):
        """Restaurer une session depuis la base de test."""

        from src.false_alarms.annotation_session import (
            AnnotationSession,
        )

        return AnnotationSession.restore_from_store(
            session_id=session.session_id,
            mining_run=self.mining_run,
            database_path=self.database_path,
            image_root=self.image_root,
        )

    def test_restore_empty_session(self):
        """Restaurer une session sans annotation."""

        session = self.register_test_session()

        restored = self.restore_test_session(session)

        self.assertEqual(
            restored.annotator_id,
            session.annotator_id,
        )

        self.assertEqual(restored.split, session.split)
        self.assertEqual(restored.annotation_history, ())
        self.assertEqual(restored.latest_annotations, ())
        self.assertEqual(restored.current_index, 0)

        progress = restored.get_progress()

        self.assertEqual(progress.reviewed_candidates, 0)

        self.assertEqual(
            progress.pending_candidates,
            session.total_candidates,
        )

    def test_restore_annotation_and_progress(self):
        """Restaurer une annotation et la progression."""

        from src.false_alarms.annotation_store import (
            save_annotation,
        )

        session = self.register_test_session()

        annotation = (
            self.create_verified_persistent_annotation(
                session
            )
        )

        save_annotation(
            session,
            annotation,
            self.mining_run,
            self.database_path,
        )

        restored = self.restore_test_session(session)

        self.assertEqual(
            restored.annotation_history,
            (annotation,),
        )

        self.assertEqual(
            restored.latest_annotations,
            (annotation,),
        )

        progress = restored.get_progress()

        self.assertEqual(progress.reviewed_candidates, 1)
        self.assertEqual(progress.verified_candidates, 1)
        self.assertEqual(progress.ambiguous_candidates, 0)

        self.assertEqual(
            progress.pending_candidates,
            session.total_candidates - 1,
        )

        # Verifier la reprise au premier candidat non traite.
        if progress.pending_candidates > 0:
            self.assertIsNone(restored.current_annotation)
        else:
            self.assertEqual(restored.current_index, 0)

        # Aucun ancien ROI ne doit etre reutilise.
        self.assertIsNone(restored._current_roi)

    def test_restore_latest_revision(self):
        """Restaurer la derniere decision et son historique."""

        from datetime import timedelta

        from src.false_alarms.annotation_store import (
            save_annotation,
        )

        session = self.register_test_session()

        first = self.create_verified_persistent_annotation(
            session,
            category=NegativeCategory.UNKNOWN,
            review_status=ReviewStatus.AMBIGUOUS,
            notes="Uncertain evidence.",
        )

        first_time = datetime.fromisoformat(
            first.annotated_at_utc
        )

        second = self.create_verified_persistent_annotation(
            session,
            category=NegativeCategory.FOG,
            review_status=ReviewStatus.VERIFIED,
            previous_annotation_id=first.annotation_id,
            annotated_at_utc=(
                first_time + timedelta(seconds=1)
            ).isoformat(),
        )

        for annotation in (first, second):
            save_annotation(
                session,
                annotation,
                self.mining_run,
                self.database_path,
            )

        restored = self.restore_test_session(session)

        # Conserver toutes les revisions.
        self.assertEqual(
            restored.annotation_history,
            (first, second),
        )

        # Utiliser uniquement la derniere decision.
        self.assertEqual(
            restored.latest_annotations,
            (second,),
        )

        progress = restored.get_progress()

        self.assertEqual(progress.reviewed_candidates, 1)
        self.assertEqual(progress.verified_candidates, 1)
        self.assertEqual(progress.ambiguous_candidates, 0)

    def test_restore_image_hash_mismatch(self):
        """Refuser une empreinte differente du fichier reel."""

        from src.false_alarms.annotation_store import (
            save_annotation,
        )

        session = self.register_test_session()

        annotation = self.create_persistent_annotation(
            session,
            image_sha256="0" * 64,
        )

        # Le stockage accepte une empreinte syntaxiquement
        # valide, mais la restauration doit la verifier.
        save_annotation(
            session,
            annotation,
            self.mining_run,
            self.database_path,
        )

        with self.assertRaises(ValueError):
            self.restore_test_session(session)

    def test_restore_missing_image(self):
        """Refuser la restauration si une image est absente."""

        from src.false_alarms.annotation_store import (
            save_annotation,
        )

        session = self.register_test_session()

        annotation = (
            self.create_verified_persistent_annotation(
                session
            )
        )

        save_annotation(
            session,
            annotation,
            self.mining_run,
            self.database_path,
        )

        candidate = self.mining_run.train_candidates[0]

        image_path = (
            self.image_root
            / candidate.candidate.image_path
        )

        # Deplacer temporairement uniquement l'image
        # appartenant a la fixture de test.
        backup_path = image_path.with_suffix(".backup")

        image_path.rename(backup_path)

        try:
            with self.assertRaises(
                (FileNotFoundError, ValueError)
            ):
                self.restore_test_session(session)

        finally:
            # Restaurer le fichier meme si le test echoue.
            backup_path.rename(image_path)

    def test_restore_modified_image(self):
        """Detecter une modification physique de l'image."""

        from PIL import Image

        from src.false_alarms.annotation_store import (
            save_annotation,
        )

        session = self.register_test_session()

        annotation = (
            self.create_verified_persistent_annotation(
                session
            )
        )

        save_annotation(
            session,
            annotation,
            self.mining_run,
            self.database_path,
        )

        candidate = self.mining_run.train_candidates[0]

        image_path = (
            self.image_root
            / candidate.candidate.image_path
        )

        # Sauvegarder les octets originaux de la fixture.
        original_content = image_path.read_bytes()

        try:
            with Image.open(image_path) as image:
                modified = Image.new(
                    "RGB",
                    image.size,
                    (255, 0, 255),
                )

            # Conserver les dimensions et le format JPEG,
            # mais modifier le contenu visuel.
            modified.save(image_path, format="JPEG")

            self.assertNotEqual(
                image_path.read_bytes(),
                original_content,
            )

            with self.assertRaises(ValueError):
                self.restore_test_session(session)

        finally:
            # Restaurer exactement les octets originaux.
            image_path.write_bytes(original_content)

    def test_restore_synthetic_not_eligible(self):
        """Ne jamais compter le synthetique comme hard negative reel."""

        from src.false_alarms.annotation_store import (
            save_annotation,
        )

        session = self.register_test_session()

        self.assertTrue(session.is_synthetic)

        annotation = (
            self.create_verified_persistent_annotation(
                session,
                category=NegativeCategory.CLOUD,
                review_status=ReviewStatus.VERIFIED,
            )
        )

        save_annotation(
            session,
            annotation,
            self.mining_run,
            self.database_path,
        )

        restored = self.restore_test_session(session)

        self.assertTrue(restored.is_synthetic)

        progress = restored.get_progress()

        self.assertEqual(progress.verified_candidates, 1)
        self.assertEqual(progress.verified_hard_negatives, 0)

    # =====================================================
    # 13. Integration de la sauvegarde automatique
    # =====================================================

    def create_live_persistent_session(self):
        """Creer une session applicative persistante."""

        from src.false_alarms.annotation_session import (
            AnnotationSession,
        )

        return AnnotationSession.create_persistent_session(
            mining_run=self.mining_run,
            annotator_id="test-annotator",
            database_path=self.database_path,
            split=DatasetSplit.TRAIN,
            image_root=self.image_root,
        )

    def submit_live_annotation(
        self,
        session,
        category=NegativeCategory.CLOUD,
    ):
        """Afficher une ROI et soumettre une decision."""

        roi = session.load_current_roi(refresh=True)

        return session.submit_annotation(
            category=category,
            review_status=ReviewStatus.VERIFIED,
            notes="Verified visual evidence.",
            displayed_roi=roi,
        )

    def test_persistent_session_creation(self):
        """Verifier la creation et la liaison SQLite."""

        from src.false_alarms.annotation_store import (
            load_stored_session,
        )

        session = self.create_live_persistent_session()

        self.assertTrue(session.is_persistent)
        self.assertIsNotNone(session.session_id)

        self.assertEqual(
            session.database_path,
            self.database_path.resolve(),
        )

        metadata = load_stored_session(
            session_id=session.session_id,
            database_path=self.database_path,
        )

        self.assertEqual(
            metadata.annotator_id,
            session.annotator_id,
        )

    def test_automatic_annotation_persistence(self):
        """Sauvegarder automatiquement une decision."""

        session = self.create_live_persistent_session()

        annotation = self.submit_live_annotation(
            session
        )

        restored = self.restore_test_session(session)

        self.assertEqual(
            restored.annotation_history,
            (annotation,),
        )

        self.assertEqual(
            restored.latest_annotations,
            session.latest_annotations,
        )

    def test_automatic_revision_persistence(self):
        """Conserver automatiquement les corrections."""

        session = self.create_live_persistent_session()

        first = self.submit_live_annotation(
            session,
            NegativeCategory.CLOUD,
        )

        second = self.submit_live_annotation(
            session,
            NegativeCategory.FOG,
        )

        restored = self.restore_test_session(session)

        self.assertEqual(
            second.previous_annotation_id,
            first.annotation_id,
        )

        self.assertEqual(
            restored.annotation_history,
            (first, second),
        )

        self.assertEqual(
            restored.latest_annotations,
            (second,),
        )

    def test_restored_session_remains_persistent(self):
        """Continuer la sauvegarde apres restauration."""

        session = self.create_live_persistent_session()

        first = self.submit_live_annotation(session)

        restored = self.restore_test_session(session)

        self.assertTrue(restored.is_persistent)

        self.assertEqual(
            restored.session_id,
            session.session_id,
        )

        # Revenir au candidat deja annote.
        restored.go_to_candidate(first.candidate_id)

        second = self.submit_live_annotation(
            restored,
            NegativeCategory.FOG,
        )

        reopened = self.restore_test_session(restored)

        self.assertEqual(
            reopened.annotation_history,
            (first, second),
        )

    def test_persistence_failure_preserves_memory(self):
        """Ne pas accepter une decision non sauvegardee."""

        session = self.create_live_persistent_session()

        initial_progress = session.get_progress()

        # Simuler une erreur pendant la sauvegarde.
        with patch(
            "src.false_alarms.annotation_store.save_annotation",
            side_effect=RuntimeError(
                "Simulated persistence failure"
            ),
        ):
            with self.assertRaises(RuntimeError):
                self.submit_live_annotation(session)

        # Aucune decision ne doit etre acceptee.
        self.assertEqual(
            session.annotation_history,
            (),
        )

        self.assertEqual(
            session.latest_annotations,
            (),
        )

        self.assertEqual(
            session.get_progress(),
            initial_progress,
        )

        # Verifier egalement le contenu persistant.
        restored = self.restore_test_session(session)

        self.assertEqual(
            restored.annotation_history,
            (),
        )

        # Autoriser une nouvelle tentative apres erreur.
        annotation = self.submit_live_annotation(
            session
        )

        reopened = self.restore_test_session(session)

        self.assertEqual(
            reopened.annotation_history,
            (annotation,),
        )

    def test_failed_revision_preserves_previous_decision(self):
        """Conserver la decision precedente en cas d'erreur."""

        session = self.create_live_persistent_session()

        first = self.submit_live_annotation(session)

        with patch(
            "src.false_alarms.annotation_store.save_annotation",
            side_effect=RuntimeError(
                "Simulated revision failure"
            ),
        ):
            with self.assertRaises(RuntimeError):
                self.submit_live_annotation(
                    session,
                    NegativeCategory.FOG,
                )

        self.assertEqual(
            session.annotation_history,
            (first,),
        )

        self.assertEqual(
            session.current_annotation,
            first,
        )

        restored = self.restore_test_session(session)

        self.assertEqual(
            restored.annotation_history,
            (first,),
        )

    def test_memory_session_remains_compatible(self):
        """Preserver le fonctionnement sans SQLite."""

        from src.false_alarms.annotation_session import (
            AnnotationSession,
        )

        session = AnnotationSession(
            mining_run=self.mining_run,
            annotator_id="test-annotator",
            split=DatasetSplit.TRAIN,
            image_root=self.image_root,
        )

        self.assertFalse(session.is_persistent)
        self.assertIsNone(session.session_id)
        self.assertIsNone(session.database_path)

        annotation = self.submit_live_annotation(
            session
        )

        self.assertEqual(
            session.annotation_history,
            (annotation,),
        )

        self.assertFalse(
            self.database_path.exists()
        )
