"""Tests de securite de l'enregistrement direct SQLite."""

import unittest
from pathlib import Path
from dataclasses import replace
from tempfile import TemporaryDirectory

import test_verified_dataset as fixtures

from src.false_alarms.contract import DatasetSplit

from src.false_alarms.annotation_store import (
    create_stored_session,
    register_annotation_session,
    connect_annotation_store,
    initialize_annotation_store,
)


class TestRegistrationSecurity(unittest.TestCase):
    """Verifier les nouvelles protections de persistance."""

    def setUp(self):
        """Preparer des donnees artificielles isolees."""

        self.fixture = fixtures.TestVerifiedDataset()

        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()

        self.run = self.fixture.m2_run

        self.bound = self.fixture.get_test_binding(
            self.run
        )

        self.assertIsNotNone(self.bound)

        # Isoler completement la base de test.
        temporary = TemporaryDirectory()

        self.addCleanup(temporary.cleanup)

        self.database = (
            Path(temporary.name) / "registration.sqlite3"
        )

        self.session = create_stored_session(
            mining_run=self.run,
            annotator_id="registration-security-test",
            split=DatasetSplit.TRAIN,
            bound_run=self.bound,
        )

    def assert_database_empty(self):
        """Verifier qu'aucune session invalide ne subsiste."""

        initialize_annotation_store(self.database)

        connection = connect_annotation_store(
            self.database
        )

        try:

            for table in (
                "annotation_sessions",
                "session_conversion_bindings",
            ):

                count = connection.execute(
                    f"SELECT COUNT(*) FROM {table}"
                ).fetchone()[0]

                self.assertEqual(count, 0)

        finally:
            connection.close()

    def test_valid_bound_registration(self):
        """Accepter une session M2 correctement liee."""

        result = register_annotation_session(
            self.session,
            self.database,
            bound_run=self.bound,
        )

        self.assertEqual(result, self.session)

        connection = connect_annotation_store(
            self.database
        )

        try:

            row = connection.execute(
                """
                SELECT conversion_report_sha256
                FROM session_conversion_bindings
                WHERE session_id = ?
                """,
                (self.session.session_id,),
            ).fetchone()

            self.assertIsNotNone(row)

            self.assertEqual(
                row[0],
                self.bound.conversion_report_sha256,
            )

        finally:
            connection.close()

    def test_missing_bound_run_rejected(self):
        """Refuser une session sans objet de provenance."""

        with self.assertRaisesRegex(
            ValueError,
            "requires a bound mining run",
        ):

            register_annotation_session(
                self.session,
                self.database,
            )

        self.assertFalse(self.database.exists())

    def test_invalid_bound_run_type_rejected(self):
        """Refuser un objet de provenance incompatible."""

        with self.assertRaises(TypeError):

            register_annotation_session(
                self.session,
                self.database,
                bound_run={},
            )

        self.assertFalse(self.database.exists())

    def test_missing_conversion_hash_rejected(self):
        """Refuser une nouvelle session M2 non liee."""

        session = replace(
            self.session,
            conversion_report_sha256=None,
        )

        with self.assertRaisesRegex(
            ValueError,
            "requires conversion SHA256",
        ):

            register_annotation_session(
                session,
                self.database,
                bound_run=self.bound,
            )

        self.assertFalse(self.database.exists())

    def test_conflicting_conversion_hash_rejected(self):
        """Refuser une empreinte contradictoire."""

        original = self.bound.conversion_report_sha256

        different = (
            "a" * 64
            if original != "a" * 64
            else "b" * 64
        )

        session = replace(
            self.session,
            conversion_report_sha256=different,
        )

        with self.assertRaisesRegex(
            ValueError,
            "conversion SHA256 mismatch",
        ):

            register_annotation_session(
                session,
                self.database,
                bound_run=self.bound,
            )

        self.assertFalse(self.database.exists())

    def test_conflicting_mining_hash_rejected(self):
        """Refuser une provenance de mining contradictoire."""

        original = self.session.mining_report_sha256

        different = (
            "c" * 64
            if original != "c" * 64
            else "d" * 64
        )

        session = replace(
            self.session,
            mining_report_sha256=different,
        )

        with self.assertRaises(ValueError):

            register_annotation_session(
                session,
                self.database,
                bound_run=self.bound,
            )

        self.assertFalse(self.database.exists())

    def test_synthetic_registration_allowed(self):
        """Preserver les demonstrations synthetiques."""

        session = replace(
            self.session,
            prediction_source="synthetic",
            conversion_report_sha256=None,
        )

        result = register_annotation_session(
            session,
            self.database,
        )

        self.assertEqual(result, session)

        connection = connect_annotation_store(
            self.database
        )

        try:

            count = connection.execute(
                "SELECT COUNT(*) FROM session_conversion_bindings"
            ).fetchone()[0]

            self.assertEqual(count, 0)

        finally:
            connection.close()

    def test_synthetic_bound_run_rejected(self):
        """Refuser une liaison M2 pour une demonstration."""

        session = replace(
            self.session,
            prediction_source="synthetic",
            conversion_report_sha256=None,
        )

        with self.assertRaisesRegex(
            ValueError,
            "Synthetic session cannot bind M2 conversion",
        ):

            register_annotation_session(
                session,
                self.database,
                bound_run=self.bound,
            )

        self.assertFalse(self.database.exists())

    def test_rejected_registration_preserves_database(self):
        """Preserver une base deja initialisee."""

        initialize_annotation_store(self.database)

        with self.assertRaises(ValueError):

            register_annotation_session(
                self.session,
                self.database,
            )

        self.assert_database_empty()

    def test_duplicate_bound_session_rejected(self):
        """Refuser les doublons avec provenance valide."""

        register_annotation_session(
            self.session,
            self.database,
            bound_run=self.bound,
        )

        with self.assertRaisesRegex(
            ValueError,
            "Annotation session already exists",
        ):

            register_annotation_session(
                self.session,
                self.database,
                bound_run=self.bound,
            )

        connection = connect_annotation_store(
            self.database
        )

        try:

            for table in (
                "annotation_sessions",
                "session_conversion_bindings",
            ):

                count = connection.execute(
                    f"SELECT COUNT(*) FROM {table}"
                ).fetchone()[0]

                self.assertEqual(count, 1)

        finally:
            connection.close()


if __name__ == "__main__":
    unittest.main()
