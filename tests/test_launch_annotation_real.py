"""Tests fonctionnels du lanceur d'annotation M4 reel."""

import argparse
import io
import unittest

from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import test_verified_dataset as fixtures

from tools import launch_annotation_real as launcher

from src.false_alarms.contract import DatasetSplit


# =========================================================
# 1. Tests de l'interface CLI
# =========================================================

class TestRealLauncherCLI(unittest.TestCase):
    """Verifier les arguments et les modes autorises."""

    def setUp(self):
        """Preparer les arguments communs."""

        self.arguments = [
            "--conversion-dir", "conversion",
            "--mining-dir", "mining",
            "--conversion-report-sha256", "a" * 64,
            "--mining-report-sha256", "b" * 64,
            "--split", "train",
        ]

    def assert_cli_rejected(self, arguments):
        """Verifier le rejet d'une commande invalide."""

        with redirect_stderr(io.StringIO()):

            with self.assertRaises(SystemExit) as context:

                launcher.parse_arguments(arguments)

        self.assertEqual(context.exception.code, 2)

    def test_validate_only_mode(self):
        """Accepter le mode lecture seule."""

        args = launcher.parse_arguments(
            self.arguments + ["--validate-only"]
        )

        self.assertTrue(args.validate_only)

    def test_new_annotation_mode(self):
        """Accepter une nouvelle session persistante."""

        args = launcher.parse_arguments(
            self.arguments + [
                "--annotator", "test-annotator"
            ]
        )

        self.assertEqual(
            args.annotator,
            "test-annotator",
        )

    def test_resume_mode(self):
        """Accepter la reprise d'une session."""

        args = launcher.parse_arguments(
            self.arguments + [
                "--resume", "sess_" + "a" * 32
            ]
        )

        self.assertIsNotNone(args.resume)

    def test_missing_mode_rejected(self):
        """Exiger un mode de fonctionnement."""

        self.assert_cli_rejected(self.arguments)

    def test_conflicting_modes_rejected(self):
        """Refuser deux modes simultanes."""

        self.assert_cli_rejected(
            self.arguments + [
                "--validate-only",
                "--annotator", "test",
            ]
        )

    def test_test_partition_rejected(self):
        """Interdire explicitement la partition TEST."""

        arguments = self.arguments.copy()
        arguments[-1] = "test"

        self.assert_cli_rejected(
            arguments + ["--validate-only"]
        )

    def test_missing_hash_rejected(self):
        """Exiger les deux empreintes de reference."""

        arguments = self.arguments.copy()
        del arguments[4:6]

        self.assert_cli_rejected(
            arguments + ["--validate-only"]
        )

    def test_invalid_hash_rejected(self):
        """Refuser une empreinte mal formee."""

        arguments = self.arguments.copy()
        arguments[5] = "invalid"

        self.assert_cli_rejected(
            arguments + ["--validate-only"]
        )

    def test_uppercase_hash_rejected(self):
        """Exiger la representation hexadecimale canonique."""

        with self.assertRaises(
            argparse.ArgumentTypeError
        ):

            launcher.parse_sha256("A" * 64)

    def test_demo_database_rejected(self):
        """Isoler la base de demonstration."""

        with self.assertRaisesRegex(
            ValueError,
            "demonstration database",
        ):

            launcher.validate_database_path(
                "annotation_demo.sqlite3"
            )


# =========================================================
# 2. Tests fonctionnels avec les fixtures M4 existantes
# =========================================================

class TestRealLauncherWorkflow(unittest.TestCase):
    """Tester la session et la validation des images."""

    def setUp(self):
        """Creer un run artificiel et une base isolee."""

        self.fixture = fixtures.TestVerifiedDataset()

        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()

        self.bound = self.fixture.get_test_binding(
            self.fixture.m2_run
        )

        self.run = self.bound.mining_run

        temporary = TemporaryDirectory()

        self.addCleanup(temporary.cleanup)

        self.root = Path(temporary.name)

        self.database = (
            self.root / "annotation_real.sqlite3"
        )

        self.args = argparse.Namespace(
            conversion_dir=self.root / "conversion",
            mining_dir=self.root / "mining",
            conversion_report_sha256=(
                self.bound.conversion_report_sha256
            ),
            mining_report_sha256=(
                self.run.mining_report_sha256
            ),
            image_root=self.fixture.image_root,
            database=self.database,
            split="train",
            annotator="real-launcher-test",
            resume=None,
            validate_only=False,
        )

    def test_prepare_bound_run(self):
        """Verifier la selection des candidats TRAIN."""

        with patch.object(
            launcher,
            "load_bound_mining_run",
            return_value=self.bound,
        ) as mocked:

            bound, split, candidates = (
                launcher.prepare_bound_run(self.args)
            )

        self.assertEqual(bound, self.bound)
        self.assertEqual(split, DatasetSplit.TRAIN)

        self.assertEqual(
            candidates,
            self.run.train_candidates,
        )

        self.assertTrue(candidates)

        # Verifier la transmission des deux hashes.
        mocked.assert_called_once_with(
            conversion_dir=self.args.conversion_dir,
            mining_dir=self.args.mining_dir,
            expected_conversion_report_sha256=(
                self.args.conversion_report_sha256
            ),
            expected_mining_report_sha256=(
                self.args.mining_report_sha256
            ),
        )

    def test_report_verification_error_propagated(self):
        """Ne jamais ignorer une erreur de provenance."""

        with patch.object(
            launcher,
            "load_bound_mining_run",
            side_effect=ValueError("SHA256 mismatch"),
        ):

            with self.assertRaisesRegex(
                ValueError,
                "SHA256 mismatch",
            ):

                launcher.prepare_bound_run(self.args)

        self.assertFalse(self.database.exists())

    def test_validate_candidate_images(self):
        """Verifier les images physiques de la fixture."""

        count = launcher.validate_candidate_images(
            self.bound,
            self.run.train_candidates,
            self.args.image_root,
        )

        expected = len({
            loaded.candidate.image_path
            for loaded in self.run.train_candidates
        })

        self.assertEqual(count, expected)

    def test_missing_image_root_rejected(self):
        """Refuser un repertoire image inexistant."""

        with self.assertRaises(ValueError):

            launcher.validate_candidate_images(
                self.bound,
                self.run.train_candidates,
                self.root / "missing",
            )

    def test_create_persistent_session(self):
        """Creer une session M2 dans une base temporaire."""

        session = launcher.open_annotation_session(
            self.args,
            self.bound,
            DatasetSplit.TRAIN,
        )

        self.assertTrue(session.is_persistent)
        self.assertFalse(session.is_synthetic)
        self.assertTrue(self.database.is_file())

        self.assertEqual(
            session.split,
            DatasetSplit.TRAIN,
        )

    def test_resume_persistent_session(self):
        """Restaurer une session avec sa provenance."""

        session = launcher.open_annotation_session(
            self.args,
            self.bound,
            DatasetSplit.TRAIN,
        )

        self.args.resume = session.session_id
        self.args.annotator = None

        restored = launcher.open_annotation_session(
            self.args,
            self.bound,
            DatasetSplit.TRAIN,
        )

        self.assertEqual(
            restored.session_id,
            session.session_id,
        )

        self.assertEqual(
            restored.total_candidates,
            session.total_candidates,
        )

    def test_resume_missing_database_rejected(self):
        """Ne pas creer une base lors d'une reprise."""

        self.args.resume = "sess_" + "a" * 32
        self.args.annotator = None

        with self.assertRaises(FileNotFoundError):

            launcher.open_annotation_session(
                self.args,
                self.bound,
                DatasetSplit.TRAIN,
            )

        self.assertFalse(self.database.exists())

    def test_resume_wrong_partition_rejected(self):
        """Refuser une reprise dans une autre partition."""

        session = launcher.open_annotation_session(
            self.args,
            self.bound,
            DatasetSplit.TRAIN,
        )

        self.args.resume = session.session_id
        self.args.annotator = None

        with self.assertRaisesRegex(
            ValueError,
            "partition mismatch",
        ):

            launcher.open_annotation_session(
                self.args,
                self.bound,
                DatasetSplit.VAL,
            )

    def test_validate_only_has_no_side_effect(self):
        """Valider sans creer de session ni ouvrir la GUI."""

        self.args.validate_only = True
        self.args.annotator = None

        with patch.object(
            launcher,
            "parse_arguments",
            return_value=self.args,
        ), patch.object(
            launcher,
            "load_bound_mining_run",
            return_value=self.bound,
        ), patch.object(
            launcher,
            "open_annotation_session",
        ) as open_session, patch.object(
            launcher,
            "launch_gui",
        ) as gui, redirect_stdout(io.StringIO()):

            status = launcher.main()

        self.assertEqual(status, 0)
        open_session.assert_not_called()
        gui.assert_not_called()
        self.assertFalse(self.database.exists())


if __name__ == "__main__":
    unittest.main()
