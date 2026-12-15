
"""Tests unitaires et d'integration du pipeline M4."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest

from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.false_alarms.hard_negative_mining import (
    mine_from_files,
)

from src.false_alarms.mining_pipeline import (
    validate_pipeline_inputs,
    fingerprint_sources,
    verify_source_integrity,
    create_source_snapshot,
    run_mining_pipeline,
    print_pipeline_summary,
    build_argument_parser,
    main,
)


class TestMiningPipeline(unittest.TestCase):
    """Verifier le pipeline automatise M1/M2 vers M4."""

    def setUp(self):
        # Creer les fichiers temporaires sur le disque D:.
        self.temp = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name).resolve()

        self.manifest_path = self.root / "manifest.csv"
        self.predictions_path = self.root / "predictions.jsonl"
        self.output_dir = self.root / "export"

        self.model_version = "yolo-smoke@pipeline-test"
        self.min_confidence = 0.50

        # Construire un manifest compatible avec le module M1.
        self.manifest = pd.DataFrame([
            {
                "sequence_id": "20160604_FIRE_rm-n-mobo-c",
                "filename": "1465063200_-02400.jpg",
                "image_path": (
                    "20160604_FIRE_rm-n-mobo-c/"
                    "1465063200_-02400.jpg"
                ),
                "relative_seconds": -2400,
                "width": 2048,
                "height": 1536,
                "split": "train",
            },
            {
                "sequence_id": "20230101_FIRE_rm-n-mobo-c",
                "filename": "1672531200_+00060.jpg",
                "image_path": (
                    "20230101_FIRE_rm-n-mobo-c/"
                    "1672531200_+00060.jpg"
                ),
                "relative_seconds": 60,
                "width": 2048,
                "height": 1536,
                "split": "val",
            },
        ])

        # Reproduire le format JSONL reel du module M2.
        # Les detections utilisees restent synthetiques.
        self.predictions = [
            {
                "sequence": "20160604_FIRE_rm-n-mobo-c",
                "file": "1465063200_-02400.jpg",
                "offset": -2400,
                "smoke": False,
                "boxes": [
                    [10, 20, 100, 150, 0.80],
                    [200, 300, 400, 500, 0.30],
                ],
            },
            {
                "sequence": "20230101_FIRE_rm-n-mobo-c",
                "file": "1672531200_+00060.jpg",
                "offset": 60,
                "smoke": True,
                "boxes": [
                    [50, 60, 150, 200, 0.90],
                ],
            },
        ]

        self.manifest.to_csv(
            self.manifest_path,
            index=False,
        )

        self.write_predictions(self.predictions)

    def write_predictions(self, predictions):
        """Sauvegarder les predictions au format JSONL."""

        with self.predictions_path.open(
            "w",
            encoding="utf-8",
        ) as stream:

            for record in predictions:
                stream.write(json.dumps(record) + "\n")

    def arguments(self, **overrides):
        """Centraliser les parametres du pipeline."""

        arguments = {
            "manifest_path": self.manifest_path,
            "predictions_path": self.predictions_path,
            "output_dir": self.output_dir,
            "model_version": self.model_version,
            "min_confidence": self.min_confidence,
            "prediction_source": "synthetic",
        }

        arguments.update(overrides)

        return arguments

    def run_pipeline(self, **overrides):
        """Executer le pipeline avec les parametres de test."""

        return run_mining_pipeline(
            **self.arguments(**overrides)
        )

    def cli_arguments(self):
        """Construire les arguments de la ligne de commande."""

        return [
            "--manifest",
            str(self.manifest_path),
            "--predictions",
            str(self.predictions_path),
            "--output-dir",
            str(self.output_dir),
            "--model-version",
            self.model_version,
            "--min-confidence",
            str(self.min_confidence),
            "--prediction-source",
            "synthetic",
        ]

    def assert_no_snapshots(self):
        """Verifier le nettoyage des espaces temporaires."""

        self.assertEqual(
            list(self.root.glob(".m4_snapshot_*")),
            [],
        )

    # =====================================================
    # 1. Validation des parametres
    # =====================================================

    def test_valid_inputs(self):
        # Verifier la resolution correcte des chemins.
        manifest, predictions, output = (
            validate_pipeline_inputs(**self.arguments())
        )

        self.assertEqual(manifest, self.manifest_path)
        self.assertEqual(predictions, self.predictions_path)
        self.assertEqual(output, self.output_dir)

        self.assertFalse(output.exists())

    def test_missing_manifest(self):
        # Refuser un manifest inexistant.
        with self.assertRaises(FileNotFoundError):
            self.run_pipeline(
                manifest_path=self.root / "missing.csv"
            )

        self.assertFalse(self.output_dir.exists())

    def test_missing_predictions(self):
        # Refuser un fichier de predictions inexistant.
        with self.assertRaises(FileNotFoundError):
            self.run_pipeline(
                predictions_path=self.root / "missing.jsonl"
            )

        self.assertFalse(self.output_dir.exists())

    def test_empty_manifest(self):
        # Refuser un fichier CSV vide.
        self.manifest_path.write_bytes(b"")

        with self.assertRaisesRegex(
            ValueError,
            "Empty manifest file",
        ):
            self.run_pipeline()

    def test_empty_predictions(self):
        # Refuser un fichier JSONL vide.
        self.predictions_path.write_bytes(b"")

        with self.assertRaisesRegex(
            ValueError,
            "Empty predictions file",
        ):
            self.run_pipeline()

    def test_invalid_manifest_extension(self):
        # Exiger une extension CSV pour le manifest.
        path = self.root / "manifest.txt"
        path.write_bytes(self.manifest_path.read_bytes())

        with self.assertRaisesRegex(
            ValueError,
            "Manifest must be a CSV file",
        ):
            self.run_pipeline(manifest_path=path)

    def test_invalid_predictions_extension(self):
        # Exiger une extension JSONL pour les predictions.
        path = self.root / "predictions.txt"
        path.write_bytes(
            self.predictions_path.read_bytes()
        )

        with self.assertRaisesRegex(
            ValueError,
            "Predictions must be a JSONL file",
        ):
            self.run_pipeline(predictions_path=path)

    def test_same_physical_file(self):
        # Simuler deux chemins vers le meme fichier physique.
        with patch(
            "src.false_alarms.mining_pipeline.os.path.samefile",
            return_value=True,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "must be distinct files",
            ):
                self.run_pipeline()

    def test_invalid_model_version(self):
        # Refuser les versions invalides ou vides.
        for version in (None, 123, "", " "):

            with self.subTest(version=version):

                with self.assertRaises(ValueError):
                    self.run_pipeline(
                        model_version=version
                    )

        self.assertFalse(self.output_dir.exists())

    def test_model_version_surrounding_spaces(self):
        # Eviter les versions ambiguës avec espaces externes.
        with self.assertRaisesRegex(
            ValueError,
            "surrounding spaces",
        ):
            self.run_pipeline(
                model_version=" yolo-smoke@test "
            )

    def test_invalid_confidence(self):
        # Refuser les seuils non conformes.
        for threshold in (
            -0.1,
            1.1,
            True,
            float("nan"),
            float("inf"),
        ):
            with self.subTest(threshold=threshold):

                with self.assertRaises(ValueError):
                    self.run_pipeline(
                        min_confidence=threshold
                    )

        self.assertFalse(self.output_dir.exists())

    def test_invalid_prediction_source(self):
        # Exiger une provenance reconnue.
        with self.assertRaisesRegex(
            ValueError,
            "Invalid prediction source",
        ):
            self.run_pipeline(
                prediction_source="unknown"
            )

    def test_existing_output_directory(self):
        # Ne jamais ecraser un repertoire existant.
        self.output_dir.mkdir()

        sentinel = self.output_dir / "keep.txt"
        sentinel.write_text(
            "original",
            encoding="utf-8",
        )

        with self.assertRaises(FileExistsError):
            self.run_pipeline()

        self.assertEqual(
            sentinel.read_text(encoding="utf-8"),
            "original",
        )

    def test_existing_output_file(self):
        # Refuser egalement un fichier au chemin de sortie.
        self.output_dir.write_text(
            "original",
            encoding="utf-8",
        )

        with self.assertRaises(FileExistsError):
            self.run_pipeline()

        self.assertEqual(
            self.output_dir.read_text(encoding="utf-8"),
            "original",
        )

    # =====================================================
    # 2. Empreintes SHA-256 et snapshots
    # =====================================================

    def test_source_fingerprints(self):
        # Comparer les empreintes avec hashlib.
        hashes = fingerprint_sources(
            self.manifest_path,
            self.predictions_path,
        )

        self.assertEqual(
            hashes["manifest"],
            hashlib.sha256(
                self.manifest_path.read_bytes()
            ).hexdigest(),
        )

        self.assertEqual(
            hashes["predictions"],
            hashlib.sha256(
                self.predictions_path.read_bytes()
            ).hexdigest(),
        )

    def test_source_integrity_success(self):
        # Accepter deux sources non modifiees.
        hashes = fingerprint_sources(
            self.manifest_path,
            self.predictions_path,
        )

        verify_source_integrity(
            hashes,
            self.manifest_path,
            self.predictions_path,
        )

    def test_modified_manifest_detected(self):
        # Detecter une modification du manifest.
        hashes = fingerprint_sources(
            self.manifest_path,
            self.predictions_path,
        )

        with self.manifest_path.open("ab") as stream:
            stream.write(b"\n")

        with self.assertRaisesRegex(
            RuntimeError,
            "Source integrity mismatch: manifest",
        ):
            verify_source_integrity(
                hashes,
                self.manifest_path,
                self.predictions_path,
            )

    def test_modified_predictions_detected(self):
        # Detecter une modification des predictions.
        hashes = fingerprint_sources(
            self.manifest_path,
            self.predictions_path,
        )

        with self.predictions_path.open("ab") as stream:
            stream.write(b"\n")

        with self.assertRaisesRegex(
            RuntimeError,
            "Source integrity mismatch: predictions",
        ):
            verify_source_integrity(
                hashes,
                self.manifest_path,
                self.predictions_path,
            )

    def test_snapshot_creation(self):
        # Verifier la copie exacte du fichier source.
        destination = self.root / "snapshot.csv"

        expected_hash = hashlib.sha256(
            self.manifest_path.read_bytes()
        ).hexdigest()

        create_source_snapshot(
            self.manifest_path,
            destination,
            expected_hash,
        )

        self.assertEqual(
            destination.read_bytes(),
            self.manifest_path.read_bytes(),
        )

    def test_snapshot_no_overwrite(self):
        # Ne jamais ecraser une copie existante.
        destination = self.root / "snapshot.csv"
        destination.write_bytes(b"original")

        expected_hash = hashlib.sha256(
            self.manifest_path.read_bytes()
        ).hexdigest()

        with self.assertRaises(FileExistsError):
            create_source_snapshot(
                self.manifest_path,
                destination,
                expected_hash,
            )

        self.assertEqual(
            destination.read_bytes(),
            b"original",
        )

    def test_snapshot_hash_mismatch(self):
        # Refuser une copie dont l'empreinte est incorrecte.
        destination = self.root / "snapshot.csv"

        with self.assertRaisesRegex(
            RuntimeError,
            "Snapshot integrity mismatch",
        ):
            create_source_snapshot(
                self.manifest_path,
                destination,
                "0" * 64,
            )

    # =====================================================
    # 3. Integration du pipeline complet
    # =====================================================

    def test_complete_pipeline(self):
        # Executer le mining et l'export de bout en bout.
        report = self.run_pipeline()

        self.assertEqual(
            report["statistics"]["frames_seen"],
            2,
        )

        self.assertEqual(
            report["statistics"]["frames_matched"],
            2,
        )

        self.assertEqual(
            report["statistics"]["boxes_seen"],
            3,
        )

        self.assertEqual(
            report["statistics"]["boxes_below_threshold"],
            1,
        )

        self.assertEqual(
            report["statistics"]["candidates_created"],
            2,
        )

        self.assertEqual(
            {path.name for path in self.output_dir.iterdir()},
            {
                "candidates_train.csv",
                "candidates_val.csv",
                "mining_report.json",
            },
        )

        self.assert_no_snapshots()

    def test_train_val_separation(self):
        # Verifier la separation physique des partitions.
        self.run_pipeline()

        train = pd.read_csv(
            self.output_dir / "candidates_train.csv"
        )

        val = pd.read_csv(
            self.output_dir / "candidates_val.csv"
        )

        self.assertEqual(len(train), 1)
        self.assertEqual(len(val), 1)

        self.assertEqual(set(train["split"]), {"train"})
        self.assertEqual(set(val["split"]), {"val"})

        self.assertTrue(
            set(train["candidate_id"]).isdisjoint(
                set(val["candidate_id"])
            )
        )

    def test_test_partition_rejected(self):
        # Interdire une sequence du jeu de test.
        self.predictions.append({
            "sequence": "20240101_FIRE_rm-n-mobo-c",
            "file": "1704067200_+00000.jpg",
            "offset": 0,
            "smoke": True,
            "boxes": [],
        })

        self.write_predictions(self.predictions)

        with self.assertRaisesRegex(
            ValueError,
            "Test sequence forbidden",
        ):
            self.run_pipeline()

        self.assertFalse(self.output_dir.exists())
        self.assert_no_snapshots()

    def test_pending_candidates(self):
        # Ne jamais produire de labels verifies automatiquement.
        report = self.run_pipeline()

        self.assertEqual(
            report["annotation"]["category"],
            "unknown",
        )

        self.assertEqual(
            report["annotation"]["review_status"],
            "pending",
        )

        self.assertEqual(
            report["annotation"]["verified_hard_negatives"],
            0,
        )

        self.assertEqual(
            report["annotation"]["eligible_for_training"],
            0,
        )

    def test_original_sources_preserved(self):
        # Verifier que les originaux restent inchanges.
        manifest_before = self.manifest_path.read_bytes()

        predictions_before = (
            self.predictions_path.read_bytes()
        )

        self.run_pipeline()

        self.assertEqual(
            self.manifest_path.read_bytes(),
            manifest_before,
        )

        self.assertEqual(
            self.predictions_path.read_bytes(),
            predictions_before,
        )

    def test_report_source_names_and_hashes(self):
        # Conserver les noms et empreintes des sources.
        expected = fingerprint_sources(
            self.manifest_path,
            self.predictions_path,
        )

        report = self.run_pipeline()

        self.assertEqual(
            report["sources"]["manifest"]["filename"],
            self.manifest_path.name,
        )

        self.assertEqual(
            report["sources"]["predictions"]["filename"],
            self.predictions_path.name,
        )

        for name in ("manifest", "predictions"):

            self.assertEqual(
                report["sources"][name]["sha256"],
                expected[name],
            )

    def test_mining_uses_snapshots(self):
        # Verifier que le mining ne lit pas les originaux.
        captured = {}

        def inspect_mining(**kwargs):

            manifest = Path(kwargs["manifest_path"])
            predictions = Path(kwargs["predictions_path"])

            captured["manifest"] = manifest
            captured["predictions"] = predictions

            self.assertNotEqual(
                manifest,
                self.manifest_path,
            )

            self.assertNotEqual(
                predictions,
                self.predictions_path,
            )

            self.assertEqual(
                manifest.read_bytes(),
                self.manifest_path.read_bytes(),
            )

            self.assertEqual(
                predictions.read_bytes(),
                self.predictions_path.read_bytes(),
            )

            return mine_from_files(**kwargs)

        with patch(
            "src.false_alarms.mining_pipeline.mine_from_files",
            side_effect=inspect_mining,
        ):
            self.run_pipeline()

        # Les copies doivent disparaitre apres execution.
        self.assertFalse(captured["manifest"].exists())
        self.assertFalse(captured["predictions"].exists())

    def test_source_mutation_during_mining(self):
        # Simuler une modification de la source originale
        # pendant l'execution du mining.
        def mutate_source(**kwargs):

            result = mine_from_files(**kwargs)

            with self.predictions_path.open("ab") as stream:
                stream.write(b"\n")

            return result

        with patch(
            "src.false_alarms.mining_pipeline.mine_from_files",
            side_effect=mutate_source,
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "Source integrity mismatch: predictions",
            ):
                self.run_pipeline()

        self.assertFalse(self.output_dir.exists())
        self.assert_no_snapshots()

    def test_snapshot_mutation_during_mining(self):
        # Simuler une modification de la copie consommee.
        def mutate_snapshot(**kwargs):

            result = mine_from_files(**kwargs)

            path = Path(kwargs["manifest_path"])

            with path.open("ab") as stream:
                stream.write(b"\n")

            return result

        with patch(
            "src.false_alarms.mining_pipeline.mine_from_files",
            side_effect=mutate_snapshot,
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "Source integrity mismatch: manifest",
            ):
                self.run_pipeline()

        self.assertFalse(self.output_dir.exists())
        self.assert_no_snapshots()

    def test_snapshot_failure_cleanup(self):
        # Simuler un echec pendant la creation des copies.
        with patch(
            "src.false_alarms.mining_pipeline.create_source_snapshot",
            side_effect=OSError("Snapshot failure"),
        ):
            with self.assertRaisesRegex(
                OSError,
                "Snapshot failure",
            ):
                self.run_pipeline()

        self.assertFalse(self.output_dir.exists())
        self.assert_no_snapshots()

    def test_mining_failure_cleanup(self):
        # Verifier le nettoyage apres une erreur de mining.
        with patch(
            "src.false_alarms.mining_pipeline.mine_from_files",
            side_effect=ValueError("Mining failure"),
        ):
            with self.assertRaisesRegex(
                ValueError,
                "Mining failure",
            ):
                self.run_pipeline()

        self.assertFalse(self.output_dir.exists())
        self.assert_no_snapshots()

    def test_export_failure_cleanup(self):
        # Simuler une erreur reelle dans la publication
        # du rapport final, apres la creation des CSV.
        with patch(
            "src.false_alarms.candidate_export.write_report_json",
            side_effect=OSError("Export failure"),
        ):
            with self.assertRaisesRegex(
                OSError,
                "Export failure",
            ):
                self.run_pipeline()

        self.assertFalse(self.output_dir.exists())
        self.assert_no_snapshots()

    def test_pipeline_reproducibility(self):
        # Comparer deux executions independantes.
        self.run_pipeline()

        second_dir = self.root / "second_export"

        self.run_pipeline(output_dir=second_dir)

        for filename in (
            "candidates_train.csv",
            "candidates_val.csv",
            "mining_report.json",
        ):
            self.assertEqual(
                (self.output_dir / filename).read_bytes(),
                (second_dir / filename).read_bytes(),
            )

        self.assert_no_snapshots()

    def test_empty_candidates(self):
        # Accepter un seuil eliminant toutes les detections.
        report = self.run_pipeline(
            min_confidence=1.0
        )

        self.assertEqual(
            report["statistics"]["candidates_created"],
            0,
        )

        self.assertEqual(
            report["statistics"]["boxes_below_threshold"],
            3,
        )

        for filename in (
            "candidates_train.csv",
            "candidates_val.csv",
        ):
            frame = pd.read_csv(
                self.output_dir / filename
            )

            self.assertTrue(frame.empty)

    def test_nested_output_directory(self):
        # Creer automatiquement les repertoires parents.
        destination = (
            self.root / "nested" / "reports" / "export"
        )

        self.run_pipeline(output_dir=destination)

        self.assertTrue(
            (destination / "mining_report.json").is_file()
        )

        self.assertEqual(
            list(
                destination.parent.glob(".m4_snapshot_*")
            ),
            [],
        )

    # =====================================================
    # 4. Interface CLI et codes de sortie
    # =====================================================

    def test_cli_argument_parsing(self):
        # Verifier les types et les valeurs des arguments.
        parser = build_argument_parser()

        args = parser.parse_args(
            self.cli_arguments()
        )

        self.assertEqual(
            args.manifest,
            self.manifest_path,
        )

        self.assertEqual(
            args.predictions,
            self.predictions_path,
        )

        self.assertEqual(
            args.output_dir,
            self.output_dir,
        )

        self.assertEqual(
            args.min_confidence,
            0.50,
        )

        self.assertEqual(
            args.prediction_source,
            "synthetic",
        )

    def test_cli_required_arguments(self):
        # Refuser une execution sans arguments obligatoires.
        parser = build_argument_parser()

        with redirect_stderr(io.StringIO()):

            with self.assertRaises(SystemExit) as error:
                parser.parse_args([])

        self.assertEqual(
            error.exception.code,
            2,
        )

    def test_cli_invalid_prediction_source(self):
        # Refuser une provenance inconnue au niveau CLI.
        arguments = self.cli_arguments()
        arguments[-1] = "invalid"

        with redirect_stderr(io.StringIO()):

            with self.assertRaises(SystemExit) as error:
                main(arguments)

        self.assertEqual(
            error.exception.code,
            2,
        )

    def test_cli_success(self):
        # Verifier le code de sortie d'une execution valide.
        stdout = io.StringIO()

        with redirect_stdout(stdout):
            exit_code = main(self.cli_arguments())

        self.assertEqual(exit_code, 0)

        self.assertIn(
            "M4 MINING PIPELINE: COMPLETED",
            stdout.getvalue(),
        )

        self.assertTrue(
            (self.output_dir / "mining_report.json").is_file()
        )

    def test_cli_failure(self):
        # Verifier le code non nul en cas d'erreur.
        self.manifest_path.unlink()

        stderr = io.StringIO()

        with redirect_stderr(stderr):
            exit_code = main(self.cli_arguments())

        self.assertEqual(exit_code, 1)

        self.assertIn(
            "M4 MINING PIPELINE: FAILED",
            stderr.getvalue(),
        )

        self.assertFalse(self.output_dir.exists())

    def test_summary_synthetic_warning(self):
        # Signaler explicitement les donnees synthetiques.
        report = self.run_pipeline()

        stdout = io.StringIO()

        with redirect_stdout(stdout):
            print_pipeline_summary(
                report,
                self.output_dir,
            )

        self.assertIn(
            "Synthetic predictions only",
            stdout.getvalue(),
        )

        self.assertIn(
            "Verified hard negatives: 0",
            stdout.getvalue(),
        )

    def test_summary_empty_partitions(self):
        # Signaler les partitions sans candidats.
        report = self.run_pipeline(
            min_confidence=1.0
        )

        stdout = io.StringIO()

        with redirect_stdout(stdout):
            print_pipeline_summary(
                report,
                self.output_dir,
            )

        self.assertIn(
            "No validation candidates available",
            stdout.getvalue(),
        )

        self.assertIn(
            "No training candidates available",
            stdout.getvalue(),
        )

    def test_cli_subprocess_integration(self):
        # Executer le vrai point d'entree Python -m.
        process = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.false_alarms.mining_pipeline",
                *self.cli_arguments(),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

        self.assertEqual(
            process.returncode,
            0,
            msg=process.stderr,
        )

        self.assertIn(
            "M4 MINING PIPELINE: COMPLETED",
            process.stdout,
        )

        self.assertTrue(
            (self.output_dir / "mining_report.json").is_file()
        )

        self.assert_no_snapshots()

    # =====================================================
    # 5. Integration avec le manifest M1 reel
    # =====================================================

    def test_real_manifest_pipeline(self):
        # Utiliser les metadonnees locales reelles du M1.
        manifest_path = Path(
            "data/processed/figlib/temporal_split_v2/"
            "dataset_manifest_temporal.csv"
        ).resolve()

        if not manifest_path.is_file():
            self.skipTest("Local M1 manifest unavailable")

        manifest = pd.read_csv(manifest_path)

        eligible = manifest[
            manifest["split"].isin(["train", "val"])
        ]

        self.assertGreater(len(eligible), 0)

        predictions = []

        for row in eligible.to_dict(orient="records"):

            offset = int(row["relative_seconds"])

            # Une detection synthetique par image.
            # Aucune inference YOLO reelle n'est executee.
            predictions.append({
                "sequence": row["sequence_id"],
                "file": row["filename"],
                "offset": offset,
                "smoke": offset >= 0,
                "boxes": [
                    [0, 0, 10, 10, 0.75],
                ],
            })

        self.write_predictions(predictions)

        manifest_before = hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest()

        # Executer le pipeline complet sur les metadonnees.
        report = self.run_pipeline(
            manifest_path=manifest_path
        )

        train = pd.read_csv(
            self.output_dir / "candidates_train.csv"
        )

        val = pd.read_csv(
            self.output_dir / "candidates_val.csv"
        )

        self.assertEqual(
            len(train) + len(val),
            len(eligible),
        )

        self.assertEqual(
            len(train),
            int((eligible["split"] == "train").sum()),
        )

        self.assertEqual(
            len(val),
            int((eligible["split"] == "val").sum()),
        )

        self.assertEqual(
            report["statistics"]["frames_seen"],
            len(eligible),
        )

        self.assertEqual(
            report["statistics"]["candidates_created"],
            len(eligible),
        )

        self.assertEqual(
            report["prediction_source"],
            "synthetic",
        )

        self.assertEqual(
            report["sources"]["manifest"]["sha256"],
            manifest_before,
        )

        self.assertEqual(
            hashlib.sha256(
                manifest_path.read_bytes()
            ).hexdigest(),
            manifest_before,
        )

        # Verifier les identifiants et statuts exportes.
        candidates = pd.concat(
            [train, val],
            ignore_index=True,
        )

        self.assertTrue(
            candidates["candidate_id"].is_unique
        )

        self.assertEqual(
            set(candidates["category"]),
            {"unknown"},
        )

        self.assertEqual(
            set(candidates["review_status"]),
            {"pending"},
        )

        self.assertTrue(
            candidates["split"].isin(
                ["train", "val"]
            ).all()
        )

        self.assertFalse(
            candidates["eligible_for_training"].any()
        )

        self.assert_no_snapshots()

        print(
            "\nREAL M1 PIPELINE INTEGRATION: "
            f"{len(eligible)} real metadata records, "
            f"{len(train)} train candidates, "
            f"{len(val)} validation candidates, "
            "synthetic predictions only"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
